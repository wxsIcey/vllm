# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-owned ReplaySSM state and request lifecycle."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from vllm.model_executor.layers.mamba.abstract import MambaBase, ReplaySSMPlan
from vllm.model_executor.layers.mamba.gdn.base import (
    GDNReplayRingCache,
    GDNReplayRingSpec,
)
from vllm.model_executor.models.utils import extract_layer_index
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    MambaManager,
)
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec


class GDNReplayState:
    """Request trackers and batch-ordered indices shared by all GDN layers."""

    def __init__(
        self, max_num_reqs: int, rings: list[GDNReplayRingCache], device: torch.device
    ):
        self.rings = rings
        self.trackers = torch.zeros(
            max_num_reqs, len(rings), 2, dtype=torch.int32, device=device
        )
        self.indices: torch.Tensor | None = None

    def bind(self, config: KVCacheConfig, context: Mapping[str, Any]) -> None:
        groups = config.kv_cache_groups
        gids: dict[str, int] = {}
        for gid, group in enumerate(groups):
            for name in group.layer_names:
                if name in gids:
                    raise ValueError(f"Duplicate KV group binding for {name}")
                gids[name] = gid

        columns: dict[int, torch.Tensor] = {}
        # Map each Ring group to its staging row and physical block capacity.
        self.ring_groups: dict[int, tuple[int, int]] = {}
        for ring in self.rings:
            name = ring.parent_name
            layer = context.get(name)
            if (
                name not in gids
                or ring.prefix not in gids
                or getattr(layer, "replay_ring", None) is not ring
                or not getattr(ring, "kv_cache", None)
            ):
                raise ValueError(f"Missing GDN State or Ring binding for {name}")
            state_gid, ring_gid = gids[name], gids[ring.prefix]
            state_group, ring_group = groups[state_gid], groups[ring_gid]
            spec = state_group.kv_cache_specs[name]
            ring_spec = ring_group.kv_cache_specs[ring.prefix]
            if (
                state_group.manager_cls is not MambaManager
                or not isinstance(layer, MambaBase)
                or not isinstance(spec, MambaSpec)
                or spec.mamba_type != layer.mamba_type
                or spec.shapes != layer.get_state_shape()
                or spec.dtypes != layer.get_state_dtype()
                or ring_group.manager_cls is not CircularBufferManager
                or not isinstance(ring_spec, GDNReplayRingSpec)
                or ring_group.block_size != 1
                or ring_spec.block_size != 1
                or ring_spec.components != ring.spec.components
            ):
                raise ValueError(f"Incompatible GDN State or Ring group for {name}")
            ring.index_row, capacity = self.ring_groups.setdefault(
                ring_gid, (len(self.ring_groups) + 1, ring.kv_cache[0].size(0))
            )
            for tensor, shape, dtype in zip(
                ring.kv_cache, ring.shapes, ring.dtypes, strict=True
            ):
                if (
                    tensor.shape != (capacity, *shape)
                    or tensor.dtype != dtype
                    or not tensor[0].is_contiguous()
                    or tensor.device != self.trackers.device
                ):
                    raise ValueError(f"Incompatible Ring view for {name}")
            if state_gid not in columns:
                columns[state_gid] = self.trackers[:, len(columns)]
            ring.trackers = columns[state_gid]
        # Keep captured addresses across extensible-cache rebinds.
        shape = (1 + len(self.ring_groups), self.trackers.size(0))
        if self.indices is None:
            self.indices = self.trackers.new_full(shape, -1)
        assert self.indices.shape == shape
        for ring in self.rings:
            ring.batch_indices = self.indices[ring.index_row]

    def prepare(
        self,
        block_tables: tuple[torch.Tensor, ...],
        idx_mapping: torch.Tensor | None,
        num_reqs: int,
    ) -> torch.Tensor:
        assert self.indices is not None
        indices = self.indices[:, :num_reqs]
        n = 0 if idx_mapping is None else idx_mapping.numel()
        if idx_mapping is not None:
            indices[0, :n].copy_(idx_mapping)
            for gid, (row, capacity) in self.ring_groups.items():
                blocks = block_tables[gid][:n, 0]
                indices[row, :n].copy_(blocks)
                indices[0, :n].masked_fill_(
                    (blocks <= NULL_BLOCK_ID) | (blocks >= capacity), -1
                )
        indices[:, n:].fill_(-1)
        return indices


def assign_replayssm_decode_planners(
    kv_cache_config: KVCacheConfig,
    forward_context: Mapping[str, Any],
) -> None:
    """Bind one decode planner per State group and FlashInfer seed slots."""
    seeded: list[str] = []
    for group in kv_cache_config.kv_cache_groups:
        names = [
            name
            for name in group.layer_names
            if isinstance(layer := forward_context.get(name), MambaBase)
            and layer.use_replayssm
        ]
        if not names:
            continue
        layers = [forward_context[name] for name in names]
        for layer in layers:
            layer._plans_replayssm_decode = False
        # Triton plans each decode step in the group's first executed layer.
        planner = min(names, key=extract_layer_index)
        forward_context[planner]._plans_replayssm_decode = True
        seeded.extend(
            name
            for name, layer in zip(names, layers)
            if layer.use_flashinfer_replayssm
            and layer.mamba_config.enable_stochastic_rounding
        )
    _bind_replayssm_rand_seeds(forward_context, seeded)


def _bind_replayssm_rand_seeds(
    forward_context: Mapping[str, Any], names: list[str]
) -> None:
    """Give each layer one slot of a shared Philox seed buffer.

    The first executed layer refreshes the whole buffer with one launch per
    step instead of every layer drawing its own seed.
    """
    if not names:
        return
    layers = [forward_context[name] for name in sorted(names, key=extract_layer_index)]
    device = layers[0].kv_cache[1].device
    seeds = layers[0]._replayssm_rand_seeds
    # Extensible caches rebind after capture. Keep the captured address.
    if seeds is None or seeds.numel() != len(layers) or seeds.device != device:
        seeds = torch.zeros(len(layers), dtype=torch.int64, device=device)
    for slot, layer in enumerate(layers):
        layer._replayssm_rand_seed = seeds[slot : slot + 1]
        layer._replayssm_rand_seeds = None
    layers[0]._replayssm_rand_seeds = seeds


def _reinterpret_u64_as_i64(value: int) -> int:
    """Preserve a uint64 pointer bit pattern in a torch.int64 tensor."""
    return value if value < (1 << 63) else value - (1 << 64)


@triton.jit
def _tracker_row(tracker_ptrs, tracker_slot_strides, layer, slot):
    """Address of a slot's (ring_start, num_committed) pair."""
    base = tl.load(tracker_ptrs + layer).to(tl.pointer_type(tl.int32))
    # Page-sized slot strides: index in 64 bits.
    return base + slot.to(tl.int64) * tl.load(tracker_slot_strides + layer)


@triton.jit
def _store_trackers(
    tracker_ptrs,
    tracker_slot_strides,
    first_layer,
    num_layers,
    slot,
    start,
    committed,
    mask,
):
    """Write a slot's trackers to every layer of a cache group."""
    for layer in range(first_layer, first_layer + num_layers):
        row = _tracker_row(tracker_ptrs, tracker_slot_strides, layer, slot)
        tl.store(row, start, mask=mask)
        tl.store(row + 1, committed, mask=mask)


@triton.jit
def mamba_state_copy_boundary(
    num_tokens_running_state,
    new_num_computed,
    block_size: tl.constexpr,
):
    """Return the aligned Mamba state-copy decision and destination."""
    aligned_new_computed = (new_num_computed // block_size) * block_size
    needs_copy = aligned_new_computed >= num_tokens_running_state
    accept_token_bias = aligned_new_computed - num_tokens_running_state
    dest_block_idx = aligned_new_computed // block_size - 1
    return needs_copy, accept_token_bias, dest_block_idx


@triton.jit
def _reset_new_replayssm_slots_kernel(
    idx_mapping,
    src_cols,
    dst_cols,
    block_table_ptrs,
    tracker_ptrs,
    tracker_slot_strides,
    layer_offsets,
    num_layers,
    block_table_strides,
    PAD_SLOT_ID: tl.constexpr,
    HAS_IDX_MAPPING: tl.constexpr,
) -> None:
    """Reset the trackers of a fresh destination slot in this cache group.

    Source and destination are logical block-table columns. Their slot lookups
    distinguish a missing group-local source from a continuation. A
    continuation needs nothing here: the align pre-copy, which runs first,
    copies the source page, trackers included.
    """
    batch_idx = tl.program_id(0)
    group_idx = tl.program_id(1)
    block_table = tl.load(block_table_ptrs + group_idx).to(tl.pointer_type(tl.int32))
    block_table_stride_req = tl.load(block_table_strides + group_idx)
    req_idx = batch_idx
    if HAS_IDX_MAPPING:
        req_idx = tl.load(idx_mapping + batch_idx)
    valid_req = req_idx >= 0

    dst_col = tl.load(dst_cols + req_idx, mask=valid_req, other=-1)
    valid_dst_col = valid_req & (dst_col >= 0)
    dst_slot = tl.load(
        block_table + batch_idx * block_table_stride_req + dst_col,
        mask=valid_dst_col,
        other=PAD_SLOT_ID,
    )
    valid_dst = valid_dst_col & (dst_slot != PAD_SLOT_ID)

    src_col = tl.load(src_cols + req_idx, mask=valid_req, other=-1)
    valid_src_col = valid_req & (src_col >= 0)
    src_slot = tl.load(
        block_table + batch_idx * block_table_stride_req + src_col,
        mask=valid_src_col,
        other=PAD_SLOT_ID,
    )
    valid_src = valid_src_col & (src_slot != PAD_SLOT_ID)

    _store_trackers(
        tracker_ptrs,
        tracker_slot_strides,
        tl.load(layer_offsets + group_idx),
        tl.load(num_layers + group_idx),
        dst_slot,
        0,
        0,
        valid_dst & ~valid_src,
    )


@triton.jit
def _postprocess_replayssm_kernel(
    idx_mapping,
    query_metadata,
    num_computed_tokens,
    num_accepted_tokens,
    is_prefilling,
    live_cols,
    block_table_ptrs,
    tracker_ptrs,
    tracker_slot_strides,
    layer_offsets,
    src_slots_ptrs,
    dst_slots_ptrs,
    plan_ring_start,
    plan_flush_count,
    block_table_strides,
    num_layers,
    MAX_NUM_REQS: tl.constexpr,
    MAMBA_BLOCK_SIZE: tl.constexpr,
    LOGICAL_WINDOW: tl.constexpr,
    RING_BUFFER_LEN: tl.constexpr,
    PAD_SLOT_ID: tl.constexpr,
    QUERY_METADATA_IS_CUMULATIVE: tl.constexpr,
    NUM_COMPUTED_IS_POST_STEP: tl.constexpr,
    HAS_IDX_MAPPING: tl.constexpr,
    MATERIALIZE_PREFIXES: tl.constexpr,
    LIVE_COL_IS_ZERO: tl.constexpr,
    REQUEST_SLOTS: tl.constexpr = False,
) -> None:
    """Commit a completed step and prepare an optional prefix snapshot."""
    batch_idx = tl.program_id(0)
    group_idx = tl.program_id(1)
    block_table = tl.load(block_table_ptrs + group_idx).to(tl.pointer_type(tl.int32))
    # Request trackers have a single writer per group. Paged trackers must
    # be committed to every layer's page.
    first_tracker = group_idx if REQUEST_SLOTS else tl.load(layer_offsets + group_idx)
    group_layers = tl.load(num_layers + group_idx)
    num_trackers = 1 if REQUEST_SLOTS else group_layers
    src_slots = tl.load(src_slots_ptrs + group_idx).to(tl.pointer_type(tl.int32))
    dst_slots = tl.load(dst_slots_ptrs + group_idx).to(tl.pointer_type(tl.int32))
    block_table_stride_req = tl.load(block_table_strides + group_idx)

    # An in-place publication can reset one group's history independently.
    writes_plan = (group_idx == 0) | REQUEST_SLOTS
    if MATERIALIZE_PREFIXES or not REQUEST_SLOTS:
        if REQUEST_SLOTS:
            plan_ring_start += group_idx * MAX_NUM_REQS
            plan_flush_count += group_idx * MAX_NUM_REQS
        tl.store(plan_ring_start + batch_idx, 0, mask=writes_plan)
        tl.store(plan_flush_count + batch_idx, -1, mask=writes_plan)

    req_idx = batch_idx
    if HAS_IDX_MAPPING:
        req_idx = tl.load(idx_mapping + batch_idx)
        if (req_idx < 0) | (req_idx >= MAX_NUM_REQS):
            return

    if QUERY_METADATA_IS_CUMULATIVE:
        query_len = tl.load(query_metadata + batch_idx + 1) - tl.load(
            query_metadata + batch_idx
        )
    else:
        query_len = tl.load(query_metadata + batch_idx)

    if (query_len <= 0) & REQUEST_SLOTS:
        return
    computed = tl.load(num_computed_tokens + req_idx)
    computed_before = tl.where(
        NUM_COMPUTED_IS_POST_STEP, computed - query_len, computed
    )
    # Staged from forward metadata using Mamba attention's classification.
    prefilling = tl.load(is_prefilling + batch_idx)
    accepted = tl.maximum(tl.load(num_accepted_tokens + req_idx), 1)
    if REQUEST_SLOTS:
        accepted = tl.minimum(accepted, query_len)

    # Derive this request's pre/post-step positions from ReplaySSM metadata.
    computed_after = tl.where(
        prefilling,
        computed_before + query_len,
        computed if NUM_COMPUTED_IS_POST_STEP else computed_before + accepted,
    )
    running_state_pos = tl.where(
        prefilling, computed_after, computed_after - accepted + 1
    )
    boundary, accept_token_bias, dst_col = mamba_state_copy_boundary(
        running_state_pos,
        computed_after,
        MAMBA_BLOCK_SIZE,
    )

    live_col = 0 if LIVE_COL_IS_ZERO else tl.load(live_cols + req_idx)
    valid_live_col = (live_col >= 0) & (live_col < block_table_stride_req)
    live_slot = tl.load(
        block_table + batch_idx * block_table_stride_req + live_col,
        mask=valid_live_col,
        other=PAD_SLOT_ID,
    )
    valid_live = valid_live_col & (live_slot != PAD_SLOT_ID) & (live_slot >= 0)
    tracker_slot = req_idx if REQUEST_SLOTS else live_slot
    wants_materialize = (
        MATERIALIZE_PREFIXES
        & valid_live
        & boundary
        & (dst_col >= 0)
        & (dst_col < block_table_stride_req)
    )
    dst_slot = tl.load(
        block_table + batch_idx * block_table_stride_req + dst_col,
        mask=wants_materialize,
        other=PAD_SLOT_ID,
    )
    # Block-table writers emit either the null sentinel or an in-capacity ID.
    materialize = wants_materialize & (dst_slot != PAD_SLOT_ID) & (dst_slot >= 0)
    if MATERIALIZE_PREFIXES:
        # FlashInfer's ABI requires packed [layer, batch] tables even though all
        # layers in this cache group share the same physical slot namespace.
        for layer_idx in range(group_layers):
            slot_offset = layer_idx * MAX_NUM_REQS + batch_idx
            tl.store(
                src_slots + slot_offset,
                tl.where(materialize, live_slot, PAD_SLOT_ID),
            )
            tl.store(
                dst_slots + slot_offset,
                tl.where(materialize, dst_slot, PAD_SLOT_ID),
            )
    if prefilling:
        if MATERIALIZE_PREFIXES and not REQUEST_SLOTS:
            first_col = computed_before // MAMBA_BLOCK_SIZE
            last_col = tl.maximum(
                (computed_after + MAMBA_BLOCK_SIZE - 1) // MAMBA_BLOCK_SIZE - 1,
                0,
            )
            # Reset every touched prefix block, including intermediate blocks
            # that can later become another request's live source.
            for col in tl.range(first_col, last_col + 1):
                prefill_slot = tl.load(
                    block_table + batch_idx * block_table_stride_req + col
                )
                _store_trackers(
                    tracker_ptrs,
                    tracker_slot_strides,
                    first_tracker,
                    num_trackers,
                    prefill_slot,
                    0,
                    0,
                    prefill_slot != PAD_SLOT_ID,
                )
        else:
            # A prefill leaves no pending replay in the request slot.
            _store_trackers(
                tracker_ptrs,
                tracker_slot_strides,
                first_tracker,
                num_trackers,
                tracker_slot,
                0,
                0,
                valid_live,
            )
        if wants_materialize & (live_col != dst_col):
            # Prefill already wrote canonical state; only another slot needs a copy.
            tl.store(plan_flush_count + batch_idx, 0, mask=writes_plan)
    elif valid_live:
        live_row = _tracker_row(
            tracker_ptrs, tracker_slot_strides, first_tracker, tracker_slot
        )
        old_start = tl.load(live_row)
        old_committed = tl.load(live_row + 1)
        checkpointed = old_committed + query_len > LOGICAL_WINDOW
        next_start = tl.where(
            checkpointed,
            (old_start + old_committed) % RING_BUFFER_LEN,
            old_start,
        )
        next_committed = tl.where(checkpointed, accepted, old_committed + accepted)
        if wants_materialize:
            tl.store(plan_ring_start + batch_idx, next_start, mask=writes_plan)
            tl.store(
                plan_flush_count + batch_idx,
                accept_token_bias + 1 + tl.where(checkpointed, 0, old_committed),
                mask=writes_plan,
            )

        if REQUEST_SLOTS and MATERIALIZE_PREFIXES:
            # Only an in-place snapshot replaces the live checkpoint.
            in_place = materialize & (dst_slot == live_slot)
            next_start = tl.where(in_place, 0, next_start)
            next_committed = tl.where(in_place, 0, next_committed)
        _store_trackers(
            tracker_ptrs,
            tracker_slot_strides,
            first_tracker,
            num_trackers,
            tracker_slot,
            next_start,
            next_committed,
            valid_live,
        )

    if MATERIALIZE_PREFIXES and not REQUEST_SLOTS:
        # A published page has no live replay, even if it aliases the source.
        _store_trackers(
            tracker_ptrs,
            tracker_slot_strides,
            first_tracker,
            num_trackers,
            dst_slot,
            0,
            0,
            materialize,
        )


@triton.jit(do_not_specialize=["num_reqs"])
def _compact_replayssm_requests_kernel(
    plan_flush_count,
    active_request_indices,
    num_reqs,
    MAX_NUM_REQS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
) -> None:
    """Compact the publishing batch rows of each plan."""
    plan_flush_count += tl.program_id(0) * MAX_NUM_REQS
    active_request_indices += tl.program_id(0) * MAX_NUM_REQS
    offsets = tl.arange(0, BLOCK_SIZE)
    in_capacity = offsets < MAX_NUM_REQS
    active = (offsets < num_reqs) & (
        tl.load(plan_flush_count + offsets, mask=in_capacity, other=-1) >= 0
    )
    active_i32 = active.to(tl.int32)
    output_offsets = tl.cumsum(active_i32, axis=0) - 1
    num_active = tl.sum(active_i32, axis=0)
    tl.store(
        active_request_indices + output_offsets,
        offsets,
        mask=in_capacity & active,
    )
    tl.store(
        active_request_indices + offsets,
        -1,
        mask=in_capacity & (offsets >= num_active),
    )


@dataclass(slots=True)
class ReplaySSMModelContext:
    """Shared replay plans with independent physical slots for each cache group."""

    mixers: list[Any]
    block_tables: list[torch.Tensor]
    block_table_ptrs: torch.Tensor
    block_table_strides: torch.Tensor
    # One tracker per group for request slots, per layer for paged slots.
    tracker_ptrs: torch.Tensor
    tracker_slot_strides: torch.Tensor
    # Per group: index of its first layer in the flat per-layer tables.
    layer_offsets: torch.Tensor
    src_slots_ptrs: torch.Tensor
    dst_slots_ptrs: torch.Tensor
    num_layers: torch.Tensor
    src_slots: torch.Tensor
    dst_slots: torch.Tensor
    plan_ring_start: torch.Tensor
    plan_flush_count: torch.Tensor
    active_request_indices: torch.Tensor
    max_num_reqs: int
    mamba_block_size: int
    logical_window: int
    ring_buffer_len: int
    request_slots: bool
    materialize_prefixes: bool
    materializers: list[Callable[[int], None]]

    @classmethod
    def create(
        cls,
        grouped: Sequence[tuple[list[Any], MambaSpec, torch.Tensor]],
        max_num_reqs: int,
        materialize_prefixes: bool,
    ) -> "ReplaySSMModelContext":
        mixers = [mixer for group, _, _ in grouped for mixer in group]
        first = mixers[0]
        first_spec = grouped[0][1]
        request_slots = isinstance(
            getattr(first, "replay_ring", None), GDNReplayRingCache
        )

        def geometry(layer: MambaBase):
            states = layer.kv_cache[1:]
            if request_slots:
                states = (*states, *layer.replayssm_buffers[:3])
            return [(t.shape[1:], t.dtype) for t in states]

        ring_buffer_len = first.replayssm_buffers[0].size(2)
        if request_slots:
            trackers = []
            for group, spec, _ in grouped:
                tracker = group[0].replayssm_buffers[-1]
                if tracker.shape != (max_num_reqs, 2) or tracker.dtype != torch.int32:
                    raise ValueError(f"{group[0].prefix}: invalid GDN trackers")
                trackers.append(tracker)
                expected = geometry(group[0])
                for layer in group:
                    if (
                        spec.block_size != first_spec.block_size
                        or layer.replayssm_buffer_len != first.replayssm_buffer_len
                        or layer.replayssm_buffers[0].size(2) != ring_buffer_len
                        or layer.replayssm_buffers[-1] is not tracker
                        or geometry(layer) != expected
                    ):
                        raise ValueError(
                            f"{layer.prefix}: incompatible GDN replay geometry"
                        )
        else:
            expected = geometry(first)
            assert all(spec == first_spec for _, spec, _ in grouped), (
                "ReplaySSM trackers require equal Mamba cache specs"
            )
            assert all(
                geometry(m) == expected
                and m.replayssm_buffer_len == first.replayssm_buffer_len
                for m in mixers
            ), "ReplaySSM trackers require equal materialization geometry"
            trackers = [m.replayssm_buffers[-1] for m in mixers]

        device = first.kv_cache[1].device
        block_tables = [table for _, _, table in grouped]
        src_slots = torch.full(
            (len(mixers), max_num_reqs),
            NULL_BLOCK_ID,
            dtype=torch.int32,
            device=device,
        )
        dst_slots = torch.full_like(src_slots, NULL_BLOCK_ID)
        layer_offsets = [0]
        for group, _, _ in grouped:
            layer_offsets.append(layer_offsets[-1] + len(group))

        num_plans = len(grouped) if request_slots else 1
        plan_start = src_slots.new_zeros((num_plans, max_num_reqs))
        plan_count = torch.full_like(plan_start, -1)
        active = torch.full_like(plan_start, -1)
        materializers = []
        if materialize_prefixes or not request_slots:
            for i in range(num_plans):
                rows = (
                    slice(layer_offsets[i], layer_offsets[i + 1])
                    if request_slots
                    else slice(None)
                )
                plan = ReplaySSMPlan(
                    src_slots[rows],
                    dst_slots[rows],
                    plan_start[i],
                    plan_count[i],
                    active[i],
                )
                layers = mixers[rows]
                materializers.append(
                    layers[0].make_replayssm_materializer(layers, plan)
                )
        # Each pointer selects a group's first row in the flat [layer, batch]
        # allocation. Different group sizes need no padding or per-step concat.
        return cls(
            mixers=mixers,
            block_tables=block_tables,
            block_table_ptrs=_cuda_i64_ptrs(block_tables),
            block_table_strides=_cuda_i64_slot_strides(block_tables),
            tracker_ptrs=_cuda_i64_ptrs(trackers),
            tracker_slot_strides=_cuda_i64_slot_strides(trackers),
            layer_offsets=torch.tensor(
                layer_offsets[:-1], dtype=torch.int32, device=device
            ),
            src_slots_ptrs=_cuda_i64_ptrs(
                [src_slots[offset] for offset in layer_offsets[:-1]]
            ),
            dst_slots_ptrs=_cuda_i64_ptrs(
                [dst_slots[offset] for offset in layer_offsets[:-1]]
            ),
            num_layers=torch.tensor(
                [len(group) for group, _, _ in grouped],
                dtype=torch.int32,
                device=device,
            ),
            src_slots=src_slots,
            dst_slots=dst_slots,
            plan_ring_start=plan_start.view(-1),
            plan_flush_count=plan_count.view(-1),
            active_request_indices=active.view(-1),
            max_num_reqs=max_num_reqs,
            mamba_block_size=first_spec.block_size,
            logical_window=int(first.replayssm_buffer_len),
            ring_buffer_len=ring_buffer_len,
            request_slots=request_slots,
            materialize_prefixes=materialize_prefixes,
            materializers=materializers,
        )

    def prefilling_rows(
        self, attn_metadata: Mapping[str, object], num_reqs: int
    ) -> torch.Tensor | None:
        """CPU bool mask of the rows whose forward rewrote the canonical state,
        or None if `attn_metadata` has no metadata for these layers."""
        layer = self.mixers[0]
        metadata = attn_metadata.get(layer.prefix)
        if metadata is None:
            return None
        return layer.replayssm_prefilling_rows(metadata, num_reqs)

    def reset_new_slots(
        self,
        *,
        idx_mapping: torch.Tensor | None,
        src_cols: torch.Tensor,
        dst_cols: torch.Tensor,
        num_reqs: int,
    ) -> None:
        """Reset the trackers of fresh physical slots in all groups.

        Run after the align pre-copy, which copies continuing slots' pages.
        """
        # Request trackers are reset on admission and survive page migration.
        if self.request_slots or num_reqs == 0:
            return
        _reset_new_replayssm_slots_kernel[(num_reqs, len(self.block_tables))](
            idx_mapping,
            src_cols,
            dst_cols,
            self.block_table_ptrs,
            self.tracker_ptrs,
            self.tracker_slot_strides,
            self.layer_offsets,
            self.num_layers,
            self.block_table_strides,
            PAD_SLOT_ID=NULL_BLOCK_ID,
            HAS_IDX_MAPPING=idx_mapping is not None,
        )

    def postprocess(
        self,
        *,
        idx_mapping: torch.Tensor | None,
        query_metadata: torch.Tensor,
        query_metadata_is_cumulative: bool,
        num_computed_tokens: torch.Tensor,
        num_computed_is_post_step: bool,
        num_accepted_tokens: torch.Tensor,
        is_prefilling: torch.Tensor,
        live_cols: torch.Tensor | None,
        num_reqs: int,
    ) -> None:
        """Commit all groups before publishing their canonical prefix states."""
        assert not self.request_slots or idx_mapping is not None
        if num_reqs == 0:
            return
        _postprocess_replayssm_kernel[(num_reqs, len(self.block_tables))](
            idx_mapping,
            query_metadata,
            num_computed_tokens,
            num_accepted_tokens,
            is_prefilling,
            live_cols,
            self.block_table_ptrs,
            self.tracker_ptrs,
            self.tracker_slot_strides,
            self.layer_offsets,
            self.src_slots_ptrs,
            self.dst_slots_ptrs,
            self.plan_ring_start,
            self.plan_flush_count,
            self.block_table_strides,
            self.num_layers,
            MAX_NUM_REQS=self.max_num_reqs,
            MAMBA_BLOCK_SIZE=self.mamba_block_size,
            LOGICAL_WINDOW=self.logical_window,
            RING_BUFFER_LEN=self.ring_buffer_len,
            PAD_SLOT_ID=NULL_BLOCK_ID,
            QUERY_METADATA_IS_CUMULATIVE=query_metadata_is_cumulative,
            NUM_COMPUTED_IS_POST_STEP=num_computed_is_post_step,
            HAS_IDX_MAPPING=idx_mapping is not None,
            MATERIALIZE_PREFIXES=self.materialize_prefixes,
            LIVE_COL_IS_ZERO=live_cols is None,
            REQUEST_SLOTS=self.request_slots,
        )
        if not self.materialize_prefixes:
            return
        _compact_replayssm_requests_kernel[(len(self.materializers),)](
            self.plan_flush_count,
            self.active_request_indices,
            num_reqs,
            MAX_NUM_REQS=self.max_num_reqs,
            BLOCK_SIZE=triton.next_power_of_2(self.max_num_reqs),
        )
        for materialize in self.materializers:
            materialize(num_reqs)


def _cuda_i64_ptrs(tensors: list[torch.Tensor]) -> torch.Tensor:
    return torch.tensor(
        [_reinterpret_u64_as_i64(t.data_ptr()) for t in tensors],
        dtype=torch.int64,
        device=tensors[0].device,
    )


def _cuda_i64_slot_strides(tensors: list[torch.Tensor]) -> torch.Tensor:
    return torch.tensor(
        [t.stride(0) for t in tensors],
        dtype=torch.int64,
        device=tensors[0].device,
    )
