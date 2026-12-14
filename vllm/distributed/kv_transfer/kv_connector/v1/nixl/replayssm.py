# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Import materialized GDN checkpoints into ReplaySSM pages."""

from collections import defaultdict
from typing import TYPE_CHECKING

import torch

from vllm.config.mamba import MambaBackendEnum
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    GdnTransferSpec,
    NixlAgentMetadata,
)
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import MambaSpec

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
        NixlBaseConnectorWorker,
        RegionPair,
    )


def replayssm_transfer_unsupported_reason(config: "VllmConfig") -> str | None:
    kv = config.kv_transfer_config
    assert kv is not None
    cache = config.cache_config
    if (
        kv.kv_role != ("kv_consumer" if cache.use_replayssm else "kv_producer")
        or kv.kv_connector_module_path is not None
        or kv.kv_connector not in ("NixlConnector", "NixlPullConnector")
        or kv.get_from_extra_config("transfer_mode", "pull") != "pull"
        or kv.get_from_extra_config("bidirectional_kv_xfer", False)
    ):
        return (
            "requires one-way NIXL Pull from a plain producer to a ReplaySSM consumer"
        )

    if config.model_config is None or config.model_config.architecture not in (
        "Qwen3_5ForCausalLM",
        "Qwen3_5MoeForCausalLM",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
    ):
        return "requires Qwen3.5/3.6 GDN"
    spec = config.speculative_config
    if (
        spec is None
        or spec.method != "mtp"
        or config.num_speculative_tokens != 3
        or spec.enable_adaptive_verification
        or spec.uses_dynamic_speculative_decoding()
        or spec.prefill_skip_draft_verification
        or spec.prefill_context_kv_only
    ):
        return "requires fixed MTP with 3 speculative tokens and full verification"
    if cache.use_replayssm and cache.replayssm_buffer_len != 16:
        return "requires --replayssm-buffer-len 16"
    if (
        config.mamba_config.backend != MambaBackendEnum.TRITON
        or config.mamba_config.enable_stochastic_rounding
        or cache.mamba_ssm_cache_dtype not in ("auto", "float32")
    ):
        return "requires Triton and FP32 SSM state without stochastic rounding"
    parallel = config.parallel_config
    if (
        parallel.pipeline_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or parallel.use_ubatching
    ):
        return "requires PP=PCP=DCP=1 without microbatching"
    if (
        config.scheduler_config.disable_hybrid_kv_cache_manager
        or kv.kv_buffer_device != "cuda"
        or kv.enable_kv_checksum
        or kv.enable_permute_local_kv
        or kv.kv_load_failure_policy != "fail"
        or not kv.get_from_extra_config("enforce_handshake_compat", True)
    ):
        return (
            "requires HMA, direct GPU transfers, handshake checks and fail policy "
            "with checksum and layout permutation disabled"
        )
    return None


def gdn_transfer_spec(worker: "NixlBaseConnectorWorker") -> GdnTransferSpec | None:
    """Validate final allocations. Ordinary producers may serve other consumers."""
    config = worker.vllm_config
    cache = config.cache_config
    replay = cache.use_replayssm
    if cache.use_kda_recoverssm or (not replay and not worker._has_mamba):
        return None
    reason = replayssm_transfer_unsupported_reason(config)
    if reason:
        if replay:
            raise ValueError(f"NIXL ReplaySSM {reason}")
        return None

    from vllm.model_executor.layers.mamba.mamba_utils import (
        GDN_REPLAYSSM_LOCAL_STATES,
        ConvComponentSpec,
    )
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager

    groups = worker.kv_cache_config.transfer_groups
    local_states = GDN_REPLAYSSM_LOCAL_STATES if replay else ()
    local_dtypes = (
        (torch.float32, torch.float32, torch.float32, torch.int32) if replay else ()
    )
    states = {}
    for name, spec in worker._layer_specs.items():
        if not isinstance(spec, MambaSpec):
            continue
        group = worker.kv_cache_config.transfer_group_index_by_layer[name]
        params = groups[group].manager_config.params
        conv = spec.components.get("conv")
        if (
            spec.mamba_type != MambaAttentionBackendEnum.GDN_ATTN
            or spec.tp_replicated
            or not isinstance(conv, ConvComponentSpec)
            or not conv.dim_first
            or not isinstance(params, MambaManager.Params)
            or params.num_speculative_blocks != (0 if replay else 3)
            or params.enable_prefix_caching != cache.enable_prefix_caching
            or len(spec.shapes) != 2 + len(local_states)
            or spec.dtypes[1:] != (torch.float32, *local_dtypes)
            or (replay and spec.shapes[-1] != (2,))
            or tuple(spec.components) != ("conv", "temporal", *local_states)
            or name not in worker._layer_views
            or set(worker._layer_views[name][0])
            != {"conv/q", "conv/k", "conv/v", "temporal"}
        ):
            if replay:
                raise ValueError(
                    f"Invalid DS GDN ReplaySSM page or scratch slots for {name}"
                )
            return None
        states[name] = tuple(
            (shape, str(dtype))
            for shape, dtype in zip(spec.shapes[:2], spec.dtypes[:2], strict=True)
        )
    if not states or worker.use_host_buffer or worker.device_type != "cuda":
        if replay:
            raise ValueError("ReplaySSM requires GPU-direct GDN pages")
        return None
    assert config.model_config is not None
    return GdnTransferSpec(
        architecture=config.model_config.architecture,
        tp_size=worker.transfer_tp_size,
        prefix_caching=cache.enable_prefix_caching,
        checkpoint_backoff=bool(
            worker.kv_transfer_config.get_from_extra_config(
                "mamba_checkpoint_backoff", False
            )
        ),
        block_sizes=tuple(g.block_size for g in groups),
        states=states,
    )


def validate_gdn_producer(
    worker: "NixlBaseConnectorWorker",
    remote: NixlAgentMetadata,
    pairs: list["RegionPair"],
    tp_size: int,
    pp_size: int,
) -> None:
    if remote.gdn_producer is None or remote.gdn_producer != worker._gdn_spec:
        raise ValueError(
            "ReplaySSM requires a plain NIXL GDN producer with matching MTP, "
            "state shapes/dtypes, block sizes and prefix caching settings"
        )
    if (
        tp_size != worker.transfer_tp_size
        or pp_size != 1
        or remote.dcp_size != 1
        or remote.pcp_size != 1
        or remote.block_size != worker.block_size
        or remote.kv_cache_layout != worker.transfer_kv_cache_layout
        or remote.physical_blocks_per_group != worker._physical_blocks_per_group
        or remote.layer_group_ids
        != worker.kv_cache_config.transfer_group_index_by_layer
        or remote.layer_meta_tensors.keys() != worker._layer_views.keys()
    ):
        raise ValueError(
            "ReplaySSM requires matching NIXL parallelism, groups and layout"
        )
    for peer, local, _ in pairs:
        if (
            remote.block_lens[peer] != worker.block_len_per_layer[local]
            or remote.region_mem_types is None
            or remote.region_mem_types[peer] != worker.region_mem_types[local]
            or remote.block_strides[peer] != worker.block_stride_per_layer[local]
            or set(remote.region_members[peer]) != set(worker.region_members[local])
        ):
            raise ValueError("ReplaySSM requires matching physical pages and strides")
    for name, (views, _) in worker._layer_views.items():
        peer_views = remote.layer_meta_tensors[name]
        # Cache capacities can differ. Compare one block, including its stride.
        if peer_views.keys() != views.keys() or any(
            offset != views[key].storage_offset()
            or not shape
            or shape[0] <= 0
            or shape[1:] != views[key].shape[1:]
            or strides != views[key].stride()
            for key, (offset, shape, strides) in peer_views.items()
        ):
            raise ValueError(f"Incompatible ReplaySSM transfer views for {name}")


class ImportedGdnTrackers:
    """Tracker views into the registered physical pages, by transfer group."""

    def __init__(self, worker: "NixlBaseConnectorWorker", spec: GdnTransferSpec):
        self.by_group: dict[int, list[torch.Tensor]] = defaultdict(list)
        for name in spec.states:
            layer = worker._layer_specs[name]
            assert isinstance(layer, MambaSpec)
            group = worker.kv_cache_config.transfer_group_index_by_layer[name]
            trackers = layer.split_states(worker.device_kv_caches[name])[-1]
            self.by_group[group].append(trackers)

    def reset(self, imports: dict[int, set[int]]) -> None:
        if not imports:
            return
        for group, slots in imports.items():
            trackers = self.by_group[group]
            device = trackers[0].device
            indices = torch.tensor(
                list(slots),
                dtype=torch.long,
                device="cpu",
                pin_memory=device.type == "cuda",
            ).to(device, non_blocking=True)
            for tracker in trackers:
                tracker.index_fill_(0, indices, 0)
        # Completion may be polled on a different stream from the first verify.
        if device.type == "cuda":
            done = torch.cuda.Event()
            done.record()
            with gpu_sync_allowed():
                done.synchronize()
