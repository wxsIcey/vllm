# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3.5 GDN replay rings in the shared KV block pool."""

from math import prod

import torch

from vllm.config import VllmConfig, get_layers_from_vllm_config, set_current_vllm_config
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
)
from vllm.v1.kv_cache_interface import (
    ComponentSpec,
    KVCacheLayerConfig,
    MultiComponentSpec,
)
from vllm.v1.kv_cache_layout import KVCacheLayout


class QwenGDNCacheMixin:
    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[torch.dtype, ...]:
        cache = vllm_config.cache_config
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            vllm_config.model_config.dtype,
            cache.mamba_cache_dtype,
            cache.mamba_ssm_cache_dtype,
            cache.use_replayssm and not vllm_config.use_packed_gdn_replay,
        )

    @classmethod
    def get_mamba_state_shape_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[tuple[int, ...], ...]:
        hf = vllm_config.model_config.hf_text_config
        cache = vllm_config.cache_config
        return MambaStateShapeCalculator.gated_delta_net_state_shape(
            vllm_config.parallel_config.tensor_parallel_size,
            hf.linear_num_key_heads,
            hf.linear_num_value_heads,
            hf.linear_key_head_dim,
            hf.linear_value_head_dim,
            hf.linear_conv_kernel_dim,
            vllm_config.num_speculative_tokens,
            cache.replayssm_buffer_len
            if cache.use_replayssm and not vllm_config.use_packed_gdn_replay
            else None,
        )

    @staticmethod
    def get_packed_hybrid_block_size(
        vllm_config: VllmConfig,
        attn_bytes_per_token: int,
        state_bytes: int,
        alignment: int,
    ) -> int | None:
        if not vllm_config.use_packed_gdn_replay:
            return None
        from vllm.model_executor.layers.attention import Attention
        from vllm.v1.worker.utils import customize_layer_config

        rings = get_layers_from_vllm_config(vllm_config, GDNReplayRing)
        # Include draft pages only when they share the target's full-attention row.
        attention = {}
        with set_current_vllm_config(vllm_config):
            for name, layer in get_layers_from_vllm_config(
                vllm_config, Attention
            ).items():
                if layer.kv_sharing_target_layer_name:
                    continue
                config = layer.get_kv_cache_config(vllm_config)
                if config is not None:
                    attention[name] = customize_layer_config(
                        layer.get_attn_backend(), config, name
                    )
        return packed_gdn_block_size(
            attention,
            sum(ring.spec.page_size_bytes for ring in rings.values()),
            state_bytes,
            attn_bytes_per_token,
            alignment,
            vllm_config.cache_config.block_size,
        )


def packed_gdn_block_size(
    attention: dict[str, KVCacheLayerConfig],
    ring_bytes: int,
    state_bytes: int,
    attn_bytes_per_token: int,
    alignment: int,
    block_size_floor: int,
) -> int:
    from vllm.v1.core.kv_cache_planning import can_share_block_table

    if not (
        ring_bytes
        and attention
        and can_share_block_table(attention)
        and all(
            lc.manager_cls is FullAttentionManager
            and lc.spec.page_size_bytes == attn_bytes_per_token * lc.spec.block_size
            for lc in attention.values()
        )
    ):
        raise ValueError(
            "Packed GDN replay requires one homogeneous full-attention group"
        )
    row_bytes = len(attention) * attn_bytes_per_token
    minimum = cdiv(max(ring_bytes, state_bytes), row_bytes)
    return round_up(max(minimum, block_size_floor), alignment)


class _RingSpec(MultiComponentSpec):
    @property
    def component_alignment(self) -> int:
        return 16


class _RingMetadataBuilder(AttentionMetadataBuilder[torch.Tensor]):
    _cudagraph_support = AttentionCGSupport.ALWAYS

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> torch.Tensor:
        table = common_attn_metadata.block_table_tensor
        assert table.shape[1] == 1
        return table[:, 0]


class _RingBackend(AttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "GDN_REPLAY_RING"

    @staticmethod
    def get_builder_cls() -> type[_RingMetadataBuilder]:
        return _RingMetadataBuilder

    @classmethod
    def is_ssm(cls) -> bool:
        return True

    @classmethod
    def supports_device_cpu_query_lens_mismatch(cls) -> bool:
        return True

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        return KVCacheLayout.BLNHC, KVCacheLayout.BLHNC


class GDNReplayRing(AttentionLayerBase):
    """One head-major D/K/G ring per block, independent of token page size."""

    def __init__(
        self,
        config: VllmConfig,
        prefix: str,
        local_k_heads: int,
        state_shape: tuple[int, ...],
        state_dtype: torch.dtype,
    ) -> None:
        self.shapes = MambaStateShapeCalculator.gdn_replay_shapes(
            local_k_heads,
            state_shape,
            config.cache_config.replayssm_buffer_len,
            config.num_speculative_tokens,
        )
        self.dtypes = MambaStateDtypeCalculator.gdn_replay_dtypes(state_dtype)
        # A single logical state keeps the scheduler LCM independent of the
        # physical ring length (including speculative rows).
        self.spec = _RingSpec(
            block_size=1,
            block_stride_alignment=16,
            component_specs=tuple(
                (
                    name,
                    ComponentSpec(
                        block_size=1,
                        num_heads=shape[0],
                        state_content_bytes=prod(shape[1:]) * dtype.itemsize,
                    ),
                )
                for name, shape, dtype in zip(
                    "dkg", self.shapes, self.dtypes, strict=True
                )
            ),
        )
        self.prefix = f"{prefix}.replay_ring"
        context = config.compilation_config.static_forward_context
        if self.prefix in context:
            raise ValueError(f"Duplicate layer name: {self.prefix}")
        context[self.prefix] = self

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        return CircularBufferManager.layer_config(self.spec)

    def get_attn_backend(self) -> type[AttentionBackend]:
        return _RingBackend

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        self.kv_cache = tuple(
            view.view(dtype).view(len(view), *shape)
            for view, dtype, shape in zip(
                self.spec.split(kv_cache).values(),
                self.dtypes,
                self.shapes,
                strict=True,
            )
        )
