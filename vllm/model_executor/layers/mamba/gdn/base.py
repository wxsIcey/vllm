# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from math import prod

import torch
from transformers import PreTrainedConfig

from vllm.config import (
    VllmConfig,
)
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.model_executor.custom_op import PluggableLayer
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
    create_conv_temporal_state_spec,
    is_conv_state_dim_first,
)
from vllm.model_executor.models.utils import extract_layer_index
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager
from vllm.v1.kv_cache_interface import (
    ComponentSpec,
    KVCacheLayerConfig,
    MambaSpec,
    MultiComponentSpec,
)


class GDNReplayRingSpec(MultiComponentSpec):
    @property
    def component_alignment(self) -> int:
        return 16


class GDNReplayRingCache(torch.nn.Module, AttentionLayerBase):
    """One D/K/G record per resident request, independent of State pages."""

    needs_attn_metadata = False
    kv_cache: tuple[torch.Tensor, ...]
    index_row: int
    batch_indices: torch.Tensor
    trackers: torch.Tensor

    def __init__(
        self,
        prefix: str,
        shapes: tuple[tuple[int, ...], ...],
        dtypes: tuple[torch.dtype, ...],
        vllm_config: VllmConfig,
    ) -> None:
        super().__init__()
        self.parent_name = prefix
        self.prefix = f"{prefix}.replay_ring"
        self.shapes = shapes
        self.dtypes = dtypes
        self.spec = GDNReplayRingSpec(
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
                    ("d", "k", "g"), shapes, dtypes, strict=True
                )
            ),
        )
        context = vllm_config.compilation_config.static_forward_context
        if self.prefix in context:
            raise ValueError(f"Duplicate layer name: {self.prefix}")
        context[self.prefix] = self

    def get_attn_backend(self) -> type[AttentionBackend]:
        from vllm.v1.attention.backends.gdn_attn import GDNAttentionBackend

        return GDNAttentionBackend

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        return CircularBufferManager.layer_config(self.spec)

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        parts = self.spec.split(kv_cache)
        views = []
        for (name, part), shape, dtype in zip(
            parts.items(), self.shapes, self.dtypes, strict=True
        ):
            if part.data_ptr() % 16 or part.stride(0) % 16:
                raise ValueError(f"{self.prefix}.{name}: misaligned ring block")
            # Only split the dense head payload. The slab sets the block stride.
            views.append(part.squeeze(2).view(dtype).unflatten(-1, shape[1:]))
        self.kv_cache = tuple(views)


class GatedDeltaNetAttention(PluggableLayer, MambaBase):
    """Base class for GatedDeltaNet attention layer."""

    def __init__(
        self,
        config: PreTrainedConfig,
        vllm_config: VllmConfig,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.prefix = prefix
        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tensor_model_parallel_rank()
        self.layer_idx = extract_layer_index(prefix)
        self.hidden_size = config.hidden_size
        self.activation = config.hidden_act
        self.layer_norm_epsilon = config.rms_norm_eps
        self.model_config = vllm_config.model_config
        self.cache_config = vllm_config.cache_config
        self.quant_config = vllm_config.quant_config
        self.speculative_config = vllm_config.speculative_config
        self.num_spec = (
            self.speculative_config.num_speculative_tokens
            if self.speculative_config
            else 0
        )

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> MambaSpec:
        spec = super().get_kv_cache_spec(vllm_config)
        if len(spec.shapes) != 2:
            return spec
        # The conv state is `Q | K | V`, `dim(Q) == dim(K)`, with `V` as long
        # as the `[v_heads, v_dim, k_dim]` temporal state's heads.
        conv, temporal = spec.shapes
        value = temporal[0] * temporal[1]
        key = (conv[0 if is_conv_state_dim_first() else 1] - value) // 2
        return create_conv_temporal_state_spec(spec, {"q": key, "k": key, "v": value})

    @property
    def mamba_type(self) -> MambaAttentionBackendEnum:
        return MambaAttentionBackendEnum.GDN_ATTN

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            self.model_config.dtype,
            self.cache_config.mamba_cache_dtype,
            self.cache_config.mamba_ssm_cache_dtype,
        )
