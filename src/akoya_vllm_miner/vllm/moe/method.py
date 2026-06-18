from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

import torch
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe import (
    FusedMoEActivationFormat,
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize import (
    MoEPrepareAndFinalizeNaiveDPEPModular,
    MoEPrepareAndFinalizeNoDPEPModular,
)
from vllm.model_executor.utils import set_weight_attrs

from akoya_vllm_miner.runtime.probe import emit_probe
from akoya_vllm_miner.vllm.mining_state import ensure_pinned_pool_at_least

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.layer import FusedMoE

LOG = logging.getLogger(__name__)

WEIGHT_DTYPE = torch.int8
SCALE_DTYPE = torch.float32
SMOOTH_SCALE_DTYPE = torch.bfloat16
SCALE_LAST_DIM = 1
QUANT_METHOD_CHANNEL = "channel"
W13_WEIGHT_SHARDS_WITH_ACT_AND_MUL = 2
W13_WEIGHT_SHARDS_WITHOUT_ACT_AND_MUL = 1
W13_SMOOTH_PROJ_HALVES = 2
W13_SMOOTH_SHARED_EXPERT_INDEX = 0
MOE_POW_HEADER_POOL_DEPTH = 16


def _tp_rank() -> int:
    try:
        from vllm.distributed import get_tensor_model_parallel_rank

        return int(get_tensor_model_parallel_rank())
    except Exception:
        return 0


def _load_w2_smooth_quant_scale(
    param: torch.nn.Parameter,
    loaded_weight: torch.Tensor,
    weight_name: str,
    *,
    shard_id: str,
    expert_id: int,
    return_success: bool = False,
    **_: object,
) -> bool | None:
    del weight_name
    if shard_id != "w2":
        return False if return_success else None
    data = param.data
    local_size = int(data.shape[1])
    start = local_size * _tp_rank()
    if loaded_weight.ndim == 0 or loaded_weight.shape[0] <= start:
        return False if return_success else None
    size = min(local_size, int(loaded_weight.shape[0]) - start)
    data[expert_id, :size].copy_(loaded_weight.narrow(0, start, size))
    if size < local_size:
        data[expert_id, size:].fill_(1)
    return True if return_success else None


class PearlMoEMethod(FusedMoEMethodBase):
    def __init__(self, moe_config: FusedMoEConfig):
        super().__init__(moe_config)

    @classmethod
    def from_config(cls, moe_config: FusedMoEConfig) -> "PearlMoEMethod":
        return cls(moe_config)

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        del params_dtype
        w13_num_shards = (
            W13_WEIGHT_SHARDS_WITH_ACT_AND_MUL
            if self.moe.is_act_and_mul
            else W13_WEIGHT_SHARDS_WITHOUT_ACT_AND_MUL
        )

        w13_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                w13_num_shards * intermediate_size_per_partition,
                hidden_size,
                dtype=WEIGHT_DTYPE,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)

        w2_weight = torch.nn.Parameter(
            torch.empty(num_experts, hidden_size, intermediate_size_per_partition, dtype=WEIGHT_DTYPE),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)

        w13_weight_scale = torch.nn.Parameter(
            torch.ones(
                num_experts,
                w13_num_shards * intermediate_size_per_partition,
                SCALE_LAST_DIM,
                dtype=SCALE_DTYPE,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_scale", w13_weight_scale)

        w2_weight_scale = torch.nn.Parameter(
            torch.ones(num_experts, hidden_size, SCALE_LAST_DIM, dtype=SCALE_DTYPE),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight_scale", w2_weight_scale)

        extra_weight_attrs.update({"quant_method": QUANT_METHOD_CHANNEL})
        set_weight_attrs(w13_weight_scale, extra_weight_attrs)
        set_weight_attrs(w2_weight_scale, extra_weight_attrs)

        smooth_attrs = dict(extra_weight_attrs)
        w2_smooth_attrs = dict(smooth_attrs)
        w2_smooth_attrs["weight_loader"] = _load_w2_smooth_quant_scale
        w2_smooth_quant_scale = torch.nn.Parameter(
            torch.ones(num_experts, intermediate_size_per_partition, dtype=SMOOTH_SCALE_DTYPE),
            requires_grad=False,
        )
        layer.register_parameter("w2_smooth_quant_scale", w2_smooth_quant_scale)
        set_weight_attrs(w2_smooth_quant_scale, w2_smooth_attrs)

        w13_smooth_quant_scale = torch.nn.Parameter(
            torch.ones(num_experts, 2 * hidden_size, dtype=SMOOTH_SCALE_DTYPE),
            requires_grad=False,
        )
        layer.register_parameter("w13_smooth_quant_scale", w13_smooth_quant_scale)
        set_weight_attrs(w13_smooth_quant_scale, smooth_attrs)

        layer.w13_input_scale = None
        layer.w2_input_scale = None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        w13_smooth = getattr(layer, "w13_smooth_quant_scale", None)
        if w13_smooth is not None:
            half = w13_smooth.shape[1] // W13_SMOOTH_PROJ_HALVES
            w13_smooth.data[:, half:] = w13_smooth.data[:, :half]
            src = W13_SMOOTH_SHARED_EXPERT_INDEX
            if w13_smooth.shape[0] > src + 1:
                w13_smooth.data[src + 1 :] = w13_smooth.data[src : src + 1]

        num_experts = layer.w13_weight.shape[0]
        ensure_pinned_pool_at_least(num_experts * MOE_POW_HEADER_POOL_DEPTH)
        if os.getenv("AKOYA_VLLM_DEBUG_MOE_LOAD", "").lower() in {"1", "true", "yes", "on"}:
            w2_smooth = getattr(layer, "w2_smooth_quant_scale", None)
            emit_probe(
                "moe_weights_loaded",
                tp_rank=_tp_rank(),
                w13_weight_shape=tuple(layer.w13_weight.shape),
                w2_weight_shape=tuple(layer.w2_weight.shape),
                w13_scale_shape=tuple(layer.w13_weight_scale.shape),
                w2_scale_shape=tuple(layer.w2_weight_scale.shape),
                w13_smooth_shape=tuple(w13_smooth.shape) if w13_smooth is not None else None,
                w2_smooth_shape=tuple(w2_smooth.shape) if w2_smooth is not None else None,
                w2_smooth_first_min=(
                    float(w2_smooth[0].float().min().item()) if w2_smooth is not None else None
                ),
                w2_smooth_first_max=(
                    float(w2_smooth[0].float().max().item()) if w2_smooth is not None else None
                ),
                w2_smooth_last_min=(
                    float(w2_smooth[-1].float().min().item()) if w2_smooth is not None else None
                ),
                w2_smooth_last_max=(
                    float(w2_smooth[-1].float().max().item()) if w2_smooth is not None else None
                ),
            )
        self._setup_kernel(layer)

    def get_fused_moe_quant_config(self, layer: torch.nn.Module) -> FusedMoEQuantConfig | None:
        return FusedMoEQuantConfig.make(
            quant_dtype=None,
            per_act_token_quant=True,
            per_out_ch_quant=True,
            w1_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
        )

    def _setup_kernel(self, layer: torch.nn.Module) -> None:
        from akoya_vllm_miner.vllm.moe.experts import PearlMoEExperts

        self.moe_quant_config = self.get_fused_moe_quant_config(layer)
        prepare_finalize = (
            MoEPrepareAndFinalizeNaiveDPEPModular()
            if getattr(layer, "expert_map", None) is not None
            else MoEPrepareAndFinalizeNoDPEPModular()
        )
        experts = PearlMoEExperts(
            moe_config=self.moe,
            quant_config=self.moe_quant_config,
            layer=layer,
        )
        self.moe_kernel = mk.FusedMoEKernel(
            prepare_finalize=prepare_finalize,
            fused_experts=experts,
        )
        LOG.info("Using Akoya PearlMoEExperts for MoE layer")

    def apply(
        self,
        layer: "FusedMoE",
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts=None,
        shared_experts_input: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        del shared_experts
        assert self.moe_kernel is not None, "PearlMoEMethod.apply called before setup"
        return self.moe_kernel.apply(
            hidden_states=x,
            w1=layer.w13_weight,
            w2=layer.w2_weight,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=layer.activation,
            global_num_experts=layer.global_num_experts,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            expert_map=layer.expert_map,
            shared_experts_input=shared_experts_input,
        )

    def select_gemm_impl(
        self,
        prepare_finalize: mk.FusedMoEPrepareAndFinalizeModular,
        layer: torch.nn.Module,
    ) -> mk.FusedMoEExpertsModular:
        if prepare_finalize.activation_format == FusedMoEActivationFormat.BatchedExperts:
            raise NotImplementedError("BatchedExperts activation format is not supported for PearlMoE")
        from akoya_vllm_miner.vllm.moe.experts import PearlMoEExperts

        return PearlMoEExperts(
            moe_config=self.moe,
            quant_config=self.moe_quant_config,
            layer=layer,
        )
