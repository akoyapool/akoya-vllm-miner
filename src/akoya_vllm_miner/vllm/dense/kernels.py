from __future__ import annotations

import logging
import os
from typing import override

import torch
from vllm.model_executor.kernels.linear.scaled_mm import (
    Int8ScaledMMLinearKernel,
    Int8ScaledMMLinearLayerConfig,
)
from vllm.model_executor.layers.quantization.utils import replace_parameter
from vllm.model_executor.layers.quantization.utils.w8a8_utils import convert_to_channelwise
from vllm.platforms import current_platform

from akoya_vllm_miner.progress import RUNTIME_COUNTERS
from akoya_vllm_miner.runtime.probe import emit_probe
from akoya_vllm_miner.runtime.useful_gemm import prewarm_useful_graph_op_for_layer

from akoya_vllm_miner.vllm.config import config
from akoya_vllm_miner.vllm.dense.gemm_operators import pearl_gemm_vanilla
from akoya_vllm_miner.vllm.dense.graph_ops import akoya_useful_linear, dtype_code
from akoya_vllm_miner.vllm.mining_state import get_async_manager
from .quantization_operators import (
    quant_7bit,
    quant_7bit_smooth,
    quant_8bit,
    quant_8bit_smooth,
)

LOG = logging.getLogger(__name__)
_FIRST_APPLY_LOGGED = False
_FIRST_ELIGIBLE_LOGGED = False
_FIRST_LAYER_SKIP_LOGGED = False


def _torch_is_compiling() -> bool:
    compiler = getattr(torch, "compiler", None)
    is_compiling = getattr(compiler, "is_compiling", None)
    if is_compiling is not None:
        return bool(is_compiling())
    dynamo = getattr(torch, "_dynamo", None)
    is_compiling = getattr(dynamo, "is_compiling", None)
    return bool(is_compiling()) if is_compiling is not None else False


def _mine_during_compile_enabled() -> bool:
    return os.getenv("AKOYA_VLLM_MINE_DURING_COMPILE", "").lower() in {"1", "true", "yes"}


def _layer_name(layer: torch.nn.Module) -> str:
    return getattr(layer, "prefix", None) or getattr(layer, "name", None) or layer.__class__.__name__


def _layer_pattern_matches(layer_name: str, pattern: str) -> bool:
    if pattern == "*":
        return True
    if "*" not in pattern:
        return layer_name == pattern
    parts = pattern.split("*")
    position = 0
    if parts[0]:
        if not layer_name.startswith(parts[0]):
            return False
        position = len(parts[0])
    for part in parts[1:-1]:
        if not part:
            continue
        next_position = layer_name.find(part, position)
        if next_position < 0:
            return False
        position = next_position + len(part)
    tail = parts[-1]
    if tail:
        return layer_name.endswith(tail) and layer_name.find(tail, position) >= position
    return True


def _layer_matches_configured_filter(layer_name: str) -> bool:
    configured_ids = os.getenv("AKOYA_VLLM_LAYER_IDS", "").strip()
    configured_patterns = os.getenv("AKOYA_VLLM_LAYER_PATTERNS", "").strip()
    if not configured_ids and not configured_patterns:
        return True
    layer_ids = {value.strip() for value in configured_ids.split(",") if value.strip()}
    if "*" in layer_ids or layer_name in layer_ids:
        return True
    patterns = [value.strip() for value in configured_patterns.split(",") if value.strip()]
    return any(_layer_pattern_matches(layer_name, pattern) for pattern in patterns)


def _layer_is_mining_eligible(layer_name: str) -> bool:
    if os.getenv("AKOYA_VLLM_POOL_ENABLED", "").lower() not in {"1", "true", "yes"}:
        return False
    return _layer_matches_configured_filter(layer_name)


def _debug_sync_cuda(label: str, **fields: object) -> None:
    if os.getenv("AKOYA_VLLM_DEBUG_SYNC_CUDA", "").lower() not in {"1", "true", "yes"}:
        return
    if not torch.cuda.is_available():
        return
    try:
        torch.cuda.synchronize()
    except Exception as exc:
        emit_probe("cuda_sync_failed", label=label, error=str(exc), **fields)
        raise RuntimeError(f"CUDA sync failed after {label}: {exc}") from exc


class PearlKernel(Int8ScaledMMLinearKernel):
    def __init__(
        self,
        c: Int8ScaledMMLinearLayerConfig,
        layer_param_names: list[str],
        mining_enabled: bool = True,
        activation_bits: int = 7,
    ) -> None:
        super().__init__(c=c, layer_param_names=layer_param_names)
        self.mining_enabled = mining_enabled
        if activation_bits not in (7, 8):
            raise ValueError("PearlKernel activation_bits must be 7 or 8")
        self.activation_bits = int(activation_bits)
        emit_probe("pearl_kernel_constructed", mining_enabled=self.mining_enabled)
        LOG.info("Akoya PearlKernel constructed mining_enabled=%s", self.mining_enabled)
        self.w_q_name = layer_param_names[0]
        self.w_s_name = layer_param_names[1]
        self.i_s_name = layer_param_names[2]
        self.i_zp_name = layer_param_names[3]
        self.azp_adj_name = layer_param_names[4]

    @classmethod
    def get_min_capability(cls) -> int:
        return 8

    @override
    @classmethod
    def can_implement(cls, c: Int8ScaledMMLinearLayerConfig) -> tuple[bool, str | None]:
        del c
        if not current_platform.is_cuda():
            return False, "PearlKernel requires CUDA."
        return True, None

    def _quantize_activation(
        self,
        x: torch.Tensor,
        smooth_scale: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        activation_bits = int(getattr(self, "activation_bits", 7))
        if activation_bits == 7:
            if smooth_scale is not None:
                return quant_7bit_smooth(x, smooth_scale=smooth_scale)
            return quant_7bit(x)
        if smooth_scale is not None:
            return quant_8bit_smooth(x, smooth_scale=smooth_scale)
        return quant_8bit(x)

    @override
    @classmethod
    def is_supported(cls, compute_capability: int | None = None) -> tuple[bool, str | None]:
        if compute_capability is None:
            if not current_platform.is_cuda():
                return False, "PearlKernel requires CUDA."
            compute_capability = current_platform.get_device_capability()[0]
        if compute_capability < cls.get_min_capability():
            return (
                False,
                f"PearlKernel requires compute capability >= {cls.get_min_capability()}, got {compute_capability}.",
            )
        return True, None

    @override
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        weight = getattr(layer, self.w_q_name)
        replace_parameter(
            layer,
            self.w_q_name,
            torch.nn.Parameter(weight.data, requires_grad=False),
        )

        is_fused_module = len(layer.logical_widths) > 1
        weight_scale = getattr(layer, self.w_s_name)
        if is_fused_module and not self.config.is_channelwise:
            weight_scale = convert_to_channelwise(weight_scale, layer.logical_widths)
        replace_parameter(
            layer,
            self.w_s_name,
            torch.nn.Parameter(weight_scale.data, requires_grad=False),
        )

        if not self.config.input_symmetric:
            raise NotImplementedError("Only symmetric input quantization is supported")

        if self.config.is_static_input_scheme:
            input_scale = getattr(layer, self.i_s_name)
            replace_parameter(
                layer,
                self.i_s_name,
                torch.nn.Parameter(input_scale.max(), requires_grad=False),
            )
            setattr(layer, self.i_zp_name, None)
        else:
            setattr(layer, self.i_s_name, None)
            setattr(layer, self.i_zp_name, None)

        setattr(layer, self.azp_adj_name, None)
        if hasattr(layer, "smooth_quant_scale"):
            scale = layer.smooth_quant_scale
            if scale is not None and not isinstance(scale, torch.nn.Parameter):
                layer.smooth_quant_scale = torch.nn.Parameter(scale.data, requires_grad=False)
        layer_name = str(_layer_name(layer))
        if (
            self.mining_enabled
            and _layer_is_mining_eligible(layer_name)
            and os.getenv("AKOYA_VLLM_PREWARM_USEFUL_GRAPH_OP", "1").lower() in {"1", "true", "yes", "on"}
        ):
            prewarm_useful_graph_op_for_layer(
                torch=torch,
                layer_id=layer_name,
                weight=getattr(layer, self.w_q_name),
            )

    @override
    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        global _FIRST_APPLY_LOGGED, _FIRST_ELIGIBLE_LOGGED, _FIRST_LAYER_SKIP_LOGGED
        del bias
        w_q, w_s, _, _, _ = self._get_layer_params(layer)
        smooth_scale = getattr(layer, "smooth_quant_scale", None)
        if _torch_is_compiling():
            layer_name = str(_layer_name(layer))
            m, k, n = x.shape[0], x.shape[1], w_q.shape[0]
            if (
                _mine_during_compile_enabled()
                and _layer_is_mining_eligible(layer_name)
                and config.should_use_noisy_gemm(m, n, k)
                and not config.settings.no_mining
            ):
                x_q, x_s, _ = self._quantize_activation(x, smooth_scale)
                return akoya_useful_linear(
                    x_q.contiguous(),
                    w_q.contiguous(),
                    x_s.squeeze(-1).contiguous(),
                    w_s.squeeze(-1).contiguous(),
                    layer_name,
                    dtype_code(x.dtype),
                )
            x_q, x_s, _ = self._quantize_activation(x, smooth_scale)
            result = pearl_gemm_vanilla(
                x_q.contiguous(),
                w_q.contiguous(),
                scale_a=x_s.squeeze(-1),
                scale_b=w_s.squeeze(-1),
                out_dtype=x.dtype,
            )
            _debug_sync_cuda(
                "akoya_return_compile_vanilla_result",
                layer=_layer_name(layer),
                result_shape=tuple(result.shape),
            )
            return result
        layer_name = _layer_name(layer)

        if self.mining_enabled:
            RUNTIME_COUNTERS.increment("akoya_vllm_pearl_kernel_apply_total")
            if not _FIRST_APPLY_LOGGED:
                _FIRST_APPLY_LOGGED = True
                emit_probe(
                    "pearl_kernel_apply",
                    layer=layer_name,
                    x_shape=tuple(x.shape),
                    weight_shape=tuple(w_q.shape),
                )
                LOG.info(
                    "Akoya PearlKernel apply reached layer=%s x_shape=%s weight_shape=%s",
                    layer_name,
                    tuple(x.shape),
                    tuple(w_q.shape),
                )
            m, k, n = x.shape[0], x.shape[1], w_q.shape[0]
            if not _layer_is_mining_eligible(layer_name):
                RUNTIME_COUNTERS.increment("akoya_vllm_pearl_kernel_skipped_total")
                if not _FIRST_LAYER_SKIP_LOGGED:
                    _FIRST_LAYER_SKIP_LOGGED = True
                    emit_probe("pearl_kernel_layer_skipped", layer=layer_name)
                    LOG.info("Akoya PearlKernel skipped non-mining layer=%s", layer_name)
                x_q, x_s, _ = self._quantize_activation(x, smooth_scale)
                result = pearl_gemm_vanilla(
                    x_q.contiguous(),
                    w_q.contiguous(),
                    scale_a=x_s.squeeze(-1),
                    scale_b=w_s.squeeze(-1),
                    out_dtype=x.dtype,
                )
                _debug_sync_cuda(
                    "akoya_return_skipped_vanilla_result",
                    layer=layer_name,
                    result_shape=tuple(result.shape),
                )
                return result
            if config.should_use_noisy_gemm(m, n, k) and not config.settings.no_mining:
                _debug_sync_cuda(
                    "akoya_before_quant_7bit",
                    layer=layer_name,
                    x_shape=tuple(x.shape),
                    weight_shape=tuple(w_q.shape),
                )
                x_q, x_s, _ = self._quantize_activation(x, smooth_scale)
                _debug_sync_cuda(
                    "akoya_after_quant_7bit",
                    layer=layer_name,
                    x_shape=tuple(x.shape),
                    weight_shape=tuple(w_q.shape),
                )
                RUNTIME_COUNTERS.increment("akoya_vllm_pearl_kernel_eligible_total")
                if not _FIRST_ELIGIBLE_LOGGED:
                    _FIRST_ELIGIBLE_LOGGED = True
                    emit_probe("pearl_kernel_eligible", m=m, n=n, k=k)
                    LOG.info(
                        "Akoya PearlKernel useful GEMM eligible m=%s n=%s k=%s",
                        m,
                        n,
                        k,
                    )
                useful_result = akoya_useful_linear(
                    x_q.contiguous(),
                    w_q.contiguous(),
                    x_s.squeeze(-1).contiguous(),
                    w_s.squeeze(-1).contiguous(),
                    str(layer_name),
                    dtype_code(x.dtype),
                )
                _debug_sync_cuda(
                    "akoya_return_useful_result",
                    layer=layer_name,
                    result_shape=tuple(useful_result.shape),
                )
                return useful_result
            RUNTIME_COUNTERS.increment("akoya_vllm_pearl_kernel_skipped_total")
            x_q, x_s, _ = self._quantize_activation(x, smooth_scale)

        else:
            x_q, x_s, _ = self._quantize_activation(x, smooth_scale)

        result = pearl_gemm_vanilla(
            x_q.contiguous(),
            w_q.contiguous(),
            scale_a=x_s.squeeze(-1),
            scale_b=w_s.squeeze(-1),
            out_dtype=x.dtype,
        )
        _debug_sync_cuda(
            "akoya_return_vanilla_result",
            layer=layer_name,
            result_shape=tuple(result.shape),
        )
        return result
