from __future__ import annotations

import logging
from inspect import signature
from typing import Any, override

from compressed_tensors.quantization import QuantizationArgs, QuantizationStrategy
from akoya_vllm_miner.runtime.probe import emit_probe
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsScheme,
)

from akoya_vllm_miner.vllm.quantization.scheme import PearlScheme

LOG = logging.getLogger(__name__)


def _clone_parent_config_kwargs(parent_config: CompressedTensorsConfig) -> dict[str, Any]:
    supported = set(signature(CompressedTensorsConfig).parameters)
    values: dict[str, Any] = {
        "target_scheme_map": parent_config.target_scheme_map,
        "ignore": parent_config.ignore,
        "quant_format": parent_config.quant_format,
        "kv_cache_scheme": parent_config.kv_cache_scheme,
        "config": parent_config.config,
        "transform_config": getattr(parent_config, "transform_config", None),
        "total_num_heads": getattr(parent_config, "total_num_heads", None),
        "total_num_kv_heads": getattr(parent_config, "total_num_kv_heads", None),
    }
    optional_legacy_values = {
        "sparsity_scheme_map": getattr(parent_config, "sparsity_scheme_map", None),
        "sparsity_ignore_list": getattr(parent_config, "sparsity_ignore_list", None),
    }
    values.update(
        {
            name: value
            for name, value in optional_legacy_values.items()
            if name in supported and value is not None
        }
    )
    return {name: value for name, value in values.items() if name in supported}


class PearlConfig(CompressedTensorsConfig):
    @override
    def get_name(self) -> str:
        return "pearl"

    @override
    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "PearlConfig":
        emit_probe("pearl_config_from_config", quant_method=config.get("quant_method"))
        parent_config = CompressedTensorsConfig.from_config(config)
        return cls(**_clone_parent_config_kwargs(parent_config))

    @staticmethod
    def _is_supported_layer(
        weight_quant: QuantizationArgs | None,
        input_quant: QuantizationArgs | None,
        *,
        num_bits: int,
    ) -> bool:
        if weight_quant is None or input_quant is None:
            return False

        weight_strategy = (
            weight_quant.strategy == QuantizationStrategy.TENSOR.value
            or weight_quant.strategy == QuantizationStrategy.CHANNEL.value
        )
        return (
            weight_quant.num_bits == input_quant.num_bits == num_bits
            and weight_strategy
            and input_quant.strategy == QuantizationStrategy.TOKEN.value
            and not weight_quant.dynamic
            and input_quant.dynamic
            and weight_quant.symmetric
        )

    def _moe_quant_args(self) -> tuple[QuantizationArgs | None, QuantizationArgs | None]:
        for key in ("FusedMoE", "Linear"):
            scheme_dict = self.target_scheme_map.get(key)
            if scheme_dict:
                return scheme_dict.get("weights"), scheme_dict.get("input_activations")
        for scheme_dict in self.target_scheme_map.values():
            weight_quant = scheme_dict.get("weights")
            input_quant = scheme_dict.get("input_activations")
            if self._is_supported_layer(weight_quant, input_quant, num_bits=7):
                return weight_quant, input_quant
        return None, None

    @override
    def get_quant_method(
        self,
        layer,
        prefix: str,
    ) -> QuantizeMethodBase | None:
        from vllm.model_executor.layers.fused_moe import FusedMoE

        if isinstance(layer, FusedMoE):
            from akoya_vllm_miner.vllm.moe.method import PearlMoEMethod

            weight_quant, input_quant = self._moe_quant_args()
            if self._is_supported_layer(weight_quant, input_quant, num_bits=7):
                setattr(layer, "akoya_layer_name", prefix)
                emit_probe("pearl_moe_method_selected", layer_name=prefix)
                LOG.info("Akoya Pearl MoE mining layer detected for %s", prefix)
                return PearlMoEMethod(layer.moe_config)

        return super().get_quant_method(layer, prefix)

    @override
    def _get_scheme_from_parts(
        self,
        weight_quant: QuantizationArgs,
        input_quant: QuantizationArgs,
        format: str | None = None,
        layer_name: str | None = None,
    ) -> CompressedTensorsScheme:
        if self._is_supported_layer(weight_quant, input_quant, num_bits=7):
            emit_probe(
                "pearl_scheme_selected",
                layer_name=layer_name,
                weight_bits=weight_quant.num_bits,
                input_bits=input_quant.num_bits,
                mining_enabled=True,
            )
            LOG.info("Akoya Pearl mining layer detected for %s", layer_name)
            return PearlScheme(
                strategy=weight_quant.strategy,
                is_static_input_scheme=False,
                input_symmetric=input_quant.symmetric,
                mining_enabled=True,
                activation_bits=7,
            )

        if self._is_supported_layer(weight_quant, input_quant, num_bits=8):
            emit_probe(
                "pearl_scheme_selected",
                layer_name=layer_name,
                weight_bits=weight_quant.num_bits,
                input_bits=input_quant.num_bits,
                mining_enabled=False,
            )
            LOG.info("Akoya Pearl non-mining layer detected for %s", layer_name)
            return PearlScheme(
                strategy=weight_quant.strategy,
                is_static_input_scheme=False,
                input_symmetric=input_quant.symmetric,
                mining_enabled=False,
                activation_bits=8,
            )

        return super()._get_scheme_from_parts(weight_quant, input_quant, format, layer_name)
