from __future__ import annotations

import logging
from collections.abc import Callable
from typing import override

import torch
from akoya_vllm_miner.runtime.probe import emit_probe
from compressed_tensors.quantization import QuantizationStrategy
from vllm.model_executor.kernels.linear.scaled_mm import Int8ScaledMMLinearLayerConfig
from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsScheme,
)
from vllm.model_executor.parameter import (
    BasevLLMParameter,
    ChannelQuantScaleParameter,
    ModelWeightParameter,
    PerTensorScaleParameter,
    RowvLLMParameter,
)

from akoya_vllm_miner.vllm.dense.kernels import PearlKernel

LOG = logging.getLogger(__name__)


class PearlScheme(CompressedTensorsScheme):
    def __init__(
        self,
        strategy: str,
        is_static_input_scheme: bool,
        input_symmetric: bool,
        mining_enabled: bool,
        activation_bits: int,
    ) -> None:
        self.strategy = strategy
        self.is_static_input_scheme = is_static_input_scheme
        self.input_symmetric = input_symmetric
        self.mining_enabled = mining_enabled
        self.activation_bits = int(activation_bits)

    @override
    @classmethod
    def get_min_capability(cls) -> int:
        return 8

    @override
    def create_weights(
        self,
        layer: torch.nn.Module,
        output_partition_sizes: list[int],
        input_size_per_partition: int,
        params_dtype: torch.dtype,
        weight_loader: Callable,
        **kwargs,
    ) -> None:
        del params_dtype, kwargs
        layer.logical_widths = output_partition_sizes

        kernel_config = Int8ScaledMMLinearLayerConfig(
            is_channelwise=(self.strategy == QuantizationStrategy.CHANNEL.value),
            is_static_input_scheme=self.is_static_input_scheme,
            input_symmetric=self.input_symmetric,
        )
        emit_probe(
            "pearl_scheme_create_weights",
            output_size=sum(output_partition_sizes),
            input_size=input_size_per_partition,
            mining_enabled=self.mining_enabled,
        )
        LOG.info("Using Akoya PearlKernel mining_enabled=%s", self.mining_enabled)

        weight = ModelWeightParameter(
            data=torch.empty(
                sum(output_partition_sizes),
                input_size_per_partition,
                dtype=torch.int8,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight", weight)

        if self.strategy == QuantizationStrategy.CHANNEL.value:
            weight_scale = ChannelQuantScaleParameter(
                data=torch.empty((sum(output_partition_sizes), 1), dtype=torch.float32),
                output_dim=0,
                weight_loader=weight_loader,
            )
        else:
            weight_scale = PerTensorScaleParameter(
                data=torch.empty(len(output_partition_sizes), dtype=torch.float32),
                weight_loader=weight_loader,
            )
        layer.register_parameter("weight_scale", weight_scale)

        if self.is_static_input_scheme:
            input_scale = BasevLLMParameter(
                data=torch.empty(1, dtype=torch.float32),
                weight_loader=weight_loader,
            )
            layer.register_parameter("input_scale", input_scale)
            if not self.input_symmetric:
                raise NotImplementedError("Akoya PearlScheme supports symmetric input only")

        smooth_quant_scale = RowvLLMParameter(
            data=torch.ones(input_size_per_partition, dtype=torch.bfloat16),
            input_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("smooth_quant_scale", smooth_quant_scale)

        self.kernel = PearlKernel(
            c=kernel_config,
            layer_param_names=[
                "weight",
                "weight_scale",
                "input_scale",
                "input_zero_point",
                "azp_adj",
            ],
            mining_enabled=self.mining_enabled,
            activation_bits=self.activation_bits,
        )

    @override
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        self.kernel.process_weights_after_loading(layer)

    @override
    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        return self.kernel.apply_weights(layer, x, bias)
