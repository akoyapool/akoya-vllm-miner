from __future__ import annotations


def register() -> None:
    from vllm.model_executor.layers.quantization import register_quantization_config

    from akoya_vllm_miner.vllm.quantization.config import PearlConfig

    register_quantization_config("pearl")(PearlConfig)
