from __future__ import annotations

import logging
import os

from akoya_vllm_miner.runtime.probe import emit_probe

_REGISTERED = False
LOG = logging.getLogger(__name__)


def register() -> None:
    global _REGISTERED
    if os.getenv("AKOYA_VLLM_DISABLE_PLUGIN", "").lower() in {"1", "true", "yes"}:
        return
    if _REGISTERED:
        return

    from vllm.model_executor.layers.quantization import register_quantization_config
    from akoya_vllm_miner.vllm.quantization.config import PearlConfig

    register_quantization_config("pearl")(PearlConfig)
    _REGISTERED = True
    emit_probe("plugin_registered", module=PearlConfig.__module__, cls=PearlConfig.__name__)
    LOG.info("registered Akoya Pearl quantization plugin")
