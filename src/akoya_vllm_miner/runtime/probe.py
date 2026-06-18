from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from akoya_vllm_miner.runtime.metrics import emit_metrics_event


_DEFAULT_SUPPRESSED_EVENTS = {
    "pearl_kernel_eligible",
    "pearl_kernel_layer_skipped",
    "useful_gemm_b_noise_done",
    "useful_gemm_b_noise_start",
    "useful_gemm_b_hash_cache_built",
    "useful_gemm_b_hash_cache_reused",
    "useful_gemm_enter",
    "useful_gemm_no_native_share",
    "useful_gemm_perf",
    "useful_gemm_timing",
    "worker_job_refresh",
}


def _verbose_probe_enabled() -> bool:
    value = os.getenv("AKOYA_VLLM_PROBE_LEVEL", os.getenv("AKOYA_VLLM_PROBE_VERBOSE", ""))
    return value.lower() in {"1", "true", "yes", "debug", "verbose", "all"}


def emit_probe(event: str, **fields: Any) -> None:
    if event in _DEFAULT_SUPPRESSED_EVENTS and not _verbose_probe_enabled():
        return

    emit_metrics_event(event, **fields)

    path_text = os.getenv("AKOYA_VLLM_PROBE_FILE", "")
    if not path_text:
        return

    payload = {
        "event": event,
        "pid": os.getpid(),
        "time": time.time(),
        **fields,
    }
    path = Path(path_text)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")
