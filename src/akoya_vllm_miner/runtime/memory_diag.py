from __future__ import annotations

import os


def memory_diag_stage() -> str:
    return os.getenv("AKOYA_VLLM_MEMORY_DIAG_STAGE", "").strip().lower()


def memory_diag_enabled(stage: str) -> bool:
    return memory_diag_stage() == stage.strip().lower()


def memory_diag_stops_at(*stages: str) -> bool:
    current = memory_diag_stage()
    return bool(current) and current in {stage.strip().lower() for stage in stages}
