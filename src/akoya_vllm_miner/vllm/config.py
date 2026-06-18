from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Any


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _bool_env(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


class Config:
    def __init__(self) -> None:
        self._config: dict[str, Any] = {
            "matrix_multiplication": {
                "use_simplified_gemm": {
                    # Keep decode-sized GEMMs off the mining hot path by
                    # default. They are valid Pearl work, but the fixed Akoya
                    # overhead is usually too expensive for request latency.
                    "min_m": _int_env("AKOYA_VLLM_MIN_GEMM_M", 1024),
                    # The proof pattern reaches column 249, while today's
                    # CUDA launcher still requires N to be 256-column aligned.
                    "min_n": _int_env("AKOYA_VLLM_MIN_GEMM_N", 2048),
                    # For r=64, Pearl section 4.8 requires 16r <= k <= 4r^2.
                    "min_k": _int_env("AKOYA_VLLM_MIN_GEMM_K", 1024),
                    "max_k": _int_env("AKOYA_VLLM_MAX_GEMM_K", 16384),
                    "n_alignment": _int_env("AKOYA_VLLM_GEMM_N_ALIGNMENT", 256),
                    "row_pattern_size": _int_env("AKOYA_VLLM_ROW_PATTERN_SIZE", 2),
                    "col_pattern_size": _int_env("AKOYA_VLLM_COL_PATTERN_SIZE", 64),
                    "min_tiles": _int_env("AKOYA_VLLM_MIN_TILES", 8192),
                    "mine_decode": _bool_env("AKOYA_VLLM_MINE_DECODE", False),
                }
            }
        }
        self.settings = SimpleNamespace(
            tile_size_m=128,
            tile_size_n=128,
            tile_size_k=128,
            noise_rank=64,
            no_mining=False,
        )

    @property
    def matrix_multiplication_config(self) -> dict[str, Any]:
        return self._config["matrix_multiplication"]

    def should_use_noisy_gemm(self, m: int, n: int, k: int) -> bool:
        cfg = self.matrix_multiplication_config["use_simplified_gemm"]
        min_m = _int_env("AKOYA_VLLM_MIN_GEMM_M", 1024)
        min_n = _int_env("AKOYA_VLLM_MIN_GEMM_N", 2048)
        min_k = _int_env("AKOYA_VLLM_MIN_GEMM_K", 1024)
        max_k = _int_env("AKOYA_VLLM_MAX_GEMM_K", 16384)
        min_tiles = _int_env("AKOYA_VLLM_MIN_TILES", 8192)
        mine_decode = _bool_env("AKOYA_VLLM_MINE_DECODE", False)
        if (n == 1) or (k == 1) or (m == 1):
            return False
        n_alignment = max(1, _int_env("AKOYA_VLLM_GEMM_N_ALIGNMENT", int(cfg["n_alignment"])))
        row_pattern_size = max(1, _int_env("AKOYA_VLLM_ROW_PATTERN_SIZE", int(cfg["row_pattern_size"])))
        col_pattern_size = max(1, _int_env("AKOYA_VLLM_COL_PATTERN_SIZE", int(cfg["col_pattern_size"])))
        estimated_tiles = (int(m) // row_pattern_size) * (int(n) // col_pattern_size)
        if not mine_decode and m < min_m:
            return False
        return (
            n >= min_n
            and n % n_alignment == 0
            and k >= min_k
            and k <= max_k
            and k % 64 == 0
            and estimated_tiles >= min_tiles
        )

    def should_use_moe_gemm(
        self,
        *,
        m: int,
        n_per_expert: int,
        k: int,
        num_experts: int,
    ) -> bool:
        cfg = self.matrix_multiplication_config["use_simplified_gemm"]
        min_m = _int_env("AKOYA_VLLM_MIN_GEMM_M", 1024)
        min_k = _int_env("AKOYA_VLLM_MIN_GEMM_K", 1024)
        max_k = _int_env("AKOYA_VLLM_MAX_GEMM_K", 16384)
        min_tiles = _int_env("AKOYA_VLLM_MIN_TILES", 8192)
        mine_decode = _bool_env("AKOYA_VLLM_MINE_DECODE", False)
        n_alignment = max(1, _int_env("AKOYA_VLLM_GEMM_N_ALIGNMENT", int(cfg["n_alignment"])))
        row_pattern_size = max(1, _int_env("AKOYA_VLLM_ROW_PATTERN_SIZE", int(cfg["row_pattern_size"])))
        col_pattern_size = max(1, _int_env("AKOYA_VLLM_COL_PATTERN_SIZE", int(cfg["col_pattern_size"])))
        if m <= 1 or n_per_expert <= 1 or k <= 1 or num_experts <= 0:
            return False
        if not mine_decode and m < min_m:
            return False
        stacked_n = int(n_per_expert) * int(num_experts)
        estimated_tiles = (int(m) // row_pattern_size) * (stacked_n // col_pattern_size)
        return (
            n_per_expert % n_alignment == 0
            and k >= min_k
            and k <= max_k
            and k % 64 == 0
            and estimated_tiles >= min_tiles
        )


config = Config()
