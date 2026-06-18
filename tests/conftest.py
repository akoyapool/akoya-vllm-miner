from __future__ import annotations

import sys
import platform
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
NATIVE = ROOT / ".native"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if platform.system() == "Windows" and NATIVE.exists() and str(NATIVE) not in sys.path:
    sys.path.insert(0, str(NATIVE))


@pytest.fixture
def int7_matrix():
    def make(rows: int, cols: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return rng.integers(-32, 32, size=(rows, cols), dtype=np.int8)

    return make


@pytest.fixture
def pool():
    def make(seed_byte: int, pool_id: str = "akoya-a"):
        from akoya_vllm_miner.consensus.share import PoolContext

        return PoolContext(
            pool_id=pool_id,
            job_id="job-2026-06-08",
            adapter_seed=bytes([seed_byte]) * 32,
            pool_seed=bytes([seed_byte ^ 0xA5]) * 32,
        )

    return make
