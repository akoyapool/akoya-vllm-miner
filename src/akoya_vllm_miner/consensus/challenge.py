from __future__ import annotations

import numpy as np

from .hashing import DIGEST_SIZE, blake3_digest

A_CHALLENGE_DOMAIN = b"akoya-vllm-a-challenge-v1"
DEFAULT_CHALLENGE_ROWS = 1


def derive_a_challenge_seed(pool_seed: bytes) -> bytes:
    if len(pool_seed) != DIGEST_SIZE:
        raise ValueError(f"pool_seed must be 32 bytes, got {len(pool_seed)}")
    return blake3_digest(A_CHALLENGE_DOMAIN + pool_seed)


def generate_a_challenge_rows(
    pool_seed: bytes,
    columns: int,
    rows: int = DEFAULT_CHALLENGE_ROWS,
) -> np.ndarray:
    if columns <= 0:
        raise ValueError("columns must be positive")
    if rows <= 0:
        raise ValueError("rows must be positive")

    seed = derive_a_challenge_seed(pool_seed)
    raw = blake3_digest(seed, length=columns * rows)
    values = np.frombuffer(raw[: columns * rows], dtype=np.uint8)
    mapped = ((values & 0x3F).astype(np.int16) - 32).astype(np.int8)
    return mapped.reshape(rows, columns)


def prepend_a_challenge_rows(a_matrix: np.ndarray, pool_seed: bytes) -> np.ndarray:
    a = np.asarray(a_matrix)
    if a.ndim != 2 or a.dtype != np.int8:
        raise ValueError("A must be a 2D int8 matrix")
    challenge = generate_a_challenge_rows(pool_seed, a.shape[1])
    return np.vstack([challenge, a]).astype(np.int8, copy=False)


def strip_a_challenge_outputs(c_matrix: np.ndarray, rows: int = DEFAULT_CHALLENGE_ROWS) -> np.ndarray:
    c = np.asarray(c_matrix)
    if rows < 0:
        raise ValueError("rows must be non-negative")
    if c.ndim == 0 or c.shape[0] < rows:
        raise ValueError("output has fewer rows than challenge prefix")
    return c[rows:]
