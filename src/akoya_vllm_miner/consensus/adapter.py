from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .hashing import DIGEST_SIZE, blake3_digest, domain_hash, encode_str, stream_bytes

INT7_MIN = -64
INT7_MAX = 64


@dataclass(frozen=True)
class AdapterContext:
    pool_id: str
    job_id: str
    model_id: str
    layer_id: str
    sigma: int
    adapter_seed: bytes
    version: int = 1

    def to_bytes(self) -> bytes:
        if self.sigma < 0:
            raise ValueError("sigma must be non-negative")
        payload = bytearray()
        payload.extend(self.version.to_bytes(2, "little"))
        payload.extend(self.sigma.to_bytes(8, "little"))
        for value in (self.pool_id, self.job_id, self.model_id, self.layer_id):
            payload.extend(encode_str(value))
        payload.extend(len(self.adapter_seed).to_bytes(4, "little"))
        payload.extend(self.adapter_seed)
        return bytes(payload)


@dataclass(frozen=True)
class AdapterSpec:
    context: AdapterContext
    b_shape: tuple[int, int]
    k_indices: tuple[int, ...]
    deltas: np.ndarray

    def __post_init__(self) -> None:
        k, n = self.b_shape
        if self.deltas.shape != (len(self.k_indices), n):
            raise ValueError(
                f"deltas must have shape {(len(self.k_indices), n)}, got {self.deltas.shape}"
            )
        if self.deltas.dtype != np.int8:
            raise ValueError(f"deltas must be int8, got {self.deltas.dtype}")
        if any(idx < 0 or idx >= k for idx in self.k_indices):
            raise ValueError("adapter k index out of bounds")

    @property
    def q(self) -> int:
        return len(self.k_indices)

    def fingerprint(self) -> bytes:
        payload = bytearray()
        payload.extend(self.context.to_bytes())
        payload.extend(self.b_shape[0].to_bytes(4, "little"))
        payload.extend(self.b_shape[1].to_bytes(4, "little"))
        for idx in self.k_indices:
            payload.extend(idx.to_bytes(4, "little"))
        payload.extend(self.deltas.tobytes(order="C"))
        return blake3_digest(bytes(payload))


def _master_seed(context: AdapterContext, b_shape: tuple[int, int], q: int) -> bytes:
    return domain_hash(
        "akoya-vllm-adapter-v1",
        [
            context.to_bytes(),
            b_shape[0].to_bytes(4, "little"),
            b_shape[1].to_bytes(4, "little"),
            q.to_bytes(4, "little"),
        ],
    )


def _unique_indices(seed: bytes, limit: int, count: int) -> tuple[int, ...]:
    if count > limit:
        raise ValueError(f"cannot choose {count} unique indices from {limit}")
    selected: list[int] = []
    seen: set[int] = set()
    counter = 0
    while len(selected) < count:
        block = stream_bytes(seed, f"k-index-{counter}", DIGEST_SIZE)
        for offset in range(0, DIGEST_SIZE, 8):
            candidate = int.from_bytes(block[offset : offset + 8], "little") % limit
            if candidate not in seen:
                seen.add(candidate)
                selected.append(candidate)
                if len(selected) == count:
                    break
        counter += 1
    return tuple(sorted(selected))


def _validate_b_model(b_model: np.ndarray) -> np.ndarray:
    b = np.asarray(b_model)
    if b.ndim != 2:
        raise ValueError(f"B must be 2D, got {b.ndim}D")
    if b.dtype != np.int8:
        raise ValueError(f"B must be int8, got {b.dtype}")
    return b


def derive_adapter(
    context: AdapterContext,
    b_model: np.ndarray,
    *,
    q: int = 8,
    skip_overflow: bool = True,
) -> AdapterSpec:
    b = _validate_b_model(b_model)
    k, n = b.shape
    if q <= 0:
        raise ValueError("q must be positive")

    seed = _master_seed(context, (k, n), q)
    k_indices = _unique_indices(seed, k, q)

    raw = stream_bytes(seed, "deltas", q * n)
    deltas = np.frombuffer(raw, dtype=np.uint8).reshape(q, n)
    deltas = np.where((deltas & 1) == 0, -1, 1).astype(np.int8)

    if skip_overflow:
        for i, k_idx in enumerate(k_indices):
            proposed = b[k_idx, :].astype(np.int16) + deltas[i, :].astype(np.int16)
            deltas[i, (proposed < INT7_MIN) | (proposed > INT7_MAX)] = 0
    else:
        for i, k_idx in enumerate(k_indices):
            proposed = b[k_idx, :].astype(np.int16) + deltas[i, :].astype(np.int16)
            if np.any((proposed < INT7_MIN) | (proposed > INT7_MAX)):
                raise ValueError("adapter delta would exceed int7 range")

    return AdapterSpec(context=context, b_shape=(k, n), k_indices=k_indices, deltas=deltas)


def apply_adapter(b_model: np.ndarray, spec: AdapterSpec) -> np.ndarray:
    b = _validate_b_model(b_model)
    if tuple(b.shape) != spec.b_shape:
        raise ValueError(f"B shape mismatch: expected {spec.b_shape}, got {tuple(b.shape)}")
    out = b.copy()
    for i, k_idx in enumerate(spec.k_indices):
        updated = out[k_idx, :].astype(np.int16) + spec.deltas[i, :].astype(np.int16)
        if np.any((updated < INT7_MIN) | (updated > INT7_MAX)):
            raise ValueError("adapter application exceeded int7 range")
        out[k_idx, :] = updated.astype(np.int8)
    return out


def correction(
    a_matrix: np.ndarray,
    spec: AdapterSpec,
    *,
    scale_a: float | np.ndarray = 1.0,
    scale_b: float | np.ndarray = 1.0,
) -> np.ndarray:
    a = np.asarray(a_matrix)
    if a.ndim != 2:
        raise ValueError(f"A must be 2D, got {a.ndim}D")
    if a.shape[1] != spec.b_shape[0]:
        raise ValueError(f"A common dimension {a.shape[1]} does not match B {spec.b_shape[0]}")

    sparse_a = a[:, list(spec.k_indices)].astype(np.int32)
    dense_delta = spec.deltas.astype(np.int32)
    corr = sparse_a @ dense_delta
    return corr.astype(np.float32) * scale_a * scale_b


def adapter_overhead_ratio(spec: AdapterSpec) -> float:
    return spec.q / float(spec.b_shape[0])
