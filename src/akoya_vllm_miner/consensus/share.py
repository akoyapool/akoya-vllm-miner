from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .adapter import AdapterContext, AdapterSpec, apply_adapter, derive_adapter
from .challenge import DEFAULT_CHALLENGE_ROWS, prepend_a_challenge_rows
from .rules import (
    IncompleteBlockHeader,
    MiningConfiguration,
    commitment_hash,
    compute_jackpot,
    compute_jackpot_hash,
    compute_noise_for_indices,
    config_from_indices,
    default_header,
    hash_meets_target,
    job_key,
)
from .hashing import blake3_digest, stream_bytes
from .merkle import AuditPath, MatrixOpening, build_matrix_tree


@dataclass(frozen=True)
class PoolContext:
    pool_id: str
    job_id: str
    adapter_seed: bytes
    pool_seed: bytes = b""

    @property
    def b_seed(self) -> bytes:
        """Compatibility alias for the wire field name used by V2/V3 protos."""

        return self.pool_seed


@dataclass(frozen=True)
class Share:
    b_seed: bytes
    model_id: str
    layer_id: str
    sigma: int
    adapter_q: int
    adapter_version: int
    adapter_fingerprint: bytes
    header: IncompleteBlockHeader
    config: MiningConfiguration
    row_indices: tuple[int, ...]
    col_indices: tuple[int, ...]
    m: int
    n: int
    k: int
    hash_a: bytes
    hash_b: bytes
    job_key: bytes
    b_noise_seed: bytes
    a_noise_seed: bytes
    jackpot_message: tuple[int, ...]
    hash_jackpot: bytes
    a_opening: MatrixOpening
    a_audit_opening: MatrixOpening
    bt_opening: MatrixOpening
    bt_audits: tuple[AuditPath, ...]


def _validate_matrices(a_matrix: np.ndarray, b_model: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(a_matrix)
    b = np.asarray(b_model)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("A and B must be 2D")
    if a.dtype != np.int8 or b.dtype != np.int8:
        raise ValueError("A and B must be int8")
    if a.shape[1] != b.shape[0]:
        raise ValueError(f"A/B common dimension mismatch: {a.shape[1]} != {b.shape[0]}")
    return a, b


def _adapter_context(
    pool_context: PoolContext,
    *,
    model_id: str,
    layer_id: str,
    sigma: int,
    version: int = 1,
) -> AdapterContext:
    return AdapterContext(
        pool_id=pool_context.pool_id,
        job_id=pool_context.job_id,
        model_id=model_id,
        layer_id=layer_id,
        sigma=sigma,
        adapter_seed=pool_context.adapter_seed,
        version=version,
    )


def _audit_leaf_indices(seed: bytes, total_leaves: int, count: int) -> tuple[int, ...]:
    if count <= 0:
        return ()
    if total_leaves <= 0:
        raise ValueError("total_leaves must be positive")
    selected: list[int] = []
    seen: set[int] = set()
    counter = 0
    while len(selected) < min(count, total_leaves):
        block = stream_bytes(seed, f"audit-{counter}", 32)
        for offset in range(0, 32, 8):
            idx = int.from_bytes(block[offset : offset + 8], "little") % total_leaves
            if idx not in seen:
                seen.add(idx)
                selected.append(idx)
                if len(selected) == min(count, total_leaves):
                    break
        counter += 1
    return tuple(selected)


def build_share(
    *,
    a_matrix: np.ndarray,
    b_model: np.ndarray,
    pool_context: PoolContext,
    model_id: str,
    layer_id: str,
    sigma: int,
    header: IncompleteBlockHeader | None = None,
    row_indices: tuple[int, ...] | None = None,
    col_indices: tuple[int, ...] | None = None,
    rank: int = 64,
    adapter_q: int = 8,
    audit_leaf_count: int = 8,
    apply_pool_adapter: bool = True,
) -> Share:
    a, b = _validate_matrices(a_matrix, b_model)
    if len(pool_context.pool_seed) != 32:
        raise ValueError("pool_context.pool_seed must be the 32-byte Akoya pool binding seed")

    a_mining = prepend_a_challenge_rows(a, pool_context.pool_seed)
    row_indices = row_indices or tuple(range(16, 32))
    required_rows = max(DEFAULT_CHALLENGE_ROWS, max(row_indices) + 1)
    if a_mining.shape[0] < required_rows:
        pad = np.zeros((required_rows - a_mining.shape[0], a_mining.shape[1]), dtype=np.int8)
        a_mining = np.vstack([a_mining, pad]).astype(np.int8, copy=False)
    m, k = a_mining.shape
    b_k, n = b.shape
    if b_k != a.shape[1]:
        raise AssertionError("validated common dimension mismatch")

    col_indices = col_indices or tuple(range(16))
    if max(row_indices) >= m or max(col_indices) >= n:
        raise ValueError("selected row/column indices exceed matrix dimensions")
    header = header or default_header()
    config = config_from_indices(
        common_dim=k,
        rank=rank,
        row_indices=row_indices,
        col_indices=col_indices,
    )
    key = job_key(header, config)

    adapter_context = _adapter_context(
        pool_context,
        model_id=model_id,
        layer_id=layer_id,
        sigma=sigma,
    )
    adapter = derive_adapter(adapter_context, b, q=adapter_q)
    b_star = apply_adapter(b, adapter) if apply_pool_adapter else b.copy()
    b_star_t = np.ascontiguousarray(b_star.T)

    a_tree = build_matrix_tree(a_mining, key)
    bt_tree = build_matrix_tree(b_star_t, key)
    a_opening = a_tree.open_rows(row_indices, (m, k))
    a_audit_opening = a_tree.open_rows(tuple(range(DEFAULT_CHALLENGE_ROWS)), (m, k))
    bt_opening = bt_tree.open_rows(col_indices, (n, k))

    b_noise_seed, a_noise_seed = commitment_hash(key, a_opening.root, bt_opening.root)
    noise = compute_noise_for_indices(
        k=k,
        rank=rank,
        seeds=(b_noise_seed, a_noise_seed),
        a_row_indices=row_indices,
        b_col_indices=col_indices,
    )
    jackpot = compute_jackpot(
        a_strips=a_mining[np.array(row_indices), :],
        bt_strips=b_star_t[np.array(col_indices), :],
        noise=noise,
        rank=rank,
    )
    hash_jackpot = compute_jackpot_hash(jackpot, a_noise_seed)

    audit_seed = blake3_digest(key + bt_opening.root + pool_context.pool_id.encode("utf-8"))
    audit_indices = _audit_leaf_indices(audit_seed, bt_tree.total_leaves, audit_leaf_count)
    bt_audits = tuple(bt_tree.open_leaf(idx) for idx in audit_indices)

    if not hash_meets_target(hash_jackpot, header.nbits, config):
        raise ValueError("constructed share does not meet target; use an easier test nbits")

    return Share(
        b_seed=pool_context.pool_seed,
        model_id=model_id,
        layer_id=layer_id,
        sigma=sigma,
        adapter_q=adapter_q,
        adapter_version=adapter.context.version,
        adapter_fingerprint=adapter.fingerprint(),
        header=header,
        config=config,
        row_indices=row_indices,
        col_indices=col_indices,
        m=m,
        n=n,
        k=k,
        hash_a=a_opening.root,
        hash_b=bt_opening.root,
        job_key=key,
        b_noise_seed=b_noise_seed,
        a_noise_seed=a_noise_seed,
        jackpot_message=jackpot,
        hash_jackpot=hash_jackpot,
        a_opening=a_opening,
        a_audit_opening=a_audit_opening,
        bt_opening=bt_opening,
        bt_audits=bt_audits,
    )


def derive_share_adapter(share: Share, pool_context: PoolContext, b_model: np.ndarray) -> AdapterSpec:
    context = _adapter_context(
        pool_context,
        model_id=share.model_id,
        layer_id=share.layer_id,
        sigma=share.sigma,
        version=share.adapter_version,
    )
    return derive_adapter(context, b_model, q=share.adapter_q)
