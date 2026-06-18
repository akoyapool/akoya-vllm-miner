from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .adapter import AdapterSpec
from .challenge import generate_a_challenge_rows
from .rules import (
    commitment_hash,
    compute_jackpot,
    compute_jackpot_hash,
    compute_noise_for_indices,
    hash_meets_target,
    job_key,
)
from .merkle import AuditPath, LEAF_SIZE
from .share import PoolContext, Share, derive_share_adapter


@dataclass(frozen=True)
class VerificationResult:
    ok: bool
    reason: str


def _expected_bt_leaf(b_model: np.ndarray, spec: AdapterSpec, leaf_index: int) -> bytes:
    b = np.asarray(b_model)
    if b.dtype != np.int8 or b.ndim != 2:
        raise ValueError("B must be a 2D int8 matrix")
    if tuple(b.shape) != spec.b_shape:
        raise ValueError(f"B shape mismatch: expected {spec.b_shape}, got {tuple(b.shape)}")

    k, n = b.shape
    total = k * n
    start = leaf_index * LEAF_SIZE
    end = min(start + LEAF_SIZE, total)
    out = np.zeros(LEAF_SIZE, dtype=np.uint8)
    delta_by_k = {k_idx: spec.deltas[i, :] for i, k_idx in enumerate(spec.k_indices)}

    for pos in range(start, end):
        bt_row = pos // k
        k_idx = pos % k
        value = int(b[k_idx, bt_row])
        if k_idx in delta_by_k:
            value += int(delta_by_k[k_idx][bt_row])
        out[pos - start] = np.array([value], dtype=np.int8).view(np.uint8)[0]
    return out.tobytes()


def _paths_match_adapted_b(paths: tuple[AuditPath, ...], b_model: np.ndarray, spec: AdapterSpec) -> bool:
    return all(path.leaf_data == _expected_bt_leaf(b_model, spec, path.leaf_index) for path in paths)


def verify_share(
    share: Share,
    *,
    pool_context: PoolContext,
    b_model: np.ndarray,
    verify_model_b: bool = False,
) -> VerificationResult:
    try:
        if len(pool_context.pool_seed) != 32:
            return VerificationResult(False, "pool_seed missing")
        if share.b_seed != pool_context.pool_seed:
            return VerificationResult(False, "pool_seed mismatch")

        expected_job_key = job_key(share.header, share.config)
        if expected_job_key != share.job_key:
            return VerificationResult(False, "job key mismatch")

        if (
            share.hash_a != share.a_opening.root
            or share.hash_a != share.a_audit_opening.root
            or share.hash_b != share.bt_opening.root
        ):
            return VerificationResult(False, "opening root mismatch")

        if not share.a_opening.verify_paths(share.job_key):
            return VerificationResult(False, "A Merkle opening rejected")
        if not share.a_audit_opening.verify_paths(share.job_key):
            return VerificationResult(False, "A audit Merkle path rejected")
        if not share.bt_opening.verify_paths(share.job_key):
            return VerificationResult(False, "B opening Merkle path rejected")
        if not all(path.verify(share.job_key, share.hash_b) for path in share.bt_audits):
            return VerificationResult(False, "B audit Merkle path rejected")

        a_strips = share.a_opening.extract_rows()
        a_audit_strips = share.a_audit_opening.extract_rows()
        if share.a_audit_opening.row_indices != (0,):
            return VerificationResult(False, "A challenge row missing")
        expected_challenge = generate_a_challenge_rows(share.b_seed, share.k)[0]
        if not np.array_equal(a_audit_strips[0], expected_challenge):
            return VerificationResult(False, "A challenge row mismatch")

        if verify_model_b:
            adapter = derive_share_adapter(share, pool_context, b_model)
            if adapter.fingerprint() != share.adapter_fingerprint:
                return VerificationResult(False, "adapter fingerprint mismatch")
            if not _paths_match_adapted_b(share.bt_opening.paths, b_model, adapter):
                return VerificationResult(False, "opened B leaf does not match pool-adapted model")
            if not _paths_match_adapted_b(share.bt_audits, b_model, adapter):
                return VerificationResult(False, "audited B leaf does not match pool-adapted model")

        b_noise_seed, a_noise_seed = commitment_hash(share.job_key, share.hash_a, share.hash_b)
        if b_noise_seed != share.b_noise_seed or a_noise_seed != share.a_noise_seed:
            return VerificationResult(False, "commitment seed mismatch")

        bt_strips = share.bt_opening.extract_rows()
        noise = compute_noise_for_indices(
            k=share.k,
            rank=share.config.rank,
            seeds=(b_noise_seed, a_noise_seed),
            a_row_indices=share.row_indices,
            b_col_indices=share.col_indices,
        )
        jackpot = compute_jackpot(
            a_strips=a_strips,
            bt_strips=bt_strips,
            noise=noise,
            rank=share.config.rank,
        )
        if jackpot != share.jackpot_message:
            return VerificationResult(False, "jackpot message mismatch")
        expected_hash = compute_jackpot_hash(jackpot, a_noise_seed)
        if expected_hash != share.hash_jackpot:
            return VerificationResult(False, "jackpot hash mismatch")
        if not hash_meets_target(share.hash_jackpot, share.header.nbits, share.config):
            return VerificationResult(False, "share does not meet target")

        return VerificationResult(True, "verified")
    except Exception as exc:  # pragma: no cover - converts verifier failures into pool response
        return VerificationResult(False, str(exc))
