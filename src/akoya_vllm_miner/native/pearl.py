from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from akoya_vllm_miner.consensus.rules import (
    IncompleteBlockHeader,
    config_from_indices,
    default_header,
    job_key,
)


@dataclass(frozen=True)
class NativePearlResult:
    available: bool
    ok: bool
    message: str


def _import_pearl_mining():
    try:
        import pearl_mining  # type: ignore[import-not-found]
    except Exception:
        return None
    return pearl_mining


def is_available() -> bool:
    return _import_pearl_mining() is not None


def _native_header(pm, header: IncompleteBlockHeader):
    return pm.IncompleteBlockHeader(
        version=header.version,
        prev_block=header.prev_block,
        merkle_root=header.merkle_root,
        timestamp=header.timestamp,
        nbits=header.nbits,
    )


def _plain_proof(pm, m, n, k, rank, a_matrix_proof, bt_matrix_proof):
    try:
        return pm.PlainProof(m, n, k, rank, a_matrix_proof, bt_matrix_proof)
    except TypeError as exc:
        if "moe" not in str(exc):
            raise
        return pm.PlainProof(m, n, k, rank, a_matrix_proof, bt_matrix_proof, None)


def _verify_plain_proof(pm, header, plain_proof):
    verifier = getattr(pm, "verify_plain_proof", None)
    if verifier is None:
        verifier = getattr(pm, "verify_plain_proof_v1")
    return verifier(header, plain_proof)


def verify_adapted_plain_proof(
    *,
    a_matrix: np.ndarray,
    b_star: np.ndarray,
    row_indices: tuple[int, ...] = tuple(range(16)),
    col_indices: tuple[int, ...] = tuple(range(16)),
    rank: int = 64,
    header: IncompleteBlockHeader | None = None,
) -> NativePearlResult:
    pm = _import_pearl_mining()
    if pm is None:
        return NativePearlResult(False, False, "pearl_mining is not installed")

    a = np.asarray(a_matrix)
    b = np.asarray(b_star)
    if a.dtype != np.int8 or b.dtype != np.int8:
        raise ValueError("A and B* must be int8")
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("A and B* must be 2D")
    if a.shape[1] != b.shape[0]:
        raise ValueError("A/B common dimension mismatch")

    m, k = a.shape
    _, n = b.shape
    header = header or default_header()
    config = config_from_indices(
        common_dim=k,
        rank=rank,
        row_indices=row_indices,
        col_indices=col_indices,
    )
    key = job_key(header, config)

    a_bytes = np.ascontiguousarray(a).tobytes(order="C")
    bt = np.ascontiguousarray(b.T)
    bt_bytes = bt.tobytes(order="C")

    a_padded = pm.pad_to_chunk_boundary(a_bytes)
    bt_padded = pm.pad_to_chunk_boundary(bt_bytes)

    a_tree = pm.MerkleTree(a_padded, key)
    bt_tree = pm.MerkleTree(bt_padded, key)
    a_leaf_indices = pm.MerkleTree.compute_leaf_indices_from_rows(list(row_indices), (m, k))
    bt_leaf_indices = pm.MerkleTree.compute_leaf_indices_from_rows(list(col_indices), (n, k))

    a_matrix_proof = pm.MatrixMerkleProof(
        a_tree.get_multileaf_proof(a_leaf_indices),
        list(row_indices),
    )
    bt_matrix_proof = pm.MatrixMerkleProof(
        bt_tree.get_multileaf_proof(bt_leaf_indices),
        list(col_indices),
    )
    plain_proof = _plain_proof(pm, m, n, k, rank, a_matrix_proof, bt_matrix_proof)
    ok, message = _verify_plain_proof(pm, _native_header(pm, header), plain_proof)
    return NativePearlResult(True, bool(ok), str(message))
