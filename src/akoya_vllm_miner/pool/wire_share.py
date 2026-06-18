from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import os
import threading
import time

import numpy as np

from akoya_vllm_miner.consensus.challenge import generate_a_challenge_rows
from akoya_vllm_miner.consensus.rules import (
    MiningConfiguration,
    MoEConfiguration,
    adjusted_difficulty_bound,
    commitment_hash,
    compute_jackpot,
    compute_jackpot_for_pairs,
    compute_jackpot_hash,
    compute_noise_for_indices,
    config_from_indices,
    hash_meets_target,
    moe_commitment_hash,
)
from akoya_vllm_miner.consensus.hashing import blake3_digest
from akoya_vllm_miner.native.libs import NativeLibraryError
from akoya_vllm_miner.native.mining_capi import build_leaf_cv_merkle_handle as _build_native_leaf_cv_merkle_handle
from akoya_vllm_miner.native.mining_capi import merkle_root_and_proof as _native_merkle_root_and_proof
from akoya_vllm_miner.native.mining_capi import merkle_proof_from_leaf_cvs as _native_merkle_proof_from_leaf_cvs
from akoya_vllm_miner.pool import miner_pb2


LEAF_SIZE = 1024
MIN_M = 1
MIN_N = 1
MIN_K = 128
USEFUL_MAX_DIM = 1 << 24
USEFUL_MAX_K = 1 << 16
USEFUL_MAX_VERIFIER_WORK = 1 << 22
USEFUL_MIN_TILE_ENTROPY = 32
USEFUL_ALLOWED_RANKS = frozenset({32, 64, 128, 256, 512, 1024})
WIRE_RANK = 64
U32_MASK = 0xFFFFFFFF
DEFAULT_ROW_INDICES = (0, 8)
DEFAULT_COL_INDICES = tuple(value for group in range(32) for value in (8 * group, 8 * group + 1))
SIGNAL_MIN = -64
SIGNAL_MAX = 64

IV = [
    0x6A09E667,
    0xBB67AE85,
    0x3C6EF372,
    0xA54FF53A,
    0x510E527F,
    0x9B05688C,
    0x1F83D9AB,
    0x5BE0CD19,
]
MSG_PERM = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8]
FLAG_CHUNK_START = 1
FLAG_CHUNK_END = 2
FLAG_PARENT = 4
FLAG_ROOT = 8
FLAG_KEYED_HASH = 16

def _int_env(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


_LEAF_CV_LAYER_CACHE_MAX = max(8, _int_env("AKOYA_VLLM_LEAF_CV_LAYER_CACHE_MAX", 256))
_LEAF_CV_LAYER_CACHE_LOCK = threading.Lock()
_LEAF_CV_LAYER_CACHE: OrderedDict[tuple[bytes, bytes, int], list[list[bytes]]] = OrderedDict()
_NATIVE_LEAF_CV_HANDLE_CACHE_MAX = max(0, _int_env("AKOYA_VLLM_NATIVE_LEAF_CV_HANDLE_CACHE_MAX", 64))
_NATIVE_LEAF_CV_HANDLE_CACHE_LOCK = threading.Lock()
_NATIVE_LEAF_CV_HANDLE_CACHE: OrderedDict[tuple[bytes, bytes, int, int, int], object] = OrderedDict()


def _emit_wire_probe(event: str, **fields: object) -> None:
    try:
        from akoya_vllm_miner.runtime.probe import emit_probe

        emit_probe(event, **fields)
    except Exception:
        pass


@dataclass(frozen=True)
class WireShareBuildResult:
    submission: miner_pb2.ShareSubmission
    computed_hash: bytes
    hash_a: bytes
    hash_b: bytes
    config: MiningConfiguration
    target_bound: int
    meets_target: bool
    m: int
    n: int
    k: int


@dataclass(frozen=True)
class UsefulPowContext:
    config: MiningConfiguration
    target_bound: int
    target_words: tuple[int, ...]
    job_key: bytes
    hash_a: bytes
    hash_b: bytes
    pow_key: bytes
    m: int
    n: int
    k: int


@dataclass(frozen=True)
class UsefulBCommitment:
    hash_b: bytes
    n: int
    k: int


@dataclass(frozen=True)
class UsefulShapeCheck:
    ok: bool
    reason: str = ""
    proof_m: int = 0
    proof_n: int = 0


@dataclass(frozen=True)
class _ProofData:
    leaf_data: tuple[bytes, ...]
    leaf_indices: tuple[int, ...]
    total_leaves: int
    siblings: tuple[bytes, ...]
    root: bytes


def _rotr32(value: int, bits: int) -> int:
    return ((value >> bits) | ((value << (32 - bits)) & U32_MASK)) & U32_MASK


def _g(state: list[int], a: int, b: int, c: int, d: int, mx: int, my: int) -> None:
    state[a] = (state[a] + state[b] + mx) & U32_MASK
    state[d] = _rotr32(state[d] ^ state[a], 16)
    state[c] = (state[c] + state[d]) & U32_MASK
    state[b] = _rotr32(state[b] ^ state[c], 12)
    state[a] = (state[a] + state[b] + my) & U32_MASK
    state[d] = _rotr32(state[d] ^ state[a], 8)
    state[c] = (state[c] + state[d]) & U32_MASK
    state[b] = _rotr32(state[b] ^ state[c], 7)


def _round(state: list[int], message: list[int]) -> None:
    _g(state, 0, 4, 8, 12, message[0], message[1])
    _g(state, 1, 5, 9, 13, message[2], message[3])
    _g(state, 2, 6, 10, 14, message[4], message[5])
    _g(state, 3, 7, 11, 15, message[6], message[7])
    _g(state, 0, 5, 10, 15, message[8], message[9])
    _g(state, 1, 6, 11, 12, message[10], message[11])
    _g(state, 2, 7, 8, 13, message[12], message[13])
    _g(state, 3, 4, 9, 14, message[14], message[15])


def _words_from_bytes(data: bytes, words: int) -> list[int]:
    padded = data + b"\x00" * ((words * 4) - len(data))
    return [int.from_bytes(padded[i * 4 : i * 4 + 4], "little") for i in range(words)]


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def _words_to_bytes(words: list[int]) -> bytes:
    return b"".join((word & U32_MASK).to_bytes(4, "little") for word in words)


def _compress(cv: list[int], block_words: list[int], counter: int, block_len: int, flags: int) -> list[int]:
    state = cv[:] + IV[:4] + [counter & U32_MASK, (counter >> 32) & U32_MASK, block_len, flags]
    message = block_words[:]
    _round(state, message)
    for _ in range(1, 7):
        message = [message[i] for i in MSG_PERM]
        _round(state, message)
    return [(state[i] ^ state[i + 8]) & U32_MASK for i in range(8)] + [
        (state[i + 8] ^ cv[i]) & U32_MASK for i in range(8)
    ]


def _chunk_cv(chunk: bytes, chunk_index: int, key: bytes) -> bytes:
    if len(key) != 32:
        raise ValueError("job key must be 32 bytes")
    if not 0 < len(chunk) <= LEAF_SIZE:
        raise ValueError("chunk length must be 1..1024 bytes")
    cv = _words_from_bytes(key, 8)
    block_count = max(1, (len(chunk) + 63) // 64)
    for block_index in range(block_count):
        block = chunk[block_index * 64 : block_index * 64 + 64]
        flags = FLAG_KEYED_HASH
        if block_index == 0:
            flags |= FLAG_CHUNK_START
        if block_index == block_count - 1:
            flags |= FLAG_CHUNK_END
        out = _compress(cv, _words_from_bytes(block, 16), chunk_index, len(block), flags)
        if block_index == block_count - 1:
            return _words_to_bytes(out[:8])
        cv = out[:8]
    raise AssertionError("unreachable chunk compression state")


def _parent_cv(left: bytes, right: bytes, key: bytes, *, root: bool = False) -> bytes:
    if len(left) != 32 or len(right) != 32:
        raise ValueError("parent children must be 32-byte chaining values")
    cv = _words_from_bytes(key, 8)
    block_words = _words_from_bytes(left + right, 16)
    flags = FLAG_PARENT | FLAG_KEYED_HASH | (FLAG_ROOT if root else 0)
    return _words_to_bytes(_compress(cv, block_words, 0, 64, flags)[:8])


def _matrix_bytes(matrix: np.ndarray, *, rows: int, cols: int) -> bytes:
    arr = np.asarray(matrix, dtype=np.int8)
    if arr.ndim != 2 or arr.shape[1] != cols or arr.shape[0] > rows:
        raise ValueError(f"matrix must be <=({rows}, {cols}), got {arr.shape}")
    out = np.zeros((rows, cols), dtype=np.int8)
    out[: arr.shape[0], :] = arr
    return np.ascontiguousarray(out).tobytes(order="C")


def _validate_signal_range(name: str, matrix: np.ndarray) -> None:
    if matrix.size == 0:
        raise ValueError(f"{name} must not be empty")
    min_value = int(np.min(matrix))
    max_value = int(np.max(matrix))
    if min_value < SIGNAL_MIN or max_value > SIGNAL_MAX:
        raise ValueError(
            f"{name} contains values outside Pearl signal range "
            f"[{SIGNAL_MIN}, {SIGNAL_MAX}]: min={min_value} max={max_value}"
        )


def _proof_dimension(rows: int, k: int) -> int | None:
    if rows <= 0 or k <= 0:
        return None
    byte_count = rows * k
    padded_bytes = ((byte_count + LEAF_SIZE - 1) // LEAF_SIZE) * LEAF_SIZE
    if padded_bytes % k != 0:
        return None
    return padded_bytes // k


def check_useful_share_shape(*, a_rows_with_challenge: int, n: int, k: int, r: int = WIRE_RANK) -> UsefulShapeCheck:
    """Mirror Pearl whitepaper section 4.8 useful-vLLM proof dimension checks."""
    return check_useful_share_config_shape(
        a_rows_with_challenge=a_rows_with_challenge,
        n=n,
        k=k,
        r=r,
        row_count=len(DEFAULT_ROW_INDICES),
        col_count=len(DEFAULT_COL_INDICES),
    )


def check_useful_share_config_shape(
    *,
    a_rows_with_challenge: int,
    n: int,
    k: int,
    r: int,
    row_count: int,
    col_count: int,
) -> UsefulShapeCheck:
    """Validate a useful proof shape against Pearl whitepaper section 4.8."""
    if a_rows_with_challenge > USEFUL_MAX_DIM:
        return UsefulShapeCheck(False, "proof_m_above_useful_max")
    if n > USEFUL_MAX_DIM:
        return UsefulShapeCheck(False, "proof_n_above_useful_max")
    if r not in USEFUL_ALLOWED_RANKS:
        return UsefulShapeCheck(False, "config_r")
    if k <= 0 or k > USEFUL_MAX_K or k % 64 != 0:
        return UsefulShapeCheck(False, "k_dims")
    if k < 16 * r or k > 4 * r * r:
        return UsefulShapeCheck(False, "config_k_rank_range")

    proof_m = _proof_dimension(a_rows_with_challenge, k)
    if proof_m is None:
        return UsefulShapeCheck(False, "a_dims")
    if row_count <= 0 or proof_m < row_count:
        return UsefulShapeCheck(False, "proof_m_no_full_tile", proof_m=proof_m)

    proof_n = _proof_dimension(n, k)
    if proof_n is None:
        return UsefulShapeCheck(False, "b_dims", proof_m=proof_m)
    if col_count <= 0 or proof_n < col_count:
        return UsefulShapeCheck(False, "proof_n_no_full_tile", proof_m=proof_m, proof_n=proof_n)
    if row_count * col_count < USEFUL_MIN_TILE_ENTROPY:
        return UsefulShapeCheck(False, "config_tile_entropy", proof_m=proof_m, proof_n=proof_n)
    if k * (row_count + col_count) > USEFUL_MAX_VERIFIER_WORK:
        return UsefulShapeCheck(False, "config_verifier_work", proof_m=proof_m, proof_n=proof_n)

    return UsefulShapeCheck(True, proof_m=proof_m, proof_n=proof_n)


def choose_useful_tile_indices(
    *,
    a_rows_with_challenge: int,
    n: int,
    k: int,
    r: int = WIRE_RANK,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Choose the proof pattern emitted by the current NVIDIA native kernel.

    Pearl §4.8 allows smaller valid tiles, but the submitted
    MiningConfiguration must match the exact accumulator coordinates hashed by
    the native kernel. Today the CUDA host signal reports the wide proof tile
    used by the Akoya miner: rows {0, 8} and 64 interleaved columns.
    """
    result = check_useful_share_config_shape(
        a_rows_with_challenge=a_rows_with_challenge,
        n=n,
        k=k,
        r=r,
        row_count=len(DEFAULT_ROW_INDICES),
        col_count=len(DEFAULT_COL_INDICES),
    )
    if not result.ok:
        raise ValueError(f"native NVIDIA proof pattern does not fit GEMM: {result.reason}")
    if max(DEFAULT_ROW_INDICES) >= result.proof_m or max(DEFAULT_COL_INDICES) >= result.proof_n:
        raise ValueError("native NVIDIA proof pattern is outside proof dimensions")
    return DEFAULT_ROW_INDICES, DEFAULT_COL_INDICES


def _compute_leaf_indices(row_indices: tuple[int, ...], row_width: int) -> tuple[int, ...]:
    indices: set[int] = set()
    for row in row_indices:
        row_start = row * row_width
        row_end = row_start + row_width - 1
        indices.update(range(row_start // LEAF_SIZE, (row_end // LEAF_SIZE) + 1))
    return tuple(sorted(indices))


def _build_merkle_proof(full_matrix_bytes: bytes, row_indices: tuple[int, ...], row_width: int, job_key: bytes) -> _ProofData:
    if os.getenv("AKOYA_VLLM_DISABLE_NATIVE_MERKLE", "").lower() not in {"1", "true", "yes"}:
        try:
            native = _native_merkle_root_and_proof(
                data=full_matrix_bytes,
                key=job_key,
                row_indices=row_indices,
                row_width=row_width,
            )
            if native.leaf_data:
                return _ProofData(
                    leaf_data=native.leaf_data,
                    leaf_indices=native.leaf_indices,
                    total_leaves=native.total_leaves,
                    siblings=native.siblings,
                    root=native.root,
                )
        except (NativeLibraryError, OSError, ValueError):
            pass

    padded_len = ((len(full_matrix_bytes) + LEAF_SIZE - 1) // LEAF_SIZE) * LEAF_SIZE
    padded = full_matrix_bytes + b"\x00" * (padded_len - len(full_matrix_bytes))
    leaves = [padded[i : i + LEAF_SIZE] for i in range(0, len(padded), LEAF_SIZE)]
    total_leaves = len(leaves)
    leaf_hashes = [_chunk_cv(leaf, i, job_key) for i, leaf in enumerate(leaves)]

    layers: list[list[bytes]] = [leaf_hashes]
    while len(layers[-1]) > 2:
        previous = layers[-1]
        next_layer: list[bytes] = []
        for i in range(0, len(previous), 2):
            if i + 1 < len(previous):
                next_layer.append(_parent_cv(previous[i], previous[i + 1], job_key))
            else:
                next_layer.append(previous[i])
        layers.append(next_layer)

    if len(layers[-1]) == 1:
        root = blake3_digest(leaves[0], key=job_key)
    else:
        root = _parent_cv(layers[-1][0], layers[-1][1], job_key, root=True)

    leaf_indices = _compute_leaf_indices(row_indices, row_width)
    siblings: list[bytes] = []
    current_set = set(leaf_indices)
    level_len = total_leaves
    level = 0
    while level_len > 1 and current_set:
        level_nodes = layers[level]
        for index in sorted(current_set):
            if index & 1:
                if index - 1 not in current_set:
                    siblings.append(level_nodes[index - 1])
            elif index + 1 < level_len and index + 1 not in current_set:
                siblings.append(level_nodes[index + 1])
        current_set = {index // 2 for index in current_set}
        level_len = (level_len >> 1) + (level_len & 1)
        level += 1

    return _ProofData(
        leaf_data=tuple(leaves[index] for index in leaf_indices),
        leaf_indices=leaf_indices,
        total_leaves=total_leaves,
        siblings=tuple(siblings),
        root=root,
    )


def _build_merkle_layers_from_leaf_cvs(leaf_cvs: bytes, job_key: bytes) -> list[list[bytes]]:
    if len(leaf_cvs) == 0 or len(leaf_cvs) % 32:
        raise ValueError("leaf CV buffer must contain whole 32-byte chaining values")
    leaf_hashes = [leaf_cvs[i : i + 32] for i in range(0, len(leaf_cvs), 32)]
    layers: list[list[bytes]] = [leaf_hashes]
    while len(layers[-1]) > 2:
        previous = layers[-1]
        next_layer: list[bytes] = []
        for i in range(0, len(previous), 2):
            if i + 1 < len(previous):
                next_layer.append(_parent_cv(previous[i], previous[i + 1], job_key))
            else:
                next_layer.append(previous[i])
        layers.append(next_layer)
    return layers


def _cache_leaf_cv_layers(
    *,
    job_key: bytes,
    root: bytes,
    leaf_cvs_len: int,
    layers: list[list[bytes]],
) -> None:
    if len(root) != 32:
        return
    key = (bytes(job_key), bytes(root), int(leaf_cvs_len))
    with _LEAF_CV_LAYER_CACHE_LOCK:
        _LEAF_CV_LAYER_CACHE[key] = layers
        _LEAF_CV_LAYER_CACHE.move_to_end(key)
        while len(_LEAF_CV_LAYER_CACHE) > _LEAF_CV_LAYER_CACHE_MAX:
            _LEAF_CV_LAYER_CACHE.popitem(last=False)


def _cached_leaf_cv_layers(
    *,
    job_key: bytes,
    expected_root: bytes | None,
    leaf_cvs_len: int,
) -> list[list[bytes]] | None:
    if not expected_root or len(expected_root) != 32:
        return None
    key = (bytes(job_key), bytes(expected_root), int(leaf_cvs_len))
    with _LEAF_CV_LAYER_CACHE_LOCK:
        layers = _LEAF_CV_LAYER_CACHE.get(key)
        if layers is not None:
            _LEAF_CV_LAYER_CACHE.move_to_end(key)
        return layers


def _close_native_leaf_cv_handle(handle: object) -> None:
    close = getattr(handle, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


def _cached_native_leaf_cv_handle(
    *,
    job_key: bytes,
    expected_root: bytes | None,
    leaf_cvs_len: int,
    total_rows: int,
    row_width: int,
) -> object | None:
    if not expected_root or len(expected_root) != 32:
        return None
    key = (bytes(job_key), bytes(expected_root), int(leaf_cvs_len), int(total_rows), int(row_width))
    with _NATIVE_LEAF_CV_HANDLE_CACHE_LOCK:
        handle = _NATIVE_LEAF_CV_HANDLE_CACHE.get(key)
        if handle is not None:
            _NATIVE_LEAF_CV_HANDLE_CACHE.move_to_end(key)
        return handle


def _cache_native_leaf_cv_handle(
    *,
    job_key: bytes,
    root: bytes,
    leaf_cvs_len: int,
    total_rows: int,
    row_width: int,
    handle: object,
) -> None:
    if _NATIVE_LEAF_CV_HANDLE_CACHE_MAX <= 0 or len(root) != 32:
        _close_native_leaf_cv_handle(handle)
        return
    key = (bytes(job_key), bytes(root), int(leaf_cvs_len), int(total_rows), int(row_width))
    evicted: list[object] = []
    with _NATIVE_LEAF_CV_HANDLE_CACHE_LOCK:
        old = _NATIVE_LEAF_CV_HANDLE_CACHE.pop(key, None)
        if old is not None and old is not handle:
            evicted.append(old)
        _NATIVE_LEAF_CV_HANDLE_CACHE[key] = handle
        _NATIVE_LEAF_CV_HANDLE_CACHE.move_to_end(key)
        while len(_NATIVE_LEAF_CV_HANDLE_CACHE) > _NATIVE_LEAF_CV_HANDLE_CACHE_MAX:
            _, old = _NATIVE_LEAF_CV_HANDLE_CACHE.popitem(last=False)
            evicted.append(old)
    for old in evicted:
        _close_native_leaf_cv_handle(old)


def prime_leaf_cv_merkle_cache(
    *,
    leaf_cvs: bytes,
    job_key: bytes,
    expected_root: bytes | None = None,
) -> bytes:
    """Build and cache Merkle layers for stable native leaf CV buffers."""
    cached = _cached_leaf_cv_layers(
        job_key=job_key,
        expected_root=expected_root,
        leaf_cvs_len=len(leaf_cvs),
    )
    if cached is not None and expected_root is not None:
        return expected_root
    layers = _build_merkle_layers_from_leaf_cvs(leaf_cvs, job_key)
    root = _root_from_leaf_cv_layers(layers, job_key)
    if expected_root is not None and len(expected_root) == 32 and root != expected_root:
        raise ValueError("leaf CV root does not match expected root")
    _cache_leaf_cv_layers(
        job_key=job_key,
        root=root,
        leaf_cvs_len=len(leaf_cvs),
        layers=layers,
    )
    return root


def _root_from_leaf_cv_layers(layers: list[list[bytes]], job_key: bytes) -> bytes:
    top = layers[-1]
    if len(top) == 1:
        # Production useful-share matrices have many leaves. A single-leaf
        # proof cannot be reconstructed from leaf CVs alone because BLAKE3's
        # root flag changes the final compression.
        raise ValueError("single-leaf proof requires full leaf bytes")
    return _parent_cv(top[0], top[1], job_key, root=True)


def _leaf_data_from_selected_rows(
    *,
    row_indices: tuple[int, ...],
    selected_rows: np.ndarray,
    row_width: int,
    leaf_indices: tuple[int, ...],
) -> tuple[bytes, ...]:
    if row_width % LEAF_SIZE:
        raise ValueError("fast leaf-CV proof requires row width to be a multiple of leaf size")
    rows = np.asarray(selected_rows, dtype=np.int8)
    if rows.ndim != 2 or rows.shape != (len(row_indices), row_width):
        raise ValueError(
            f"selected rows shape mismatch: got {rows.shape}, expected {(len(row_indices), row_width)}"
        )
    row_bytes = {
        int(row): np.ascontiguousarray(rows[index]).tobytes(order="C")
        for index, row in enumerate(row_indices)
    }
    out: list[bytes] = []
    for leaf_index in leaf_indices:
        leaf_start = leaf_index * LEAF_SIZE
        row = leaf_start // row_width
        row_offset = leaf_start - row * row_width
        try:
            data = row_bytes[row][row_offset : row_offset + LEAF_SIZE]
        except KeyError as exc:
            raise ValueError(f"missing selected row data for leaf {leaf_index}") from exc
        if len(data) != LEAF_SIZE:
            data += b"\x00" * (LEAF_SIZE - len(data))
        out.append(data)
    return tuple(out)


def _build_merkle_proof_from_leaf_cvs(
    *,
    leaf_cvs: bytes,
    row_indices: tuple[int, ...],
    selected_rows: np.ndarray,
    row_width: int,
    total_rows: int,
    job_key: bytes,
    expected_root: bytes | None = None,
) -> _ProofData:
    total_bytes = int(total_rows) * int(row_width)
    total_leaves = (total_bytes + LEAF_SIZE - 1) // LEAF_SIZE
    if total_leaves <= 0:
        raise ValueError("matrix must contain at least one leaf")
    if len(leaf_cvs) != total_leaves * 32:
        raise ValueError(
            f"leaf CV length mismatch: got {len(leaf_cvs)}, expected {total_leaves * 32}"
        )
    leaf_indices = _compute_leaf_indices(row_indices, row_width)
    leaf_data = _leaf_data_from_selected_rows(
        row_indices=row_indices,
        selected_rows=selected_rows,
        row_width=row_width,
        leaf_indices=leaf_indices,
    )
    layers = _cached_leaf_cv_layers(
        job_key=job_key,
        expected_root=expected_root,
        leaf_cvs_len=len(leaf_cvs),
    )
    if layers is None:
        if os.getenv("AKOYA_VLLM_DISABLE_NATIVE_MERKLE", "").lower() not in {"1", "true", "yes"}:
            try:
                handle = _cached_native_leaf_cv_handle(
                    job_key=job_key,
                    expected_root=expected_root,
                    leaf_cvs_len=len(leaf_cvs),
                    total_rows=total_rows,
                    row_width=row_width,
                )
                if handle is None:
                    handle = _build_native_leaf_cv_merkle_handle(
                        leaf_cvs=leaf_cvs,
                        key=job_key,
                        num_rows=total_rows,
                        row_width=row_width,
                        expected_root=expected_root,
                    )
                    _cache_native_leaf_cv_handle(
                        job_key=job_key,
                        root=handle.root,
                        leaf_cvs_len=len(leaf_cvs),
                        total_rows=total_rows,
                        row_width=row_width,
                        handle=handle,
                    )
                native = handle.proof(leaf_data=leaf_data, row_indices=row_indices)
                if expected_root is not None and len(expected_root) == 32 and native.root != expected_root:
                    raise ValueError("leaf CV root does not match expected root")
                return _ProofData(
                    leaf_data=leaf_data,
                    leaf_indices=native.leaf_indices,
                    total_leaves=native.total_leaves,
                    siblings=native.siblings,
                    root=native.root,
                )
            except (NativeLibraryError, OSError, AttributeError):
                try:
                    native = _native_merkle_proof_from_leaf_cvs(
                        leaf_cvs=leaf_cvs,
                        leaf_data=leaf_data,
                        key=job_key,
                        row_indices=row_indices,
                        num_rows=total_rows,
                        row_width=row_width,
                    )
                    if expected_root is not None and len(expected_root) == 32 and native.root != expected_root:
                        raise ValueError("leaf CV root does not match expected root")
                    return _ProofData(
                        leaf_data=leaf_data,
                        leaf_indices=native.leaf_indices,
                        total_leaves=native.total_leaves,
                        siblings=native.siblings,
                        root=native.root,
                    )
                except (NativeLibraryError, OSError, AttributeError):
                    pass
        layers = _build_merkle_layers_from_leaf_cvs(leaf_cvs, job_key)
        root = _root_from_leaf_cv_layers(layers, job_key)
        _cache_leaf_cv_layers(
            job_key=job_key,
            root=root,
            leaf_cvs_len=len(leaf_cvs),
            layers=layers,
        )
    else:
        root = bytes(expected_root or b"")
    if expected_root is not None and len(expected_root) == 32 and root != expected_root:
        raise ValueError("leaf CV root does not match expected root")

    siblings: list[bytes] = []
    current_set = set(leaf_indices)
    level_len = total_leaves
    level = 0
    while level_len > 1 and current_set:
        level_nodes = layers[level]
        for index in sorted(current_set):
            if index & 1:
                if index - 1 not in current_set:
                    siblings.append(level_nodes[index - 1])
            elif index + 1 < level_len and index + 1 not in current_set:
                siblings.append(level_nodes[index + 1])
        current_set = {index // 2 for index in current_set}
        level_len = (level_len >> 1) + (level_len & 1)
        level += 1

    return _ProofData(
        leaf_data=leaf_data,
        leaf_indices=leaf_indices,
        total_leaves=total_leaves,
        siblings=tuple(siblings),
        root=root,
    )


def _to_proto_proof(proof: _ProofData) -> miner_pb2.MerkleProof:
    return miner_pb2.MerkleProof(
        leaf_data=list(proof.leaf_data),
        leaf_indices=list(proof.leaf_indices),
        total_leaves=proof.total_leaves,
        siblings=list(proof.siblings),
    )


def _extract_rows(matrix: np.ndarray, row_indices: tuple[int, ...]) -> np.ndarray:
    return np.ascontiguousarray(matrix[np.array(row_indices, dtype=np.int64), :], dtype=np.int8)


def _prepend_a_challenge_rows(a_matrix: np.ndarray, b_seed: bytes, audit_k: int) -> np.ndarray:
    a = np.asarray(a_matrix, dtype=np.int8)
    challenge_rows = max(1, int(audit_k))
    challenge = generate_a_challenge_rows(b_seed, a.shape[1], rows=challenge_rows)
    return np.vstack([challenge, a]).astype(np.int8, copy=False)


def _serialize_a_audit_proof(proof: _ProofData) -> bytes:
    return _to_proto_proof(proof).SerializeToString()


def target_to_u32_words(value: int) -> tuple[int, ...]:
    if value < 0:
        raise ValueError("target cannot be negative")
    value = min(value, (1 << 256) - 1)
    return tuple((value >> (32 * i)) & U32_MASK for i in range(8))


def _resolve_pool_seed(pool_seed: bytes | None, b_seed: bytes | None) -> bytes:
    # V3 useful-vLLM uses the proto b_seed field as an opaque pool binding
    # seed. Prefer the internal name while accepting b_seed at wire boundaries.
    value = pool_seed if pool_seed is not None else b_seed
    if value is None:
        raise ValueError("pool_seed is required")
    if len(value) != 32:
        raise ValueError("pool_seed must be 32 bytes")
    return bytes(value)


def _resolve_claimed_hash(computed_hash: bytes, claimed_hash_override: bytes | None) -> bytes:
    if claimed_hash_override is None:
        return computed_hash
    claimed = bytes(claimed_hash_override)
    if len(claimed) != 32:
        raise ValueError("claimed_hash_override must be 32 bytes")
    return claimed


def _claimed_hash_override_bytes(claimed_hash_override: bytes | None) -> bytes | None:
    if claimed_hash_override is None:
        return None
    claimed = bytes(claimed_hash_override)
    if len(claimed) != 32:
        raise ValueError("claimed_hash_override must be 32 bytes")
    return claimed


def _rotl32(value: int, bits: int) -> int:
    return ((value << bits) | (value >> (32 - bits))) & U32_MASK


def _compute_jackpot_clamped(
    *,
    a_strips: np.ndarray,
    bt_strips: np.ndarray,
    noise,
    rank: int,
) -> tuple[int, ...]:
    a = np.clip(a_strips.astype(np.int32) + noise.a.astype(np.int32), -128, 127).astype(np.int32)
    b = np.clip(bt_strips.astype(np.int32) + noise.b.astype(np.int32), -128, 127).astype(np.int32)
    h, k = a.shape
    w = b.shape[0]
    if b.shape[1] != k:
        raise ValueError("A and B strips must have the same common dimension")

    jackpot_tile = np.zeros((h, w), dtype=np.int64)
    jackpot = [0] * 16
    for ll in range(rank, k + 1, rank):
        left = a[:, ll - rank : ll].astype(np.int64)
        right = b[:, ll - rank : ll].astype(np.int64)
        jackpot_tile += left @ right.T
        as_u32 = jackpot_tile.astype(np.int32).view(np.uint32)
        xored = int(np.bitwise_xor.reduce(as_u32.reshape(-1), initial=np.uint32(0)))
        tid = (ll // rank - 1) % 16
        jackpot[tid] = _rotl32(jackpot[tid], 13) ^ xored
    return tuple(value & 0xFFFFFFFF for value in jackpot)


def _compute_jackpot_for_pairs_clamped(
    *,
    a_strips: np.ndarray,
    bt_strips: np.ndarray,
    noise,
    rank: int,
    row_indices: tuple[int, ...],
    col_indices: tuple[int, ...],
    register_pairs: tuple[tuple[int, int], ...],
) -> tuple[int, ...]:
    a = np.clip(a_strips.astype(np.int32) + noise.a.astype(np.int32), -128, 127).astype(np.int32)
    b = np.clip(bt_strips.astype(np.int32) + noise.b.astype(np.int32), -128, 127).astype(np.int32)
    if a.shape[0] != len(row_indices):
        raise ValueError("A strips do not match row index count")
    if b.shape[0] != len(col_indices):
        raise ValueError("B strips do not match column index count")
    if a.shape[1] != b.shape[1]:
        raise ValueError("A and B strips must have the same common dimension")

    row_positions = {int(row): pos for pos, row in enumerate(row_indices)}
    col_positions = {int(col): pos for pos, col in enumerate(col_indices)}
    pair_positions: list[tuple[int, int]] = []
    for row, col in register_pairs:
        try:
            pair_positions.append((row_positions[int(row)], col_positions[int(col)]))
        except KeyError as exc:
            raise ValueError(f"register pair {(row, col)} is outside selected strips") from exc

    k = a.shape[1]
    pair_accum = np.zeros((len(pair_positions),), dtype=np.int64)
    jackpot = [0] * 16
    for ll in range(rank, k + 1, rank):
        for pair_index, (row_pos, col_pos) in enumerate(pair_positions):
            left = a[row_pos, ll - rank : ll].astype(np.int64)
            right = b[col_pos, ll - rank : ll].astype(np.int64)
            pair_accum[pair_index] += int(left @ right)
        as_u32 = pair_accum.astype(np.int32).view(np.uint32)
        xored = int(np.bitwise_xor.reduce(as_u32.reshape(-1), initial=np.uint32(0)))
        tid = (ll // rank - 1) % 16
        jackpot[tid] = _rotl32(jackpot[tid], 13) ^ xored
    return tuple(value & 0xFFFFFFFF for value in jackpot)


def _verify_native_claimed_hash_enabled() -> bool:
    return os.getenv("AKOYA_VLLM_VERIFY_NATIVE_CLAIMED_HASH", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def build_useful_b_commitment(
    *,
    sigma: bytes,
    b_t: np.ndarray,
    k: int,
    row_indices: tuple[int, ...] = DEFAULT_ROW_INDICES,
    col_indices: tuple[int, ...] = DEFAULT_COL_INDICES,
) -> UsefulBCommitment:
    b = np.asarray(b_t, dtype=np.int8)
    if len(sigma) == 0:
        raise ValueError("sigma is required")
    if b.ndim != 2 or b.shape[1] != k:
        raise ValueError(f"B_t shape mismatch: B_t={b.shape} k={k}")
    n = max(MIN_N, int(b.shape[0]))
    if max(col_indices) >= n:
        raise ValueError("column indices exceed padded proof dimensions")

    config = config_from_indices(
        common_dim=k,
        rank=WIRE_RANK,
        row_indices=row_indices,
        col_indices=col_indices,
    )
    job_key = blake3_digest(sigma + config.to_bytes())
    b_full = _matrix_bytes(b, rows=n, cols=k)
    b_proof = _build_merkle_proof(b_full, col_indices, k, job_key)
    return UsefulBCommitment(hash_b=b_proof.root, n=n, k=k)


def build_useful_pow_context_from_hash_b(
    *,
    sigma: bytes,
    target_nbits: int,
    a_matrix: np.ndarray,
    hash_b: bytes,
    n: int,
    pool_seed: bytes | None = None,
    b_seed: bytes | None = None,
    row_indices: tuple[int, ...] = DEFAULT_ROW_INDICES,
    col_indices: tuple[int, ...] = DEFAULT_COL_INDICES,
    audit_k: int = 1,
) -> UsefulPowContext:
    a = np.asarray(a_matrix, dtype=np.int8)
    if len(sigma) == 0:
        raise ValueError("sigma is required")
    pool_seed_bytes = _resolve_pool_seed(pool_seed, b_seed)
    if len(hash_b) != 32:
        raise ValueError("hash_b must be 32 bytes")
    if a.ndim != 2:
        raise ValueError(f"A must be 2D, got {a.shape}")
    a_mining = _prepend_a_challenge_rows(a, pool_seed_bytes, audit_k)
    k = int(a_mining.shape[1])
    m = max(MIN_M, int(a_mining.shape[0]))
    n = max(MIN_N, int(n))
    share_shape = check_useful_share_config_shape(
        a_rows_with_challenge=m,
        n=n,
        k=k,
        r=WIRE_RANK,
        row_count=len(row_indices),
        col_count=len(col_indices),
    )
    if not share_shape.ok:
        raise ValueError(f"useful share shape is not pool-verifiable: {share_shape.reason}")
    if max(row_indices) >= m or max(col_indices) >= n:
        raise ValueError("tile indices exceed padded proof dimensions")

    config = config_from_indices(
        common_dim=k,
        rank=WIRE_RANK,
        row_indices=row_indices,
        col_indices=col_indices,
    )
    config_bytes = config.to_bytes()
    job_key = blake3_digest(sigma + config_bytes)

    a_full = _matrix_bytes(a_mining, rows=m, cols=k)
    a_proof = _build_merkle_proof(a_full, row_indices, k, job_key)
    b_noise_seed = blake3_digest(job_key + hash_b)
    a_noise_seed = blake3_digest(b_noise_seed + a_proof.root)
    target_bound = adjusted_difficulty_bound(target_nbits, config)

    return UsefulPowContext(
        config=config,
        target_bound=target_bound,
        target_words=target_to_u32_words(target_bound),
        job_key=job_key,
        hash_a=a_proof.root,
        hash_b=hash_b,
        pow_key=a_noise_seed,
        m=m,
        n=n,
        k=k,
    )


def build_useful_pow_context(
    *,
    sigma: bytes,
    target_nbits: int,
    a_matrix: np.ndarray,
    b_t: np.ndarray,
    pool_seed: bytes | None = None,
    b_seed: bytes | None = None,
    row_indices: tuple[int, ...] = DEFAULT_ROW_INDICES,
    col_indices: tuple[int, ...] = DEFAULT_COL_INDICES,
    audit_k: int = 1,
) -> UsefulPowContext:
    a = np.asarray(a_matrix, dtype=np.int8)
    b = np.asarray(b_t, dtype=np.int8)
    if len(sigma) == 0:
        raise ValueError("sigma is required")
    pool_seed_bytes = _resolve_pool_seed(pool_seed, b_seed)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError(f"A/B shape mismatch: A={a.shape} B_t={b.shape}")
    commitment = build_useful_b_commitment(
        sigma=sigma,
        b_t=b,
        k=int(a.shape[1]),
        row_indices=row_indices,
        col_indices=col_indices,
    )
    return build_useful_pow_context_from_hash_b(
        sigma=sigma,
        pool_seed=pool_seed_bytes,
        target_nbits=target_nbits,
        a_matrix=a,
        hash_b=commitment.hash_b,
        n=commitment.n,
        row_indices=row_indices,
        col_indices=col_indices,
        audit_k=audit_k,
    )


def build_useful_wire_share(
    *,
    sigma: bytes,
    target_nbits: int,
    a_matrix: np.ndarray,
    b_t: np.ndarray,
    pool_seed: bytes | None = None,
    b_seed: bytes | None = None,
    native_signal: bytes = b"\x01",
    row_indices: tuple[int, ...] = DEFAULT_ROW_INDICES,
    col_indices: tuple[int, ...] = DEFAULT_COL_INDICES,
    audit_k: int = 1,
    claimed_hash_override: bytes | None = None,
) -> WireShareBuildResult:
    a = np.asarray(a_matrix, dtype=np.int8)
    b = np.asarray(b_t, dtype=np.int8)
    if len(sigma) == 0:
        raise ValueError("sigma is required")
    pool_seed_bytes = _resolve_pool_seed(pool_seed, b_seed)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError(f"A/B shape mismatch: A={a.shape} B_t={b.shape}")
    if a.shape[1] < MIN_K:
        raise ValueError(f"K={a.shape[1]} is below pool minimum {MIN_K}")
    context = build_useful_pow_context(
        sigma=sigma,
        pool_seed=pool_seed_bytes,
        target_nbits=target_nbits,
        a_matrix=a,
        b_t=b,
        row_indices=row_indices,
        col_indices=col_indices,
        audit_k=audit_k,
    )
    a_mining = _prepend_a_challenge_rows(a, pool_seed_bytes, audit_k)
    k = context.k
    m = context.m
    n = context.n
    config = context.config
    config_bytes = config.to_bytes()
    job_key = context.job_key

    a_full = _matrix_bytes(a_mining, rows=m, cols=k)
    b_full = _matrix_bytes(b, rows=n, cols=k)
    a_proof = _build_merkle_proof(a_full, row_indices, k, job_key)
    a_audit_rows = tuple(range(max(1, int(audit_k))))
    a_audit_proof = _build_merkle_proof(a_full, a_audit_rows, k, job_key)
    b_proof = _build_merkle_proof(b_full, col_indices, k, job_key)

    a_slice = _extract_rows(a_mining, row_indices)
    b_slice = _extract_rows(b if b.shape[0] >= max(col_indices) + 1 else np.zeros((n, k), dtype=np.int8), col_indices)
    b_noise_seed = blake3_digest(job_key + b_proof.root)
    a_noise_seed = blake3_digest(b_noise_seed + a_proof.root)
    noise = compute_noise_for_indices(
        k=k,
        rank=WIRE_RANK,
        seeds=(b_noise_seed, a_noise_seed),
        a_row_indices=row_indices,
        b_col_indices=col_indices,
    )
    jackpot = compute_jackpot(
        a_strips=a_slice,
        bt_strips=b_slice,
        noise=noise,
        rank=WIRE_RANK,
    )
    computed_hash = compute_jackpot_hash(jackpot, a_noise_seed)
    claimed_hash = _resolve_claimed_hash(computed_hash, claimed_hash_override)
    target_bound = context.target_bound
    meets_target = hash_meets_target(claimed_hash, target_nbits, config)

    submission = miner_pb2.ShareSubmission(
        sigma=sigma,
        config_bytes=config_bytes,
        hash_a=a_proof.root,
        hash_b=b_proof.root,
        a_slice=a_slice.tobytes(order="C"),
        b_slice=b_slice.tobytes(order="C"),
        a_proof=_to_proto_proof(a_proof),
        b_proof=_to_proto_proof(b_proof),
        claimed_hash=claimed_hash,
        claimed_difficulty_nbits=target_nbits,
        tile_row=int(row_indices[0]),
        tile_col=int(col_indices[0]),
        m=m,
        n=n,
        b_seed=pool_seed_bytes,
        audit_proof=miner_pb2.AuditProof(siblings=_serialize_a_audit_proof(a_audit_proof)),
        protocol_version=3,
        useful_share=miner_pb2.UsefulShare(native_signal=native_signal),
    )
    return WireShareBuildResult(
        submission=submission,
        computed_hash=claimed_hash,
        hash_a=a_proof.root,
        hash_b=b_proof.root,
        config=config,
        target_bound=target_bound,
        meets_target=meets_target,
        m=m,
        n=n,
        k=k,
    )


def build_useful_wire_share_from_leaf_cvs(
    *,
    sigma: bytes,
    target_nbits: int,
    a_slice: np.ndarray,
    b_slice: np.ndarray,
    a_audit_slice: np.ndarray,
    a_leaf_cvs: bytes,
    b_leaf_cvs: bytes,
    proof_m: int,
    proof_n: int,
    proof_k: int,
    pool_seed: bytes | None = None,
    b_seed: bytes | None = None,
    native_signal: bytes = b"\x01",
    row_indices: tuple[int, ...] = DEFAULT_ROW_INDICES,
    col_indices: tuple[int, ...] = DEFAULT_COL_INDICES,
    audit_k: int = 1,
    claimed_hash_override: bytes | None = None,
    expected_hash_a: bytes | None = None,
    expected_hash_b: bytes | None = None,
) -> WireShareBuildResult:
    if len(sigma) == 0:
        raise ValueError("sigma is required")
    pool_seed_bytes = _resolve_pool_seed(pool_seed, b_seed)
    k = int(proof_k)
    m = max(MIN_M, int(proof_m))
    n = max(MIN_N, int(proof_n))
    share_shape = check_useful_share_config_shape(
        a_rows_with_challenge=m,
        n=n,
        k=k,
        r=WIRE_RANK,
        row_count=len(row_indices),
        col_count=len(col_indices),
    )
    if not share_shape.ok:
        raise ValueError(f"useful share shape is not pool-verifiable: {share_shape.reason}")
    if max(row_indices) >= m or max(col_indices) >= n:
        raise ValueError("tile indices exceed padded proof dimensions")

    a_slice_arr = np.ascontiguousarray(a_slice, dtype=np.int8)
    b_slice_arr = np.ascontiguousarray(b_slice, dtype=np.int8)
    a_audit_arr = np.ascontiguousarray(a_audit_slice, dtype=np.int8)
    a_audit_rows = tuple(range(max(1, int(audit_k))))

    config = config_from_indices(
        common_dim=k,
        rank=WIRE_RANK,
        row_indices=row_indices,
        col_indices=col_indices,
    )
    config_bytes = config.to_bytes()
    job_key = blake3_digest(sigma + config_bytes)
    try:
        a_proof = _build_merkle_proof_from_leaf_cvs(
            leaf_cvs=a_leaf_cvs,
            row_indices=row_indices,
            selected_rows=a_slice_arr,
            row_width=k,
            total_rows=m,
            job_key=job_key,
            expected_root=expected_hash_a,
        )
    except Exception as exc:
        rebuilt_root = ""
        try:
            rebuilt = _build_merkle_proof_from_leaf_cvs(
                leaf_cvs=a_leaf_cvs,
                row_indices=row_indices,
                selected_rows=a_slice_arr,
                row_width=k,
                total_rows=m,
                job_key=job_key,
            )
            rebuilt_root = rebuilt.root.hex()
        except Exception:
            rebuilt_root = ""
        _emit_wire_probe(
            "dense_wire_share_leaf_root_mismatch",
            side="a_tile",
            error=str(exc),
            expected_hash=expected_hash_a.hex() if expected_hash_a else "",
            rebuilt_hash=rebuilt_root,
            leaf_cvs_len=len(a_leaf_cvs),
            total_rows=m,
            row_width=k,
            row_indices=list(row_indices),
        )
        raise
    try:
        a_audit_proof = _build_merkle_proof_from_leaf_cvs(
            leaf_cvs=a_leaf_cvs,
            row_indices=a_audit_rows,
            selected_rows=a_audit_arr,
            row_width=k,
            total_rows=m,
            job_key=job_key,
            expected_root=expected_hash_a,
        )
    except Exception as exc:
        _emit_wire_probe(
            "dense_wire_share_leaf_root_mismatch",
            side="a_audit",
            error=str(exc),
            expected_hash=expected_hash_a.hex() if expected_hash_a else "",
            leaf_cvs_len=len(a_leaf_cvs),
            total_rows=m,
            row_width=k,
            row_indices=list(a_audit_rows),
        )
        raise
    try:
        b_proof = _build_merkle_proof_from_leaf_cvs(
            leaf_cvs=b_leaf_cvs,
            row_indices=col_indices,
            selected_rows=b_slice_arr,
            row_width=k,
            total_rows=n,
            job_key=job_key,
            expected_root=expected_hash_b,
        )
    except Exception as exc:
        _emit_wire_probe(
            "dense_wire_share_leaf_root_mismatch",
            side="b_tile",
            error=str(exc),
            expected_hash=expected_hash_b.hex() if expected_hash_b else "",
            leaf_cvs_len=len(b_leaf_cvs),
            total_rows=n,
            row_width=k,
            row_indices=list(col_indices),
        )
        raise

    b_noise_seed = blake3_digest(job_key + b_proof.root)
    a_noise_seed = blake3_digest(b_noise_seed + a_proof.root)
    noise = compute_noise_for_indices(
        k=k,
        rank=WIRE_RANK,
        seeds=(b_noise_seed, a_noise_seed),
        a_row_indices=row_indices,
        b_col_indices=col_indices,
    )
    jackpot = compute_jackpot(
        a_strips=a_slice_arr,
        bt_strips=b_slice_arr,
        noise=noise,
        rank=WIRE_RANK,
    )
    computed_hash = compute_jackpot_hash(jackpot, a_noise_seed)
    claimed_hash = _resolve_claimed_hash(computed_hash, claimed_hash_override)
    target_bound = adjusted_difficulty_bound(target_nbits, config)
    meets_target = hash_meets_target(claimed_hash, target_nbits, config)

    submission = miner_pb2.ShareSubmission(
        sigma=sigma,
        config_bytes=config_bytes,
        hash_a=a_proof.root,
        hash_b=b_proof.root,
        a_slice=a_slice_arr.tobytes(order="C"),
        b_slice=b_slice_arr.tobytes(order="C"),
        a_proof=_to_proto_proof(a_proof),
        b_proof=_to_proto_proof(b_proof),
        claimed_hash=claimed_hash,
        claimed_difficulty_nbits=target_nbits,
        tile_row=int(row_indices[0]),
        tile_col=int(col_indices[0]),
        m=m,
        n=n,
        b_seed=pool_seed_bytes,
        audit_proof=miner_pb2.AuditProof(siblings=_serialize_a_audit_proof(a_audit_proof)),
        protocol_version=3,
        useful_share=miner_pb2.UsefulShare(native_signal=native_signal),
    )
    return WireShareBuildResult(
        submission=submission,
        computed_hash=claimed_hash,
        hash_a=a_proof.root,
        hash_b=b_proof.root,
        config=config,
        target_bound=target_bound,
        meets_target=meets_target,
        m=m,
        n=n,
        k=k,
    )


def build_moe_useful_wire_share(
    *,
    sigma: bytes,
    target_nbits: int,
    a_matrix: np.ndarray,
    b_t_stacked: np.ndarray,
    routing_data: np.ndarray,
    routing_end_offsets: tuple[int, ...],
    expert_index: int,
    num_experts: int,
    top_k: int,
    pool_seed: bytes | None = None,
    b_seed: bytes | None = None,
    native_signal: bytes = b"\x01",
    inner_row_indices: tuple[int, ...] = tuple(range(16)),
    inner_col_indices: tuple[int, ...] = tuple(range(16)),
    register_pairs: tuple[tuple[int, int], ...] | None = None,
    audit_k: int = 1,
    claimed_hash_override: bytes | None = None,
) -> WireShareBuildResult:
    if len(sigma) == 0:
        raise ValueError("sigma is required")
    pool_seed_bytes = _resolve_pool_seed(pool_seed, b_seed)
    a = np.asarray(a_matrix, dtype=np.int8)
    b = np.asarray(b_t_stacked, dtype=np.int8)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError(f"A/B shape mismatch: A={a.shape} B_t={b.shape}")
    _validate_signal_range("A", a)
    _validate_signal_range("B_t", b)
    if num_experts <= 0 or top_k <= 0 or top_k >= num_experts:
        raise ValueError("invalid MoE expert/top_k parameters")
    if expert_index < 0 or expert_index >= num_experts:
        raise ValueError("expert_index is outside num_experts")
    if len(routing_end_offsets) != num_experts:
        raise ValueError("routing_end_offsets length must equal num_experts")

    k = int(a.shape[1])
    m = int(a.shape[0])
    total_n = int(b.shape[0])
    if total_n % num_experts:
        raise ValueError("stacked B rows must be divisible by num_experts")
    n_per_expert = total_n // num_experts
    if routing_end_offsets[-1] != m * top_k:
        raise ValueError("routing_end_offsets[-1] must equal M * top_k")
    if max(inner_row_indices) >= m or max(inner_col_indices) >= n_per_expert:
        raise ValueError("inner MoE tile indices exceed proof dimensions")
    if max(inner_row_indices) >= (routing_end_offsets[expert_index] - (routing_end_offsets[expert_index - 1] if expert_index else 0)):
        raise ValueError("inner MoE row indices exceed expert routing segment")

    share_shape = check_useful_share_config_shape(
        a_rows_with_challenge=m,
        n=n_per_expert,
        k=k,
        r=WIRE_RANK,
        row_count=len(inner_row_indices),
        col_count=len(inner_col_indices),
    )
    if not share_shape.ok:
        raise ValueError(f"useful MoE share shape is not pool-verifiable: {share_shape.reason}")

    routing = np.asarray(routing_data, dtype=np.uint32).reshape(-1)
    if routing.size != m * top_k:
        raise ValueError("routing_data length must equal M * top_k")
    routing_start = 0 if expert_index == 0 else routing_end_offsets[expert_index - 1]
    routing_slots = tuple(routing_start + row for row in inner_row_indices)
    outer_row_indices = tuple(int(routing[slot]) for slot in routing_slots)
    if any(row < 0 or row >= m for row in outer_row_indices):
        raise ValueError("routing_data maps tile rows outside A")
    if any(a_row >= b_row for a_row, b_row in zip(outer_row_indices, outer_row_indices[1:], strict=False)):
        raise ValueError("outer A row indices must be sorted and unique")

    global_col_indices = tuple(expert_index * n_per_expert + col for col in inner_col_indices)
    config = config_from_indices(
        common_dim=k,
        rank=WIRE_RANK,
        row_indices=inner_row_indices,
        col_indices=inner_col_indices,
        moe=MoEConfiguration(experts=num_experts, top_k=top_k),
    )
    config_bytes = config.to_bytes()
    job_key = blake3_digest(sigma + config_bytes)

    a_full = _matrix_bytes(a, rows=m, cols=k)
    b_full = _matrix_bytes(b, rows=total_n, cols=k)
    routing_bytes = np.ascontiguousarray(routing, dtype=np.uint32).tobytes(order="C")
    a_proof = _build_merkle_proof(a_full, outer_row_indices, k, job_key)
    a_audit_rows = tuple(range(max(1, int(audit_k))))
    a_audit_proof = _build_merkle_proof(a_full, a_audit_rows, k, job_key)
    b_proof = _build_merkle_proof(b_full, global_col_indices, k, job_key)
    routing_proof = _build_merkle_proof(routing_bytes, routing_slots, sizeof_uint32(), job_key)

    a_slice = _extract_rows(a, outer_row_indices)
    b_slice = _extract_rows(b, global_col_indices)
    seeds = moe_commitment_hash(
        job_key,
        a_proof.root,
        b_proof.root,
        routing_proof.root,
        tuple(int(value) for value in routing_end_offsets),
    )
    noise = compute_noise_for_indices(
        k=k,
        rank=WIRE_RANK,
        seeds=seeds,
        a_row_indices=inner_row_indices,
        b_col_indices=inner_col_indices,
    )
    jackpot = compute_jackpot(
        a_strips=a_slice,
        bt_strips=b_slice,
        noise=noise,
        rank=WIRE_RANK,
    )
    computed_hash = compute_jackpot_hash(jackpot, seeds[1])
    claimed_hash = _resolve_claimed_hash(computed_hash, claimed_hash_override)
    target_bound = adjusted_difficulty_bound(target_nbits, config)
    meets_target = hash_meets_target(claimed_hash, target_nbits, config)

    useful_moe = miner_pb2.UsefulMoeShare(
        expert_index=expert_index,
        routing_hash=routing_proof.root,
        routing_proof=_to_proto_proof(routing_proof),
    )
    useful_moe.routing_end_offsets.extend(int(value) for value in routing_end_offsets)

    submission = miner_pb2.ShareSubmission(
        sigma=sigma,
        config_bytes=config_bytes,
        hash_a=a_proof.root,
        hash_b=b_proof.root,
        a_slice=a_slice.tobytes(order="C"),
        b_slice=b_slice.tobytes(order="C"),
        a_proof=_to_proto_proof(a_proof),
        b_proof=_to_proto_proof(b_proof),
        claimed_hash=claimed_hash,
        claimed_difficulty_nbits=target_nbits,
        tile_row=int(inner_row_indices[0]),
        tile_col=int(inner_col_indices[0]),
        m=m,
        n=n_per_expert,
        b_seed=pool_seed_bytes,
        audit_proof=miner_pb2.AuditProof(siblings=_serialize_a_audit_proof(a_audit_proof)),
        protocol_version=3,
        useful_share=miner_pb2.UsefulShare(native_signal=native_signal, moe=useful_moe),
    )
    return WireShareBuildResult(
        submission=submission,
        computed_hash=claimed_hash,
        hash_a=a_proof.root,
        hash_b=b_proof.root,
        config=config,
        target_bound=target_bound,
        meets_target=meets_target,
        m=m,
        n=n_per_expert,
        k=k,
    )


def build_moe_useful_wire_share_from_b_leaf_cvs(
    *,
    sigma: bytes,
    target_nbits: int,
    a_matrix: np.ndarray,
    b_slice: np.ndarray,
    b_leaf_cvs: bytes,
    b_total_rows: int,
    a_leaf_cvs: bytes | None = None,
    a_total_rows: int | None = None,
    routing_data: np.ndarray,
    routing_end_offsets: tuple[int, ...],
    expert_index: int,
    num_experts: int,
    top_k: int,
    pool_seed: bytes | None = None,
    b_seed: bytes | None = None,
    native_signal: bytes = b"\x01",
    inner_row_indices: tuple[int, ...] = tuple(range(16)),
    inner_col_indices: tuple[int, ...] = tuple(range(16)),
    register_pairs: tuple[tuple[int, int], ...] | None = None,
    audit_k: int = 1,
    expected_hash_a: bytes | None = None,
    expected_hash_b: bytes | None = None,
    expected_routing_hash: bytes | None = None,
    claimed_hash_override: bytes | None = None,
) -> WireShareBuildResult:
    timing_started = time.perf_counter()
    if len(sigma) == 0:
        raise ValueError("sigma is required")
    pool_seed_bytes = _resolve_pool_seed(pool_seed, b_seed)
    a = np.asarray(a_matrix, dtype=np.int8)
    b_selected = np.ascontiguousarray(b_slice, dtype=np.int8)
    if a.ndim != 2 or b_selected.ndim != 2 or a.shape[1] != b_selected.shape[1]:
        raise ValueError(f"A/B shape mismatch: A={a.shape} B_slice={b_selected.shape}")
    _validate_signal_range("A", a)
    _validate_signal_range("B_slice", b_selected)
    if num_experts <= 0 or top_k <= 0 or top_k >= num_experts:
        raise ValueError("invalid MoE expert/top_k parameters")
    if expert_index < 0 or expert_index >= num_experts:
        raise ValueError("expert_index is outside num_experts")
    if len(routing_end_offsets) != num_experts:
        raise ValueError("routing_end_offsets length must equal num_experts")

    k = int(a.shape[1])
    m = int(a.shape[0])
    total_n = int(b_total_rows)
    if total_n <= 0 or total_n % num_experts:
        raise ValueError("b_total_rows must be positive and divisible by num_experts")
    n_per_expert = total_n // num_experts
    if b_selected.shape[0] != len(inner_col_indices):
        raise ValueError("B slice row count must match inner_col_indices")
    if routing_end_offsets[-1] != m * top_k:
        raise ValueError("routing_end_offsets[-1] must equal M * top_k")
    if max(inner_row_indices) >= m or max(inner_col_indices) >= n_per_expert:
        raise ValueError("inner MoE tile indices exceed proof dimensions")
    if max(inner_row_indices) >= (
        routing_end_offsets[expert_index]
        - (routing_end_offsets[expert_index - 1] if expert_index else 0)
    ):
        raise ValueError("inner MoE row indices exceed expert routing segment")

    share_shape = check_useful_share_config_shape(
        a_rows_with_challenge=m,
        n=n_per_expert,
        k=k,
        r=WIRE_RANK,
        row_count=len(inner_row_indices),
        col_count=len(inner_col_indices),
    )
    if not share_shape.ok:
        raise ValueError(f"useful MoE share shape is not pool-verifiable: {share_shape.reason}")

    routing = np.asarray(routing_data, dtype=np.uint32).reshape(-1)
    if routing.size != m * top_k:
        raise ValueError("routing_data length must equal M * top_k")
    routing_start = 0 if expert_index == 0 else routing_end_offsets[expert_index - 1]
    routing_slots = tuple(routing_start + row for row in inner_row_indices)
    outer_row_indices = tuple(int(routing[slot]) for slot in routing_slots)
    if any(row < 0 or row >= m for row in outer_row_indices):
        raise ValueError("routing_data maps tile rows outside A")
    if any(a_row >= b_row for a_row, b_row in zip(outer_row_indices, outer_row_indices[1:], strict=False)):
        raise ValueError("outer A row indices must be sorted and unique")

    global_col_indices = tuple(expert_index * n_per_expert + col for col in inner_col_indices)
    config = config_from_indices(
        common_dim=k,
        rank=WIRE_RANK,
        row_indices=inner_row_indices,
        col_indices=inner_col_indices,
        moe=MoEConfiguration(experts=num_experts, top_k=top_k),
    )
    config_bytes = config.to_bytes()
    job_key = blake3_digest(sigma + config_bytes)

    routing_bytes = np.ascontiguousarray(routing, dtype=np.uint32).tobytes(order="C")
    a_slice = _extract_rows(a, outer_row_indices)
    a_audit_rows = tuple(range(max(1, int(audit_k))))
    a_proof_started = time.perf_counter()
    if a_leaf_cvs is not None:
        total_a_rows = int(a_total_rows or m)
        if total_a_rows != m:
            raise ValueError("a_total_rows must match committed A rows")
        try:
            a_proof = _build_merkle_proof_from_leaf_cvs(
                leaf_cvs=a_leaf_cvs,
                row_indices=outer_row_indices,
                selected_rows=a_slice,
                row_width=k,
                total_rows=total_a_rows,
                job_key=job_key,
                expected_root=expected_hash_a,
            )
        except ValueError as exc:
            a_full = _matrix_bytes(a, rows=m, cols=k)
            a_proof = _build_merkle_proof(a_full, outer_row_indices, k, job_key)
            if expected_hash_a is not None and len(expected_hash_a) == 32 and a_proof.root != expected_hash_a:
                raise ValueError(
                    f"A leaf CV proof failed: {exc}; full A proof also mismatched native HashA; "
                    f"rows={outer_row_indices} total_rows={total_a_rows} "
                    f"leaf_cvs={len(a_leaf_cvs)} expected_root={expected_hash_a.hex()} "
                    f"full_root={a_proof.root.hex()}"
                ) from exc
        a_audit_slice = _extract_rows(a, a_audit_rows)
        try:
            a_audit_proof = _build_merkle_proof_from_leaf_cvs(
                leaf_cvs=a_leaf_cvs,
                row_indices=a_audit_rows,
                selected_rows=a_audit_slice,
                row_width=k,
                total_rows=total_a_rows,
                job_key=job_key,
                expected_root=expected_hash_a,
            )
        except ValueError as exc:
            a_full = _matrix_bytes(a, rows=m, cols=k)
            a_audit_proof = _build_merkle_proof(a_full, a_audit_rows, k, job_key)
            if (
                expected_hash_a is not None
                and len(expected_hash_a) == 32
                and a_audit_proof.root != expected_hash_a
            ):
                raise ValueError(
                    f"A audit leaf CV proof failed: {exc}; full A audit proof also mismatched native HashA; "
                    f"rows={a_audit_rows} total_rows={total_a_rows} "
                    f"leaf_cvs={len(a_leaf_cvs)} expected_root={expected_hash_a.hex()} "
                    f"full_root={a_audit_proof.root.hex()}"
                ) from exc
        if expected_hash_a is not None and len(expected_hash_a) == 32 and a_proof.root != expected_hash_a:
            raise ValueError("A leaf CV root does not match native HashA")
    else:
        a_full = _matrix_bytes(a, rows=m, cols=k)
        a_proof = _build_merkle_proof(a_full, outer_row_indices, k, job_key)
        a_audit_proof = _build_merkle_proof(a_full, a_audit_rows, k, job_key)
    a_proof_done = time.perf_counter()
    b_proof_started = a_proof_done
    try:
        b_proof = _build_merkle_proof_from_leaf_cvs(
            leaf_cvs=b_leaf_cvs,
            row_indices=global_col_indices,
            selected_rows=b_selected,
            row_width=k,
            total_rows=total_n,
            job_key=job_key,
            expected_root=expected_hash_b,
        )
    except ValueError as exc:
        raise ValueError(
            f"B leaf CV proof failed: {exc}; "
            f"rows={global_col_indices} total_rows={total_n} "
            f"leaf_cvs={len(b_leaf_cvs)} expected_root="
            f"{expected_hash_b.hex() if expected_hash_b else ''}"
        ) from exc
    if expected_hash_b is not None and len(expected_hash_b) == 32 and b_proof.root != expected_hash_b:
        raise ValueError("B leaf CV root does not match native HashB")
    b_proof_done = time.perf_counter()
    routing_started = b_proof_done
    routing_proof = _build_merkle_proof(routing_bytes, routing_slots, sizeof_uint32(), job_key)
    if (
        expected_routing_hash is not None
        and len(expected_routing_hash) == 32
        and routing_proof.root != expected_routing_hash
    ):
        _emit_wire_probe(
            "moe_wire_share_routing_hash_mismatch",
            routing_root=routing_proof.root.hex(),
            expected_routing_hash=expected_routing_hash.hex(),
            expert_index=int(expert_index),
            routing_slots=[int(value) for value in routing_slots],
            routing_end_offsets=[int(value) for value in routing_end_offsets],
        )
        raise ValueError("routing proof root does not match native RoutingHash")
    routing_done = time.perf_counter()

    hash_started = routing_done
    claimed_hash = _claimed_hash_override_bytes(claimed_hash_override)
    if claimed_hash is None or _verify_native_claimed_hash_enabled():
        seeds = moe_commitment_hash(
            job_key,
            a_proof.root,
            b_proof.root,
            routing_proof.root,
            tuple(int(value) for value in routing_end_offsets),
        )
        noise = compute_noise_for_indices(
            k=k,
            rank=WIRE_RANK,
            seeds=seeds,
            a_row_indices=inner_row_indices,
            b_col_indices=inner_col_indices,
        )
        jackpot = compute_jackpot(
            a_strips=a_slice,
            bt_strips=b_selected,
            noise=noise,
            rank=WIRE_RANK,
        )
        computed_hash = compute_jackpot_hash(jackpot, seeds[1])
        if claimed_hash is not None and claimed_hash != computed_hash:
            variants: dict[str, str] = {"inner_inner": computed_hash.hex()}
            try:
                clamped_jackpot = _compute_jackpot_clamped(
                    a_strips=a_slice,
                    bt_strips=b_selected,
                    noise=noise,
                    rank=WIRE_RANK,
                )
                variants["clamped_inner_inner"] = compute_jackpot_hash(
                    clamped_jackpot,
                    seeds[1],
                ).hex()
            except Exception as exc:  # pragma: no cover - diagnostic only
                variants["clamped_inner_inner"] = f"error:{exc}"
            if register_pairs:
                try:
                    exact_jackpot = compute_jackpot_for_pairs(
                        a_strips=a_slice,
                        bt_strips=b_selected,
                        noise=noise,
                        rank=WIRE_RANK,
                        row_indices=inner_row_indices,
                        col_indices=inner_col_indices,
                        register_pairs=tuple(
                            (int(row), int(col)) for row, col in register_pairs
                        ),
                    )
                    variants["exact_inner_inner"] = compute_jackpot_hash(
                        exact_jackpot,
                        seeds[1],
                    ).hex()
                except Exception as exc:  # pragma: no cover - diagnostic only
                    variants["exact_inner_inner"] = f"error:{exc}"
                try:
                    exact_clamped_jackpot = _compute_jackpot_for_pairs_clamped(
                        a_strips=a_slice,
                        bt_strips=b_selected,
                        noise=noise,
                        rank=WIRE_RANK,
                        row_indices=inner_row_indices,
                        col_indices=inner_col_indices,
                        register_pairs=tuple(
                            (int(row), int(col)) for row, col in register_pairs
                        ),
                    )
                    variants["clamped_exact_inner_inner"] = compute_jackpot_hash(
                        exact_clamped_jackpot,
                        seeds[1],
                    ).hex()
                except Exception as exc:  # pragma: no cover - diagnostic only
                    variants["clamped_exact_inner_inner"] = f"error:{exc}"
            for name, a_rows, b_rows in (
                ("outer_inner", tuple(int(value) for value in outer_row_indices), inner_col_indices),
                ("inner_global", inner_row_indices, global_col_indices),
                (
                    "outer_global",
                    tuple(int(value) for value in outer_row_indices),
                    global_col_indices,
                ),
            ):
                try:
                    variant_noise = compute_noise_for_indices(
                        k=k,
                        rank=WIRE_RANK,
                        seeds=seeds,
                        a_row_indices=tuple(int(value) for value in a_rows),
                        b_col_indices=tuple(int(value) for value in b_rows),
                    )
                    variant_jackpot = compute_jackpot(
                        a_strips=a_slice,
                        bt_strips=b_selected,
                        noise=variant_noise,
                        rank=WIRE_RANK,
                    )
                    variants[name] = compute_jackpot_hash(variant_jackpot, seeds[1]).hex()
                except Exception as exc:  # pragma: no cover - diagnostic only
                    variants[name] = f"error:{exc}"
            for seed_name, seed_pair in (
                ("dense_seed", commitment_hash(job_key, a_proof.root, b_proof.root)),
                (
                    "moe_no_offsets_seed",
                    (
                        blake3_digest(job_key + b_proof.root),
                        blake3_digest(
                            blake3_digest(job_key + b_proof.root)
                            + blake3_digest(a_proof.root + routing_proof.root)
                        ),
                    ),
                ),
                ("swapped_moe_seed", (seeds[1], seeds[0])),
            ):
                try:
                    variant_noise = compute_noise_for_indices(
                        k=k,
                        rank=WIRE_RANK,
                        seeds=seed_pair,
                        a_row_indices=inner_row_indices,
                        b_col_indices=inner_col_indices,
                    )
                    variant_jackpot = compute_jackpot(
                        a_strips=a_slice,
                        bt_strips=b_selected,
                        noise=variant_noise,
                        rank=WIRE_RANK,
                    )
                    variants[seed_name] = compute_jackpot_hash(
                        variant_jackpot,
                        seed_pair[1],
                    ).hex()
                except Exception as exc:  # pragma: no cover - diagnostic only
                    variants[seed_name] = f"error:{exc}"
            _emit_wire_probe(
                "moe_wire_share_native_claimed_hash_mismatch",
                claimed_hash=claimed_hash.hex(),
                variants=variants,
                expert_index=int(expert_index),
                inner_rows=[int(value) for value in inner_row_indices],
                outer_rows=[int(value) for value in outer_row_indices],
                inner_cols=[int(value) for value in inner_col_indices],
                global_cols=[int(value) for value in global_col_indices],
                hash_a=a_proof.root.hex(),
                hash_b=b_proof.root.hex(),
                routing_hash=routing_proof.root.hex(),
                expected_hash_a=expected_hash_a.hex()
                if expected_hash_a is not None and len(expected_hash_a) == 32
                else "",
                expected_hash_b=expected_hash_b.hex()
                if expected_hash_b is not None and len(expected_hash_b) == 32
                else "",
                expected_routing_hash=expected_routing_hash.hex()
                if expected_routing_hash is not None and len(expected_routing_hash) == 32
                else "",
                register_pairs=[
                    [int(row), int(col)] for row, col in (register_pairs or ())
                ],
            )
            raise ValueError("native claimed hash does not match reconstructed MoE jackpot hash")
        claimed_hash = computed_hash
    target_bound = adjusted_difficulty_bound(target_nbits, config)
    meets_target = hash_meets_target(claimed_hash, target_nbits, config)
    hash_done = time.perf_counter()

    proto_started = hash_done
    useful_moe = miner_pb2.UsefulMoeShare(
        expert_index=expert_index,
        routing_hash=routing_proof.root,
        routing_proof=_to_proto_proof(routing_proof),
    )
    useful_moe.routing_end_offsets.extend(int(value) for value in routing_end_offsets)

    submission = miner_pb2.ShareSubmission(
        sigma=sigma,
        config_bytes=config_bytes,
        hash_a=a_proof.root,
        hash_b=b_proof.root,
        a_slice=a_slice.tobytes(order="C"),
        b_slice=b_selected.tobytes(order="C"),
        a_proof=_to_proto_proof(a_proof),
        b_proof=_to_proto_proof(b_proof),
        claimed_hash=claimed_hash,
        claimed_difficulty_nbits=target_nbits,
        tile_row=int(inner_row_indices[0]),
        tile_col=int(inner_col_indices[0]),
        m=m,
        n=n_per_expert,
        b_seed=pool_seed_bytes,
        audit_proof=miner_pb2.AuditProof(siblings=_serialize_a_audit_proof(a_audit_proof)),
        protocol_version=3,
        useful_share=miner_pb2.UsefulShare(native_signal=native_signal, moe=useful_moe),
    )
    proto_done = time.perf_counter()
    _emit_wire_probe(
        "moe_wire_share_stage_timing",
        a_proof_ms=round((a_proof_done - a_proof_started) * 1000.0, 3),
        b_proof_ms=round((b_proof_done - b_proof_started) * 1000.0, 3),
        routing_proof_ms=round((routing_done - routing_started) * 1000.0, 3),
        hash_ms=round((hash_done - hash_started) * 1000.0, 3),
        proto_ms=round((proto_done - proto_started) * 1000.0, 3),
        total_ms=round((proto_done - timing_started) * 1000.0, 3),
        hash_a=a_proof.root.hex(),
        hash_b=b_proof.root.hex(),
        routing_hash=routing_proof.root.hex(),
        tile_row=int(inner_row_indices[0]),
        tile_col=int(inner_col_indices[0]),
        expert_index=int(expert_index),
        total_b_rows=int(total_n),
        k=int(k),
        claimed_hash=claimed_hash.hex(),
    )
    return WireShareBuildResult(
        submission=submission,
        computed_hash=claimed_hash,
        hash_a=a_proof.root,
        hash_b=b_proof.root,
        config=config,
        target_bound=target_bound,
        meets_target=meets_target,
        m=m,
        n=n_per_expert,
        k=k,
    )


def sizeof_uint32() -> int:
    return 4
