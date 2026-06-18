from __future__ import annotations

import logging
import os
import queue
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from akoya_vllm_miner.consensus.adapter import AdapterContext, AdapterSpec, apply_adapter, derive_adapter
from akoya_vllm_miner.consensus.challenge import generate_a_challenge_rows
from akoya_vllm_miner.consensus.hashing import blake3_digest
from akoya_vllm_miner.consensus.rules import (
    MiningConfiguration,
    NoiseSlice,
    PeriodicPattern,
    adjusted_difficulty_bound,
    compute_jackpot,
    compute_jackpot_hash,
    config_from_indices,
)
from akoya_vllm_miner.native.useful_capi import (
    LEAF_SIZE,
    TENSOR_HASH_THREADS,
    ensure_useful_graph_op_handle,
    ensure_useful_graph_op_output,
    get_useful_graph_op_registry_stats,
    iter_useful_graph_op_slots,
    useful_gemm_adapted,
    validate_useful_shape,
)
from akoya_vllm_miner.pool.wire_share import (
    DEFAULT_COL_INDICES,
    DEFAULT_ROW_INDICES,
    check_useful_share_config_shape,
    choose_useful_tile_indices,
    target_to_u32_words,
)
from akoya_vllm_miner.progress import (
    RUNTIME_COUNTERS,
    USEFUL_LAYER_STATS,
    USEFUL_THROUGHPUT_STATS,
    format_hash_rate,
)
from akoya_vllm_miner.runtime.candidate import UsefulShareCandidate
from akoya_vllm_miner.runtime.memory_diag import memory_diag_stage, memory_diag_stops_at
from akoya_vllm_miner.runtime.probe import emit_probe
from akoya_vllm_miner.runtime.worker_runtime import get_worker_runtime
from akoya_vllm_miner.native.host_signal import extract_triggered_tile


LOG = logging.getLogger(__name__)

MODEL_ID = os.getenv("AKOYA_VLLM_MODEL", "pearl-ai/Llama-3.1-8B-Instruct-pearl")
ADAPTER_Q = int(os.getenv("AKOYA_VLLM_ADAPTER_Q", "8"))
USEFUL_M_TILE = 128
WIRE_RANK = 64
_B_HASH_LAYER_CACHE_MAX = int(os.getenv("AKOYA_VLLM_B_HASH_CACHE_LAYERS", "8"))
_B_HASH_CACHE_JOB_ID: bytes | None = None
_B_HASH_CACHE: OrderedDict[tuple[object, ...], "_LayerUsefulCache"] = OrderedDict()
_SIGNAL_QUEUE: "queue.Queue[_PendingNativeSignal | None]" = queue.Queue()
_SIGNAL_THREAD: threading.Thread | None = None
_SIGNAL_THREAD_LOCK = threading.Lock()
_PERSISTENT_SIGNAL_KEYS: set[object] = set()
_PERSISTENT_SIGNAL_LOCK = threading.Lock()
_A_CHALLENGE_CACHE_MAX = int(os.getenv("AKOYA_VLLM_A_CHALLENGE_CACHE_ENTRIES", "32"))
_A_CHALLENGE_CACHE: OrderedDict[tuple[bytes, int, int, str, str], object] = OrderedDict()
_A_CHALLENGE_CACHE_LOCK = threading.Lock()
_POW_TENSOR_CACHE_MAX = int(os.getenv("AKOYA_VLLM_POW_TENSOR_CACHE_ENTRIES", "64"))
_POW_TENSOR_CACHE: OrderedDict[tuple[object, ...], "_PowTensorCache"] = OrderedDict()
_POW_TENSOR_CACHE_LOCK = threading.Lock()
_SKIP_STATS_LOCK = threading.Lock()
_SKIP_STATS_STARTED_AT = time.monotonic()
_SKIP_STATS_TOTAL = 0
_SKIP_STATS_BY_REASON: dict[str, int] = {}
_SKIP_STATS_BY_SHAPE: dict[str, int] = {}
_PAUSED_SIGNAL_LOG_LOCK = threading.Lock()
_PAUSED_SIGNAL_LOGGED = False
_REGISTRY_STATS_LOCK = threading.Lock()
_REGISTRY_STATS_STARTED_AT = time.monotonic()
_REGISTRY_LAST_COMPLETED_LAUNCHES = 0
_REGISTRY_LAST_HIT_SIGNALS = 0
_CAPTURE_JOB_LOCK = threading.Lock()
_CAPTURE_JOBS: dict[tuple[str, str, int, int], object] = {}

@dataclass(frozen=True)
class _LayerUsefulCache:
    adapter: AdapterSpec
    b_t_tensor: object
    hash_b_tensor: object | None
    b_leaf_cvs_tensor: object | None
    job_key_tensor: object | None
    config: object
    job_key: bytes
    n: int
    k: int


@dataclass(frozen=True)
class _NativePowContext:
    target_words: tuple[int, ...]
    target_tensor: object | None
    pow_key: bytes | None
    pow_key_tensor: object | None
    job_key: bytes
    target_bound: int
    a_hash_tensor: object | None = None
    a_leaf_cvs_tensor: object | None = None
    commit_b_tensor: object | None = None
    job_key_tensor: object | None = None
    hash_roots_tensor: object | None = None
    b_hash_tensor: object | None = None
    a_hash_m: int = 0


@dataclass(frozen=True)
class _PowTensorCache:
    target_tensor: object
    pow_key_tensor: object
    a_hash_tensor: object
    a_leaf_cvs_tensor: object
    commit_b_tensor: object
    hash_roots_tensor: object
    a_data_capacity: int
    leaf_capacity: int
    roots_blocks_capacity: int


@dataclass(frozen=True)
class _PendingNativeSignal:
    torch: object
    runtime: object
    job: object
    native: object
    pow_context: _NativePowContext
    a_native: object
    a_committed: object
    a_for_share: object
    layer_cache: _LayerUsefulCache
    audit_k: int
    k: int
    n: int
    payable_m: int
    committed_m: int
    native_m: int
    a_shape: tuple[int, ...]
    b_shape: tuple[int, ...]
    layer_id: str
    persistent: bool = False


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def _leaf_cvs_byte_count(rows: int, k: int) -> int:
    return _ceil_div(int(rows) * int(k), LEAF_SIZE) * 32


def _debug_sync_cuda(torch, label: str, **fields: object) -> None:
    if os.getenv("AKOYA_VLLM_DEBUG_SYNC_CUDA", "").lower() not in {"1", "true", "yes"}:
        return
    if not torch.cuda.is_available():
        return
    try:
        torch.cuda.synchronize()
    except Exception as exc:
        emit_probe("cuda_sync_failed", label=label, error=str(exc), **fields)
        raise RuntimeError(f"CUDA sync failed after {label}: {exc}") from exc


def _emit_memory_diag_boundary(stage: str, boundary: str, **fields: object) -> None:
    emit_probe("memory_diag_boundary", stage=stage, boundary=boundary, **fields)
    LOG.info("Akoya memory diagnostic boundary stage=%s boundary=%s fields=%s", stage, boundary, fields)


def _proof_dimension_for_rows(rows: int, k: int) -> int | None:
    if rows <= 0 or k <= 0:
        return None
    byte_count = rows * k
    padded_bytes = _ceil_div(byte_count, LEAF_SIZE) * LEAF_SIZE
    if padded_bytes % k != 0:
        return None
    return padded_bytes // k


def _commitment_row_count(rows: int, k: int) -> int:
    candidate = max(1, int(rows))
    for _ in range(LEAF_SIZE + 1):
        proof_rows = _proof_dimension_for_rows(candidate, k)
        if proof_rows == candidate:
            return candidate
        candidate = max(candidate + 1, proof_rows or (candidate + 1))
    raise ValueError(f"cannot derive commitment row count for rows={rows} k={k}")


def _is_current_stream_capturing(torch) -> bool:
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


def _job_for_graph_capture(job, *, layer_id: str, device: object, n: int, k: int):
    key = (str(layer_id), str(device), int(n), int(k))
    with _CAPTURE_JOB_LOCK:
        cached = _CAPTURE_JOBS.get(key)
        if cached is not None:
            return cached
        _CAPTURE_JOBS[key] = job
        emit_probe(
            "useful_gemm_capture_job_frozen",
            layer=str(layer_id),
            device=str(device),
            n=int(n),
            k=int(k),
            job_id=job.job_id.hex(),
            target_nbits=f"0x{job.target_nbits:08x}",
        )
        return job


def prewarm_useful_graph_op_for_layer(
    *,
    torch,
    layer_id: str,
    weight,
    max_m: int | None = None,
) -> bool:
    runtime = get_worker_runtime()
    job = runtime.current_job() if runtime is not None else None
    if job is None:
        return False
    if weight is None or not hasattr(weight, "shape") or len(weight.shape) != 2:
        return False
    n = int(weight.shape[0])
    k = int(weight.shape[1])
    active_m = int(max_m or os.getenv("AKOYA_VLLM_GRAPH_PREWARM_M", "1024"))
    try:
        from akoya_vllm_miner.vllm.config import config as vllm_mining_config

        if not vllm_mining_config.should_use_noisy_gemm(active_m, n, k):
            return False
        validate_useful_shape(active_m, n, k, WIRE_RANK)
        row_indices, col_indices = choose_useful_tile_indices(
            a_rows_with_challenge=active_m,
            n=n,
            k=k,
            r=WIRE_RANK,
        )
        config, job_key = _job_key_for_config(
            job,
            k,
            row_indices=row_indices,
            col_indices=col_indices,
        )
        target_words = target_to_u32_words(adjusted_difficulty_bound(job.target_nbits, config))
        device = weight.device
        a = torch.empty((1, k), device=device, dtype=torch.int8)
        ensure_useful_graph_op_handle(
            torch=torch,
            a=a,
            m=active_m,
            n=n,
            k=k,
            r=WIRE_RANK,
            job_key=job_key,
            target_words=target_words,
            pool_seed=job.pool_seed,
            config_bytes=config.to_bytes(),
            audit_k=max(1, int(job.audit_k or 1)),
        )
        emit_probe(
            "useful_graph_op_prewarmed",
            layer=str(layer_id),
            m=active_m,
            n=n,
            k=k,
            job_id=job.job_id.hex(),
            target_nbits=f"0x{job.target_nbits:08x}",
        )
        return True
    except Exception as exc:
        emit_probe(
            "useful_graph_op_prewarm_failed",
            layer=str(layer_id),
            m=active_m,
            n=n,
            k=k,
            error=str(exc),
        )
        raise


def _pattern_from_config_bytes(data: bytes, offset: int) -> PeriodicPattern:
    if len(data) < offset + 6:
        raise ValueError("mining config bytes are too short")
    shape: list[tuple[int, int]] = []
    min_stride = 1
    for index in range(3):
        factor = int(data[offset + index * 2]) + 1
        length = int(data[offset + index * 2 + 1]) + 1
        stride = min_stride * factor
        shape.append((stride, length))
        min_stride = stride * length
    return PeriodicPattern(tuple(shape))  # type: ignore[arg-type]


def _config_from_config_bytes(config_bytes: bytes) -> MiningConfiguration:
    data = bytes(config_bytes)
    if len(data) != 52:
        raise ValueError(f"mining config must be 52 bytes, got {len(data)}")
    common_dim = int.from_bytes(data[0:4], "little")
    rank = int.from_bytes(data[4:6], "little")
    mma_type = int.from_bytes(data[6:8], "little")
    rows_pattern = _pattern_from_config_bytes(data, 8)
    cols_pattern = _pattern_from_config_bytes(data, 14)
    reserved = data[20:52]
    config = MiningConfiguration(
        common_dim=common_dim,
        rank=rank,
        rows_pattern=rows_pattern,
        cols_pattern=cols_pattern,
        reserved=reserved,
        mma_type=mma_type,
    )
    if config.to_bytes() != data:
        raise ValueError("mining config bytes are not canonical")
    return config


def refresh_native_dense_useful_jobs(job) -> None:
    if job is None:
        return
    try:
        import torch

        if _is_current_stream_capturing(torch):
            return
    except Exception:
        return
    for slot in iter_useful_graph_op_slots():
        try:
            slot_config_bytes = getattr(slot, "current_config_bytes", None)
            if callable(slot_config_bytes):
                slot_config_bytes = slot_config_bytes()
            if slot_config_bytes:
                config = _config_from_config_bytes(bytes(slot_config_bytes))
            else:
                row_indices, col_indices = choose_useful_tile_indices(
                    a_rows_with_challenge=int(slot.m),
                    n=int(slot.n),
                    k=int(slot.k),
                    r=int(slot.r),
                )
                config = config_from_indices(
                    common_dim=int(slot.k),
                    rank=int(slot.r),
                    row_indices=row_indices,
                    col_indices=col_indices,
                )
            config_bytes = config.to_bytes()
            job_key = blake3_digest(job.sigma + config_bytes)
            target_words = target_to_u32_words(adjusted_difficulty_bound(job.target_nbits, config))
            slot.update_job(
                job_key=job_key,
                target_words=tuple(int(word) & 0xFFFFFFFF for word in target_words),
                pool_seed=job.pool_seed,
                config_bytes=config_bytes,
                audit_k=max(1, int(job.audit_k or 1)),
            )
        except Exception as exc:
            emit_probe(
                "dense_useful_op_job_refresh_failed",
                error=str(exc),
                m=int(getattr(slot, "m", 0) or 0),
                n=int(getattr(slot, "n", 0) or 0),
                k=int(getattr(slot, "k", 0) or 0),
            )


def _a_challenge_tensor(torch, pool_seed: bytes, k: int, rows: int, *, dtype, device):
    key = (bytes(pool_seed), int(k), int(rows), str(dtype), str(device))
    with _A_CHALLENGE_CACHE_LOCK:
        cached = _A_CHALLENGE_CACHE.get(key)
        if cached is not None:
            _A_CHALLENGE_CACHE.move_to_end(key)
            return cached

    challenge_np = generate_a_challenge_rows(pool_seed, k, rows=rows)
    host = torch.from_numpy(challenge_np)
    try:
        host = host.pin_memory()
    except Exception:
        if _is_current_stream_capturing(torch):
            raise
    challenge = host.to(device=device, dtype=dtype, non_blocking=True)

    with _A_CHALLENGE_CACHE_LOCK:
        _A_CHALLENGE_CACHE[key] = challenge
        _A_CHALLENGE_CACHE.move_to_end(key)
        while len(_A_CHALLENGE_CACHE) > _A_CHALLENGE_CACHE_MAX:
            _A_CHALLENGE_CACHE.popitem(last=False)
    return challenge


def _emit_useful_skip(event: str, **fields: object) -> None:
    emit_probe(event, **fields)
    reason = str(fields.get("reason") or event)
    shape = (
        f"m={fields.get('m')}"
        f",native_m={fields.get('native_m')}"
        f",n={fields.get('n')}"
        f",k={fields.get('k')}"
    )
    interval = max(1.0, float(os.getenv("AKOYA_VLLM_STATS_INTERVAL_SEC", "10.0")))
    global _SKIP_STATS_STARTED_AT, _SKIP_STATS_TOTAL, _SKIP_STATS_BY_REASON, _SKIP_STATS_BY_SHAPE
    with _SKIP_STATS_LOCK:
        _SKIP_STATS_TOTAL += 1
        _SKIP_STATS_BY_REASON[reason] = _SKIP_STATS_BY_REASON.get(reason, 0) + 1
        _SKIP_STATS_BY_SHAPE[shape] = _SKIP_STATS_BY_SHAPE.get(shape, 0) + 1
        elapsed = time.monotonic() - _SKIP_STATS_STARTED_AT
        if elapsed < interval:
            return
        by_reason = dict(sorted(_SKIP_STATS_BY_REASON.items(), key=lambda item: (-item[1], item[0]))[:8])
        by_shape = dict(sorted(_SKIP_STATS_BY_SHAPE.items(), key=lambda item: (-item[1], item[0]))[:8])
        total = _SKIP_STATS_TOTAL
        _SKIP_STATS_STARTED_AT = time.monotonic()
        _SKIP_STATS_TOTAL = 0
        _SKIP_STATS_BY_REASON = {}
        _SKIP_STATS_BY_SHAPE = {}
    emit_probe(
        "useful_gemm_skip_stats",
        skipped=total,
        window_seconds=round(elapsed, 3),
        by_reason=by_reason,
        by_shape=by_shape,
    )
    LOG.info(
        "worker [skip-stats] skipped=%s window=%.1fs top_reasons=%s top_shapes=%s",
        total,
        elapsed,
        by_reason,
        by_shape,
    )


def _pinned_numpy_to_device(torch, array: np.ndarray, *, device):
    host = torch.from_numpy(array)
    try:
        host = host.pin_memory()
    except Exception:
        if _is_current_stream_capturing(torch):
            raise
    return host.to(device=device, non_blocking=True)


def _bytes_to_device_tensor(torch, value: bytes, *, device):
    raw = np.frombuffer(value, dtype=np.uint8).copy()
    device_type = getattr(device, "type", None)
    if device_type is None and str(device).startswith("cuda"):
        device_type = "cuda"
    if device_type == "cuda":
        return _pinned_numpy_to_device(torch, raw, device=device)
    return torch.from_numpy(raw)


def _get_pow_tensor_cache(
    torch,
    *,
    device,
    target_words: tuple[int, ...],
    job_key: bytes,
    a_data_size: int,
    b_data_size: int,
    leaf_count: int,
    roots_blocks: int,
) -> _PowTensorCache:
    base_key = (
        str(device),
        tuple(int(word) & 0xFFFFFFFF for word in target_words),
        int(b_data_size),
    )
    exact_key = (
        *base_key,
        int(a_data_size),
        int(leaf_count),
        int(roots_blocks),
    )
    with _POW_TENSOR_CACHE_LOCK:
        cached = _POW_TENSOR_CACHE.get(exact_key)
        if cached is not None:
            _POW_TENSOR_CACHE.move_to_end(exact_key)
            return cached
        for key, candidate in reversed(_POW_TENSOR_CACHE.items()):
            if (
                key[: len(base_key)] == base_key
                and candidate.a_data_capacity >= int(a_data_size)
                and candidate.leaf_capacity >= int(leaf_count)
                and candidate.roots_blocks_capacity >= int(roots_blocks)
            ):
                _POW_TENSOR_CACHE.move_to_end(key)
                return candidate

    if _is_current_stream_capturing(torch):
        raise RuntimeError("pow tensor cache miss during CUDA graph capture")

    target_tensor = _pinned_numpy_to_device(
        torch,
        np.array([word & 0xFFFFFFFF for word in target_words], dtype=np.uint32).view(np.int32).copy(),
        device=device,
    )
    cached = _PowTensorCache(
        target_tensor=target_tensor,
        pow_key_tensor=torch.empty((32,), device=device, dtype=torch.uint8),
        a_hash_tensor=torch.empty((32,), device=device, dtype=torch.uint8),
        a_leaf_cvs_tensor=torch.empty((leaf_count * 32,), device=device, dtype=torch.uint8),
        commit_b_tensor=torch.empty((32,), device=device, dtype=torch.uint8),
        hash_roots_tensor=torch.empty((roots_blocks * 32,), device=device, dtype=torch.uint8),
        a_data_capacity=int(a_data_size),
        leaf_capacity=int(leaf_count),
        roots_blocks_capacity=int(roots_blocks),
    )
    with _POW_TENSOR_CACHE_LOCK:
        _POW_TENSOR_CACHE[exact_key] = cached
        _POW_TENSOR_CACHE.move_to_end(exact_key)
        while len(_POW_TENSOR_CACHE) > _POW_TENSOR_CACHE_MAX:
            _POW_TENSOR_CACHE.popitem(last=False)
    return cached


def _prepare_a_rows_for_useful_shape(torch, a, scale_a, pool_seed: bytes, audit_k: int):
    m, k = a.shape
    challenge_rows = max(1, int(audit_k))
    challenge = _a_challenge_tensor(
        torch,
        pool_seed,
        int(k),
        challenge_rows,
        dtype=a.dtype,
        device=a.device,
    )
    a_payable = torch.cat((challenge, a), dim=0).contiguous()
    payable_m = int(a_payable.shape[0])
    committed_m = _commitment_row_count(payable_m, int(k))
    if committed_m != payable_m:
        commit_padding = torch.zeros((committed_m - payable_m, k), device=a.device, dtype=a.dtype)
        a_committed = torch.cat((a_payable, commit_padding), dim=0).contiguous()
    else:
        a_committed = a_payable
    native_m = _ceil_div(committed_m, 128) * 128
    if native_m != committed_m:
        padding = torch.zeros((native_m - committed_m, k), device=a.device, dtype=a.dtype)
        a_native = torch.cat((a_committed, padding), dim=0).contiguous()
    else:
        a_native = a_committed

    if scale_a.ndim == 0:
        native_scale_a = scale_a.contiguous()
    else:
        scale_extra = torch.ones((challenge_rows,), device=scale_a.device, dtype=scale_a.dtype)
        committed_scale_a = torch.cat(
            (scale_extra, scale_a.reshape(-1)),
            dim=0,
        ).contiguous()
        if committed_m != payable_m:
            commit_scale_padding = torch.ones((committed_m - payable_m,), device=scale_a.device, dtype=scale_a.dtype)
            committed_scale_a = torch.cat((committed_scale_a, commit_scale_padding), dim=0).contiguous()
        if native_m != committed_m:
            scale_padding = torch.ones((native_m - committed_m,), device=scale_a.device, dtype=scale_a.dtype)
            native_scale_a = torch.cat((committed_scale_a, scale_padding), dim=0).contiguous()
        else:
            native_scale_a = committed_scale_a

    # The share builder prepends the same challenge row. Store only useful
    # activation rows so the committed A rows match the real useful shape.
    a_for_share = a_payable[challenge_rows:, :].contiguous()
    return a_native, a_committed, a_for_share, native_scale_a, m, committed_m, native_m, challenge_rows, payable_m


def _torch_correction(torch, a, scale_a, scale_b, spec, out_dtype):
    if not spec.k_indices:
        return torch.zeros((a.shape[0], spec.b_shape[1]), device=a.device, dtype=out_dtype)
    k_indices = torch.tensor(spec.k_indices, device=a.device, dtype=torch.long)
    deltas = torch.from_numpy(spec.deltas.astype(np.float32)).to(a.device)
    corr = a[:, k_indices].to(torch.float32) @ deltas
    if scale_a.ndim == 0:
        corr = corr * scale_a.to(torch.float32)
    else:
        corr = corr * scale_a.to(torch.float32).reshape(-1, 1)
    if scale_b.ndim == 0:
        corr = corr * scale_b.to(torch.float32)
    else:
        corr = corr * scale_b.to(torch.float32).reshape(1, -1)
    return corr.to(out_dtype)


def _default_config(
    k: int,
    row_indices: tuple[int, ...] = DEFAULT_ROW_INDICES,
    col_indices: tuple[int, ...] = DEFAULT_COL_INDICES,
):
    return config_from_indices(
        common_dim=int(k),
        rank=WIRE_RANK,
        row_indices=row_indices,
        col_indices=col_indices,
    )


def _job_key_for_config(
    job,
    k: int,
    row_indices: tuple[int, ...] = DEFAULT_ROW_INDICES,
    col_indices: tuple[int, ...] = DEFAULT_COL_INDICES,
) -> tuple[object, bytes]:
    config = _default_config(k, row_indices=row_indices, col_indices=col_indices)
    return config, blake3_digest(job.sigma + config.to_bytes())


def _identity_adapter(job, layer_id: str, k: int, n: int) -> AdapterSpec:
    context = AdapterContext(
        pool_id=job.pool_id.hex(),
        job_id=job.job_id.hex(),
        model_id=os.getenv("AKOYA_VLLM_MODEL", MODEL_ID),
        layer_id=str(layer_id),
        sigma=0,
        adapter_seed=job.adapter_seed,
    )
    return AdapterSpec(
        context=context,
        b_shape=(int(k), int(n)),
        k_indices=(),
        deltas=np.zeros((0, int(n)), dtype=np.int8),
    )


def _adapter_enabled() -> bool:
    return os.getenv("AKOYA_VLLM_ENABLE_B_ADAPTER", "").lower() in {"1", "true", "yes"}


def _debug_native_hash_verify_enabled() -> bool:
    return os.getenv("AKOYA_VLLM_DEBUG_VERIFY_NATIVE_HASH", "").lower() in {"1", "true", "yes"}


def _pow_key_bytes(torch, pow_context: _NativePowContext) -> bytes:
    if pow_context.pow_key is not None:
        return pow_context.pow_key
    if pow_context.pow_key_tensor is None:
        raise RuntimeError("native pow context has no pow key bytes or tensor")
    arr = pow_context.pow_key_tensor.detach().cpu().contiguous().numpy()
    return np.ascontiguousarray(arr).view(np.uint8).tobytes()


def _hash_native_noised_strips(a_noised: np.ndarray, b_noised: np.ndarray, pow_key: bytes) -> bytes:
    zeros_a = np.zeros_like(a_noised, dtype=np.int8)
    zeros_b = np.zeros_like(b_noised, dtype=np.int8)
    jackpot = compute_jackpot(
        a_strips=a_noised,
        bt_strips=b_noised,
        noise=NoiseSlice(a=zeros_a, b=zeros_b),
        rank=WIRE_RANK,
    )
    return compute_jackpot_hash(jackpot, pow_key)


def _indices_in_bounds(indices: tuple[int, ...], limit: int) -> bool:
    return bool(indices) and min(indices) >= 0 and max(indices) < int(limit)


def _take_i8_rows_cpu(tensor, indices: tuple[int, ...]) -> np.ndarray:
    # Share finalization runs off the request path after a native hit. Copying
    # before slicing avoids launching CUDA gather kernels from the poller thread,
    # so a bad native signal cannot poison the vLLM execution stream.
    data = tensor.detach().cpu().numpy().astype(np.int8, copy=False)
    return np.ascontiguousarray(data[list(indices), :])


def _ensure_signal_poller_started() -> None:
    global _SIGNAL_THREAD
    if _SIGNAL_THREAD is not None and _SIGNAL_THREAD.is_alive():
        return
    with _SIGNAL_THREAD_LOCK:
        if _SIGNAL_THREAD is not None and _SIGNAL_THREAD.is_alive():
            return
        _SIGNAL_THREAD = threading.Thread(
            target=_signal_poll_loop,
            name="akoya-native-signal-poller",
            daemon=True,
        )
        _SIGNAL_THREAD.start()


def _enqueue_pending_signal(pending: _PendingNativeSignal) -> None:
    if pending.persistent:
        key = getattr(pending.native, "graph_signal_key", None) or id(getattr(pending.native, "slot", None))
        with _PERSISTENT_SIGNAL_LOCK:
            if key in _PERSISTENT_SIGNAL_KEYS:
                return
            _PERSISTENT_SIGNAL_KEYS.add(key)
    _ensure_signal_poller_started()
    _SIGNAL_QUEUE.put(pending)


def _maybe_emit_useful_op_registry_stats() -> None:
    interval = max(1.0, float(os.getenv("AKOYA_VLLM_STATS_INTERVAL_SEC", "10.0")))
    global _REGISTRY_STATS_STARTED_AT, _REGISTRY_LAST_COMPLETED_LAUNCHES, _REGISTRY_LAST_HIT_SIGNALS
    now = time.monotonic()
    with _REGISTRY_STATS_LOCK:
        elapsed = now - _REGISTRY_STATS_STARTED_AT
        if elapsed < interval:
            return
        stats = get_useful_graph_op_registry_stats()
        completed = int(stats.get("completed_launches", 0) or 0)
        hits = int(stats.get("hit_signals", 0) or 0)
        completed_delta = max(0, completed - _REGISTRY_LAST_COMPLETED_LAUNCHES)
        hits_delta = max(0, hits - _REGISTRY_LAST_HIT_SIGNALS)
        _REGISTRY_LAST_COMPLETED_LAUNCHES = completed
        _REGISTRY_LAST_HIT_SIGNALS = hits
        _REGISTRY_STATS_STARTED_AT = now
    emit_probe(
        "useful_op_registry_stats",
        window_seconds=round(elapsed, 3),
        useful_op_slots=stats["slot_count"],
        useful_op_shapes=stats["shape_count"],
        useful_op_estimated_explicit_device_bytes=stats["estimated_explicit_device_bytes"],
        useful_op_native_reported_bytes=stats["native_reported_device_bytes"],
        useful_op_native_reported_slots=stats["native_reported_slots"],
        completed_launches=completed,
        completed_launches_delta=completed_delta,
        hit_signals=hits,
        hit_signals_delta=hits_delta,
        no_hit_signals=stats.get("no_hit_signals", 0),
        overwritten_signals=stats.get("overwritten_signals", 0),
        shapes=stats.get("shapes", {}),
    )


def _signal_poll_loop() -> None:
    pending: list[_PendingNativeSignal] = []
    while True:
        try:
            item = _SIGNAL_QUEUE.get(timeout=0.002 if pending else 1.0)
            if item is None:
                return
            pending.append(item)
        except queue.Empty:
            pass

        if not pending:
            _maybe_emit_useful_op_registry_stats()
            continue

        remaining: list[_PendingNativeSignal] = []
        for item in pending:
            event = getattr(item.native, "signal_event", None)
            try:
                ready = event is None or event.query()
            except Exception as exc:
                emit_probe("useful_gemm_signal_event_error", error=str(exc))
                _release_native_slot(item.native)
                continue
            if ready:
                try:
                    keep_polling = _finalize_pending_signal(item)
                    if keep_polling:
                        remaining.append(item)
                except Exception as exc:
                    emit_probe("useful_gemm_signal_finalize_error", error=str(exc))
            else:
                remaining.append(item)
        pending = remaining
        _maybe_emit_useful_op_registry_stats()


def _finalize_pending_signal(p: _PendingNativeSignal) -> bool:
    persistent = bool(p.persistent or getattr(p.native, "graph_signal_persistent", False))
    try:
        device = getattr(p.a_native, "device", None)
        if getattr(device, "type", None) == "cuda" and getattr(device, "index", None) is not None:
            p.torch.cuda.set_device(device)
        signal_poller = getattr(p.native, "signal_poller", None)
        if signal_poller is not None:
            header_bytes = signal_poller()
        else:
            header_tensor = getattr(p.native, "signal_header_tensor", None)
            if header_tensor is not None:
                header_bytes = header_tensor.numpy().tobytes()
            else:
                header_bytes = getattr(p.native, "host_signal_header", b"")
        if not header_bytes:
            header_bytes = getattr(p.native, "host_signal_header", b"")
        if not header_bytes:
            if not persistent:
                emit_probe(
                    "useful_gemm_no_native_share",
                    job_id=p.job.job_id.hex(),
                    shape=f"A={p.a_shape} native_A=({p.native_m}, {p.k}) B_t={p.b_shape}",
                )
            return persistent
        tile = extract_triggered_tile(header_bytes)
        if tile is None:
            if not persistent:
                emit_probe(
                    "useful_gemm_no_native_share",
                    job_id=p.job.job_id.hex(),
                    shape=f"A={p.a_shape} native_A=({p.native_m}, {p.k}) B_t={p.b_shape}",
                )
            return persistent

        share_submission_enabled = getattr(p.runtime, "share_submission_enabled", None)
        if callable(share_submission_enabled) and not share_submission_enabled():
            global _PAUSED_SIGNAL_LOGGED
            with _PAUSED_SIGNAL_LOG_LOCK:
                should_log = not _PAUSED_SIGNAL_LOGGED
                _PAUSED_SIGNAL_LOGGED = True
            if should_log:
                emit_probe(
                    "useful_gemm_signal_discarded_mining_paused",
                    job_id=p.job.job_id.hex(),
                    shape=f"A={p.a_shape} native_A=({p.native_m}, {p.k}) B_t={p.b_shape}",
                    persistent=persistent,
                )
            _release_native_slot(p.native)
            return persistent

        resolved = _current_context_for_pending_signal(p)
        if resolved is None:
            emit_probe(
                "dense_graph_pending_signal_job_unresolved",
                job_id=p.job.job_id.hex(),
                layer_id=str(p.layer_id),
                shape=f"A={p.a_shape} native_A=({p.native_m}, {p.k}) B_t={p.b_shape}",
            )
            return persistent
        job, layer_cache, pow_context, audit_k = resolved
        _submit_native_tile_candidate(
            torch=p.torch,
            runtime=p.runtime,
            job=job,
            native=p.native,
            tile=tile,
            pow_context=pow_context,
            a_native=p.a_native,
            a_committed=p.a_committed,
            a_for_share=p.a_for_share,
            layer_cache=layer_cache,
            audit_k=audit_k,
            k=p.k,
            n=p.n,
            payable_m=p.payable_m,
            committed_m=p.committed_m,
            native_m=p.native_m,
            a_shape=p.a_shape,
            b_shape=p.b_shape,
            layer_id=p.layer_id,
        )
        return persistent
    finally:
        if not persistent:
            _release_native_slot(p.native)


def _release_native_slot(native) -> None:
    slot = getattr(native, "slot", None)
    if slot is None:
        return
    try:
        slot.release()
    except Exception as exc:
        emit_probe("useful_gemm_slot_release_error", error=str(exc))


def _current_context_for_pending_signal(
    p: _PendingNativeSignal,
) -> tuple[object, _LayerUsefulCache, _NativePowContext, int] | None:
    graph_slot = getattr(p.native, "slot", None)
    signal_job_key = getattr(graph_slot, "last_job_key", None) if graph_slot is not None else None
    if signal_job_key is not None and signal_job_key == p.pow_context.job_key:
        return p.job, p.layer_cache, p.pow_context, p.audit_k

    persistent = bool(p.persistent or getattr(p.native, "graph_signal_persistent", False))
    if signal_job_key is not None:
        current_job_fn = getattr(p.runtime, "current_job", None)
        current_job = None
        if callable(current_job_fn):
            try:
                current_job = current_job_fn()
            except Exception:
                current_job = None
        if current_job is None:
            emit_probe(
                "dense_graph_pending_signal_job_key_unmatched",
                pending_job_id=p.job.job_id.hex(),
                layer_id=str(p.layer_id),
                signal_job_key=signal_job_key.hex(),
                pending_job_key=p.pow_context.job_key.hex(),
            )
            return None

        config = p.layer_cache.config
        config_bytes = config.to_bytes()
        current_job_key = blake3_digest(current_job.sigma + config_bytes)
        if current_job_key != signal_job_key:
            emit_probe(
                "dense_graph_pending_signal_job_key_unmatched",
                pending_job_id=p.job.job_id.hex(),
                current_job_id=current_job.job_id.hex(),
                layer_id=str(p.layer_id),
                signal_job_key=signal_job_key.hex(),
                pending_job_key=p.pow_context.job_key.hex(),
                current_job_key=current_job_key.hex(),
            )
            return None

        return _build_current_context_for_pending_signal(
            p,
            current_job,
            current_job_key,
            event_name="dense_graph_pending_signal_uses_launch_job_key",
        )

    if persistent:
        current_job_fn = getattr(p.runtime, "current_job", None)
        current_job = None
        if callable(current_job_fn):
            try:
                current_job = current_job_fn()
            except Exception:
                current_job = None
        if current_job is not None and current_job is not p.job:
            config_bytes = p.layer_cache.config.to_bytes()
            current_job_key = blake3_digest(current_job.sigma + config_bytes)
            return _build_current_context_for_pending_signal(
                p,
                current_job,
                current_job_key,
                event_name="dense_graph_pending_signal_uses_current_job",
            )
    return p.job, p.layer_cache, p.pow_context, p.audit_k


def _build_current_context_for_pending_signal(
    p: _PendingNativeSignal,
    current_job,
    current_job_key: bytes,
    *,
    event_name: str,
) -> tuple[object, _LayerUsefulCache, _NativePowContext, int]:
    config = p.layer_cache.config
    adapter_q = current_job.adapter_q or int(os.getenv("AKOYA_VLLM_ADAPTER_Q", str(ADAPTER_Q)))
    row_indices = tuple(int(v) for v in config.rows_pattern.to_list())
    col_indices = tuple(int(v) for v in config.cols_pattern.to_list())
    layer_cache = _get_layer_cache(
        p.torch,
        p.layer_cache.b_t_tensor,
        current_job,
        str(p.layer_id),
        adapter_q,
        config,
        current_job_key,
        row_indices,
        col_indices,
    )
    pow_context = _build_pow_context(
        p.torch,
        job=current_job,
        a_committed=p.a_committed,
        a_for_share_cpu=None,
        layer_cache=layer_cache,
        row_indices=row_indices,
        col_indices=col_indices,
    )
    audit_k = max(1, int(current_job.audit_k or 1))
    emit_probe(
        event_name,
        pending_job_id=p.job.job_id.hex(),
        current_job_id=current_job.job_id.hex(),
        layer_id=str(p.layer_id),
        target_nbits=f"0x{current_job.target_nbits:08x}",
    )
    return current_job, layer_cache, pow_context, audit_k


def _submit_native_tile_candidate(
    *,
    torch,
    runtime,
    job,
    native,
    tile,
    pow_context: _NativePowContext,
    a_native,
    a_committed,
    a_for_share,
    layer_cache: _LayerUsefulCache,
    audit_k: int,
    k: int,
    n: int,
    payable_m: int,
    committed_m: int,
    native_m: int,
    a_shape: tuple[int, ...],
    b_shape: tuple[int, ...],
    layer_id: str,
) -> None:
    row_indices = tuple(int(v) for v in tile.row_indices)
    col_indices = tuple(int(v) for v in tile.col_indices)
    native_target_words = tuple(int(v) & 0xFFFFFFFF for v in getattr(tile, "target_words", ()))
    native_claimed_hash = bytes(getattr(tile, "claimed_hash", b""))
    if len(native_claimed_hash) != 32 or not any(native_claimed_hash):
        native_claimed_hash = b""
    expected_target_words = tuple(int(v) & 0xFFFFFFFF for v in pow_context.target_words)
    if native_target_words != expected_target_words:
        emit_probe(
            "native_signal_corruption",
            job_id=job.job_id.hex(),
            shape=f"A={a_shape} native_A=({native_m}, {k}) B_t={b_shape}",
            native_tile_row=tile.tile_row,
            native_tile_col=tile.tile_col,
            native_target_words=list(native_target_words),
            pow_target_words=list(expected_target_words),
            row_indices=list(row_indices),
            col_indices=list(col_indices),
        )
        return

    RUNTIME_COUNTERS.increment("akoya_vllm_native_signals_total")
    graph_slot = getattr(native, "slot", None)
    graph_sequence = getattr(graph_slot, "last_signal_sequence", None)
    graph_handle = getattr(getattr(graph_slot, "handle", None), "value", None)
    signal_committed_m = int(getattr(graph_slot, "last_a_hash_m", 0) or 0) if graph_slot is not None else 0
    signal_payable_m = int(getattr(graph_slot, "last_payable_m", 0) or 0) if graph_slot is not None else 0
    if signal_committed_m <= 0:
        signal_committed_m = committed_m
    if signal_payable_m <= 0:
        signal_payable_m = payable_m

    if not _indices_in_bounds(row_indices, signal_payable_m) or not _indices_in_bounds(col_indices, n):
        emit_probe(
            "useful_gemm_candidate_dropped_padding",
            job_id=job.job_id.hex(),
            shape=(
                f"A={a_shape} payable_A=({signal_payable_m}, {k}) "
                f"committed_A=({signal_committed_m}, {k}) native_A=({native_m}, {k}) B_t={b_shape}"
            ),
            native_tile_row=tile.tile_row,
            native_tile_col=tile.tile_col,
            native_sequence=int(graph_sequence) if graph_sequence is not None else None,
            native_handle=int(graph_handle) if graph_handle is not None else None,
            row_indices=list(row_indices),
            col_indices=list(col_indices),
        )
        return

    if not _indices_in_bounds(row_indices, int(a_native.shape[0])) or not _indices_in_bounds(
        col_indices, int(layer_cache.b_t_tensor.shape[0])
    ):
        emit_probe(
            "useful_gemm_candidate_dropped_bounds",
            job_id=job.job_id.hex(),
            shape=f"A={a_shape} native_A=({native_m}, {k}) B_t={b_shape}",
            row_indices=list(row_indices),
            col_indices=list(col_indices),
        )
        return

    expected_hash_a = getattr(graph_slot, "last_hash_a", None) if graph_slot is not None else None
    expected_hash_b = getattr(graph_slot, "last_hash_b", None) if graph_slot is not None else None
    if graph_slot is None and pow_context.a_hash_tensor is not None and pow_context.b_hash_tensor is not None:
        try:
            expected_hash_a = pow_context.a_hash_tensor.detach().cpu().numpy().astype(np.uint8).tobytes()
            expected_hash_b = pow_context.b_hash_tensor.detach().cpu().numpy().astype(np.uint8).tobytes()
        except Exception:
            expected_hash_a = None
            expected_hash_b = None
    a_leaf_cvs: bytes | None = None
    b_leaf_cvs: bytes | None = None
    a_snapshot_matrix: np.ndarray | None = None
    if row_indices and col_indices:
        if pow_context.a_leaf_cvs_tensor is not None and getattr(native, "b_leaf_cvs_tensor", None) is not None:
            a_leaf_cvs = (
                pow_context.a_leaf_cvs_tensor.detach().cpu().numpy().astype(np.uint8).tobytes()
            )
            b_leaf_cvs = (
                getattr(native, "b_leaf_cvs_tensor").detach().cpu().numpy().astype(np.uint8).tobytes()
            )
        elif graph_slot is not None:
            copy_a_leaf_cvs = getattr(graph_slot, "copy_a_leaf_cvs", None)
            copy_b_leaf_cvs = getattr(graph_slot, "copy_b_leaf_cvs", None)
            if callable(copy_a_leaf_cvs) and callable(copy_b_leaf_cvs):
                a_leaf_cvs = copy_a_leaf_cvs(_leaf_cvs_byte_count(signal_committed_m, k))
                b_leaf_cvs = copy_b_leaf_cvs(_leaf_cvs_byte_count(n, k))
                copy_a_snapshot = getattr(graph_slot, "copy_a_snapshot", None)
                if callable(copy_a_snapshot):
                    a_snapshot_bytes = copy_a_snapshot(int(signal_committed_m) * int(k))
                    if a_snapshot_bytes is not None:
                        a_snapshot_matrix = np.frombuffer(a_snapshot_bytes, dtype=np.int8).reshape(
                            int(signal_committed_m), int(k)
                        ).copy()

    fast_candidate = bool(
        a_leaf_cvs is not None
        and b_leaf_cvs is not None
        and row_indices
        and col_indices
        and (graph_slot is None or a_snapshot_matrix is not None)
    )
    if graph_slot is not None and not fast_candidate:
        emit_probe(
            "useful_gemm_candidate_dropped_missing_graph_snapshot",
            job_id=job.job_id.hex(),
            shape=f"A={a_shape} native_A=({native_m}, {k}) B_t={b_shape}",
            native_tile_row=tile.tile_row,
            native_tile_col=tile.tile_col,
            native_sequence=int(graph_sequence) if graph_sequence is not None else None,
            native_handle=int(graph_handle) if graph_handle is not None else None,
            has_a_leaf_cvs=a_leaf_cvs is not None,
            has_b_leaf_cvs=b_leaf_cvs is not None,
            has_a_snapshot=a_snapshot_matrix is not None,
        )
        return
    if fast_candidate:
        a_candidate = (
            a_snapshot_matrix[np.asarray(row_indices, dtype=np.int64), :].copy()
            if a_snapshot_matrix is not None
            else _take_i8_rows_cpu(a_native, row_indices)
        )
        b_candidate = _take_i8_rows_cpu(layer_cache.b_t_tensor, col_indices)
        a_min = int(a_candidate.min()) if a_candidate.size else None
        a_max = int(a_candidate.max()) if a_candidate.size else None
        b_min = int(b_candidate.min()) if b_candidate.size else None
        b_max = int(b_candidate.max()) if b_candidate.size else None
        native_data_hash = native_claimed_hash or None
        if native_data_hash is None and graph_slot is not None:
            native_data_hash = getattr(graph_slot, "last_claimed_hash", None)
        native_data_meets_target = True if native_data_hash is not None else None
        if _debug_native_hash_verify_enabled():
            ap_ea_candidate = _take_i8_rows_cpu(native.ap_ea, row_indices)
            bpeb_candidate = _take_i8_rows_cpu(native.b_pow_t, col_indices)
            debug_native_data_hash = _hash_native_noised_strips(
                ap_ea_candidate,
                bpeb_candidate,
                _pow_key_bytes(torch, pow_context),
            )
            debug_meets_target = int.from_bytes(debug_native_data_hash, "little") <= pow_context.target_bound
            if native_data_hash is None:
                native_data_hash = debug_native_data_hash
                native_data_meets_target = debug_meets_target
            elif native_data_hash != debug_native_data_hash:
                emit_probe(
                    "useful_gemm_debug_native_hash_mismatch",
                    job_id=job.job_id.hex(),
                    native_claimed_hash=native_data_hash.hex(),
                    debug_hash=debug_native_data_hash.hex(),
                    debug_meets_target=debug_meets_target,
                )
        a_audit = (
            a_snapshot_matrix[:audit_k, :].astype(np.int8).copy()
            if a_snapshot_matrix is not None
            else a_committed[:audit_k, :].detach().cpu().numpy().astype(np.int8).copy()
        )
        if (
            os.getenv("AKOYA_VLLM_DEBUG_SNAPSHOT_ROOT", "").lower() in {"1", "true", "yes", "on"}
            and a_snapshot_matrix is not None
            and a_leaf_cvs is not None
            and expected_hash_a is not None
        ):
            try:
                from akoya_vllm_miner.pool import wire_share as _wire_share_debug

                leaf_root = _wire_share_debug._build_merkle_proof_from_leaf_cvs(
                    leaf_cvs=a_leaf_cvs,
                    row_indices=row_indices,
                    selected_rows=a_snapshot_matrix[np.asarray(row_indices, dtype=np.int64), :],
                    row_width=k,
                    total_rows=signal_committed_m,
                    job_key=pow_context.job_key,
                ).root
                full_root = _wire_share_debug._build_merkle_proof(
                    a_snapshot_matrix.tobytes(order="C"),
                    row_indices,
                    k,
                    pow_context.job_key,
                ).root
                emit_probe(
                    "dense_graph_snapshot_root_check",
                    job_id=job.job_id.hex(),
                    native_sequence=int(graph_sequence) if graph_sequence is not None else None,
                    native_handle=int(graph_handle) if graph_handle is not None else None,
                    expected_hash_a=expected_hash_a.hex(),
                    leaf_root=leaf_root.hex(),
                    full_root=full_root.hex(),
                    leaf_matches_expected=leaf_root == expected_hash_a,
                    full_matches_expected=full_root == expected_hash_a,
                    leaf_matches_full=leaf_root == full_root,
                    committed_m=signal_committed_m,
                    payable_m=signal_payable_m,
                    k=k,
                    row_indices=list(row_indices),
                )
            except Exception as exc:
                emit_probe(
                    "dense_graph_snapshot_root_check_failed",
                    job_id=job.job_id.hex(),
                    native_sequence=int(graph_sequence) if graph_sequence is not None else None,
                    error=str(exc),
                )
        proof_m = signal_committed_m
        proof_n = n
        proof_k = k
    else:
        a_candidate = a_for_share.detach().cpu().numpy().astype(np.int8).copy()
        b_candidate = layer_cache.b_t_tensor.detach().cpu().numpy().astype(np.int8).copy()
        a_min = int(a_candidate.min()) if a_candidate.size else None
        a_max = int(a_candidate.max()) if a_candidate.size else None
        b_min = int(b_candidate.min()) if b_candidate.size else None
        b_max = int(b_candidate.max()) if b_candidate.size else None
        native_data_hash = native_claimed_hash or None
        if native_data_hash is None and graph_slot is not None:
            native_data_hash = getattr(graph_slot, "last_claimed_hash", None)
        native_data_meets_target = True if native_data_hash is not None else None
        a_audit = None
        a_leaf_cvs = None
        b_leaf_cvs = None
        proof_m = None
        proof_n = None
        proof_k = None

    emit_probe(
        "useful_gemm_candidate",
        job_id=job.job_id.hex(),
        shape=f"A={a_shape} native_A=({native_m}, {k}) B_t={b_shape}",
        native_pow_signal=True,
        native_tile_row=tile.tile_row,
        native_tile_col=tile.tile_col,
        native_num_registers=getattr(tile, "num_registers", 0),
        native_register_pair_count=len(getattr(tile, "register_pairs", ())),
        native_cartesian_pair_count=len(row_indices) * len(col_indices),
        signal_committed_m=signal_committed_m,
        signal_payable_m=signal_payable_m,
        row_indices=list(row_indices),
        col_indices=list(col_indices),
        native_target_words=list(native_target_words),
        pow_target_words=list(pow_context.target_words),
        a_min=a_min,
        a_max=a_max,
        b_min=b_min,
        b_max=b_max,
        native_data_hash=native_data_hash.hex() if native_data_hash is not None else "",
        expected_hash_a=expected_hash_a.hex() if expected_hash_a is not None else "",
        expected_hash_b=expected_hash_b.hex() if expected_hash_b is not None else "",
        native_data_meets_target=native_data_meets_target,
        fast_path=bool(fast_candidate),
    )
    runtime.offer_candidate(
        UsefulShareCandidate(
            a_matrix=a_candidate,
            b_t=b_candidate,
            layer_id=str(layer_id),
            shape=f"A={a_shape} native_A=({native_m}, {k}) B_t={b_shape}",
            source="vllm",
            native_pow_signal=True,
            row_indices=row_indices,
            col_indices=col_indices,
            native_tile_row=tile.tile_row,
            native_tile_col=tile.tile_col,
            native_target_words=native_target_words,
            a_min=a_min,
            a_max=a_max,
            b_min=b_min,
            b_max=b_max,
            native_data_hash=native_data_hash,
            native_data_meets_target=native_data_meets_target,
            expected_hash_a=expected_hash_a,
            expected_hash_b=expected_hash_b,
            a_leaf_cvs=a_leaf_cvs,
            b_leaf_cvs=b_leaf_cvs,
            a_audit_slice=a_audit,
            proof_m=proof_m,
            proof_n=proof_n,
            proof_k=proof_k,
            native_sequence=int(graph_sequence) if graph_sequence is not None else None,
            native_handle=int(graph_handle) if graph_handle is not None else None,
        ),
        job,
    )


def _instant_perf_snapshot(
    *,
    m: int,
    n: int,
    k: int,
    row_pattern_size: int,
    col_pattern_size: int,
    dot_product_length: int,
    elapsed_seconds: float,
) -> dict[str, object]:
    row_pattern_size = max(1, int(row_pattern_size))
    col_pattern_size = max(1, int(col_pattern_size))
    dot_product_length = max(0, int(dot_product_length))
    tiles = (int(m) // row_pattern_size) * (int(n) // col_pattern_size)
    difficulty_adjustment_factor = row_pattern_size * col_pattern_size * dot_product_length
    if elapsed_seconds <= 0:
        return {
            "tiles": tiles,
            "tmads_s": 0.0,
            "hashes_s": 0.0,
            "hashrate": "0 H/s",
        }
    tmads_s = (int(m) * int(n) * int(k) / elapsed_seconds) / 1e12
    hashes_s = (tiles / elapsed_seconds) * difficulty_adjustment_factor
    return {
        "tiles": tiles,
        "tmads_s": round(tmads_s, 3),
        "hashes_s": hashes_s,
        "hashrate": format_hash_rate(hashes_s),
    }


def _record_layer_perf(
    *,
    layer_id: str,
    m: int,
    n: int,
    k: int,
    original_m: int | None = None,
    payable_m: int | None = None,
    committed_m: int | None = None,
    native_m: int | None = None,
    row_pattern_size: int,
    col_pattern_size: int,
    dot_product_length: int,
    native_ms: float,
    total_ms: float,
    native_hit: bool,
) -> None:
    snapshot = USEFUL_LAYER_STATS.record_layer(
        layer_id=layer_id,
        m=m,
        n=n,
        k=k,
        original_m=original_m,
        payable_m=payable_m,
        committed_m=committed_m,
        native_m=native_m,
        row_pattern_size=row_pattern_size,
        col_pattern_size=col_pattern_size,
        dot_product_length=dot_product_length,
        native_ms=native_ms,
        total_ms=total_ms,
        native_hit=native_hit,
    )
    if snapshot is None:
        return
    emit_probe(
        "useful_gemm_layer_stats",
        window_seconds=snapshot.window_seconds,
        layers=snapshot.layers,
    )
    LOG.info(
        "worker [layer-stats] window=%.1fs layers=%s",
        snapshot.window_seconds,
        snapshot.layers[: min(5, len(snapshot.layers))],
    )


def _cache_key(b_t, job, layer_id: str, adapter_q: int, job_key: bytes, adapter_enabled: bool) -> tuple[object, ...]:
    return (
        int(b_t.data_ptr()),
        tuple(int(v) for v in b_t.shape),
        str(b_t.device),
        job_key,
        job.adapter_seed if adapter_enabled else b"",
        int(adapter_q) if adapter_enabled else 0,
        str(layer_id),
        os.getenv("AKOYA_VLLM_MODEL", MODEL_ID),
        "adapter" if adapter_enabled else "raw",
    )


def _get_layer_cache(
    torch,
    b_t,
    job,
    layer_id: str,
    adapter_q: int,
    config,
    job_key: bytes,
    row_indices: tuple[int, ...],
    col_indices: tuple[int, ...],
) -> _LayerUsefulCache:
    global _B_HASH_CACHE_JOB_ID

    job_id = bytes(job.job_id)
    if _B_HASH_CACHE_JOB_ID != job_id:
        _B_HASH_CACHE.clear()
        _B_HASH_CACHE_JOB_ID = job_id

    adapter_enabled = _adapter_enabled()
    key = _cache_key(b_t, job, layer_id, adapter_q, job_key, adapter_enabled)
    cached = _B_HASH_CACHE.get(key)
    if cached is not None:
        _B_HASH_CACHE.move_to_end(key)
        emit_probe(
            "useful_gemm_b_hash_cache_reused",
            layer_id=str(layer_id),
            shape=f"B_t={tuple(b_t.shape)}",
            mode="adapter" if adapter_enabled else "raw",
        )
        return cached

    started = time.perf_counter()
    if adapter_enabled:
        b_t_cpu = b_t.detach().cpu().numpy().astype(np.int8).copy()
        b_model = b_t_cpu.T.copy()
        context = AdapterContext(
            pool_id=job.pool_id.hex(),
            job_id=job.job_id.hex(),
            model_id=os.getenv("AKOYA_VLLM_MODEL", MODEL_ID),
            layer_id=str(layer_id),
            sigma=0,
            adapter_seed=job.adapter_seed,
        )
        adapter = derive_adapter(context, b_model, q=adapter_q)
        b_star = apply_adapter(b_model, adapter)
        b_for_gemm = torch.from_numpy(np.ascontiguousarray(b_star.T)).to(device=b_t.device).contiguous()
    else:
        adapter = _identity_adapter(job, layer_id, int(b_t.shape[1]), int(b_t.shape[0]))
        b_for_gemm = b_t.contiguous()

    if b_for_gemm.device.type == "cuda":
        hash_b_tensor = torch.empty((32,), device=b_for_gemm.device, dtype=torch.uint8)
        b_leaf_count = _ceil_div(int(b_for_gemm.shape[0]) * int(b_for_gemm.shape[1]), LEAF_SIZE)
        b_leaf_cvs_tensor = torch.empty((b_leaf_count * 32,), device=b_for_gemm.device, dtype=torch.uint8)
        job_key_tensor = _bytes_to_device_tensor(torch, job_key, device=b_for_gemm.device)
    else:
        hash_b_tensor = torch.empty((32,), dtype=torch.uint8)
        b_leaf_count = _ceil_div(int(b_for_gemm.shape[0]) * int(b_for_gemm.shape[1]), LEAF_SIZE)
        b_leaf_cvs_tensor = torch.empty((b_leaf_count * 32,), dtype=torch.uint8)
        job_key_tensor = _bytes_to_device_tensor(torch, job_key, device=b_for_gemm.device)

    cached = _LayerUsefulCache(
        adapter=adapter,
        b_t_tensor=b_for_gemm,
        hash_b_tensor=hash_b_tensor,
        b_leaf_cvs_tensor=b_leaf_cvs_tensor,
        job_key_tensor=job_key_tensor,
        config=config,
        job_key=job_key,
        n=int(b_t.shape[0]),
        k=int(b_t.shape[1]),
    )
    while _B_HASH_LAYER_CACHE_MAX > 0 and len(_B_HASH_CACHE) >= _B_HASH_LAYER_CACHE_MAX:
        _B_HASH_CACHE.popitem(last=False)
    _B_HASH_CACHE[key] = cached
    emit_probe(
        "useful_gemm_b_hash_cache_built",
        layer_id=str(layer_id),
        shape=f"B_t={tuple(b_t.shape)}",
        mode="adapter" if adapter_enabled else "raw",
        ms=round((time.perf_counter() - started) * 1000.0, 3),
    )
    return cached


def _build_pow_context(
    torch,
    *,
    job,
    a_committed,
    a_for_share_cpu: np.ndarray | None,
    layer_cache: _LayerUsefulCache,
    row_indices: tuple[int, ...],
    col_indices: tuple[int, ...],
) -> _NativePowContext:
    config = layer_cache.config
    job_key = layer_cache.job_key
    target_bound = adjusted_difficulty_bound(job.target_nbits, config)
    target_words = target_to_u32_words(target_bound)

    if layer_cache.hash_b_tensor is not None and layer_cache.job_key_tensor is not None:
        a_data_size = int(a_committed.shape[0]) * int(a_committed.shape[1])
        b_data_size = int(layer_cache.n) * int(layer_cache.k)
        roots_blocks = _ceil_div(max(a_data_size, b_data_size), TENSOR_HASH_THREADS * LEAF_SIZE)
        leaf_count = _ceil_div(a_data_size, LEAF_SIZE)
        pow_tensors = _get_pow_tensor_cache(
            torch,
            device=a_committed.device,
            target_words=target_words,
            job_key=job_key,
            a_data_size=a_data_size,
            b_data_size=b_data_size,
            leaf_count=leaf_count,
            roots_blocks=roots_blocks,
        )
        return _NativePowContext(
            target_words=target_words,
            target_tensor=pow_tensors.target_tensor,
            pow_key=None,
            pow_key_tensor=pow_tensors.pow_key_tensor,
            job_key=job_key,
            target_bound=target_bound,
            a_hash_tensor=pow_tensors.a_hash_tensor,
            a_leaf_cvs_tensor=pow_tensors.a_leaf_cvs_tensor,
            commit_b_tensor=pow_tensors.commit_b_tensor,
            job_key_tensor=layer_cache.job_key_tensor,
            hash_roots_tensor=pow_tensors.hash_roots_tensor,
            b_hash_tensor=layer_cache.hash_b_tensor,
            a_hash_m=int(a_committed.shape[0]),
        )

    raise RuntimeError("useful vLLM mining requires CUDA native B preparation")


def akoya_useful_gemm(
    *,
    torch,
    a,
    b,
    scale_a,
    scale_b,
    out_dtype,
    layer,
) -> object | None:
    diag_stage = memory_diag_stage()
    runtime = get_worker_runtime()
    job = runtime.current_job() if runtime is not None else None
    if job is None:
        _emit_useful_skip("useful_gemm_fallback_no_job", has_runtime=runtime is not None, reason="no_job")
        RUNTIME_COUNTERS.increment("akoya_vllm_warmup_gemms_total")
        return None
    mining_enabled = getattr(runtime, "mining_enabled", None)
    if callable(mining_enabled) and not bool(mining_enabled()):
        try:
            graph_capture = bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
        except Exception:
            graph_capture = False
        compile_capture_enabled = os.getenv("AKOYA_VLLM_MINE_DURING_COMPILE", "1").lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        if not (compile_capture_enabled and graph_capture):
            _emit_useful_skip(
                "useful_gemm_fallback_mining_paused",
                has_runtime=True,
                reason="mining_paused",
                graph_capture=graph_capture,
            )
            RUNTIME_COUNTERS.increment("akoya_vllm_warmup_gemms_total")
            return None
    if memory_diag_stops_at("job_only"):
        _emit_memory_diag_boundary(
            diag_stage,
            "job_snapshot_only",
            job_id=job.job_id.hex(),
            target_nbits=f"0x{job.target_nbits:08x}",
        )
        return None

    a_c = a.contiguous()
    b_c = b.contiguous()
    m, k = a_c.shape
    n = b_c.shape[0]
    try:
        from akoya_vllm_miner.vllm.config import config as vllm_mining_config

        if not vllm_mining_config.should_use_noisy_gemm(int(m), int(n), int(k)):
            _emit_useful_skip(
                "useful_gemm_fallback_shape_gate",
                m=int(m),
                n=int(n),
                k=int(k),
                reason="shape_gate",
            )
            return None
    except Exception as exc:
        _emit_useful_skip(
            "useful_gemm_fallback_shape_gate_error",
            m=int(m),
            n=int(n),
            k=int(k),
            reason=str(exc),
        )
        return None
    layer_id = (
        getattr(layer, "prefix", None)
        or getattr(layer, "name", None)
        or (layer.__class__.__name__ if layer is not None else "unknown")
    )
    if _is_current_stream_capturing(torch):
        job = _job_for_graph_capture(job, layer_id=str(layer_id), device=a_c.device, n=int(n), k=int(k))
    audit_k = max(1, int(job.audit_k or 1))
    adapter_q = job.adapter_q or int(os.getenv("AKOYA_VLLM_ADAPTER_Q", str(ADAPTER_Q)))
    t0 = time.perf_counter()
    (
        a_native,
        a_committed,
        a_for_share,
        scale_a_native,
        original_m,
        committed_m,
        native_m,
        challenge_rows,
        payable_m,
    ) = _prepare_a_rows_for_useful_shape(
        torch,
        a_c,
        scale_a,
        job.pool_seed,
        audit_k,
    )
    _debug_sync_cuda(
        torch,
        "akoya_prepare_a_rows",
        layer=str(layer_id),
        a_shape=tuple(a_c.shape),
        native_a_shape=tuple(a_native.shape),
        b_shape=tuple(b_c.shape),
    )
    if memory_diag_stops_at("a_prep"):
        _emit_memory_diag_boundary(
            diag_stage,
            "a_challenge_padding_prepared",
            layer=str(layer_id),
            job_id=job.job_id.hex(),
            a_shape=tuple(a_c.shape),
            native_a_shape=tuple(a_native.shape),
            committed_m=committed_m,
            payable_m=payable_m,
            challenge_rows=challenge_rows,
            b_shape=tuple(b_c.shape),
        )
        return None

    try:
        validate_useful_shape(native_m, n, k, 64)
    except ValueError as exc:
        _emit_useful_skip("useful_gemm_fallback_bad_shape", m=native_m, n=n, k=k, reason=str(exc))
        LOG.debug("skipping useful CAPI for unsupported GEMM shape: %s", exc)
        return None
    if n % 256 != 0:
        _emit_useful_skip(
            "useful_gemm_fallback_bad_shape",
            m=committed_m,
            native_m=native_m,
            n=n,
            k=k,
            reason="native_n_alignment",
        )
        LOG.debug("skipping useful CAPI because N=%s is not 256-aligned", n)
        return None

    try:
        row_indices, col_indices = choose_useful_tile_indices(
            a_rows_with_challenge=committed_m,
            n=n,
            k=k,
            r=WIRE_RANK,
        )
    except ValueError as exc:
        _emit_useful_skip("useful_gemm_fallback_no_config", m=committed_m, native_m=native_m, n=n, k=k, reason=str(exc))
        LOG.debug("skipping useful CAPI because no Pearl 4.8 config fits: %s", exc)
        return None

    share_shape = check_useful_share_config_shape(
        a_rows_with_challenge=committed_m,
        n=n,
        k=k,
        r=WIRE_RANK,
        row_count=len(row_indices),
        col_count=len(col_indices),
    )
    if not share_shape.ok:
        _emit_useful_skip(
            "useful_gemm_fallback_pool_shape",
            m=committed_m,
            native_m=native_m,
            n=n,
            k=k,
            proof_m=share_shape.proof_m,
            proof_n=share_shape.proof_n,
            reason=share_shape.reason,
        )
        LOG.debug("skipping useful CAPI for pool-ineligible GEMM shape: %s", share_shape.reason)
        return None

    config, job_key = _job_key_for_config(
        job,
        k,
        row_indices=row_indices,
        col_indices=col_indices,
    )

    t_cache_start = time.perf_counter()
    layer_cache = _get_layer_cache(
        torch,
        b_c,
        job,
        str(layer_id),
        adapter_q,
        config,
        job_key,
        row_indices,
        col_indices,
    )
    t_cache_done = time.perf_counter()

    emit_probe(
        "useful_gemm_enter",
        m=committed_m,
        native_m=native_m,
        n=n,
        k=k,
        original_m=original_m,
        row_pattern_size=len(row_indices),
        col_pattern_size=len(col_indices),
        job_id=job.job_id.hex(),
    )
    t_pow_start = time.perf_counter()
    cpu_a_for_pow = (
        a_for_share.detach().cpu().numpy().astype(np.int8).copy()
        if a_for_share.device.type != "cuda"
        else None
    )
    pow_context = _build_pow_context(
        torch,
        job=job,
        a_committed=a_committed,
        a_for_share_cpu=cpu_a_for_pow,
        layer_cache=layer_cache,
        row_indices=row_indices,
        col_indices=col_indices,
    )
    t_pow_done = time.perf_counter()
    if memory_diag_stops_at("pow_tensors"):
        _emit_memory_diag_boundary(
            diag_stage,
            "pow_tensors_prepared",
            layer=str(layer_id),
            job_id=job.job_id.hex(),
            a_shape=tuple(a_c.shape),
            native_a_shape=tuple(a_native.shape),
            b_shape=tuple(b_c.shape),
            has_target_tensor=pow_context.target_tensor is not None,
            has_pow_key_tensor=pow_context.pow_key_tensor is not None,
            has_a_hash_tensor=pow_context.a_hash_tensor is not None,
            has_b_hash_tensor=pow_context.b_hash_tensor is not None,
        )
        return None
    if memory_diag_stops_at("handle_only"):
        memory_stats = ensure_useful_graph_op_handle(
            torch=torch,
            a=a_native,
            m=native_m,
            n=n,
            k=k,
            r=WIRE_RANK,
            job_key=pow_context.job_key,
            target_words=pow_context.target_words,
            pool_seed=job.pool_seed,
            config_bytes=config.to_bytes(),
            audit_k=audit_k,
        )
        _emit_memory_diag_boundary(
            diag_stage,
            "useful_op_handle_created",
            layer=str(layer_id),
            job_id=job.job_id.hex(),
            a_shape=tuple(a_c.shape),
            native_a_shape=tuple(a_native.shape),
            b_shape=tuple(b_c.shape),
            native_total_device_bytes=memory_stats.get("total_device_bytes", 0),
            native_workspace_bytes=memory_stats.get("workspace_bytes", 0),
            native_b_cache_bytes=memory_stats.get("b_cache_bytes", 0),
        )
        return None
    if memory_diag_stops_at("slot_output_only"):
        output, memory_stats = ensure_useful_graph_op_output(
            torch=torch,
            a=a_native,
            m=native_m,
            n=n,
            k=k,
            r=WIRE_RANK,
            job_key=pow_context.job_key,
            target_words=pow_context.target_words,
            pool_seed=job.pool_seed,
            config_bytes=config.to_bytes(),
            audit_k=audit_k,
            output_m=original_m,
            output_row_offset=challenge_rows,
            out_dtype=out_dtype,
        )
        _emit_memory_diag_boundary(
            diag_stage,
            "useful_op_slot_output_returned",
            layer=str(layer_id),
            job_id=job.job_id.hex(),
            a_shape=tuple(a_c.shape),
            native_a_shape=tuple(a_native.shape),
            output_shape=tuple(output.shape),
            b_shape=tuple(b_c.shape),
            native_total_device_bytes=memory_stats.get("total_device_bytes", 0),
            native_workspace_bytes=memory_stats.get("workspace_bytes", 0),
            native_b_cache_bytes=memory_stats.get("b_cache_bytes", 0),
            graph_memory=get_useful_graph_op_registry_stats(),
        )
        return output
    t_native_start = time.perf_counter()
    native = useful_gemm_adapted(
        torch=torch,
        a=a_native,
        b_t=b_c,
        scale_a=scale_a_native,
        scale_b=scale_b,
        out_dtype=out_dtype,
        adapter_context=layer_cache.adapter.context,
        adapter_q=adapter_q,
        adapter=layer_cache.adapter,
        b_star_t_override=layer_cache.b_t_tensor,
        noise_rank=64,
        pow_target_words=pow_context.target_words,
        pow_target_tensor=pow_context.target_tensor,
        pow_key=pow_context.pow_key,
        pow_key_tensor=pow_context.pow_key_tensor,
        native_job_key_tensor=pow_context.job_key_tensor,
        native_b_hash_tensor=pow_context.b_hash_tensor,
        native_a_hash_tensor=pow_context.a_hash_tensor,
        native_a_leaf_cvs_tensor=pow_context.a_leaf_cvs_tensor,
        native_b_leaf_cvs_tensor=layer_cache.b_leaf_cvs_tensor,
        native_hash_roots_tensor=pow_context.hash_roots_tensor,
        native_commit_b_tensor=pow_context.commit_b_tensor,
        native_a_hash_m=pow_context.a_hash_m,
        native_job_key=pow_context.job_key,
        native_pool_seed=job.pool_seed,
        native_config_bytes=config.to_bytes(),
        native_audit_k=audit_k,
        native_output_m=original_m,
        native_output_row_offset=challenge_rows,
        force_pow_hit=False,
    )
    _debug_sync_cuda(
        torch,
        "akoya_useful_capi",
        layer=str(layer_id),
        a_shape=tuple(a_c.shape),
        native_a_shape=tuple(a_native.shape),
        b_shape=tuple(b_c.shape),
    )
    t_native_done = time.perf_counter()
    if memory_diag_stops_at("launch_only"):
        try:
            _emit_memory_diag_boundary(
                diag_stage,
                "useful_op_launch_completed",
                layer=str(layer_id),
                job_id=job.job_id.hex(),
                a_shape=tuple(a_c.shape),
                native_a_shape=tuple(a_native.shape),
                b_shape=tuple(b_c.shape),
                native_ms=round((t_native_done - t_native_start) * 1000.0, 3),
                graph_capture=bool(getattr(native, "graph_capture", False)),
                graph_memory=get_useful_graph_op_registry_stats(),
            )
        finally:
            _release_native_slot(native)
        return None
    RUNTIME_COUNTERS.increment("akoya_vllm_request_gemms_total")
    RUNTIME_COUNTERS.increment("akoya_vllm_useful_capi_calls_total")

    stats = USEFUL_THROUGHPUT_STATS.record_gemm(
        m=native_m,
        n=n,
        k=k,
        row_pattern_size=config.rows_pattern.size(),
        col_pattern_size=config.cols_pattern.size(),
        dot_product_length=config.dot_product_length(),
        target_nbits=job.target_nbits,
    )
    if stats is not None:
        counters = RUNTIME_COUNTERS.as_dict()
        rejected = sum(counters["akoya_vllm_share_rejects_total"].values())
        expected_seconds = stats.expected_seconds_per_open
        expected_seconds_text = (
            f"{expected_seconds:.1f}s" if expected_seconds is not None else "n/a"
        )
        graph_memory = get_useful_graph_op_registry_stats()
        emit_probe(
            "useful_gemm_stats",
            stats_scope="python_launch_window",
            graph_mode=bool(getattr(native, "graph_capture", False)),
            worker_rank=getattr(runtime, "rank", 0),
            iters_s=round(stats.iters_per_sec, 3),
            iter_ms=round(stats.iter_ms, 3),
            tiles_s=stats.tiles_per_sec,
            tmads_s=round(stats.tmads_per_sec, 3),
            hashes_s=stats.hashes_per_sec,
            hashrate=stats.formatted_hashes_per_sec,
            native_hits=counters["akoya_vllm_native_signals_total"],
            shares_submitted=counters["akoya_vllm_shares_submitted_total"],
            shares_accepted=counters["akoya_vllm_shares_accepted_total"],
            shares_rejected=rejected,
            target_nbits=f"0x{job.target_nbits:08x}",
            expected_opens_s=stats.expected_opens_per_sec,
            expected_open=expected_seconds_text,
            window_iters=stats.window_iters,
            window_seconds=round(stats.window_seconds, 3),
            last_original_m=original_m,
            last_payable_m=payable_m,
            last_committed_m=committed_m,
            last_native_m=native_m,
            useful_op_slots=graph_memory["slot_count"],
            useful_op_shapes=graph_memory["shape_count"],
            useful_op_estimated_explicit_device_bytes=graph_memory[
                "estimated_explicit_device_bytes"
            ],
            useful_op_native_reported_device_bytes=graph_memory[
                "native_reported_device_bytes"
            ],
            useful_op_native_reported_slots=graph_memory["native_reported_slots"],
            useful_op_completed_launches=graph_memory.get("completed_launches", 0),
            useful_op_hit_signals=graph_memory.get("hit_signals", 0),
            useful_op_no_hit_signals=graph_memory.get("no_hit_signals", 0),
            useful_op_overwritten_signals=graph_memory.get("overwritten_signals", 0),
        )
        LOG.info(
            "worker[%s] [stats] iters/s=%.2f iter_ms=%.1f tiles/s=%.2e tmads/s=%.2f "
            "hashes/s=%s native_hits=%s shares=%s accepted=%s rejected=%s "
            "useful_op_slots=%s useful_op_est=%.2fMiB useful_op_native=%.2fMiB "
            "useful_op_completed=%s useful_op_hits=%s overwritten=%s "
            "target=0x%08x expected_opens/s=%.3e expected_open=%s",
            getattr(runtime, "rank", 0),
            stats.iters_per_sec,
            stats.iter_ms,
            stats.tiles_per_sec,
            stats.tmads_per_sec,
            stats.formatted_hashes_per_sec,
            counters["akoya_vllm_native_signals_total"],
            counters["akoya_vllm_shares_submitted_total"],
            counters["akoya_vllm_shares_accepted_total"],
            rejected,
            graph_memory["slot_count"],
            int(graph_memory["estimated_explicit_device_bytes"]) / (1024 * 1024),
            int(graph_memory["native_reported_device_bytes"]) / (1024 * 1024),
            graph_memory.get("completed_launches", 0),
            graph_memory.get("hit_signals", 0),
            graph_memory.get("overwritten_signals", 0),
            job.target_nbits,
            stats.expected_opens_per_sec,
            expected_seconds_text,
        )

    t_correction_start = time.perf_counter()
    if getattr(native, "output_is_final", False):
        corrected = native.scaled
    elif not native.adapter.k_indices:
        corrected = native.scaled[challenge_rows : challenge_rows + original_m, :]
    else:
        correction = _torch_correction(
            torch,
            a_native,
            scale_a_native,
            scale_b,
            native.adapter,
            out_dtype,
        )
        corrected = (native.scaled - correction)[challenge_rows : challenge_rows + original_m, :]
    t_correction_done = time.perf_counter()

    t_candidate_start = time.perf_counter()
    persistent_signal = bool(getattr(native, "graph_signal_persistent", False))
    pending_signal = runtime is not None and (
        getattr(native, "signal_event", None) is not None or persistent_signal
    )
    if pending_signal:
        try:
            _enqueue_pending_signal(
                _PendingNativeSignal(
                    torch=torch,
                    runtime=runtime,
                    job=job,
                    native=native,
                    pow_context=pow_context,
                    a_native=a_native,
                    a_committed=a_committed,
                    a_for_share=a_for_share,
                    layer_cache=layer_cache,
                    audit_k=audit_k,
                    k=k,
                    n=n,
                    payable_m=payable_m,
                    committed_m=committed_m,
                    native_m=native_m,
                    a_shape=tuple(a_c.shape),
                    b_shape=tuple(b_c.shape),
                    layer_id=str(layer_id),
                    persistent=persistent_signal,
                )
            )
        except Exception:
            _release_native_slot(native)
            raise
        t_candidate_done = time.perf_counter()
    elif runtime is not None and native.native_pow_signal:
        try:
            tile = SimpleNamespace(
                row_indices=native.row_indices,
                col_indices=native.col_indices,
                register_pairs=getattr(native, "register_pairs", ()),
                num_registers=getattr(native, "num_registers", 0),
                tile_row=native.tile_row,
                tile_col=native.tile_col,
                target_words=native.target_words,
            )
            _submit_native_tile_candidate(
                torch=torch,
                runtime=runtime,
                job=job,
                native=native,
                tile=tile,
                pow_context=pow_context,
                a_native=a_native,
                a_committed=a_committed,
                a_for_share=a_for_share,
                layer_cache=layer_cache,
                audit_k=audit_k,
                k=k,
                n=n,
                payable_m=payable_m,
                committed_m=committed_m,
                native_m=native_m,
                a_shape=tuple(a_c.shape),
                b_shape=tuple(b_c.shape),
                layer_id=str(layer_id),
            )
        finally:
            _release_native_slot(native)
        t_candidate_done = time.perf_counter()
    elif runtime is not None and not native.native_pow_signal:
        try:
            emit_probe(
                "useful_gemm_no_native_share",
                job_id=job.job_id.hex(),
                shape=f"A={tuple(a_c.shape)} native_A=({native_m}, {k}) B_t={tuple(b_c.shape)}",
            )
        finally:
            _release_native_slot(native)
        t_candidate_done = time.perf_counter()
    else:
        _release_native_slot(native)
        t_candidate_done = time.perf_counter()

    emit_probe(
        "useful_gemm_perf",
        job_id=job.job_id.hex(),
        shape=f"A={tuple(a_c.shape)} native_A=({native_m}, {k}) B_t={tuple(b_c.shape)}",
        native_hit=native.native_pow_signal,
        native_signal_pending=bool(pending_signal),
        row_pattern_size=config.rows_pattern.size(),
        col_pattern_size=config.cols_pattern.size(),
        dot_product_length=config.dot_product_length(),
        native_ms=round((t_native_done - t_native_start) * 1000.0, 3),
        total_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        **_instant_perf_snapshot(
            m=native_m,
            n=n,
            k=k,
            row_pattern_size=config.rows_pattern.size(),
            col_pattern_size=config.cols_pattern.size(),
            dot_product_length=config.dot_product_length(),
            elapsed_seconds=t_native_done - t_native_start,
        ),
    )

    emit_probe(
        "useful_gemm_timing",
        job_id=job.job_id.hex(),
        shape=f"A={tuple(a_c.shape)} native_A=({native_m}, {k}) B_t={tuple(b_c.shape)}",
        native_hit=native.native_pow_signal,
        native_signal_pending=bool(pending_signal),
        prepare_ms=round((t_cache_start - t0) * 1000.0, 3),
        b_hash_cache_ms=round((t_cache_done - t_cache_start) * 1000.0, 3),
        a_hash_commit_ms=round((t_pow_done - t_pow_start) * 1000.0, 3),
        b_hash_cache_mode=getattr(native, "b_hash_cache_stats", {}).get("mode"),
        b_hash_cache_hits=getattr(native, "b_hash_cache_stats", {}).get("hits"),
        b_hash_cache_misses=getattr(native, "b_hash_cache_stats", {}).get("misses"),
        b_hash_cache_entries=getattr(native, "b_hash_cache_stats", {}).get("entries"),
        b_hash_cache_bytes=getattr(native, "b_hash_cache_stats", {}).get("bytes"),
        native_ms=round((t_native_done - t_native_start) * 1000.0, 3),
        correction_ms=round((t_correction_done - t_correction_start) * 1000.0, 3),
        candidate_ms=round((t_candidate_done - t_candidate_start) * 1000.0, 3),
        total_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )
    _record_layer_perf(
        layer_id=str(layer_id),
        m=native_m,
        n=n,
        k=k,
        original_m=original_m,
        payable_m=payable_m,
        committed_m=committed_m,
        native_m=native_m,
        row_pattern_size=config.rows_pattern.size(),
        col_pattern_size=config.cols_pattern.size(),
        dot_product_length=config.dot_product_length(),
        native_ms=(t_native_done - t_native_start) * 1000.0,
        total_ms=(time.perf_counter() - t0) * 1000.0,
        native_hit=bool(native.native_pow_signal),
    )

    return corrected
