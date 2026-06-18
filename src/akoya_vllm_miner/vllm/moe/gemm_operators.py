from __future__ import annotations

import ctypes
import os
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from akoya_vllm_miner.vllm.pearl_gemm import noisy_gemm

from akoya_vllm_miner.consensus.challenge import generate_a_challenge_rows
from akoya_vllm_miner.consensus.hashing import blake3_digest
from akoya_vllm_miner.consensus.rules import (
    MoEConfiguration,
    adjusted_difficulty_bound,
    config_from_indices,
    moe_commitment_hash,
)
from akoya_vllm_miner.pool.wire_share import (
    _build_merkle_proof,
    _matrix_bytes,
    check_useful_share_config_shape,
    choose_useful_tile_indices,
    prime_leaf_cv_merkle_cache,
    target_to_u32_words,
)
from akoya_vllm_miner.runtime.candidate import UsefulShareCandidate
from akoya_vllm_miner.runtime.moe_routing import (
    build_routing_data,
    get_build_routing_data_scratchpad_bytes,
)
from akoya_vllm_miner.runtime.probe import emit_probe
from akoya_vllm_miner.runtime.worker_runtime import WorkerJobSnapshot
from akoya_vllm_miner.native.host_signal import HOST_SIGNAL_HEADER_SIZE, extract_triggered_tile
from akoya_vllm_miner.native.libs import (
    NativeLibraryError,
    PearlCapiMoeUsefulOpDesc,
    PearlCapiMoeUsefulOpLaunch,
    PearlCapiMoeUsefulOpSignal,
    PearlCapiUsefulOpJobState,
    PearlCapiUsefulOpMemoryStats,
    load_default_gemm_capi,
)

from akoya_vllm_miner.vllm.config import config
from akoya_vllm_miner.vllm.dense.gemm_operators import generate_noise_factors

_MOE_CHALLENGE_CACHE: dict[
    tuple[int, int, str, str, int, str], tuple[bytes, torch.Tensor, torch.Tensor]
] = {}
_MOE_CHALLENGE_CACHE_LOCK = threading.Lock()
_MOE_NATIVE_OPS: dict[tuple[object, ...], "_NativeMoeUsefulOp"] = {}
_MOE_NATIVE_OPS_LOCK = threading.Lock()
_MOE_NATIVE_POLLER_STARTED = False
_MOE_NATIVE_POLLER_LOCK = threading.Lock()
_MOE_PENDING_LOCK = threading.Lock()
_MOE_PENDING_BY_LAUNCH: dict[tuple[int, int], "_MoeNativePending"] = {}
_MOE_NATIVE_SEQUENCE = 0
_MOE_NATIVE_SEQUENCE_LOCK = threading.Lock()
_MOE_B_PADDING_CACHE: dict[tuple[object, ...], tuple[torch.Tensor, torch.Tensor]] = {}
_MOE_B_PADDING_CACHE_LOCK = threading.Lock()
_MOE_REGISTRY_STATS_LOCK = threading.Lock()
_MOE_REGISTRY_STATS_STARTED_AT = time.monotonic()
_MOE_REGISTRY_LAST_COMPLETED_LAUNCHES = 0
_MOE_REGISTRY_LAST_HIT_SIGNALS = 0


def _bool_env(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _moe_snapshot_ring_size(signal_ring_size: int) -> int:
    signal_ring_size = max(0, int(signal_ring_size))
    raw = os.getenv("AKOYA_VLLM_MOE_SNAPSHOT_RING_SIZE")
    if raw is not None:
        try:
            requested = int(raw)
        except ValueError:
            requested = 128
    else:
        requested = _int_env("AKOYA_VLLM_MOE_SNAPSHOT_RING_DEFAULT", 128)
    return max(0, min(max(0, requested), signal_ring_size))


def _is_cuda_graph_capturing() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


def get_moe_b_padding_cache_stats() -> dict[str, int]:
    entries = 0
    bytes_total = 0
    with _MOE_B_PADDING_CACHE_LOCK:
        for b_stacked, b_scales in _MOE_B_PADDING_CACHE.values():
            entries += 1
            bytes_total += int(b_stacked.numel()) * int(b_stacked.element_size())
            bytes_total += int(b_scales.numel()) * int(b_scales.element_size())
    return {"entries": entries, "bytes": bytes_total}


def _ptr(tensor: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(int(tensor.data_ptr()))


def _stream_ptr(device: torch.device) -> ctypes.c_void_p:
    return ctypes.c_void_p(int(torch.cuda.current_stream(device).cuda_stream))


def _stream_key(device: torch.device) -> int:
    return int(torch.cuda.current_stream(device).cuda_stream)


def _capture_target_words(target_words: tuple[int, ...]) -> tuple[int, ...]:
    if _bool_env("AKOYA_VLLM_MOE_HARD_CAPTURE_TARGET", True):
        return (0, 0, 0, 0, 0, 0, 0, 0)
    return target_words


def _device_id(device: torch.device) -> int:
    if device.index is not None:
        return int(device.index)
    return int(torch.cuda.current_device())


def _output_dtype_code(dtype: torch.dtype) -> int:
    if dtype == torch.bfloat16:
        return 1
    if dtype == torch.float16:
        return 2
    if dtype == torch.float32:
        return 3
    raise TypeError(f"unsupported MoE useful output dtype: {dtype!r}")


def _next_sequence() -> int:
    global _MOE_NATIVE_SEQUENCE
    with _MOE_NATIVE_SEQUENCE_LOCK:
        _MOE_NATIVE_SEQUENCE += 1
        return _MOE_NATIVE_SEQUENCE


def _remember_moe_pending(
    handle_key: int,
    launch_sequence: int,
    pending: "_MoeNativePending",
) -> None:
    max_pending = max(
        64,
        _int_env("AKOYA_VLLM_MOE_PENDING_LAUNCHES", 8192),
    )
    key = (int(handle_key), int(launch_sequence))
    with _MOE_PENDING_LOCK:
        _MOE_PENDING_BY_LAUNCH[key] = pending
        overflow = len(_MOE_PENDING_BY_LAUNCH) - max_pending
        while overflow > 0:
            _MOE_PENDING_BY_LAUNCH.pop(next(iter(_MOE_PENDING_BY_LAUNCH)), None)
            overflow -= 1


def _forget_moe_pending(handle_key: int, launch_sequence: int) -> None:
    with _MOE_PENDING_LOCK:
        _MOE_PENDING_BY_LAUNCH.pop((int(handle_key), int(launch_sequence)), None)


def _refresh_moe_pending_job(handle_key: int, job: WorkerJobSnapshot, job_key: bytes) -> int:
    refreshed = 0
    with _MOE_PENDING_LOCK:
        for (pending_handle, _launch_sequence), pending in _MOE_PENDING_BY_LAUNCH.items():
            if int(pending_handle) != int(handle_key):
                continue
            pending.job = job
            pending.job_key = bytes(job_key)
            refreshed += 1
    return refreshed


def _pending_for_moe_signal(
    handle_key: int,
    signal: PearlCapiMoeUsefulOpSignal,
) -> tuple["_MoeNativePending | None", int]:
    launch_sequence = int(getattr(signal, "launch_sequence", 0) or 0)
    with _MOE_PENDING_LOCK:
        pending = _MOE_PENDING_BY_LAUNCH.get((int(handle_key), launch_sequence))
    return pending, launch_sequence


def _moe_graph_capacity_m(active_m: int) -> int:
    active = int(active_m)
    raw = os.getenv("AKOYA_VLLM_MOE_GRAPH_ARENA_M", "").strip()
    if raw:
        try:
            value = int(raw)
        except ValueError as exc:
            raise ValueError("AKOYA_VLLM_MOE_GRAPH_ARENA_M must be an integer") from exc
        if value < active:
            raise ValueError(
                "AKOYA_VLLM_MOE_GRAPH_ARENA_M is smaller than active MoE rows: "
                f"{value} < {active}"
            )
        return value

    # vLLM graph capture commonly records several nearby batch sizes.  Dense
    # useful GEMM avoids graph-pool blow-up by reusing stable arenas; use the
    # same idea for MoE and round row capacity to coarse buckets.
    capacity = 128
    while capacity < active and capacity < 2048:
        capacity *= 2
    if capacity >= active:
        return capacity
    return ((active + 511) // 512) * 512


def _get_moe_b_for_native(
    *,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    num_experts: int,
    n_per_expert: int,
    padded_n_per_expert: int,
    k: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    b_scales = w1_scale.reshape(int(num_experts), int(n_per_expert), -1)
    if b_scales.shape[-1] != 1:
        b_scales = b_scales[..., 0:1]
    if padded_n_per_expert == int(n_per_expert):
        b_stacked = w1.reshape(int(num_experts) * int(n_per_expert), int(k))
        if not b_stacked.is_contiguous():
            if _is_cuda_graph_capturing():
                emit_probe("moe_useful_op_skip", reason="b_not_contiguous_capture")
                return None
            b_stacked = b_stacked.contiguous()
        if not b_scales.is_contiguous():
            if _is_cuda_graph_capturing():
                emit_probe("moe_useful_op_skip", reason="b_scales_not_contiguous_capture")
                return None
            b_scales = b_scales.contiguous()
        return b_stacked, b_scales

    key = (
        int(w1.data_ptr()),
        int(w1_scale.data_ptr()),
        str(w1.device),
        str(w1.dtype),
        str(w1_scale.dtype),
        int(num_experts),
        int(n_per_expert),
        int(padded_n_per_expert),
        int(k),
    )
    with _MOE_B_PADDING_CACHE_LOCK:
        cached = _MOE_B_PADDING_CACHE.get(key)
    if cached is not None:
        return cached
    if _is_cuda_graph_capturing():
        emit_probe(
            "moe_useful_op_skip",
            reason="n_padding_capture_miss",
            n_per_expert=int(n_per_expert),
            padded_n_per_expert=int(padded_n_per_expert),
        )
        return None

    b_padded = torch.zeros(
        (int(num_experts), int(padded_n_per_expert), int(k)),
        dtype=w1.dtype,
        device=w1.device,
    )
    b_padded[:, : int(n_per_expert), :] = w1.reshape(
        int(num_experts),
        int(n_per_expert),
        int(k),
    )
    b_scales_padded = torch.ones(
        (int(num_experts), int(padded_n_per_expert), 1),
        dtype=b_scales.dtype,
        device=b_scales.device,
    )
    b_scales_padded[:, : int(n_per_expert), :] = b_scales
    cached = (
        b_padded.reshape(int(num_experts) * int(padded_n_per_expert), int(k)).contiguous(),
        b_scales_padded.contiguous(),
    )
    with _MOE_B_PADDING_CACHE_LOCK:
        _MOE_B_PADDING_CACHE[key] = cached
    emit_probe(
        "moe_useful_op_b_padded",
        n_per_expert=int(n_per_expert),
        padded_n_per_expert=int(padded_n_per_expert),
        experts=int(num_experts),
        k=int(k),
    )
    return cached


@dataclass(slots=True)
class MoERoutingLayout:
    token_indices: torch.Tensor
    slot_indices: torch.Tensor
    routing_offsets: torch.Tensor
    routing_offsets_host: list[int]
    num_experts: int
    top_k: int

    @classmethod
    def from_topk_ids(
        cls,
        topk_ids: torch.Tensor,
        num_experts: int,
    ) -> "MoERoutingLayout":
        num_routed_slots = int(topk_ids.numel())
        routing_data = torch.empty(num_routed_slots, dtype=torch.int32, device=topk_ids.device)
        slot_indices = torch.empty(num_routed_slots, dtype=torch.int32, device=topk_ids.device)
        routing_offsets = torch.empty(int(num_experts), dtype=torch.int32, device=topk_ids.device)
        scratchpad = torch.empty(
            get_build_routing_data_scratchpad_bytes(num_routed_slots),
            dtype=torch.uint8,
            device=topk_ids.device,
        )
        build_routing_data(
            topk_ids.to(torch.int32).contiguous(),
            routing_data,
            slot_indices,
            routing_offsets,
            scratchpad,
            int(num_experts),
        )
        return cls(
            token_indices=routing_data,
            slot_indices=slot_indices,
            routing_offsets=routing_offsets,
            routing_offsets_host=[int(value) for value in routing_offsets.detach().cpu().tolist()],
            num_experts=int(num_experts),
            top_k=int(topk_ids.shape[1]),
        )

    def expert_slice(self, expert_idx: int) -> tuple[int, int]:
        start = 0 if expert_idx == 0 else self.routing_offsets_host[expert_idx - 1]
        end = self.routing_offsets_host[expert_idx]
        return start, end - start


@dataclass(slots=True)
class MoENoiseContext:
    commitment_hash_A: torch.Tensor
    commitment_hash_B: torch.Tensor
    routing_data: torch.Tensor
    routing_layout: MoERoutingLayout
    routing_hash: bytes
    job_key: bytes
    pow_target: torch.Tensor
    pow_key: torch.Tensor
    row_indices: tuple[int, ...]
    col_indices: tuple[int, ...]
    noise_rank: int
    config_bytes: bytes
    hash_a: bytes
    hash_b: bytes


def prepend_challenge_rows_for_moe(
    *,
    A_q: torch.Tensor,
    A_scales: torch.Tensor,
    topk_ids: torch.Tensor,
    pool_seed: bytes,
    audit_k: int,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    challenge_rows = max(1, int(audit_k or 1))
    top_k = int(topk_ids.shape[1])
    key = _moe_challenge_cache_key(A_q, topk_ids, challenge_rows)
    challenge, challenge_ids = _get_or_update_moe_challenge_cache(
        key=key,
        pool_seed=bytes(pool_seed),
        k=int(A_q.shape[1]),
        challenge_rows=challenge_rows,
        top_k=top_k,
        num_experts=int(num_experts),
        device=A_q.device,
        dtype=A_q.dtype,
        topk_device=topk_ids.device,
        topk_dtype=topk_ids.dtype,
    )
    challenge_scales = torch.ones((challenge_rows, 1), device=A_scales.device, dtype=A_scales.dtype)
    return (
        torch.cat((challenge, A_q), dim=0).contiguous(),
        torch.cat((challenge_scales, A_scales.reshape(-1, 1)), dim=0).contiguous(),
        torch.cat((challenge_ids, topk_ids), dim=0).contiguous(),
        challenge_rows,
    )


def _moe_challenge_cache_key(
    A_q: torch.Tensor,
    topk_ids: torch.Tensor,
    challenge_rows: int,
) -> tuple[int, int, str, str, int, str]:
    return (
        int(A_q.shape[1]),
        int(challenge_rows),
        str(A_q.device),
        str(A_q.dtype),
        int(topk_ids.shape[1]),
        str(topk_ids.dtype),
    )


def _build_moe_challenge_tensors(
    *,
    pool_seed: bytes,
    k: int,
    challenge_rows: int,
    top_k: int,
    num_experts: int,
    device: torch.device,
    dtype: torch.dtype,
    topk_device: torch.device,
    topk_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    challenge_np = generate_a_challenge_rows(pool_seed, int(k), rows=int(challenge_rows))
    challenge = torch.from_numpy(challenge_np).to(device=device, dtype=dtype)
    challenge_ids = (
        torch.arange(int(top_k), device=topk_device, dtype=topk_dtype)
        .reshape(1, int(top_k))
        .repeat(int(challenge_rows), 1)
        % int(num_experts)
    )
    return challenge, challenge_ids


def _get_or_update_moe_challenge_cache(
    *,
    key: tuple[int, int, str, str, int, str],
    pool_seed: bytes,
    k: int,
    challenge_rows: int,
    top_k: int,
    num_experts: int,
    device: torch.device,
    dtype: torch.dtype,
    topk_device: torch.device,
    topk_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    pool_seed = bytes(pool_seed)
    with _MOE_CHALLENGE_CACHE_LOCK:
        cached = _MOE_CHALLENGE_CACHE.get(key)

    if cached is None:
        if _is_cuda_graph_capturing():
            raise RuntimeError("MoE challenge cache miss during CUDA graph capture")
        challenge, challenge_ids = _build_moe_challenge_tensors(
            pool_seed=pool_seed,
            k=int(k),
            challenge_rows=int(challenge_rows),
            top_k=int(top_k),
            num_experts=int(num_experts),
            device=device,
            dtype=dtype,
            topk_device=topk_device,
            topk_dtype=topk_dtype,
        )
        with _MOE_CHALLENGE_CACHE_LOCK:
            _MOE_CHALLENGE_CACHE[key] = (pool_seed, challenge, challenge_ids)
        return challenge, challenge_ids

    cached_seed, challenge, challenge_ids = cached
    if cached_seed == pool_seed:
        return challenge, challenge_ids
    if _is_cuda_graph_capturing():
        emit_probe("moe_challenge_seed_stale_during_capture")
        return challenge, challenge_ids

    updated_challenge, updated_ids = _build_moe_challenge_tensors(
        pool_seed=pool_seed,
        k=int(k),
        challenge_rows=int(challenge_rows),
        top_k=int(top_k),
        num_experts=int(num_experts),
        device=device,
        dtype=dtype,
        topk_device=topk_device,
        topk_dtype=topk_dtype,
    )
    challenge.copy_(updated_challenge, non_blocking=True)
    challenge_ids.copy_(updated_ids, non_blocking=True)
    with _MOE_CHALLENGE_CACHE_LOCK:
        _MOE_CHALLENGE_CACHE[key] = (pool_seed, challenge, challenge_ids)
    emit_probe("moe_challenge_seed_updated")
    return challenge, challenge_ids


def get_challenge_rows_for_moe(
    *,
    A_q: torch.Tensor,
    topk_ids: torch.Tensor,
    pool_seed: bytes,
    audit_k: int,
    num_experts: int,
) -> tuple[torch.Tensor, int]:
    challenge_rows = max(1, int(audit_k or 1))
    top_k = int(topk_ids.shape[1])
    key = _moe_challenge_cache_key(A_q, topk_ids, challenge_rows)
    challenge, _ = _get_or_update_moe_challenge_cache(
        key=key,
        pool_seed=bytes(pool_seed),
        k=int(A_q.shape[1]),
        challenge_rows=challenge_rows,
        top_k=top_k,
        num_experts=int(num_experts),
        device=A_q.device,
        dtype=A_q.dtype,
        topk_device=topk_ids.device,
        topk_dtype=topk_ids.dtype,
    )
    return challenge, challenge_rows


@dataclass(slots=True)
class _MoeNativePending:
    runtime: Any
    job: WorkerJobSnapshot
    A_q: torch.Tensor
    B_stacked: torch.Tensor
    topk_ids: torch.Tensor
    num_experts: int
    n_per_expert: int
    actual_n_per_expert: int
    top_k: int
    challenge_rows: int
    active_m: int
    job_key: bytes
    layer_id: str
    shape: str


def _topk_id_dtype_code(topk_ids: torch.Tensor) -> int:
    if topk_ids.dtype == torch.int32:
        return 1
    if topk_ids.dtype == torch.int64:
        return 2
    raise TypeError(f"unsupported MoE topk_ids dtype for native useful op: {topk_ids.dtype!r}")


def _build_committed_moe_a_cpu(
    *,
    A_q: torch.Tensor,
    pool_seed: bytes,
    challenge_rows: int,
    active_m: int,
    k: int,
) -> np.ndarray:
    useful_rows = int(A_q.shape[0])
    challenge = generate_a_challenge_rows(pool_seed, int(k), rows=int(challenge_rows))
    out = np.zeros((int(active_m), int(k)), dtype=np.int8)
    out[: int(challenge_rows), :] = challenge
    out[int(challenge_rows) : int(challenge_rows) + useful_rows, :] = (
        A_q.detach().cpu().numpy().astype(np.int8, copy=False)
    )
    return out


def _build_committed_moe_topk_cpu(
    *,
    topk_ids: torch.Tensor,
    challenge_rows: int,
    active_m: int,
    top_k: int,
    num_experts: int,
) -> np.ndarray:
    useful_rows = int(topk_ids.shape[0])
    out = np.zeros((int(active_m), int(top_k)), dtype=np.int32)
    fixed = np.asarray(
        [slot % int(num_experts) for slot in range(int(top_k))],
        dtype=np.int32,
    )
    if challenge_rows:
        out[: int(challenge_rows), :] = fixed
    out[int(challenge_rows) : int(challenge_rows) + useful_rows, :] = (
        topk_ids.detach().cpu().numpy().astype(np.int32, copy=False)
    )
    tail_start = int(challenge_rows) + useful_rows
    if tail_start < int(active_m):
        out[tail_start:, :] = fixed
    return out


class _NativeMoeUsefulOp:
    def __init__(
        self,
        *,
        max_m: int,
        n_per_expert: int,
        k: int,
        r: int,
        num_experts: int,
        top_k: int,
        device: torch.device,
        stream_key: int,
    ) -> None:
        info, lib = load_default_gemm_capi()
        if not info.has_moe_useful_op:
            raise NativeLibraryError(f"{info.path} does not expose MoE useful-op symbols")
        self.lib = lib
        self.device = device
        self.max_m = int(max_m)
        self.n_per_expert = int(n_per_expert)
        self.k = int(k)
        self.r = int(r)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.stream_key = int(stream_key)
        self.handle = ctypes.c_void_p()
        self.job_key: bytes | None = None
        self.target_words: tuple[int, ...] | None = None
        self.pool_seed: bytes | None = None
        self.config_bytes: bytes | None = None
        self.audit_k: int | None = None
        self._challenge_A_tensor: torch.Tensor | None = None
        self._challenge_A_key: tuple[bytes, int, int, str] | None = None
        self._b_leaf_cvs_cache: dict[bytes, bytes] = {}
        self._b_leaf_cvs_lock = threading.Lock()
        signal_ring_size = _int_env("AKOYA_VLLM_MOE_SIGNAL_RING_SIZE", 4096)
        snapshot_ring_size = _moe_snapshot_ring_size(signal_ring_size)
        os.environ.setdefault(
            "AKOYA_VLLM_MOE_SNAPSHOT_RING_SIZE",
            str(snapshot_ring_size),
        )
        desc = PearlCapiMoeUsefulOpDesc(
            struct_size=ctypes.sizeof(PearlCapiMoeUsefulOpDesc),
            max_m=int(max_m),
            n_per_expert=int(n_per_expert),
            k=int(k),
            r=int(r),
            num_experts=int(num_experts),
            top_k=int(top_k),
            bM=128,
            bN=256,
            bK=128,
            cM=1,
            cN=1,
            device_id=_device_id(device),
            signal_ring_size=signal_ring_size,
            th_threads=128,
            th_stages=2,
            th_leaves=512,
            flags=0,
        )
        rc = self.lib.pearl_capi_moe_useful_op_create(
            ctypes.byref(desc),
            ctypes.byref(self.handle),
            _stream_ptr(device),
        )
        if rc != 0 or not self.handle.value:
            raise RuntimeError(f"pearl_capi_moe_useful_op_create failed rc={rc}")
        emit_probe(
            "moe_useful_op_created",
            library=str(info.path),
            max_m=int(max_m),
            n_per_expert=int(n_per_expert),
            k=int(k),
            r=int(r),
            experts=int(num_experts),
            top_k=int(top_k),
            stream_key=int(stream_key),
            signal_ring_size=int(signal_ring_size),
            snapshot_ring_size=int(snapshot_ring_size),
        )

    @property
    def handle_key(self) -> int:
        return int(self.handle.value or 0)

    def update_job(
        self,
        *,
        job_key: bytes,
        target_words: tuple[int, ...],
        pool_seed: bytes,
        config_bytes: bytes,
        audit_k: int,
    ) -> None:
        if (
            self.job_key == job_key
            and self.target_words == target_words
            and self.pool_seed == pool_seed
            and self.config_bytes == config_bytes
            and self.audit_k == int(audit_k)
        ):
            return
        if _is_cuda_graph_capturing():
            raise RuntimeError("MoE useful-op job update requested during CUDA graph capture")
        challenge_rows = max(1, int(audit_k or 1))
        if challenge_rows > int(self.max_m):
            raise ValueError(
                f"MoE useful-op challenge rows {challenge_rows} exceed arena max_m={self.max_m}"
            )
        challenge_key = (bytes(pool_seed), int(challenge_rows), int(self.k), str(self.device))
        if challenge_key != self._challenge_A_key:
            challenge_np = np.ascontiguousarray(
                generate_a_challenge_rows(pool_seed, int(self.k), rows=challenge_rows)
            )
            self._challenge_A_tensor = torch.from_numpy(challenge_np).to(
                device=self.device,
                dtype=torch.int8,
                non_blocking=True,
            ).contiguous()
            self._challenge_A_key = challenge_key
        if self._challenge_A_tensor is None:
            raise RuntimeError("MoE useful-op challenge rows were not initialized")
        self._job_key_buffer = ctypes.create_string_buffer(job_key, len(job_key))
        self._pool_seed_buffer = ctypes.create_string_buffer(pool_seed, len(pool_seed))
        self._config_buffer = ctypes.create_string_buffer(config_bytes, len(config_bytes))
        self._target_buffer = (ctypes.c_uint32 * 8)(
            *[int(word) & 0xFFFFFFFF for word in target_words]
        )
        state = PearlCapiUsefulOpJobState(
            struct_size=ctypes.sizeof(PearlCapiUsefulOpJobState),
            job_key=ctypes.cast(self._job_key_buffer, ctypes.c_void_p),
            target_words=ctypes.cast(self._target_buffer, ctypes.c_void_p),
            pool_seed=ctypes.cast(self._pool_seed_buffer, ctypes.c_void_p),
            config_bytes=ctypes.cast(self._config_buffer, ctypes.c_void_p),
            config_size=len(config_bytes),
            audit_k=int(audit_k),
            challenge_A=_ptr(self._challenge_A_tensor),
            challenge_rows=int(challenge_rows),
            flags=0,
        )
        rc = self.lib.pearl_capi_moe_useful_op_update_job(
            self.handle,
            ctypes.byref(state),
            _stream_ptr(self.device),
        )
        if rc != 0:
            raise RuntimeError(f"pearl_capi_moe_useful_op_update_job failed rc={rc}")
        self.job_key = bytes(job_key)
        self.target_words = tuple(int(word) & 0xFFFFFFFF for word in target_words)
        self.pool_seed = bytes(pool_seed)
        self.config_bytes = bytes(config_bytes)
        self.audit_k = int(audit_k)

    def launch(
        self,
        *,
        A_q: torch.Tensor,
        topk_ids: torch.Tensor,
        challenge_A: torch.Tensor,
        B_stacked: torch.Tensor,
        A_scales: torch.Tensor,
        B_scales: torch.Tensor,
        C: torch.Tensor,
        active_m: int,
        output_m: int,
        output_n: int,
        output_row_offset: int,
        sequence: int | None = None,
    ) -> int:
        launch_sequence = _next_sequence() if sequence is None else int(sequence)
        launch = PearlCapiMoeUsefulOpLaunch(
            struct_size=ctypes.sizeof(PearlCapiMoeUsefulOpLaunch),
            sequence=launch_sequence,
            A=_ptr(A_q),
            topk_ids=_ptr(topk_ids),
            challenge_A=_ptr(challenge_A),
            B=_ptr(B_stacked),
            A_scales=_ptr(A_scales),
            B_scales=_ptr(B_scales),
            C=_ptr(C),
            active_m=int(active_m),
            output_m=int(output_m),
            output_n=int(output_n),
            output_row_offset=int(output_row_offset),
            output_dtype=_output_dtype_code(C.dtype),
            topk_id_dtype=_topk_id_dtype_code(topk_ids),
            flags=0,
        )
        rc = self.lib.pearl_capi_moe_useful_op_launch(
            self.handle,
            ctypes.byref(launch),
            _stream_ptr(self.device),
        )
        if rc != 0:
            raise RuntimeError(f"pearl_capi_moe_useful_op_launch failed rc={rc}")
        return int(launch.sequence)

    def poll(self, max_signals: int = 8) -> list[PearlCapiMoeUsefulOpSignal]:
        signals = (PearlCapiMoeUsefulOpSignal * int(max_signals))()
        out_count = ctypes.c_int32()
        rc = self.lib.pearl_capi_moe_useful_op_poll(
            self.handle,
            signals,
            int(max_signals),
            ctypes.byref(out_count),
        )
        if rc != 0:
            emit_probe("moe_useful_op_poll_error", rc=int(rc), handle=self.handle_key)
            return []
        return [signals[i] for i in range(int(out_count.value))]

    def copy_snapshot(
        self,
        signal: PearlCapiMoeUsefulOpSignal,
    ) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]] | None:
        copy_by_slot_fn = getattr(
            self.lib,
            "pearl_capi_moe_useful_op_copy_snapshot_by_slot",
            None,
        )
        copy_fn = getattr(self.lib, "pearl_capi_moe_useful_op_copy_snapshot", None)
        if copy_by_slot_fn is None and copy_fn is None:
            return None
        snapshot_slot = int(getattr(signal, "snapshot_slot", -1))
        active_m = int(getattr(signal, "active_m", 0) or 0)
        native_sequence = int(getattr(signal, "sequence", 0) or 0)
        launch_sequence = int(getattr(signal, "launch_sequence", 0) or 0)
        snapshot_sequence = native_sequence
        if active_m <= 0 or active_m > self.max_m or snapshot_sequence <= 0:
            return None
        a = np.empty((active_m, self.k), dtype=np.int8)
        routing = np.empty((active_m * self.top_k,), dtype=np.int32)
        offsets = np.empty((self.num_experts,), dtype=np.int32)
        if copy_by_slot_fn is not None and snapshot_slot >= 0:
            rc = copy_by_slot_fn(
                self.handle,
                ctypes.c_uint64(snapshot_sequence),
                ctypes.c_int32(snapshot_slot),
                ctypes.c_void_p(int(a.ctypes.data)),
                ctypes.c_uint64(int(a.nbytes)),
                ctypes.c_void_p(int(routing.ctypes.data)),
                ctypes.c_uint64(int(routing.nbytes)),
                ctypes.c_void_p(int(offsets.ctypes.data)),
                ctypes.c_uint64(int(offsets.nbytes)),
            )
        elif copy_fn is not None:
            rc = copy_fn(
                self.handle,
                ctypes.c_uint64(snapshot_sequence),
                ctypes.c_void_p(int(a.ctypes.data)),
                ctypes.c_uint64(int(a.nbytes)),
                ctypes.c_void_p(int(routing.ctypes.data)),
                ctypes.c_uint64(int(routing.nbytes)),
                ctypes.c_void_p(int(offsets.ctypes.data)),
                ctypes.c_uint64(int(offsets.nbytes)),
            )
        else:
            return None
        if rc != 0:
            emit_probe(
                "moe_useful_op_snapshot_copy_failed",
                rc=int(rc),
                native_sequence=native_sequence,
                launch_sequence=launch_sequence,
                snapshot_slot=snapshot_slot,
                native_handle=self.handle_key,
            )
            return None
        return (
            a,
            routing.astype(np.uint32, copy=False),
            tuple(int(v) for v in offsets.tolist()),
        )

    def copy_b_leaf_cvs(
        self,
        expected_hash_b: bytes | None = None,
        signal: PearlCapiMoeUsefulOpSignal | None = None,
    ) -> bytes | None:
        if expected_hash_b is not None and len(expected_hash_b) == 32:
            with self._b_leaf_cvs_lock:
                cached = self._b_leaf_cvs_cache.get(expected_hash_b)
            if cached is not None:
                return cached
        total_rows = int(self.num_experts) * int(self.n_per_expert)
        byte_count = _leaf_cvs_byte_count(total_rows, self.k)
        out = np.empty((byte_count,), dtype=np.uint8)
        native_sequence = int(getattr(signal, "sequence", 0) or 0) if signal is not None else 0
        launch_sequence = (
            int(getattr(signal, "launch_sequence", 0) or 0) if signal is not None else 0
        )
        snapshot_sequence = native_sequence
        snapshot_slot = (
            int(getattr(signal, "snapshot_slot", -1)) if signal is not None else -1
        )
        snapshot_by_slot_fn = getattr(
            self.lib,
            "pearl_capi_moe_useful_op_copy_b_leaf_cvs_snapshot_by_slot",
            None,
        )
        snapshot_fn = getattr(
            self.lib,
            "pearl_capi_moe_useful_op_copy_b_leaf_cvs_snapshot",
            None,
        )
        copy_fn = getattr(self.lib, "pearl_capi_moe_useful_op_copy_b_leaf_cvs", None)
        used_snapshot = False
        if snapshot_by_slot_fn is not None and snapshot_sequence > 0 and snapshot_slot >= 0:
            rc = snapshot_by_slot_fn(
                self.handle,
                ctypes.c_uint64(snapshot_sequence),
                ctypes.c_int32(snapshot_slot),
                ctypes.c_void_p(int(out.ctypes.data)),
                ctypes.c_uint64(int(out.nbytes)),
            )
            used_snapshot = rc == 0
            if rc != 0:
                emit_probe(
                    "moe_useful_op_b_leaf_cvs_snapshot_copy_failed",
                    rc=int(rc),
                    native_sequence=native_sequence,
                    launch_sequence=launch_sequence,
                    snapshot_slot=snapshot_slot,
                    native_handle=self.handle_key,
                    bytes=int(byte_count),
                )
                return None
        elif snapshot_fn is not None and snapshot_sequence > 0:
            rc = snapshot_fn(
                self.handle,
                ctypes.c_uint64(snapshot_sequence),
                ctypes.c_void_p(int(out.ctypes.data)),
                ctypes.c_uint64(int(out.nbytes)),
            )
            used_snapshot = rc == 0
            if rc != 0:
                emit_probe(
                    "moe_useful_op_b_leaf_cvs_snapshot_copy_failed",
                    rc=int(rc),
                    native_sequence=native_sequence,
                    launch_sequence=launch_sequence,
                    snapshot_slot=snapshot_slot,
                    native_handle=self.handle_key,
                    bytes=int(byte_count),
                )
                return None
        elif copy_fn is not None:
            rc = copy_fn(
                self.handle,
                ctypes.c_void_p(int(out.ctypes.data)),
                ctypes.c_uint64(int(out.nbytes)),
            )
        else:
            return None
        if rc != 0:
            emit_probe(
                "moe_useful_op_b_leaf_cvs_copy_failed",
                rc=int(rc),
                native_handle=self.handle_key,
                native_sequence=native_sequence,
                launch_sequence=launch_sequence,
                bytes=int(byte_count),
            )
            return None
        data = out.tobytes()
        if expected_hash_b is not None and len(expected_hash_b) == 32:
            with self._b_leaf_cvs_lock:
                self._b_leaf_cvs_cache[expected_hash_b] = data
                if len(self._b_leaf_cvs_cache) > 4:
                    first_key = next(iter(self._b_leaf_cvs_cache))
                    self._b_leaf_cvs_cache.pop(first_key, None)
        if used_snapshot:
            emit_probe(
                "moe_useful_op_b_leaf_cvs_snapshot_used",
                native_sequence=native_sequence,
                launch_sequence=launch_sequence,
                native_handle=self.handle_key,
                bytes=int(byte_count),
            )
        return data

    def copy_a_leaf_cvs(self, signal: PearlCapiMoeUsefulOpSignal) -> bytes | None:
        copy_by_slot_fn = getattr(
            self.lib,
            "pearl_capi_moe_useful_op_copy_a_leaf_cvs_by_slot",
            None,
        )
        copy_fn = getattr(self.lib, "pearl_capi_moe_useful_op_copy_a_leaf_cvs", None)
        if copy_by_slot_fn is None and copy_fn is None:
            return None
        active_m = int(getattr(signal, "active_m", 0) or 0)
        native_sequence = int(getattr(signal, "sequence", 0) or 0)
        launch_sequence = int(getattr(signal, "launch_sequence", 0) or 0)
        snapshot_sequence = native_sequence
        snapshot_slot = int(getattr(signal, "snapshot_slot", -1))
        if active_m <= 0 or active_m > self.max_m or snapshot_sequence <= 0:
            return None
        byte_count = _leaf_cvs_byte_count(active_m, self.k)
        out = np.empty((byte_count,), dtype=np.uint8)
        if copy_by_slot_fn is not None and snapshot_slot >= 0:
            rc = copy_by_slot_fn(
                self.handle,
                ctypes.c_uint64(snapshot_sequence),
                ctypes.c_int32(snapshot_slot),
                ctypes.c_void_p(int(out.ctypes.data)),
                ctypes.c_uint64(int(out.nbytes)),
            )
        elif copy_fn is not None:
            rc = copy_fn(
                self.handle,
                ctypes.c_uint64(snapshot_sequence),
                ctypes.c_void_p(int(out.ctypes.data)),
                ctypes.c_uint64(int(out.nbytes)),
            )
        else:
            return None
        if rc != 0:
            emit_probe(
                "moe_useful_op_a_leaf_cvs_copy_failed",
                rc=int(rc),
                native_sequence=native_sequence,
                launch_sequence=launch_sequence,
                snapshot_slot=snapshot_slot,
                native_handle=self.handle_key,
                bytes=int(byte_count),
            )
            return None
        return out.tobytes()

    def memory_stats(self) -> dict[str, int]:
        stats = PearlCapiUsefulOpMemoryStats(
            struct_size=ctypes.sizeof(PearlCapiUsefulOpMemoryStats)
        )
        rc = self.lib.pearl_capi_moe_useful_op_memory_stats(self.handle, ctypes.byref(stats))
        if rc != 0:
            return {}
        return {
            "total_device_bytes": int(stats.total_device_bytes),
            "explicit_device_bytes": int(stats.explicit_device_bytes),
            "workspace_bytes": int(stats.workspace_bytes),
            "job_state_bytes": int(stats.job_state_bytes),
            "signal_device_bytes": int(stats.signal_device_bytes),
            "signal_host_bytes": int(stats.signal_host_bytes),
            "noise_factor_bytes": int(stats.noise_factor_bytes),
            "noised_matrix_bytes": int(stats.noised_matrix_bytes),
            "hash_bytes": int(stats.hash_bytes),
            "leaf_cv_bytes": int(stats.leaf_cv_bytes),
            "roots_bytes": int(stats.roots_bytes),
            "accumulator_bytes": int(stats.accumulator_bytes),
            "b_cache_bytes": int(stats.b_cache_bytes),
            "completed_launches": int(stats.completed_launches),
            "hit_signals": int(stats.hit_signals),
            "no_hit_signals": int(stats.no_hit_signals),
            "overwritten_signals": int(stats.overwritten_signals),
        }

    def destroy(self) -> None:
        if not hasattr(self, "handle"):
            return
        handle = self.handle
        if not handle.value:
            return
        self.handle = ctypes.c_void_p()
        try:
            self.lib.pearl_capi_moe_useful_op_destroy(handle, _stream_ptr(self.device))
        except Exception:
            pass

    def __del__(self) -> None:
        self.destroy()


def _native_op_key(
    *,
    device: torch.device,
    stream_key: int,
    max_m: int,
    n_per_expert: int,
    k: int,
    r: int,
    num_experts: int,
    top_k: int,
) -> tuple[object, ...]:
    return (
        str(device),
        int(stream_key),
        int(max_m),
        int(n_per_expert),
        int(k),
        int(r),
        int(num_experts),
        int(top_k),
    )


def _native_moe_op_covers(
    op: "_NativeMoeUsefulOp",
    *,
    device: torch.device,
    stream_key: int,
    max_m: int,
    n_per_expert: int,
    k: int,
    r: int,
    num_experts: int,
    top_k: int,
    allow_stream_mismatch: bool = False,
) -> bool:
    return (
        str(op.device) == str(device)
        and (allow_stream_mismatch or int(op.stream_key) == int(stream_key))
        and int(op.max_m) >= int(max_m)
        and int(op.n_per_expert) == int(n_per_expert)
        and int(op.k) == int(k)
        and int(op.r) == int(r)
        and int(op.num_experts) == int(num_experts)
        and int(op.top_k) == int(top_k)
    )


def _native_op_by_handle(native_handle: int) -> _NativeMoeUsefulOp | None:
    with _MOE_NATIVE_OPS_LOCK:
        for op in _MOE_NATIVE_OPS.values():
            if op.handle_key == int(native_handle):
                return op
    return None


def _get_native_moe_op(
    *,
    device: torch.device,
    stream_key: int,
    max_m: int,
    n_per_expert: int,
    k: int,
    r: int,
    num_experts: int,
    top_k: int,
) -> _NativeMoeUsefulOp | None:
    key = _native_op_key(
        device=device,
        stream_key=stream_key,
        max_m=max_m,
        n_per_expert=n_per_expert,
        k=k,
        r=r,
        num_experts=num_experts,
        top_k=top_k,
    )
    with _MOE_NATIVE_OPS_LOCK:
        op = _MOE_NATIVE_OPS.get(key)
        graph_capture = _is_cuda_graph_capturing()
        reuse_covering = graph_capture or _bool_env("AKOYA_VLLM_MOE_REUSE_COVERING_OP", False)
        if op is None and reuse_covering:
            covering = [
                candidate
                for candidate in _MOE_NATIVE_OPS.values()
                if _native_moe_op_covers(
                    candidate,
                    device=device,
                    stream_key=stream_key,
                    max_m=max_m,
                    n_per_expert=n_per_expert,
                    k=k,
                    r=r,
                    num_experts=num_experts,
                    top_k=top_k,
                    allow_stream_mismatch=graph_capture,
                )
            ]
            if covering:
                op = min(covering, key=lambda candidate: int(candidate.max_m))
    if op is not None:
        return op
    if _is_cuda_graph_capturing():
        emit_probe(
            "moe_useful_op_graph_handle_missing",
            stream_key=int(stream_key),
            max_m=int(max_m),
            n_per_expert=int(n_per_expert),
            k=int(k),
            experts=int(num_experts),
            top_k=int(top_k),
        )
        return None
    op = _NativeMoeUsefulOp(
        max_m=max_m,
        n_per_expert=n_per_expert,
        k=k,
        r=r,
        num_experts=num_experts,
        top_k=top_k,
        device=device,
        stream_key=stream_key,
    )
    with _MOE_NATIVE_OPS_LOCK:
        _MOE_NATIVE_OPS[key] = op
    _ensure_native_moe_poller()
    return op


def refresh_native_moe_useful_jobs(job: WorkerJobSnapshot | None) -> None:
    if job is None or _is_cuda_graph_capturing():
        return
    with _MOE_NATIVE_OPS_LOCK:
        ops = list(_MOE_NATIVE_OPS.values())
    for op in ops:
        try:
            row_indices, col_indices = choose_useful_tile_indices(
                a_rows_with_challenge=int(op.max_m),
                n=int(op.n_per_expert),
                k=int(op.k),
                r=int(op.r),
            )
            mining_config = config_from_indices(
                common_dim=int(op.k),
                rank=int(op.r),
                row_indices=row_indices,
                col_indices=col_indices,
                moe=MoEConfiguration(experts=int(op.num_experts), top_k=int(op.top_k)),
            )
            config_bytes = mining_config.to_bytes()
            job_key = blake3_digest(job.sigma + config_bytes)
            target_words = tuple(
                int(word) & 0xFFFFFFFF
                for word in target_to_u32_words(
                    adjusted_difficulty_bound(job.target_nbits, mining_config)
                )
            )
            op.update_job(
                job_key=job_key,
                target_words=target_words,
                pool_seed=job.pool_seed,
                config_bytes=config_bytes,
                audit_k=max(1, int(job.audit_k or 1)),
            )
            _refresh_moe_pending_job(op.handle_key, job, job_key)
        except Exception as exc:
            emit_probe(
                "moe_useful_op_job_refresh_failed",
                error=str(exc),
                max_m=int(op.max_m),
                n_per_expert=int(op.n_per_expert),
                k=int(op.k),
            )


def get_moe_useful_op_registry_stats() -> dict[str, Any]:
    with _MOE_NATIVE_OPS_LOCK:
        ops = list(_MOE_NATIVE_OPS.values())

    shapes: dict[str, dict[str, int]] = {}
    native_reported_device_bytes = 0
    estimated_explicit_device_bytes = 0
    completed_launches = 0
    hit_signals = 0
    no_hit_signals = 0
    overwritten_signals = 0

    for op in ops:
        stats = op.memory_stats()
        native_total = int(stats.get("total_device_bytes", 0) or 0)
        explicit = int(stats.get("explicit_device_bytes", 0) or 0)
        native_reported_device_bytes += native_total
        estimated_explicit_device_bytes += explicit
        completed_launches += int(stats.get("completed_launches", 0) or 0)
        hit_signals += int(stats.get("hit_signals", 0) or 0)
        no_hit_signals += int(stats.get("no_hit_signals", 0) or 0)
        overwritten_signals += int(stats.get("overwritten_signals", 0) or 0)

        shape_key = (
            f"moe:{op.max_m}x{op.n_per_expert}x{op.k}r{op.r}"
            f"e{op.num_experts}top{op.top_k}"
        )
        row = shapes.setdefault(
            shape_key,
            {
                "count": 0,
                "native_reported_device_bytes": 0,
                "estimated_explicit_device_bytes": 0,
                "workspace_bytes": 0,
                "job_state_bytes": 0,
                "signal_device_bytes": 0,
                "signal_host_bytes": 0,
                "noise_factor_bytes": 0,
                "noised_matrix_bytes": 0,
                "hash_bytes": 0,
                "leaf_cv_bytes": 0,
                "roots_bytes": 0,
                "accumulator_bytes": 0,
                "b_cache_bytes": 0,
                "completed_launches": 0,
                "hit_signals": 0,
                "no_hit_signals": 0,
                "overwritten_signals": 0,
            },
        )
        row["count"] += 1
        row["native_reported_device_bytes"] += native_total
        row["estimated_explicit_device_bytes"] += explicit
        for field in (
            "workspace_bytes",
            "job_state_bytes",
            "signal_device_bytes",
            "signal_host_bytes",
            "noise_factor_bytes",
            "noised_matrix_bytes",
            "hash_bytes",
            "leaf_cv_bytes",
            "roots_bytes",
            "accumulator_bytes",
            "b_cache_bytes",
            "completed_launches",
            "hit_signals",
            "no_hit_signals",
            "overwritten_signals",
        ):
            row[field] += int(stats.get(field, 0) or 0)

    b_padding = get_moe_b_padding_cache_stats()
    return {
        "slot_count": len(ops),
        "shape_count": len(shapes),
        "estimated_explicit_device_bytes": estimated_explicit_device_bytes,
        "native_reported_device_bytes": native_reported_device_bytes,
        "native_reported_slots": len(ops),
        "b_padding_cache_entries": int(b_padding["entries"]),
        "b_padding_cache_bytes": int(b_padding["bytes"]),
        "completed_launches": completed_launches,
        "hit_signals": hit_signals,
        "no_hit_signals": no_hit_signals,
        "overwritten_signals": overwritten_signals,
        "shapes": shapes,
    }


def _maybe_emit_moe_useful_op_registry_stats() -> None:
    interval = max(1.0, float(os.getenv("AKOYA_VLLM_STATS_INTERVAL_SEC", "10.0")))
    global _MOE_REGISTRY_STATS_STARTED_AT, _MOE_REGISTRY_LAST_COMPLETED_LAUNCHES
    global _MOE_REGISTRY_LAST_HIT_SIGNALS
    now = time.monotonic()
    with _MOE_REGISTRY_STATS_LOCK:
        elapsed = now - _MOE_REGISTRY_STATS_STARTED_AT
        if elapsed < interval:
            return
        stats = get_moe_useful_op_registry_stats()
        completed = int(stats.get("completed_launches", 0) or 0)
        hits = int(stats.get("hit_signals", 0) or 0)
        completed_delta = max(0, completed - _MOE_REGISTRY_LAST_COMPLETED_LAUNCHES)
        hits_delta = max(0, hits - _MOE_REGISTRY_LAST_HIT_SIGNALS)
        _MOE_REGISTRY_LAST_COMPLETED_LAUNCHES = completed
        _MOE_REGISTRY_LAST_HIT_SIGNALS = hits
        _MOE_REGISTRY_STATS_STARTED_AT = now

    emit_probe(
        "useful_op_registry_stats",
        source="moe",
        window_seconds=round(elapsed, 3),
        useful_op_slots=stats["slot_count"],
        useful_op_shapes=stats["shape_count"],
        useful_op_estimated_explicit_device_bytes=stats["estimated_explicit_device_bytes"],
        useful_op_native_reported_bytes=stats["native_reported_device_bytes"],
        useful_op_native_reported_slots=stats["native_reported_slots"],
        useful_op_b_padding_cache_entries=stats.get("b_padding_cache_entries", 0),
        useful_op_b_padding_cache_bytes=stats.get("b_padding_cache_bytes", 0),
        completed_launches=completed,
        completed_launches_delta=completed_delta,
        hit_signals=hits,
        hit_signals_delta=hits_delta,
        no_hit_signals=stats.get("no_hit_signals", 0),
        overwritten_signals=stats.get("overwritten_signals", 0),
        shapes=stats.get("shapes", {}),
    )


def _ensure_native_moe_poller() -> None:
    global _MOE_NATIVE_POLLER_STARTED
    with _MOE_NATIVE_POLLER_LOCK:
        if _MOE_NATIVE_POLLER_STARTED:
            return
        _MOE_NATIVE_POLLER_STARTED = True
    threading.Thread(target=_native_moe_poll_loop, name="akoya-native-moe-poller", daemon=True).start()


def _native_moe_poll_loop() -> None:
    interval = max(0.001, float(os.getenv("AKOYA_VLLM_MOE_POLL_INTERVAL_SEC", "0.002")))
    while True:
        _maybe_emit_moe_useful_op_registry_stats()
        with _MOE_NATIVE_OPS_LOCK:
            ops = list(_MOE_NATIVE_OPS.values())
        for op in ops:
            try:
                signals = op.poll()
            except Exception as exc:
                emit_probe("moe_useful_op_poll_exception", error=str(exc), handle=op.handle_key)
                continue
            if not signals:
                continue
            for signal in signals:
                pending, launch_sequence = _pending_for_moe_signal(op.handle_key, signal)
                if pending is None:
                    emit_probe(
                        "moe_useful_op_signal_without_pending",
                        handle=op.handle_key,
                        native_sequence=int(getattr(signal, "sequence", 0) or 0),
                        launch_sequence=launch_sequence,
                    )
                    continue
                _process_native_moe_signal(pending, signal, native_handle=op.handle_key)
        time.sleep(interval)


def _routing_from_topk_ids(topk_ids: torch.Tensor, num_experts: int) -> tuple[np.ndarray, tuple[int, ...]]:
    topk_cpu = topk_ids.detach().cpu().numpy().astype(np.int32, copy=False).reshape(-1)
    routing: list[int] = []
    offsets: list[int] = []
    top_k = int(topk_ids.shape[1])
    for expert in range(int(num_experts)):
        for slot, expert_id in enumerate(topk_cpu):
            if int(expert_id) == expert:
                routing.append(slot // top_k)
        offsets.append(len(routing))
    return np.asarray(routing, dtype=np.uint32), tuple(int(value) for value in offsets)


def _signal_digest(signal: PearlCapiMoeUsefulOpSignal, field: str) -> bytes:
    value = getattr(signal, field, None)
    if value is None:
        return b""
    try:
        return bytes(bytearray(value))[:32]
    except TypeError:
        return bytes(value)[:32]


def _routing_hash_for_signal(
    *,
    job_key: bytes,
    routing_cpu: np.ndarray,
    k: int,
    row_indices: tuple[int, ...],
    col_indices: tuple[int, ...],
    num_experts: int,
    top_k: int,
) -> bytes:
    del k, row_indices, col_indices, num_experts, top_k
    routing_bytes = np.ascontiguousarray(routing_cpu, dtype=np.uint32).tobytes(order="C")
    return _build_merkle_proof(routing_bytes, (0,), np.dtype(np.uint32).itemsize, bytes(job_key)).root


def _matrix_root_for_moe(matrix: np.ndarray, *, rows: int, cols: int, job_key: bytes) -> bytes:
    matrix_bytes = _matrix_bytes(np.asarray(matrix, dtype=np.int8), rows=rows, cols=cols)
    return _build_merkle_proof(matrix_bytes, (0,), cols, job_key).root


def _routing_root_for_moe(routing: np.ndarray, *, job_key: bytes) -> bytes:
    routing_bytes = np.ascontiguousarray(routing, dtype=np.uint32).tobytes(order="C")
    return _build_merkle_proof(routing_bytes, (0,), np.dtype(np.uint32).itemsize, job_key).root


def _leaf_cvs_byte_count(rows: int, cols: int) -> int:
    return ((int(rows) * int(cols) + 1023) // 1024) * 32


def _process_native_moe_signal(
    pending: _MoeNativePending,
    signal: PearlCapiMoeUsefulOpSignal,
    *,
    native_handle: int,
) -> None:
    native_op = _native_op_by_handle(native_handle)
    expected_hash_b = _signal_digest(signal, "hash_b")
    if not pending.runtime.share_submission_enabled():
        refresh_job = getattr(pending.runtime, "refresh_job", None)
        if callable(refresh_job):
            try:
                refresh_job()
            except Exception as exc:
                emit_probe(
                    "moe_useful_op_share_gate_refresh_failed",
                    error=str(exc),
                    native_handle=int(native_handle),
                    native_sequence=int(signal.sequence),
                )
        if pending.runtime.share_submission_enabled():
            emit_probe(
                "moe_useful_op_share_gate_refreshed",
                native_handle=int(native_handle),
                native_sequence=int(signal.sequence),
            )
        else:
            if native_op is not None and expected_hash_b:
                try:
                    b_leaf_cvs = native_op.copy_b_leaf_cvs(expected_hash_b, signal)
                    if b_leaf_cvs is not None:
                        prime_leaf_cv_merkle_cache(
                            leaf_cvs=b_leaf_cvs,
                            job_key=pending.job_key,
                            expected_root=expected_hash_b,
                        )
                        emit_probe(
                            "moe_useful_op_b_leaf_cvs_primed",
                            native_handle=int(native_handle),
                            native_sequence=int(signal.sequence),
                            b_leaf_cvs_bytes=len(b_leaf_cvs),
                        )
                except Exception as exc:
                    emit_probe(
                        "moe_useful_op_b_leaf_cvs_prime_failed",
                        native_handle=int(native_handle),
                        native_sequence=int(signal.sequence),
                        error=str(exc),
                    )
            emit_probe(
                "moe_useful_op_signal_dropped_share_disabled",
                native_handle=int(native_handle),
                native_sequence=int(signal.sequence),
            )
            return
    expert_index = int(signal.expert_index)
    if expert_index < 0 or expert_index >= pending.num_experts:
        emit_probe("moe_useful_op_bad_expert_signal", expert_index=expert_index)
        return
    header_size = int(signal.host_signal_header_size or 0)
    header = bytes(bytearray(signal.host_signal_header))[: header_size or HOST_SIGNAL_HEADER_SIZE]
    tile = extract_triggered_tile(header)
    if tile is None:
        emit_probe("moe_useful_op_unparseable_signal", expert_index=expert_index)
        return
    try:
        snapshot = native_op.copy_snapshot(signal) if native_op is not None else None
        snapshot_used = snapshot is not None
        if snapshot is not None:
            a_cpu, routing_cpu, routing_offsets = snapshot
            emit_probe(
                "moe_useful_op_snapshot_used",
                native_sequence=int(signal.sequence),
                native_handle=int(native_handle),
                active_m=int(a_cpu.shape[0]),
                routing_total=int(routing_cpu.size),
                snapshot_slot=int(getattr(signal, "snapshot_slot", -1)),
            )
        else:
            topk_committed = _build_committed_moe_topk_cpu(
                topk_ids=pending.topk_ids,
                challenge_rows=pending.challenge_rows,
                active_m=pending.active_m,
                top_k=pending.top_k,
                num_experts=pending.num_experts,
            )
            routing_cpu, routing_offsets = _routing_from_topk_ids(
                torch.from_numpy(topk_committed),
                pending.num_experts,
            )
            a_cpu = _build_committed_moe_a_cpu(
                A_q=pending.A_q,
                pool_seed=pending.job.pool_seed,
                challenge_rows=pending.challenge_rows,
                active_m=pending.active_m,
                k=int(pending.A_q.shape[1]),
            )
        if not snapshot_used:
            current_routing_hash = _routing_hash_for_signal(
                job_key=pending.job_key,
                routing_cpu=routing_cpu,
                k=int(a_cpu.shape[1]),
                row_indices=tuple(int(v) for v in tile.row_indices),
                col_indices=tuple(int(v) for v in tile.col_indices),
                num_experts=pending.num_experts,
                top_k=pending.top_k,
            )
            signal_routing_hash = _signal_digest(signal, "routing_hash")
            if signal_routing_hash and signal_routing_hash != current_routing_hash:
                emit_probe(
                    "moe_useful_op_signal_stale_routing",
                    expert_index=expert_index,
                    native_sequence=int(signal.sequence),
                    native_handle=int(native_handle),
                    signal_routing_hash=signal_routing_hash.hex(),
                    current_routing_hash=current_routing_hash.hex(),
                )
                return
        routing_start = 0 if expert_index == 0 else routing_offsets[expert_index - 1]
        routing_end = routing_offsets[expert_index]
        if max(tile.row_indices, default=-1) >= routing_end - routing_start:
            emit_probe(
                "moe_useful_op_signal_bad_inner_row",
                expert_index=expert_index,
                inner_rows=list(tile.row_indices),
                expert_rows=int(routing_end - routing_start),
            )
            return
        outer_rows = [
            int(routing_cpu[routing_start + int(row)])
            for row in tile.row_indices
        ]
        a_leaf_cvs = native_op.copy_a_leaf_cvs(signal) if native_op is not None else None
        expected_hash_a = _signal_digest(signal, "hash_a")
        a_total_rows: int | None = None
        if a_leaf_cvs is not None:
            a_total_rows = int(a_cpu.shape[0])
            emit_probe(
                "moe_useful_op_a_leaf_cvs_used",
                native_sequence=int(signal.sequence),
                native_handle=int(native_handle),
                a_leaf_cvs_bytes=len(a_leaf_cvs),
                a_total_rows=a_total_rows,
            )
        b_leaf_cvs = (
            native_op.copy_b_leaf_cvs(expected_hash_b, signal)
            if native_op is not None
            else None
        )
        b_total_rows: int | None = None
        if b_leaf_cvs is not None:
            selected: list[np.ndarray] = []
            padded_selected = 0
            for col in tile.col_indices:
                col_i = int(col)
                if col_i < int(pending.actual_n_per_expert):
                    raw_index = (
                        int(expert_index) * int(pending.actual_n_per_expert) + col_i
                    )
                    selected.append(
                        pending.B_stacked[raw_index]
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(np.int8, copy=True)
                    )
                else:
                    padded_selected += 1
                    selected.append(np.zeros((int(pending.B_stacked.shape[1]),), dtype=np.int8))
            b_cpu = np.stack(selected, axis=0)
            b_total_rows = int(pending.B_stacked.shape[0])
            if int(pending.n_per_expert) != int(pending.actual_n_per_expert):
                b_total_rows = int(pending.num_experts) * int(pending.n_per_expert)
            emit_probe(
                "moe_useful_op_b_leaf_cvs_used",
                native_sequence=int(signal.sequence),
                native_handle=int(native_handle),
                b_leaf_cvs_bytes=len(b_leaf_cvs),
                selected_b_rows=len(selected),
                padded_selected_b_rows=padded_selected,
                b_total_rows=b_total_rows,
            )
        else:
            emit_probe(
                "moe_useful_op_candidate_dropped_missing_b_leaf_cvs",
                native_sequence=int(signal.sequence),
                native_handle=int(native_handle),
                expert_index=expert_index,
                expected_hash_b=expected_hash_b.hex() if expected_hash_b else "",
                reason="cannot_build_low_latency_moe_share_without_native_b_leaf_cvs",
            )
            return
        native_claimed_hash = bytes(bytearray(signal.claimed_hash))
        if len(native_claimed_hash) != 32 or not any(native_claimed_hash):
            native_claimed_hash = b""
        expected_routing_hash = _signal_digest(signal, "routing_hash")
        pending.runtime.offer_candidate(
            UsefulShareCandidate(
                a_matrix=a_cpu,
                b_t=b_cpu,
                layer_id=pending.layer_id,
                shape=pending.shape,
                source="vllm_moe_graph",
                native_pow_signal=True,
                row_indices=tuple(int(v) for v in tile.row_indices),
                col_indices=tuple(int(v) for v in tile.col_indices),
                native_tile_row=int(tile.tile_row),
                native_tile_col=int(tile.tile_col),
                native_target_words=tuple(int(v) & 0xFFFFFFFF for v in tile.target_words),
                native_sequence=int(signal.sequence),
                native_handle=int(native_handle),
                native_data_hash=native_claimed_hash or None,
                native_data_meets_target=True if native_claimed_hash else None,
                moe_routing_data=routing_cpu,
                moe_routing_end_offsets=routing_offsets,
                moe_expert_index=expert_index,
                moe_num_experts=pending.num_experts,
                moe_top_k=pending.top_k,
                moe_inner_row_indices=tuple(int(v) for v in tile.row_indices),
                moe_inner_col_indices=tuple(int(v) for v in tile.col_indices),
                moe_register_pairs=tuple((int(row), int(col)) for row, col in tile.register_pairs),
                moe_a_leaf_cvs=a_leaf_cvs,
                moe_a_total_rows=a_total_rows,
                moe_expected_hash_a=expected_hash_a or None,
                moe_b_leaf_cvs=b_leaf_cvs,
                moe_b_total_rows=b_total_rows,
                moe_expected_hash_b=expected_hash_b or None,
                moe_expected_routing_hash=expected_routing_hash or None,
            ),
            pending.job,
        )
        emit_probe(
            "moe_useful_op_candidate",
            job_id=pending.job.job_id.hex(),
            native_sequence=int(signal.sequence),
            native_handle=int(native_handle),
            expert_index=expert_index,
            inner_rows=list(tile.row_indices),
            inner_cols=list(tile.col_indices),
            register_pairs=[[int(row), int(col)] for row, col in tile.register_pairs],
            outer_rows=outer_rows,
            claimed_hash=bytes(bytearray(signal.claimed_hash)).hex(),
        )
    except Exception as exc:
        emit_probe("moe_useful_op_candidate_error", error=str(exc), expert_index=expert_index)


def launch_native_moe_useful_fused_gemm1(
    *,
    A_q: torch.Tensor,
    A_scales: torch.Tensor,
    C: torch.Tensor,
    topk_ids: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    num_experts: int,
    n_per_expert: int,
    k: int,
    num_tokens: int,
    top_k_num: int,
    runtime: Any,
    job: WorkerJobSnapshot,
    layer_id: str,
) -> bool:
    if not _bool_env("AKOYA_VLLM_MOE_NATIVE_FUSED", True):
        return False
    graph_capture = _is_cuda_graph_capturing()
    try:
        _topk_id_dtype_code(topk_ids)
    except TypeError as exc:
        emit_probe("moe_useful_op_skip", reason="topk_dtype", dtype=str(topk_ids.dtype), error=str(exc))
        return False
    if not topk_ids.is_contiguous():
        if graph_capture:
            emit_probe("moe_useful_op_skip", reason="topk_noncontiguous_capture")
            return False
        topk_ids = topk_ids.contiguous()
    if not A_q.is_contiguous():
        if graph_capture:
            emit_probe("moe_useful_op_skip", reason="a_noncontiguous_capture")
            return False
        A_q = A_q.contiguous()
    if not A_scales.is_contiguous():
        if graph_capture:
            emit_probe("moe_useful_op_skip", reason="a_scales_noncontiguous_capture")
            return False
        A_scales = A_scales.contiguous()
    if int(A_scales.numel()) < int(num_tokens):
        emit_probe("moe_useful_op_skip", reason="a_scales_short", scales=int(A_scales.numel()))
        return False
    try:
        challenge_A, challenge_rows = (
            get_challenge_rows_for_moe(
                A_q=A_q,
                topk_ids=topk_ids,
                pool_seed=job.pool_seed,
                audit_k=max(1, int(job.audit_k or 1)),
                num_experts=num_experts,
            )
        )
    except RuntimeError as exc:
        emit_probe("moe_useful_op_skip", reason="challenge_capture_miss", error=str(exc))
        return False

    payable_m = int(num_tokens) + int(challenge_rows)
    if _bool_env("AKOYA_VLLM_MOE_PAD_N_TO_256", True):
        padded_n_per_expert = ((int(n_per_expert) + 255) // 256) * 256
    else:
        padded_n_per_expert = int(n_per_expert)
    if not config.should_use_moe_gemm(
        m=int(num_tokens),
        n_per_expert=padded_n_per_expert,
        k=int(k),
        num_experts=int(num_experts),
    ):
        emit_probe(
            "moe_useful_op_skip",
            reason="policy_shape_gate",
            useful_m=int(num_tokens),
            payable_m=payable_m,
            n_per_expert=padded_n_per_expert,
            k=int(k),
            num_experts=int(num_experts),
        )
        return False
    if payable_m < 128:
        emit_probe(
            "moe_useful_op_skip",
            reason="native_min_m",
            active_m=payable_m,
            useful_m=int(num_tokens),
        )
        return False
    active_m = ((payable_m + 127) // 128) * 128
    pad_rows = active_m - payable_m
    if pad_rows:
        emit_probe(
            "moe_useful_op_a_padded",
            payable_m=payable_m,
            active_m=active_m,
            pad_rows=pad_rows,
        )

    b_native = _get_moe_b_for_native(
        w1=w1,
        w1_scale=w1_scale,
        num_experts=int(num_experts),
        n_per_expert=int(n_per_expert),
        padded_n_per_expert=int(n_per_expert),
        k=int(k),
    )
    if b_native is None:
        return False
    B_stacked, B_scales = b_native

    row_indices, col_indices = choose_useful_tile_indices(
        a_rows_with_challenge=active_m,
        n=padded_n_per_expert,
        k=int(k),
        r=config.settings.noise_rank,
    )
    shape_check = check_useful_share_config_shape(
        a_rows_with_challenge=active_m,
        n=padded_n_per_expert,
        k=int(k),
        r=config.settings.noise_rank,
        row_count=len(row_indices),
        col_count=len(col_indices),
    )
    if not shape_check.ok:
        emit_probe("moe_useful_op_skip", reason=shape_check.reason, active_m=active_m)
        return False
    mining_config = config_from_indices(
        common_dim=int(k),
        rank=config.settings.noise_rank,
        row_indices=row_indices,
        col_indices=col_indices,
        moe=MoEConfiguration(experts=int(num_experts), top_k=int(top_k_num)),
    )
    config_bytes = mining_config.to_bytes()
    job_key = blake3_digest(job.sigma + config_bytes)
    target_words = tuple(
        int(word) & 0xFFFFFFFF
        for word in target_to_u32_words(adjusted_difficulty_bound(job.target_nbits, mining_config))
    )

    capacity_m = _moe_graph_capacity_m(active_m)
    stream_key = _stream_key(A_q.device)
    op = _get_native_moe_op(
        device=A_q.device,
        stream_key=stream_key,
        max_m=capacity_m,
        n_per_expert=padded_n_per_expert,
        k=int(k),
        r=config.settings.noise_rank,
        num_experts=int(num_experts),
        top_k=int(top_k_num),
    )
    if op is None:
        return False
    if not graph_capture:
        try:
            op.update_job(
                job_key=job_key,
                target_words=target_words,
                pool_seed=job.pool_seed,
                config_bytes=config_bytes,
                audit_k=max(1, int(job.audit_k or 1)),
            )
        except RuntimeError as exc:
            emit_probe("moe_useful_op_skip", reason="job_update", error=str(exc))
            return False
    else:
        emit_probe("moe_useful_op_capture_uses_primed_job", job_id=job.job_id.hex())

    shape = (
        f"MoE A=({active_m}, {int(k)}) B_t={tuple(B_stacked.shape)} "
        f"experts={int(num_experts)} top_k={int(top_k_num)}"
    )
    pending = _MoeNativePending(
        runtime=runtime,
        job=job,
        A_q=A_q,
        B_stacked=B_stacked,
        topk_ids=topk_ids,
        num_experts=int(num_experts),
        n_per_expert=padded_n_per_expert,
        actual_n_per_expert=int(n_per_expert),
        top_k=int(top_k_num),
        challenge_rows=int(challenge_rows),
        active_m=int(active_m),
        job_key=job_key,
        layer_id=layer_id,
        shape=shape,
    )
    sequence = _next_sequence()
    _remember_moe_pending(op.handle_key, sequence, pending)
    try:
        launched_sequence = op.launch(
            A_q=A_q,
            topk_ids=topk_ids,
            challenge_A=challenge_A,
            B_stacked=B_stacked,
            A_scales=A_scales.reshape(-1),
            B_scales=B_scales,
            C=C,
            active_m=active_m,
            output_m=int(num_tokens),
            output_n=int(n_per_expert),
            output_row_offset=int(challenge_rows),
            sequence=sequence,
        )
    except Exception as exc:
        _forget_moe_pending(op.handle_key, sequence)
        emit_probe("moe_useful_op_launch_error", error=str(exc), shape=shape)
        raise
    if int(launched_sequence) != int(sequence):
        _forget_moe_pending(op.handle_key, sequence)
        raise RuntimeError(
            f"native MoE launch sequence mismatch: {launched_sequence} != {sequence}"
        )
    emit_probe(
        "moe_useful_op_launched",
        job_id=job.job_id.hex(),
        sequence=sequence,
        m=active_m,
        capacity_m=capacity_m,
        useful_m=int(num_tokens),
        n_per_expert=int(n_per_expert),
        padded_n_per_expert=padded_n_per_expert,
        k=int(k),
        experts=int(num_experts),
        top_k=int(top_k_num),
        graph_capture=graph_capture,
        stream_key=int(stream_key),
        memory=op.memory_stats() if not graph_capture else {},
    )
    return True


def prime_moe_useful_graph_state(
    *,
    A_q: torch.Tensor,
    topk_ids: torch.Tensor,
    job: WorkerJobSnapshot,
    num_experts: int,
    n_per_expert: int,
    k: int,
    num_tokens: int,
    top_k_num: int,
) -> bool:
    if _is_cuda_graph_capturing():
        return False
    try:
        _topk_id_dtype_code(topk_ids)
        _, challenge_rows = get_challenge_rows_for_moe(
            A_q=A_q,
            topk_ids=topk_ids,
            pool_seed=job.pool_seed,
            audit_k=max(1, int(job.audit_k or 1)),
            num_experts=int(num_experts),
        )
        payable_m = int(num_tokens) + int(challenge_rows)
        padded_n_per_expert = ((int(n_per_expert) + 255) // 256) * 256 if _bool_env(
            "AKOYA_VLLM_MOE_PAD_N_TO_256", True
        ) else int(n_per_expert)
        if not config.should_use_moe_gemm(
            m=int(num_tokens),
            n_per_expert=padded_n_per_expert,
            k=int(k),
            num_experts=int(num_experts),
        ):
            return False
        if payable_m < 128:
            return False
        active_m = ((payable_m + 127) // 128) * 128
        row_indices, col_indices = choose_useful_tile_indices(
            a_rows_with_challenge=active_m,
            n=padded_n_per_expert,
            k=int(k),
            r=config.settings.noise_rank,
        )
        shape_check = check_useful_share_config_shape(
            a_rows_with_challenge=active_m,
            n=padded_n_per_expert,
            k=int(k),
            r=config.settings.noise_rank,
            row_count=len(row_indices),
            col_count=len(col_indices),
        )
        if not shape_check.ok:
            return False
        mining_config = config_from_indices(
            common_dim=int(k),
            rank=config.settings.noise_rank,
            row_indices=row_indices,
            col_indices=col_indices,
            moe=MoEConfiguration(experts=int(num_experts), top_k=int(top_k_num)),
        )
        config_bytes = mining_config.to_bytes()
        job_key = blake3_digest(job.sigma + config_bytes)
        target_words = tuple(
            int(word) & 0xFFFFFFFF
            for word in target_to_u32_words(adjusted_difficulty_bound(job.target_nbits, mining_config))
        )
        capacity_m = _moe_graph_capacity_m(active_m)
        stream_key = _stream_key(A_q.device)
        op = _get_native_moe_op(
            device=A_q.device,
            stream_key=stream_key,
            max_m=capacity_m,
            n_per_expert=padded_n_per_expert,
            k=int(k),
            r=config.settings.noise_rank,
            num_experts=int(num_experts),
            top_k=int(top_k_num),
        )
        if op is None:
            return False
        op.update_job(
            job_key=job_key,
            target_words=_capture_target_words(target_words),
            pool_seed=job.pool_seed,
            config_bytes=config_bytes,
            audit_k=max(1, int(job.audit_k or 1)),
        )
        emit_probe(
            "moe_useful_op_graph_state_primed",
            job_id=job.job_id.hex(),
            stream_key=int(stream_key),
            hard_capture_target=_bool_env("AKOYA_VLLM_MOE_HARD_CAPTURE_TARGET", True),
            m=int(active_m),
            capacity_m=int(capacity_m),
            useful_m=int(num_tokens),
            n_per_expert=int(n_per_expert),
            padded_n_per_expert=int(padded_n_per_expert),
            k=int(k),
            experts=int(num_experts),
            top_k=int(top_k_num),
        )
        return True
    except Exception as exc:
        emit_probe("moe_useful_op_graph_state_prime_failed", error=str(exc))
        return False


def prepare_moe_noising(
    *,
    A_q: torch.Tensor,
    topk_ids: torch.Tensor,
    B_stacked: torch.Tensor,
    num_experts: int,
    job: WorkerJobSnapshot,
) -> MoENoiseContext:
    device = A_q.device
    m, k = int(A_q.shape[0]), int(A_q.shape[1])
    total_n = int(B_stacked.shape[0])
    if total_n % int(num_experts):
        raise ValueError("MoE stacked B rows must be divisible by num_experts")
    n_per_expert = total_n // int(num_experts)
    top_k = int(topk_ids.shape[1])
    row_indices, col_indices = choose_useful_tile_indices(
        a_rows_with_challenge=m,
        n=n_per_expert,
        k=k,
        r=config.settings.noise_rank,
    )
    share_shape = check_useful_share_config_shape(
        a_rows_with_challenge=m,
        n=n_per_expert,
        k=k,
        r=config.settings.noise_rank,
        row_count=len(row_indices),
        col_count=len(col_indices),
    )
    if not share_shape.ok:
        raise ValueError(f"MoE useful shape is not pool-verifiable: {share_shape.reason}")
    mining_config = config_from_indices(
        common_dim=k,
        rank=config.settings.noise_rank,
        row_indices=row_indices,
        col_indices=col_indices,
        moe=MoEConfiguration(experts=int(num_experts), top_k=top_k),
    )
    config_bytes = mining_config.to_bytes()
    job_key = blake3_digest(job.sigma + config_bytes)
    layout = MoERoutingLayout.from_topk_ids(topk_ids, int(num_experts))

    a_np = A_q.detach().cpu().numpy().astype(np.int8, copy=False)
    b_np = B_stacked.detach().cpu().numpy().astype(np.int8, copy=False)
    routing_np = layout.token_indices.detach().cpu().numpy().astype(np.uint32, copy=False)
    hash_a = _matrix_root_for_moe(a_np, rows=m, cols=k, job_key=job_key)
    hash_b = _matrix_root_for_moe(b_np, rows=total_n, cols=k, job_key=job_key)
    routing_hash = _routing_root_for_moe(routing_np, job_key=job_key)
    b_seed, a_seed = moe_commitment_hash(
        job_key,
        hash_a,
        hash_b,
        routing_hash,
        tuple(layout.routing_offsets_host),
    )
    commitment_hash_A = torch.from_numpy(np.frombuffer(a_seed, dtype=np.uint8).copy()).to(device=device)
    commitment_hash_B = torch.from_numpy(np.frombuffer(b_seed, dtype=np.uint8).copy()).to(device=device)
    target_bound = adjusted_difficulty_bound(job.target_nbits, mining_config)
    target_words = target_to_u32_words(target_bound)
    pow_target = torch.from_numpy(
        np.array([word & 0xFFFFFFFF for word in target_words], dtype=np.uint32).copy()
    ).to(device=device)

    return MoENoiseContext(
        commitment_hash_A=commitment_hash_A,
        commitment_hash_B=commitment_hash_B,
        routing_data=layout.token_indices,
        routing_layout=layout,
        routing_hash=routing_hash,
        job_key=job_key,
        pow_target=pow_target,
        pow_key=commitment_hash_A.view(torch.uint32),
        row_indices=tuple(int(value) for value in row_indices),
        col_indices=tuple(int(value) for value in col_indices),
        noise_rank=config.settings.noise_rank,
        config_bytes=config_bytes,
        hash_a=hash_a,
        hash_b=hash_b,
    )


def permute_a_side_to_expert_order(
    layout: MoERoutingLayout,
    A_q: torch.Tensor,
    A_scales: torch.Tensor,
    EAL: torch.Tensor,
    EAL_fp16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    token_indices = layout.token_indices
    return (
        A_q[token_indices],
        A_scales[token_indices],
        EAL[token_indices],
        EAL_fp16[token_indices],
    )


def pearl_moe_expert_gemm(
    *,
    A_q_e: torch.Tensor,
    B_e: torch.Tensor,
    A_scales_e: torch.Tensor,
    B_scales_e: torch.Tensor,
    EAL_e: torch.Tensor,
    EAL_fp16_e: torch.Tensor,
    EBR_e: torch.Tensor,
    EBR_fp16_e: torch.Tensor,
    EAR_R_major: torch.Tensor,
    EBL_R_major: torch.Tensor,
    EAR_K_major: torch.Tensor,
    EBL_K_major: torch.Tensor,
    C_e: torch.Tensor,
    host_signal_header_pinned: torch.Tensor,
    host_signal_sync: torch.Tensor,
    pow_target: torch.Tensor,
    pow_key: torch.Tensor,
    tile_size_m: int,
    tile_size_n: int,
    tile_size_k: int,
) -> None:
    m_e, k = A_q_e.shape
    n_e = B_e.shape[0]
    r = EAL_e.shape[1]
    device = A_q_e.device
    ApEA = torch.empty((m_e, k), dtype=torch.int8, device=device)
    AxEBL = torch.empty((m_e, r), dtype=torch.float16, device=device)
    BpEB = torch.empty((n_e, k), dtype=torch.int8, device=device)
    EARxBpEB = torch.empty((n_e, r), dtype=torch.float16, device=device)
    host_signal_sync.zero_()
    noisy_gemm(
        A=A_q_e,
        B=B_e,
        EAL=EAL_e,
        EAL_fp16=EAL_fp16_e,
        EBR=EBR_e,
        EBR_fp16=EBR_fp16_e,
        EAR_R_major=EAR_R_major,
        EBL_R_major=EBL_R_major,
        EAR_K_major=EAR_K_major,
        EBL_K_major=EBL_K_major,
        AxEBL_fp16=AxEBL,
        EARxBpEB_fp16=EARxBpEB,
        ApEA=ApEA,
        BpEB=BpEB,
        A_scales=A_scales_e.reshape(-1).contiguous(),
        B_scales=B_scales_e.reshape(-1).contiguous(),
        C=C_e,
        host_signal_header_pinned=host_signal_header_pinned,
        host_signal_sync=host_signal_sync,
        pow_target=pow_target,
        pow_key=pow_key,
        tile_size_m=tile_size_m,
        tile_size_n=tile_size_n,
        tile_size_k=tile_size_k,
        run_noising_A=True,
        run_noising_B=True,
        skip_reduction=False,
        skip_denoising=False,
    )


def schedule_moe_status_check(
    *,
    event: torch.cuda.Event,
    runtime,
    job: WorkerJobSnapshot,
    pow_headers: list[torch.Tensor],
    A_q_expanded: torch.Tensor,
    B_stacked: torch.Tensor,
    routing_data: torch.Tensor,
    routing_offsets: list[int],
    num_experts: int,
    n_per_expert: int,
    top_k: int,
    challenge_rows: int,
    layer_id: str,
) -> None:
    import threading
    import time

    def _poll() -> None:
        from akoya_vllm_miner.vllm.mining_state import get_pinned_pool

        while not event.query():
            time.sleep(0.001)
        try:
            if not runtime.share_submission_enabled():
                return
            routing_cpu: np.ndarray | None = None
            a_cpu: np.ndarray | None = None
            b_cpu: np.ndarray | None = None
            for expert_index, header_tensor in enumerate(pow_headers):
                header = header_tensor.detach().cpu().numpy().astype(np.uint8, copy=False).tobytes()
                tile = extract_triggered_tile(header)
                if tile is None:
                    continue
                routing_start = 0 if expert_index == 0 else routing_offsets[expert_index - 1]
                if max(tile.row_indices, default=-1) >= routing_offsets[expert_index] - routing_start:
                    emit_probe("moe_native_signal_bad_inner_row", expert_index=expert_index)
                    continue
                routing_cpu = (
                    routing_data.detach().cpu().numpy().astype(np.uint32, copy=True)
                    if routing_cpu is None
                    else routing_cpu
                )
                outer_rows = [int(routing_cpu[routing_start + row]) for row in tile.row_indices]
                if min(outer_rows, default=0) < challenge_rows:
                    # Challenge-row hits are valid work, but they are not useful inference
                    # outputs. Keep them payable by passing the full expanded A.
                    pass
                a_cpu = (
                    A_q_expanded.detach().cpu().numpy().astype(np.int8, copy=True)
                    if a_cpu is None
                    else a_cpu
                )
                b_cpu = (
                    B_stacked.detach().cpu().numpy().astype(np.int8, copy=True)
                    if b_cpu is None
                    else b_cpu
                )
                runtime.offer_candidate(
                    UsefulShareCandidate(
                        a_matrix=a_cpu,
                        b_t=b_cpu,
                        layer_id=layer_id,
                        shape=(
                            f"MoE A={tuple(A_q_expanded.shape)} "
                            f"B_t={tuple(B_stacked.shape)} expert={expert_index}"
                        ),
                        source="vllm_moe",
                        native_pow_signal=True,
                        row_indices=tuple(int(v) for v in tile.row_indices),
                        col_indices=tuple(int(v) for v in tile.col_indices),
                        native_tile_row=int(tile.tile_row),
                        native_tile_col=int(tile.tile_col),
                        native_target_words=tuple(int(v) & 0xFFFFFFFF for v in tile.target_words),
                        moe_routing_data=routing_cpu,
                        moe_routing_end_offsets=tuple(int(v) for v in routing_offsets),
                        moe_expert_index=int(expert_index),
                        moe_num_experts=int(num_experts),
                        moe_top_k=int(top_k),
                        moe_inner_row_indices=tuple(int(v) for v in tile.row_indices),
                        moe_inner_col_indices=tuple(int(v) for v in tile.col_indices),
                        moe_register_pairs=tuple((int(row), int(col)) for row, col in tile.register_pairs),
                    ),
                    job,
                )
                emit_probe(
                    "moe_useful_candidate",
                    job_id=job.job_id.hex(),
                    expert_index=expert_index,
                    inner_rows=list(tile.row_indices),
                    inner_cols=list(tile.col_indices),
                    register_pairs=[[int(row), int(col)] for row, col in tile.register_pairs],
                    outer_rows=outer_rows,
                )
                break
        finally:
            for header_tensor in pow_headers:
                try:
                    get_pinned_pool().release(header_tensor)
                except Exception:
                    pass

    threading.Thread(target=_poll, name="akoya-moe-signal-poller", daemon=True).start()
