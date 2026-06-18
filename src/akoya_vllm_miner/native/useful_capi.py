from __future__ import annotations

import ctypes
import logging
import os
import struct
import threading
from dataclasses import dataclass

import numpy as np

from akoya_vllm_miner.consensus.adapter import (
    AdapterContext,
    AdapterSpec,
    apply_adapter,
    derive_adapter,
)
from akoya_vllm_miner.consensus.challenge import generate_a_challenge_rows
from akoya_vllm_miner.runtime.probe import emit_probe

from .libs import (
    NativeLibraryError,
    PearlCapiNoisyGemmParams,
    PearlCapiUsefulBCacheStats,
    PearlCapiUsefulOpDesc,
    PearlCapiUsefulOpJobState,
    PearlCapiUsefulOpLaunch,
    PearlCapiUsefulOpMemoryStats,
    PearlCapiUsefulOpSignal,
    has_symbol,
    load_default_gemm_capi,
)
from .host_signal import HOST_SIGNAL_HEADER_SIZE, OFF_CLAIMED_HASH, OFF_TARGET, extract_triggered_tile


LOG = logging.getLogger(__name__)
_B_HASH_CACHE_LOCK = threading.Lock()
_B_HASH_CACHE_HANDLES: dict[tuple[object, ...], ctypes.c_void_p] = {}
TENSOR_HASH_THREADS = 128
TENSOR_HASH_STAGES = 2
TENSOR_HASH_LEAVES = 512
LEAF_SIZE = 1024

BCACHE_MODE_NONE = 0
BCACHE_MODE_FACTORS = 1
BCACHE_MODE_MATERIALIZED = 2
B_HASH_CACHE_MODE_NAME = "bhash"


GraphJobStateKey = tuple[bytes, tuple[int, ...], bytes, bytes, int]
GraphJobSlotKey = tuple[bytes, bytes, bytes, int]
OUTPUT_DTYPE_BF16 = 1
OUTPUT_DTYPE_F16 = 2
OUTPUT_DTYPE_F32 = 3


@dataclass(frozen=True)
class UsefulGemmResult:
    c_i32: object | None
    scaled: object
    adapter: AdapterSpec
    b_star_t: object
    b_pow_t: object
    b_hash_tensor: object | None
    b_leaf_cvs_tensor: object | None
    b_hash_cache_stats: dict[str, int | str]
    ap_ea: object
    native_pow_signal: bool
    row_indices: tuple[int, ...]
    col_indices: tuple[int, ...]
    register_pairs: tuple[tuple[int, int], ...]
    num_registers: int
    tile_row: int
    tile_col: int
    target_words: tuple[int, ...]
    host_signal_header: bytes
    signal_event: object | None
    signal_header_tensor: object | None
    signal_sync_tensor: object | None
    slot: object | None
    native_library: str
    signal_poller: object | None = None
    graph_signal_persistent: bool = False
    graph_signal_key: object | None = None
    graph_capture: bool = False
    output_is_final: bool = False


@dataclass
class _UsefulCapiBuffers:
    m: int
    n: int
    k: int
    r: int
    device: object
    c_i32: object
    eal: object
    eal_f16: object
    ebr: object
    ebr_f16: object
    ear_r_major: object
    ebl_r_major: object
    ear_k_major: object
    ebl_k_major: object
    ax_ebl: object
    ear_x_bpeb: object
    ap_ea: object
    bpeb: object
    host_signal_header_size: int
    workspace: ctypes.c_void_p | None


class UsefulCapiSlot:
    def __init__(
        self,
        *,
        pool: "UsefulCapiSlotPool",
        key: tuple[object, ...],
        device_key: str,
        lib,
        stream,
        buffers: _UsefulCapiBuffers,
        host_signal_sync: object,
        host_signal_header: object,
        overflow: bool,
    ) -> None:
        self.pool = pool
        self.key = key
        self.device_key = device_key
        self.lib = lib
        self.stream = stream
        self.buffers = buffers
        self.host_signal_sync = host_signal_sync
        self.host_signal_header = host_signal_header
        self.overflow = overflow
        self.state = "available"

    def mark_in_use(self) -> None:
        self.state = "in_use"

    def mark_pending(self) -> None:
        self.state = "pending_poll"

    def release(self) -> None:
        self.pool.release(self)


class UsefulCapiSlotPool:
    def __init__(
        self,
        *,
        max_slots_per_device: int | None = None,
        overflow_enabled: bool | None = None,
    ) -> None:
        self.max_slots_per_device = (
            int(os.getenv("AKOYA_VLLM_SLOT_POOL_SIZE", "128"))
            if max_slots_per_device is None
            else int(max_slots_per_device)
        )
        self.overflow_enabled = (
            os.getenv("AKOYA_VLLM_SLOT_OVERFLOW", "1").lower() not in {"0", "false", "no"}
            if overflow_enabled is None
            else bool(overflow_enabled)
        )
        self._lock = threading.Lock()
        self._slots_by_key: dict[tuple[object, ...], list[UsefulCapiSlot]] = {}
        self._device_slot_counts: dict[str, int] = {}

    def acquire(self, torch, lib, *, a, m: int, n: int, k: int, r: int, stream) -> UsefulCapiSlot:
        key = _slot_key(a, m, n, k, r, stream)
        device_key = str(a.device)
        with self._lock:
            for slot in self._slots_by_key.get(key, ()):
                if slot.state == "available":
                    slot.mark_in_use()
                    return slot

            current_count = self._device_slot_counts.get(device_key, 0)
            if current_count < self.max_slots_per_device:
                try:
                    slot = _create_slot(
                        torch,
                        lib,
                        pool=self,
                        key=key,
                        device_key=device_key,
                        a=a,
                        m=m,
                        n=n,
                        k=k,
                        r=r,
                        stream=stream,
                        overflow=False,
                    )
                except Exception:
                    LOG.exception("useful_slot_exhausted: failed to allocate pooled useful CAPI slot")
                    raise
                self._slots_by_key.setdefault(key, []).append(slot)
                self._device_slot_counts[device_key] = current_count + 1
                slot.mark_in_use()
                return slot

            if not self.overflow_enabled:
                raise RuntimeError(
                    "useful_slot_exhausted: no useful CAPI slot is available "
                    f"for device={device_key} shape=({m},{n},{k},{r})"
                )

        try:
            slot = _create_slot(
                torch,
                lib,
                pool=self,
                key=key,
                device_key=device_key,
                a=a,
                m=m,
                n=n,
                k=k,
                r=r,
                stream=stream,
                overflow=True,
            )
        except Exception:
            LOG.exception("useful_slot_exhausted: failed to allocate overflow useful CAPI slot")
            raise RuntimeError(
                "useful_slot_exhausted: failed to allocate overflow useful CAPI slot"
            ) from None
        slot.mark_in_use()
        return slot

    def release(self, slot: UsefulCapiSlot) -> None:
        with self._lock:
            if slot.state == "available" or slot.state == "released":
                return
            if slot.overflow:
                slot.state = "released"
            else:
                slot.state = "available"
                return

        _free_workspace(slot.lib, slot.buffers.workspace, slot.stream)
        slot.buffers.workspace = None
        slot.buffers = None  # type: ignore[assignment]
        slot.host_signal_sync = None
        slot.host_signal_header = None


_SLOT_POOL = UsefulCapiSlotPool()
_GRAPH_OP_POOL_LOCK = threading.Lock()
_GRAPH_OP_POOL: dict[tuple[object, ...], list["UsefulGraphOpSlot"]] = {}
_GRAPH_OP_SEQUENCE = 0


def _ceil_div(value: int, divisor: int) -> int:
    return (int(value) + int(divisor) - 1) // int(divisor)


def estimate_useful_op_explicit_device_bytes(*, m: int, n: int, k: int, r: int) -> dict[str, int]:
    """Estimate explicit useful-op device buffers, excluding native workspace/B cache."""
    m = int(m)
    n = int(n)
    k = int(k)
    r = int(r)
    job_state_bytes = 32 + 32 + 32 + 64
    signal_device_bytes = 64
    noise_factor_bytes = (
        m * r
        + m * r * 2
        + n * r
        + n * r * 2
        + k * r
        + k * r
        + r * k
        + r * k
        + m * r * 2
        + n * r * 2
    )
    noised_matrix_bytes = m * k + n * k
    c_i32_bytes = 4 * m * n
    leaf_cv_bytes = 32 * _ceil_div(m * k, LEAF_SIZE) + 32 * _ceil_div(n * k, LEAF_SIZE)
    roots_bytes = 32 * _ceil_div(max(m * k, n * k), TENSOR_HASH_THREADS * LEAF_SIZE)
    hash_bytes = 32 * 4
    explicit_native_device_bytes = (
        job_state_bytes
        + signal_device_bytes
        + noise_factor_bytes
        + noised_matrix_bytes
        + leaf_cv_bytes
        + roots_bytes
        + hash_bytes
        + c_i32_bytes
    )
    return {
        "job_state_bytes": job_state_bytes,
        "signal_device_bytes": signal_device_bytes,
        "noise_factor_bytes": noise_factor_bytes,
        "noised_matrix_bytes": noised_matrix_bytes,
        "c_i32_bytes": c_i32_bytes,
        "leaf_cv_bytes": leaf_cv_bytes,
        "roots_bytes": roots_bytes,
        "hash_bytes": hash_bytes,
        "accumulator_bytes": c_i32_bytes,
        "explicit_native_device_bytes": explicit_native_device_bytes,
        "explicit_python_device_bytes": 0,
        "explicit_total_device_bytes": explicit_native_device_bytes,
    }


def get_useful_graph_op_registry_stats() -> dict[str, object]:
    with _GRAPH_OP_POOL_LOCK:
        slots = [slot for slot_list in _GRAPH_OP_POOL.values() for slot in slot_list]
        shapes: dict[str, dict[str, object]] = {}
        total_estimated = 0
        total_native_reported = 0
        native_reported_slots = 0
        completed_launches = 0
        hit_signals = 0
        no_hit_signals = 0
        overwritten_signals = 0
        for slot in slots:
            shape_key = f"{slot.m}x{slot.n}x{slot.k}r{slot.r}"
            estimated = estimate_useful_op_explicit_device_bytes(
                m=slot.m,
                n=slot.n,
                k=slot.k,
                r=slot.r,
            )
            native_stats = slot.memory_stats()
            estimated_total = int(estimated["explicit_total_device_bytes"])
            native_total = int(native_stats.get("total_device_bytes", 0) or 0)
            slot_completed_launches = int(native_stats.get("completed_launches", 0) or 0)
            slot_hit_signals = int(native_stats.get("hit_signals", 0) or 0)
            slot_no_hit_signals = int(native_stats.get("no_hit_signals", 0) or 0)
            slot_overwritten_signals = int(native_stats.get("overwritten_signals", 0) or 0)
            total_estimated += estimated_total
            completed_launches += slot_completed_launches
            hit_signals += slot_hit_signals
            no_hit_signals += slot_no_hit_signals
            overwritten_signals += slot_overwritten_signals
            if native_total:
                total_native_reported += native_total
                native_reported_slots += 1
            shape = shapes.setdefault(
                shape_key,
                {
                    "count": 0,
                    "estimated_explicit_device_bytes": 0,
                    "native_reported_device_bytes": 0,
                    "completed_launches": 0,
                    "hit_signals": 0,
                    "no_hit_signals": 0,
                    "overwritten_signals": 0,
                    "states": {},
                },
            )
            shape["count"] = int(shape["count"]) + 1
            shape["estimated_explicit_device_bytes"] = int(shape["estimated_explicit_device_bytes"]) + estimated_total
            shape["native_reported_device_bytes"] = int(shape["native_reported_device_bytes"]) + native_total
            shape["completed_launches"] = int(shape["completed_launches"]) + slot_completed_launches
            shape["hit_signals"] = int(shape["hit_signals"]) + slot_hit_signals
            shape["no_hit_signals"] = int(shape["no_hit_signals"]) + slot_no_hit_signals
            shape["overwritten_signals"] = int(shape["overwritten_signals"]) + slot_overwritten_signals
            states = shape["states"]
            assert isinstance(states, dict)
            states[slot.state] = int(states.get(slot.state, 0)) + 1
        return {
            "slot_count": len(slots),
            "shape_count": len(shapes),
            "estimated_explicit_device_bytes": total_estimated,
            "native_reported_device_bytes": total_native_reported,
            "native_reported_slots": native_reported_slots,
            "completed_launches": completed_launches,
            "hit_signals": hit_signals,
            "no_hit_signals": no_hit_signals,
            "overwritten_signals": overwritten_signals,
            "shapes": shapes,
        }


def iter_useful_graph_op_slots() -> list["UsefulGraphOpSlot"]:
    with _GRAPH_OP_POOL_LOCK:
        return [slot for slot_list in _GRAPH_OP_POOL.values() for slot in slot_list]


def get_useful_capi_slot_pool() -> UsefulCapiSlotPool:
    return _SLOT_POOL


class UsefulGraphOpSlot:
    def __init__(
        self,
        *,
        torch,
        lib,
        info,
        key: tuple[object, ...],
        m: int,
        n: int,
        k: int,
        r: int,
        device_id: int,
        device,
        cache_mode: int,
        stream,
    ) -> None:
        self.torch = torch
        self.lib = lib
        self.info = info
        self.key = key
        self.m = m
        self.n = n
        self.k = k
        self.r = r
        self.device = device
        self.device_id = device_id
        self.stream = stream
        self.state = "available"
        self.handle = ctypes.c_void_p()
        self.signal_ring_size = _graph_op_signal_ring_size()
        self._polled_signal_headers: list[bytes] = []
        self._polled_signal_meta: list[
            tuple[int, int, int, int, int, bytes, bytes, bytes, bytes]
        ] = []
        self._polled_signal_headers_by_sequence: dict[int, list[bytes]] = {}
        self._polled_signal_meta_by_sequence: dict[
            int, list[tuple[int, int, int, int, int, bytes, bytes, bytes, bytes]]
        ] = {}
        self._last_signal_sequence: int | None = None
        self._last_snapshot_slot: int | None = None
        self._last_a_hash_m: int | None = None
        self._last_payable_m: int | None = None
        self._last_active_m: int | None = None
        self._last_job_key: bytes | None = None
        self._last_hash_a: bytes | None = None
        self._last_hash_b: bytes | None = None
        self._last_claimed_hash: bytes | None = None
        self._job_state_key: GraphJobStateKey | None = None
        self._job_state_buffers: dict[
            GraphJobStateKey,
            tuple[object, object, object, object, object],
        ] = {}
        self._job_key_buf = None
        self._target_words_buf = None
        self._pool_seed_buf = None
        self._config_buf = None
        self._challenge_a_tensor = None

        desc = PearlCapiUsefulOpDesc(
            struct_size=ctypes.sizeof(PearlCapiUsefulOpDesc),
            m=m,
            n=n,
            k=k,
            r=r,
            bM=128,
            bN=256,
            bK=128,
            cM=1,
            cN=1,
            device_id=device_id,
            cache_mode=cache_mode,
            cache_max_bytes=0,
            signal_ring_size=self.signal_ring_size,
            th_threads=TENSOR_HASH_THREADS,
            th_stages=TENSOR_HASH_STAGES,
            th_leaves=TENSOR_HASH_LEAVES,
            flags=0,
        )
        rc = int(lib.pearl_capi_useful_op_create(ctypes.byref(desc), ctypes.byref(self.handle), stream))
        if rc != 0:
            raise RuntimeError(
                "pearl_capi_useful_op_create returned "
                f"{rc} for m={m} n={n} k={k} r={r} "
                f"device_id={device_id} cache_mode={cache_mode}"
            )
        if not self.handle.value:
            raise RuntimeError("pearl_capi_useful_op_create returned a null handle")

        LOG.info(
            "created useful graph op arena shape=%sx%sx%s r=%s cache_mode=%s estimated_explicit_device_bytes=%s",
            m,
            n,
            k,
            r,
            cache_mode,
            estimate_useful_op_explicit_device_bytes(m=m, n=n, k=k, r=r)["explicit_total_device_bytes"],
        )

    def update_job(
        self,
        *,
        job_key: bytes,
        target_words: tuple[int, ...],
        pool_seed: bytes,
        config_bytes: bytes,
        audit_k: int,
    ) -> None:
        if len(job_key) != 32:
            raise ValueError("useful-op job_key must be 32 bytes")
        if len(pool_seed) != 32:
            raise ValueError("useful-op pool_seed must be 32 bytes")
        if len(target_words) != 8:
            raise ValueError("useful-op target_words must contain 8 u32 words")
        if len(config_bytes) > 64:
            raise ValueError("useful-op config_bytes must be <= 64 bytes")
        challenge_rows = max(1, int(audit_k))
        if challenge_rows > int(self.m):
            raise ValueError(
                f"useful-op challenge rows {challenge_rows} exceed arena m={self.m}"
            )

        state_key = _graph_job_state_key(
            job_key=job_key,
            target_words=target_words,
            pool_seed=pool_seed,
            config_bytes=config_bytes,
            audit_k=audit_k,
        )
        if state_key == self._job_state_key:
            return

        stream_capturing = _is_current_stream_capturing(self.torch)
        if stream_capturing:
            emit_probe(
                "useful_op_update_job_deferred_graph_capture",
                key=list(self.key[:8]),
                state_key_hash=hash(state_key),
            )
            return
        emit_probe(
            "useful_op_update_job",
            stream_capturing=stream_capturing,
            key=list(self.key[:8]),
            state_key_hash=hash(state_key),
            target_words=[int(word) & 0xFFFFFFFF for word in target_words],
            config_size=len(config_bytes),
            audit_k=int(audit_k),
        )

        buffers = self._job_state_buffers.get(state_key)
        if buffers is None:
            job_key_buf = (ctypes.c_uint8 * 32).from_buffer_copy(job_key)
            target_words_buf = (ctypes.c_uint32 * 8)(
                *[int(word) & 0xFFFFFFFF for word in target_words]
            )
            pool_seed_buf = (ctypes.c_uint8 * 32).from_buffer_copy(pool_seed)
            config_storage = bytes(config_bytes) + b"\x00" * (64 - len(config_bytes))
            config_buf = (ctypes.c_uint8 * 64).from_buffer_copy(config_storage)
            challenge_np = generate_a_challenge_rows(pool_seed, int(self.k), rows=challenge_rows)
            if hasattr(self.torch, "from_numpy"):
                challenge_tensor = self.torch.from_numpy(np.ascontiguousarray(challenge_np)).to(
                    device=self.device,
                    dtype=self.torch.int8,
                    non_blocking=True,
                ).contiguous()
            else:
                challenge_tensor = (ctypes.c_int8 * int(challenge_np.size)).from_buffer_copy(
                    np.ascontiguousarray(challenge_np).tobytes()
                )
            buffers = (job_key_buf, target_words_buf, pool_seed_buf, config_buf, challenge_tensor)
            self._job_state_buffers[state_key] = buffers
        (
            self._job_key_buf,
            self._target_words_buf,
            self._pool_seed_buf,
            self._config_buf,
            self._challenge_a_tensor,
        ) = buffers
        job = PearlCapiUsefulOpJobState(
            struct_size=ctypes.sizeof(PearlCapiUsefulOpJobState),
            job_key=ctypes.cast(self._job_key_buf, ctypes.c_void_p),
            target_words=ctypes.cast(self._target_words_buf, ctypes.c_void_p),
            pool_seed=ctypes.cast(self._pool_seed_buf, ctypes.c_void_p),
            config_bytes=ctypes.cast(self._config_buf, ctypes.c_void_p),
            config_size=len(config_bytes),
            audit_k=int(audit_k),
            challenge_A=(
                _ptr(self._challenge_a_tensor)
                if hasattr(self._challenge_a_tensor, "data_ptr")
                else ctypes.cast(self._challenge_a_tensor, ctypes.c_void_p)
            ),
            challenge_rows=challenge_rows,
            flags=0,
        )
        rc = int(self.lib.pearl_capi_useful_op_update_job(self.handle, ctypes.byref(job), self.stream))
        if rc != 0:
            raise RuntimeError(f"pearl_capi_useful_op_update_job returned {rc}")
        self._job_state_key = state_key

    def launch(
        self,
        *,
        a,
        b_t,
        scale_a,
        scale_b,
        output,
        a_hash_m: int,
        output_m: int,
        output_row_offset: int,
        out_dtype,
        sequence: int,
    ):
        active_m = int(a.shape[0])
        active_k = int(a.shape[1])
        active_n = int(b_t.shape[0])
        if active_m > self.m or active_n > self.n or active_k > self.k:
            raise ValueError(
                "useful-op launch shape exceeds arena capacity: "
                f"active=({active_m},{active_n},{active_k}) "
                f"capacity=({self.m},{self.n},{self.k})"
            )
        launch = PearlCapiUsefulOpLaunch(
            struct_size=ctypes.sizeof(PearlCapiUsefulOpLaunch),
            sequence=int(sequence),
            A=_ptr(a),
            B=_ptr(b_t),
            A_scales=_ptr(scale_a),
            B_scales=_ptr(scale_b),
            C=_ptr(output),
            a_hash_m=int(a_hash_m or active_m),
            output_m=int(output_m),
            output_row_offset=int(output_row_offset),
            output_dtype=int(_output_dtype_code(self.torch, out_dtype)),
            active_m=active_m,
            active_n=active_n,
            active_k=active_k,
            flags=0,
        )
        rc = int(self.lib.pearl_capi_useful_op_launch(self.handle, ctypes.byref(launch), self.stream))
        if rc != 0:
            raise RuntimeError(f"pearl_capi_useful_op_launch returned {rc}")
        return output

    def poll_signal_header(self, sequence: int | None = None) -> bytes:
        if sequence is not None:
            queued = self._polled_signal_headers_by_sequence.get(int(sequence))
            if queued:
                header = queued.pop(0)
                meta = self._polled_signal_meta_by_sequence.get(int(sequence), [])
                self._set_last_signal_meta(
                    meta.pop(0) if meta else (int(sequence), -1, 0, 0, 0, b"", b"", b"", b"")
                )
                return header
        elif self._polled_signal_headers:
            header = self._polled_signal_headers.pop(0)
            self._set_last_signal_meta(
                self._polled_signal_meta.pop(0) if self._polled_signal_meta else (0, -1, 0, 0, 0, b"", b"", b"", b"")
            )
            return header
        signals = (PearlCapiUsefulOpSignal * self.signal_ring_size)()
        count = ctypes.c_int32()
        rc = int(
            self.lib.pearl_capi_useful_op_poll(
                self.handle,
                signals,
                self.signal_ring_size,
                ctypes.byref(count),
            )
        )
        if rc != 0:
            raise RuntimeError(f"pearl_capi_useful_op_poll returned {rc}")
        if count.value <= 0:
            return b""
        for index in range(min(int(count.value), self.signal_ring_size)):
            size = min(int(signals[index].host_signal_header_size), HOST_SIGNAL_HEADER_SIZE)
            if size >= HOST_SIGNAL_HEADER_SIZE:
                header = bytearray(bytes(signals[index].host_signal_header[:size]))
                target_words = tuple(int(word) & 0xFFFFFFFF for word in signals[index].target_words)
                if len(header) >= OFF_TARGET + 32:
                    for word_index, word in enumerate(target_words):
                        struct.pack_into("<I", header, OFF_TARGET + word_index * 4, word)
                claimed_hash = bytes(signals[index].claimed_hash)
                if len(header) >= OFF_CLAIMED_HASH + 32 and any(claimed_hash):
                    header[OFF_CLAIMED_HASH : OFF_CLAIMED_HASH + 32] = claimed_hash
                signal_sequence = int(signals[index].sequence)
                snapshot_slot = int(getattr(signals[index], "snapshot_slot", -1))
                a_hash_m = int(getattr(signals[index], "a_hash_m", 0))
                payable_m = int(getattr(signals[index], "payable_m", 0))
                active_m = int(getattr(signals[index], "active_m", 0))
                job_key = bytes(signals[index].job_key)
                hash_a = bytes(signals[index].hash_a)
                hash_b = bytes(signals[index].hash_b)
                header_bytes = bytes(header)
                meta = (
                    signal_sequence,
                    snapshot_slot,
                    a_hash_m,
                    payable_m,
                    active_m,
                    job_key,
                    hash_a,
                    hash_b,
                    claimed_hash,
                )
                if signal_sequence:
                    self._polled_signal_headers_by_sequence.setdefault(signal_sequence, []).append(
                        header_bytes
                    )
                    self._polled_signal_meta_by_sequence.setdefault(signal_sequence, []).append(meta)
                self._polled_signal_headers.append(header_bytes)
                self._polled_signal_meta.append(meta)
        if sequence is not None:
            queued = self._polled_signal_headers_by_sequence.get(int(sequence))
            if queued:
                header = queued.pop(0)
                meta = self._polled_signal_meta_by_sequence.get(int(sequence), [])
                self._set_last_signal_meta(
                    meta.pop(0) if meta else (int(sequence), -1, 0, 0, 0, b"", b"", b"", b"")
                )
                return header
            return b""
        if not self._polled_signal_headers:
            return b""
        header = self._polled_signal_headers.pop(0)
        self._set_last_signal_meta(
            self._polled_signal_meta.pop(0) if self._polled_signal_meta else (0, -1, 0, 0, 0, b"", b"", b"", b"")
        )
        return header

    def _set_last_signal_meta(
        self,
        meta: tuple[int, int, int, int, int, bytes, bytes, bytes, bytes],
    ) -> None:
        sequence_value, snapshot_slot, a_hash_m, payable_m, active_m, job_key, hash_a, hash_b, claimed_hash = meta
        self._last_signal_sequence = int(sequence_value) or None
        self._last_snapshot_slot = int(snapshot_slot)
        self._last_a_hash_m = int(a_hash_m) if int(a_hash_m) > 0 else None
        self._last_payable_m = int(payable_m) if int(payable_m) > 0 else None
        self._last_active_m = int(active_m) if int(active_m) > 0 else None
        self._last_job_key = bytes(job_key) if len(job_key) == 32 and any(job_key) else None
        self._last_hash_a = bytes(hash_a) if len(hash_a) == 32 and any(hash_a) else None
        self._last_hash_b = bytes(hash_b) if len(hash_b) == 32 and any(hash_b) else None
        self._last_claimed_hash = (
            bytes(claimed_hash) if len(claimed_hash) == 32 and any(claimed_hash) else None
        )

    @property
    def last_signal_sequence(self) -> int | None:
        return self._last_signal_sequence

    @property
    def last_snapshot_slot(self) -> int | None:
        return self._last_snapshot_slot

    @property
    def last_a_hash_m(self) -> int | None:
        return self._last_a_hash_m

    @property
    def last_payable_m(self) -> int | None:
        return self._last_payable_m

    @property
    def last_active_m(self) -> int | None:
        return self._last_active_m

    @property
    def last_job_key(self) -> bytes | None:
        return self._last_job_key

    @property
    def last_hash_a(self) -> bytes | None:
        return self._last_hash_a

    @property
    def last_hash_b(self) -> bytes | None:
        return self._last_hash_b

    @property
    def last_claimed_hash(self) -> bytes | None:
        return self._last_claimed_hash

    @property
    def current_config_bytes(self) -> bytes | None:
        if self._job_state_key is None:
            return None
        return bytes(self._job_state_key[3])

    def copy_a_leaf_cvs(self, byte_count: int) -> bytes | None:
        return self._copy_leaf_cvs(
            byte_count,
            slot_fn_name="pearl_capi_useful_op_copy_a_leaf_cvs_by_slot",
            seq_fn_name="pearl_capi_useful_op_copy_a_leaf_cvs",
            label="a",
        )

    def copy_a_snapshot(self, byte_count: int) -> bytes | None:
        return self._copy_leaf_cvs(
            byte_count,
            slot_fn_name="pearl_capi_useful_op_copy_a_snapshot_by_slot",
            seq_fn_name="pearl_capi_useful_op_copy_a_snapshot",
            label="a_snapshot",
        )

    def copy_b_leaf_cvs(self, byte_count: int) -> bytes | None:
        return self._copy_leaf_cvs(
            byte_count,
            slot_fn_name="pearl_capi_useful_op_copy_b_leaf_cvs_snapshot_by_slot",
            seq_fn_name="pearl_capi_useful_op_copy_b_leaf_cvs_snapshot",
            label="b",
        )

    def _copy_leaf_cvs(
        self,
        byte_count: int,
        *,
        slot_fn_name: str,
        seq_fn_name: str,
        label: str,
    ) -> bytes | None:
        byte_count = int(byte_count)
        sequence = int(self._last_signal_sequence or 0)
        if byte_count <= 0 or sequence <= 0:
            return None
        out = (ctypes.c_uint8 * byte_count)()
        slot = self._last_snapshot_slot
        if slot is not None and int(slot) >= 0 and has_symbol(self.lib, slot_fn_name):
            fn = getattr(self.lib, slot_fn_name)
            rc = int(fn(self.handle, ctypes.c_uint64(sequence), ctypes.c_int32(int(slot)), out, ctypes.c_uint64(byte_count)))
            if rc == 0:
                return bytes(out)
            emit_probe(
                "useful_op_leaf_cvs_snapshot_slot_copy_failed",
                label=label,
                sequence=sequence,
                snapshot_slot=int(slot),
                rc=rc,
                bytes=byte_count,
            )
        if has_symbol(self.lib, seq_fn_name):
            fn = getattr(self.lib, seq_fn_name)
            rc = int(fn(self.handle, ctypes.c_uint64(sequence), out, ctypes.c_uint64(byte_count)))
            if rc == 0:
                return bytes(out)
            emit_probe(
                "useful_op_leaf_cvs_snapshot_copy_failed",
                label=label,
                sequence=sequence,
                rc=rc,
                bytes=byte_count,
            )
        return None

    def memory_stats(self) -> dict[str, int]:
        stats = estimate_useful_op_explicit_device_bytes(m=self.m, n=self.n, k=self.k, r=self.r)
        stats["native_stats_available"] = 0
        if not self.handle.value or not has_symbol(self.lib, "pearl_capi_useful_op_memory_stats"):
            return stats
        native = PearlCapiUsefulOpMemoryStats(
            struct_size=ctypes.sizeof(PearlCapiUsefulOpMemoryStats)
        )
        rc = int(self.lib.pearl_capi_useful_op_memory_stats(self.handle, ctypes.byref(native)))
        if rc != 0:
            stats["native_stats_rc"] = rc
            return stats
        stats.update(
            {
                "native_stats_available": 1,
                "job_state_bytes": int(native.job_state_bytes),
                "signal_device_bytes": int(native.signal_device_bytes),
                "signal_host_bytes": int(native.signal_host_bytes),
                "noise_factor_bytes": int(native.noise_factor_bytes),
                "noised_matrix_bytes": int(native.noised_matrix_bytes),
                "hash_bytes": int(native.hash_bytes),
                "leaf_cv_bytes": int(native.leaf_cv_bytes),
                "roots_bytes": int(native.roots_bytes),
                "accumulator_bytes": int(native.accumulator_bytes),
                "workspace_bytes": int(native.workspace_bytes),
                "b_cache_bytes": int(native.b_cache_bytes),
                "explicit_native_device_bytes": int(native.explicit_device_bytes),
                "native_total_device_bytes": int(native.total_device_bytes),
                "total_device_bytes": int(native.total_device_bytes),
                "total_host_bytes": int(native.total_host_bytes),
                "completed_launches": int(native.completed_launches),
                "hit_signals": int(native.hit_signals),
                "no_hit_signals": int(native.no_hit_signals),
                "overwritten_signals": int(native.overwritten_signals),
            }
        )
        return stats

    def release(self) -> None:
        self.state = "available"

    def destroy(self) -> None:
        if self.handle.value:
            self.lib.pearl_capi_useful_op_destroy(self.handle, self.stream)
            self.handle = ctypes.c_void_p()
        self.state = "released"


def _useful_graph_op_enabled() -> bool:
    return os.getenv("AKOYA_VLLM_USEFUL_OP", "1").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def _graph_op_cache_mode() -> int:
    raw = os.getenv("AKOYA_VLLM_NATIVE_B_CACHE_MODE", "none").strip().lower()
    if raw in {"none", "off", "0"}:
        return BCACHE_MODE_NONE
    if raw in {"factors", "factor", "1", "on", "auto"}:
        return BCACHE_MODE_FACTORS
    if raw in {"materialized", "materialised", "2"}:
        return BCACHE_MODE_MATERIALIZED
    raise ValueError("AKOYA_VLLM_NATIVE_B_CACHE_MODE must be none|factors|materialized")


def _graph_op_signal_ring_size() -> int:
    raw = os.getenv("AKOYA_VLLM_USEFUL_SIGNAL_RING_SIZE", "4096").strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError("AKOYA_VLLM_USEFUL_SIGNAL_RING_SIZE must be an integer") from exc
    if value < 4:
        raise ValueError("AKOYA_VLLM_USEFUL_SIGNAL_RING_SIZE must be >= 4")
    return value


def _graph_op_capacity_dim(name: str, active: int) -> int:
    raw = os.getenv(f"AKOYA_VLLM_GRAPH_ARENA_{name}", "").strip()
    if not raw:
        if name == "M":
            for bucket in (1024, 2176, 4096, 8192):
                if int(active) <= bucket:
                    return bucket
        return int(active)
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"AKOYA_VLLM_GRAPH_ARENA_{name} must be an integer") from exc
    if value < int(active):
        raise ValueError(
            f"AKOYA_VLLM_GRAPH_ARENA_{name}={value} is smaller than active {name.lower()}={active}"
        )
    return value


def _graph_op_capacity_shape(m: int, n: int, k: int) -> tuple[int, int, int]:
    return (
        _graph_op_capacity_dim("M", int(m)),
        _graph_op_capacity_dim("N", int(n)),
        _graph_op_capacity_dim("K", int(k)),
    )


def _graph_job_state_key(
    *,
    job_key: bytes,
    target_words: tuple[int, ...],
    pool_seed: bytes,
    config_bytes: bytes,
    audit_k: int,
) -> GraphJobStateKey:
    return (
        bytes(job_key),
        tuple(int(word) & 0xFFFFFFFF for word in target_words),
        bytes(pool_seed),
        bytes(config_bytes),
        int(audit_k),
    )


def _graph_job_slot_key_from_state(state_key: GraphJobStateKey | None) -> GraphJobSlotKey | None:
    if state_key is None:
        return None
    job_key, _target_words, pool_seed, config_bytes, audit_k = state_key
    return (bytes(job_key), bytes(pool_seed), bytes(config_bytes), int(audit_k))


def _slot_covers(slot: "UsefulGraphOpSlot", *, m: int, n: int, k: int, r: int) -> bool:
    return (
        int(slot.r) == int(r)
        and int(slot.m) >= int(m)
        and int(slot.n) >= int(n)
        and int(slot.k) >= int(k)
    )


def _acquire_graph_op_slot(
    torch,
    lib,
    info,
    *,
    a,
    m: int,
    n: int,
    k: int,
    r: int,
    stream,
    output_m: int | None = None,
    output_row_offset: int = 0,
    out_dtype=None,
    job_state_key: GraphJobStateKey | None = None,
):
    capturing = _is_current_stream_capturing(torch)
    job_slot_key = _graph_job_slot_key_from_state(job_state_key)
    del output_m, output_row_offset, out_dtype
    cache_mode = _graph_op_cache_mode()
    capacity_m, capacity_n, capacity_k = _graph_op_capacity_shape(m, n, k)
    thread_id = threading.get_ident()
    device_key = str(a.device)
    stream_key = int(getattr(stream, "value", 0) or 0)
    key = (
        thread_id,
        device_key,
        stream_key,
        capacity_m,
        capacity_n,
        capacity_k,
        int(r),
        cache_mode,
        job_slot_key,
    )
    with _GRAPH_OP_POOL_LOCK:
        for slot_list in _GRAPH_OP_POOL.values():
            for slot in slot_list:
                if (
                    slot.key[0] == thread_id
                    and slot.key[1] == device_key
                    and slot.key[2] == stream_key
                    and slot.key[6] == int(r)
                    and slot.key[7] == cache_mode
                    and slot.key[8] == job_slot_key
                    and _slot_covers(slot, m=m, n=n, k=k, r=r)
                    and slot.state in {"available", "persistent_poll"}
                ):
                    slot.state = "in_use"
                    return slot
        for slot in _GRAPH_OP_POOL.get(key, ()):
            if slot.state in {"available", "persistent_poll"} and _slot_covers(
                slot, m=m, n=n, k=k, r=r
            ):
                slot.state = "in_use"
                return slot
        if not capturing and job_slot_key is not None:
            for slot_list in _GRAPH_OP_POOL.values():
                for template in slot_list:
                    if (
                        template.key[0] == thread_id
                        and template.key[1] == device_key
                        and template.key[2] == stream_key
                        and template.key[6] == int(r)
                        and template.key[7] == cache_mode
                        and template.key[8] != job_slot_key
                        and _slot_covers(template, m=m, n=n, k=k, r=r)
                    ):
                        cloned_key = (
                            thread_id,
                            device_key,
                            stream_key,
                            int(template.m),
                            int(template.n),
                            int(template.k),
                            int(r),
                            cache_mode,
                            job_slot_key,
                        )
                        slot = UsefulGraphOpSlot(
                            torch=torch,
                            lib=lib,
                            info=info,
                            key=cloned_key,
                            m=int(template.m),
                            n=int(template.n),
                            k=int(template.k),
                            r=r,
                            device_id=_device_id(torch, a.device),
                            device=a.device,
                            cache_mode=cache_mode,
                            stream=stream,
                        )
                        slot.state = "in_use"
                        _GRAPH_OP_POOL.setdefault(cloned_key, []).append(slot)
                        emit_probe(
                            "useful_op_job_scoped_slot_cloned",
                            key=list(cloned_key[:8]),
                            state_key_hash=hash(job_state_key),
                            slot_key_hash=hash(job_slot_key),
                            template_slot_key_hash=hash(template.key[8]),
                        )
                        return slot
        if capturing and job_slot_key is not None:
            for slot_list in _GRAPH_OP_POOL.values():
                for slot in slot_list:
                    if (
                        slot.key[0] == thread_id
                        and slot.key[1] == device_key
                        and slot.key[6] == int(r)
                        and slot.key[7] == cache_mode
                        and slot.key[8] == job_slot_key
                        and _slot_covers(slot, m=m, n=n, k=k, r=r)
                        and slot.state in {"available", "persistent_poll"}
                    ):
                        slot.stream = stream
                        slot.state = "in_use"
                        emit_probe(
                            "useful_op_capture_stream_rebound",
                            key=list(slot.key[:8]),
                            from_stream=slot.key[2],
                            to_stream=stream_key,
                            state_key_hash=hash(job_state_key),
                        )
                        return slot
        if capturing:
            raise RuntimeError(
                "useful-op graph slot cache miss during CUDA graph capture "
                f"for active=({m},{n},{k},r{r}) "
                f"capacity=({capacity_m},{capacity_n},{capacity_k},r{r})"
            )
        slot = UsefulGraphOpSlot(
            torch=torch,
            lib=lib,
            info=info,
            key=key,
            m=capacity_m,
            n=capacity_n,
            k=capacity_k,
            r=r,
            device_id=_device_id(torch, a.device),
            device=a.device,
            cache_mode=cache_mode,
            stream=stream,
        )
        slot.state = "in_use"
        _GRAPH_OP_POOL.setdefault(key, []).append(slot)
        return slot


def ensure_useful_graph_op_handle(
    *,
    torch,
    a,
    m: int,
    n: int,
    k: int,
    r: int,
    job_key: bytes,
    target_words: tuple[int, ...],
    pool_seed: bytes,
    config_bytes: bytes,
    audit_k: int,
) -> dict[str, int]:
    """Create/update the graph-safe useful-op handle without launching it.

    This is intentionally a diagnostic helper. It lets memory runs isolate the
    cost of stable useful-op resources from the cost of graph-capturing the
    useful launch itself.
    """
    info, lib = load_default_gemm_capi()
    if not getattr(info, "has_useful_op", False):
        raise RuntimeError(f"{info.path} does not export graph-safe useful-op symbols")
    stream = ctypes.c_void_p(int(torch.cuda.current_stream(a.device).cuda_stream))
    state_key = _graph_job_state_key(
        job_key=job_key,
        target_words=target_words,
        pool_seed=pool_seed,
        config_bytes=config_bytes,
        audit_k=audit_k,
    )
    slot = _acquire_graph_op_slot(
        torch,
        lib,
        info,
        a=a,
        m=int(m),
        n=int(n),
        k=int(k),
        r=int(r),
        stream=stream,
        job_state_key=state_key,
    )
    try:
        slot.update_job(
            job_key=bytes(job_key),
            target_words=tuple(int(word) & 0xFFFFFFFF for word in target_words),
            pool_seed=bytes(pool_seed),
            config_bytes=bytes(config_bytes),
            audit_k=int(audit_k),
        )
        return slot.memory_stats()
    finally:
        slot.release()


def ensure_useful_graph_op_output(
    *,
    torch,
    a,
    m: int,
    n: int,
    k: int,
    r: int,
    job_key: bytes,
    target_words: tuple[int, ...],
    pool_seed: bytes,
    config_bytes: bytes,
    audit_k: int,
    output_m: int,
    output_row_offset: int,
    out_dtype,
) -> tuple[object, dict[str, int]]:
    """Create/update a useful-op slot and return a PyTorch-owned output tensor.

    Diagnostic-only helper for isolating CUDA graph memory caused by returning
    useful-op output storage, without launching the native useful kernels.
    """
    info, lib = load_default_gemm_capi()
    if not getattr(info, "has_useful_op", False):
        raise RuntimeError(f"{info.path} does not export graph-safe useful-op symbols")
    stream = ctypes.c_void_p(int(torch.cuda.current_stream(a.device).cuda_stream))
    state_key = _graph_job_state_key(
        job_key=job_key,
        target_words=target_words,
        pool_seed=pool_seed,
        config_bytes=config_bytes,
        audit_k=audit_k,
    )
    slot = _acquire_graph_op_slot(
        torch,
        lib,
        info,
        a=a,
        m=int(m),
        n=int(n),
        k=int(k),
        r=int(r),
        stream=stream,
        output_m=int(output_m),
        output_row_offset=int(output_row_offset),
        out_dtype=out_dtype,
        job_state_key=state_key,
    )
    output = torch.empty((int(output_m), int(n)), device=a.device, dtype=out_dtype)
    slot.update_job(
        job_key=bytes(job_key),
        target_words=tuple(int(word) & 0xFFFFFFFF for word in target_words),
        pool_seed=bytes(pool_seed),
        config_bytes=bytes(config_bytes),
        audit_k=int(audit_k),
    )
    slot.state = "persistent_poll"
    return output, slot.memory_stats()


def _ptr(tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(int(tensor.data_ptr()))


def _null_or_ptr(tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(0) if tensor is None else _ptr(tensor)


def _device_id(torch, device) -> int:
    if getattr(device, "index", None) is not None:
        return int(device.index)
    return int(torch.cuda.current_device())


def _output_dtype_code(torch, out_dtype) -> int:
    if out_dtype == getattr(torch, "bfloat16", None) or str(out_dtype) in {
        "torch.bfloat16",
        "bfloat16",
    }:
        return OUTPUT_DTYPE_BF16
    if out_dtype == getattr(torch, "float16", None) or str(out_dtype) in {
        "torch.float16",
        "float16",
        "half",
    }:
        return OUTPUT_DTYPE_F16
    if out_dtype == getattr(torch, "float32", None) or str(out_dtype) in {
        "torch.float32",
        "float32",
        "float",
    }:
        return OUTPUT_DTYPE_F32
    raise TypeError(f"unsupported useful-op output dtype: {out_dtype!r}")


def _next_graph_op_sequence() -> int:
    global _GRAPH_OP_SEQUENCE
    with _GRAPH_OP_POOL_LOCK:
        _GRAPH_OP_SEQUENCE += 1
        return _GRAPH_OP_SEQUENCE


def _is_current_stream_capturing(torch) -> bool:
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


def _zero_i8(torch, shape: tuple[int, ...], device):
    return torch.zeros(shape, device=device, dtype=torch.int8)


def _zero_f16(torch, shape: tuple[int, ...], device):
    return torch.zeros(shape, device=device, dtype=torch.float16)


def _scale_i32(torch, c_i32, scale_a, scale_b, out_dtype):
    out = c_i32.to(torch.float32)
    if scale_a.ndim == 0:
        out = out * scale_a.to(torch.float32)
    else:
        out = out * scale_a.to(torch.float32).reshape(-1, 1)
    if scale_b.ndim == 0:
        out = out * scale_b.to(torch.float32)
    else:
        out = out * scale_b.to(torch.float32).reshape(1, -1)
    return out.to(out_dtype)


def _u32_words_tensor(torch, words: tuple[int, ...], device):
    if len(words) != 8:
        raise ValueError("PoW target must contain exactly 8 u32 words")
    raw = np.array([word & 0xFFFFFFFF for word in words], dtype=np.uint32).view(np.int32)
    return torch.from_numpy(raw.copy()).to(device=device)


def _bytes_as_u32_words_tensor(torch, value: bytes, device):
    if len(value) != 32:
        raise ValueError("PoW key must be 32 bytes")
    raw = np.frombuffer(value, dtype=np.uint32).copy().view(np.int32)
    return torch.from_numpy(raw).to(device=device)


def _noise_tensor_ptr(b_noise_tensors, name: str, fallback) -> ctypes.c_void_p:
    if b_noise_tensors is None:
        return _ptr(fallback)
    tensor = getattr(b_noise_tensors, name, None)
    return _ptr(tensor if tensor is not None else fallback)


def _native_b_hash_cache_enabled() -> bool:
    raw = os.getenv("AKOYA_VLLM_B_HASH_CACHE", "auto").strip().lower()
    if raw in {"auto", "on", "1", "true", "yes", "enabled"}:
        return True
    if raw in {"off", "0", "false", "no", "disabled", "none"}:
        return False
    raise ValueError("AKOYA_VLLM_B_HASH_CACHE must be auto/on/off")


def _native_b_hash_cache_max_bytes() -> int:
    raw = os.getenv("AKOYA_VLLM_B_HASH_CACHE_MAX_BYTES", "0").strip()
    return int(raw or "0")


def _get_native_b_hash_cache(torch, lib, device, stream) -> ctypes.c_void_p | None:
    if not _native_b_hash_cache_enabled():
        return None
    if not has_symbol(lib, "pearl_capi_useful_b_cache_create"):
        raise RuntimeError("native library does not export useful BHash cache symbols")
    max_bytes = _native_b_hash_cache_max_bytes()
    key = (threading.get_ident(), str(device), int(BCACHE_MODE_FACTORS), max_bytes)
    cached = _B_HASH_CACHE_HANDLES.get(key)
    if cached is not None:
        return cached
    with _B_HASH_CACHE_LOCK:
        cached = _B_HASH_CACHE_HANDLES.get(key)
        if cached is not None:
            return cached
        handle = ctypes.c_void_p()
        rc = int(
            lib.pearl_capi_useful_b_cache_create(
                int(BCACHE_MODE_FACTORS),
                int(max_bytes),
                ctypes.byref(handle),
                stream,
            )
        )
        if rc != 0:
            raise RuntimeError(f"pearl_capi_useful_b_cache_create returned {rc}")
        _B_HASH_CACHE_HANDLES[key] = handle
        return handle


def _native_b_hash_cache_stats(lib, handle: ctypes.c_void_p | None) -> dict[str, int | str]:
    if handle is None or not handle.value or not has_symbol(lib, "pearl_capi_useful_b_cache_stats"):
        return {
            "mode": B_HASH_CACHE_MODE_NAME if _native_b_hash_cache_enabled() else "off",
            "hits": 0,
            "misses": 0,
            "evictions": 0,
            "entries": 0,
            "bytes": 0,
        }
    stats = PearlCapiUsefulBCacheStats()
    rc = int(lib.pearl_capi_useful_b_cache_stats(handle, ctypes.byref(stats)))
    if rc != 0:
        raise RuntimeError(f"pearl_capi_useful_b_cache_stats returned {rc}")
    return {
        "mode": B_HASH_CACHE_MODE_NAME,
        "hits": int(stats.hits),
        "misses": int(stats.misses),
        "evictions": int(stats.evictions),
        "entries": int(stats.entries),
        "bytes": int(stats.bytes),
    }


def _sync_native_signal_enabled() -> bool:
    return os.getenv("AKOYA_VLLM_SYNC_NATIVE_SIGNAL", "").lower() in {"1", "true", "yes"}


def _debug_native_hash_verify_enabled() -> bool:
    return os.getenv("AKOYA_VLLM_DEBUG_VERIFY_NATIVE_HASH", "").lower() in {"1", "true", "yes"}


def _generate_a_noise(lib, buffers: _UsefulCapiBuffers, *, r: int, m: int, n: int, k: int, pow_key_t, stream) -> None:
    if not has_symbol(lib, "pearl_capi_noise_gen"):
        raise RuntimeError("native library does not export pearl_capi_noise_gen")
    rc = int(
        lib.pearl_capi_noise_gen(
            r,
            m,
            n,
            k,
            _ptr(buffers.eal),
            _ptr(buffers.eal_f16),
            _ptr(buffers.ear_r_major),
            _ptr(buffers.ear_k_major),
            None,
            None,
            None,
            None,
            _ptr(pow_key_t),
            None,
            stream,
        )
    )
    if rc != 0:
        raise RuntimeError(f"pearl_capi_noise_gen(A) returned {rc}")


def validate_useful_shape(m: int, n: int, k: int, r: int) -> None:
    if m <= 0 or n <= 0 or m > (1 << 24) or n > (1 << 24):
        raise ValueError("useful CAPI shape must satisfy 0 < m,n <= 2^24")
    if r not in {32, 64, 128, 256, 512, 1024}:
        raise ValueError("useful CAPI rank must be in {32,64,128,256,512,1024}")
    if k <= 0 or k > (1 << 16) or k % 64 != 0:
        raise ValueError("useful CAPI k must satisfy 0 < k <= 2^16 and k%64=0")
    if k < 16 * r or k > 4 * r * r:
        raise ValueError("useful CAPI k must satisfy 16r <= k <= 4r^2")


def _slot_key(a, m: int, n: int, k: int, r: int, stream) -> tuple[object, ...]:
    return (
        str(a.device),
        int(getattr(stream, "value", 0) or 0),
        int(m),
        int(n),
        int(k),
        int(r),
    )


def _alloc_workspace(lib, m: int, n: int, k: int, r: int, stream) -> ctypes.c_void_p | None:
    if not has_symbol(lib, "pearl_capi_workspace_alloc"):
        return None
    workspace = ctypes.c_void_p()
    rc = int(
        lib.pearl_capi_workspace_alloc(
            m,
            n,
            k,
            r,
            1,
            0,
            ctypes.byref(workspace),
            stream,
        )
    )
    if rc != 0:
        raise RuntimeError(f"pearl_capi_workspace_alloc returned {rc}")
    return workspace if workspace.value else None


def _free_workspace(lib, workspace: ctypes.c_void_p | None, stream) -> None:
    if workspace is None or not workspace.value or not has_symbol(lib, "pearl_capi_workspace_free"):
        return
    lib.pearl_capi_workspace_free(workspace, stream)


def _create_slot(
    torch,
    lib,
    *,
    pool: UsefulCapiSlotPool,
    key: tuple[object, ...],
    device_key: str,
    a,
    m: int,
    n: int,
    k: int,
    r: int,
    stream,
    overflow: bool,
) -> UsefulCapiSlot:
    sync_size = int(lib.pearl_capi_get_host_signal_sync_size())
    header_size = int(lib.pearl_capi_get_host_signal_header_size())
    if sync_size <= 0:
        raise RuntimeError(f"invalid native host signal sync size: {sync_size}")
    if header_size <= 0:
        raise RuntimeError(f"invalid native host signal header size: {header_size}")
    buffers = _UsefulCapiBuffers(
        m=m,
        n=n,
        k=k,
        r=r,
        device=a.device,
        c_i32=torch.empty((m, n), device=a.device, dtype=torch.int32),
        eal=torch.empty((m, r), device=a.device, dtype=torch.int8),
        eal_f16=torch.empty((m, r), device=a.device, dtype=torch.float16),
        ebr=torch.empty((n, r), device=a.device, dtype=torch.int8),
        ebr_f16=torch.empty((n, r), device=a.device, dtype=torch.float16),
        ear_r_major=torch.empty((k, r), device=a.device, dtype=torch.int8),
        ebl_r_major=torch.empty((k, r), device=a.device, dtype=torch.int8),
        ear_k_major=torch.empty((r, k), device=a.device, dtype=torch.int8),
        ebl_k_major=torch.empty((r, k), device=a.device, dtype=torch.int8),
        ax_ebl=torch.empty((m, r), device=a.device, dtype=torch.float16),
        ear_x_bpeb=torch.empty((n, r), device=a.device, dtype=torch.float16),
        ap_ea=torch.empty((m, k), device=a.device, dtype=torch.int8),
        bpeb=torch.empty((n, k), device=a.device, dtype=torch.int8),
        host_signal_header_size=header_size,
        workspace=_alloc_workspace(lib, m, n, k, r, stream),
    )
    return UsefulCapiSlot(
        pool=pool,
        key=key,
        device_key=device_key,
        lib=lib,
        stream=stream,
        buffers=buffers,
        host_signal_sync=torch.empty((sync_size,), device=a.device, dtype=torch.uint8),
        host_signal_header=torch.empty(
            (header_size,),
            device="cpu",
            dtype=torch.uint8,
            pin_memory=True,
        ),
        overflow=overflow,
    )


def useful_gemm_adapted(
    *,
    torch,
    a,
    b_t,
    scale_a,
    scale_b,
    out_dtype,
    adapter_context: AdapterContext,
    adapter_q: int = 8,
    adapter: AdapterSpec | None = None,
    b_star_t_override=None,
    noise_rank: int = 64,
    pow_target_words: tuple[int, ...] | None = None,
    pow_target_tensor=None,
    pow_key: bytes | None = None,
    pow_key_tensor=None,
    native_job_key_tensor=None,
    native_b_hash_tensor=None,
    native_a_hash_tensor=None,
    native_a_leaf_cvs_tensor=None,
    native_b_leaf_cvs_tensor=None,
    native_hash_roots_tensor=None,
    native_commit_b_tensor=None,
    native_a_hash_m: int = 0,
    native_job_key: bytes | None = None,
    native_pool_seed: bytes | None = None,
    native_config_bytes: bytes | None = None,
    native_audit_k: int = 1,
    native_output_m: int = 0,
    native_output_row_offset: int = 0,
    force_pow_hit: bool = False,
    b_pow_t_override=None,
    b_noise_tensors=None,
) -> UsefulGemmResult:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for useful CAPI GEMM")
    if a.dtype != torch.int8 or b_t.dtype != torch.int8:
        raise TypeError(f"A and B must be torch.int8, got {a.dtype} and {b_t.dtype}")
    if a.device.type != "cuda" or b_t.device.type != "cuda":
        raise TypeError("A and B must be CUDA tensors")

    m, k = a.shape
    n = b_t.shape[0]
    if b_t.shape[1] != k:
        raise ValueError(f"A/B common dimension mismatch: {k} != {b_t.shape[1]}")
    validate_useful_shape(m, n, k, noise_rank)

    try:
        info, lib = load_default_gemm_capi()
    except NativeLibraryError as exc:
        raise RuntimeError(str(exc)) from exc
    if not info.supports_current_sm:
        raise RuntimeError(f"{info.path} does not support current GPU {info.gpu.sm}")
    if not has_symbol(lib, "pearl_capi_noisy_gemm_useful"):
        raise RuntimeError(f"{info.path} does not export pearl_capi_noisy_gemm_useful")

    a_c = a.contiguous()
    scale_a_c = scale_a.contiguous()
    scale_b_c = scale_b.contiguous()
    if adapter is None and b_star_t_override is not None:
        adapter = AdapterSpec(
            context=adapter_context,
            b_shape=(int(b_t.shape[1]), int(b_t.shape[0])),
            k_indices=(),
            deltas=np.zeros((0, int(b_t.shape[0])), dtype=np.int8),
        )
    if adapter is None or b_star_t_override is None:
        b_model = b_t.detach().cpu().numpy().astype(np.int8).T.copy()
        adapter = derive_adapter(adapter_context, b_model, q=adapter_q)
        b_star = apply_adapter(b_model, adapter)
        b_star_t = torch.from_numpy(np.ascontiguousarray(b_star.T)).to(device=b_t.device).contiguous()
    else:
        b_star_t = b_star_t_override.contiguous()
    b_pow_t = b_pow_t_override.contiguous() if b_pow_t_override is not None else None

    stream = ctypes.c_void_p(int(torch.cuda.current_stream(a.device).cuda_stream))
    if (
        _useful_graph_op_enabled()
        and getattr(info, "has_useful_op", False)
        and native_job_key is not None
        and native_pool_seed is not None
        and native_config_bytes is not None
        and pow_target_words is not None
        and not force_pow_hit
        and b_pow_t_override is None
        and b_noise_tensors is None
        and not adapter.k_indices
    ):
        graph_slot: UsefulGraphOpSlot | None = None
        try:
            graph_state_key = _graph_job_state_key(
                job_key=bytes(native_job_key),
                target_words=tuple(int(word) & 0xFFFFFFFF for word in pow_target_words),
                pool_seed=bytes(native_pool_seed),
                config_bytes=bytes(native_config_bytes),
                audit_k=int(native_audit_k),
            )
            graph_slot = _acquire_graph_op_slot(
                torch,
                lib,
                info,
                a=a_c,
                m=m,
                n=n,
                k=k,
                r=noise_rank,
                stream=stream,
                output_m=int(native_output_m or m),
                output_row_offset=int(native_output_row_offset),
                out_dtype=out_dtype,
                job_state_key=graph_state_key,
            )
            graph_slot.update_job(
                job_key=bytes(native_job_key),
                target_words=tuple(int(word) & 0xFFFFFFFF for word in pow_target_words),
                pool_seed=bytes(native_pool_seed),
                config_bytes=bytes(native_config_bytes),
                audit_k=int(native_audit_k),
            )
            output_m_int = int(native_output_m or m)
            output_row_offset_int = int(native_output_row_offset)
            final_output = torch.empty((output_m_int, n), device=a.device, dtype=out_dtype)
            sequence = _next_graph_op_sequence()
            final_output = graph_slot.launch(
                a=a_c,
                b_t=b_star_t,
                scale_a=scale_a_c,
                scale_b=scale_b_c,
                output=final_output,
                a_hash_m=int(native_a_hash_m or m),
                output_m=output_m_int,
                output_row_offset=output_row_offset_int,
                out_dtype=out_dtype,
                sequence=sequence,
            )
            graph_capture = _is_current_stream_capturing(torch)
            if _sync_native_signal_enabled() or _debug_native_hash_verify_enabled():
                signal_event = torch.cuda.Event(blocking=False)
                signal_event.record(torch.cuda.current_stream(a.device))
                signal_event.synchronize()
                header_bytes = graph_slot.poll_signal_header(sequence)
                tile = extract_triggered_tile(header_bytes)
                signal_event_result = None
                graph_slot.release()
                result_slot = None
            else:
                header_bytes = b""
                tile = None
                signal_event_result = None
                result_slot = graph_slot
                graph_slot.state = "persistent_poll"
            return UsefulGemmResult(
                c_i32=None,
                scaled=final_output,
                adapter=adapter,
                b_star_t=b_star_t,
                b_pow_t=b_star_t,
                b_hash_tensor=None,
                b_leaf_cvs_tensor=None,
                b_hash_cache_stats={
                    "mode": "useful_op",
                    "hits": 0,
                    "misses": 0,
                    "evictions": 0,
                    "entries": 0,
                    "bytes": 0,
                },
                ap_ea=a_c,
                native_pow_signal=tile is not None,
                row_indices=tile.row_indices if tile is not None else (),
                col_indices=tile.col_indices if tile is not None else (),
                register_pairs=tile.register_pairs if tile is not None else (),
                num_registers=tile.num_registers if tile is not None else 0,
                tile_row=tile.tile_row if tile is not None else -1,
                tile_col=tile.tile_col if tile is not None else -1,
                target_words=tile.target_words if tile is not None else (),
                host_signal_header=header_bytes,
                signal_event=signal_event_result,
                signal_header_tensor=None,
                signal_sync_tensor=None,
                slot=result_slot,
                native_library=str(info.path),
                signal_poller=(
                    (lambda slot=graph_slot: slot.poll_signal_header())
                    if result_slot is not None
                    else None
                ),
                graph_signal_persistent=result_slot is not None,
                graph_signal_key=(
                    (graph_slot.handle.value, "completion_ring")
                    if result_slot is not None
                    else None
                ),
                graph_capture=graph_capture,
                output_is_final=True,
            )
        except Exception:
            if graph_slot is not None:
                graph_slot.release()
            raise

    slot: UsefulCapiSlot | None = None
    try:
        slot = _SLOT_POOL.acquire(torch, lib, a=a, m=m, n=n, k=k, r=noise_rank, stream=stream)
        buffers = slot.buffers
        if b_pow_t is None:
            b_pow_t = buffers.bpeb
        native_b_cache = _get_native_b_hash_cache(torch, lib, a.device, stream)
        host_signal_sync = slot.host_signal_sync
        host_signal_header = slot.host_signal_header

        if pow_target_tensor is not None:
            pow_target = pow_target_tensor.contiguous()
        elif pow_target_words is not None:
            pow_target = _u32_words_tensor(torch, pow_target_words, a.device)
        else:
            pow_target = torch.empty((8,), device=a.device, dtype=torch.int32)
        if force_pow_hit:
            pow_target.fill_(-1)
        elif pow_target_words is None:
            pow_target.zero_()
        native_prepare = native_job_key_tensor is not None or native_b_hash_tensor is not None
        if native_prepare:
            required = {
                "native_job_key_tensor": native_job_key_tensor,
                "native_b_hash_tensor": native_b_hash_tensor,
                "native_a_hash_tensor": native_a_hash_tensor,
                "pow_key_tensor": pow_key_tensor,
                "native_hash_roots_tensor": native_hash_roots_tensor,
                "native_commit_b_tensor": native_commit_b_tensor,
            }
            missing = [name for name, value in required.items() if value is None]
            if missing:
                raise ValueError(f"native useful prepare is missing required tensors: {', '.join(missing)}")
            pow_key_t = pow_key_tensor.contiguous()
            native_key_t = native_job_key_tensor.contiguous()
            native_b_hash_t = native_b_hash_tensor.contiguous()
            native_a_hash_t = native_a_hash_tensor.contiguous()
            native_hash_roots_t = native_hash_roots_tensor.contiguous()
            native_commit_b_t = native_commit_b_tensor.contiguous()
            native_a_leaf_cvs_t = (
                native_a_leaf_cvs_tensor.contiguous() if native_a_leaf_cvs_tensor is not None else None
            )
            native_b_leaf_cvs_t = (
                native_b_leaf_cvs_tensor.contiguous() if native_b_leaf_cvs_tensor is not None else None
            )
        else:
            native_key_t = None
            native_b_hash_t = None
            native_a_hash_t = None
            native_hash_roots_t = None
            native_commit_b_t = None
            native_a_leaf_cvs_t = None
            native_b_leaf_cvs_t = None
            if pow_key_tensor is not None:
                pow_key_t = pow_key_tensor.contiguous()
            elif pow_key is not None:
                pow_key_t = _bytes_as_u32_words_tensor(torch, pow_key, a.device)
            else:
                pow_key_t = torch.zeros((8,), device=a.device, dtype=torch.int32)
            _generate_a_noise(
                lib,
                buffers,
                r=noise_rank,
                m=m,
                n=n,
                k=k,
                pow_key_t=pow_key_t,
                stream=stream,
            )

        params = PearlCapiNoisyGemmParams(
            m=m,
            n=n,
            k=k,
            r=noise_rank,
            bM=128,
            bN=256,
            bK=128,
            cM=1,
            cN=1,
            A=_ptr(a_c),
            B=_ptr(b_star_t),
            EAL=_ptr(buffers.eal),
            EAL_fp16=_ptr(buffers.eal_f16),
            EBR=_noise_tensor_ptr(b_noise_tensors, "ebr", buffers.ebr),
            EBR_fp16=_noise_tensor_ptr(b_noise_tensors, "ebr_f16", buffers.ebr_f16),
            EAR_R_major=_ptr(buffers.ear_r_major),
            EBL_R_major=_noise_tensor_ptr(b_noise_tensors, "ebl_r_major", buffers.ebl_r_major),
            EAR_K_major=_ptr(buffers.ear_k_major),
            EBL_K_major=_noise_tensor_ptr(b_noise_tensors, "ebl_k_major", buffers.ebl_k_major),
            AxEBL_fp16=_ptr(buffers.ax_ebl),
            EARxBpEB_fp16=_noise_tensor_ptr(b_noise_tensors, "ear_x_bpeb", buffers.ear_x_bpeb),
            ApEA=_ptr(buffers.ap_ea),
            BpEB=_ptr(b_pow_t),
            A_scales=_ptr(scale_a_c),
            B_scales=_ptr(scale_b_c),
            C=_ptr(buffers.c_i32),
            host_signal_header_pinned=ctypes.c_void_p(int(host_signal_header.data_ptr())),
            host_signal_sync=_ptr(host_signal_sync),
            pow_target=_ptr(pow_target),
            pow_key=_ptr(pow_key_t),
            workspace=buffers.workspace,
            a_hash_m=int(native_a_hash_m or m),
            th_num_blocks=0,
            th_threads=TENSOR_HASH_THREADS,
            th_stages=TENSOR_HASH_STAGES,
            th_leaves=TENSOR_HASH_LEAVES,
            device_id=_device_id(torch, a.device),
            Key=_null_or_ptr(native_key_t),
            AHash=_null_or_ptr(native_a_hash_t),
            BHash=_null_or_ptr(native_b_hash_t),
            Roots=_null_or_ptr(native_hash_roots_t),
            ALeafCvs=_null_or_ptr(native_a_leaf_cvs_t),
            CommitA=_ptr(pow_key_t) if native_prepare else ctypes.c_void_p(0),
            CommitB=_null_or_ptr(native_commit_b_t),
            UsefulBCache=native_b_cache if native_prepare else ctypes.c_void_p(0),
            BLeafCvs=_null_or_ptr(native_b_leaf_cvs_t),
        )

        rc = int(lib.pearl_capi_noisy_gemm_useful(ctypes.byref(params), stream))
        if rc != 0:
            raise RuntimeError(f"pearl_capi_noisy_gemm_useful returned {rc}")

        scaled = _scale_i32(torch, buffers.c_i32, scale_a, scale_b, out_dtype)
        signal_event = torch.cuda.Event(blocking=False)
        signal_event.record(torch.cuda.current_stream(a.device))
        if force_pow_hit or _sync_native_signal_enabled() or _debug_native_hash_verify_enabled():
            signal_event.synchronize()
            header_bytes = host_signal_header.numpy().tobytes()
            tile = extract_triggered_tile(header_bytes)
            signal_header_tensor = None
            signal_event_result = None
        else:
            header_bytes = b""
            tile = None
            signal_header_tensor = host_signal_header
            signal_event_result = signal_event
            slot.mark_pending()
        return UsefulGemmResult(
            c_i32=buffers.c_i32,
            scaled=scaled,
            adapter=adapter,
            b_star_t=b_star_t,
            b_pow_t=b_pow_t,
            b_hash_tensor=native_b_hash_t if native_prepare else None,
            b_leaf_cvs_tensor=native_b_leaf_cvs_t if native_prepare else None,
            b_hash_cache_stats=_native_b_hash_cache_stats(lib, native_b_cache),
            ap_ea=buffers.ap_ea,
            native_pow_signal=tile is not None,
            row_indices=tile.row_indices if tile is not None else (),
            col_indices=tile.col_indices if tile is not None else (),
            register_pairs=tile.register_pairs if tile is not None else (),
            num_registers=tile.num_registers if tile is not None else 0,
            tile_row=tile.tile_row if tile is not None else -1,
            tile_col=tile.tile_col if tile is not None else -1,
            target_words=tile.target_words if tile is not None else (),
            host_signal_header=header_bytes,
            signal_event=signal_event_result,
            signal_header_tensor=signal_header_tensor,
            signal_sync_tensor=host_signal_sync if signal_event_result is not None else None,
            slot=slot,
            native_library=str(info.path),
        )
    except Exception:
        if slot is not None:
            try:
                torch.cuda.current_stream(a.device).synchronize()
            except Exception:
                pass
            slot.release()
        raise
