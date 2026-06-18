from __future__ import annotations

import logging
import os
import queue
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from akoya_vllm_miner.consensus.share import PoolContext
from akoya_vllm_miner.pool.wire_share import (
    build_moe_useful_wire_share_from_b_leaf_cvs,
    build_useful_wire_share,
    build_useful_wire_share_from_leaf_cvs,
    target_to_u32_words,
)
from akoya_vllm_miner.runtime.candidate import UsefulShareCandidate
from akoya_vllm_miner.runtime.ipc import CoordinatorEndpoint, b64, connect, read_message, send_message, unb64
from akoya_vllm_miner.runtime.probe import emit_probe


LOG = logging.getLogger(__name__)


def _bool_env(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _claimed_hash_override(candidate: UsefulShareCandidate) -> bytes | None:
    if not _bool_env("AKOYA_VLLM_USE_NATIVE_CLAIMED_HASH", False):
        return None
    return candidate.native_data_hash


def _strict_native_roots() -> bool:
    return _bool_env("AKOYA_VLLM_STRICT_NATIVE_ROOTS", True)


@dataclass(frozen=True)
class WorkerJobSnapshot:
    job_id: bytes
    sigma: bytes
    target_nbits: int
    network_target_nbits: int
    block_height: int
    pool_seed: bytes
    audit_k: int
    adapter_seed: bytes
    adapter_version: int
    adapter_q: int
    pool_id: bytes
    moe_e: int = 0
    moe_top_k: int = 0
    mining_enabled: bool = True
    share_submission_enabled: bool = True

    @classmethod
    def from_ipc(cls, data: dict[str, Any]) -> WorkerJobSnapshot:
        pool_seed_value = data.get("pool_seed", data.get("b_seed"))
        if pool_seed_value is None:
            raise KeyError("pool_seed")
        return cls(
            job_id=unb64(data["job_id"]),
            sigma=unb64(data["sigma"]),
            target_nbits=int(data["target_nbits"]),
            network_target_nbits=int(data["network_target_nbits"]),
            block_height=int(data["block_height"]),
            pool_seed=unb64(pool_seed_value),
            audit_k=int(data["audit_k"]),
            adapter_seed=unb64(data["adapter_seed"]),
            adapter_version=int(data["adapter_version"]),
            adapter_q=int(data["adapter_q"]),
            pool_id=unb64(data["pool_id"]),
            moe_e=int(data.get("moe_e", 0)),
            moe_top_k=int(data.get("moe_top_k", 0)),
            mining_enabled=bool(data.get("mining_enabled", True)),
            share_submission_enabled=bool(
                data.get("share_submission_enabled", data.get("mining_enabled", True))
            ),
        )

    def pool_context(self) -> PoolContext:
        return PoolContext(
            pool_id=self.pool_id.hex(),
            job_id=self.job_id.hex(),
            adapter_seed=self.adapter_seed,
            pool_seed=self.pool_seed,
        )


@dataclass(frozen=True)
class QueuedShareCandidate:
    candidate: UsefulShareCandidate
    job: WorkerJobSnapshot
    rank: int
    local_rank: int
    cuda_device: str
    queued_at: float = 0.0


class AkoyaWorkerRuntime:
    def __init__(self, endpoint: CoordinatorEndpoint) -> None:
        self.endpoint = endpoint
        self.rank = _int_env("RANK", _int_env("VLLM_RANK", 0))
        self.local_rank = _int_env("LOCAL_RANK", _int_env("VLLM_LOCAL_RANK", self.rank))
        self.cuda_device = os.getenv("CUDA_VISIBLE_DEVICES", str(self.local_rank))
        self._job_lock = threading.Lock()
        self._current_job: WorkerJobSnapshot | None = None
        self._last_job_refresh = 0.0
        self._job_refresh_interval = _seconds_from_ms_env("AKOYA_VLLM_JOB_REFRESH_INTERVAL_MS", 25.0)
        self._job_refresh_empty_interval = _seconds_from_ms_env("AKOYA_VLLM_JOB_REFRESH_EMPTY_MS", 100.0)
        self._queue: queue.Queue[QueuedShareCandidate | None] = queue.Queue(maxsize=16)
        self._control_ipc_lock = threading.Lock()
        self._control_ipc_sock: Any | None = None
        self._control_ipc_file: Any | None = None
        self._submit_ipc_lock = threading.Lock()
        self._submit_ipc_sock: Any | None = None
        self._submit_ipc_file: Any | None = None
        self._stopped = threading.Event()
        self._thread = threading.Thread(
            target=self._submit_loop,
            name="akoya-worker-share-submit",
            daemon=True,
        )
        self._thread.start()
        self._job_thread = threading.Thread(
            target=self._job_refresh_loop,
            name="akoya-worker-job-refresh",
            daemon=True,
        )
        emit_probe(
            "worker_runtime_initialized",
            rank=self.rank,
            local_rank=self.local_rank,
            cuda_device=self.cuda_device,
            endpoint=endpoint.to_env(),
        )
        self._hello()
        self.refresh_job()
        self._job_thread.start()

    def stop(self) -> None:
        self._stopped.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if getattr(self, "_job_thread", None) is not None:
            self._job_thread.join(timeout=1.0)
        if getattr(self, "_thread", None) is not None:
            self._thread.join(timeout=1.0)
        self._close_ipc("control")
        self._close_ipc("submit")

    def current_job(self) -> WorkerJobSnapshot | None:
        with self._job_lock:
            job = self._current_job
        if job is None and time.monotonic() - self._last_job_refresh > self._job_refresh_empty_interval:
            return self.refresh_job()
        with self._job_lock:
            return self._current_job

    def share_submission_enabled(self) -> bool:
        with self._job_lock:
            job = self._current_job
        return bool(job is not None and job.share_submission_enabled)

    def mining_enabled(self) -> bool:
        with self._job_lock:
            job = self._current_job
        return bool(job is not None and job.mining_enabled)

    def refresh_job(self) -> WorkerJobSnapshot | None:
        self._last_job_refresh = time.monotonic()
        try:
            response = self._request({"type": "get_job"})
            job_data = response.get("job")
            job = WorkerJobSnapshot.from_ipc(job_data) if job_data else None
            with self._job_lock:
                previous = self._current_job
                self._current_job = job
            if _job_changed(previous, job):
                emit_probe(
                    "worker_job_refresh",
                    has_job=job is not None,
                    job_id=job.job_id.hex() if job else "",
                    target_nbits=(f"0x{job.target_nbits:08x}" if job else ""),
                )
            try:
                from akoya_vllm_miner.runtime.useful_gemm import (
                    refresh_native_dense_useful_jobs,
                )
                from akoya_vllm_miner.vllm.moe.gemm_operators import (
                    refresh_native_moe_useful_jobs,
                )

                refresh_native_dense_useful_jobs(job)
                refresh_native_moe_useful_jobs(job)
            except Exception as exc:
                emit_probe("worker_job_native_refresh_failed", error=str(exc))
            return job
        except Exception as exc:
            LOG.debug("failed to refresh Akoya job from coordinator: %s", exc)
            return None

    def offer_candidate(self, candidate: UsefulShareCandidate, job: WorkerJobSnapshot) -> None:
        if self._stopped.is_set():
            return
        item = QueuedShareCandidate(
            candidate=candidate,
            job=job,
            rank=self.rank,
            local_rank=self.local_rank,
            cuda_device=self.cuda_device,
            queued_at=time.perf_counter(),
        )
        try:
            self._queue.put_nowait(item)
            emit_probe(
                "worker_candidate_queued",
                job_id=job.job_id.hex(),
                rank=self.rank,
                shape=candidate.shape,
                native_pow_signal=candidate.native_pow_signal,
                source=candidate.source,
                native_sequence=candidate.native_sequence,
                native_handle=candidate.native_handle,
            )
        except queue.Full:
            LOG.debug("dropping Akoya worker share candidate because local queue is full")

    def _hello(self) -> None:
        try:
            self._request(
                {
                    "type": "hello",
                    "pid": os.getpid(),
                    "rank": self.rank,
                    "local_rank": self.local_rank,
                    "cuda_device": self.cuda_device,
                    "gpu_uuid": os.getenv("AKOYA_GPU_UUID", ""),
                    "gpu_model": os.getenv("AKOYA_GPU_MODEL", ""),
                }
            )
        except Exception as exc:
            LOG.debug("failed to send Akoya worker hello: %s", exc)

    def _submit_loop(self) -> None:
        while not self._stopped.is_set():
            item = self._queue.get()
            if item is None:
                return
            try:
                self._submit_candidate(item)
            except Exception as exc:
                emit_probe(
                    "worker_candidate_submit_failed",
                    error=str(exc),
                    rank=item.rank,
                    cuda_device=item.cuda_device,
                    shape=item.candidate.shape,
                    source=item.candidate.source,
                    native_sequence=item.candidate.native_sequence,
                    native_handle=item.candidate.native_handle,
                )
                LOG.debug("failed to submit worker share candidate to coordinator: %s", exc)

    def _job_refresh_loop(self) -> None:
        while not self._stopped.is_set():
            job = self.refresh_job()
            interval = self._job_refresh_interval if job is not None else self._job_refresh_empty_interval
            self._stopped.wait(interval)

    def _submit_candidate(self, item: QueuedShareCandidate) -> None:
        total_started = time.perf_counter()
        wire_started = total_started
        queue_wait_ms = max(0.0, (total_started - item.queued_at) * 1000.0) if item.queued_at else 0.0
        audit_k = max(1, int(item.job.audit_k or 1))
        claimed_hash_override = _claimed_hash_override(item.candidate)
        if item.candidate.moe_routing_data is not None:
            if (
                item.candidate.moe_routing_end_offsets is None
                or item.candidate.moe_expert_index is None
                or item.candidate.moe_num_experts is None
                or item.candidate.moe_top_k is None
                or item.candidate.moe_inner_row_indices is None
                or item.candidate.moe_inner_col_indices is None
            ):
                raise ValueError("MoE useful candidate is missing routing metadata")
            if item.job.moe_e <= 0 or item.job.moe_top_k <= 0:
                raise ValueError("MoE useful candidate requires a pool-assigned MoE job shape")
            if int(item.candidate.moe_num_experts) != int(item.job.moe_e):
                raise ValueError("MoE useful candidate expert count does not match pool-assigned job shape")
            if int(item.candidate.moe_top_k) != int(item.job.moe_top_k):
                raise ValueError("MoE useful candidate top_k does not match pool-assigned job shape")
            moe_kwargs = dict(
                sigma=item.job.sigma,
                pool_seed=item.job.pool_seed,
                target_nbits=item.job.target_nbits,
                a_matrix=np.asarray(item.candidate.a_matrix, dtype=np.int8),
                routing_data=np.asarray(item.candidate.moe_routing_data, dtype=np.uint32),
                routing_end_offsets=tuple(
                    int(value) for value in item.candidate.moe_routing_end_offsets
                ),
                expert_index=int(item.candidate.moe_expert_index),
                num_experts=int(item.job.moe_e),
                top_k=int(item.job.moe_top_k),
                native_signal=b"\x01" if item.candidate.native_pow_signal else b"",
                inner_row_indices=tuple(
                    int(value) for value in item.candidate.moe_inner_row_indices
                ),
                inner_col_indices=tuple(
                    int(value) for value in item.candidate.moe_inner_col_indices
                ),
                register_pairs=(
                    tuple((int(row), int(col)) for row, col in item.candidate.moe_register_pairs)
                    if item.candidate.moe_register_pairs is not None
                    else None
                ),
                audit_k=audit_k,
                claimed_hash_override=claimed_hash_override,
            )
            if (
                item.candidate.moe_b_leaf_cvs is not None
                and item.candidate.moe_b_total_rows is not None
            ):
                wire = build_moe_useful_wire_share_from_b_leaf_cvs(
                    **moe_kwargs,
                    b_slice=np.asarray(item.candidate.b_t, dtype=np.int8),
                    b_leaf_cvs=item.candidate.moe_b_leaf_cvs,
                    b_total_rows=int(item.candidate.moe_b_total_rows),
                    a_leaf_cvs=item.candidate.moe_a_leaf_cvs,
                    a_total_rows=item.candidate.moe_a_total_rows,
                    expected_hash_a=item.candidate.moe_expected_hash_a,
                    expected_hash_b=item.candidate.moe_expected_hash_b,
                    expected_routing_hash=item.candidate.moe_expected_routing_hash,
                )
            else:
                emit_probe(
                    "worker_candidate_missing_moe_leaf_cvs",
                    rank=item.rank,
                    cuda_device=item.cuda_device,
                    shape=item.candidate.shape,
                    source=item.candidate.source,
                    native_sequence=item.candidate.native_sequence,
                    native_handle=item.candidate.native_handle,
                    has_b_leaf_cvs=item.candidate.moe_b_leaf_cvs is not None,
                    has_b_total_rows=item.candidate.moe_b_total_rows is not None,
                )
                raise ValueError("MoE useful candidate is missing native B leaf CV data")
        elif (
            item.job.moe_e == 0
            and item.job.moe_top_k == 0
            and item.candidate.a_leaf_cvs is not None
            and item.candidate.b_leaf_cvs is not None
            and item.candidate.a_audit_slice is not None
            and item.candidate.proof_m is not None
            and item.candidate.proof_n is not None
            and item.candidate.proof_k is not None
        ):
            wire = build_useful_wire_share_from_leaf_cvs(
                sigma=item.job.sigma,
                b_seed=item.job.pool_seed,
                target_nbits=item.job.target_nbits,
                a_slice=np.asarray(item.candidate.a_matrix, dtype=np.int8),
                b_slice=np.asarray(item.candidate.b_t, dtype=np.int8),
                a_audit_slice=np.asarray(item.candidate.a_audit_slice, dtype=np.int8),
                a_leaf_cvs=item.candidate.a_leaf_cvs,
                b_leaf_cvs=item.candidate.b_leaf_cvs,
                proof_m=item.candidate.proof_m,
                proof_n=item.candidate.proof_n,
                proof_k=item.candidate.proof_k,
                native_signal=b"\x01" if item.candidate.native_pow_signal else b"",
                row_indices=item.candidate.row_indices,
                col_indices=item.candidate.col_indices,
                audit_k=audit_k,
                claimed_hash_override=claimed_hash_override,
                expected_hash_a=item.candidate.expected_hash_a if _strict_native_roots() else None,
                expected_hash_b=item.candidate.expected_hash_b if _strict_native_roots() else None,
            )
        elif item.job.moe_e != 0 or item.job.moe_top_k != 0:
            raise ValueError("dense useful candidate does not match pool-assigned MoE job shape")
        elif (
            item.candidate.a_leaf_cvs is not None
            and item.candidate.b_leaf_cvs is not None
            and item.candidate.a_audit_slice is not None
            and item.candidate.proof_m is not None
            and item.candidate.proof_n is not None
            and item.candidate.proof_k is not None
        ):
            wire = build_useful_wire_share_from_leaf_cvs(
                sigma=item.job.sigma,
                b_seed=item.job.pool_seed,
                target_nbits=item.job.target_nbits,
                a_slice=np.asarray(item.candidate.a_matrix, dtype=np.int8),
                b_slice=np.asarray(item.candidate.b_t, dtype=np.int8),
                a_audit_slice=np.asarray(item.candidate.a_audit_slice, dtype=np.int8),
                a_leaf_cvs=item.candidate.a_leaf_cvs,
                b_leaf_cvs=item.candidate.b_leaf_cvs,
                proof_m=item.candidate.proof_m,
                proof_n=item.candidate.proof_n,
                proof_k=item.candidate.proof_k,
                native_signal=b"\x01" if item.candidate.native_pow_signal else b"",
                row_indices=item.candidate.row_indices,
                col_indices=item.candidate.col_indices,
                audit_k=audit_k,
                claimed_hash_override=claimed_hash_override,
                expected_hash_a=item.candidate.expected_hash_a if _strict_native_roots() else None,
                expected_hash_b=item.candidate.expected_hash_b if _strict_native_roots() else None,
            )
        else:
            wire = build_useful_wire_share(
                sigma=item.job.sigma,
                b_seed=item.job.pool_seed,
                target_nbits=item.job.target_nbits,
                a_matrix=np.asarray(item.candidate.a_matrix, dtype=np.int8),
                b_t=np.asarray(item.candidate.b_t, dtype=np.int8),
                native_signal=b"\x01" if item.candidate.native_pow_signal else b"",
                row_indices=item.candidate.row_indices,
                col_indices=item.candidate.col_indices,
                audit_k=audit_k,
                claimed_hash_override=claimed_hash_override,
            )
        wire_built = time.perf_counter()
        native_hash_meets_target = (
            item.candidate.native_data_meets_target is True
            and item.candidate.native_data_hash is not None
        )
        wire_hash = wire.computed_hash
        if native_hash_meets_target and item.candidate.native_data_hash != wire.computed_hash:
            if _bool_env("AKOYA_VLLM_DEBUG_VERIFY_NATIVE_HASH", False):
                emit_probe(
                    "worker_candidate_native_hash_mismatch",
                    job_id=item.job.job_id.hex(),
                    rank=item.rank,
                    cuda_device=item.cuda_device,
                    shape=item.candidate.shape,
                    python_computed_hash=wire.computed_hash.hex(),
                    native_data_hash=item.candidate.native_data_hash.hex(),
                    target_nbits=f"0x{item.job.target_nbits:08x}",
                    tile_row=wire.submission.tile_row,
                    tile_col=wire.submission.tile_col,
                    python_meets_target=wire.meets_target,
                )
            if not wire.meets_target:
                LOG.debug(
                    "dropping Akoya worker candidate because native hash and proof hash differ job=%s "
                    "native_hash=%s proof_hash=%s shape=%s",
                    item.job.job_id.hex(),
                    item.candidate.native_data_hash.hex(),
                    wire.computed_hash.hex(),
                    item.candidate.shape,
                )
                _emit_finalize_timing(
                    item,
                    wire_build_ms=(wire_built - wire_started) * 1000.0,
                    queue_wait_ms=queue_wait_ms,
                    serialize_ms=0.0,
                    ipc_ms=0.0,
                    total_ms=(time.perf_counter() - total_started) * 1000.0,
                    submitted=False,
                    reason="native_hash_mismatch_below_target",
                )
                return
        if not wire.meets_target:
            py_target_words = target_to_u32_words(wire.target_bound) if hasattr(wire, "target_bound") else ()
            native_target_words = tuple(item.candidate.native_target_words)
            emit_probe(
                "worker_candidate_below_target",
                job_id=item.job.job_id.hex(),
                rank=item.rank,
                cuda_device=item.cuda_device,
                shape=item.candidate.shape,
                computed_hash=wire.computed_hash.hex(),
                target_nbits=f"0x{item.job.target_nbits:08x}",
                target_bound=f"0x{wire.target_bound:064x}" if hasattr(wire, "target_bound") else "",
                native_target_words=list(native_target_words),
                py_target_words=list(py_target_words),
                native_target_matches=bool(native_target_words) and native_target_words == tuple(py_target_words),
                a_min=item.candidate.a_min,
                a_max=item.candidate.a_max,
                b_min=item.candidate.b_min,
                b_max=item.candidate.b_max,
                native_data_hash=(
                    item.candidate.native_data_hash.hex()
                    if item.candidate.native_data_hash is not None
                    else ""
                ),
                native_data_meets_target=item.candidate.native_data_meets_target,
                source=item.candidate.source,
                native_sequence=item.candidate.native_sequence,
                native_handle=item.candidate.native_handle,
                a_int7_safe=(
                    item.candidate.a_min is not None
                    and item.candidate.a_max is not None
                    and item.candidate.a_min >= -64
                    and item.candidate.a_max <= 63
                ),
                b_int7_safe=(
                    item.candidate.b_min is not None
                    and item.candidate.b_max is not None
                    and item.candidate.b_min >= -64
                    and item.candidate.b_max <= 63
                ),
                tile_row=wire.submission.tile_row,
                tile_col=wire.submission.tile_col,
                tile_size=wire.config.rows_pattern.size() * wire.config.cols_pattern.size(),
                dot_product_length=wire.config.dot_product_length(),
            )
            LOG.debug(
                "dropping Akoya worker candidate below live target job=%s hash=%s nbits=0x%08x shape=%s",
                item.job.job_id.hex(),
                wire.computed_hash.hex(),
                item.job.target_nbits,
                item.candidate.shape,
            )
            _emit_finalize_timing(
                item,
                wire_build_ms=(wire_built - wire_started) * 1000.0,
                queue_wait_ms=queue_wait_ms,
                serialize_ms=0.0,
                ipc_ms=0.0,
                total_ms=(time.perf_counter() - total_started) * 1000.0,
                submitted=False,
                reason="below_target",
            )
            return
        serialized_started = time.perf_counter()
        serialized_submission = wire.submission.SerializeToString()
        serialized_done = time.perf_counter()
        ipc_started = serialized_done
        self._request(
            {
                "type": "submit_share",
                "submission": b64(serialized_submission),
                "computed_hash": wire_hash.hex(),
                "job_id": item.job.job_id.hex(),
                "rank": item.rank,
                "local_rank": item.local_rank,
                "cuda_device": item.cuda_device,
                "shape": item.candidate.shape,
                "source": item.candidate.source,
                "native_pow_signal": item.candidate.native_pow_signal,
                "native_sequence": item.candidate.native_sequence,
                "native_handle": item.candidate.native_handle,
                "tile_row": wire.submission.tile_row,
                "tile_col": wire.submission.tile_col,
                "worker_submit_wall_time": time.time(),
            }
        )
        ipc_done = time.perf_counter()
        _emit_finalize_timing(
            item,
            wire_build_ms=(wire_built - wire_started) * 1000.0,
            queue_wait_ms=queue_wait_ms,
            serialize_ms=(serialized_done - serialized_started) * 1000.0,
            ipc_ms=(ipc_done - ipc_started) * 1000.0,
            total_ms=(ipc_done - total_started) * 1000.0,
            submitted=True,
            reason="submitted",
        )

    def _request(self, message: dict[str, Any], *, channel: str | None = None) -> dict[str, Any]:
        if channel is None:
            channel = "submit" if message.get("type") == "submit_share" else "control"
        if channel not in {"control", "submit"}:
            raise ValueError(f"unknown worker IPC channel: {channel!r}")
        lock = self._submit_ipc_lock if channel == "submit" else self._control_ipc_lock
        with lock:
            last_exc: Exception | None = None
            for attempt in range(2):
                try:
                    sock, fileobj = self._ensure_ipc(channel)
                    send_message(sock, message)
                    response = read_message(fileobj)
                    if not response.get("ok"):
                        raise RuntimeError(response.get("message") or "coordinator request failed")
                    return response
                except Exception as exc:
                    last_exc = exc
                    self._close_ipc(channel)
                    if attempt == 0:
                        continue
            assert last_exc is not None
            raise last_exc

    def _ensure_ipc(self, channel: str) -> tuple[Any, Any]:
        sock_attr = "_submit_ipc_sock" if channel == "submit" else "_control_ipc_sock"
        file_attr = "_submit_ipc_file" if channel == "submit" else "_control_ipc_file"
        sock = getattr(self, sock_attr)
        fileobj = getattr(self, file_attr)
        if sock is not None and fileobj is not None:
            return sock, fileobj
        sock = connect(self.endpoint, timeout=2.0)
        fileobj = sock.makefile("rwb")
        setattr(self, sock_attr, sock)
        setattr(self, file_attr, fileobj)
        emit_probe(
            "worker_ipc_connected",
            channel=channel,
            rank=getattr(self, "rank", 0),
            cuda_device=getattr(self, "cuda_device", ""),
            endpoint=self.endpoint.to_env(),
        )
        return sock, fileobj

    def _close_ipc(self, channel: str) -> None:
        sock_attr = "_submit_ipc_sock" if channel == "submit" else "_control_ipc_sock"
        file_attr = "_submit_ipc_file" if channel == "submit" else "_control_ipc_file"
        fileobj = getattr(self, file_attr, None)
        sock = getattr(self, sock_attr, None)
        setattr(self, file_attr, None)
        setattr(self, sock_attr, None)
        if fileobj is not None:
            try:
                fileobj.close()
            except OSError:
                pass
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass


def _emit_finalize_timing(
    item: QueuedShareCandidate,
    *,
    wire_build_ms: float,
    queue_wait_ms: float,
    serialize_ms: float,
    ipc_ms: float,
    total_ms: float,
    submitted: bool,
    reason: str,
) -> None:
    emit_probe(
        "worker_candidate_finalize_timing",
        job_id=item.job.job_id.hex(),
        rank=item.rank,
        cuda_device=item.cuda_device,
        shape=item.candidate.shape,
        source=item.candidate.source,
        native_pow_signal=item.candidate.native_pow_signal,
        native_sequence=item.candidate.native_sequence,
        native_handle=item.candidate.native_handle,
        queue_wait_ms=round(float(queue_wait_ms), 3),
        wire_build_ms=round(float(wire_build_ms), 3),
        serialize_ms=round(float(serialize_ms), 3),
        ipc_ms=round(float(ipc_ms), 3),
        total_ms=round(float(total_ms), 3),
        submitted=bool(submitted),
        reason=reason,
    )


_WORKER_RUNTIME: AkoyaWorkerRuntime | None = None


def get_worker_runtime() -> AkoyaWorkerRuntime | None:
    global _WORKER_RUNTIME
    if _WORKER_RUNTIME is not None:
        return _WORKER_RUNTIME
    endpoint_text = os.getenv("AKOYA_VLLM_COORDINATOR_ENDPOINT", "")
    if not endpoint_text:
        return None
    try:
        _WORKER_RUNTIME = AkoyaWorkerRuntime(CoordinatorEndpoint.from_env(endpoint_text))
        return _WORKER_RUNTIME
    except Exception as exc:
        LOG.warning("failed to initialize Akoya worker runtime: %s", exc)
        return None


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _seconds_from_ms_env(name: str, default_ms: float) -> float:
    try:
        value_ms = float(os.getenv(name, str(default_ms)))
    except ValueError:
        value_ms = default_ms
    return max(0.005, value_ms / 1000.0)


def _job_changed(previous: WorkerJobSnapshot | None, current: WorkerJobSnapshot | None) -> bool:
    if previous is None or current is None:
        return previous is not current
    return (
        previous.job_id != current.job_id
        or previous.target_nbits != current.target_nbits
        or previous.network_target_nbits != current.network_target_nbits
        or previous.pool_seed != current.pool_seed
        or previous.moe_e != current.moe_e
        or previous.moe_top_k != current.moe_top_k
        or previous.mining_enabled != current.mining_enabled
        or previous.share_submission_enabled != current.share_submission_enabled
    )
