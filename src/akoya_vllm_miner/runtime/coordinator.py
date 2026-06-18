from __future__ import annotations

import logging
import os
import queue
import socket
import socketserver
import threading
import time
from dataclasses import dataclass, replace
from typing import Any

from akoya_vllm_miner.pool import AkoyaPoolClient, RegisterResult, UsefulJobResult, useful_job_from_assignment
from akoya_vllm_miner.pool import miner_pb2
from akoya_vllm_miner.progress import RUNTIME_COUNTERS, format_hash_rate
from akoya_vllm_miner.runtime.ipc import (
    CoordinatorEndpoint,
    b64,
    default_unix_socket_path,
    read_message,
    send_message,
    unb64,
)
from akoya_vllm_miner.runtime.inference_routing import PoolSessionIdentity
from akoya_vllm_miner.runtime.pool_submitter import (
    PoolRuntimeConfig,
    build_pool_register_config,
)
from akoya_vllm_miner.runtime.probe import emit_probe


LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class JobSnapshot:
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

    @classmethod
    def from_job(cls, job: UsefulJobResult, *, pool_id: bytes) -> JobSnapshot:
        return cls(
            job_id=job.job_id,
            sigma=job.sigma,
            target_nbits=job.target_nbits,
            network_target_nbits=job.network_target_nbits,
            block_height=job.block_height,
            pool_seed=job.pool_seed,
            audit_k=job.audit_k,
            adapter_seed=bytes(job.useful_job.adapter_seed) or (b"\x00" * 32),
            adapter_version=job.useful_job.adapter_version or 1,
            adapter_q=job.useful_job.adapter_q or 8,
            moe_e=int(job.useful_job.moe_e),
            moe_top_k=int(job.useful_job.moe_top_k),
            pool_id=pool_id,
        )

    def to_ipc(self) -> dict[str, Any]:
        return {
            "job_id": b64(self.job_id),
            "sigma": b64(self.sigma),
            "target_nbits": self.target_nbits,
            "network_target_nbits": self.network_target_nbits,
            "block_height": self.block_height,
            "pool_seed": b64(self.pool_seed),
            "audit_k": self.audit_k,
            "adapter_seed": b64(self.adapter_seed),
            "adapter_version": self.adapter_version,
            "adapter_q": self.adapter_q,
            "moe_e": self.moe_e,
            "moe_top_k": self.moe_top_k,
            "pool_id": b64(self.pool_id),
        }


if hasattr(socketserver, "UnixStreamServer"):
    class _UnixThreadingServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
        daemon_threads = True
        allow_reuse_address = True
else:
    _UnixThreadingServer = None


class _TcpThreadingServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    daemon_threads = True
    allow_reuse_address = True


class _CoordinatorRequestHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        coordinator: AkoyaPoolCoordinator = self.server.coordinator  # type: ignore[attr-defined]
        fileobj = self.request.makefile("rwb")
        while not coordinator.stopped:
            try:
                message = read_message(fileobj)
                response = coordinator.handle_worker_message(message)
                send_message(self.request, response)
            except Exception as exc:
                LOG.debug("worker IPC request failed: %s", exc)
                return


class AkoyaPoolCoordinator:
    def __init__(
        self,
        config: PoolRuntimeConfig,
        *,
        mining_enabled: bool = True,
        share_submission_enabled: bool = True,
    ) -> None:
        self.config = config
        self.endpoint: CoordinatorEndpoint | None = None
        self._server: socketserver.BaseServer | None = None
        self._server_thread: threading.Thread | None = None
        self._pool_thread: threading.Thread | None = None
        self._share_thread: threading.Thread | None = None
        self._heartbeat_thread: threading.Thread | None = None
        self._client: AkoyaPoolClient | None = None
        self._stream = None
        self._registered: RegisterResult | None = None
        self._job_lock = threading.Lock()
        self._current_job: JobSnapshot | None = None
        self._worker_mining_enabled = mining_enabled
        self._share_submission_enabled = share_submission_enabled
        self._share_queue: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=256)
        self._stopped = threading.Event()

    @property
    def stopped(self) -> bool:
        return self._stopped.is_set()

    @property
    def current_job(self) -> JobSnapshot | None:
        with self._job_lock:
            return self._current_job

    @property
    def session_identity(self) -> PoolSessionIdentity | None:
        registered = self._registered
        if registered is None:
            return None
        return PoolSessionIdentity(
            miner_id=registered.miner_id,
            pool_id=registered.pool_id,
            session_token=registered.session_token,
            worker_name=self.config.worker_name,
            model_id=self.config.model_id,
            model_revision=self.config.model_revision,
        )

    @property
    def pool_client(self) -> AkoyaPoolClient | None:
        return self._client

    def set_worker_mining_enabled(self, enabled: bool) -> None:
        with self._job_lock:
            self._worker_mining_enabled = enabled
        LOG.info("Akoya worker mining %s", "enabled" if enabled else "paused")
        emit_probe("worker_mining_gate", enabled=enabled)

    def set_share_submission_enabled(self, enabled: bool) -> None:
        with self._job_lock:
            self._share_submission_enabled = enabled
        LOG.info("Akoya share submission %s", "enabled" if enabled else "paused")
        emit_probe("share_submission_gate", enabled=enabled)

    def start(self) -> CoordinatorEndpoint:
        self._start_ipc_server()
        self._connect_pool()
        self._pool_thread = threading.Thread(
            target=self._pool_event_loop,
            name="akoya-pool-stream",
            daemon=True,
        )
        self._pool_thread.start()
        self._share_thread = threading.Thread(
            target=self._share_submit_loop,
            name="akoya-share-forwarder",
            daemon=True,
        )
        self._share_thread.start()
        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop,
            name="akoya-pool-heartbeat",
            daemon=True,
        )
        self._heartbeat_thread.start()
        LOG.info(
            "Akoya pool coordinator started endpoint=%s gpus=%s",
            self.endpoint.to_env() if self.endpoint else "",
            len(self.config.gpu_cards) or 1,
        )
        emit_probe(
            "coordinator_started",
            endpoint=self.endpoint.to_env() if self.endpoint else "",
            gpus=len(self.config.gpu_cards) or 1,
        )
        return self.endpoint  # type: ignore[return-value]

    def stop(self) -> None:
        self._stopped.set()
        try:
            self._share_queue.put_nowait(None)
        except queue.Full:
            pass
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._stream is not None:
            self._stream.close()
        if self._client is not None:
            self._client.close()
        if self.endpoint and self.endpoint.kind == "unix":
            try:
                os.unlink(self.endpoint.address)
            except OSError:
                pass

    def handle_worker_message(self, message: dict[str, Any]) -> dict[str, Any]:
        kind = message.get("type")
        if kind == "hello":
            LOG.info(
                "Akoya worker connected rank=%s local_rank=%s pid=%s device=%s gpu=%s",
                message.get("rank"),
                message.get("local_rank"),
                message.get("pid"),
                message.get("cuda_device"),
                message.get("gpu_uuid") or message.get("gpu_model"),
            )
            emit_probe(
                "worker_connected",
                worker_pid=message.get("pid"),
                rank=message.get("rank"),
                local_rank=message.get("local_rank"),
                cuda_device=message.get("cuda_device"),
            )
            return {"ok": True, "type": "hello_ack"}
        if kind == "get_job":
            with self._job_lock:
                job = self._current_job
                mining_enabled = self._worker_mining_enabled
                share_submission_enabled = self._share_submission_enabled
            job_data = job.to_ipc() if job else None
            if job_data is not None:
                job_data["mining_enabled"] = bool(mining_enabled)
                job_data["share_submission_enabled"] = bool(share_submission_enabled)
            return {"ok": True, "type": "job", "job": job_data}
        if kind == "submit_share":
            message["coordinator_received_wall_time"] = time.time()
            self._share_queue.put_nowait(message)
            return {"ok": True, "type": "submit_ack"}
        if kind == "stats":
            return {"ok": True, "type": "stats_ack"}
        return {"ok": False, "type": "error", "message": f"unknown IPC message type: {kind!r}"}

    def _start_ipc_server(self) -> None:
        if os.name != "nt" and hasattr(socket, "AF_UNIX") and _UnixThreadingServer is not None:
            path = default_unix_socket_path()
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
                server = _UnixThreadingServer(str(path), _CoordinatorRequestHandler)
                self.endpoint = CoordinatorEndpoint(kind="unix", address=str(path))
            except OSError:
                server = _TcpThreadingServer(("127.0.0.1", 0), _CoordinatorRequestHandler)
                host, port = server.server_address
                self.endpoint = CoordinatorEndpoint(kind="tcp", address=f"{host}:{port}")
        else:
            server = _TcpThreadingServer(("127.0.0.1", 0), _CoordinatorRequestHandler)
            host, port = server.server_address
            self.endpoint = CoordinatorEndpoint(kind="tcp", address=f"{host}:{port}")

        server.coordinator = self  # type: ignore[attr-defined]
        self._server = server
        self._server_thread = threading.Thread(
            target=server.serve_forever,
            name="akoya-worker-ipc",
            daemon=True,
        )
        self._server_thread.start()

    def _connect_pool(self) -> None:
        self._client = AkoyaPoolClient(self.config.address)
        registered = self._client.register(
            build_pool_register_config(self.config),
            timeout=self.config.pool_timeout,
        )
        if not registered.success:
            raise RuntimeError(f"pool register failed: {registered.error_message}")
        self._registered = registered
        self._stream = self._client.mining_stream(
            miner_id=registered.miner_id,
            session_token=registered.session_token,
            timeout=self.config.stream_timeout,
        )
        LOG.info(
            "registered Akoya vLLM instance protocol=3 miner_id=%s gpus=%s pool_id=%s",
            registered.miner_id.hex(),
            len(self.config.gpu_cards) or 1,
            registered.pool_id.hex(),
        )
        emit_probe(
            "pool_registered",
            protocol_version=3,
            miner_id=registered.miner_id.hex(),
            gpus=len(self.config.gpu_cards) or 1,
            pool_id=registered.pool_id.hex(),
        )

    def _pool_event_loop(self) -> None:
        assert self._stream is not None
        while not self._stopped.is_set():
            try:
                for event in self._stream.events():
                    if self._stopped.is_set():
                        return
                    self._handle_pool_event(event)
            except Exception as exc:
                if not self._stopped.is_set():
                    LOG.warning("Akoya mining stream stopped: %s", exc)
                return

    def _handle_pool_event(self, event: miner_pb2.PoolEvent) -> None:
        kind = event.WhichOneof("event")
        if kind == "job":
            assert self._registered is not None
            job = useful_job_from_assignment(event.job)
            snapshot = JobSnapshot.from_job(job, pool_id=self._registered.pool_id)
            with self._job_lock:
                self._current_job = snapshot
            RUNTIME_COUNTERS.increment("akoya_vllm_jobs_received_total")
            LOG.info(
                "Akoya job received job_id=%s target_nbits=0x%08x network_nbits=0x%08x "
                "pool_seed_len=%s adapter_q=%s",
                snapshot.job_id.hex(),
                snapshot.target_nbits,
                snapshot.network_target_nbits,
                len(snapshot.pool_seed),
                snapshot.adapter_q,
            )
            emit_probe(
                "job_received",
                job_id=snapshot.job_id.hex(),
                target_nbits=snapshot.target_nbits,
                pool_seed_len=len(snapshot.pool_seed),
            )
        elif kind == "share_result":
            result = event.share_result
            if result.accepted:
                RUNTIME_COUNTERS.increment("akoya_vllm_shares_accepted_total")
            else:
                RUNTIME_COUNTERS.record_share_reject(result.outcome or result.message)
            LOG.info(
                "share result accepted=%s block=%s outcome=%s message=%s hash=%s",
                result.accepted,
                result.is_block_find,
                result.outcome,
                result.message,
                bytes(result.computed_hash).hex(),
            )
            emit_probe(
                "share_result",
                accepted=result.accepted,
                is_block_find=result.is_block_find,
                outcome=result.outcome,
                message=result.message,
                computed_hash=bytes(result.computed_hash).hex(),
            )
            if result.is_block_find:
                LOG.info("block candidate found hash=%s", bytes(result.computed_hash).hex())
        elif kind == "vardiff":
            with self._job_lock:
                if self._current_job is not None:
                    self._current_job = replace(
                        self._current_job,
                        target_nbits=int(event.vardiff.new_target_nbits),
                    )
            LOG.info(
                "vardiff update target_nbits=0x%08x reason=%s measured=%s",
                event.vardiff.new_target_nbits,
                event.vardiff.reason,
                format_hash_rate(event.vardiff.measured_hashrate),
            )
            emit_probe(
                "vardiff_update",
                target_nbits=int(event.vardiff.new_target_nbits),
                reason=event.vardiff.reason,
                measured_hashrate=float(event.vardiff.measured_hashrate),
            )
        elif kind == "reconnect":
            LOG.warning(
                "pool requested reconnect wait_seconds=%s reason=%s",
                event.reconnect.wait_seconds,
                event.reconnect.reason,
            )
        elif kind == "error":
            level = LOG.error if event.error.fatal else LOG.warning
            level("pool error code=%s fatal=%s message=%s", event.error.code, event.error.fatal, event.error.message)
            emit_probe(
                "pool_error",
                code=event.error.code,
                fatal=event.error.fatal,
                message=event.error.message,
            )

    def _share_submit_loop(self) -> None:
        if self._stream is None:
            return
        while not self._stopped.is_set():
            message = self._share_queue.get()
            if message is None:
                return
            submission = miner_pb2.ShareSubmission.FromString(unb64(message["submission"]))
            queued_wall_time = float(message.get("coordinator_received_wall_time") or time.time())
            worker_submit_wall_time = float(message.get("worker_submit_wall_time") or 0.0)
            stream_start_wall_time = time.time()
            submitted_at = time.monotonic()
            try:
                self._stream.submit_share(submission)
            except Exception as exc:
                emit_probe(
                    "share_submit_failed",
                    error=str(exc),
                    worker_rank=message.get("rank"),
                    cuda_device=message.get("cuda_device"),
                    computed_hash=message.get("computed_hash"),
                    shape=message.get("shape"),
                    source=message.get("source"),
                    native_sequence=message.get("native_sequence"),
                    native_handle=message.get("native_handle"),
                    coordinator_queue_ms=max(0.0, (time.time() - queued_wall_time) * 1000.0),
                )
                raise
            stream_submit_ms = (time.monotonic() - submitted_at) * 1000.0
            RUNTIME_COUNTERS.record_submit_latency_ms(stream_submit_ms)
            RUNTIME_COUNTERS.increment("akoya_vllm_shares_submitted_total")
            coordinator_queue_ms = max(0.0, (stream_start_wall_time - queued_wall_time) * 1000.0)
            worker_to_coordinator_ms = (
                max(0.0, (queued_wall_time - worker_submit_wall_time) * 1000.0)
                if worker_submit_wall_time > 0.0
                else 0.0
            )
            LOG.info(
                "share submitted worker_rank=%s device=%s hash=%s shape=%s native_signal=%s native_sequence=%s "
                "stream_submit_ms=%.3f",
                message.get("rank"),
                message.get("cuda_device"),
                message.get("computed_hash"),
                message.get("shape"),
                message.get("native_pow_signal"),
                message.get("native_sequence"),
                stream_submit_ms,
            )
            emit_probe(
                "share_submitted",
                worker_rank=message.get("rank"),
                cuda_device=message.get("cuda_device"),
                computed_hash=message.get("computed_hash"),
                shape=message.get("shape"),
                source=message.get("source"),
                native_sequence=message.get("native_sequence"),
                native_handle=message.get("native_handle"),
                tile_row=message.get("tile_row"),
                tile_col=message.get("tile_col"),
                worker_to_coordinator_ms=round(worker_to_coordinator_ms, 3),
                coordinator_queue_ms=round(coordinator_queue_ms, 3),
                pool_stream_submit_ms=round(stream_submit_ms, 3),
            )

    def _heartbeat_loop(self) -> None:
        while not self._stopped.wait(30.0):
            if self._stream is None:
                continue
            self._stream.send_heartbeat(
                miner_pb2.Heartbeat(
                    timestamp=int(time.time() * 1000),
                    sequence_number=0,
                    current_hashrate=0.0,
                )
            )
