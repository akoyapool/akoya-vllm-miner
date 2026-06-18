from __future__ import annotations

import logging
import queue
import json
import threading
import time
from dataclasses import dataclass
from typing import Any

import httpx

from akoya_vllm_miner.pool import AkoyaPoolClient, miner_pb2
from akoya_vllm_miner.runtime.probe import emit_probe


LOG = logging.getLogger(__name__)

INFERENCE_MODE_OFF = "off"
INFERENCE_MODE_RESERVED = "reserved"
INFERENCE_MODE_POOL = "pool"
INFERENCE_MODES = {INFERENCE_MODE_OFF, INFERENCE_MODE_RESERVED, INFERENCE_MODE_POOL}


@dataclass(frozen=True)
class PoolSessionIdentity:
    miner_id: bytes
    pool_id: bytes
    session_token: str
    worker_name: str
    model_id: str
    model_revision: str

    def labels(self) -> dict[str, str]:
        return {
            "miner_id": self.miner_id.hex(),
            "pool_id": self.pool_id.hex(),
            "worker": self.worker_name,
            "model": self.model_id,
            "model_revision": self.model_revision,
        }


@dataclass(frozen=True)
class InferenceRoutingConfig:
    mode: str
    local_base_url: str
    model_id: str
    model_revision: str
    pool_request_concurrency: int = 1
    local_request_reserve: int = 1
    max_queue: int = 128
    request_timeout_s: float = 120.0
    max_context_tokens: int = 4096
    max_input_tokens: int = 4096
    max_output_tokens: int = 1024
    max_batch_tokens: int = 4096
    runtime_name: str = "akoya-vllm"
    runtime_version: str = "akoya-vllm-miner/0.1.0"
    quantization: str = "pearl"

    def __post_init__(self) -> None:
        if self.mode not in INFERENCE_MODES:
            raise ValueError(f"unsupported inference routing mode: {self.mode!r}")
        if self.pool_request_concurrency < 0:
            raise ValueError("pool_request_concurrency must be non-negative")
        if self.local_request_reserve < 0:
            raise ValueError("local_request_reserve must be non-negative")
        if self.max_queue <= 0:
            raise ValueError("max_queue must be positive")
        if self.request_timeout_s <= 0:
            raise ValueError("request_timeout_s must be positive")
        if self.max_context_tokens <= 0:
            raise ValueError("max_context_tokens must be positive")
        if self.max_input_tokens <= 0:
            raise ValueError("max_input_tokens must be positive")
        if self.max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be positive")

    @property
    def pool_stream_requested(self) -> bool:
        return self.mode == INFERENCE_MODE_POOL

    @property
    def reserved(self) -> bool:
        return self.mode == INFERENCE_MODE_RESERVED


@dataclass(frozen=True)
class InferenceWorkItem:
    request_id: str
    method: str
    path: str
    payload: bytes
    headers: tuple[tuple[str, str], ...] = ()
    timeout_s: float | None = None


class LocalVllmError(RuntimeError):
    error_code = "local_execution_failed"


class LocalVllmUnavailable(LocalVllmError):
    error_code = "local_vllm_unavailable"


class LocalVllmTimeout(LocalVllmError):
    error_code = "deadline_exceeded"


class LocalVllmCancelled(LocalVllmError):
    error_code = "request_cancelled"


class LocalVllmBadRequest(LocalVllmError):
    error_code = "local_vllm_bad_request"


class ActivePoolInferenceRequest:
    def __init__(self, request_id: str) -> None:
        self.request_id = request_id
        self._lock = threading.Lock()
        self._cancelled = False
        self._cancel_reason = ""
        self._client: httpx.Client | None = None

    @property
    def cancelled(self) -> bool:
        with self._lock:
            return self._cancelled

    @property
    def cancel_reason(self) -> str:
        with self._lock:
            return self._cancel_reason

    def bind_client(self, client: httpx.Client) -> None:
        with self._lock:
            if self._cancelled:
                try:
                    client.close()
                finally:
                    raise LocalVllmCancelled(self._cancel_reason or "cancelled")
            self._client = client

    def clear_client(self, client: httpx.Client) -> None:
        with self._lock:
            if self._client is client:
                self._client = None

    def cancel(self, reason: str) -> bool:
        client: httpx.Client | None = None
        with self._lock:
            first = not self._cancelled
            self._cancelled = True
            self._cancel_reason = reason or "cancelled"
            client = self._client
        if client is not None:
            try:
                client.close()
            finally:
                emit_probe("local_vllm_abort", request_id=self.request_id, reason=self._cancel_reason)
        return first


class InferenceAdmissionController:
    """Future pool-request admission model.

    Local user requests are served by vLLM's normal HTTP stack and are never
    blocked here. The future pool stream will use this controller so routed
    pool inference has a bounded concurrency budget and cannot consume the
    local-request reserve by construction.
    """

    def __init__(self, config: InferenceRoutingConfig) -> None:
        self.config = config
        self._active_pool_requests = 0

    @property
    def active_pool_requests(self) -> int:
        return self._active_pool_requests

    def can_start_pool_request(self) -> bool:
        return self._active_pool_requests < self.config.pool_request_concurrency

    def start_pool_request(self) -> bool:
        if not self.can_start_pool_request():
            return False
        self._active_pool_requests += 1
        return True

    def finish_pool_request(self) -> None:
        if self._active_pool_requests > 0:
            self._active_pool_requests -= 1


class AkoyaInferenceStreamBoundary:
    """Disabled-by-default boundary for future pool-routed inference.

    This object intentionally does not open an InferenceRequestStream in the
    current release. It records the instance/session identity, local OpenAI
    endpoint, and admission policy so the later stream implementation has a
    tested place to attach without disturbing MiningStream.
    """

    def __init__(
        self,
        config: InferenceRoutingConfig,
        *,
        session_identity: PoolSessionIdentity,
        pool_client: AkoyaPoolClient | None = None,
    ) -> None:
        self.config = config
        self.session_identity = session_identity
        self.pool_client = pool_client
        self.admission = InferenceAdmissionController(config)
        self._queue: queue.Queue[InferenceWorkItem] = queue.Queue(maxsize=config.max_queue)
        self._stream: Any | None = None
        self._reader_thread: threading.Thread | None = None
        self._heartbeat_thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._started = False
        self._connected = False
        self._accepted_edge_id = ""
        self._accepted_generation = 0
        self._active_lock = threading.Lock()
        self._active_requests: dict[str, ActivePoolInferenceRequest] = {}

    @property
    def started(self) -> bool:
        return self._started

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def queued_requests(self) -> int:
        return self._queue.qsize()

    def start(self) -> None:
        self._started = True
        if self.config.mode == INFERENCE_MODE_OFF:
            self._connected = False
            LOG.info("Akoya pool inference stream disabled")
            self._emit_status("disabled")
            return

        if self.config.mode == INFERENCE_MODE_RESERVED:
            self._connected = False
            LOG.info(
                "Akoya pool inference stream reserved but not connected "
                "local_endpoint=%s pool_concurrency=%s local_reserve=%s",
                self.config.local_base_url,
                self.config.pool_request_concurrency,
                self.config.local_request_reserve,
            )
            self._emit_status("reserved")
            return

        if self.pool_client is None:
            self._connected = False
            self._emit_status("not_connected")
            raise RuntimeError("pool InferenceRequestStream requested without a pool client")

        hello = build_inference_hello(self.config, self.session_identity)
        self._stream = self.pool_client.miner_inference_stream(
            hello=hello,
            timeout=None,
        )
        self._connected = True
        self._reader_thread = threading.Thread(
            target=self._stream_reader_loop,
            name="akoya-inference-stream",
            daemon=True,
        )
        self._reader_thread.start()
        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop,
            name="akoya-inference-heartbeat",
            daemon=True,
        )
        self._heartbeat_thread.start()
        LOG.info(
            "Akoya pool inference stream connecting local_endpoint=%s pool_concurrency=%s",
            self.config.local_base_url,
            self.config.pool_request_concurrency,
        )
        self._emit_status("connecting")

    def stop(self) -> None:
        self._stop.set()
        self._cancel_all_active("stream_stopped")
        if self._stream is not None:
            self._stream.close()
        self._connected = False
        self._started = False

    def enqueue_future_pool_request(self, item: InferenceWorkItem) -> bool:
        if self.config.mode != INFERENCE_MODE_POOL:
            raise RuntimeError("pool-routed inference queue is reserved and not connected")
        try:
            self._queue.put_nowait(item)
            return True
        except queue.Full:
            return False

    def _stream_reader_loop(self) -> None:
        assert self._stream is not None
        try:
            for event in self._stream.events():
                if self._stop.is_set():
                    return
                self._handle_edge_event(event)
        except Exception as exc:
            if not self._stop.is_set():
                LOG.warning("Akoya inference stream stopped: %s", exc)
                emit_probe("inference_stream_error", code="stream_stopped", message=str(exc))
        finally:
            self._connected = False
            self._emit_status("disconnected")

    def _handle_edge_event(self, event: miner_pb2.EdgeInferenceEvent) -> None:
        kind = event.WhichOneof("kind")
        if kind == "accepted":
            self._accepted_edge_id = event.accepted.edge_id
            self._accepted_generation = int(event.accepted.inference_generation)
            LOG.info(
                "Akoya inference stream accepted edge_id=%s generation=%s",
                self._accepted_edge_id,
                self._accepted_generation,
            )
            emit_probe(
                "inference_stream_accepted",
                edge_id=self._accepted_edge_id,
                inference_generation=self._accepted_generation,
            )
            self._emit_status("connected")
            return
        if kind == "rejected":
            self._connected = False
            LOG.warning(
                "Akoya inference stream rejected code=%s message=%s",
                event.rejected.code,
                event.rejected.message,
            )
            emit_probe(
                "inference_stream_rejected",
                code=event.rejected.code,
                message=event.rejected.message,
            )
            return
        if kind == "request":
            self._start_request(event.request)
            return
        if kind == "cancel":
            LOG.info(
                "Akoya inference cancel received request_id=%s reason=%s",
                event.cancel.request_id,
                event.cancel.reason,
            )
            self._cancel_request(event.cancel.request_id, event.cancel.reason or "cancelled")
            emit_probe(
                "inference_request_cancelled_by_pool",
                request_id=event.cancel.request_id,
                reason=event.cancel.reason,
            )

    def _start_request(self, request: miner_pb2.InferenceRequest) -> None:
        if not self.admission.start_pool_request():
            emit_probe(
                "inference_request_rejected",
                request_id=request.request_id,
                reason="local_capacity_exhausted",
                active_pool_requests=self.admission.active_pool_requests,
                pool_request_concurrency=self.config.pool_request_concurrency,
            )
            self._send_error(
                request.request_id,
                "local_capacity_exhausted",
                "pool-routed inference concurrency is exhausted",
            )
            return

        active = ActivePoolInferenceRequest(request.request_id)
        with self._active_lock:
            self._active_requests[request.request_id] = active

        thread = threading.Thread(
            target=self._execute_request_thread,
            args=(request, active),
            name=f"akoya-inference-request-{request.request_id[:8]}",
            daemon=True,
        )
        thread.start()

    def _execute_request_thread(
        self,
        request: miner_pb2.InferenceRequest,
        active: ActivePoolInferenceRequest,
    ) -> None:
        started = time.monotonic()
        try:
            emit_probe(
                "inference_request_started",
                request_id=request.request_id,
                workload_type=request.workload_type,
                model=request.model,
                stream=request.stream,
            )
            if request.workload_type != "chat.completions":
                self._send_error(
                    request.request_id,
                    "unsupported_workload",
                    f"unsupported workload_type {request.workload_type!r}",
                )
                emit_probe(
                    "inference_request_failed",
                    request_id=request.request_id,
                    reason="unsupported_workload",
                    latency_ms=round((time.monotonic() - started) * 1000.0, 3),
                )
                return

            result = execute_chat_completion_request(
                request,
                local_base_url=self.config.local_base_url,
                timeout_s=self._request_timeout(request),
                cancellation=active,
            )
            if active.cancelled:
                emit_probe(
                    "inference_request_cancelled",
                    request_id=request.request_id,
                    reason=active.cancel_reason,
                    latency_ms=round((time.monotonic() - started) * 1000.0, 3),
                )
                return
            if result.usage:
                self._send_usage(request.request_id, result.usage)
            if result.content:
                self._send_text_delta(request.request_id, 1, result.content)
            self._send_finished(request.request_id, result.finish_reason, result.finish_json)
            emit_probe(
                "inference_request_finished",
                request_id=request.request_id,
                finish_reason=result.finish_reason,
                latency_ms=round((time.monotonic() - started) * 1000.0, 3),
            )
        except LocalVllmCancelled as exc:
            reason = active.cancel_reason or str(exc) or "cancelled"
            LOG.info("Akoya inference request cancelled request_id=%s reason=%s", request.request_id, reason)
            emit_probe(
                "inference_request_cancelled",
                request_id=request.request_id,
                reason=reason,
                latency_ms=round((time.monotonic() - started) * 1000.0, 3),
            )
        except LocalVllmError as exc:
            LOG.warning("Akoya inference request failed request_id=%s: %s", request.request_id, exc)
            code = exc.error_code
            self._send_error(request.request_id, code, str(exc))
            emit_probe(
                "inference_request_failed",
                request_id=request.request_id,
                reason=code,
                latency_ms=round((time.monotonic() - started) * 1000.0, 3),
            )
        except Exception as exc:
            LOG.warning("Akoya inference request failed request_id=%s: %s", request.request_id, exc)
            self._send_error(request.request_id, "local_execution_failed", str(exc))
            emit_probe(
                "inference_request_failed",
                request_id=request.request_id,
                reason="local_execution_failed",
                latency_ms=round((time.monotonic() - started) * 1000.0, 3),
            )
        finally:
            with self._active_lock:
                self._active_requests.pop(request.request_id, None)
            self.admission.finish_pool_request()

    def _cancel_request(self, request_id: str, reason: str) -> bool:
        with self._active_lock:
            active = self._active_requests.get(request_id)
        if active is None:
            return False
        return active.cancel(reason)

    def _cancel_all_active(self, reason: str) -> None:
        with self._active_lock:
            active = list(self._active_requests.values())
        for request in active:
            request.cancel(reason)

    def _request_timeout(self, request: miner_pb2.InferenceRequest) -> float:
        if request.deadline_unix_ms > 0:
            remaining = (request.deadline_unix_ms / 1000.0) - time.time()
            if remaining > 0:
                return max(1.0, min(self.config.request_timeout_s, remaining))
        return self.config.request_timeout_s

    def _heartbeat_loop(self) -> None:
        while not self._stop.wait(5.0):
            if self._stream is None:
                return
            self._stream.send_heartbeat(build_inference_heartbeat(self.config, self.admission))

    def _send_text_delta(self, request_id: str, seq: int, content: str) -> None:
        if self._stream is None:
            return
        self._stream.send_text_delta(
            miner_pb2.InferenceTextDelta(
                request_id=request_id,
                seq=seq,
                content=content,
            )
        )

    def _send_usage(self, request_id: str, usage: dict[str, Any]) -> None:
        if self._stream is None:
            return
        self._stream.send_usage(
            miner_pb2.InferenceUsage(
                request_id=request_id,
                usage_json=json.dumps(usage, separators=(",", ":")),
            )
        )

    def _send_finished(self, request_id: str, finish_reason: str, finish_json: dict[str, Any]) -> None:
        if self._stream is None:
            return
        self._stream.send_finished(
            miner_pb2.InferenceFinished(
                request_id=request_id,
                finish_reason=finish_reason or "stop",
                finish_json=json.dumps(finish_json, separators=(",", ":")),
            )
        )

    def _send_error(self, request_id: str, code: str, message: str) -> None:
        if self._stream is None:
            return
        self._stream.send_error(
            miner_pb2.InferenceError(
                request_id=request_id,
                code=code,
                message=message,
                error_json=json.dumps({"code": code, "message": message}, separators=(",", ":")),
            )
        )

    def _emit_status(self, state: str) -> None:
        emit_probe(
            "inference_stream_status",
            state=state,
            mode=self.config.mode,
            connected=self._connected,
            local_base_url=self.config.local_base_url,
            pool_request_concurrency=self.config.pool_request_concurrency,
            local_request_reserve=self.config.local_request_reserve,
            max_queue=self.config.max_queue,
            active_pool_requests=self.admission.active_pool_requests,
            **self.session_identity.labels(),
        )


def normalize_inference_mode(value: str | None, *, pool_enabled: bool) -> str:
    if not pool_enabled:
        return INFERENCE_MODE_OFF
    mode = (value or INFERENCE_MODE_RESERVED).strip().lower()
    if mode not in INFERENCE_MODES:
        raise ValueError(f"unsupported inference routing mode: {value!r}")
    return mode


def local_openai_base_url(host: str | None, port: int | None) -> str:
    bind_host = (host or "127.0.0.1").strip() or "127.0.0.1"
    if bind_host in {"0.0.0.0", "::"}:
        client_host = "127.0.0.1"
    else:
        client_host = bind_host.strip("[]")
    return f"http://{client_host}:{port or 8000}"


def build_inference_routing_config(
    *,
    mode: str,
    host: str | None,
    port: int | None,
    model_id: str,
    model_revision: str,
    pool_request_concurrency: int,
    local_request_reserve: int,
    max_queue: int,
    request_timeout_s: float,
    max_context_tokens: int = 4096,
    max_input_tokens: int | None = None,
    max_output_tokens: int = 1024,
    max_batch_tokens: int = 4096,
    runtime_name: str = "akoya-vllm",
    runtime_version: str = "akoya-vllm-miner/0.1.0",
) -> InferenceRoutingConfig:
    return InferenceRoutingConfig(
        mode=mode,
        local_base_url=local_openai_base_url(host, port),
        model_id=model_id,
        model_revision=model_revision,
        pool_request_concurrency=pool_request_concurrency,
        local_request_reserve=local_request_reserve,
        max_queue=max_queue,
        request_timeout_s=request_timeout_s,
        max_context_tokens=max_context_tokens,
        max_input_tokens=max_input_tokens or max_context_tokens,
        max_output_tokens=max_output_tokens,
        max_batch_tokens=max_batch_tokens,
        runtime_name=runtime_name,
        runtime_version=runtime_version,
    )


@dataclass(frozen=True)
class ChatCompletionResult:
    content: str
    finish_reason: str
    usage: dict[str, Any]
    finish_json: dict[str, Any]


def build_inference_hello(
    config: InferenceRoutingConfig,
    identity: PoolSessionIdentity,
) -> miner_pb2.InferenceHello:
    capability_json = json.dumps(
        {
            "tokenizer_id": config.model_id,
            "tokenizer_revision": config.model_revision,
            "chat_template_id": config.model_id,
            "quantization": config.quantization,
            "max_context_tokens": config.max_context_tokens,
            "max_input_tokens": config.max_input_tokens,
            "max_output_tokens": config.max_output_tokens,
            "max_batch_tokens": config.max_batch_tokens,
            "supports_streaming": True,
            "supports_chat": True,
            "supports_json_mode": False,
            "supports_tool_calling": False,
        },
        separators=(",", ":"),
    )
    return miner_pb2.InferenceHello(
        session_token=identity.session_token,
        mining_protocol_version=3,
        inference_protocol_version=1,
        miner_runtime_name=config.runtime_name,
        miner_runtime_version=config.runtime_version,
        capabilities=[
            miner_pb2.InferenceCapability(
                workload_type="chat.completions",
                model_id=config.model_id,
                model_revision=config.model_revision,
                aliases=[config.model_id],
                display_name=config.model_id,
                owner="akoya",
                license="unknown",
                runtime_name=config.runtime_name,
                runtime_version=config.runtime_version,
                capability_json=capability_json,
            )
        ],
        runtime_slots=[
            miner_pb2.InferenceRuntimeSlot(
                slot_id="vllm-0",
                workload_types=["chat.completions"],
                model_ids=[config.model_id],
                max_concurrency=max(1, config.pool_request_concurrency),
                max_inflight_cost_units=max(1, config.max_context_tokens * max(1, config.pool_request_concurrency)),
                available_cost_units=max(1, config.max_context_tokens * max(1, config.pool_request_concurrency)),
                topology_json=json.dumps(
                    {
                        "local_base_url": config.local_base_url,
                        "local_request_reserve": config.local_request_reserve,
                    },
                    separators=(",", ":"),
                ),
            )
        ],
    )


def build_inference_heartbeat(
    config: InferenceRoutingConfig,
    admission: InferenceAdmissionController,
) -> miner_pb2.InferenceHeartbeat:
    available = max(0, config.pool_request_concurrency - admission.active_pool_requests)
    return miner_pb2.InferenceHeartbeat(
        draining=False,
        failure_rate=0.0,
        slots=[
            miner_pb2.InferenceSlotHeartbeat(
                slot_id="vllm-0",
                inflight_requests=admission.active_pool_requests,
                queue_depth=0,
                available_cost_units=max(1, config.max_context_tokens * max(1, available)),
                avg_ttft_ms=0.0,
                avg_prefill_tokens_per_second=0.0,
                avg_decode_tokens_per_second=0.0,
                health_json='{"status":"ok"}',
            )
        ],
    )


def execute_chat_completion_request(
    request: miner_pb2.InferenceRequest,
    *,
    local_base_url: str,
    timeout_s: float,
    cancellation: ActivePoolInferenceRequest | None = None,
) -> ChatCompletionResult:
    payload = json.loads(request.payload_json or "{}")
    payload["model"] = request.model
    payload["stream"] = False
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    url = local_base_url.rstrip("/") + "/v1/chat/completions"
    timeout = httpx.Timeout(timeout_s, connect=min(10.0, timeout_s))
    client = httpx.Client(timeout=timeout)
    result_queue: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=1)

    def _post() -> None:
        try:
            response = client.post(url, content=body, headers={"Content-Type": "application/json"})
            result_queue.put_nowait(
                (
                    "ok",
                    {
                        "status_code": response.status_code,
                        "content": response.content,
                        "text": response.text,
                    },
                )
            )
        except BaseException as exc:  # noqa: BLE001
            try:
                result_queue.put_nowait(("error", exc))
            except queue.Full:
                pass

    try:
        if cancellation is not None:
            cancellation.bind_client(client)
        worker = threading.Thread(target=_post, name="akoya-local-vllm-request", daemon=True)
        worker.start()
        deadline = time.monotonic() + max(0.1, timeout_s)
        while True:
            try:
                status, value = result_queue.get(timeout=0.05)
                break
            except queue.Empty:
                if cancellation is not None and cancellation.cancelled:
                    client.close()
                    raise LocalVllmCancelled(cancellation.cancel_reason or "cancelled")
                if time.monotonic() >= deadline:
                    client.close()
                    raise LocalVllmTimeout("local vLLM request timed out")
        if status == "error":
            raise value
        response_info = value
        response_body = response_info["content"]
        if response_info["status_code"] >= 400:
            error_cls: type[LocalVllmError] = (
                LocalVllmBadRequest if response_info["status_code"] < 500 else LocalVllmUnavailable
            )
            raise error_cls(
                f"local vLLM returned HTTP {response_info['status_code']}: {response_info['text']}"
            )
    except httpx.TimeoutException as exc:
        raise LocalVllmTimeout("local vLLM request timed out") from exc
    except httpx.RequestError as exc:
        if cancellation is not None and cancellation.cancelled:
            raise LocalVllmCancelled(cancellation.cancel_reason or "cancelled") from exc
        raise LocalVllmUnavailable(f"local vLLM request failed: {exc}") from exc
    finally:
        if cancellation is not None:
            cancellation.clear_client(client)
        client.close()

    try:
        data = json.loads(response_body.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise LocalVllmError("local vLLM returned invalid JSON") from exc
    choices = data.get("choices") or []
    first = choices[0] if choices else {}
    message = first.get("message") or {}
    content = message.get("content")
    if content is None:
        content = first.get("text") or ""
    usage = data.get("usage") or {}
    finish_reason = first.get("finish_reason") or "stop"
    return ChatCompletionResult(
        content=str(content),
        finish_reason=str(finish_reason),
        usage=usage if isinstance(usage, dict) else {},
        finish_json={
            "id": data.get("id", ""),
            "object": data.get("object", ""),
            "created": data.get("created", 0),
            "model": data.get("model", request.model),
        },
    )
