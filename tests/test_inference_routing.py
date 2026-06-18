from __future__ import annotations

import json
import time
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from akoya_vllm_miner.pool import miner_pb2
from akoya_vllm_miner.runtime import inference_routing
from akoya_vllm_miner.runtime.inference_routing import (
    ActivePoolInferenceRequest,
    AkoyaInferenceStreamBoundary,
    ChatCompletionResult,
    InferenceRoutingConfig,
    InferenceWorkItem,
    LocalVllmBadRequest,
    LocalVllmCancelled,
    LocalVllmUnavailable,
    PoolSessionIdentity,
    build_inference_hello,
    build_inference_routing_config,
    execute_chat_completion_request,
    local_openai_base_url,
    normalize_inference_mode,
)


def _identity() -> PoolSessionIdentity:
    return PoolSessionIdentity(
        miner_id=b"\x11" * 16,
        pool_id=b"\x22" * 32,
        session_token="session-token",
        worker_name="worker-a",
        model_id="model-a",
        model_revision="rev-a",
    )


def _config(mode: str = "reserved") -> InferenceRoutingConfig:
    return InferenceRoutingConfig(
        mode=mode,
        local_base_url="http://127.0.0.1:8000",
        model_id="model-a",
        model_revision="rev-a",
        pool_request_concurrency=2,
        local_request_reserve=4,
        max_queue=8,
        request_timeout_s=30.0,
    )


def test_reserved_inference_boundary_does_not_connect_pool_stream(tmp_path, monkeypatch):
    probe = tmp_path / "probe.jsonl"
    monkeypatch.setenv("AKOYA_VLLM_PROBE_FILE", str(probe))

    boundary = AkoyaInferenceStreamBoundary(_config("reserved"), session_identity=_identity())
    boundary.start()

    assert boundary.started is True
    assert boundary.connected is False
    events = [json.loads(line) for line in probe.read_text(encoding="utf-8").splitlines()]
    assert events[-1]["event"] == "inference_stream_status"
    assert events[-1]["state"] == "reserved"
    assert events[-1]["connected"] is False
    assert events[-1]["miner_id"] == (b"\x11" * 16).hex()
    assert events[-1]["local_base_url"] == "http://127.0.0.1:8000"


def test_pool_mode_executes_edge_request_and_returns_result(tmp_path, monkeypatch):
    probe = tmp_path / "probe.jsonl"
    monkeypatch.setenv("AKOYA_VLLM_PROBE_FILE", str(probe))

    request = miner_pb2.InferenceRequest(
        request_id="req-1",
        workload_type="chat.completions",
        model="model-a",
        payload_json=json.dumps(
            {
                "messages": [{"role": "user", "content": "say hi"}],
                "max_tokens": 4,
                "temperature": 0,
            }
        ),
        payload_schema_version=1,
        estimated_cost_units=8,
    )

    class _FakeStream:
        def __init__(self) -> None:
            self.sent: list[object] = []
            self.closed = False

        def events(self):
            yield miner_pb2.EdgeInferenceEvent(
                accepted=miner_pb2.InferenceAccepted(edge_id="edge-a", inference_generation=7)
            )
            yield miner_pb2.EdgeInferenceEvent(request=request)

        def close(self) -> None:
            self.closed = True

        def send_heartbeat(self, heartbeat):
            self.sent.append(heartbeat)

        def send_text_delta(self, delta):
            self.sent.append(delta)

        def send_usage(self, usage):
            self.sent.append(usage)

        def send_finished(self, finished):
            self.sent.append(finished)

        def send_error(self, error):
            self.sent.append(error)

    class _FakePoolClient:
        def __init__(self) -> None:
            self.hello = None
            self.stream = _FakeStream()

        def miner_inference_stream(self, *, hello, timeout=None):
            self.hello = hello
            return self.stream

    def _fake_execute(edge_request, *, local_base_url, timeout_s, cancellation=None):
        assert edge_request.request_id == "req-1"
        assert local_base_url == "http://127.0.0.1:8000"
        return ChatCompletionResult(
            content="hi",
            finish_reason="stop",
            usage={"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
            finish_json={"id": "chatcmpl-test"},
        )

    fake_client = _FakePoolClient()
    monkeypatch.setattr(inference_routing, "execute_chat_completion_request", _fake_execute)

    boundary = AkoyaInferenceStreamBoundary(
        _config("pool"),
        session_identity=_identity(),
        pool_client=fake_client,
    )
    boundary.start()
    try:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if any(isinstance(item, miner_pb2.InferenceFinished) for item in fake_client.stream.sent):
                break
            time.sleep(0.01)
    finally:
        boundary.stop()

    assert fake_client.hello is not None
    assert fake_client.hello.session_token == "session-token"
    assert fake_client.hello.mining_protocol_version == 3
    assert fake_client.hello.inference_protocol_version == 1
    assert any(
        isinstance(item, miner_pb2.InferenceTextDelta) and item.content == "hi"
        for item in fake_client.stream.sent
    )
    assert any(isinstance(item, miner_pb2.InferenceUsage) for item in fake_client.stream.sent)
    assert any(
        isinstance(item, miner_pb2.InferenceFinished) and item.finish_reason == "stop"
        for item in fake_client.stream.sent
    )


def test_future_pool_queue_is_not_available_in_reserved_mode():
    boundary = AkoyaInferenceStreamBoundary(_config("reserved"), session_identity=_identity())
    item = InferenceWorkItem(
        request_id="req-1",
        method="POST",
        path="/v1/chat/completions",
        payload=b"{}",
    )

    with pytest.raises(RuntimeError, match="reserved and not connected"):
        boundary.enqueue_future_pool_request(item)


def test_pool_request_admission_leaves_local_request_reserve():
    boundary = AkoyaInferenceStreamBoundary(_config("reserved"), session_identity=_identity())

    assert boundary.admission.start_pool_request() is True
    assert boundary.admission.start_pool_request() is True
    assert boundary.admission.start_pool_request() is False
    assert boundary.admission.active_pool_requests == 2

    boundary.admission.finish_pool_request()

    assert boundary.admission.active_pool_requests == 1
    assert boundary.admission.start_pool_request() is True


def test_pool_mode_rejects_overdelivered_request_when_local_admission_is_full(tmp_path, monkeypatch):
    probe = tmp_path / "probe.jsonl"
    monkeypatch.setenv("AKOYA_VLLM_PROBE_FILE", str(probe))

    request = miner_pb2.InferenceRequest(
        request_id="req-busy",
        workload_type="chat.completions",
        model="model-a",
        payload_json="{}",
    )

    class _FakeStream:
        def __init__(self) -> None:
            self.sent: list[object] = []

        def events(self):
            yield miner_pb2.EdgeInferenceEvent(
                accepted=miner_pb2.InferenceAccepted(edge_id="edge-a", inference_generation=1)
            )
            yield miner_pb2.EdgeInferenceEvent(request=request)

        def close(self) -> None:
            return

        def send_heartbeat(self, heartbeat):
            self.sent.append(heartbeat)

        def send_error(self, error):
            self.sent.append(error)

    class _FakePoolClient:
        def __init__(self) -> None:
            self.stream = _FakeStream()

        def miner_inference_stream(self, *, hello, timeout=None):
            return self.stream

    config = InferenceRoutingConfig(
        mode="pool",
        local_base_url="http://127.0.0.1:8000",
        model_id="model-a",
        model_revision="rev-a",
        pool_request_concurrency=0,
        local_request_reserve=4,
        max_queue=8,
        request_timeout_s=30.0,
    )
    fake_client = _FakePoolClient()
    boundary = AkoyaInferenceStreamBoundary(config, session_identity=_identity(), pool_client=fake_client)
    boundary.start()
    try:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if any(isinstance(item, miner_pb2.InferenceError) for item in fake_client.stream.sent):
                break
            time.sleep(0.01)
    finally:
        boundary.stop()

    errors = [item for item in fake_client.stream.sent if isinstance(item, miner_pb2.InferenceError)]
    assert errors
    assert errors[0].code == "local_capacity_exhausted"
    events = [json.loads(line) for line in probe.read_text(encoding="utf-8").splitlines()]
    assert any(ev["event"] == "inference_request_rejected" and ev["reason"] == "local_capacity_exhausted" for ev in events)


def test_local_openai_base_url_uses_client_reachable_loopback():
    assert local_openai_base_url("0.0.0.0", 8001) == "http://127.0.0.1:8001"
    assert local_openai_base_url("127.0.0.1", None) == "http://127.0.0.1:8000"


def test_inference_mode_normalization_disables_when_pool_is_disabled():
    assert normalize_inference_mode("reserved", pool_enabled=False) == "off"
    assert normalize_inference_mode(None, pool_enabled=True) == "reserved"


def test_build_inference_routing_config_records_served_endpoint():
    config = build_inference_routing_config(
        mode="reserved",
        host="0.0.0.0",
        port=8080,
        model_id="model-a",
        model_revision="rev-a",
        pool_request_concurrency=3,
        local_request_reserve=2,
        max_queue=16,
        request_timeout_s=45.0,
    )

    assert config.local_base_url == "http://127.0.0.1:8080"
    assert config.pool_request_concurrency == 3
    assert config.local_request_reserve == 2


def test_build_inference_hello_advertises_chat_capability():
    hello = build_inference_hello(_config("pool"), _identity())

    assert hello.session_token == "session-token"
    assert hello.capabilities[0].workload_type == "chat.completions"
    assert hello.capabilities[0].model_id == "model-a"
    capability = json.loads(hello.capabilities[0].capability_json)
    assert capability["supports_chat"] is True
    assert capability["supports_streaming"] is True
    assert capability["max_context_tokens"] == 4096
    assert hello.runtime_slots[0].max_concurrency == 2


def test_execute_chat_completion_request_calls_local_openai_server():
    captured: dict[str, object] = {}

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            captured["path"] = self.path
            captured["body"] = json.loads(body.decode("utf-8"))
            payload = {
                "id": "chatcmpl-local",
                "object": "chat.completion",
                "created": 1,
                "model": "model-a",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "local answer"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
            }
            encoded = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format, *args):  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        request = miner_pb2.InferenceRequest(
            request_id="req-http",
            workload_type="chat.completions",
            model="model-a",
            payload_json=json.dumps(
                {
                    "messages": [{"role": "user", "content": "hello"}],
                    "max_tokens": 8,
                    "stream": True,
                }
            ),
        )

        result = execute_chat_completion_request(
            request,
            local_base_url=f"http://127.0.0.1:{server.server_port}",
            timeout_s=5.0,
        )
    finally:
        server.shutdown()
        server.server_close()

    assert captured["path"] == "/v1/chat/completions"
    assert captured["body"]["model"] == "model-a"
    assert captured["body"]["stream"] is False
    assert result.content == "local answer"
    assert result.usage["total_tokens"] == 5


def test_execute_chat_completion_request_can_abort_inflight_local_vllm_call():
    started = threading.Event()

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            started.set()
            time.sleep(10.0)
            payload = {"choices": [{"message": {"content": "too late"}}]}
            encoded = json.dumps(payload).encode("utf-8")
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)
            except (BrokenPipeError, ConnectionResetError):
                return

        def log_message(self, format, *args):  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    active = ActivePoolInferenceRequest("req-cancel")
    request = miner_pb2.InferenceRequest(
        request_id="req-cancel",
        workload_type="chat.completions",
        model="model-a",
        payload_json=json.dumps({"messages": [{"role": "user", "content": "wait"}], "max_tokens": 1}),
    )
    result: dict[str, object] = {}

    def _run() -> None:
        try:
            execute_chat_completion_request(
                request,
                local_base_url=f"http://127.0.0.1:{server.server_port}",
                timeout_s=30.0,
                cancellation=active,
            )
        except Exception as exc:  # noqa: BLE001
            result["exception"] = exc

    worker = threading.Thread(target=_run, daemon=True)
    worker.start()
    try:
        assert started.wait(timeout=2.0)
        active.cancel("api_disconnect")
        worker.join(timeout=2.0)
    finally:
        server.shutdown()
        server.server_close()

    assert not worker.is_alive()
    assert isinstance(result.get("exception"), LocalVllmCancelled)


def test_execute_chat_completion_request_maps_local_vllm_unavailable():
    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            encoded = b'{"error":{"message":"service unavailable"}}'
            self.send_response(503)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format, *args):  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    request = miner_pb2.InferenceRequest(
        request_id="req-unavailable",
        workload_type="chat.completions",
        model="model-a",
        payload_json="{}",
    )

    try:
        with pytest.raises(LocalVllmUnavailable):
            execute_chat_completion_request(
                request,
                local_base_url=f"http://127.0.0.1:{server.server_port}",
                timeout_s=5.0,
            )
    finally:
        server.shutdown()
        server.server_close()


def test_execute_chat_completion_request_maps_local_vllm_bad_request():
    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            encoded = b'{"error":{"message":"bad request"}}'
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format, *args):  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    request = miner_pb2.InferenceRequest(
        request_id="req-bad",
        workload_type="chat.completions",
        model="model-a",
        payload_json="{}",
    )
    try:
        with pytest.raises(LocalVllmBadRequest):
            execute_chat_completion_request(
                request,
                local_base_url=f"http://127.0.0.1:{server.server_port}",
                timeout_s=5.0,
            )
    finally:
        server.shutdown()
        server.server_close()
