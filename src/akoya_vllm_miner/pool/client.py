from __future__ import annotations

from dataclasses import dataclass, field
import queue
import time
from typing import Sequence
from urllib.parse import urlparse

import grpc

from . import miner_pb2, miner_pb2_grpc


PROTOCOL_VERSION_USEFUL_VLLM = 3


@dataclass(frozen=True)
class GpuCard:
    uuid: str
    model: str
    index: int = 0
    hashrate: float = 0.0


@dataclass(frozen=True)
class UsefulModelCapability:
    model_id: str
    model_revision: str = ""
    layer_ids: tuple[str, ...] = ()
    moe_e: int = 0
    moe_top_k: int = 0


@dataclass(frozen=True)
class UsefulMinerCapabilities:
    models: tuple[UsefulModelCapability, ...]
    native_library_version: str = ""
    cuda_arch: str = ""
    gpu_memory_bytes: int = 0
    max_context_tokens: int = 0
    max_batch_tokens: int = 0
    adapter_version: int = 1
    adapter_q: int = 8


@dataclass(frozen=True)
class PoolRegisterConfig:
    wallet_address: str
    worker_name: str
    capabilities: UsefulMinerCapabilities
    gpu_cards: tuple[GpuCard, ...] = ()
    claimed_total_hashrate: float = 0.0
    miner_version: str = "akoya-vllm-miner/0.1.0"
    git_sha: str = ""
    k: int = 64
    miner_id: bytes = b""
    identity_key: str = ""


@dataclass(frozen=True)
class RegisterResult:
    success: bool
    miner_id: bytes
    session_token: str
    identity_key: str
    initial_difficulty_nbits: int
    pool_id: bytes
    error_message: str


@dataclass(frozen=True)
class UsefulJobResult:
    job_id: bytes
    sigma: bytes
    target_nbits: int
    network_target_nbits: int
    block_height: int
    pool_seed: bytes
    audit_k: int
    useful_job: miner_pb2.UsefulJob


@dataclass(frozen=True)
class ShareSubmitResult:
    computed_hash: bytes
    accepted: bool
    outcome: str
    message: str
    is_block_find: bool


class PoolProtocolError(ValueError):
    pass


def normalize_grpc_address(address: str) -> tuple[str, bool]:
    parsed = urlparse(address)
    if parsed.scheme in {"http", "https"}:
        host = parsed.hostname
        if not host:
            raise PoolProtocolError(f"invalid gRPC endpoint: {address!r}")
        port = f":{parsed.port}" if parsed.port is not None else ""
        return f"{host}{port}", parsed.scheme == "https"
    return address.removeprefix("grpc://").rstrip("/"), False


def _validate_register_config(config: PoolRegisterConfig) -> None:
    if not config.wallet_address.strip():
        raise PoolProtocolError("wallet_address is required")
    if not config.worker_name.strip():
        raise PoolProtocolError("worker_name is required")
    if not config.capabilities.models:
        raise PoolProtocolError("at least one useful model capability is required")
    if config.capabilities.adapter_version <= 0:
        raise PoolProtocolError("adapter_version must be positive")
    if config.capabilities.adapter_q <= 0:
        raise PoolProtocolError("adapter_q must be positive")
    if config.miner_id and len(config.miner_id) != 16:
        raise PoolProtocolError("miner_id must be empty or 16 bytes")
    for model in config.capabilities.models:
        if not model.model_id.strip():
            raise PoolProtocolError("model_id is required")
        if (model.moe_e == 0) != (model.moe_top_k == 0):
            raise PoolProtocolError("moe_e and moe_top_k must both be zero or both be non-zero")
        if model.moe_e < 0 or model.moe_top_k < 0:
            raise PoolProtocolError("moe_e and moe_top_k cannot be negative")
        if model.moe_e > 0xFFFF or model.moe_top_k > 0xFFFF:
            raise PoolProtocolError("moe_e and moe_top_k must fit uint16")
        if model.moe_e and model.moe_top_k >= model.moe_e:
            raise PoolProtocolError("moe_top_k must be less than moe_e")


def _pb_gpu_cards(cards: Sequence[GpuCard]) -> list[miner_pb2.GpuCard]:
    return [
        miner_pb2.GpuCard(
            uuid=card.uuid,
            model=card.model,
            index=card.index,
            hashrate=card.hashrate,
        )
        for card in cards
    ]


def _pb_useful_capabilities(
    capabilities: UsefulMinerCapabilities,
) -> miner_pb2.UsefulMinerCapabilities:
    pb = miner_pb2.UsefulMinerCapabilities(
        native_library_version=capabilities.native_library_version,
        cuda_arch=capabilities.cuda_arch,
        gpu_memory_bytes=capabilities.gpu_memory_bytes,
        max_context_tokens=capabilities.max_context_tokens,
        max_batch_tokens=capabilities.max_batch_tokens,
        adapter_version=capabilities.adapter_version,
        adapter_q=capabilities.adapter_q,
    )
    for model in capabilities.models:
        pb_model = pb.models.add(
            model_id=model.model_id,
            model_revision=model.model_revision,
            moe_e=model.moe_e,
            moe_top_k=model.moe_top_k,
        )
        pb_model.layer_ids.extend(model.layer_ids)
    return pb


def build_register_request(config: PoolRegisterConfig) -> miner_pb2.RegisterRequest:
    """Build the protocol v3 RegisterRequest sent by useful vLLM miners."""

    _validate_register_config(config)
    request = miner_pb2.RegisterRequest(
        miner_id=config.miner_id,
        identity_key=config.identity_key,
        wallet_address=config.wallet_address,
        worker_name=config.worker_name,
        claimed_total_hashrate=config.claimed_total_hashrate,
        miner_version=config.miner_version,
        git_sha=config.git_sha,
        protocol_version=PROTOCOL_VERSION_USEFUL_VLLM,
        k=config.k,
        useful_capabilities=_pb_useful_capabilities(config.capabilities),
    )
    request.gpu_cards.extend(_pb_gpu_cards(config.gpu_cards))
    return request


def build_auth_event(miner_id: bytes, session_token: str, *, seq: int = 1) -> miner_pb2.MinerEvent:
    if len(miner_id) != 16:
        raise PoolProtocolError("miner_id must be 16 bytes")
    if not session_token:
        raise PoolProtocolError("session_token is required")
    return miner_pb2.MinerEvent(
        seq=seq,
        auth=miner_pb2.AuthEvent(miner_id=miner_id, session_token=session_token),
    )


def useful_job_from_assignment(job: miner_pb2.JobAssignment) -> UsefulJobResult:
    if job.protocol_version != PROTOCOL_VERSION_USEFUL_VLLM:
        raise PoolProtocolError(f"expected protocol_version 3 job, got {job.protocol_version}")
    if len(job.b_seed) != 32:
        raise PoolProtocolError(
            f"expected 32-byte pool_seed in JobAssignment.b_seed, got {len(job.b_seed)}"
        )
    if not job.HasField("useful_job"):
        raise PoolProtocolError("V3 job missing useful_job")
    return UsefulJobResult(
        job_id=bytes(job.job_id),
        sigma=bytes(job.sigma),
        target_nbits=job.target_nbits,
        network_target_nbits=job.network_target_nbits,
        block_height=job.block_height,
        pool_seed=bytes(job.b_seed),
        audit_k=job.audit_k,
        useful_job=job.useful_job,
    )


class MiningStreamSession:
    def __init__(
        self,
        stub: miner_pb2_grpc.MinerServiceStub,
        *,
        miner_id: bytes,
        session_token: str,
        timeout: float | None,
    ) -> None:
        self._queue: queue.Queue[miner_pb2.MinerEvent | None] = queue.Queue()
        self._seq = 1
        self._closed = False
        self._queue.put(build_auth_event(miner_id, session_token, seq=self._seq))
        self._responses = stub.MiningStream(self._event_iter(), timeout=timeout)

    def _event_iter(self):
        while True:
            event = self._queue.get()
            if event is None:
                return
            yield event

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._queue.put(None)

    def __enter__(self) -> MiningStreamSession:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def submit_share(self, share: miner_pb2.ShareSubmission) -> None:
        self._seq += 1
        self._queue.put(miner_pb2.MinerEvent(seq=self._seq, share=share))

    def send_heartbeat(self, heartbeat: miner_pb2.Heartbeat) -> None:
        self._seq += 1
        self._queue.put(miner_pb2.MinerEvent(seq=self._seq, heartbeat=heartbeat))

    def events(self):
        return self._responses

    def wait_for_useful_job(self, *, timeout: float = 30.0) -> UsefulJobResult:
        deadline = time.monotonic() + timeout
        for event in self._responses:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            kind = event.WhichOneof("event")
            if kind == "job":
                return useful_job_from_assignment(event.job)
            if kind == "error" and event.error.fatal:
                raise PoolProtocolError(f"fatal pool error: {event.error.code}: {event.error.message}")
        raise TimeoutError("timed out waiting for useful V3 job")

    def wait_for_share_result(self, *, timeout: float = 30.0) -> ShareSubmitResult:
        deadline = time.monotonic() + timeout
        for event in self._responses:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            kind = event.WhichOneof("event")
            if kind == "share_result":
                result = event.share_result
                return ShareSubmitResult(
                    computed_hash=bytes(result.computed_hash),
                    accepted=result.accepted,
                    outcome=result.outcome,
                    message=result.message,
                    is_block_find=result.is_block_find,
                )
            if kind == "error" and event.error.fatal:
                raise PoolProtocolError(f"fatal pool error: {event.error.code}: {event.error.message}")
        raise TimeoutError("timed out waiting for share result")


class MinerInferenceStreamSession:
    def __init__(
        self,
        stub: miner_pb2_grpc.MinerServiceStub,
        *,
        hello: miner_pb2.InferenceHello,
        timeout: float | None,
    ) -> None:
        self._queue: queue.Queue[miner_pb2.MinerInferenceEvent | None] = queue.Queue()
        self._seq = 1
        self._closed = False
        self._queue.put(miner_pb2.MinerInferenceEvent(seq=self._seq, hello=hello))
        self._responses = stub.MinerInferenceStream(self._event_iter(), timeout=timeout)

    def _event_iter(self):
        while True:
            event = self._queue.get()
            if event is None:
                return
            yield event

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._queue.put(None)

    def __enter__(self) -> MinerInferenceStreamSession:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def _send(self, event: miner_pb2.MinerInferenceEvent) -> None:
        self._seq += 1
        event.seq = self._seq
        self._queue.put(event)

    def send_heartbeat(self, heartbeat: miner_pb2.InferenceHeartbeat) -> None:
        self._send(miner_pb2.MinerInferenceEvent(heartbeat=heartbeat))

    def send_text_delta(self, delta: miner_pb2.InferenceTextDelta) -> None:
        self._send(miner_pb2.MinerInferenceEvent(text_delta=delta))

    def send_progress(self, progress: miner_pb2.InferenceProgress) -> None:
        self._send(miner_pb2.MinerInferenceEvent(progress=progress))

    def send_usage(self, usage: miner_pb2.InferenceUsage) -> None:
        self._send(miner_pb2.MinerInferenceEvent(usage=usage))

    def send_finished(self, finished: miner_pb2.InferenceFinished) -> None:
        self._send(miner_pb2.MinerInferenceEvent(finished=finished))

    def send_error(self, error: miner_pb2.InferenceError) -> None:
        self._send(miner_pb2.MinerInferenceEvent(error=error))

    def events(self):
        return self._responses


class AkoyaPoolClient:
    def __init__(
        self,
        address: str,
        *,
        secure: bool = False,
        root_certificates: bytes | None = None,
        options: Sequence[tuple[str, object]] | None = None,
    ) -> None:
        normalized_address, inferred_secure = normalize_grpc_address(address)
        self.address = normalized_address
        secure = secure or inferred_secure
        if secure:
            credentials = grpc.ssl_channel_credentials(root_certificates=root_certificates)
            self._channel = grpc.secure_channel(normalized_address, credentials, options=options)
        else:
            self._channel = grpc.insecure_channel(normalized_address, options=options)
        self._stub = miner_pb2_grpc.MinerServiceStub(self._channel)

    def close(self) -> None:
        self._channel.close()

    def __enter__(self) -> AkoyaPoolClient:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def register(self, config: PoolRegisterConfig, *, timeout: float | None = 10.0) -> RegisterResult:
        response = self._stub.Register(build_register_request(config), timeout=timeout)
        return RegisterResult(
            success=response.success,
            miner_id=bytes(response.miner_id),
            session_token=response.session_token,
            identity_key=response.identity_key,
            initial_difficulty_nbits=response.initial_difficulty_nbits,
            pool_id=bytes(response.pool_id),
            error_message=response.error_message,
        )

    def mining_stream(
        self,
        *,
        miner_id: bytes,
        session_token: str,
        timeout: float | None = None,
    ) -> MiningStreamSession:
        return MiningStreamSession(
            self._stub,
            miner_id=miner_id,
            session_token=session_token,
            timeout=timeout,
        )

    def miner_inference_stream(
        self,
        *,
        hello: miner_pb2.InferenceHello,
        timeout: float | None = None,
    ) -> MinerInferenceStreamSession:
        return MinerInferenceStreamSession(
            self._stub,
            hello=hello,
            timeout=timeout,
        )
