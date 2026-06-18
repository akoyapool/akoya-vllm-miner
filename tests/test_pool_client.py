from __future__ import annotations

import subprocess

import pytest

from akoya_vllm_miner.pool import (
    GpuCard,
    PoolRegisterConfig,
    UsefulMinerCapabilities,
    UsefulModelCapability,
    build_auth_event,
    build_register_request,
    useful_job_from_assignment,
)
from akoya_vllm_miner.pool import miner_pb2
from akoya_vllm_miner.pool.client import (
    MinerInferenceStreamSession,
    PoolProtocolError,
    normalize_grpc_address,
)
from akoya_vllm_miner.runtime.pool_submitter import detect_visible_gpus


def _config() -> PoolRegisterConfig:
    return PoolRegisterConfig(
        wallet_address="testnet-wallet-placeholder",
        worker_name="useful-worker-test",
        miner_version="akoya-vllm-miner/test",
        git_sha="abc1234",
        claimed_total_hashrate=123.5,
        k=64,
        gpu_cards=(
            GpuCard(
                uuid="GPU-test",
                model="AKOYA-GPU-SM86-12GB",
                index=0,
                hashrate=123.5,
            ),
        ),
        capabilities=UsefulMinerCapabilities(
            native_library_version="pearl_gemm_capi/ampere abi2",
            cuda_arch="sm86",
            gpu_memory_bytes=12 * 1024 * 1024 * 1024,
            max_context_tokens=512,
            max_batch_tokens=384,
            adapter_version=1,
            adapter_q=8,
            models=(
                UsefulModelCapability(
                    model_id="pearl-ai/Llama-3.1-8B-Instruct-pearl",
                    model_revision="local-test",
                    layer_ids=("model.layers.0.self_attn.o_proj",),
                    moe_e=0,
                    moe_top_k=0,
                ),
            ),
        ),
    )


def test_build_register_request_uses_protocol_v3_and_useful_capabilities():
    request = build_register_request(_config())

    assert request.protocol_version == 3
    assert request.worker_name == "useful-worker-test"
    assert request.miner_version == "akoya-vllm-miner/test"
    assert request.git_sha == "abc1234"
    assert request.k == 64
    assert len(request.gpu_cards) == 1
    assert request.gpu_cards[0].model == "AKOYA-GPU-SM86-12GB"

    caps = request.useful_capabilities
    assert caps.native_library_version == "pearl_gemm_capi/ampere abi2"
    assert caps.cuda_arch == "sm86"
    assert caps.gpu_memory_bytes == 12 * 1024 * 1024 * 1024
    assert caps.max_context_tokens == 512
    assert caps.max_batch_tokens == 384
    assert caps.adapter_version == 1
    assert caps.adapter_q == 8
    assert len(caps.models) == 1
    assert caps.models[0].model_id == "pearl-ai/Llama-3.1-8B-Instruct-pearl"
    assert caps.models[0].model_revision == "local-test"
    assert list(caps.models[0].layer_ids) == ["model.layers.0.self_attn.o_proj"]
    assert caps.models[0].moe_e == 0
    assert caps.models[0].moe_top_k == 0


def test_build_register_request_advertises_moe_shape():
    config = _config()
    config = PoolRegisterConfig(
        wallet_address=config.wallet_address,
        worker_name=config.worker_name,
        miner_version=config.miner_version,
        git_sha=config.git_sha,
        claimed_total_hashrate=config.claimed_total_hashrate,
        k=config.k,
        gpu_cards=config.gpu_cards,
        capabilities=UsefulMinerCapabilities(
            native_library_version=config.capabilities.native_library_version,
            cuda_arch=config.capabilities.cuda_arch,
            gpu_memory_bytes=config.capabilities.gpu_memory_bytes,
            max_context_tokens=config.capabilities.max_context_tokens,
            max_batch_tokens=config.capabilities.max_batch_tokens,
            adapter_version=config.capabilities.adapter_version,
            adapter_q=config.capabilities.adapter_q,
            models=(
                UsefulModelCapability(
                    model_id="pearl/moe-test",
                    model_revision="local-test",
                    layer_ids=("model.layers.0.block_sparse_moe",),
                    moe_e=8,
                    moe_top_k=2,
                ),
            ),
        ),
    )

    request = build_register_request(config)

    assert request.useful_capabilities.models[0].moe_e == 8
    assert request.useful_capabilities.models[0].moe_top_k == 2


def test_build_register_request_rejects_malformed_moe_shape():
    config = _config()
    bad = PoolRegisterConfig(
        wallet_address=config.wallet_address,
        worker_name=config.worker_name,
        capabilities=UsefulMinerCapabilities(
            models=(
                UsefulModelCapability(
                    model_id="pearl/moe-test",
                    moe_e=8,
                    moe_top_k=8,
                ),
            )
        ),
    )

    with pytest.raises(PoolProtocolError, match="moe_top_k"):
        build_register_request(bad)


def test_detect_visible_gpus_can_be_disabled_for_local_diagnostics(monkeypatch):
    monkeypatch.setenv("AKOYA_VLLM_DISABLE_GPU_AUTO_DETECT", "1")

    cards = detect_visible_gpus(
        fallback_model="AKOYA-TEST-HARNESS",
        fallback_uuid="GPU-local-proof",
        fallback_memory_bytes=12 * 1024 * 1024 * 1024,
    )

    assert cards == (
        GpuCard(uuid="GPU-local-proof", model="AKOYA-TEST-HARNESS", index=0),
    )


def test_detect_visible_gpus_applies_model_override_to_nvidia_smi_cards(monkeypatch):
    def fake_run(*args, **kwargs):
        return subprocess.CompletedProcess(
            args=args[0],
            returncode=0,
            stdout="0, GPU-real-0, AKOYA-GPU-SM86-12GB, 12288\n"
            "1, GPU-real-1, AKOYA-GPU-SM89-24GB, 24564\n",
            stderr="",
        )

    monkeypatch.setattr("akoya_vllm_miner.runtime.pool_submitter.subprocess.run", fake_run)

    cards = detect_visible_gpus(
        fallback_model="fallback",
        fallback_uuid="GPU-fallback",
        fallback_memory_bytes=12 * 1024 * 1024 * 1024,
        model_override="AKOYA-LOCAL-LOWDIFF",
    )

    assert cards == (
        GpuCard(uuid="GPU-real-0", model="AKOYA-LOCAL-LOWDIFF", index=0),
        GpuCard(uuid="GPU-real-1", model="AKOYA-LOCAL-LOWDIFF", index=1),
    )


def test_normalize_grpc_address_accepts_local_http_endpoint():
    assert normalize_grpc_address("http://localhost:9050/") == ("localhost:9050", False)
    assert normalize_grpc_address("https://pool.example:443/") == ("pool.example:443", True)
    assert normalize_grpc_address("localhost:9050") == ("localhost:9050", False)


def test_register_request_round_trips_through_proto_bytes():
    request = build_register_request(_config())

    decoded = miner_pb2.RegisterRequest.FromString(request.SerializeToString())

    assert decoded.protocol_version == 3
    assert decoded.useful_capabilities.models[0].model_id == request.useful_capabilities.models[0].model_id
    assert decoded.useful_capabilities.adapter_q == 8


def test_build_register_request_rejects_missing_useful_models():
    config = PoolRegisterConfig(
        wallet_address="testnet-wallet-placeholder",
        worker_name="bad",
        capabilities=UsefulMinerCapabilities(models=()),
    )

    with pytest.raises(PoolProtocolError, match="model"):
        build_register_request(config)


def test_build_auth_event_sets_miner_id_and_session_token():
    event = build_auth_event(b"\x11" * 16, "session-token", seq=7)

    assert event.seq == 7
    assert event.WhichOneof("event") == "auth"
    assert event.auth.miner_id == b"\x11" * 16
    assert event.auth.session_token == "session-token"


def test_useful_job_from_assignment_requires_v3_bseed_and_useful_job():
    job = miner_pb2.JobAssignment(
        job_id=b"\x22" * 16,
        sigma=b"\x33" * 32,
        target_nbits=0x1D00FFFF,
        network_target_nbits=0x1D00AAAA,
        block_height=123,
        protocol_version=3,
        b_seed=b"\x44" * 32,
        audit_k=8,
        useful_job=miner_pb2.UsefulJob(model_id="model", moe_e=8, moe_top_k=2),
    )

    parsed = useful_job_from_assignment(job)

    assert parsed.job_id == b"\x22" * 16
    assert parsed.sigma == b"\x33" * 32
    assert parsed.pool_seed == b"\x44" * 32
    assert parsed.target_nbits == 0x1D00FFFF
    assert parsed.network_target_nbits == 0x1D00AAAA
    assert parsed.audit_k == 8
    assert parsed.useful_job.model_id == "model"
    assert parsed.useful_job.moe_e == 8
    assert parsed.useful_job.moe_top_k == 2


def test_miner_inference_stream_session_sends_hello_first():
    captured = []

    class _FakeStub:
        def MinerInferenceStream(self, request_iter, timeout=None):
            first = next(request_iter)
            captured.append(first)
            return iter(
                [
                    miner_pb2.EdgeInferenceEvent(
                        accepted=miner_pb2.InferenceAccepted(
                            edge_id="edge-a",
                            inference_generation=1,
                        )
                    )
                ]
            )

    hello = miner_pb2.InferenceHello(
        session_token="session-token",
        mining_protocol_version=3,
        inference_protocol_version=1,
    )
    session = MinerInferenceStreamSession(_FakeStub(), hello=hello, timeout=None)

    event = next(session.events())
    session.close()

    assert captured[0].seq == 1
    assert captured[0].WhichOneof("kind") == "hello"
    assert captured[0].hello.session_token == "session-token"
    assert event.WhichOneof("kind") == "accepted"
