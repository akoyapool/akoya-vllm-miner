from __future__ import annotations

import json
import queue
import threading
import time
from dataclasses import replace

import numpy as np
import pytest

from akoya_vllm_miner.pool import miner_pb2
from akoya_vllm_miner.pool import GpuCard
from akoya_vllm_miner.runtime import worker_runtime
from akoya_vllm_miner.runtime.candidate import UsefulShareCandidate
from akoya_vllm_miner.runtime.coordinator import AkoyaPoolCoordinator, JobSnapshot
from akoya_vllm_miner.runtime.pool_submitter import PoolRuntimeConfig, build_pool_register_config
from akoya_vllm_miner.runtime.worker_runtime import AkoyaWorkerRuntime, QueuedShareCandidate, WorkerJobSnapshot


def _runtime_config() -> PoolRuntimeConfig:
    return PoolRuntimeConfig(
        address="http://127.0.0.1:9050/",
        wallet_address="regtest-wallet-placeholder",
        worker_name="worker",
        model_id="model",
        model_revision="local",
        layer_ids=("model.layers.0.self_attn.o_proj",),
        native_library_version="native",
        cuda_arch="sm86",
        gpu_model="fallback",
        gpu_uuid="fallback-uuid",
        gpu_index=0,
        gpu_memory_bytes=12 * 1024 * 1024 * 1024,
        max_context_tokens=512,
        max_batch_tokens=1024,
        gpu_cards=(
            GpuCard(uuid="GPU-0", model="AKOYA-GPU-SM89-A", index=0, hashrate=10.0),
            GpuCard(uuid="GPU-1", model="AKOYA-GPU-SM89-B", index=1, hashrate=11.0),
        ),
    )


def _job_snapshot() -> JobSnapshot:
    return JobSnapshot(
        job_id=b"\x11" * 16,
        sigma=b"\x22" * 32,
        target_nbits=0x207FFFFF,
        network_target_nbits=0x207FFFFF,
        block_height=1,
        pool_seed=b"\x33" * 32,
        audit_k=0,
        adapter_seed=b"\x44" * 32,
        adapter_version=1,
        adapter_q=8,
        pool_id=b"\x55" * 32,
    )


def _worker_job_snapshot() -> WorkerJobSnapshot:
    return WorkerJobSnapshot.from_ipc(_job_snapshot().to_ipc())


def _candidate_with_native_hash(native_hash: bytes) -> UsefulShareCandidate:
    return UsefulShareCandidate(
        a_matrix=np.zeros((2, 2), dtype=np.int8),
        b_t=np.zeros((2, 2), dtype=np.int8),
        layer_id="layer",
        shape="A=(2, 2) B_t=(2, 2)",
        source="test",
        native_pow_signal=True,
        native_data_hash=native_hash,
        native_data_meets_target=True,
    )


def test_worker_ignores_native_claimed_hash_by_default(monkeypatch):
    monkeypatch.delenv("AKOYA_VLLM_USE_NATIVE_CLAIMED_HASH", raising=False)

    assert worker_runtime._claimed_hash_override(_candidate_with_native_hash(b"\xaa" * 32)) is None


def test_worker_native_claimed_hash_override_is_explicit_opt_in(monkeypatch):
    native_hash = b"\xbb" * 32
    monkeypatch.setenv("AKOYA_VLLM_USE_NATIVE_CLAIMED_HASH", "1")

    assert worker_runtime._claimed_hash_override(_candidate_with_native_hash(native_hash)) == native_hash


def test_register_config_contains_all_visible_gpus():
    request = build_pool_register_config(_runtime_config())

    assert len(request.gpu_cards) == 2
    assert [card.uuid for card in request.gpu_cards] == ["GPU-0", "GPU-1"]
    assert request.claimed_total_hashrate == 0.0


def test_worker_receives_job_from_single_coordinator():
    coordinator = AkoyaPoolCoordinator(_runtime_config())
    coordinator._start_ipc_server()
    try:
        with coordinator._job_lock:
            coordinator._current_job = _job_snapshot()

        runtime = AkoyaWorkerRuntime(coordinator.endpoint)
        try:
            job = runtime.current_job()
        finally:
            runtime.stop()

        assert job is not None
        assert job.job_id == b"\x11" * 16
        assert job.pool_seed == b"\x33" * 32
        assert job.pool_context().pool_id == (b"\x55" * 32).hex()
    finally:
        coordinator.stop()


def test_worker_background_refreshes_job_without_request_path_poll(monkeypatch):
    monkeypatch.setenv("AKOYA_VLLM_JOB_REFRESH_INTERVAL_MS", "10")
    monkeypatch.setenv("AKOYA_VLLM_JOB_REFRESH_EMPTY_MS", "10")
    coordinator = AkoyaPoolCoordinator(_runtime_config())
    coordinator._start_ipc_server()
    try:
        runtime = AkoyaWorkerRuntime(coordinator.endpoint)
        try:
            with coordinator._job_lock:
                coordinator._current_job = _job_snapshot()

            deadline = time.monotonic() + 2.0
            job = None
            while time.monotonic() < deadline:
                with runtime._job_lock:
                    job = runtime._current_job
                if job is not None:
                    break
                time.sleep(0.02)
        finally:
            runtime.stop()

        assert job is not None
        assert job.job_id == b"\x11" * 16
        assert job.pool_seed == b"\x33" * 32
    finally:
        coordinator.stop()


def test_worker_background_refreshes_vardiff_target_change(monkeypatch):
    monkeypatch.setenv("AKOYA_VLLM_JOB_REFRESH_INTERVAL_MS", "10")
    monkeypatch.setenv("AKOYA_VLLM_JOB_REFRESH_EMPTY_MS", "10")
    coordinator = AkoyaPoolCoordinator(_runtime_config())
    coordinator._start_ipc_server()
    try:
        with coordinator._job_lock:
            coordinator._current_job = _job_snapshot()

        runtime = AkoyaWorkerRuntime(coordinator.endpoint)
        try:
            initial = runtime.current_job()
            assert initial is not None
            assert initial.target_nbits == 0x207FFFFF

            with coordinator._job_lock:
                coordinator._current_job = replace(coordinator._current_job, target_nbits=0x1B010000)

            deadline = time.monotonic() + 2.0
            updated = None
            while time.monotonic() < deadline:
                with runtime._job_lock:
                    updated = runtime._current_job
                if updated is not None and updated.target_nbits == 0x1B010000:
                    break
                time.sleep(0.02)
        finally:
            runtime.stop()

        assert updated is not None
        assert updated.job_id == b"\x11" * 16
        assert updated.target_nbits == 0x1B010000
    finally:
        coordinator.stop()


def test_worker_current_job_uses_cached_snapshot_without_ipc():
    runtime = AkoyaWorkerRuntime.__new__(AkoyaWorkerRuntime)
    runtime._job_lock = threading.Lock()
    runtime._current_job = _worker_job_snapshot()
    runtime._last_job_refresh = 0.0
    runtime._job_refresh_empty_interval = 0.005
    runtime.refresh_job = lambda: (_ for _ in ()).throw(AssertionError("unexpected IPC refresh"))

    job = runtime.current_job()

    assert job is runtime._current_job


def test_worker_job_changed_detects_share_submission_gate_transition():
    previous = replace(_worker_job_snapshot(), share_submission_enabled=False)
    current = replace(previous, share_submission_enabled=True)

    assert worker_runtime._job_changed(previous, current) is True


def test_coordinator_exposes_job_but_gates_share_submission_until_serving():
    coordinator = AkoyaPoolCoordinator(
        _runtime_config(),
        mining_enabled=True,
        share_submission_enabled=False,
    )
    coordinator._start_ipc_server()
    try:
        with coordinator._job_lock:
            coordinator._current_job = _job_snapshot()

        runtime = AkoyaWorkerRuntime(coordinator.endpoint)
        try:
            job = runtime.current_job()
            assert job is not None
            assert job.mining_enabled is True
            assert job.share_submission_enabled is False
            assert runtime.mining_enabled() is True
            assert runtime.share_submission_enabled() is False
            coordinator.set_share_submission_enabled(True)
            job = runtime.refresh_job()
        finally:
            runtime.stop()

        assert job is not None
        assert job.job_id == b"\x11" * 16
        assert job.mining_enabled is True
        assert job.share_submission_enabled is True
    finally:
        coordinator.stop()


def test_coordinator_accepts_worker_share_without_pool_registration(monkeypatch):
    from akoya_vllm_miner.runtime import worker_runtime

    class _FakeWire:
        computed_hash = b"\xaa" * 32
        submission = miner_pb2.ShareSubmission(sigma=b"\x22" * 32, b_seed=b"\x33" * 32)
        meets_target = True

    monkeypatch.setattr(worker_runtime, "build_useful_wire_share", lambda **_: _FakeWire())
    coordinator = AkoyaPoolCoordinator(_runtime_config())
    coordinator._start_ipc_server()
    try:
        with coordinator._job_lock:
            coordinator._current_job = _job_snapshot()

        runtime = AkoyaWorkerRuntime(coordinator.endpoint)
        try:
            job = runtime.current_job()
            assert job is not None
            candidate = UsefulShareCandidate(
                a_matrix=np.zeros((1024, 2048), dtype=np.int8),
                b_t=np.zeros((2560, 2048), dtype=np.int8),
                layer_id="layer",
                shape="A=(1024, 2048) B_t=(2560, 2048)",
                source="test",
                native_pow_signal=True,
            )
            runtime.offer_candidate(candidate, job)
            message = coordinator._share_queue.get(timeout=5.0)
        finally:
            runtime.stop()

        assert message is not None
        assert message["type"] == "submit_share"
        assert message["job_id"] == (b"\x11" * 16).hex()
        assert message["native_pow_signal"] is True
    finally:
        coordinator.stop()


def test_worker_drops_below_target_candidate_before_coordinator_submit(monkeypatch, tmp_path):
    from akoya_vllm_miner.runtime import worker_runtime

    class _FakeConfig:
        rows_pattern = _FakePattern()
        cols_pattern = _FakePattern()

        @staticmethod
        def dot_product_length() -> int:
            return 2048

    class _FakeWire:
        computed_hash = b"\xff" * 32
        submission = miner_pb2.ShareSubmission(sigma=b"\x22" * 32, b_seed=b"\x33" * 32)
        meets_target = False
        target_bound = int.from_bytes(b"\x01" * 32, "little")
        config = _FakeConfig()

    probe_path = tmp_path / "probe.jsonl"
    monkeypatch.setenv("AKOYA_VLLM_PROBE_FILE", str(probe_path))
    monkeypatch.setattr(worker_runtime, "build_useful_wire_share", lambda **_: _FakeWire())

    runtime = AkoyaWorkerRuntime.__new__(AkoyaWorkerRuntime)
    calls = []
    runtime._request = lambda message: calls.append(message)
    job = worker_runtime.WorkerJobSnapshot(
        job_id=b"\x11" * 16,
        sigma=b"\x22" * 32,
        target_nbits=0x01000001,
        network_target_nbits=0x01000001,
        block_height=1,
        pool_seed=b"\x33" * 32,
        audit_k=0,
        adapter_seed=b"\x44" * 32,
        adapter_version=1,
        adapter_q=8,
        pool_id=b"\x55" * 32,
    )
    candidate = UsefulShareCandidate(
        a_matrix=np.zeros((1024, 2048), dtype=np.int8),
        b_t=np.zeros((2560, 2048), dtype=np.int8),
        layer_id="layer",
        shape="A=(1024, 2048) B_t=(2560, 2048)",
        source="test",
        native_pow_signal=True,
        native_target_words=tuple(range(8)),
        a_min=-63,
        a_max=63,
        b_min=-63,
        b_max=63,
    )

    runtime._submit_candidate(
        QueuedShareCandidate(candidate=candidate, job=job, rank=0, local_rank=0, cuda_device="0")
    )

    assert calls == []
    events = [json.loads(line) for line in probe_path.read_text(encoding="utf-8").splitlines()]
    below_target = next(ev for ev in events if ev["event"] == "worker_candidate_below_target")
    assert below_target["computed_hash"] == (b"\xff" * 32).hex()
    assert below_target["native_target_words"] == list(range(8))
    assert below_target["a_int7_safe"] is True
    assert below_target["b_int7_safe"] is True
    assert events[-1]["event"] == "worker_candidate_finalize_timing"
    assert events[-1]["submitted"] is False
    assert events[-1]["reason"] == "below_target"


def test_worker_drops_native_target_hit_when_proof_hash_is_below_target(monkeypatch, tmp_path):
    from akoya_vllm_miner.runtime import worker_runtime

    native_hash = b"\x01" * 32
    python_hash = b"\xff" * 32

    class _FakeConfig:
        rows_pattern = _FakePattern()
        cols_pattern = _FakePattern()

        @staticmethod
        def dot_product_length() -> int:
            return 2048

    class _FakeWire:
        computed_hash = python_hash
        submission = miner_pb2.ShareSubmission(sigma=b"\x22" * 32, b_seed=b"\x33" * 32)
        meets_target = False
        target_bound = int.from_bytes(b"\x01" * 32, "little")
        config = _FakeConfig()

    probe_path = tmp_path / "probe.jsonl"
    monkeypatch.setenv("AKOYA_VLLM_PROBE_FILE", str(probe_path))
    monkeypatch.setattr(worker_runtime, "build_useful_wire_share", lambda **_: _FakeWire())

    runtime = AkoyaWorkerRuntime.__new__(AkoyaWorkerRuntime)
    calls = []
    runtime._request = lambda message: calls.append(message)
    job = worker_runtime.WorkerJobSnapshot(
        job_id=b"\x11" * 16,
        sigma=b"\x22" * 32,
        target_nbits=0x01000001,
        network_target_nbits=0x01000001,
        block_height=1,
        pool_seed=b"\x33" * 32,
        audit_k=0,
        adapter_seed=b"\x44" * 32,
        adapter_version=1,
        adapter_q=8,
        pool_id=b"\x55" * 32,
    )
    candidate = UsefulShareCandidate(
        a_matrix=np.zeros((1024, 2048), dtype=np.int8),
        b_t=np.zeros((2560, 2048), dtype=np.int8),
        layer_id="layer",
        shape="A=(1024, 2048) B_t=(2560, 2048)",
        source="test",
        native_pow_signal=True,
        native_data_hash=native_hash,
        native_data_meets_target=True,
    )

    runtime._submit_candidate(
        QueuedShareCandidate(candidate=candidate, job=job, rank=0, local_rank=0, cuda_device="0")
    )

    assert calls == []
    events = [json.loads(line) for line in probe_path.read_text(encoding="utf-8").splitlines()]
    assert not any(ev["event"] == "worker_candidate_native_hash_mismatch" for ev in events)
    assert events[-1]["event"] == "worker_candidate_finalize_timing"
    assert events[-1]["submitted"] is False
    assert events[-1]["reason"] == "native_hash_mismatch_below_target"


def test_worker_rejects_moe_candidate_without_native_leaf_cvs(monkeypatch, tmp_path):
    probe_path = tmp_path / "probe.jsonl"
    monkeypatch.setenv("AKOYA_VLLM_PROBE_FILE", str(probe_path))

    runtime = AkoyaWorkerRuntime.__new__(AkoyaWorkerRuntime)
    runtime._request = lambda message: (_ for _ in ()).throw(
        AssertionError("share should not submit")
    )
    job = replace(_worker_job_snapshot(), moe_e=4, moe_top_k=2)
    candidate = UsefulShareCandidate(
        a_matrix=np.zeros((128, 2048), dtype=np.int8),
        b_t=np.zeros((1024, 2048), dtype=np.int8),
        layer_id="moe",
        shape="A=(128, 2048) B_t=(1024, 2048)",
        source="test",
        native_pow_signal=True,
        moe_routing_data=np.arange(256, dtype=np.uint32) % 128,
        moe_routing_end_offsets=(64, 128, 192, 256),
        moe_expert_index=1,
        moe_num_experts=4,
        moe_top_k=2,
        moe_inner_row_indices=tuple(range(16)),
        moe_inner_col_indices=tuple(range(16)),
    )

    with pytest.raises(ValueError, match="missing native B leaf CV data"):
        runtime._submit_candidate(
            QueuedShareCandidate(candidate=candidate, job=job, rank=2, local_rank=1, cuda_device="1")
        )

    events = [json.loads(line) for line in probe_path.read_text(encoding="utf-8").splitlines()]
    assert any(event["event"] == "worker_candidate_missing_moe_leaf_cvs" for event in events)


def test_worker_uses_moe_leaf_cv_wire_builder_for_graph_candidate(monkeypatch):
    from akoya_vllm_miner.runtime import worker_runtime

    class _FakeWire:
        computed_hash = b"\xcd" * 32
        submission = miner_pb2.ShareSubmission(
            sigma=b"\x22" * 32,
            b_seed=b"\x33" * 32,
            protocol_version=3,
            useful_share=miner_pb2.UsefulShare(
                moe=miner_pb2.UsefulMoeShare(expert_index=1)
            ),
        )
        meets_target = True

    calls = []

    def _fake_fast_moe_builder(**kwargs):
        calls.append(kwargs)
        return _FakeWire()

    monkeypatch.setattr(
        worker_runtime,
        "build_moe_useful_wire_share_from_b_leaf_cvs",
        _fake_fast_moe_builder,
    )
    runtime = AkoyaWorkerRuntime.__new__(AkoyaWorkerRuntime)
    submitted = []
    runtime._request = lambda message: submitted.append(message)
    job = replace(_worker_job_snapshot(), moe_e=4, moe_top_k=2)
    candidate = UsefulShareCandidate(
        a_matrix=np.zeros((128, 2048), dtype=np.int8),
        b_t=np.zeros((16, 2048), dtype=np.int8),
        layer_id="moe",
        shape="A=(128, 2048) B_slice=(16, 2048)",
        source="vllm_moe_graph",
        native_pow_signal=True,
        moe_routing_data=np.arange(256, dtype=np.uint32) % 128,
        moe_routing_end_offsets=(64, 128, 192, 256),
        moe_expert_index=1,
        moe_num_experts=4,
        moe_top_k=2,
        moe_inner_row_indices=tuple(range(16)),
        moe_inner_col_indices=tuple(range(16)),
        moe_a_leaf_cvs=b"\x88" * 512,
        moe_a_total_rows=128,
        moe_expected_hash_a=b"\xbb" * 32,
        moe_b_leaf_cvs=b"\x99" * 4096,
        moe_b_total_rows=1024,
        moe_expected_hash_b=b"\xaa" * 32,
    )

    runtime._submit_candidate(
        QueuedShareCandidate(candidate=candidate, job=job, rank=2, local_rank=1, cuda_device="1")
    )

    assert len(calls) == 1
    assert calls[0]["b_slice"].shape == (16, 2048)
    assert calls[0]["a_leaf_cvs"] == b"\x88" * 512
    assert calls[0]["a_total_rows"] == 128
    assert calls[0]["expected_hash_a"] == b"\xbb" * 32
    assert calls[0]["b_leaf_cvs"] == b"\x99" * 4096
    assert calls[0]["b_total_rows"] == 1024
    assert calls[0]["expected_hash_b"] == b"\xaa" * 32
    assert submitted[0]["type"] == "submit_share"


def test_worker_rejects_moe_graph_candidate_without_leaf_cvs():
    runtime = AkoyaWorkerRuntime.__new__(AkoyaWorkerRuntime)
    runtime._request = lambda message: (_ for _ in ()).throw(AssertionError("share should not submit"))
    job = replace(_worker_job_snapshot(), moe_e=4, moe_top_k=2)
    candidate = UsefulShareCandidate(
        a_matrix=np.zeros((128, 2048), dtype=np.int8),
        b_t=np.zeros((16, 2048), dtype=np.int8),
        layer_id="moe",
        shape="A=(128, 2048) B_slice=(16, 2048)",
        source="vllm_moe_graph",
        native_pow_signal=True,
        moe_routing_data=np.arange(256, dtype=np.uint32) % 128,
        moe_routing_end_offsets=(64, 128, 192, 256),
        moe_expert_index=1,
        moe_num_experts=4,
        moe_top_k=2,
        moe_inner_row_indices=tuple(range(16)),
        moe_inner_col_indices=tuple(range(16)),
        moe_a_leaf_cvs=b"\x88" * 512,
        moe_a_total_rows=128,
        moe_expected_hash_a=b"\xbb" * 32,
        moe_expected_hash_b=b"\xaa" * 32,
    )

    with pytest.raises(ValueError, match="native B leaf CV"):
        runtime._submit_candidate(
            QueuedShareCandidate(candidate=candidate, job=job, rank=2, local_rank=1, cuda_device="1")
        )


def test_worker_rejects_moe_candidate_with_wrong_pool_assigned_shape(monkeypatch):
    runtime = AkoyaWorkerRuntime.__new__(AkoyaWorkerRuntime)
    runtime._request = lambda message: (_ for _ in ()).throw(AssertionError("share should not submit"))
    job = replace(_worker_job_snapshot(), moe_e=8, moe_top_k=2)
    candidate = UsefulShareCandidate(
        a_matrix=np.zeros((128, 2048), dtype=np.int8),
        b_t=np.zeros((1024, 2048), dtype=np.int8),
        layer_id="moe",
        shape="A=(128, 2048) B_t=(1024, 2048)",
        source="test",
        native_pow_signal=True,
        moe_routing_data=np.arange(256, dtype=np.uint32) % 128,
        moe_routing_end_offsets=(64, 128, 192, 256),
        moe_expert_index=1,
        moe_num_experts=4,
        moe_top_k=2,
        moe_inner_row_indices=tuple(range(16)),
        moe_inner_col_indices=tuple(range(16)),
    )

    with pytest.raises(ValueError, match="expert count"):
        runtime._submit_candidate(
            QueuedShareCandidate(candidate=candidate, job=job, rank=0, local_rank=0, cuda_device="0")
        )


def test_worker_rejects_dense_candidate_under_pool_assigned_moe_job(monkeypatch):
    from akoya_vllm_miner.runtime import worker_runtime

    monkeypatch.setattr(
        worker_runtime,
        "build_useful_wire_share",
        lambda **_: (_ for _ in ()).throw(AssertionError("dense builder should not run")),
    )
    runtime = AkoyaWorkerRuntime.__new__(AkoyaWorkerRuntime)
    runtime._request = lambda message: (_ for _ in ()).throw(AssertionError("share should not submit"))
    job = replace(_worker_job_snapshot(), moe_e=4, moe_top_k=2)
    candidate = UsefulShareCandidate(
        a_matrix=np.zeros((1024, 2048), dtype=np.int8),
        b_t=np.zeros((2560, 2048), dtype=np.int8),
        layer_id="dense",
        shape="A=(1024, 2048) B_t=(2560, 2048)",
        source="test",
        native_pow_signal=True,
    )

    with pytest.raises(ValueError, match="does not match pool-assigned MoE job shape"):
        runtime._submit_candidate(
            QueuedShareCandidate(candidate=candidate, job=job, rank=0, local_rank=0, cuda_device="0")
        )


def test_worker_submit_loop_emits_probe_on_candidate_failure(tmp_path, monkeypatch):
    probe_path = tmp_path / "probe.jsonl"
    monkeypatch.setenv("AKOYA_VLLM_PROBE_FILE", str(probe_path))

    runtime = AkoyaWorkerRuntime.__new__(AkoyaWorkerRuntime)
    runtime._stopped = threading.Event()
    runtime._queue = queue.Queue()
    runtime._submit_candidate = lambda item: (_ for _ in ()).throw(RuntimeError("boom"))

    job = _worker_job_snapshot()
    candidate = UsefulShareCandidate(
        a_matrix=np.zeros((128, 2048), dtype=np.int8),
        b_t=np.zeros((1024, 2048), dtype=np.int8),
        layer_id="moe",
        shape="MoE A=(128, 2048) B_t=(1024, 2048)",
        source="vllm_moe_graph",
        native_pow_signal=True,
        native_sequence=123,
        native_handle=456,
    )
    runtime._queue.put(
        QueuedShareCandidate(candidate=candidate, job=job, rank=2, local_rank=1, cuda_device="1")
    )
    runtime._queue.put(None)

    runtime._submit_loop()

    events = [json.loads(line) for line in probe_path.read_text(encoding="utf-8").splitlines()]
    assert events[-1]["event"] == "worker_candidate_submit_failed"
    assert events[-1]["error"] == "boom"
    assert events[-1]["source"] == "vllm_moe_graph"
    assert events[-1]["native_sequence"] == 123
    assert events[-1]["native_handle"] == 456


def test_coordinator_emits_share_result_probe(tmp_path, monkeypatch):
    probe_path = tmp_path / "probe.jsonl"
    monkeypatch.setenv("AKOYA_VLLM_PROBE_FILE", str(probe_path))
    coordinator = AkoyaPoolCoordinator(_runtime_config())

    coordinator._handle_pool_event(
        miner_pb2.PoolEvent(
            seq=2,
            share_result=miner_pb2.ShareResult(
                computed_hash=b"\xaa" * 32,
                accepted=True,
                outcome="accepted",
                message="ok",
                is_block_find=False,
            ),
        )
    )

    rows = [json.loads(line) for line in probe_path.read_text(encoding="utf-8").splitlines()]
    assert rows[-1]["event"] == "share_result"
    assert rows[-1]["accepted"] is True
    assert rows[-1]["computed_hash"] == (b"\xaa" * 32).hex()


def test_coordinator_share_submit_loop_emits_probe_on_stream_failure(tmp_path, monkeypatch):
    from akoya_vllm_miner.runtime.ipc import b64

    probe_path = tmp_path / "probe.jsonl"
    monkeypatch.setenv("AKOYA_VLLM_PROBE_FILE", str(probe_path))

    class _FailingStream:
        @staticmethod
        def submit_share(submission):
            raise RuntimeError("stream down")

    coordinator = AkoyaPoolCoordinator(_runtime_config())
    coordinator._stream = _FailingStream()
    coordinator._share_queue.put(
        {
            "type": "submit_share",
            "submission": b64(miner_pb2.ShareSubmission(sigma=b"\x22").SerializeToString()),
            "computed_hash": (b"\xaa" * 32).hex(),
            "rank": 3,
            "cuda_device": "0",
            "shape": "MoE A=(128, 2048)",
            "source": "vllm_moe_graph",
            "native_sequence": 9,
            "native_handle": 10,
        }
    )

    try:
        coordinator._share_submit_loop()
    except RuntimeError as exc:
        assert str(exc) == "stream down"
    else:
        raise AssertionError("expected stream failure")

    rows = [json.loads(line) for line in probe_path.read_text(encoding="utf-8").splitlines()]
    assert rows[-1]["event"] == "share_submit_failed"
    assert rows[-1]["source"] == "vllm_moe_graph"
    assert rows[-1]["native_sequence"] == 9
    assert rows[-1]["native_handle"] == 10


class _FakePattern:
    @staticmethod
    def size() -> int:
        return 16
