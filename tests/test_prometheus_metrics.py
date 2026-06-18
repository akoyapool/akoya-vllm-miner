from __future__ import annotations

from akoya_vllm_miner.progress import RuntimeCounters
from akoya_vllm_miner.runtime.metrics import (
    AkoyaPrometheusCollector,
    MetricsAggregator,
    configure_metrics_spool,
    emit_metrics_event,
)
from akoya_vllm_miner.runtime.probe import emit_probe


def test_probe_events_are_exported_as_prometheus_metrics(tmp_path, monkeypatch):
    spool = tmp_path / "metrics.jsonl"
    monkeypatch.setenv("AKOYA_VLLM_METRICS_SPOOL_FILE", str(spool))
    monkeypatch.setenv("AKOYA_VLLM_METRICS_ENABLED", "1")
    monkeypatch.setenv("AKOYA_VLLM_MODEL", "tiny-model")
    monkeypatch.setenv("AKOYA_WORKER_NAME", "worker-a")
    configure_metrics_spool(clear=True)

    emit_probe("coordinator_started", gpus=2)
    emit_probe(
        "inference_stream_status",
        state="reserved",
        mode="reserved",
        connected=False,
        model="tiny-model",
        worker="worker-a",
        pool_request_concurrency=2,
        local_request_reserve=4,
        max_queue=64,
        active_pool_requests=1,
    )
    emit_probe("inference_stream_accepted", edge_id="edge-a", inference_generation=7)
    emit_probe(
        "inference_request_started",
        request_id="req-a",
        workload_type="chat.completions",
        model="tiny-model",
        stream=False,
    )
    emit_probe(
        "inference_request_finished",
        request_id="req-a",
        finish_reason="stop",
        latency_ms=12.5,
    )
    emit_probe("inference_request_rejected", request_id="req-b", reason="local_capacity_exhausted")
    emit_probe("inference_request_failed", request_id="req-c", reason="local_vllm_unavailable", latency_ms=25.0)
    emit_probe("inference_request_cancelled", request_id="req-d", reason="api_disconnect", latency_ms=5.0)
    emit_probe("local_vllm_abort", request_id="req-d", reason="api_disconnect")
    emit_probe("job_received", job_id="abc123", target_nbits=0x1B010000, pool_seed_len=32)
    emit_probe(
        "useful_gemm_stats",
        worker_rank=0,
        hashes_s=1234.5,
        tmads_s=0.25,
        tiles_s=456.0,
        iters_s=7.0,
        expected_opens_s=0.5,
        window_iters=70,
        window_seconds=10.0,
        target_nbits="0x1b010000",
        native_hits=3,
    )
    emit_probe(
        "useful_gemm_layer_stats",
        window_seconds=10.0,
        layers=[
            {
                "layer_id": "model.layers.0.mlp.gate_up_proj",
                "calls": 11,
                "native_hits": 1,
                "avg_total_ms": 2.5,
                "avg_native_ms": 0.7,
                "total_ms": 27.5,
                "hashes_s": 99_000.0,
                "tmads_s": 0.125,
            }
        ],
    )
    emit_probe(
        "useful_op_registry_stats",
        useful_op_slots=1,
        useful_op_shapes=1,
        useful_op_estimated_explicit_device_bytes=100,
        useful_op_native_reported_bytes=200,
        useful_op_b_padding_cache_entries=3,
        useful_op_b_padding_cache_bytes=4096,
        completed_launches=12,
        completed_launches_delta=5,
        hit_signals=2,
        no_hit_signals=10,
        overwritten_signals=0,
        shapes={"2176x11264x2048r64": {"completed_launches": 12, "native_reported_device_bytes": 200}},
    )
    emit_probe("share_result", accepted=False, is_block_find=False, message="below_target")
    emit_probe(
        "worker_candidate_finalize_timing",
        source="vllm_moe_graph",
        submitted=True,
        reason="submitted",
        queue_wait_ms=1.0,
        wire_build_ms=2.0,
        serialize_ms=3.0,
        ipc_ms=4.0,
        total_ms=10.0,
    )
    emit_probe(
        "share_submitted",
        worker_rank=0,
        cuda_device=0,
        worker_to_coordinator_ms=0.5,
        coordinator_queue_ms=0.25,
        pool_stream_submit_ms=1.5,
    )

    text = MetricsAggregator(spool).render()

    assert "akoya_vllm_runtime_info" in text
    assert "akoya_vllm_registered_gpus 2" in text
    assert 'akoya_vllm_inference_stream_connected{mode="reserved"} 0' in text
    assert 'akoya_vllm_inference_stream_accepts_total{edge_id="edge-a"} 1' in text
    assert (
        'akoya_vllm_pool_inference_requests_started_total{model="tiny-model",'
        'stream="false",workload_type="chat.completions"} 1'
    ) in text
    assert 'akoya_vllm_pool_inference_requests_finished_total{finish_reason="stop"} 1' in text
    assert "akoya_vllm_pool_inference_request_latency_ms_last 5" in text
    assert "akoya_vllm_pool_inference_concurrency 2" in text
    assert "akoya_vllm_pool_inference_active_requests 1" in text
    assert "akoya_vllm_local_request_reserve 4" in text
    assert 'akoya_vllm_pool_inference_requests_rejected_total{reason="local_capacity_exhausted"} 1' in text
    assert 'akoya_vllm_pool_inference_requests_failed_total{reason="local_vllm_unavailable"} 1' in text
    assert 'akoya_vllm_pool_inference_requests_cancelled_total{reason="api_disconnect"} 1' in text
    assert 'akoya_vllm_local_vllm_abort_total{reason="api_disconnect"} 1' in text
    assert "akoya_vllm_current_job_target_nbits 453050368" in text
    assert 'akoya_vllm_useful_hashes_per_second{worker_rank="0"} 1234.5' in text
    assert (
        'akoya_vllm_layer_hashes_per_second{layer_id="model.layers.0.mlp.gate_up_proj"} '
        "99000"
    ) in text
    assert 'akoya_vllm_layer_avg_total_ms{layer_id="model.layers.0.mlp.gate_up_proj"} 2.5' in text
    assert "akoya_vllm_useful_op_native_reported_device_bytes 200" in text
    assert "akoya_vllm_useful_op_b_padding_cache_entries 3" in text
    assert "akoya_vllm_useful_op_b_padding_cache_bytes 4096" in text
    assert (
        'akoya_vllm_useful_op_shape_completed_launches{shape="2176x11264x2048r64"} 12'
        in text
    )
    assert 'akoya_vllm_share_results_total{accepted="false",block="false",reason="below_target"} 1' in text
    assert (
        'akoya_vllm_candidate_finalizations_total{reason="submitted",source="vllm_moe_graph",'
        'submitted="true"} 1'
    ) in text
    assert (
        'akoya_vllm_candidate_finalize_total_ms_last{reason="submitted",source="vllm_moe_graph",'
        'submitted="true"} 10'
    ) in text
    assert 'akoya_vllm_share_worker_to_coordinator_ms_last{cuda_device="0",worker_rank="0"} 0.5' in text
    assert 'akoya_vllm_share_pool_stream_submit_ms_last{cuda_device="0",worker_rank="0"} 1.5' in text


def test_runtime_counters_are_mirrored_to_prometheus_spool(tmp_path, monkeypatch):
    spool = tmp_path / "metrics.jsonl"
    monkeypatch.setenv("AKOYA_VLLM_METRICS_SPOOL_FILE", str(spool))
    monkeypatch.setenv("AKOYA_VLLM_METRICS_ENABLED", "1")
    configure_metrics_spool(clear=True)

    counters = RuntimeCounters()
    counters.increment("akoya_vllm_jobs_received_total")
    counters.increment("akoya_vllm_request_gemms_total", 3)
    counters.record_share_reject("below_target")
    counters.record_submit_latency_ms(12.5)

    text = MetricsAggregator(spool).render()

    assert "akoya_vllm_jobs_received_total 1" in text
    assert "akoya_vllm_request_gemms_total 3" in text
    assert 'akoya_vllm_share_rejects_total{reason="below_target"} 1' in text
    assert "akoya_vllm_submit_latency_ms_count 1" in text
    assert "akoya_vllm_submit_latency_ms_sum 12.5" in text
    assert "akoya_vllm_submit_latency_ms_last 12.5" in text


def test_akoya_collector_registers_with_prometheus_registry(tmp_path, monkeypatch):
    from prometheus_client import CollectorRegistry, generate_latest

    spool = tmp_path / "metrics.jsonl"
    monkeypatch.setenv("AKOYA_VLLM_METRICS_SPOOL_FILE", str(spool))
    monkeypatch.setenv("AKOYA_VLLM_METRICS_ENABLED", "1")
    configure_metrics_spool(clear=True)
    emit_metrics_event("coordinator_started", gpus=1)

    registry = CollectorRegistry()
    registry.register(AkoyaPrometheusCollector(spool))
    text = generate_latest(registry).decode("utf-8")

    assert "akoya_vllm_metrics_up 1.0" in text or "akoya_vllm_metrics_up 1" in text
    assert "akoya_vllm_registered_gpus 1.0" in text or "akoya_vllm_registered_gpus 1" in text
