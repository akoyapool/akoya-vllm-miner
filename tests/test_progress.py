from __future__ import annotations

import pytest

import akoya_vllm_miner.progress as progress
from akoya_vllm_miner.progress import RuntimeCounters, UsefulLayerStats, UsefulThroughputStats, format_hash_rate


def test_runtime_counters_emit_required_progress_fields():
    counters = RuntimeCounters()

    counters.increment("akoya_vllm_jobs_received_total")
    counters.increment("akoya_vllm_request_gemms_total", 2)
    counters.increment("akoya_vllm_useful_capi_calls_total")
    counters.increment("akoya_vllm_native_signals_total")
    counters.increment("akoya_vllm_shares_submitted_total")
    counters.record_share_reject("below_target")
    counters.record_submit_latency_ms(12.5)

    data = counters.as_dict()

    assert data["akoya_vllm_jobs_received_total"] == 1
    assert data["akoya_vllm_request_gemms_total"] == 2
    assert data["akoya_vllm_useful_capi_calls_total"] == 1
    assert data["akoya_vllm_native_signals_total"] == 1
    assert data["akoya_vllm_shares_submitted_total"] == 1
    assert data["akoya_vllm_share_rejects_total"] == {"below_target": 1}
    assert data["akoya_vllm_submit_latency_ms"]["last"] == 12.5


def test_runtime_counter_rejects_unknown_names():
    counters = RuntimeCounters()

    with pytest.raises(KeyError, match="unknown Akoya vLLM progress counter"):
        counters.increment("unknown")


def test_hashrate_format_matches_akoya_miner_v2_wire_units():
    assert format_hash_rate(492.92 * 1e12) == "492.92 TH/s"


def test_useful_throughput_stats_match_akoya_miner_tile_rate(monkeypatch):
    stats = UsefulThroughputStats(interval_seconds=1.0, min_calls=1)
    stats._window_started_at = 100.0
    monkeypatch.setattr(progress.time, "monotonic", lambda: 102.0)

    snapshot = stats.record_gemm(
        m=1024,
        n=1024,
        k=1024,
        row_pattern_size=16,
        col_pattern_size=16,
        dot_product_length=1024,
        target_nbits=0x207FFFFF,
    )

    assert snapshot is not None
    assert snapshot.window_iters == 1
    assert snapshot.tiles_per_iter == 4096
    assert snapshot.tiles_per_sec == pytest.approx(2048.0)
    assert snapshot.tmads_per_sec == pytest.approx((1024 * 1024 * 1024 / 2.0) / 1e12)
    assert snapshot.hashes_per_sec == pytest.approx(2048.0 * 16 * 16 * 1024)
    assert snapshot.expected_opens_per_sec > 0.0
    assert snapshot.formatted_hashes_per_sec.endswith("H/s")


def test_useful_throughput_stats_handles_inexact_dot_product(monkeypatch):
    stats = UsefulThroughputStats(interval_seconds=1.0, min_calls=1)
    stats._window_started_at = 200.0
    monkeypatch.setattr(progress.time, "monotonic", lambda: 201.0)

    snapshot = stats.record_gemm(
        m=256,
        n=11264,
        k=2112,
        row_pattern_size=16,
        col_pattern_size=16,
        dot_product_length=2048,
    )

    assert snapshot is not None
    assert snapshot.tiles_per_iter == 11264
    assert snapshot.hashes_per_sec == pytest.approx(11264 * 16 * 16 * 2048)


def test_useful_layer_stats_rank_by_total_runtime(monkeypatch):
    stats = UsefulLayerStats(interval_seconds=1.0, top_n=2)
    stats._window_started_at = 300.0
    monkeypatch.setattr(progress.time, "monotonic", lambda: 300.5)

    assert (
        stats.record_layer(
            layer_id="model.layers.0.self_attn.qkv_proj",
            m=64,
            n=2560,
            k=2048,
            original_m=8,
            payable_m=9,
            committed_m=9,
            native_m=64,
            row_pattern_size=2,
            col_pattern_size=64,
            dot_product_length=2048,
            native_ms=1.5,
            total_ms=5.0,
            native_hit=False,
        )
        is None
    )

    monkeypatch.setattr(progress.time, "monotonic", lambda: 301.5)
    snapshot = stats.record_layer(
        layer_id="model.layers.0.mlp.gate_up_proj",
        m=64,
        n=11264,
        k=2048,
        original_m=32,
        payable_m=33,
        committed_m=33,
        native_m=64,
        row_pattern_size=2,
        col_pattern_size=64,
        dot_product_length=2048,
        native_ms=3.0,
        total_ms=10.0,
        native_hit=True,
    )

    assert snapshot is not None
    assert snapshot.window_seconds == pytest.approx(1.5)
    assert [row["layer_id"] for row in snapshot.layers] == [
        "model.layers.0.mlp.gate_up_proj",
        "model.layers.0.self_attn.qkv_proj",
    ]
    assert snapshot.layers[0]["native_hits"] == 1
    assert snapshot.layers[0]["avg_total_ms"] == 10.0
    assert snapshot.layers[0]["hashes_s"] > 0
    assert snapshot.layers[0]["hashrate"].endswith("H/s")
    assert snapshot.layers[0]["last_shape"] == (
        "A=(32, 2048) payable_A=(33, 2048) committed_A=(33, 2048) "
        "native_A=(64, 2048) B_t=(11264, 2048)"
    )
    assert snapshot.layers[0]["last_original_m"] == 32
    assert snapshot.layers[0]["last_payable_m"] == 33
    assert snapshot.layers[0]["last_committed_m"] == 33
    assert snapshot.layers[0]["last_native_m"] == 64
