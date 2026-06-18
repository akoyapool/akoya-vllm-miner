from __future__ import annotations

import json

from akoya_vllm_miner.runtime.probe import emit_probe


def test_probe_writes_jsonl_when_enabled(tmp_path, monkeypatch):
    path = tmp_path / "probe.jsonl"
    monkeypatch.setenv("AKOYA_VLLM_PROBE_FILE", str(path))

    emit_probe("stage_one", answer=42)
    emit_probe("stage_two", ok=True)

    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [row["event"] for row in rows] == ["stage_one", "stage_two"]
    assert rows[0]["answer"] == 42
    assert rows[1]["ok"] is True
    assert all("pid" in row for row in rows)


def test_probe_is_noop_when_disabled(tmp_path, monkeypatch):
    monkeypatch.delenv("AKOYA_VLLM_PROBE_FILE", raising=False)
    path = tmp_path / "probe.jsonl"

    emit_probe("stage")

    assert not path.exists()


def test_probe_suppresses_noisy_gemm_events_by_default(tmp_path, monkeypatch):
    path = tmp_path / "probe.jsonl"
    monkeypatch.setenv("AKOYA_VLLM_PROBE_FILE", str(path))
    monkeypatch.delenv("AKOYA_VLLM_PROBE_LEVEL", raising=False)
    monkeypatch.delenv("AKOYA_VLLM_PROBE_VERBOSE", raising=False)

    emit_probe("useful_gemm_timing", total_ms=1.2)
    emit_probe("useful_gemm_b_noise_start", shape="B_t=(2048, 5632)")
    emit_probe("useful_gemm_b_noise_done", ms=0.65)
    emit_probe("job_received", job_id="abc")

    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [row["event"] for row in rows] == ["job_received"]


def test_probe_keeps_aggregate_mining_rate_events_by_default(tmp_path, monkeypatch):
    path = tmp_path / "probe.jsonl"
    monkeypatch.setenv("AKOYA_VLLM_PROBE_FILE", str(path))
    monkeypatch.delenv("AKOYA_VLLM_PROBE_LEVEL", raising=False)
    monkeypatch.delenv("AKOYA_VLLM_PROBE_VERBOSE", raising=False)

    emit_probe("useful_gemm_perf", hashrate="10.00 TH/s")
    emit_probe("useful_gemm_stats", tmads_s=1.5)

    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [row["event"] for row in rows] == ["useful_gemm_stats"]
    assert rows[0]["tmads_s"] == 1.5


def test_probe_verbose_keeps_noisy_gemm_events(tmp_path, monkeypatch):
    path = tmp_path / "probe.jsonl"
    monkeypatch.setenv("AKOYA_VLLM_PROBE_FILE", str(path))
    monkeypatch.setenv("AKOYA_VLLM_PROBE_LEVEL", "debug")

    emit_probe("useful_gemm_timing", total_ms=1.2)
    emit_probe("useful_gemm_b_noise_start", shape="B_t=(2048, 5632)")
    emit_probe("useful_gemm_perf", hashrate="10.00 TH/s")

    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [row["event"] for row in rows] == [
        "useful_gemm_timing",
        "useful_gemm_b_noise_start",
        "useful_gemm_perf",
    ]
