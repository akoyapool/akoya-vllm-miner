from __future__ import annotations

import math
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from akoya_vllm_miner.consensus.rules import nbits_to_target
from akoya_vllm_miner.runtime.metrics import emit_metrics_event


COUNTER_NAMES: tuple[str, ...] = (
    "akoya_vllm_jobs_received_total",
    "akoya_vllm_requests_total",
    "akoya_vllm_pearl_kernel_apply_total",
    "akoya_vllm_pearl_kernel_eligible_total",
    "akoya_vllm_pearl_kernel_skipped_total",
    "akoya_vllm_request_gemms_total",
    "akoya_vllm_warmup_gemms_total",
    "akoya_vllm_useful_capi_calls_total",
    "akoya_vllm_native_signals_total",
    "akoya_vllm_shares_submitted_total",
    "akoya_vllm_shares_accepted_total",
)


@dataclass
class RuntimeCounters:
    values: dict[str, int] = field(default_factory=lambda: dict.fromkeys(COUNTER_NAMES, 0))
    share_rejects: dict[str, int] = field(default_factory=dict)
    submit_latency_ms: list[float] = field(default_factory=list)

    def increment(self, name: str, amount: int = 1) -> None:
        if name not in self.values:
            raise KeyError(f"unknown Akoya vLLM progress counter: {name}")
        self.values[name] += amount
        emit_metrics_event("runtime_counter_increment", name=name, amount=int(amount))

    def record_share_reject(self, reason: str) -> None:
        key = reason or "unknown"
        self.share_rejects[key] = self.share_rejects.get(key, 0) + 1
        emit_metrics_event("runtime_share_reject", reason=key)

    def record_submit_latency_ms(self, value: float) -> None:
        self.submit_latency_ms.append(float(value))
        emit_metrics_event("runtime_submit_latency_ms", value_ms=float(value))

    def as_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = dict(self.values)
        data["akoya_vllm_share_rejects_total"] = dict(sorted(self.share_rejects.items()))
        data["akoya_vllm_submit_latency_ms"] = {
            "count": len(self.submit_latency_ms),
            "last": self.submit_latency_ms[-1] if self.submit_latency_ms else None,
            "max": max(self.submit_latency_ms) if self.submit_latency_ms else None,
        }
        return data


RUNTIME_COUNTERS = RuntimeCounters()


def format_hash_rate(hps: float) -> str:
    if not isinstance(hps, int | float) or not math.isfinite(float(hps)) or hps <= 0:
        return "0 H/s"
    units = ("H/s", "kH/s", "MH/s", "GH/s", "TH/s", "PH/s", "EH/s")
    value = float(hps)
    unit_index = 0
    while value >= 1000.0 and unit_index < len(units) - 1:
        value /= 1000.0
        unit_index += 1
    return f"{value:.2f} {units[unit_index]}"


@dataclass
class ThroughputSnapshot:
    iters_per_sec: float
    iter_ms: float
    tiles_per_iter: int
    tiles_per_sec: float
    tmads_per_sec: float
    hashes_per_sec: float
    expected_opens_per_sec: float
    window_iters: int
    window_seconds: float

    @property
    def formatted_hashes_per_sec(self) -> str:
        return format_hash_rate(self.hashes_per_sec)

    @property
    def expected_seconds_per_open(self) -> float | None:
        if self.expected_opens_per_sec <= 0:
            return None
        return 1.0 / self.expected_opens_per_sec


@dataclass
class UsefulThroughputStats:
    interval_seconds: float = field(
        default_factory=lambda: float(os.getenv("AKOYA_VLLM_STATS_INTERVAL_SEC", "10.0"))
    )
    min_calls: int = field(
        default_factory=lambda: int(os.getenv("AKOYA_VLLM_STATS_MIN_CALLS", "1"))
    )
    _window_started_at: float = field(default_factory=time.monotonic)
    _window_iters: int = 0
    _window_mads: int = 0
    _window_tiles: int = 0
    last_snapshot: ThroughputSnapshot | None = None

    def record_gemm(
        self,
        *,
        m: int,
        n: int,
        k: int,
        row_pattern_size: int = 16,
        col_pattern_size: int = 16,
        dot_product_length: int | None = None,
        target_nbits: int | None = None,
    ) -> ThroughputSnapshot | None:
        row_pattern_size = max(1, int(row_pattern_size))
        col_pattern_size = max(1, int(col_pattern_size))
        dot_product_length = int(dot_product_length if dot_product_length is not None else k)
        difficulty_adjustment_factor = row_pattern_size * col_pattern_size * max(
            0, dot_product_length
        )
        tiles_per_iter = (int(m) // row_pattern_size) * (int(n) // col_pattern_size)

        self._window_iters += 1
        self._window_mads += int(m) * int(n) * int(k)
        self._window_tiles += tiles_per_iter
        elapsed = time.monotonic() - self._window_started_at
        if elapsed <= 0:
            return None
        if elapsed < self.interval_seconds or self._window_iters < self.min_calls:
            return None

        iters_per_sec = self._window_iters / elapsed
        iter_ms = 1000.0 / iters_per_sec if iters_per_sec > 0 else 0.0
        average_tiles_per_iter = int(round(self._window_tiles / self._window_iters))
        tiles_per_sec = self._window_tiles / elapsed
        tmads_per_sec = (self._window_mads / elapsed) / 1e12
        hashes_per_sec = tiles_per_sec * difficulty_adjustment_factor
        expected_opens_per_sec = _expected_opens_per_second(
            tiles_per_sec=tiles_per_sec,
            target_nbits=target_nbits,
            difficulty_adjustment_factor=difficulty_adjustment_factor,
        )
        snapshot = ThroughputSnapshot(
            iters_per_sec=iters_per_sec,
            iter_ms=iter_ms,
            tiles_per_iter=average_tiles_per_iter,
            tiles_per_sec=tiles_per_sec,
            tmads_per_sec=tmads_per_sec,
            hashes_per_sec=hashes_per_sec,
            expected_opens_per_sec=expected_opens_per_sec,
            window_iters=self._window_iters,
            window_seconds=elapsed,
        )
        self.last_snapshot = snapshot
        self._window_started_at = time.monotonic()
        self._window_iters = 0
        self._window_mads = 0
        self._window_tiles = 0
        return snapshot


USEFUL_THROUGHPUT_STATS = UsefulThroughputStats()


def _expected_opens_per_second(
    *,
    tiles_per_sec: float,
    target_nbits: int | None,
    difficulty_adjustment_factor: int,
) -> float:
    if target_nbits is None or not math.isfinite(tiles_per_sec) or tiles_per_sec <= 0:
        return 0.0
    adjusted_target = nbits_to_target(int(target_nbits)) * int(difficulty_adjustment_factor)
    if adjusted_target <= 0:
        return 0.0
    target_space = 1 << 256
    if adjusted_target >= target_space:
        return tiles_per_sec
    return tiles_per_sec * (adjusted_target / target_space)


@dataclass
class LayerThroughputSnapshot:
    window_seconds: float
    layers: list[dict[str, Any]]


@dataclass
class UsefulLayerStats:
    interval_seconds: float = field(
        default_factory=lambda: float(
            os.getenv(
                "AKOYA_VLLM_LAYER_STATS_INTERVAL_SEC",
                os.getenv("AKOYA_VLLM_STATS_INTERVAL_SEC", "10.0"),
            )
        )
    )
    top_n: int = field(
        default_factory=lambda: int(os.getenv("AKOYA_VLLM_LAYER_STATS_TOP_N", "12"))
    )
    _window_started_at: float = field(default_factory=time.monotonic)
    _layers: dict[str, dict[str, float | int | str]] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record_layer(
        self,
        *,
        layer_id: str,
        m: int,
        n: int,
        k: int,
        original_m: int | None = None,
        payable_m: int | None = None,
        committed_m: int | None = None,
        native_m: int | None = None,
        row_pattern_size: int,
        col_pattern_size: int,
        dot_product_length: int,
        native_ms: float,
        total_ms: float,
        native_hit: bool,
    ) -> LayerThroughputSnapshot | None:
        row_pattern_size = max(1, int(row_pattern_size))
        col_pattern_size = max(1, int(col_pattern_size))
        dot_product_length = max(0, int(dot_product_length))
        tiles = (int(m) // row_pattern_size) * (int(n) // col_pattern_size)
        hashes = tiles * row_pattern_size * col_pattern_size * dot_product_length
        mads = int(m) * int(n) * int(k)

        with self._lock:
            entry = self._layers.setdefault(
                str(layer_id),
                {
                    "layer_id": str(layer_id),
                    "calls": 0,
                    "native_hits": 0,
                    "native_ms": 0.0,
                    "total_ms": 0.0,
                    "hashes": 0,
                    "mads": 0,
                    "last_shape": "",
                    "last_original_m": 0,
                    "last_payable_m": 0,
                    "last_committed_m": 0,
                    "last_native_m": 0,
                },
            )
            original_m = int(m if original_m is None else original_m)
            payable_m = int(m if payable_m is None else payable_m)
            committed_m = int(m if committed_m is None else committed_m)
            native_m = int(m if native_m is None else native_m)
            entry["calls"] = int(entry["calls"]) + 1
            entry["native_hits"] = int(entry["native_hits"]) + (1 if native_hit else 0)
            entry["native_ms"] = float(entry["native_ms"]) + max(0.0, float(native_ms))
            entry["total_ms"] = float(entry["total_ms"]) + max(0.0, float(total_ms))
            entry["hashes"] = int(entry["hashes"]) + int(hashes)
            entry["mads"] = int(entry["mads"]) + int(mads)
            entry["last_shape"] = (
                f"A=({original_m}, {int(k)}) payable_A=({payable_m}, {int(k)}) "
                f"committed_A=({committed_m}, {int(k)}) native_A=({native_m}, {int(k)}) "
                f"B_t=({int(n)}, {int(k)})"
            )
            entry["last_original_m"] = original_m
            entry["last_payable_m"] = payable_m
            entry["last_committed_m"] = committed_m
            entry["last_native_m"] = native_m

            elapsed = time.monotonic() - self._window_started_at
            if elapsed < max(1.0, float(self.interval_seconds)):
                return None
            layer_rows = list(self._layers.values())
            self._layers = {}
            self._window_started_at = time.monotonic()

        rows: list[dict[str, Any]] = []
        for entry in layer_rows:
            calls = max(1, int(entry["calls"]))
            total_ms_sum = float(entry["total_ms"])
            native_ms_sum = float(entry["native_ms"])
            hashes_sum = int(entry["hashes"])
            mads_sum = int(entry["mads"])
            rows.append(
                {
                    "layer_id": entry["layer_id"],
                    "calls": calls,
                    "native_hits": int(entry["native_hits"]),
                    "avg_total_ms": round(total_ms_sum / calls, 3),
                    "avg_native_ms": round(native_ms_sum / calls, 3),
                    "total_ms": round(total_ms_sum, 3),
                    "hashes_s": hashes_sum / elapsed if elapsed > 0 else 0.0,
                    "hashrate": format_hash_rate(hashes_sum / elapsed if elapsed > 0 else 0.0),
                    "tmads_s": round((mads_sum / elapsed) / 1e12, 3) if elapsed > 0 else 0.0,
                    "last_shape": entry["last_shape"],
                    "last_original_m": int(entry["last_original_m"]),
                    "last_payable_m": int(entry["last_payable_m"]),
                    "last_committed_m": int(entry["last_committed_m"]),
                    "last_native_m": int(entry["last_native_m"]),
                }
            )
        rows.sort(key=lambda row: (-float(row["total_ms"]), str(row["layer_id"])))
        return LayerThroughputSnapshot(
            window_seconds=round(elapsed, 3),
            layers=rows[: max(1, int(self.top_n))],
        )


USEFUL_LAYER_STATS = UsefulLayerStats()
