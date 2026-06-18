from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


_REGISTERED_COLLECTOR: AkoyaPrometheusCollector | None = None
_REGISTER_LOCK = threading.Lock()


def _bool_env(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def metrics_enabled() -> bool:
    return _bool_env("AKOYA_VLLM_METRICS_ENABLED", True)


def configure_metrics_spool(*, clear: bool = True) -> Path:
    existing = os.getenv("AKOYA_VLLM_METRICS_SPOOL_FILE", "").strip()
    if existing:
        path = Path(existing).expanduser()
    else:
        path = Path(tempfile.gettempdir()) / f"akoya-vllm-metrics-{os.getpid()}.jsonl"
        os.environ["AKOYA_VLLM_METRICS_SPOOL_FILE"] = str(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if clear:
        path.write_text("", encoding="utf-8")
    else:
        path.touch(exist_ok=True)
    return path


def emit_metrics_event(event: str, **fields: Any) -> None:
    path_text = os.getenv("AKOYA_VLLM_METRICS_SPOOL_FILE", "").strip()
    if not path_text or not metrics_enabled():
        return
    payload = {
        "event": event,
        "pid": os.getpid(),
        "time": time.time(),
        **fields,
    }
    path = Path(path_text)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")
    except OSError:
        return


def _metric_key(name: str, labels: dict[str, str] | None = None) -> tuple[str, tuple[tuple[str, str], ...]]:
    return name, tuple(sorted((str(k), str(v)) for k, v in (labels or {}).items()))


def _escape_label(value: object) -> str:
    text = str(value)
    return text.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _format_sample(name: str, labels: tuple[tuple[str, str], ...], value: float) -> str:
    if labels:
        rendered = ",".join(f'{key}="{_escape_label(val)}"' for key, val in labels)
        return f"{name}{{{rendered}}} {_format_float(value)}"
    return f"{name} {_format_float(value)}"


def _format_float(value: float) -> str:
    if not math.isfinite(float(value)):
        return "0"
    if float(value).is_integer():
        return str(int(value))
    return repr(float(value))


def _hex_or_empty(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.hex()
    return str(value)


def _label(value: object) -> str:
    return "" if value is None else str(value)


def _numeric(value: object, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


@dataclass
class _MetricStore:
    counters: dict[tuple[str, tuple[tuple[str, str], ...]], float] = field(default_factory=dict)
    gauges: dict[tuple[str, tuple[tuple[str, str], ...]], float] = field(default_factory=dict)
    types: dict[str, str] = field(default_factory=dict)
    help: dict[str, str] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def counter(
        self,
        name: str,
        amount: float = 1.0,
        labels: dict[str, str] | None = None,
        help_text: str = "",
    ) -> None:
        key = _metric_key(name, labels)
        with self.lock:
            self.types.setdefault(name, "counter")
            if help_text:
                self.help.setdefault(name, help_text)
            self.counters[key] = self.counters.get(key, 0.0) + float(amount)

    def gauge(
        self,
        name: str,
        value: float,
        labels: dict[str, str] | None = None,
        help_text: str = "",
    ) -> None:
        key = _metric_key(name, labels)
        with self.lock:
            self.types.setdefault(name, "gauge")
            if help_text:
                self.help.setdefault(name, help_text)
            self.gauges[key] = float(value)

    def render(self, extra_gauges: list[tuple[str, float, dict[str, str], str]] | None = None) -> str:
        counters, gauges, types, help_map = self.snapshot()
        if extra_gauges:
            for name, value, labels, help_text in extra_gauges:
                gauges[_metric_key(name, labels)] = float(value)
                types.setdefault(name, "gauge")
                if help_text:
                    help_map.setdefault(name, help_text)

        metric_names = sorted({key[0] for key in counters} | {key[0] for key in gauges})
        lines: list[str] = []
        for name in metric_names:
            if name in help_map:
                lines.append(f"# HELP {name} {help_map[name]}")
            lines.append(f"# TYPE {name} {types.get(name, 'gauge')}")
            for key, value in sorted(counters.items()):
                if key[0] == name:
                    lines.append(_format_sample(key[0], key[1], value))
            for key, value in sorted(gauges.items()):
                if key[0] == name:
                    lines.append(_format_sample(key[0], key[1], value))
        lines.append("")
        return "\n".join(lines)

    def snapshot(
        self,
    ) -> tuple[
        dict[tuple[str, tuple[tuple[str, str], ...]], float],
        dict[tuple[str, tuple[tuple[str, str], ...]], float],
        dict[str, str],
        dict[str, str],
    ]:
        with self.lock:
            return dict(self.counters), dict(self.gauges), dict(self.types), dict(self.help)


class MetricsAggregator:
    def __init__(self, spool_path: Path) -> None:
        self.spool_path = spool_path
        self.store = _MetricStore()
        self._offset = 0
        self._lock = threading.Lock()
        self._gpu_cache: tuple[float, list[tuple[str, float, dict[str, str], str]]] = (0.0, [])
        self._init_static_metrics()

    def _init_static_metrics(self) -> None:
        labels = {
            "model": os.getenv("AKOYA_VLLM_MODEL", ""),
            "model_revision": os.getenv("AKOYA_VLLM_MODEL_REVISION", ""),
            "worker": os.getenv("AKOYA_WORKER_NAME", ""),
            "pool": os.getenv("AKOYA_POOL_ADDRESS", ""),
            "cache_mode": os.getenv("AKOYA_VLLM_NATIVE_B_CACHE_MODE", "none"),
            "cuda_arch": os.getenv("AKOYA_CUDA_ARCH", ""),
        }
        self.store.gauge("akoya_vllm_runtime_info", 1.0, labels, "Static Akoya vLLM runtime metadata.")
        self.store.gauge(
            "akoya_vllm_metrics_up",
            1.0,
            help_text="Akoya vLLM metrics exporter availability.",
        )

    def refresh(self) -> None:
        with self._lock:
            if not self.spool_path.exists():
                return
            with self.spool_path.open("r", encoding="utf-8") as handle:
                handle.seek(self._offset)
                for line in handle:
                    if not line.strip():
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    self._record_event(event)
                self._offset = handle.tell()

    def render(self) -> str:
        self.refresh()
        return self.store.render(extra_gauges=self._gpu_metrics())

    def snapshot_for_prometheus(
        self,
    ) -> tuple[
        dict[tuple[str, tuple[tuple[str, str], ...]], float],
        dict[tuple[str, tuple[tuple[str, str], ...]], float],
        dict[str, str],
        dict[str, str],
    ]:
        self.refresh()
        counters, gauges, types, help_map = self.store.snapshot()
        for name, value, labels, help_text in self._gpu_metrics():
            gauges[_metric_key(name, labels)] = float(value)
            types.setdefault(name, "gauge")
            if help_text:
                help_map.setdefault(name, help_text)
        return counters, gauges, types, help_map

    def _record_event(self, event: dict[str, Any]) -> None:
        name = str(event.get("event") or "")
        if name == "runtime_counter_increment":
            metric_name = str(event.get("name") or "")
            if not metric_name:
                return
            self.store.counter(
                metric_name,
                _numeric(event.get("amount"), 1.0),
                help_text="Akoya vLLM runtime counter mirrored from in-process counters.",
            )
            return
        if name == "runtime_share_reject":
            self.store.counter(
                "akoya_vllm_share_rejects_total",
                1.0,
                {"reason": str(event.get("reason") or "unknown")},
                "Rejected Akoya vLLM shares by reason.",
            )
            return
        if name == "runtime_submit_latency_ms":
            value = _numeric(event.get("value_ms"))
            self.store.counter(
                "akoya_vllm_submit_latency_ms_count",
                1.0,
                help_text="Number of recorded Akoya share submit latency samples.",
            )
            self.store.counter(
                "akoya_vllm_submit_latency_ms_sum",
                value,
                help_text="Sum of Akoya share submit latency samples in milliseconds.",
            )
            self.store.gauge(
                "akoya_vllm_submit_latency_ms_last",
                value,
                help_text="Most recent Akoya share submit latency in milliseconds.",
            )
            return

        if name == "metrics_started":
            self.store.gauge(
                "akoya_vllm_metrics_spool_info",
                1.0,
                {"path": str(event.get("spool") or "")},
                "Akoya metrics spool file consumed by the Prometheus exporter.",
            )
        elif name == "pool_registered":
            self.store.counter(
                "akoya_vllm_pool_registrations_total",
                1.0,
                {"protocol_version": str(event.get("protocol_version") or "")},
                "Successful Akoya pool registrations.",
            )
            self.store.gauge(
                "akoya_vllm_pool_registered",
                1.0,
                {"pool_id": str(event.get("pool_id") or "")},
                "Whether this Akoya vLLM instance is registered with a pool.",
            )
            self.store.gauge(
                "akoya_vllm_registered_gpus",
                _numeric(event.get("gpus"), 1.0),
                help_text="GPU count registered by this Akoya vLLM instance.",
            )
        elif name == "coordinator_started":
            self.store.gauge("akoya_vllm_coordinator_up", 1.0, help_text="Akoya coordinator running state.")
            self.store.gauge(
                "akoya_vllm_registered_gpus",
                _numeric(event.get("gpus"), 1.0),
                help_text="GPU count registered by this Akoya vLLM instance.",
            )
        elif name == "inference_stream_status":
            connected = 1.0 if bool(event.get("connected")) else 0.0
            mode = str(event.get("mode") or "")
            state = str(event.get("state") or "")
            labels = {
                "mode": mode,
                "state": state,
                "model": str(event.get("model") or ""),
                "worker": str(event.get("worker") or ""),
            }
            self.store.gauge(
                "akoya_vllm_inference_stream_info",
                1.0,
                labels,
                "Future Akoya pool inference stream boundary state.",
            )
            self.store.gauge(
                "akoya_vllm_inference_stream_connected",
                connected,
                {"mode": mode},
                "Whether the future Akoya pool inference stream is connected.",
            )
            self.store.gauge(
                "akoya_vllm_pool_inference_concurrency",
                _numeric(event.get("pool_request_concurrency")),
                help_text="Configured future pool-routed inference concurrency.",
            )
            self.store.gauge(
                "akoya_vllm_local_request_reserve",
                _numeric(event.get("local_request_reserve")),
                help_text="Configured local request reserve for future pool-routed inference.",
            )
            self.store.gauge(
                "akoya_vllm_pool_inference_queue_capacity",
                _numeric(event.get("max_queue")),
                help_text="Configured future pool-routed inference queue capacity.",
            )
            self.store.gauge(
                "akoya_vllm_pool_inference_active_requests",
                _numeric(event.get("active_pool_requests")),
                help_text="Current active pool-routed inference requests.",
            )
        elif name == "inference_stream_accepted":
            self.store.counter(
                "akoya_vllm_inference_stream_accepts_total",
                1.0,
                {"edge_id": str(event.get("edge_id") or "")},
                "Akoya pool inference stream acceptances.",
            )
        elif name == "inference_stream_rejected":
            self.store.counter(
                "akoya_vllm_inference_stream_rejects_total",
                1.0,
                {"code": str(event.get("code") or "")},
                "Akoya pool inference stream rejections.",
            )
        elif name == "inference_stream_error":
            self.store.counter(
                "akoya_vllm_inference_stream_errors_total",
                1.0,
                {"code": str(event.get("code") or "")},
                "Akoya pool inference stream errors.",
            )
        elif name == "inference_request_started":
            self.store.counter(
                "akoya_vllm_pool_inference_requests_started_total",
                1.0,
                {
                    "workload_type": str(event.get("workload_type") or ""),
                    "model": str(event.get("model") or ""),
                    "stream": str(bool(event.get("stream"))).lower(),
                },
                "Pool-routed inference requests started by this miner.",
            )
        elif name == "inference_request_rejected":
            self.store.counter(
                "akoya_vllm_pool_inference_requests_rejected_total",
                1.0,
                {"reason": str(event.get("reason") or "")},
                "Pool-routed inference requests rejected locally by this miner.",
            )
            if "active_pool_requests" in event:
                self.store.gauge(
                    "akoya_vllm_pool_inference_active_requests",
                    _numeric(event.get("active_pool_requests")),
                    help_text="Current active pool-routed inference requests.",
                )
        elif name == "inference_request_finished":
            self.store.counter(
                "akoya_vllm_pool_inference_requests_finished_total",
                1.0,
                {"finish_reason": str(event.get("finish_reason") or "")},
                "Pool-routed inference requests completed by this miner.",
            )
            self.store.gauge(
                "akoya_vllm_pool_inference_request_latency_ms_last",
                _numeric(event.get("latency_ms")),
                help_text="Most recent pool-routed inference request latency.",
            )
        elif name == "inference_request_failed":
            self.store.counter(
                "akoya_vllm_pool_inference_requests_failed_total",
                1.0,
                {"reason": str(event.get("reason") or "")},
                "Pool-routed inference requests that failed in the miner runtime.",
            )
            self.store.gauge(
                "akoya_vllm_pool_inference_request_latency_ms_last",
                _numeric(event.get("latency_ms")),
                help_text="Most recent pool-routed inference request latency.",
            )
        elif name == "inference_request_cancelled":
            self.store.counter(
                "akoya_vllm_pool_inference_requests_cancelled_total",
                1.0,
                {"reason": str(event.get("reason") or "")},
                "Pool-routed inference requests cancelled inside the miner runtime.",
            )
            self.store.gauge(
                "akoya_vllm_pool_inference_request_latency_ms_last",
                _numeric(event.get("latency_ms")),
                help_text="Most recent pool-routed inference request latency.",
            )
        elif name == "inference_request_cancelled_by_pool":
            self.store.counter(
                "akoya_vllm_pool_inference_cancellations_total",
                1.0,
                {"reason": str(event.get("reason") or "")},
                "Pool-routed inference cancellations received by this miner.",
            )
        elif name == "local_vllm_abort":
            self.store.counter(
                "akoya_vllm_local_vllm_abort_total",
                1.0,
                {"reason": str(event.get("reason") or "")},
                "Local vLLM HTTP requests aborted due to pool-routed cancellation.",
            )
        elif name == "worker_connected":
            self.store.counter(
                "akoya_vllm_worker_connections_total",
                1.0,
                {
                    "rank": _label(event.get("rank")),
                    "local_rank": _label(event.get("local_rank")),
                    "cuda_device": _label(event.get("cuda_device")),
                },
                "Worker IPC connections to the Akoya coordinator.",
            )
        elif name == "worker_mining_gate":
            self.store.gauge(
                "akoya_vllm_worker_mining_enabled",
                1.0 if bool(event.get("enabled")) else 0.0,
                help_text="Whether request-time share submission is enabled.",
            )
        elif name == "job_received":
            self.store.gauge(
                "akoya_vllm_current_job_target_nbits",
                _numeric(event.get("target_nbits")),
                help_text="Current pool-assigned share target nbits.",
            )
            self.store.gauge(
                "akoya_vllm_current_job_pool_seed_bytes",
                _numeric(event.get("pool_seed_len")),
                help_text="Length of the current V3 pool binding seed.",
            )
            self.store.gauge(
                "akoya_vllm_current_job_info",
                1.0,
                {"job_id": str(event.get("job_id") or "")},
                "Current Akoya vLLM job identity.",
            )
        elif name == "vardiff_update":
            self.store.counter("akoya_vllm_vardiff_updates_total", 1.0, help_text="Pool vardiff updates.")
            self.store.gauge(
                "akoya_vllm_current_job_target_nbits",
                _numeric(event.get("target_nbits")),
                help_text="Current pool-assigned share target nbits.",
            )
        elif name == "pool_error":
            self.store.counter(
                "akoya_vllm_pool_errors_total",
                1.0,
                {"code": str(event.get("code") or ""), "fatal": str(bool(event.get("fatal"))).lower()},
                "Akoya pool stream errors.",
            )
        elif name == "share_submitted":
            labels = {
                "worker_rank": _label(event.get("worker_rank")),
                "cuda_device": _label(event.get("cuda_device")),
            }
            self.store.counter(
                "akoya_vllm_share_submissions_by_worker_total",
                1.0,
                labels,
                "Akoya share submissions by worker.",
            )
            for metric, field, help_text in (
                ("akoya_vllm_share_worker_to_coordinator_ms_last", "worker_to_coordinator_ms", "Most recent worker-to-coordinator submit IPC latency."),
                ("akoya_vllm_share_coordinator_queue_ms_last", "coordinator_queue_ms", "Most recent coordinator share queue latency."),
                ("akoya_vllm_share_pool_stream_submit_ms_last", "pool_stream_submit_ms", "Most recent coordinator-to-pool stream submit latency."),
            ):
                if field in event:
                    self.store.gauge(metric, _numeric(event.get(field)), labels, help_text)
        elif name == "share_result":
            accepted = bool(event.get("accepted"))
            block = bool(event.get("is_block_find"))
            reason = str(event.get("message") or event.get("outcome") or ("accepted" if accepted else "unknown"))
            self.store.counter(
                "akoya_vllm_share_results_total",
                1.0,
                {
                    "accepted": str(accepted).lower(),
                    "block": str(block).lower(),
                    "reason": reason,
                },
                "Akoya share results returned by the pool.",
            )
            if block:
                self.store.counter(
                    "akoya_vllm_block_candidates_total",
                    1.0,
                    {"accepted": str(accepted).lower()},
                    "Akoya useful-vLLM block candidates reported by the pool.",
                )
        elif name == "useful_gemm_stats":
            rank = _label(event.get("worker_rank"))
            labels = {"worker_rank": rank}
            for metric, field, help_text in (
                ("akoya_vllm_useful_hashes_per_second", "hashes_s", "Estimated useful hashes per second."),
                ("akoya_vllm_useful_tmads_per_second", "tmads_s", "Useful mining trillion multiply-adds per second."),
                ("akoya_vllm_useful_tiles_per_second", "tiles_s", "Useful proof tiles evaluated per second."),
                ("akoya_vllm_useful_iterations_per_second", "iters_s", "Useful GEMM iterations per second."),
                ("akoya_vllm_expected_opens_per_second", "expected_opens_s", "Expected target opens per second at current target."),
                ("akoya_vllm_useful_window_iterations", "window_iters", "Useful GEMM iterations in the reporting window."),
                ("akoya_vllm_useful_window_seconds", "window_seconds", "Useful GEMM reporting window seconds."),
                ("akoya_vllm_useful_native_hits_total", "native_hits", "Native hit signals observed by launch-site stats."),
            ):
                self.store.gauge(metric, _numeric(event.get(field)), labels, help_text)
            expected = _numeric(event.get("expected_opens_s"))
            self.store.gauge(
                "akoya_vllm_expected_seconds_per_open",
                (1.0 / expected) if expected > 0 else 0.0,
                labels,
                "Expected seconds per share/open at current target.",
            )
            self.store.gauge(
                "akoya_vllm_useful_target_nbits",
                int(str(event.get("target_nbits") or "0").replace("0x", ""), 16)
                if str(event.get("target_nbits") or "").startswith("0x")
                else _numeric(event.get("target_nbits")),
                labels,
                "Target nbits used by useful GEMM stats.",
            )
        elif name == "useful_gemm_layer_stats":
            window = _numeric(event.get("window_seconds"), 1.0)
            for row in event.get("layers") or []:
                labels = {"layer_id": str(row.get("layer_id") or "")}
                calls = _numeric(row.get("calls"))
                hits = _numeric(row.get("native_hits"))
                self.store.gauge("akoya_vllm_layer_calls", calls, labels, "Layer useful GEMM calls in the reporting window.")
                self.store.gauge("akoya_vllm_layer_native_hits", hits, labels, "Layer native hit count in the reporting window.")
                self.store.gauge("akoya_vllm_layer_avg_total_ms", _numeric(row.get("avg_total_ms")), labels, "Average layer total useful GEMM latency.")
                self.store.gauge("akoya_vllm_layer_avg_native_ms", _numeric(row.get("avg_native_ms")), labels, "Average layer native useful GEMM latency.")
                self.store.gauge("akoya_vllm_layer_total_ms", _numeric(row.get("total_ms")), labels, "Layer total useful GEMM latency in the reporting window.")
                self.store.gauge("akoya_vllm_layer_hashes_per_second", _numeric(row.get("hashes_s")), labels, "Layer estimated useful hashes per second.")
                self.store.gauge("akoya_vllm_layer_tmads_per_second", _numeric(row.get("tmads_s")), labels, "Layer useful mining TMAD/s.")
                self.store.gauge("akoya_vllm_layer_window_seconds", window, labels, "Layer reporting window seconds.")
        elif name == "useful_op_registry_stats":
            self.store.gauge("akoya_vllm_useful_op_slots", _numeric(event.get("useful_op_slots")), help_text="Useful-op slot count.")
            self.store.gauge("akoya_vllm_useful_op_shapes", _numeric(event.get("useful_op_shapes")), help_text="Useful-op shape count.")
            self.store.gauge("akoya_vllm_useful_op_estimated_explicit_device_bytes", _numeric(event.get("useful_op_estimated_explicit_device_bytes")), help_text="Estimated explicit Akoya useful-op device bytes.")
            self.store.gauge("akoya_vllm_useful_op_native_reported_device_bytes", _numeric(event.get("useful_op_native_reported_bytes")), help_text="Native reported useful-op device bytes.")
            self.store.gauge("akoya_vllm_useful_op_b_padding_cache_entries", _numeric(event.get("useful_op_b_padding_cache_entries")), help_text="MoE padded-B cache entries held by the useful-op runtime.")
            self.store.gauge("akoya_vllm_useful_op_b_padding_cache_bytes", _numeric(event.get("useful_op_b_padding_cache_bytes")), help_text="MoE padded-B cache bytes held by the useful-op runtime.")
            self.store.gauge("akoya_vllm_useful_op_completed_launches", _numeric(event.get("completed_launches")), help_text="Total useful-op completed launches reported by native registry.")
            self.store.gauge("akoya_vllm_useful_op_completed_launches_delta", _numeric(event.get("completed_launches_delta")), help_text="Useful-op completed launches in the last registry window.")
            self.store.gauge("akoya_vllm_useful_op_hit_signals", _numeric(event.get("hit_signals")), help_text="Total useful-op hit signals.")
            self.store.gauge("akoya_vllm_useful_op_no_hit_signals", _numeric(event.get("no_hit_signals")), help_text="Total useful-op no-hit signals.")
            self.store.gauge("akoya_vllm_useful_op_overwritten_signals", _numeric(event.get("overwritten_signals")), help_text="Useful-op overwritten signal count.")
            for shape, shape_stats in (event.get("shapes") or {}).items():
                labels = {"shape": str(shape)}
                self.store.gauge("akoya_vllm_useful_op_shape_completed_launches", _numeric(shape_stats.get("completed_launches")), labels, "Completed useful-op launches by shape.")
                self.store.gauge("akoya_vllm_useful_op_shape_native_reported_device_bytes", _numeric(shape_stats.get("native_reported_device_bytes")), labels, "Native reported useful-op bytes by shape.")
                self.store.gauge("akoya_vllm_useful_op_shape_overwritten_signals", _numeric(shape_stats.get("overwritten_signals")), labels, "Overwritten useful-op signals by shape.")
        elif name == "useful_gemm_fallback_shape_gate":
            self.store.counter(
                "akoya_vllm_gemm_skipped_total",
                1.0,
                {"reason": str(event.get("reason") or "shape_gate")},
                "Useful GEMMs skipped before native mining.",
            )
        elif name.startswith("useful_gemm_candidate"):
            outcome = name.removeprefix("useful_gemm_candidate").strip("_") or "queued"
            self.store.counter(
                "akoya_vllm_useful_candidates_total",
                1.0,
                {"outcome": outcome},
                "Native useful hit candidates by outcome.",
            )
        elif name == "worker_candidate_finalize_timing":
            labels = {
                "source": str(event.get("source") or ""),
                "submitted": str(bool(event.get("submitted"))).lower(),
                "reason": str(event.get("reason") or ""),
            }
            self.store.counter(
                "akoya_vllm_candidate_finalizations_total",
                1.0,
                labels,
                "Useful share candidate finalizations by source and outcome.",
            )
            for metric, field, help_text in (
                ("akoya_vllm_candidate_queue_wait_ms_last", "queue_wait_ms", "Most recent candidate queue wait before finalization."),
                ("akoya_vllm_candidate_wire_build_ms_last", "wire_build_ms", "Most recent wire-share construction latency."),
                ("akoya_vllm_candidate_serialize_ms_last", "serialize_ms", "Most recent protobuf serialization latency."),
                ("akoya_vllm_candidate_ipc_ms_last", "ipc_ms", "Most recent worker submit IPC latency."),
                ("akoya_vllm_candidate_finalize_total_ms_last", "total_ms", "Most recent total candidate finalization latency."),
            ):
                self.store.gauge(metric, _numeric(event.get(field)), labels, help_text)
        elif name == "native_signal_corruption":
            self.store.counter("akoya_vllm_native_signal_corruption_total", 1.0, help_text="Native useful signal target or ownership mismatches.")
        elif name == "cuda_sync_failed":
            self.store.counter(
                "akoya_vllm_cuda_sync_failures_total",
                1.0,
                {"label": str(event.get("label") or "")},
                "CUDA synchronization failures observed by Akoya hooks.",
            )
        elif name == "mining_layer_filter":
            mode = str(event.get("mode") or "")
            self.store.gauge(
                "akoya_vllm_mining_layer_filter_info",
                1.0,
                {"mode": mode, "layers": ",".join(str(v) for v in event.get("layers") or [])},
                "Configured Akoya mining layer filter.",
            )

    def _gpu_metrics(self) -> list[tuple[str, float, dict[str, str], str]]:
        now = time.monotonic()
        cached_at, cached = self._gpu_cache
        if now - cached_at < 2.0:
            return cached
        try:
            output = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=1.5,
            )
        except Exception:
            self._gpu_cache = (now, [])
            return []
        metrics: list[tuple[str, float, dict[str, str], str]] = []
        for line in output.splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) < 5:
                continue
            index, name, used_mib, total_mib, util_pct = parts[:5]
            labels = {"gpu_index": index, "gpu_name": name}
            used = _numeric(used_mib) * 1024 * 1024
            total = _numeric(total_mib) * 1024 * 1024
            metrics.append(("akoya_vllm_gpu_memory_used_bytes", used, labels, "GPU memory used according to nvidia-smi."))
            metrics.append(("akoya_vllm_gpu_memory_total_bytes", total, labels, "GPU memory total according to nvidia-smi."))
            metrics.append(("akoya_vllm_gpu_memory_free_bytes", max(0.0, total - used), labels, "GPU memory free according to nvidia-smi."))
            metrics.append(("akoya_vllm_gpu_utilization_ratio", _numeric(util_pct) / 100.0, labels, "GPU utilization ratio according to nvidia-smi."))
        self._gpu_cache = (now, metrics)
        return metrics


class AkoyaPrometheusCollector:
    def __init__(self, spool_path: Path) -> None:
        self.aggregator = MetricsAggregator(spool_path)

    def collect(self):
        from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily

        counters, gauges, _types, help_map = self.aggregator.snapshot_for_prometheus()
        grouped: dict[str, list[tuple[tuple[tuple[str, str], ...], float, bool]]] = {}
        for key, value in counters.items():
            grouped.setdefault(key[0], []).append((key[1], value, True))
        for key, value in gauges.items():
            grouped.setdefault(key[0], []).append((key[1], value, False))

        for name in sorted(grouped):
            rows = grouped[name]
            label_names = sorted({label for labels, _value, _counter in rows for label, _val in labels})
            is_counter = all(counter for _labels, _value, counter in rows)
            family_cls = CounterMetricFamily if is_counter else GaugeMetricFamily
            family = family_cls(
                name,
                help_map.get(name, f"Akoya vLLM metric {name}."),
                labels=label_names,
            )
            for labels, value, _counter in rows:
                label_map = dict(labels)
                family.add_metric([label_map.get(label, "") for label in label_names], value)
            yield family


def register_prometheus_collector(spool_path: Path | None = None) -> AkoyaPrometheusCollector | None:
    if not metrics_enabled():
        return None
    global _REGISTERED_COLLECTOR
    with _REGISTER_LOCK:
        if _REGISTERED_COLLECTOR is not None:
            return _REGISTERED_COLLECTOR
        from prometheus_client import REGISTRY

        collector = AkoyaPrometheusCollector(spool_path or configure_metrics_spool(clear=False))
        REGISTRY.register(collector)
        _REGISTERED_COLLECTOR = collector
        return collector
