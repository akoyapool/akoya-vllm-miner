#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


CORRECTNESS_ERROR_EVENTS = {
    "native_signal_corruption",
    "worker_candidate_native_hash_mismatch",
    "worker_candidate_below_target",
    "useful_gemm_signal_finalize_error",
    "cuda_sync_failed",
}

DERIVED_CORRECTNESS_ERROR_NATIVE_SIGNAL_OVERWRITTEN = "native_signal_overwritten"


def _as_int(value: object) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _load_events(path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if isinstance(event, dict):
                events.append(event)
    return events


def _reason_from_share_result(event: dict[str, Any]) -> str:
    message = str(event.get("message") or "").strip()
    outcome = str(event.get("outcome") or "").strip()
    accepted = bool(event.get("accepted"))
    if accepted:
        return "accepted"
    if message:
        return message
    if outcome:
        return outcome
    return "rejected"


def summarize_events(events: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(str(event.get("event") or "") for event in events)
    correctness_errors = [
        event for event in events if str(event.get("event") or "") in CORRECTNESS_ERROR_EVENTS
    ]
    share_results = [event for event in events if event.get("event") == "share_result"]
    reject_reasons = Counter(_reason_from_share_result(event) for event in share_results)
    candidates = [event for event in events if event.get("event") == "useful_gemm_candidate"]
    dropped_padding = [
        event for event in events if event.get("event") == "useful_gemm_candidate_dropped_padding"
    ]
    submitted = [event for event in events if event.get("event") == "share_submitted"]
    accepted = [event for event in share_results if bool(event.get("accepted"))]
    blocks = [
        event
        for event in share_results
        if bool(event.get("is_block_find")) or str(event.get("message") or "").lower() == "block"
    ]

    latest_useful_stats = None
    latest_registry_stats = None
    native_signal_overwritten = 0
    registry_windows: list[dict[str, Any]] = []
    layer_windows: list[dict[str, Any]] = []
    layer_totals: dict[str, dict[str, Any]] = {}
    for event in events:
        name = event.get("event")
        if name == "useful_gemm_stats":
            latest_useful_stats = event
            native_signal_overwritten = max(
                native_signal_overwritten,
                _as_int(event.get("useful_op_overwritten_signals")),
            )
        elif name == "useful_op_registry_stats":
            latest_registry_stats = event
            registry_windows.append(event)
            native_signal_overwritten = max(
                native_signal_overwritten,
                _as_int(event.get("overwritten_signals")),
            )
        elif name == "useful_gemm_layer_stats":
            layer_windows.append(event)
            for row in event.get("layers") or []:
                layer_id = str(row.get("layer_id") or "")
                if not layer_id:
                    continue
                total = layer_totals.setdefault(
                    layer_id,
                    {
                        "layer_id": layer_id,
                        "calls": 0,
                        "native_hits": 0,
                        "total_ms": 0.0,
                        "last_shape": "",
                        "last_original_m": None,
                        "last_payable_m": None,
                        "last_committed_m": None,
                        "last_native_m": None,
                    },
                )
                total["calls"] += int(row.get("calls") or 0)
                total["native_hits"] += int(row.get("native_hits") or 0)
                total["total_ms"] += float(row.get("total_ms") or 0.0)
                if row.get("last_shape"):
                    total["last_shape"] = str(row["last_shape"])
                for key in ("last_original_m", "last_payable_m", "last_committed_m", "last_native_m"):
                    if row.get(key) is not None:
                        total[key] = int(row[key])

    layer_summary = sorted(
        layer_totals.values(),
        key=lambda row: (-float(row["total_ms"]), str(row["layer_id"])),
    )
    event_examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in correctness_errors:
        name = str(event.get("event") or "")
        if len(event_examples[name]) < 3:
            event_examples[name].append(event)

    correctness_error_counts = {
        name: counts[name] for name in sorted(CORRECTNESS_ERROR_EVENTS) if counts[name]
    }
    correctness_error_count = len(correctness_errors)
    if native_signal_overwritten:
        correctness_error_counts[
            DERIVED_CORRECTNESS_ERROR_NATIVE_SIGNAL_OVERWRITTEN
        ] = native_signal_overwritten
        correctness_error_count += native_signal_overwritten
        source = latest_registry_stats or latest_useful_stats
        if source:
            event_examples[DERIVED_CORRECTNESS_ERROR_NATIVE_SIGNAL_OVERWRITTEN].append(
                source
            )

    registry_summary = {
        "windows": len(registry_windows),
        "max_completed_launches_delta": max(
            (int(event.get("completed_launches_delta") or 0) for event in registry_windows),
            default=0,
        ),
        "max_hit_signals_delta": max(
            (int(event.get("hit_signals_delta") or 0) for event in registry_windows),
            default=0,
        ),
        "final_completed_launches": int(
            (latest_registry_stats or {}).get("completed_launches") or 0
        ),
        "final_hit_signals": int((latest_registry_stats or {}).get("hit_signals") or 0),
        "final_overwritten_signals": int(
            (latest_registry_stats or {}).get("overwritten_signals") or 0
        ),
    }

    return {
        "events": sum(counts.values()),
        "event_counts": dict(sorted(counts.items())),
        "correctness_error_count": correctness_error_count,
        "correctness_error_counts": correctness_error_counts,
        "correctness_error_examples": dict(event_examples),
        "native_candidates": len(candidates),
        "padding_dropped_candidates": len(dropped_padding),
        "shares_submitted": len(submitted),
        "share_results": len(share_results),
        "shares_accepted": len(accepted),
        "block_finds": len(blocks),
        "share_result_reasons": dict(sorted(reject_reasons.items())),
        "latest_useful_gemm_stats": latest_useful_stats,
        "latest_useful_op_registry_stats": latest_registry_stats,
        "useful_op_registry_summary": registry_summary,
        "layer_stat_windows": len(layer_windows),
        "layer_summary": layer_summary,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Summarize Akoya vLLM JSONL probe output.")
    parser.add_argument("probe_file", type=Path)
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON only")
    parser.add_argument(
        "--fail-on-correctness-errors",
        action="store_true",
        help="exit nonzero if native trigger/hash correctness errors are present",
    )
    parser.add_argument("--require-native-hit", action="store_true")
    parser.add_argument("--require-share-submitted", action="store_true")
    parser.add_argument("--require-share-accepted", action="store_true")
    parser.add_argument("--require-layer-stats", action="store_true")
    return parser


def _check_requirements(args: argparse.Namespace, summary: dict[str, Any]) -> list[str]:
    failures: list[str] = []
    if args.fail_on_correctness_errors and summary["correctness_error_count"]:
        failures.append(
            f"correctness errors present: {summary['correctness_error_counts']}"
        )
    if args.require_native_hit and int(summary["native_candidates"]) <= 0:
        failures.append("no useful_gemm_candidate native hits found")
    if args.require_share_submitted and int(summary["shares_submitted"]) <= 0:
        failures.append("no share_submitted events found")
    if args.require_share_accepted and int(summary["shares_accepted"]) <= 0:
        failures.append("no accepted share_result events found")
    if args.require_layer_stats and int(summary["layer_stat_windows"]) <= 0:
        failures.append("no useful_gemm_layer_stats windows found")
    return failures


def main() -> int:
    args = _build_parser().parse_args([arg.rstrip("\r") for arg in sys.argv[1:]])
    events = _load_events(args.probe_file)
    summary = summarize_events(events)
    failures = _check_requirements(args, summary)

    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        latest = summary.get("latest_useful_gemm_stats") or {}
        registry = summary.get("latest_useful_op_registry_stats") or {}
        print(f"probe={args.probe_file}")
        print(f"events={summary['events']}")
        print(f"correctness_errors={summary['correctness_error_counts']}")
        print(
            "native_candidates="
            f"{summary['native_candidates']} dropped_padding={summary['padding_dropped_candidates']}"
        )
        print(
            "shares="
            f"submitted={summary['shares_submitted']} results={summary['share_results']} "
            f"accepted={summary['shares_accepted']} blocks={summary['block_finds']} "
            f"reasons={summary['share_result_reasons']}"
        )
        if latest:
            print(
                "latest_useful_gemm_stats="
                f"hashrate={latest.get('hashrate')} tmads_s={latest.get('tmads_s')} "
                f"native_hits={latest.get('native_hits')} "
                f"shares_submitted={latest.get('shares_submitted')} "
                f"useful_op_completed={latest.get('useful_op_completed_launches')} "
                f"useful_op_hits={latest.get('useful_op_hit_signals')} "
                f"useful_op_overwritten={latest.get('useful_op_overwritten_signals')}"
            )
        if registry:
            registry_summary = summary.get("useful_op_registry_summary") or {}
            print(
                "latest_registry="
                f"slots={registry.get('useful_op_slots')} "
                f"shapes={registry.get('useful_op_shapes')} "
                f"native_bytes={registry.get('native_reported_bytes')} "
                f"completed={registry.get('completed_launches')} "
                f"completed_delta={registry.get('completed_launches_delta')} "
                f"max_completed_delta={registry_summary.get('max_completed_launches_delta')} "
                f"hits={registry.get('hit_signals')} "
                f"overwritten={registry.get('overwritten_signals')}"
            )
        if summary["layer_summary"]:
            print("top_layers:")
            for row in summary["layer_summary"][:10]:
                row_counts = ""
                if row.get("last_original_m") is not None:
                    row_counts = (
                        f" rows=orig:{row.get('last_original_m')} "
                        f"payable:{row.get('last_payable_m')} "
                        f"committed:{row.get('last_committed_m')} "
                        f"native:{row.get('last_native_m')}"
                    )
                print(
                    f"  {row['layer_id']} calls={row['calls']} "
                    f"hits={row['native_hits']} total_ms={row['total_ms']:.3f} "
                    f"shape={row['last_shape']}{row_counts}"
                )
        if failures:
            print("failures:", file=sys.stderr)
            for failure in failures:
                print(f"  {failure}", file=sys.stderr)

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
