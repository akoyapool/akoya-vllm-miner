#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class RequestResult:
    ok: bool
    latency_ms: float
    status: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    error: str = ""


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Profile an OpenAI-compatible vLLM server.")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--requests", type=int, default=16)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument(
        "--prompt",
        default="Write one short sentence about useful inference.",
    )
    parser.add_argument(
        "--prompt-repeat",
        type=int,
        default=1,
        help="Repeat the prompt text to increase prefill length.",
    )
    parser.add_argument(
        "--vary-prompts",
        action="store_true",
        help="Append a per-request nonce so vLLM cannot satisfy all requests from prefix cache.",
    )
    return parser


def _post_json(url: str, payload: dict[str, Any], timeout: float) -> RequestResult:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
            latency_ms = (time.perf_counter() - started) * 1000.0
            decoded = json.loads(body.decode("utf-8"))
            usage = decoded.get("usage") or {}
            return RequestResult(
                ok=True,
                latency_ms=latency_ms,
                status=int(response.status),
                prompt_tokens=int(usage.get("prompt_tokens") or 0),
                completion_tokens=int(usage.get("completion_tokens") or 0),
                total_tokens=int(usage.get("total_tokens") or 0),
            )
    except urllib.error.HTTPError as exc:
        latency_ms = (time.perf_counter() - started) * 1000.0
        error = exc.read().decode("utf-8", errors="replace")
        return RequestResult(
            ok=False,
            latency_ms=latency_ms,
            status=int(exc.code),
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            error=error[:1000],
        )
    except Exception as exc:
        latency_ms = (time.perf_counter() - started) * 1000.0
        return RequestResult(
            ok=False,
            latency_ms=latency_ms,
            status=0,
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            error=str(exc),
        )


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((pct / 100.0) * (len(ordered) - 1))))
    return ordered[index]


def main() -> int:
    args = _build_parser().parse_args()
    prompt = " ".join([args.prompt] * max(1, args.prompt_repeat))
    payload = {
        "model": args.model,
        "prompt": prompt,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
    }
    endpoint = args.url.rstrip("/") + "/v1/completions"

    started = time.perf_counter()
    results: list[RequestResult] = []
    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as executor:
        futures = [
            executor.submit(
                _post_json,
                endpoint,
                {
                    **payload,
                    "prompt": (
                        f"Request nonce: {index}.\n{prompt}"
                        if args.vary_prompts
                        else prompt
                    ),
                },
                args.timeout,
            )
            for index in range(max(1, args.requests))
        ]
        for future in as_completed(futures):
            results.append(future.result())
    elapsed_s = time.perf_counter() - started

    ok_results = [result for result in results if result.ok]
    latencies = [result.latency_ms for result in ok_results]
    completion_tokens = sum(result.completion_tokens for result in ok_results)
    total_tokens = sum(result.total_tokens for result in ok_results)
    summary = {
        "url": args.url,
        "model": args.model,
        "requests": len(results),
        "concurrency": args.concurrency,
        "ok": len(ok_results),
        "failed": len(results) - len(ok_results),
        "elapsed_s": round(elapsed_s, 3),
        "requests_per_s": round(len(ok_results) / elapsed_s, 4) if elapsed_s else 0.0,
        "completion_tokens_per_s": round(completion_tokens / elapsed_s, 4) if elapsed_s else 0.0,
        "total_tokens_per_s": round(total_tokens / elapsed_s, 4) if elapsed_s else 0.0,
        "latency_ms": {
            "mean": round(statistics.fmean(latencies), 3) if latencies else 0.0,
            "p50": round(_percentile(latencies, 50), 3),
            "p95": round(_percentile(latencies, 95), 3),
            "max": round(max(latencies), 3) if latencies else 0.0,
        },
        "results": [asdict(result) for result in results],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if len(ok_results) == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
