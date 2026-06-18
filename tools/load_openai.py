#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import signal
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any


PROMPTS = (
    "Write one concise sentence about useful proof of work.",
    "Explain briefly how a mining pool verifies shares.",
    "Summarize vLLM serving in one short paragraph.",
    "List three terms related to GPU inference.",
    "Complete this sentence: Akoya useful mining",
    "Give a tiny JSON object with status and reason fields.",
    "Describe why inference requests exercise GEMM kernels.",
    "Say hello to a local Akoya miner.",
)


@dataclass
class Counters:
    started: int = 0
    ok: int = 0
    failed: int = 0
    completion_tokens: int = 0
    prompt_tokens: int = 0
    total_latency: float = 0.0
    max_latency: float = 0.0


def _json_request(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def discover_model(base_url: str, timeout: float) -> str:
    data = _json_request_get(f"{base_url.rstrip('/')}/v1/models", timeout)
    models = data.get("data") or []
    if not models:
        raise RuntimeError("server returned no models")
    model_id = models[0].get("id")
    if not model_id:
        raise RuntimeError("first model entry did not include an id")
    return str(model_id)


def _json_request_get(url: str, timeout: float) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def build_payload(args: argparse.Namespace, model: str, index: int) -> tuple[str, dict[str, Any]]:
    prompt = f"{random.choice(PROMPTS)}\nRequest {index}:"
    if args.chat:
        return (
            f"{args.url.rstrip('/')}/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": args.max_tokens,
                "temperature": args.temperature,
            },
        )
    return (
        f"{args.url.rstrip('/')}/v1/completions",
        {
            "model": model,
            "prompt": prompt,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
        },
    )


def run_one(args: argparse.Namespace, model: str, index: int) -> tuple[bool, float, int, int, str]:
    url, payload = build_payload(args, model, index)
    started = time.perf_counter()
    try:
        response = _json_request(url, payload, args.timeout)
        latency = time.perf_counter() - started
        usage = response.get("usage") or {}
        return (
            True,
            latency,
            int(usage.get("prompt_tokens") or 0),
            int(usage.get("completion_tokens") or 0),
            "",
        )
    except Exception as exc:
        return False, time.perf_counter() - started, 0, 0, repr(exc)


def print_stats(counters: Counters, last: Counters, started_at: float, last_at: float) -> float:
    now = time.perf_counter()
    elapsed = max(0.001, now - started_at)
    window = max(0.001, now - last_at)
    delta_ok = counters.ok - last.ok
    delta_fail = counters.failed - last.failed
    delta_tokens = counters.completion_tokens - last.completion_tokens
    mean_latency = counters.total_latency / counters.ok if counters.ok else 0.0
    inflight = counters.started - counters.ok - counters.failed
    print(
        "load stats "
        f"started={counters.started} inflight={inflight} ok={counters.ok} failed={counters.failed} "
        f"req/s={delta_ok / window:.2f} total_req/s={counters.ok / elapsed:.2f} "
        f"tok/s={delta_tokens / window:.1f} "
        f"mean_latency={mean_latency:.3f}s max_latency={counters.max_latency:.3f}s",
        flush=True,
    )
    last.started = counters.started
    last.ok = counters.ok
    last.failed = counters.failed
    last.prompt_tokens = counters.prompt_tokens
    last.completion_tokens = counters.completion_tokens
    last.total_latency = counters.total_latency
    last.max_latency = counters.max_latency
    return now


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Continuously exercise an OpenAI-compatible vLLM server."
    )
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="vLLM base URL")
    parser.add_argument("--model", default="", help="model id; defaults to first /v1/models entry")
    parser.add_argument("--chat", action="store_true", help="use /v1/chat/completions")
    parser.add_argument("--concurrency", type=int, default=8, help="maximum in-flight requests")
    parser.add_argument("--requests", type=int, default=0, help="stop after this many requests; 0 runs until Ctrl+C")
    parser.add_argument("--rate", type=float, default=0.0, help="optional request start rate cap")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--stats-interval", type=float, default=5.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.concurrency < 1:
        raise SystemExit("--concurrency must be at least 1")
    model = args.model or discover_model(args.url, args.timeout)
    print(
        f"load starting url={args.url.rstrip('/')} model={model} "
        f"concurrency={args.concurrency} max_tokens={args.max_tokens} "
        f"rate={'unlimited' if args.rate <= 0 else args.rate}",
        flush=True,
    )

    stop = threading.Event()

    def handle_signal(_signum: int, _frame: Any) -> None:
        stop.set()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    counters = Counters()
    last = Counters()
    started_at = time.perf_counter()
    last_stats_at = started_at
    next_start_at = started_at
    index = 0
    pending: set[concurrent.futures.Future[tuple[bool, float, int, int, str]]] = set()

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        while not stop.is_set():
            while len(pending) < args.concurrency and (
                args.requests <= 0 or counters.started < args.requests
            ):
                if args.rate > 0:
                    now = time.perf_counter()
                    if now < next_start_at:
                        break
                    next_start_at = max(next_start_at + (1.0 / args.rate), now)
                future = executor.submit(run_one, args, model, index)
                pending.add(future)
                counters.started += 1
                index += 1

            if not pending:
                break

            done, pending = concurrent.futures.wait(
                pending,
                timeout=0.05,
                return_when=concurrent.futures.FIRST_COMPLETED,
            )
            for future in done:
                ok, latency, prompt_tokens, completion_tokens, error = future.result()
                counters.max_latency = max(counters.max_latency, latency)
                if ok:
                    counters.ok += 1
                    counters.prompt_tokens += prompt_tokens
                    counters.completion_tokens += completion_tokens
                    counters.total_latency += latency
                else:
                    counters.failed += 1
                    print(f"request failed: {error}", file=sys.stderr, flush=True)

            now = time.perf_counter()
            if now - last_stats_at >= args.stats_interval:
                last_stats_at = print_stats(counters, last, started_at, last_stats_at)

            if args.requests > 0 and counters.started >= args.requests and not pending:
                break

    print_stats(counters, last, started_at, last_stats_at)
    return 0 if counters.failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
