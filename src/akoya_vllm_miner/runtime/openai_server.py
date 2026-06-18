from __future__ import annotations

import argparse
import atexit
import asyncio
import hashlib
import importlib.util
import inspect
import json
import logging
import os
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

from akoya_vllm_miner.runtime.probe import emit_probe


LOG = logging.getLogger(__name__)
DEFAULT_POOL_ADDRESS = "https://pool-v2.akoyapool.com:443"
MODEL_ID = os.getenv("AKOYA_VLLM_MODEL", "pearl-ai/Llama-3.1-8B-Instruct-pearl")


def _optional_int_env(name: str) -> int | None:
    value = os.getenv(name)
    if value is None or not value.strip():
        return None
    return int(value)


def _optional_float_env(name: str) -> float | None:
    value = os.getenv(name)
    if value is None or not value.strip():
        return None
    return float(value)


def _is_local_model_reference(model: str) -> bool:
    normalized = model.replace("\\", "/")
    return (
        normalized.startswith(("./", "../", "/", "~/"))
        or normalized.startswith("models/")
        or (len(model) >= 2 and model[1] == ":")
    )


def _validate_model_reference(model: str) -> None:
    if not _is_local_model_reference(model):
        return

    path = Path(model).expanduser()
    if path.exists():
        return

    raise SystemExit(
        "Model path not found: "
        + model
        + "\n\n"
        + "Use a Hugging Face model id such as pearl-ai/Llama-3.1-8B-Instruct-pearl, "
        + "or put the local model at that path. For the small test model, copy the "
        + "Pearl-quantized TinyLlama artifact to ./models/tinyllama-pearl-int7 and run:\n\n"
        + "  python3 ./run.py --wallet <wallet> --model ./models/tinyllama-pearl-int7"
    )


def _truthy_env(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _load_local_model_config(model: str) -> dict[str, Any] | None:
    if not _is_local_model_reference(model):
        return None
    path = Path(model).expanduser()
    config_path = path / "config.json" if path.is_dir() else path
    if config_path.name != "config.json":
        return None
    try:
        return json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _iter_quantization_targets(config: dict[str, Any]) -> list[str]:
    quant = config.get("quantization_config")
    if not isinstance(quant, dict):
        return []
    groups = quant.get("config_groups")
    if not isinstance(groups, dict):
        return []
    targets: list[str] = []
    for group in groups.values():
        if not isinstance(group, dict):
            continue
        raw_targets = group.get("targets")
        if isinstance(raw_targets, list):
            targets.extend(str(target) for target in raw_targets)
        elif isinstance(raw_targets, str):
            targets.append(raw_targets)
    return targets


def _iter_config_dicts(config: dict[str, Any]) -> list[dict[str, Any]]:
    seen: set[int] = set()
    result: list[dict[str, Any]] = []

    def _walk(value: Any) -> None:
        if isinstance(value, dict):
            ident = id(value)
            if ident in seen:
                return
            seen.add(ident)
            result.append(value)
            for child in value.values():
                _walk(child)
        elif isinstance(value, list):
            for child in value:
                _walk(child)

    _walk(config)
    return result


def _model_config_looks_moe(config: dict[str, Any]) -> bool:
    for candidate in _iter_config_dicts(config):
        if any(target.lower() == "fusedmoe" for target in _iter_quantization_targets(candidate)):
            return True
        architectures = candidate.get("architectures")
        if isinstance(architectures, list) and any(
            "moe" in str(value).lower() for value in architectures
        ):
            return True
        moe_keys = {
            "enable_moe_block",
            "num_experts",
            "num_local_experts",
            "num_experts_per_tok",
            "moe_intermediate_size",
            "moe_layer_freq",
            "router_aux_loss_coef",
            "expert_config",
        }
        if any(key in candidate for key in moe_keys):
            return True
    return False


def _model_config_moe_shape(config: dict[str, Any]) -> tuple[int, int]:
    def _first_int(candidate: dict[str, Any], *keys: str) -> int:
        for key in keys:
            value = candidate.get(key)
            if isinstance(value, bool):
                continue
            if isinstance(value, int):
                return value
            if isinstance(value, str) and value.strip().isdigit():
                return int(value.strip())
        return 0

    for candidate in _iter_config_dicts(config):
        experts = _first_int(
            candidate,
            "num_experts",
            "num_local_experts",
            "n_routed_experts",
            "num_moe_experts",
        )
        top_k = _first_int(
            candidate,
            "num_experts_per_tok",
            "num_experts_per_token",
            "num_selected_experts",
            "top_k_experts",
            "top_k",
            "moe_top_k",
        )
        if experts > 0 and top_k > 0:
            return experts, top_k
    return 0, 0


def _model_reference_looks_moe(model: str) -> bool:
    config = _load_local_model_config(model)
    if config is not None:
        return _model_config_looks_moe(config)

    normalized = model.lower()
    if "gemma-4-e2b" in normalized or "gemma-4-e4b" in normalized:
        return False
    return "moe" in normalized or "-a3b" in normalized or "-a4b" in normalized


def _normalized_vllm_extra_args(args: argparse.Namespace) -> list[str]:
    extra = list(args.vllm_args)
    if extra and extra[0] == "--":
        extra = extra[1:]
    return extra


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Start the vLLM OpenAI API server with Akoya useful mining enabled."
    )
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--host", default=os.getenv("AKOYA_VLLM_HOST") or None)
    parser.add_argument("--port", type=int, default=_optional_int_env("AKOYA_VLLM_PORT"))
    parser.add_argument("--max-model-len", type=int, default=_optional_int_env("AKOYA_MAX_MODEL_LEN"))
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=_optional_float_env("AKOYA_GPU_MEMORY_UTILIZATION"),
    )
    parser.add_argument("--max-num-batched-tokens", type=int)
    parser.add_argument("--max-num-seqs", type=int)
    parser.add_argument(
        "--pool-address",
        default=os.getenv("AKOYA_POOL_ADDRESS", DEFAULT_POOL_ADDRESS),
        help=(
            "Akoya Edge gRPC endpoint. Use https:// for TLS, http:// for local plaintext. "
            f"Default: {DEFAULT_POOL_ADDRESS}"
        ),
    )
    parser.add_argument("--wallet", default=os.getenv("AKOYA_WALLET", ""))
    parser.add_argument(
        "--no-pool",
        action="store_true",
        help="Serve vLLM without registering or submitting shares to Akoya Pool.",
    )
    parser.add_argument("--worker", default=os.getenv("AKOYA_WORKER_NAME", "akoya-vllm"))
    parser.add_argument("--model-revision", default="local")
    parser.add_argument("--moe-e", type=int, default=_optional_int_env("AKOYA_VLLM_MOE_E"))
    parser.add_argument("--moe-top-k", type=int, default=_optional_int_env("AKOYA_VLLM_MOE_TOP_K"))
    parser.add_argument("--layer-id", action="append")
    parser.add_argument("--native-library-version", default="pearl_gemm_capi/useful")
    parser.add_argument("--cuda-arch", default=os.getenv("AKOYA_CUDA_ARCH", "sm86"))
    parser.add_argument("--gpu-memory-bytes", type=int, default=12 * 1024 * 1024 * 1024)
    parser.add_argument("--gpu-uuid", default=os.getenv("AKOYA_GPU_UUID", "unknown"))
    parser.add_argument(
        "--gpu-model",
        default=os.getenv("AKOYA_GPU_MODEL_OVERRIDE"),
        help=(
            "Override the GPU model name sent to Akoya Pool registration. "
            "Useful for local difficulty-profile testing; omit for nvidia-smi detection."
        ),
    )
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--claimed-hashrate", type=float, default=0.0)
    parser.add_argument("--miner-version", default="akoya-vllm-miner/0.1.0")
    parser.add_argument(
        "--no-metrics",
        action="store_true",
        help="Disable Akoya metrics registration in vLLM's existing /metrics endpoint.",
    )
    parser.add_argument(
        "--inference-stream-mode",
        choices=("off", "reserved", "pool"),
        default=os.getenv("AKOYA_VLLM_INFERENCE_STREAM_MODE", "reserved"),
        help=(
            "Pool-routed inference stream mode. The release default is 'reserved', "
            "which records the boundary without opening a pool InferenceRequestStream. "
            "Use 'pool' only when this miner should accept Akoya-routed inference work."
        ),
    )
    parser.add_argument(
        "--pool-inference-concurrency",
        type=int,
        default=_optional_int_env("AKOYA_VLLM_POOL_INFERENCE_CONCURRENCY") or 1,
        help="Future maximum concurrent pool-routed inference requests.",
    )
    parser.add_argument(
        "--local-request-reserve",
        type=int,
        default=_optional_int_env("AKOYA_VLLM_LOCAL_REQUEST_RESERVE") or 1,
        help="Future local request capacity reserve when pool-routed inference is enabled.",
    )
    parser.add_argument(
        "--pool-inference-queue",
        type=int,
        default=_optional_int_env("AKOYA_VLLM_POOL_INFERENCE_QUEUE") or 128,
        help="Future queue size for pool-routed inference requests.",
    )
    parser.add_argument(
        "--pool-inference-timeout",
        type=float,
        default=_optional_float_env("AKOYA_VLLM_POOL_INFERENCE_TIMEOUT") or 120.0,
        help="Future timeout in seconds for pool-routed inference requests.",
    )
    parser.add_argument(
        "--layer-pattern",
        action="append",
        help=(
            "Mine layers matching a shell-style pattern, for example "
            "'model.layers.*.mlp.gate_up_proj'. Repeat for multiple patterns."
        ),
    )
    parser.add_argument("--log-level", default=os.getenv("AKOYA_VLLM_LOG_LEVEL", "INFO"))
    parser.add_argument(
        "vllm_args",
        nargs=argparse.REMAINDER,
        help="Additional args passed to vLLM after '--'.",
    )
    return parser


def _build_forwarded_vllm_args(args: argparse.Namespace) -> list[str]:
    forwarded = [
        "--model",
        args.model,
    ]
    optional_args = [
        ("--host", args.host),
        ("--port", args.port),
        ("--max-model-len", args.max_model_len),
        ("--gpu-memory-utilization", args.gpu_memory_utilization),
        ("--max-num-batched-tokens", args.max_num_batched_tokens),
        ("--max-num-seqs", args.max_num_seqs),
    ]
    for flag, value in optional_args:
        if value is not None:
            forwarded.extend([flag, str(value)])
    extra = _normalized_vllm_extra_args(args)
    forwarded.extend(extra)
    return forwarded


def _configure_pool_environment(args: argparse.Namespace) -> None:
    if args.no_pool:
        os.environ["AKOYA_VLLM_POOL_ENABLED"] = "0"
        os.environ["AKOYA_VLLM_INFERENCE_STREAM_MODE"] = "off"
        os.environ.pop("AKOYA_VLLM_COORDINATOR_ENDPOINT", None)
        return

    os.environ["AKOYA_VLLM_POOL_ENABLED"] = "1"
    os.environ["AKOYA_VLLM_INFERENCE_STREAM_MODE"] = args.inference_stream_mode
    os.environ["AKOYA_VLLM_POOL_INFERENCE_CONCURRENCY"] = str(args.pool_inference_concurrency)
    os.environ["AKOYA_VLLM_LOCAL_REQUEST_RESERVE"] = str(args.local_request_reserve)
    os.environ["AKOYA_VLLM_POOL_INFERENCE_QUEUE"] = str(args.pool_inference_queue)
    os.environ["AKOYA_VLLM_POOL_INFERENCE_TIMEOUT"] = str(args.pool_inference_timeout)
    os.environ.setdefault("AKOYA_VLLM_MINE_DURING_COMPILE", "1")
    os.environ["AKOYA_POOL_ADDRESS"] = args.pool_address
    os.environ["AKOYA_WALLET"] = args.wallet
    os.environ["AKOYA_WORKER_NAME"] = args.worker
    os.environ["AKOYA_VLLM_MODEL"] = args.model
    os.environ["AKOYA_VLLM_MODEL_REVISION"] = args.model_revision
    moe_e = int(args.moe_e or 0)
    moe_top_k = int(args.moe_top_k or 0)
    if not (moe_e and moe_top_k):
        config = _load_local_model_config(args.model)
        if config is not None:
            moe_e, moe_top_k = _model_config_moe_shape(config)
    if (moe_e == 0) != (moe_top_k == 0):
        raise SystemExit("MoE useful mining requires both --moe-e and --moe-top-k, or neither")
    if moe_e and moe_top_k >= moe_e:
        raise SystemExit("MoE useful mining requires --moe-top-k to be less than --moe-e")
    if _model_reference_looks_moe(args.model) and not (moe_e and moe_top_k):
        raise SystemExit(
            "MoE model shape is required for Akoya V3 registration. "
            "Use a local model config with num_experts/num_experts_per_tok, "
            "or pass --moe-e <experts> --moe-top-k <top-k>."
        )
    os.environ["AKOYA_VLLM_MOE_E"] = str(moe_e)
    os.environ["AKOYA_VLLM_MOE_TOP_K"] = str(moe_top_k)
    if args.layer_id or args.layer_pattern:
        if args.layer_id:
            os.environ["AKOYA_VLLM_LAYER_IDS"] = ",".join(args.layer_id)
            LOG.info("Akoya mining layer filter enabled layers=%s", os.environ["AKOYA_VLLM_LAYER_IDS"])
            emit_probe(
                "mining_layer_filter",
                mode="allowlist",
                layers=list(args.layer_id),
            )
        else:
            os.environ.pop("AKOYA_VLLM_LAYER_IDS", None)
        if args.layer_pattern:
            os.environ["AKOYA_VLLM_LAYER_PATTERNS"] = ",".join(args.layer_pattern)
            LOG.info(
                "Akoya mining layer pattern filter enabled patterns=%s",
                os.environ["AKOYA_VLLM_LAYER_PATTERNS"],
            )
            emit_probe(
                "mining_layer_filter",
                mode="patterns",
                patterns=list(args.layer_pattern),
            )
        else:
            os.environ.pop("AKOYA_VLLM_LAYER_PATTERNS", None)
    elif os.getenv("AKOYA_VLLM_LAYER_IDS", "").strip():
        layers = [
            layer.strip()
            for layer in os.environ["AKOYA_VLLM_LAYER_IDS"].split(",")
            if layer.strip()
        ]
        os.environ["AKOYA_VLLM_LAYER_IDS"] = ",".join(layers)
        LOG.info("Akoya mining layer filter enabled from env layers=%s", os.environ["AKOYA_VLLM_LAYER_IDS"])
        emit_probe(
            "mining_layer_filter",
            mode="allowlist_env",
            layers=layers,
        )
    elif os.getenv("AKOYA_VLLM_LAYER_PATTERNS", "").strip():
        patterns = [
            pattern.strip()
            for pattern in os.environ["AKOYA_VLLM_LAYER_PATTERNS"].split(",")
            if pattern.strip()
        ]
        os.environ["AKOYA_VLLM_LAYER_PATTERNS"] = ",".join(patterns)
        LOG.info(
            "Akoya mining layer pattern filter enabled from env patterns=%s",
            os.environ["AKOYA_VLLM_LAYER_PATTERNS"],
        )
        emit_probe(
            "mining_layer_filter",
            mode="patterns_env",
            patterns=patterns,
        )
    else:
        os.environ.pop("AKOYA_VLLM_LAYER_IDS", None)
        os.environ.pop("AKOYA_VLLM_LAYER_PATTERNS", None)
        LOG.info("Akoya mining layer filter disabled; mining all Pearl-eligible layers")
        emit_probe("mining_layer_filter", mode="all_pearl_eligible")
    os.environ["AKOYA_VLLM_NATIVE_LIBRARY_VERSION"] = args.native_library_version
    os.environ["AKOYA_CUDA_ARCH"] = args.cuda_arch
    if args.gpu_model:
        os.environ["AKOYA_GPU_MODEL_OVERRIDE"] = args.gpu_model
        os.environ["AKOYA_GPU_MODEL"] = args.gpu_model
    else:
        os.environ.pop("AKOYA_GPU_MODEL_OVERRIDE", None)
        os.environ.setdefault("AKOYA_GPU_MODEL", "unknown")
    os.environ["AKOYA_GPU_UUID"] = args.gpu_uuid
    os.environ["AKOYA_GPU_INDEX"] = str(args.gpu_index)
    os.environ["AKOYA_GPU_MEMORY_BYTES"] = str(args.gpu_memory_bytes)
    if args.max_model_len is not None:
        os.environ["AKOYA_MAX_MODEL_LEN"] = str(args.max_model_len)
    else:
        os.environ.pop("AKOYA_MAX_MODEL_LEN", None)
    if args.max_num_batched_tokens is not None:
        os.environ["AKOYA_MAX_BATCH_TOKENS"] = str(args.max_num_batched_tokens)
    else:
        os.environ.pop("AKOYA_MAX_BATCH_TOKENS", None)
    os.environ["AKOYA_CLAIMED_HASHRATE"] = str(args.claimed_hashrate)
    os.environ["AKOYA_MINER_VERSION"] = args.miner_version


def _configure_vllm_cache_environment(args: argparse.Namespace) -> None:
    if os.getenv("VLLM_CACHE_ROOT"):
        LOG.info("Using caller-provided VLLM_CACHE_ROOT=%s", os.environ["VLLM_CACHE_ROOT"])
        return

    layer_ids = os.getenv("AKOYA_VLLM_LAYER_IDS", "")
    layer_patterns = os.getenv("AKOYA_VLLM_LAYER_PATTERNS", "")
    fingerprint_fields = [
        os.getenv("AKOYA_VLLM_CACHE_VERSION", "akoya-vllm-cache-v2"),
        f"pool={os.getenv('AKOYA_VLLM_POOL_ENABLED', '')}",
        f"model={args.model}",
        f"layers={layer_ids or '*'}",
        f"layer_patterns={layer_patterns or '*'}",
        f"compile_mining={os.getenv('AKOYA_VLLM_MINE_DURING_COMPILE', '')}",
        f"useful_op={os.getenv('AKOYA_VLLM_USEFUL_OP', '1')}",
        f"b_cache={os.getenv('AKOYA_VLLM_NATIVE_B_CACHE_MODE', 'none')}",
        f"min_m={os.getenv('AKOYA_VLLM_MIN_GEMM_M', '')}",
        f"min_n={os.getenv('AKOYA_VLLM_MIN_GEMM_N', '')}",
        f"min_k={os.getenv('AKOYA_VLLM_MIN_GEMM_K', '')}",
        f"mine_decode={os.getenv('AKOYA_VLLM_MINE_DECODE', '')}",
    ]
    digest = hashlib.sha256("\n".join(fingerprint_fields).encode("utf-8")).hexdigest()[:16]
    cache_base = os.getenv("AKOYA_VLLM_CACHE_ROOT")
    if cache_base:
        base = Path(cache_base).expanduser()
    else:
        xdg_cache_home = os.getenv("XDG_CACHE_HOME")
        base = Path(xdg_cache_home).expanduser() if xdg_cache_home else Path.home() / ".cache"
        base = base / "akoya-vllm-miner" / "vllm"
    root = base / digest
    os.environ["VLLM_CACHE_ROOT"] = str(root)
    LOG.info(
        "Using Akoya-scoped VLLM cache root=%s layers=%s",
        root,
        layer_ids or "*",
    )
    emit_probe("vllm_cache_root", path=str(root), fingerprint=digest, layers=layer_ids or "*")


def _install_vllm_ready_mining_gate(api_server: Any, coordinator: Any | None) -> None:
    if coordinator is None:
        return

    original = api_server.serve_http

    async def serve_http_with_mining_gate(*args: Any, **kwargs: Any) -> Any:
        coordinator.set_worker_mining_enabled(True)
        set_share_submission_enabled = getattr(coordinator, "set_share_submission_enabled", None)
        if callable(set_share_submission_enabled):
            set_share_submission_enabled(True)
        return await original(*args, **kwargs)

    api_server.serve_http = serve_http_with_mining_gate


def _start_vllm_health_share_gate(
    coordinator: Any | None,
    *,
    host: str | None,
    port: int | None,
) -> None:
    if coordinator is None:
        return

    connect_host = host or "127.0.0.1"
    if connect_host in {"0.0.0.0", "::"}:
        connect_host = "127.0.0.1"
    connect_port = int(port or 8000)
    health_url = f"http://{connect_host}:{connect_port}/health"

    def wait_for_vllm_health() -> None:
        while True:
            try:
                with urllib.request.urlopen(health_url, timeout=1.0) as response:
                    if 200 <= int(response.status) < 500:
                        coordinator.set_worker_mining_enabled(True)
                        set_share_submission_enabled = getattr(
                            coordinator,
                            "set_share_submission_enabled",
                            None,
                        )
                        if callable(set_share_submission_enabled):
                            set_share_submission_enabled(True)
                        emit_probe("vllm_ready_share_gate", health_url=health_url)
                        return
            except Exception:
                time.sleep(0.1)

    threading.Thread(
        target=wait_for_vllm_health,
        name="akoya-vllm-ready-share-gate",
        daemon=True,
    ).start()


def _mine_during_compile_enabled() -> bool:
    return os.getenv("AKOYA_VLLM_MINE_DURING_COMPILE", "1").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("VLLM_LOGGING_LEVEL", args.log_level.upper())
    os.environ.setdefault("VLLM_PLUGINS", "akoya_vllm_miner")
    os.environ.setdefault("VLLM_USE_DEEP_GEMM", "0")
    os.environ.setdefault("VLLM_DEEP_GEMM_WARMUP", "skip")
    os.environ.setdefault("AKOYA_VLLM_MODEL", args.model)

    _validate_model_reference(args.model)

    missing = [
        name for name in ("vllm", "vllm_miner") if importlib.util.find_spec(name) is None
    ]
    if missing:
        raise SystemExit(
            "Akoya vLLM runtime is incomplete. Missing Python module(s): "
            + ", ".join(missing)
            + ". Install the Akoya release wheelhouse and rerun build.sh."
        )

    if not args.no_pool:
        if not args.pool_address:
            raise SystemExit("--pool-address is required unless --no-pool is set")
        if not args.wallet:
            raise SystemExit("--wallet is required unless --no-pool is set")
    _configure_pool_environment(args)
    _configure_vllm_cache_environment(args)

    if args.no_metrics:
        os.environ["AKOYA_VLLM_METRICS_ENABLED"] = "0"
    else:
        from akoya_vllm_miner.runtime.metrics import (
            configure_metrics_spool,
            register_prometheus_collector,
        )

        spool_path = configure_metrics_spool(clear=True)
        if register_prometheus_collector(spool_path) is not None:
            LOG.info("Akoya Prometheus metrics registered in vLLM /metrics spool=%s", spool_path)
            emit_probe("metrics_started", endpoint="/metrics", spool=str(spool_path))

    coordinator = None
    inference_boundary = None
    if not args.no_pool:
        os.environ["AKOYA_VLLM_POOL_ENABLED"] = "1"
        from akoya_vllm_miner.runtime.coordinator import AkoyaPoolCoordinator
        from akoya_vllm_miner.runtime.inference_routing import (
            AkoyaInferenceStreamBoundary,
            build_inference_routing_config,
            normalize_inference_mode,
        )
        from akoya_vllm_miner.runtime.pool_submitter import pool_runtime_config_from_env

        pool_config = pool_runtime_config_from_env()
        if pool_config is None:
            raise SystemExit("Akoya pool runtime configuration is incomplete")
        # CUDA graph capture needs the useful op to be on the executed branch.
        # Keep worker mining open from startup once a job is available, but keep
        # share submission closed until the OpenAI server health check passes.
        coordinator = AkoyaPoolCoordinator(
            pool_config,
            mining_enabled=True,
            share_submission_enabled=False,
        )
        endpoint = coordinator.start()
        atexit.register(coordinator.stop)
        os.environ["AKOYA_VLLM_COORDINATOR_ENDPOINT"] = endpoint.to_env()
        deadline = time.monotonic() + 10.0
        while coordinator.current_job is None and time.monotonic() < deadline:
            time.sleep(0.05)
        if coordinator.current_job is None:
            LOG.warning("Akoya coordinator has no initial job before vLLM startup; warmup mining may fallback")
        session_identity = coordinator.session_identity
        if session_identity is None:
            raise SystemExit("Akoya coordinator registered without a session identity")
        inference_config = build_inference_routing_config(
            mode=normalize_inference_mode(args.inference_stream_mode, pool_enabled=True),
            host=args.host,
            port=args.port,
            model_id=args.model,
            model_revision=args.model_revision,
            pool_request_concurrency=args.pool_inference_concurrency,
            local_request_reserve=args.local_request_reserve,
            max_queue=args.pool_inference_queue,
            request_timeout_s=args.pool_inference_timeout,
            max_context_tokens=args.max_model_len or pool_config.max_context_tokens or 4096,
            max_input_tokens=args.max_model_len or pool_config.max_context_tokens or 4096,
            max_output_tokens=args.max_num_batched_tokens or 1024,
            max_batch_tokens=args.max_num_batched_tokens or pool_config.max_batch_tokens or 4096,
            runtime_version=args.miner_version,
        )
        inference_boundary = AkoyaInferenceStreamBoundary(
            inference_config,
            session_identity=session_identity,
            pool_client=coordinator.pool_client,
        )
        inference_boundary.start()
        atexit.register(inference_boundary.stop)
    else:
        os.environ["AKOYA_VLLM_POOL_ENABLED"] = "0"
        LOG.info("Akoya pool disabled; serving local vLLM requests without mining")

    from akoya_vllm_miner.runtime.plugin import register as register_akoya_vllm_plugin

    register_akoya_vllm_plugin()

    LOG.info("importing vLLM OpenAI server modules")
    import vllm.entrypoints.openai.api_server as api_server
    from vllm.entrypoints.openai.cli_args import make_arg_parser
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    LOG.info("vLLM OpenAI server modules imported")

    _install_vllm_ready_mining_gate(api_server, coordinator)
    _start_vllm_health_share_gate(coordinator, host=args.host, port=args.port)

    forwarded = _build_forwarded_vllm_args(args)
    LOG.info(
        "starting vLLM OpenAI server model=%s host=%s port=%s pool=%s",
        args.model,
        args.host or "vllm-default",
        args.port or "vllm-default",
        args.pool_address or "none",
    )

    vllm_parser = make_arg_parser(FlexibleArgumentParser())
    vllm_args = vllm_parser.parse_args(forwarded)
    result = api_server.run_server(vllm_args)
    if inspect.isawaitable(result):
        asyncio.run(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
