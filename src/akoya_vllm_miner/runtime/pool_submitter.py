from __future__ import annotations

from dataclasses import dataclass
import os
import logging
import subprocess

from akoya_vllm_miner.pool import (
    GpuCard,
    PoolRegisterConfig,
    UsefulMinerCapabilities,
    UsefulModelCapability,
)


LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class PoolRuntimeConfig:
    address: str
    wallet_address: str
    worker_name: str
    model_id: str
    model_revision: str
    layer_ids: tuple[str, ...]
    native_library_version: str
    cuda_arch: str
    gpu_model: str
    gpu_uuid: str
    gpu_index: int
    gpu_memory_bytes: int
    max_context_tokens: int
    max_batch_tokens: int
    gpu_cards: tuple[GpuCard, ...] = ()
    adapter_version: int = 1
    adapter_q: int = 8
    claimed_hashrate: float = 0.0
    miner_version: str = "akoya-vllm-miner/0.1.0"
    k: int = 64
    pool_timeout: float = 60.0
    stream_timeout: float = 900.0
    moe_e: int = 0
    moe_top_k: int = 0


def detect_visible_gpus(
    *,
    fallback_model: str,
    fallback_uuid: str,
    fallback_memory_bytes: int,
    model_override: str | None = None,
) -> tuple[GpuCard, ...]:
    override = model_override.strip() if model_override else ""
    if os.getenv("AKOYA_VLLM_DISABLE_GPU_AUTO_DETECT", "").lower() in {"1", "true", "yes"}:
        return (
            GpuCard(
                uuid=fallback_uuid,
                model=override or fallback_model,
                index=0,
            ),
        )

    query = "index,uuid,name,memory.total"
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                f"--query-gpu={query}",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=5.0,
        )
    except (OSError, subprocess.SubprocessError):
        result = None

    cards: list[GpuCard] = []
    if result is not None and result.returncode == 0:
        for line in result.stdout.splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) != 4:
                continue
            index_text, uuid, name, _memory_mib = parts
            try:
                index = int(index_text)
            except ValueError:
                continue
            cards.append(
                GpuCard(
                    uuid=uuid or f"gpu-{index}",
                    model=override or name or "unknown",
                    index=index,
                )
            )

    if cards:
        return tuple(cards)

    return (
        GpuCard(
            uuid=fallback_uuid,
            model=override or fallback_model,
            index=0,
        ),
    )


def build_pool_register_config(config: PoolRuntimeConfig) -> PoolRegisterConfig:
    gpu_cards = config.gpu_cards or (
        GpuCard(
            uuid=config.gpu_uuid,
            model=config.gpu_model,
            index=config.gpu_index,
            hashrate=config.claimed_hashrate,
        ),
    )
    if config.claimed_hashrate and gpu_cards:
        per_gpu_hashrate = config.claimed_hashrate / len(gpu_cards)
        gpu_cards = tuple(
            GpuCard(
                uuid=card.uuid,
                model=card.model,
                index=card.index,
                hashrate=card.hashrate or per_gpu_hashrate,
            )
            for card in gpu_cards
        )
    return PoolRegisterConfig(
        wallet_address=config.wallet_address,
        worker_name=config.worker_name,
        miner_version=config.miner_version,
        claimed_total_hashrate=config.claimed_hashrate,
        k=config.k,
        gpu_cards=gpu_cards,
        capabilities=UsefulMinerCapabilities(
            models=(
                UsefulModelCapability(
                    model_id=config.model_id,
                    model_revision=config.model_revision,
                    layer_ids=config.layer_ids,
                    moe_e=config.moe_e,
                    moe_top_k=config.moe_top_k,
                ),
            ),
            native_library_version=config.native_library_version,
            cuda_arch=config.cuda_arch,
            gpu_memory_bytes=config.gpu_memory_bytes,
            max_context_tokens=config.max_context_tokens,
            max_batch_tokens=config.max_batch_tokens,
            adapter_version=config.adapter_version,
            adapter_q=config.adapter_q,
        ),
    )


def _optional_int_env(name: str, default: int = 0) -> int:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return int(value)


def pool_runtime_config_from_env() -> PoolRuntimeConfig | None:
    enabled = os.getenv("AKOYA_VLLM_POOL_ENABLED", "").lower() in {"1", "true", "yes"}
    if not enabled:
        return None

    address = os.getenv("AKOYA_POOL_ADDRESS", "")
    wallet = os.getenv("AKOYA_WALLET", "")
    if not address or not wallet:
        LOG.warning("pool runtime env is enabled but AKOYA_POOL_ADDRESS or AKOYA_WALLET is empty")
        return None

    layer_ids = tuple(
        layer.strip()
        for layer in os.getenv("AKOYA_VLLM_LAYER_IDS", "").split(",")
        if layer.strip()
    )
    gpu_memory_bytes = int(os.getenv("AKOYA_GPU_MEMORY_BYTES", str(12 * 1024 * 1024 * 1024)))
    gpu_model = os.getenv("AKOYA_GPU_MODEL", "unknown")
    gpu_model_override = os.getenv("AKOYA_GPU_MODEL_OVERRIDE", "")
    gpu_uuid = os.getenv("AKOYA_GPU_UUID", "unknown")
    return PoolRuntimeConfig(
        address=address,
        wallet_address=wallet,
        worker_name=os.getenv("AKOYA_WORKER_NAME", "akoya-vllm"),
        model_id=os.getenv("AKOYA_VLLM_MODEL", os.getenv("AKOYA_MODEL", "")),
        model_revision=os.getenv("AKOYA_VLLM_MODEL_REVISION", "local"),
        layer_ids=layer_ids,
        native_library_version=os.getenv("AKOYA_VLLM_NATIVE_LIBRARY_VERSION", "pearl_gemm_capi/useful"),
        cuda_arch=os.getenv("AKOYA_CUDA_ARCH", "sm86"),
        gpu_model=gpu_model,
        gpu_uuid=gpu_uuid,
        gpu_index=int(os.getenv("AKOYA_GPU_INDEX", "0")),
        gpu_memory_bytes=gpu_memory_bytes,
        gpu_cards=detect_visible_gpus(
            fallback_model=gpu_model,
            fallback_uuid=gpu_uuid,
            fallback_memory_bytes=gpu_memory_bytes,
            model_override=gpu_model_override,
        ),
        max_context_tokens=_optional_int_env("AKOYA_MAX_MODEL_LEN"),
        max_batch_tokens=_optional_int_env("AKOYA_MAX_BATCH_TOKENS"),
        adapter_q=int(os.getenv("AKOYA_VLLM_ADAPTER_Q", "8")),
        claimed_hashrate=float(os.getenv("AKOYA_CLAIMED_HASHRATE", "0.0")),
        miner_version=os.getenv("AKOYA_MINER_VERSION", "akoya-vllm-miner/0.1.0"),
        moe_e=_optional_int_env("AKOYA_VLLM_MOE_E"),
        moe_top_k=_optional_int_env("AKOYA_VLLM_MOE_TOP_K"),
    )
