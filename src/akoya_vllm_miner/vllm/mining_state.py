from __future__ import annotations

from types import SimpleNamespace

from akoya_vllm_miner.vllm.pearl_gemm import HostSignalHeaderPinnedPool


class _NoopAsyncManager:
    def __init__(self) -> None:
        self._conf = SimpleNamespace(
            quantization_fast_math=False,
            skip_block_submission=True,
        )

    def get_mining_job(self):
        raise RuntimeError("Akoya vLLM does not use Pearl gateway mining jobs")

    def schedule_status_check(self, *_args, **_kwargs) -> None:
        return None


_MANAGER = _NoopAsyncManager()
_PINNED_POOL = HostSignalHeaderPinnedPool()


def get_async_manager() -> _NoopAsyncManager:
    return _MANAGER


def get_pinned_pool() -> HostSignalHeaderPinnedPool:
    return _PINNED_POOL


def ensure_pinned_pool_at_least(_pool_size: int) -> None:
    # The Akoya shim uses the fixed pinned pool created above. Dense useful-op
    # paths use native signal rings; MoE keeps this hook for vLLM compatibility.
    return None
