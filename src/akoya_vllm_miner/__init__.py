"""Akoya useful-work vLLM miner."""

from .consensus.adapter import AdapterContext, AdapterSpec, apply_adapter, correction, derive_adapter
from .consensus.share import PoolContext, Share, build_share
from .consensus.verifier import VerificationResult, verify_share

__all__ = [
    "AdapterContext",
    "AdapterSpec",
    "PoolContext",
    "Share",
    "VerificationResult",
    "apply_adapter",
    "build_share",
    "correction",
    "derive_adapter",
    "verify_share",
]
