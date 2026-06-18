"""Consensus helpers for Akoya useful vLLM shares."""

from .adapter import AdapterContext, AdapterSpec, apply_adapter, correction, derive_adapter
from .rules import (
    IncompleteBlockHeader,
    MiningConfiguration,
    MoEConfiguration,
    commitment_hash,
    compute_jackpot,
    compute_jackpot_hash,
    compute_noise_for_indices,
    config_from_indices,
    default_header,
    hash_meets_target,
    job_key,
    moe_commitment_hash,
    moe_hash_activations,
    moe_router_hash,
    moe_routing_offsets_hash,
)
from .share import PoolContext, Share, build_share
from .verifier import VerificationResult, verify_share

__all__ = [
    "AdapterContext",
    "AdapterSpec",
    "IncompleteBlockHeader",
    "MiningConfiguration",
    "MoEConfiguration",
    "PoolContext",
    "Share",
    "VerificationResult",
    "apply_adapter",
    "build_share",
    "commitment_hash",
    "compute_jackpot",
    "compute_jackpot_hash",
    "compute_noise_for_indices",
    "config_from_indices",
    "correction",
    "default_header",
    "derive_adapter",
    "hash_meets_target",
    "job_key",
    "moe_commitment_hash",
    "moe_hash_activations",
    "moe_router_hash",
    "moe_routing_offsets_hash",
    "verify_share",
]
