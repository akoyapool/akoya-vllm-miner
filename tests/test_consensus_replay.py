from __future__ import annotations

from akoya_vllm_miner.consensus import default_header
from akoya_vllm_miner.consensus.share import build_share

MODEL_ID = "toy/int7"
LAYER_ID = "layers.0.self_attn.o_proj"


def test_header_and_config_serialization_sizes(int7_matrix, pool):
    a = int7_matrix(16, 1024, 41)
    b = int7_matrix(1024, 16, 42)
    share = build_share(
        a_matrix=a,
        b_model=b,
        pool_context=pool(8),
        model_id=MODEL_ID,
        layer_id=LAYER_ID,
        sigma=20,
    )

    assert len(default_header().to_bytes()) == 76
    assert len(share.config.to_bytes()) == 52


def test_pool_adapter_changes_hashb_noise_and_jackpot(int7_matrix, pool):
    a = int7_matrix(16, 1024, 43)
    b = int7_matrix(1024, 16, 44)
    common = dict(
        a_matrix=a,
        b_model=b,
        model_id=MODEL_ID,
        layer_id=LAYER_ID,
        sigma=21,
    )

    share_a = build_share(pool_context=pool(9, "akoya-a"), **common)
    share_b = build_share(pool_context=pool(10, "akoya-b"), **common)

    assert share_a.hash_b != share_b.hash_b
    assert share_a.b_noise_seed != share_b.b_noise_seed
    assert share_a.a_noise_seed != share_b.a_noise_seed
    assert share_a.hash_jackpot != share_b.hash_jackpot
