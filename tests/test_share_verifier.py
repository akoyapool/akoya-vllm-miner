from __future__ import annotations

from dataclasses import replace

import numpy as np

from akoya_vllm_miner.consensus.merkle import AuditPath
from akoya_vllm_miner.consensus.share import build_share
from akoya_vllm_miner.consensus.verifier import verify_share


MODEL_ID = "toy/int7"
LAYER_ID = "layers.0.mlp.down_proj"


def test_valid_share_verifies(int7_matrix, pool):
    a = int7_matrix(16, 1024, 21)
    b = int7_matrix(1024, 16, 22)
    ctx = pool(1)

    share = build_share(
        a_matrix=a,
        b_model=b,
        pool_context=ctx,
        model_id=MODEL_ID,
        layer_id=LAYER_ID,
        sigma=9,
    )

    result = verify_share(share, pool_context=ctx, b_model=b)

    assert 0 not in share.row_indices
    assert share.a_audit_opening.row_indices == (0,)
    assert result.ok, result.reason


def test_a_audit_row_change_rejects(int7_matrix, pool):
    a = int7_matrix(16, 1024, 21)
    b = int7_matrix(1024, 16, 22)
    ctx = pool(1)
    share = build_share(
        a_matrix=a,
        b_model=b,
        pool_context=ctx,
        model_id=MODEL_ID,
        layer_id=LAYER_ID,
        sigma=9,
    )
    corrupted = replace(
        share,
        a_audit_opening=replace(share.a_audit_opening, row_indices=(1,)),
    )

    result = verify_share(corrupted, pool_context=ctx, b_model=b)

    assert not result.ok
    assert "leaf" in result.reason or "A challenge" in result.reason


def test_same_share_rejects_on_different_pool_context(int7_matrix, pool):
    a = int7_matrix(16, 1024, 23)
    b = int7_matrix(1024, 16, 24)
    pool_a = pool(2, "akoya-a")
    pool_b = pool(3, "akoya-b")
    share = build_share(
        a_matrix=a,
        b_model=b,
        pool_context=pool_a,
        model_id=MODEL_ID,
        layer_id=LAYER_ID,
        sigma=10,
    )

    result = verify_share(share, pool_context=pool_b, b_model=b)

    assert not result.ok
    assert "pool_seed" in result.reason


def test_raw_model_b_share_is_rejected_by_opt_in_model_verification(int7_matrix, pool):
    a = int7_matrix(16, 1024, 25)
    b = int7_matrix(1024, 16, 26)
    ctx = pool(4)
    share = build_share(
        a_matrix=a,
        b_model=b,
        pool_context=ctx,
        model_id=MODEL_ID,
        layer_id=LAYER_ID,
        sigma=11,
        apply_pool_adapter=False,
    )

    base_result = verify_share(share, pool_context=ctx, b_model=b)
    result = verify_share(share, pool_context=ctx, b_model=b, verify_model_b=True)

    assert base_result.ok, base_result.reason
    assert not result.ok
    assert "B leaf" in result.reason


def test_bseed_change_rejects_base_share(int7_matrix, pool):
    a = int7_matrix(16, 1024, 27)
    b = int7_matrix(1024, 16, 28)
    ctx = pool(5)
    share = build_share(
        a_matrix=a,
        b_model=b,
        pool_context=ctx,
        model_id=MODEL_ID,
        layer_id=LAYER_ID,
        sigma=12,
    )

    mutated = replace(share, b_seed=bytes([share.b_seed[0] ^ 1]) + share.b_seed[1:])
    result = verify_share(mutated, pool_context=ctx, b_model=b)

    assert not result.ok
    assert "pool_seed" in result.reason


def test_audited_b_leaf_change_rejects(int7_matrix, pool):
    a = int7_matrix(16, 1024, 29)
    b = int7_matrix(1024, 16, 30)
    ctx = pool(6)
    share = build_share(
        a_matrix=a,
        b_model=b,
        pool_context=ctx,
        model_id=MODEL_ID,
        layer_id=LAYER_ID,
        sigma=14,
    )
    first = share.bt_audits[0]
    corrupted_leaf = bytes([first.leaf_data[0] ^ 1]) + first.leaf_data[1:]
    corrupted_path = AuditPath(
        leaf_index=first.leaf_index,
        leaf_data=corrupted_leaf,
        siblings=first.siblings,
        total_leaves=first.total_leaves,
    )
    corrupted = replace(share, bt_audits=(corrupted_path,) + share.bt_audits[1:])

    result = verify_share(corrupted, pool_context=ctx, b_model=b)

    assert not result.ok
    assert "B audit" in result.reason


def test_jackpot_hash_change_rejects(int7_matrix, pool):
    a = int7_matrix(16, 1024, 31)
    b = int7_matrix(1024, 16, 32)
    ctx = pool(7)
    share = build_share(
        a_matrix=a,
        b_model=b,
        pool_context=ctx,
        model_id=MODEL_ID,
        layer_id=LAYER_ID,
        sigma=15,
    )
    mutated = replace(share, hash_jackpot=bytes([share.hash_jackpot[0] ^ 1]) + share.hash_jackpot[1:])

    result = verify_share(mutated, pool_context=ctx, b_model=b)

    assert not result.ok
    assert "jackpot hash" in result.reason
