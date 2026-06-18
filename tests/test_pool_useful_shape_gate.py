from __future__ import annotations

from akoya_vllm_miner.pool.wire_share import (
    check_useful_share_config_shape,
    check_useful_share_shape,
    choose_useful_tile_indices,
)


def test_pool_shape_gate_accepts_tinyllama_o_projection_shape():
    result = check_useful_share_shape(a_rows_with_challenge=1025, n=2560, k=2048)

    assert result.ok is True
    assert result.proof_m == 1025
    assert result.proof_n == 2560


def test_pool_shape_gate_accepts_tinyllama_mlp_projection_shape():
    result = check_useful_share_shape(a_rows_with_challenge=1025, n=11264, k=2048)

    assert result.ok is True
    assert result.proof_m == 1025
    assert result.proof_n == 11264


def test_pool_shape_gate_accepts_n_2048_under_section_4_8():
    result = check_useful_share_shape(a_rows_with_challenge=1025, n=2048, k=2048)

    assert result.ok is True
    assert result.proof_n == 2048


def test_pool_shape_gate_rejects_k_layout_seen_as_a_dims_in_probe():
    result = check_useful_share_shape(a_rows_with_challenge=1025, n=2560, k=5632)

    assert result.ok is False
    assert result.reason == "a_dims"


def test_section_4_8_shape_gate_accepts_tiny_small_tile():
    result = check_useful_share_config_shape(
        a_rows_with_challenge=2,
        n=16,
        k=2048,
        r=64,
        row_count=2,
        col_count=16,
    )

    assert result.ok is True
    assert result.proof_m == 2
    assert result.proof_n == 16


def test_section_4_8_shape_gate_rejects_entropy_below_32():
    result = check_useful_share_config_shape(
        a_rows_with_challenge=16,
        n=16,
        k=2048,
        r=64,
        row_count=1,
        col_count=16,
    )

    assert result.ok is False
    assert result.reason == "config_tile_entropy"


def test_choose_useful_tile_indices_matches_current_native_nvidia_pattern():
    rows, cols = choose_useful_tile_indices(a_rows_with_challenge=27, n=2560, k=2048)

    assert rows == (0, 8)
    assert cols == tuple(value for group in range(32) for value in (8 * group, 8 * group + 1))
