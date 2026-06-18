from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class UsefulShareCandidate:
    a_matrix: np.ndarray
    b_t: np.ndarray
    layer_id: str
    shape: str
    source: str
    native_pow_signal: bool
    row_indices: tuple[int, ...] = (0, 8)
    col_indices: tuple[int, ...] = tuple(
        value for group in range(32) for value in (8 * group, 8 * group + 1)
    )
    native_tile_row: int = 0
    native_tile_col: int = 0
    native_target_words: tuple[int, ...] = ()
    native_sequence: int | None = None
    native_handle: int | None = None
    a_min: int | None = None
    a_max: int | None = None
    b_min: int | None = None
    b_max: int | None = None
    native_data_hash: bytes | None = None
    native_data_meets_target: bool | None = None
    expected_hash_a: bytes | None = None
    expected_hash_b: bytes | None = None
    a_leaf_cvs: bytes | None = None
    b_leaf_cvs: bytes | None = None
    a_audit_slice: np.ndarray | None = None
    proof_m: int | None = None
    proof_n: int | None = None
    proof_k: int | None = None
    moe_routing_data: np.ndarray | None = None
    moe_routing_end_offsets: tuple[int, ...] | None = None
    moe_expert_index: int | None = None
    moe_num_experts: int | None = None
    moe_top_k: int | None = None
    moe_inner_row_indices: tuple[int, ...] | None = None
    moe_inner_col_indices: tuple[int, ...] | None = None
    moe_register_pairs: tuple[tuple[int, int], ...] | None = None
    moe_a_leaf_cvs: bytes | None = None
    moe_a_total_rows: int | None = None
    moe_expected_hash_a: bytes | None = None
    moe_b_leaf_cvs: bytes | None = None
    moe_b_total_rows: int | None = None
    moe_expected_hash_b: bytes | None = None
    moe_expected_routing_hash: bytes | None = None
