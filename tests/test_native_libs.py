from __future__ import annotations

import ctypes
from pathlib import Path

from akoya_vllm_miner.native.libs import (
    GpuInfo,
    PearlCapiMoeUsefulOpDesc,
    PearlCapiMoeUsefulOpLaunch,
    PearlCapiMoeUsefulOpSignal,
    PearlCapiNoisyGemmParams,
    PearlCapiUsefulOpDesc,
    PearlCapiUsefulOpJobState,
    PearlCapiUsefulOpLaunch,
    PearlCapiUsefulOpMemoryStats,
    PearlCapiUsefulOpSignal,
    configure_gemm_capi,
    has_symbol,
    profile_for_sm,
)
from akoya_vllm_miner.native.tensor_hash import (
    TENSOR_HASH_LEAVES,
    TENSOR_HASH_STAGES,
    TENSOR_HASH_THREADS,
)


def test_profile_selection_for_known_sms():
    assert profile_for_sm(GpuInfo("AKOYA-GPU-SM80", 8, 0)) == ["ampere", "portable"]
    assert profile_for_sm(GpuInfo("AKOYA-GPU-SM86", 8, 6)) == ["ampere", "portable"]
    assert profile_for_sm(GpuInfo("AKOYA-GPU-SM89", 8, 9)) == ["ada", "portable"]
    assert profile_for_sm(GpuInfo("AKOYA-GPU-SM90", 9, 0)) == ["h100"]
    assert profile_for_sm(GpuInfo("AKOYA-GPU-SM100", 10, 0)) == ["b200"]
    assert profile_for_sm(GpuInfo("AKOYA-GPU-SM120", 12, 0)) == ["blackwell"]


def test_noisy_gemm_params_layout_includes_useful_c_buffer():
    field_names = [name for name, _ in PearlCapiNoisyGemmParams._fields_]
    assert field_names[0:9] == ["m", "n", "k", "r", "bM", "bN", "bK", "cM", "cN"]
    assert "C" in field_names
    assert field_names[field_names.index("workspace") + 1 :] == [
        "a_hash_m",
        "th_num_blocks",
        "th_threads",
        "th_stages",
        "th_leaves",
        "device_id",
        "Key",
        "AHash",
        "BHash",
        "Roots",
        "ALeafCvs",
        "CommitA",
        "CommitB",
        "UsefulBCache",
        "BLeafCvs",
    ]


def test_useful_op_ctypes_layout_matches_native_header():
    assert [name for name, _ in PearlCapiUsefulOpDesc._fields_] == [
        "struct_size",
        "m",
        "n",
        "k",
        "r",
        "bM",
        "bN",
        "bK",
        "cM",
        "cN",
        "device_id",
        "cache_mode",
        "cache_max_bytes",
        "signal_ring_size",
        "th_threads",
        "th_stages",
        "th_leaves",
        "flags",
    ]
    assert [name for name, _ in PearlCapiUsefulOpJobState._fields_] == [
        "struct_size",
        "job_key",
        "target_words",
        "pool_seed",
        "config_bytes",
        "config_size",
        "audit_k",
        "challenge_A",
        "challenge_rows",
        "flags",
    ]
    assert [name for name, _ in PearlCapiUsefulOpLaunch._fields_] == [
        "struct_size",
        "sequence",
        "A",
        "B",
        "A_scales",
        "B_scales",
        "C",
        "a_hash_m",
        "output_m",
        "output_row_offset",
        "output_dtype",
        "active_m",
        "active_n",
        "active_k",
        "flags",
    ]
    assert [name for name, _ in PearlCapiUsefulOpSignal._fields_] == [
        "struct_size",
        "sequence",
        "status",
        "tile_row",
        "tile_col",
        "snapshot_slot",
        "a_hash_m",
        "payable_m",
        "active_m",
        "host_signal_header_size",
        "target_words",
        "job_key",
        "hash_a",
        "hash_b",
        "claimed_hash",
        "host_signal_header",
    ]
    assert [name for name, _ in PearlCapiUsefulOpMemoryStats._fields_] == [
        "struct_size",
        "m",
        "n",
        "k",
        "r",
        "cache_mode",
        "signal_ring_size",
        "job_state_bytes",
        "signal_device_bytes",
        "signal_host_bytes",
        "noise_factor_bytes",
        "noised_matrix_bytes",
        "hash_bytes",
        "leaf_cv_bytes",
        "roots_bytes",
        "accumulator_bytes",
        "workspace_bytes",
        "b_cache_bytes",
        "explicit_device_bytes",
        "total_device_bytes",
        "total_host_bytes",
        "completed_launches",
        "hit_signals",
        "no_hit_signals",
        "overwritten_signals",
    ]

    assert ctypes.sizeof(PearlCapiUsefulOpDesc) == 80
    assert ctypes.sizeof(PearlCapiUsefulOpJobState) == 64
    assert ctypes.sizeof(PearlCapiUsefulOpLaunch) == 88
    assert ctypes.sizeof(PearlCapiUsefulOpSignal) == 976
    assert ctypes.sizeof(PearlCapiUsefulOpMemoryStats) == 176


def test_moe_useful_op_ctypes_layout_matches_native_header():
    assert [name for name, _ in PearlCapiMoeUsefulOpDesc._fields_] == [
        "struct_size",
        "max_m",
        "n_per_expert",
        "k",
        "r",
        "num_experts",
        "top_k",
        "bM",
        "bN",
        "bK",
        "cM",
        "cN",
        "device_id",
        "signal_ring_size",
        "th_threads",
        "th_stages",
        "th_leaves",
        "flags",
    ]
    assert [name for name, _ in PearlCapiMoeUsefulOpLaunch._fields_] == [
        "struct_size",
        "sequence",
        "A",
        "topk_ids",
        "challenge_A",
        "B",
        "A_scales",
        "B_scales",
        "C",
        "active_m",
        "output_m",
        "output_n",
        "output_row_offset",
        "output_dtype",
        "topk_id_dtype",
        "flags",
    ]
    assert [name for name, _ in PearlCapiMoeUsefulOpSignal._fields_] == [
        "struct_size",
        "sequence",
        "launch_sequence",
        "status",
        "expert_index",
        "tile_row",
        "tile_col",
        "active_m",
        "snapshot_slot",
        "host_signal_header_size",
        "num_experts",
        "top_k",
        "n_per_expert",
        "routing_total",
        "target_words",
        "hash_a",
        "hash_b",
        "routing_hash",
        "claimed_hash",
        "host_signal_header",
    ]

    assert ctypes.sizeof(PearlCapiMoeUsefulOpDesc) == 72
    assert ctypes.sizeof(PearlCapiMoeUsefulOpLaunch) == 104
    assert ctypes.sizeof(PearlCapiMoeUsefulOpSignal) == 1000


def test_has_symbol_uses_cdll_attribute_lookup():
    class FakeLib:
        pearl_capi_noisy_gemm_useful = object()

    assert has_symbol(FakeLib(), "pearl_capi_noisy_gemm_useful")
    assert not has_symbol(FakeLib(), "pearl_capi_missing")


def test_tensor_hash_constants_match_akoya_miner_capi_defaults():
    assert TENSOR_HASH_THREADS == 128
    assert TENSOR_HASH_STAGES == 2
    assert TENSOR_HASH_LEAVES == 512


def test_configure_gemm_capi_binds_native_hash_symbols():
    class FakeFn:
        pass

    class FakeLib:
        pearl_capi_abi_version = FakeFn()
        pearl_capi_build_profile = FakeFn()
        pearl_capi_supports_sm = FakeFn()
        pearl_capi_get_host_signal_sync_size = FakeFn()
        pearl_capi_get_host_signal_header_size = FakeFn()
        pearl_capi_noisy_gemm_useful = FakeFn()
        pearl_capi_tensor_hash = FakeFn()
        pearl_capi_tensor_hash_leaf_cvs = FakeFn()
        pearl_capi_commitment_hash_from_merkle_roots = FakeFn()
        pearl_capi_commitment_hash_from_merkle_roots_moe = FakeFn()
        pearl_capi_useful_op_create = FakeFn()
        pearl_capi_useful_op_update_job = FakeFn()
        pearl_capi_useful_op_launch = FakeFn()
        pearl_capi_useful_op_poll = FakeFn()
        pearl_capi_useful_op_memory_stats = FakeFn()
        pearl_capi_useful_op_destroy = FakeFn()
        pearl_capi_moe_useful_op_create = FakeFn()
        pearl_capi_moe_useful_op_update_job = FakeFn()
        pearl_capi_moe_useful_op_launch = FakeFn()
        pearl_capi_moe_useful_op_poll = FakeFn()
        pearl_capi_moe_useful_op_copy_snapshot = FakeFn()
        pearl_capi_moe_useful_op_copy_a_leaf_cvs = FakeFn()
        pearl_capi_moe_useful_op_copy_b_leaf_cvs = FakeFn()
        pearl_capi_moe_useful_op_copy_b_leaf_cvs_snapshot = FakeFn()
        pearl_capi_moe_useful_op_memory_stats = FakeFn()
        pearl_capi_moe_useful_op_destroy = FakeFn()

    lib = configure_gemm_capi(FakeLib())

    assert len(lib.pearl_capi_tensor_hash.argtypes) == 11
    assert len(lib.pearl_capi_tensor_hash_leaf_cvs.argtypes) == 12
    assert len(lib.pearl_capi_commitment_hash_from_merkle_roots.argtypes) == 7
    assert len(lib.pearl_capi_useful_op_create.argtypes) == 3
    assert len(lib.pearl_capi_useful_op_update_job.argtypes) == 3
    assert len(lib.pearl_capi_useful_op_launch.argtypes) == 3
    assert len(lib.pearl_capi_useful_op_poll.argtypes) == 4
    assert len(lib.pearl_capi_useful_op_memory_stats.argtypes) == 2
    assert len(lib.pearl_capi_useful_op_destroy.argtypes) == 2
    assert len(lib.pearl_capi_moe_useful_op_create.argtypes) == 3
    assert len(lib.pearl_capi_moe_useful_op_update_job.argtypes) == 3
    assert len(lib.pearl_capi_moe_useful_op_launch.argtypes) == 3
    assert len(lib.pearl_capi_moe_useful_op_poll.argtypes) == 4
    assert len(lib.pearl_capi_moe_useful_op_copy_snapshot.argtypes) == 8
    assert len(lib.pearl_capi_moe_useful_op_copy_a_leaf_cvs.argtypes) == 4
    assert len(lib.pearl_capi_moe_useful_op_copy_b_leaf_cvs.argtypes) == 3
    assert len(lib.pearl_capi_moe_useful_op_copy_b_leaf_cvs_snapshot.argtypes) == 4
    assert len(lib.pearl_capi_moe_useful_op_destroy.argtypes) == 2
