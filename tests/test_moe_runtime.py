from __future__ import annotations

import importlib.util
import ctypes
import os
import inspect
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

if importlib.util.find_spec("torch") is None:
    pytest.skip("PyTorch is not installed in this environment", allow_module_level=True)
if importlib.util.find_spec("triton") is None:
    pytest.skip("Triton is not installed in this environment", allow_module_level=True)

import torch

from akoya_vllm_miner.consensus.challenge import generate_a_challenge_rows
from akoya_vllm_miner.native.host_signal import extract_triggered_tile
from akoya_vllm_miner.pool.wire_share import (
    build_moe_useful_wire_share,
    build_moe_useful_wire_share_from_b_leaf_cvs,
    prime_leaf_cv_merkle_cache,
)
from akoya_vllm_miner.runtime.worker_runtime import WorkerJobSnapshot
from akoya_vllm_miner.vllm.pearl_gemm import HostSignalHeaderPinnedPool, get_host_signal_sync_size
from vllm_miner.gemm_operators import generate_noise_factors
from vllm_miner import moe_graph_ops
from vllm_miner import moe_gemm_operators
from vllm_miner import pearl_moe_experts
from akoya_vllm_miner.vllm.moe.experts import _map_topk_ids_to_local
from vllm_miner.moe_graph_ops import akoya_useful_moe_gemm1
from vllm_miner.moe_gemm_operators import (
    launch_native_moe_useful_fused_gemm1,
    pearl_moe_expert_gemm,
    permute_a_side_to_expert_order,
    prepare_moe_noising,
    prepend_challenge_rows_for_moe,
)


def _job() -> WorkerJobSnapshot:
    return WorkerJobSnapshot(
        job_id=b"\x11" * 16,
        sigma=b"\x22" * 76,
        target_nbits=0x207FFFFF,
        network_target_nbits=0x207FFFFF,
        block_height=1,
        pool_seed=b"\x33" * 32,
        audit_k=1,
        adapter_seed=b"\x44" * 32,
        adapter_version=1,
        adapter_q=8,
        pool_id=b"\x55" * 32,
    )


def _clear_moe_native_state() -> None:
    with moe_gemm_operators._MOE_NATIVE_OPS_LOCK:
        ops = list(moe_gemm_operators._MOE_NATIVE_OPS.values())
        moe_gemm_operators._MOE_NATIVE_OPS.clear()
    with moe_gemm_operators._MOE_PENDING_LOCK:
        moe_gemm_operators._MOE_PENDING_BY_LAUNCH.clear()
    for op in ops:
        destroy = getattr(op, "destroy", None)
        if callable(destroy):
            destroy()


@pytest.fixture(autouse=True)
def _isolate_moe_native_state():
    _clear_moe_native_state()
    yield
    _clear_moe_native_state()


def test_moe_useful_op_registry_stats_aggregates_native_memory():
    class _FakeMoeOp:
        max_m = 384
        n_per_expert = 1024
        k = 4096
        r = 64
        num_experts = 16
        top_k = 2

        def __init__(self, launches: int, hits: int) -> None:
            self.launches = launches
            self.hits = hits

        def memory_stats(self):
            return {
                "total_device_bytes": 38_000_000,
                "explicit_device_bytes": 15_000_000,
                "workspace_bytes": 23_000_000,
                "job_state_bytes": 256,
                "signal_device_bytes": 1024,
                "signal_host_bytes": 0,
                "noise_factor_bytes": 3_000_000,
                "noised_matrix_bytes": 4_000_000,
                "hash_bytes": 224,
                "leaf_cv_bytes": 0,
                "roots_bytes": 1_000_000,
                "accumulator_bytes": 7_000_000,
                "b_cache_bytes": 0,
                "completed_launches": self.launches,
                "hit_signals": self.hits,
                "no_hit_signals": self.launches - self.hits,
                "overwritten_signals": 1,
            }

    with moe_gemm_operators._MOE_NATIVE_OPS_LOCK:
        previous = dict(moe_gemm_operators._MOE_NATIVE_OPS)
        moe_gemm_operators._MOE_NATIVE_OPS.clear()
        moe_gemm_operators._MOE_NATIVE_OPS[("a",)] = _FakeMoeOp(10, 2)
        moe_gemm_operators._MOE_NATIVE_OPS[("b",)] = _FakeMoeOp(5, 1)
    try:
        with moe_gemm_operators._MOE_B_PADDING_CACHE_LOCK:
            previous_b_padding = dict(moe_gemm_operators._MOE_B_PADDING_CACHE)
            moe_gemm_operators._MOE_B_PADDING_CACHE.clear()
            moe_gemm_operators._MOE_B_PADDING_CACHE[("pad",)] = (
                torch.zeros((4, 16), dtype=torch.int8),
                torch.zeros((4, 1), dtype=torch.float32),
            )
        stats = moe_gemm_operators.get_moe_useful_op_registry_stats()
    finally:
        with moe_gemm_operators._MOE_NATIVE_OPS_LOCK:
            moe_gemm_operators._MOE_NATIVE_OPS.clear()
            moe_gemm_operators._MOE_NATIVE_OPS.update(previous)
        with moe_gemm_operators._MOE_B_PADDING_CACHE_LOCK:
            moe_gemm_operators._MOE_B_PADDING_CACHE.clear()
            moe_gemm_operators._MOE_B_PADDING_CACHE.update(previous_b_padding)

    assert stats["slot_count"] == 2
    assert stats["shape_count"] == 1
    assert stats["native_reported_device_bytes"] == 76_000_000
    assert stats["estimated_explicit_device_bytes"] == 30_000_000
    assert stats["completed_launches"] == 15
    assert stats["hit_signals"] == 3
    assert stats["no_hit_signals"] == 12
    assert stats["overwritten_signals"] == 2
    assert stats["b_padding_cache_entries"] == 1
    assert stats["b_padding_cache_bytes"] == 80

    shape = stats["shapes"]["moe:384x1024x4096r64e16top2"]
    assert shape["count"] == 2
    assert shape["native_reported_device_bytes"] == 76_000_000
    assert shape["workspace_bytes"] == 46_000_000
    assert shape["accumulator_bytes"] == 14_000_000
    assert shape["noise_factor_bytes"] == 6_000_000
    assert shape["completed_launches"] == 15


def test_moe_global_expert_ids_map_to_local_ids_for_expert_parallel():
    topk_ids = torch.tensor([[64, 65, 127, 0]], dtype=torch.int64)
    expert_map = torch.full((128,), -1, dtype=torch.int64)
    expert_map[64:128] = torch.arange(64, dtype=torch.int64)

    mapped = _map_topk_ids_to_local(topk_ids, expert_map)

    assert mapped.tolist() == [[0, 1, 63, 0]]


def test_moe_w2_smooth_scale_is_selected_per_routed_expert():
    experts = object.__new__(pearl_moe_experts.PearlMoEExperts)
    experts._layer = SimpleNamespace(
        w2_smooth_quant_scale=torch.tensor(
            [
                [1.0, 1.5, 2.0],
                [3.0, 3.5, 4.0],
                [5.0, 5.5, 6.0],
            ],
            dtype=torch.bfloat16,
        )
    )
    topk_ids = torch.tensor([[2, 0], [1, 2]], dtype=torch.int64)

    smooth = experts._w2_smooth_per_token(topk_ids)

    assert smooth is not None
    assert smooth.tolist() == [
        [5.0, 5.5, 6.0],
        [1.0, 1.5, 2.0],
        [3.0, 3.5, 4.0],
        [5.0, 5.5, 6.0],
    ]


def test_moe_w2_path_uses_smooth_quantizer_not_premultiply():
    source = inspect.getsource(pearl_moe_experts.PearlMoEExperts.apply)

    assert "quant_7bit_smooth(" in source
    assert "intermediate * smooth_per_token" not in source


def test_moe_graph_call_does_not_materialize_contiguous_temporaries():
    source = inspect.getsource(pearl_moe_experts.PearlMoEExperts.apply)
    call_start = source.index("akoya_useful_moe_gemm1(")
    call_end = source.index("native_fused_gemm1 = True", call_start)
    call_source = source[call_start:call_end]

    assert ".contiguous()" not in call_source


def test_moe_native_registry_reuses_larger_capacity_arena(monkeypatch):
    class _FakeMoeOp:
        device = torch.device("cuda:0")
        max_m = 2176
        n_per_expert = 1024
        k = 4096
        r = 64
        num_experts = 16
        top_k = 2
        stream_key = 1234

    monkeypatch.setenv("AKOYA_VLLM_MOE_REUSE_COVERING_OP", "1")
    with moe_gemm_operators._MOE_NATIVE_OPS_LOCK:
        previous = dict(moe_gemm_operators._MOE_NATIVE_OPS)
        moe_gemm_operators._MOE_NATIVE_OPS.clear()
        larger = _FakeMoeOp()
        moe_gemm_operators._MOE_NATIVE_OPS[
            moe_gemm_operators._native_op_key(
                device=larger.device,
                stream_key=larger.stream_key,
                max_m=larger.max_m,
                n_per_expert=larger.n_per_expert,
                k=larger.k,
                r=larger.r,
                num_experts=larger.num_experts,
                top_k=larger.top_k,
            )
        ] = larger
    monkeypatch.setattr(moe_gemm_operators, "_is_cuda_graph_capturing", lambda: True)
    try:
        reused = moe_gemm_operators._get_native_moe_op(
            device=torch.device("cuda:0"),
            stream_key=larger.stream_key,
            max_m=256,
            n_per_expert=1024,
            k=4096,
            r=64,
            num_experts=16,
            top_k=2,
        )
    finally:
        with moe_gemm_operators._MOE_NATIVE_OPS_LOCK:
            moe_gemm_operators._MOE_NATIVE_OPS.clear()
            moe_gemm_operators._MOE_NATIVE_OPS.update(previous)

    assert reused is larger


def test_moe_graph_capacity_buckets_nearby_capture_shapes(monkeypatch):
    monkeypatch.delenv("AKOYA_VLLM_MOE_GRAPH_ARENA_M", raising=False)

    assert moe_gemm_operators._moe_graph_capacity_m(128) == 128
    assert moe_gemm_operators._moe_graph_capacity_m(129) == 256
    assert moe_gemm_operators._moe_graph_capacity_m(257) == 512
    assert moe_gemm_operators._moe_graph_capacity_m(1025) == 2048
    assert moe_gemm_operators._moe_graph_capacity_m(2300) == 2560


def test_moe_graph_capacity_env_requires_covering_arena(monkeypatch):
    monkeypatch.setenv("AKOYA_VLLM_MOE_GRAPH_ARENA_M", "512")

    assert moe_gemm_operators._moe_graph_capacity_m(256) == 512
    with pytest.raises(ValueError, match="smaller than active"):
        moe_gemm_operators._moe_graph_capacity_m(1024)


def test_moe_snapshot_ring_defaults_to_reference_burst_size(monkeypatch):
    monkeypatch.delenv("AKOYA_VLLM_MOE_SNAPSHOT_RING_SIZE", raising=False)
    monkeypatch.delenv("AKOYA_VLLM_MOE_SNAPSHOT_RING_DEFAULT", raising=False)

    assert moe_gemm_operators._moe_snapshot_ring_size(4096) == 128
    assert moe_gemm_operators._moe_snapshot_ring_size(32) == 32


def test_moe_snapshot_ring_honors_explicit_override(monkeypatch):
    monkeypatch.setenv("AKOYA_VLLM_MOE_SNAPSHOT_RING_SIZE", "8")

    assert moe_gemm_operators._moe_snapshot_ring_size(4096) == 8

    monkeypatch.setenv("AKOYA_VLLM_MOE_SNAPSHOT_RING_SIZE", "4096")
    assert moe_gemm_operators._moe_snapshot_ring_size(128) == 128


def test_moe_pending_metadata_routes_by_launch_sequence(monkeypatch):
    monkeypatch.setenv("AKOYA_VLLM_MOE_PENDING_LAUNCHES", "8")
    with moe_gemm_operators._MOE_PENDING_LOCK:
        moe_gemm_operators._MOE_PENDING_BY_LAUNCH.clear()
    first = object()
    second = object()

    moe_gemm_operators._remember_moe_pending(123, 10, first)
    moe_gemm_operators._remember_moe_pending(123, 11, second)

    pending, launch_sequence = moe_gemm_operators._pending_for_moe_signal(
        123,
        SimpleNamespace(launch_sequence=11),
    )

    assert pending is second
    assert launch_sequence == 11


def test_moe_pending_metadata_is_bounded(monkeypatch):
    monkeypatch.setenv("AKOYA_VLLM_MOE_PENDING_LAUNCHES", "64")
    with moe_gemm_operators._MOE_PENDING_LOCK:
        moe_gemm_operators._MOE_PENDING_BY_LAUNCH.clear()

    for launch_sequence in range(96):
        moe_gemm_operators._remember_moe_pending(
            999,
            launch_sequence + 1,
            object(),
        )

    with moe_gemm_operators._MOE_PENDING_LOCK:
        keys = list(moe_gemm_operators._MOE_PENDING_BY_LAUNCH)

    assert len(keys) == 64
    assert (999, 1) not in keys
    assert (999, 96) in keys


def test_moe_graph_pending_job_refresh_tracks_native_job(monkeypatch):
    old_job = _job()
    new_job = WorkerJobSnapshot(
        job_id=b"\xaa" * 16,
        sigma=b"\xbb" * 76,
        target_nbits=0x207FFFFF,
        network_target_nbits=0x207FFFFF,
        block_height=2,
        pool_seed=b"\xcc" * 32,
        audit_k=1,
        adapter_seed=b"\xdd" * 32,
        adapter_version=1,
        adapter_q=8,
        pool_id=b"\xee" * 32,
    )

    class _FakeMoeOp:
        handle_key = 12345
        max_m = 256
        n_per_expert = 1536
        k = 2048
        r = 64
        num_experts = 128
        top_k = 8

        def __init__(self):
            self.updated_job_key = None

        def update_job(self, *, job_key, **_kwargs):
            self.updated_job_key = bytes(job_key)

    fake_op = _FakeMoeOp()
    pending = moe_gemm_operators._MoeNativePending(
        runtime=SimpleNamespace(),
        job=old_job,
        A_q=torch.zeros((128, 2048), dtype=torch.int8),
        B_stacked=torch.zeros((128 * 1536, 2048), dtype=torch.int8),
        topk_ids=torch.zeros((128, 8), dtype=torch.int32),
        num_experts=128,
        n_per_expert=1536,
        actual_n_per_expert=1536,
        top_k=8,
        challenge_rows=1,
        active_m=256,
        job_key=b"old-job-key",
        layer_id="model.layers.0.mlp.experts",
        shape="MoE A=(256, 2048)",
    )

    with moe_gemm_operators._MOE_NATIVE_OPS_LOCK:
        moe_gemm_operators._MOE_NATIVE_OPS[("fake",)] = fake_op
    moe_gemm_operators._remember_moe_pending(fake_op.handle_key, 76, pending)

    moe_gemm_operators.refresh_native_moe_useful_jobs(new_job)

    assert fake_op.updated_job_key is not None
    assert pending.job is new_job
    assert pending.job_key == fake_op.updated_job_key


def test_moe_useful_op_update_job_sends_pool_seed_challenge_rows(monkeypatch):
    captured: dict[str, object] = {}

    class _FakeLib:
        def pearl_capi_moe_useful_op_create(self, _desc, out_handle, _stream):
            out_handle._obj.value = 0xABCDEF
            return 0

        def pearl_capi_moe_useful_op_update_job(self, _handle, state_ptr, _stream):
            state = state_ptr._obj
            captured["challenge_rows"] = int(state.challenge_rows)
            captured["challenge_A"] = int(state.challenge_A or 0)
            captured["audit_k"] = int(state.audit_k)
            return 0

    monkeypatch.setattr(
        moe_gemm_operators,
        "load_default_gemm_capi",
        lambda: (
            SimpleNamespace(has_moe_useful_op=True, path=Path("/tmp/libpearl_gemm_capi.so")),
            _FakeLib(),
        ),
    )
    monkeypatch.setattr(moe_gemm_operators, "_stream_ptr", lambda _device: ctypes.c_void_p())
    monkeypatch.setattr(moe_gemm_operators, "_device_id", lambda _device: 0)

    op = moe_gemm_operators._NativeMoeUsefulOp(
        max_m=128,
        n_per_expert=1536,
        k=2048,
        r=64,
        num_experts=128,
        top_k=8,
        device=torch.device("cpu"),
        stream_key=1,
    )
    pool_seed = b"\x7a" * 32
    op.update_job(
        job_key=b"\x11" * 32,
        target_words=(0, 0, 0, 0, 0, 0, 0, 1),
        pool_seed=pool_seed,
        config_bytes=b"\x01\x02",
        audit_k=1,
    )

    expected = generate_a_challenge_rows(pool_seed, 2048, rows=1)
    assert captured["challenge_rows"] == 1
    assert captured["audit_k"] == 1
    assert captured["challenge_A"]
    assert op._challenge_A_tensor is not None
    np.testing.assert_array_equal(op._challenge_A_tensor.cpu().numpy(), expected)


def test_moe_challenge_rows_are_committed_and_routed():
    useful_m = 127
    k = 2048
    num_experts = 4
    top_k = 2
    n_per_expert = 896
    a = torch.zeros((useful_m, k), dtype=torch.int8)
    a_scales = torch.ones((useful_m, 1), dtype=torch.float32)
    topk_ids = torch.tensor(
        [[row % num_experts, (row + 1) % num_experts] for row in range(useful_m)],
        dtype=torch.int32,
    )

    a_expanded, scales_expanded, topk_expanded, challenge_rows = prepend_challenge_rows_for_moe(
        A_q=a,
        A_scales=a_scales,
        topk_ids=topk_ids,
        pool_seed=b"\x33" * 32,
        audit_k=1,
        num_experts=num_experts,
    )
    b_stacked = torch.zeros((num_experts * n_per_expert, k), dtype=torch.int8)
    ctx = prepare_moe_noising(
        A_q=a_expanded,
        topk_ids=topk_expanded,
        B_stacked=b_stacked,
        num_experts=num_experts,
        job=_job(),
    )

    assert challenge_rows == 1
    assert a_expanded.shape == (128, 2048)
    assert scales_expanded.shape == (128, 1)
    assert topk_expanded.shape == (128, 2)
    assert ctx.config_bytes[20:22] == num_experts.to_bytes(2, "little")
    assert ctx.config_bytes[22:24] == top_k.to_bytes(2, "little")
    assert ctx.routing_layout.routing_offsets_host[-1] == a_expanded.shape[0] * top_k
    assert len(ctx.hash_a) == 32
    assert len(ctx.hash_b) == 32
    assert len(ctx.routing_hash) == 32
    assert ctx.commitment_hash_A.numel() == 32
    assert ctx.commitment_hash_B.numel() == 32


def test_moe_graph_capture_guard_detects_active_capture(monkeypatch):
    monkeypatch.setattr(pearl_moe_experts.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(pearl_moe_experts.torch.cuda, "is_current_stream_capturing", lambda: True)

    assert pearl_moe_experts._is_cuda_graph_capturing() is True


def test_moe_shape_gate_accepts_phi_tiny_moe_expert_dimensions(monkeypatch):
    # Phi tiny MoE experts are narrower than dense Pearl GEMMs. The MoE gate
    # must not require dense N >= 2048, but it should still honor the shared
    # release min-M policy.
    monkeypatch.delenv("AKOYA_VLLM_MIN_GEMM_N", raising=False)
    monkeypatch.delenv("AKOYA_VLLM_GEMM_N_ALIGNMENT", raising=False)

    assert pearl_moe_experts.pearl_config.should_use_noisy_gemm(18, 896, 4096) is False
    assert (
        pearl_moe_experts._moe_shape_gate_reason(
            _job(),
            num_tokens=1024,
            n_per_expert=896,
            k=4096,
        )
        == "enabled"
    )
    assert (
        pearl_moe_experts._moe_shape_gate_reason(
            _job(),
            num_tokens=1023,
            n_per_expert=896,
            k=4096,
        )
        == "shape_policy"
    )


def test_moe_shape_gate_rejects_partial_native_tile_rows():
    assert (
        pearl_moe_experts._moe_shape_gate_reason(
            _job(),
            num_tokens=1,
            n_per_expert=896,
            k=4096,
        )
        == "shape_policy"
    )


def test_moe_mining_gate_respects_layer_allowlist(monkeypatch):
    monkeypatch.delenv("AKOYA_VLLM_POOL_ENABLED", raising=False)
    monkeypatch.setenv("AKOYA_VLLM_MIN_GEMM_M", "127")
    monkeypatch.setenv("AKOYA_VLLM_LAYER_IDS", "model.layers.0.block_sparse_moe.experts")
    monkeypatch.delenv("AKOYA_VLLM_LAYER_PATTERNS", raising=False)
    runtime = SimpleNamespace(mining_enabled=lambda: True)

    assert (
        pearl_moe_experts._moe_mining_gate_reason(
            runtime,
            _job(),
            layer_name="model.layers.1.block_sparse_moe.experts",
            num_tokens=127,
            n_per_expert=896,
            k=4096,
        )
        == "layer_disabled"
    )
    assert (
        pearl_moe_experts._moe_mining_gate_reason(
            runtime,
            _job(),
            layer_name="model.layers.0.block_sparse_moe.experts",
            num_tokens=127,
            n_per_expert=896,
            k=4096,
        )
        == "enabled"
    )


def test_moe_mining_gate_skips_pre_ready_profile_work(monkeypatch):
    monkeypatch.setenv("AKOYA_VLLM_MIN_GEMM_M", "127")
    monkeypatch.delenv("AKOYA_VLLM_LAYER_IDS", raising=False)
    monkeypatch.delenv("AKOYA_VLLM_LAYER_PATTERNS", raising=False)
    monkeypatch.setattr(pearl_moe_experts, "_is_cuda_graph_capturing", lambda: False)
    runtime = SimpleNamespace(mining_enabled=lambda: False)

    assert (
        pearl_moe_experts._moe_mining_gate_reason(
            runtime,
            _job(),
            layer_name="model.layers.0.block_sparse_moe.experts",
            num_tokens=127,
            n_per_expert=896,
            k=4096,
        )
        == "mining_paused"
    )


def test_moe_mining_gate_allows_pre_ready_cuda_graph_capture(monkeypatch):
    monkeypatch.setenv("AKOYA_VLLM_MIN_GEMM_M", "127")
    monkeypatch.setenv("AKOYA_VLLM_MINE_DURING_COMPILE", "1")
    monkeypatch.delenv("AKOYA_VLLM_LAYER_IDS", raising=False)
    monkeypatch.delenv("AKOYA_VLLM_LAYER_PATTERNS", raising=False)
    monkeypatch.setattr(pearl_moe_experts, "_is_cuda_graph_capturing", lambda: True)
    runtime = SimpleNamespace(mining_enabled=lambda: False)

    assert (
        pearl_moe_experts._moe_mining_gate_reason(
            runtime,
            _job(),
            layer_name="model.layers.0.block_sparse_moe.experts",
            num_tokens=127,
            n_per_expert=896,
            k=4096,
        )
        == "enabled"
    )


def test_moe_mining_gate_allows_pre_ready_torch_compile(monkeypatch):
    monkeypatch.setenv("AKOYA_VLLM_MIN_GEMM_M", "127")
    monkeypatch.setenv("AKOYA_VLLM_MINE_DURING_COMPILE", "1")
    monkeypatch.delenv("AKOYA_VLLM_LAYER_IDS", raising=False)
    monkeypatch.delenv("AKOYA_VLLM_LAYER_PATTERNS", raising=False)
    monkeypatch.setattr(pearl_moe_experts, "_is_cuda_graph_capturing", lambda: False)
    monkeypatch.setattr(pearl_moe_experts, "_torch_is_compiling", lambda: True)
    runtime = SimpleNamespace(mining_enabled=lambda: False)

    assert (
        pearl_moe_experts._moe_mining_gate_reason(
            runtime,
            _job(),
            layer_name="model.layers.0.block_sparse_moe.experts",
            num_tokens=127,
            n_per_expert=896,
            k=4096,
        )
        == "enabled"
    )


def test_moe_layer_name_prefers_stored_quant_prefix():
    layer = SimpleNamespace(
        akoya_layer_name="model.layers.0.block_sparse_moe.experts",
        prefix="moe",
    )

    assert pearl_moe_experts._moe_layer_name(layer) == "model.layers.0.block_sparse_moe.experts"


def test_moe_gate_probe_includes_layer_name(monkeypatch):
    emitted = []
    monkeypatch.setattr(pearl_moe_experts, "emit_probe", lambda event, **fields: emitted.append((event, fields)))
    pearl_moe_experts._MOE_GATE_LOGGED.clear()

    pearl_moe_experts._emit_moe_gate_once(
        "enabled",
        layer_name="model.layers.0.block_sparse_moe.experts",
        m=127,
        n=896,
        k=4096,
        top_k=2,
    )

    assert emitted == [
        (
            "moe_mining_gate",
            {
                "enabled": True,
                "reason": "enabled",
                "layer_name": "model.layers.0.block_sparse_moe.experts",
                "m": 127,
                "n": 896,
                "k": 4096,
                "top_k": 2,
            },
        )
    ]


def test_moe_custom_op_declines_without_worker_runtime(monkeypatch):
    monkeypatch.setattr(moe_graph_ops, "get_worker_runtime", lambda: None)
    a = torch.zeros((2, 64), dtype=torch.int8)
    a_scales = torch.ones((2, 1), dtype=torch.float32)
    c = torch.full((2, 2, 16), -7.0, dtype=torch.float16)
    topk_ids = torch.zeros((2, 2), dtype=torch.int32)
    w1 = torch.zeros((4, 16, 64), dtype=torch.int8)
    w1_scale = torch.ones((4, 16, 1), dtype=torch.float32)

    with pytest.raises(RuntimeError, match="worker runtime"):
        akoya_useful_moe_gemm1(
            a,
            a_scales,
            c,
            topk_ids,
            w1,
            w1_scale,
            "test.moe",
            4,
            16,
            64,
            2,
            2,
        )

    assert torch.all(c == -7.0)


def test_moe_native_forced_hit_builds_v3_wire_share():
    if os.getenv("AKOYA_RUN_CUDA_TESTS") != "1":
        pytest.skip("set AKOYA_RUN_CUDA_TESTS=1 to run CUDA MoE diagnostics")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")

    useful_m = 127
    k = 2048
    num_experts = 4
    top_k = 2
    n_per_expert = 256
    device = torch.device("cuda")
    job = _job()

    a = torch.zeros((useful_m, k), dtype=torch.int8, device=device)
    a_scales = torch.ones((useful_m, 1), dtype=torch.float32, device=device)
    topk_ids = torch.tensor([[0, 1] for _ in range(useful_m)], dtype=torch.int32, device=device)
    a_expanded, scales_expanded, topk_expanded, challenge_rows = prepend_challenge_rows_for_moe(
        A_q=a,
        A_scales=a_scales,
        topk_ids=topk_ids,
        pool_seed=job.pool_seed,
        audit_k=job.audit_k,
        num_experts=num_experts,
    )
    b_stacked = torch.zeros((num_experts * n_per_expert, k), dtype=torch.int8, device=device)
    b_scales = torch.ones((num_experts, n_per_expert, 1), dtype=torch.float32, device=device)
    ctx = prepare_moe_noising(
        A_q=a_expanded,
        topk_ids=topk_expanded,
        B_stacked=b_stacked,
        num_experts=num_experts,
        job=job,
    )
    (
        eal,
        ear_r_major,
        ebl_r_major,
        ear_k_major,
        ebl_k_major,
        ebr,
        eal_fp16,
        ebr_fp16,
    ) = generate_noise_factors(
        int(a_expanded.shape[0]),
        int(b_stacked.shape[0]),
        k,
        ctx.noise_rank,
        ctx.commitment_hash_A,
        ctx.commitment_hash_B,
        device,
    )
    layout = ctx.routing_layout
    a_by_expert, scales_by_expert, eal_by_expert, eal_fp16_by_expert = (
        permute_a_side_to_expert_order(layout, a_expanded, scales_expanded, eal, eal_fp16)
    )

    expert_index = 0
    routing_start, expert_slot_count = layout.expert_slice(expert_index)
    assert expert_slot_count >= 128
    b_start = expert_index * n_per_expert
    b_end = b_start + n_per_expert
    output = torch.empty((expert_slot_count, n_per_expert), dtype=torch.float16, device=device)
    header_pool = HostSignalHeaderPinnedPool(pool_size=1)
    header = header_pool.acquire()
    sync = torch.zeros(get_host_signal_sync_size(), dtype=torch.int8, device=device)
    force_hit_target = torch.full((8,), 0xFFFFFFFF, dtype=torch.uint32, device=device)

    try:
        pearl_moe_expert_gemm(
            A_q_e=a_by_expert[routing_start : routing_start + expert_slot_count],
            B_e=b_stacked[b_start:b_end],
            A_scales_e=scales_by_expert[routing_start : routing_start + expert_slot_count],
            B_scales_e=b_scales[expert_index],
            EAL_e=eal_by_expert[routing_start : routing_start + expert_slot_count],
            EAL_fp16_e=eal_fp16_by_expert[routing_start : routing_start + expert_slot_count],
            EBR_e=ebr[b_start:b_end],
            EBR_fp16_e=ebr_fp16[b_start:b_end],
            EAR_R_major=ear_r_major,
            EBL_R_major=ebl_r_major,
            EAR_K_major=ear_k_major,
            EBL_K_major=ebl_k_major,
            C_e=output,
            host_signal_header_pinned=header,
            host_signal_sync=sync,
            pow_target=force_hit_target,
            pow_key=ctx.pow_key,
            tile_size_m=128,
            tile_size_n=256,
            tile_size_k=128,
        )
        torch.cuda.synchronize()
        tile = extract_triggered_tile(
            header.detach().cpu().numpy().astype("uint8", copy=False).tobytes()
        )
        assert tile is not None
        assert max(tile.row_indices) < expert_slot_count
        assert max(tile.col_indices) < n_per_expert

        wire = build_moe_useful_wire_share(
            sigma=job.sigma,
            target_nbits=job.target_nbits,
            a_matrix=a_expanded.detach().cpu().numpy(),
            b_t_stacked=b_stacked.detach().cpu().numpy(),
            routing_data=layout.token_indices.detach().cpu().numpy(),
            routing_end_offsets=tuple(layout.routing_offsets_host),
            expert_index=expert_index,
            num_experts=num_experts,
            top_k=top_k,
            pool_seed=job.pool_seed,
            native_signal=bytes(header.detach().cpu().numpy().astype("uint8", copy=False)),
            inner_row_indices=tuple(int(v) for v in tile.row_indices),
            inner_col_indices=tuple(int(v) for v in tile.col_indices),
            audit_k=job.audit_k,
        )
        assert wire.submission.protocol_version == 3
        assert wire.submission.b_seed == job.pool_seed
        assert wire.submission.useful_share.HasField("moe")
        assert wire.submission.useful_share.moe.expert_index == expert_index
        assert tile.claimed_hash == wire.computed_hash
    finally:
        header_pool.release(header)


def test_moe_native_fused_gemm1_captures_and_offers_candidate(monkeypatch):
    if os.getenv("AKOYA_RUN_CUDA_TESTS") != "1":
        pytest.skip("set AKOYA_RUN_CUDA_TESTS=1 to run CUDA MoE diagnostics")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    monkeypatch.setenv("AKOYA_VLLM_MIN_GEMM_M", "128")
    monkeypatch.setenv("AKOYA_VLLM_MIN_TILES", "1")

    class _Runtime:
        def __init__(self) -> None:
            self.candidates = []

        def share_submission_enabled(self) -> bool:
            return True

        def offer_candidate(self, candidate, job) -> None:
            self.candidates.append((candidate, job))

    useful_m = 130
    k = 2048
    num_experts = 4
    top_k = 2
    n_per_expert = 896
    device = torch.device("cuda")
    job = _job()
    runtime = _Runtime()

    a = torch.zeros((useful_m, k), dtype=torch.int8, device=device)
    a_scales = torch.ones((useful_m, 1), dtype=torch.float32, device=device)
    topk_ids = torch.tensor([[0, 1] for _ in range(useful_m)], dtype=torch.int32, device=device)
    w1 = torch.zeros((num_experts, n_per_expert, k), dtype=torch.int8, device=device)
    w1_scale = torch.ones((num_experts, n_per_expert, 1), dtype=torch.float32, device=device)
    c = torch.empty((useful_m, top_k, n_per_expert), dtype=torch.float16, device=device)

    assert launch_native_moe_useful_fused_gemm1(
        A_q=a,
        A_scales=a_scales,
        C=c,
        topk_ids=topk_ids,
        w1=w1,
        w1_scale=w1_scale,
        num_experts=num_experts,
        n_per_expert=n_per_expert,
        k=k,
        num_tokens=useful_m,
        top_k_num=top_k,
        runtime=runtime,
        job=job,
        layer_id="test.moe",
    )
    torch.cuda.synchronize()
    deadline = time.time() + 5.0
    while not runtime.candidates and time.time() < deadline:
        time.sleep(0.01)
    assert runtime.candidates
    runtime.candidates.clear()

    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        ok = launch_native_moe_useful_fused_gemm1(
            A_q=a,
            A_scales=a_scales,
            C=c,
            topk_ids=topk_ids,
            w1=w1,
            w1_scale=w1_scale,
            num_experts=num_experts,
            n_per_expert=n_per_expert,
            k=k,
            num_tokens=useful_m,
            top_k_num=top_k,
            runtime=runtime,
            job=job,
            layer_id="test.moe",
        )
        assert ok
    graph.replay()
    torch.cuda.synchronize()
    deadline = time.time() + 5.0
    while not runtime.candidates and time.time() < deadline:
        time.sleep(0.01)

    assert runtime.candidates
    candidate, offered_job = runtime.candidates[0]
    assert offered_job is job
    assert candidate.source == "vllm_moe_graph"
    assert candidate.moe_expert_index in (0, 1)
    assert candidate.moe_num_experts == num_experts
    assert candidate.moe_top_k == top_k
    assert candidate.a_matrix.shape == (256, k)
    assert candidate.moe_a_total_rows == 256
    assert candidate.moe_a_leaf_cvs is not None
    assert len(candidate.moe_a_leaf_cvs) == moe_gemm_operators._leaf_cvs_byte_count(256, k)
    assert candidate.moe_expected_hash_a is not None
    assert candidate.b_t.shape == (len(candidate.moe_inner_col_indices), k)
    assert candidate.moe_b_total_rows == num_experts * 1024
    assert candidate.moe_b_leaf_cvs is not None
    assert len(candidate.moe_b_leaf_cvs) == moe_gemm_operators._leaf_cvs_byte_count(
        num_experts * 1024,
        k,
    )
    assert candidate.moe_expected_hash_b is not None
    row_indices, col_indices = moe_gemm_operators.choose_useful_tile_indices(
        a_rows_with_challenge=256,
        n=1024,
        k=k,
        r=64,
    )
    mining_config = moe_gemm_operators.config_from_indices(
        common_dim=k,
        rank=64,
        row_indices=row_indices,
        col_indices=col_indices,
        moe=moe_gemm_operators.MoEConfiguration(experts=num_experts, top_k=top_k),
    )
    job_key = moe_gemm_operators.blake3_digest(job.sigma + mining_config.to_bytes())
    assert (
        prime_leaf_cv_merkle_cache(
            leaf_cvs=candidate.moe_a_leaf_cvs,
            job_key=job_key,
            expected_root=candidate.moe_expected_hash_a,
        )
        == candidate.moe_expected_hash_a
    )
    assert (
        prime_leaf_cv_merkle_cache(
            leaf_cvs=candidate.moe_b_leaf_cvs,
            job_key=job_key,
            expected_root=candidate.moe_expected_hash_b,
        )
        == candidate.moe_expected_hash_b
    )


def test_moe_native_fused_candidate_claimed_hash_matches_wire_share(monkeypatch):
    if os.getenv("AKOYA_RUN_CUDA_TESTS") != "1":
        pytest.skip("set AKOYA_RUN_CUDA_TESTS=1 to run CUDA MoE diagnostics")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    monkeypatch.setenv("AKOYA_VLLM_MIN_GEMM_M", "128")
    monkeypatch.setenv("AKOYA_VLLM_MIN_TILES", "1")
    monkeypatch.setenv("AKOYA_VLLM_VERIFY_NATIVE_CLAIMED_HASH", "1")

    class _Runtime:
        def __init__(self) -> None:
            self.candidates = []

        def share_submission_enabled(self) -> bool:
            return True

        def offer_candidate(self, candidate, job) -> None:
            self.candidates.append((candidate, job))

    useful_m = 130
    k = 2048
    num_experts = 4
    top_k = 2
    n_per_expert = 896
    device = torch.device("cuda")
    job = _job()
    runtime = _Runtime()

    a = torch.zeros((useful_m, k), dtype=torch.int8, device=device)
    a_scales = torch.ones((useful_m, 1), dtype=torch.float32, device=device)
    topk_ids = torch.tensor([[0, 1] for _ in range(useful_m)], dtype=torch.int32, device=device)
    w1 = torch.zeros((num_experts, n_per_expert, k), dtype=torch.int8, device=device)
    w1_scale = torch.ones((num_experts, n_per_expert, 1), dtype=torch.float32, device=device)
    c = torch.empty((useful_m, top_k, n_per_expert), dtype=torch.float16, device=device)

    assert launch_native_moe_useful_fused_gemm1(
        A_q=a,
        A_scales=a_scales,
        C=c,
        topk_ids=topk_ids,
        w1=w1,
        w1_scale=w1_scale,
        num_experts=num_experts,
        n_per_expert=n_per_expert,
        k=k,
        num_tokens=useful_m,
        top_k_num=top_k,
        runtime=runtime,
        job=job,
        layer_id="test.moe",
    )
    torch.cuda.synchronize()
    deadline = time.time() + 5.0
    while not runtime.candidates and time.time() < deadline:
        time.sleep(0.01)

    assert runtime.candidates
    candidate, offered_job = runtime.candidates[0]
    assert offered_job is job
    assert candidate.native_data_hash
    assert candidate.moe_a_leaf_cvs is not None
    assert candidate.moe_b_leaf_cvs is not None
    assert candidate.moe_a_total_rows is not None
    assert candidate.moe_b_total_rows is not None
    assert candidate.moe_expected_hash_a is not None
    assert candidate.moe_expected_hash_b is not None
    assert candidate.moe_expected_routing_hash is not None

    wire = build_moe_useful_wire_share_from_b_leaf_cvs(
        sigma=job.sigma,
        pool_seed=job.pool_seed,
        target_nbits=job.target_nbits,
        a_matrix=candidate.a_matrix,
        b_slice=candidate.b_t,
        b_leaf_cvs=candidate.moe_b_leaf_cvs,
        b_total_rows=candidate.moe_b_total_rows,
        a_leaf_cvs=candidate.moe_a_leaf_cvs,
        a_total_rows=candidate.moe_a_total_rows,
        routing_data=np.asarray(candidate.moe_routing_data, dtype=np.uint32),
        routing_end_offsets=tuple(int(value) for value in candidate.moe_routing_end_offsets),
        expert_index=int(candidate.moe_expert_index),
        num_experts=int(candidate.moe_num_experts),
        top_k=int(candidate.moe_top_k),
        inner_row_indices=tuple(int(value) for value in candidate.moe_inner_row_indices),
        inner_col_indices=tuple(int(value) for value in candidate.moe_inner_col_indices),
        register_pairs=tuple((int(row), int(col)) for row, col in candidate.moe_register_pairs),
        expected_hash_a=candidate.moe_expected_hash_a,
        expected_hash_b=candidate.moe_expected_hash_b,
        expected_routing_hash=candidate.moe_expected_routing_hash,
        claimed_hash_override=candidate.native_data_hash,
    )
    assert wire.computed_hash == candidate.native_data_hash
    assert wire.submission.claimed_hash == candidate.native_data_hash


def test_moe_custom_op_cuda_graph_replay_advances_native_signal_counters(monkeypatch):
    if os.getenv("AKOYA_RUN_CUDA_TESTS") != "1":
        pytest.skip("set AKOYA_RUN_CUDA_TESTS=1 to run CUDA MoE diagnostics")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    monkeypatch.setenv("AKOYA_VLLM_MIN_GEMM_M", "128")
    monkeypatch.setenv("AKOYA_VLLM_MIN_TILES", "1")

    class _Runtime:
        def __init__(self, job: WorkerJobSnapshot) -> None:
            self._job = job
            self.candidates = []

        def current_job(self) -> WorkerJobSnapshot:
            return self._job

        def mining_enabled(self) -> bool:
            return True

        def share_submission_enabled(self) -> bool:
            return True

        def offer_candidate(self, candidate, job) -> None:
            self.candidates.append((candidate, job))

    useful_m = 130
    k = 2048
    num_experts = 4
    top_k = 2
    n_per_expert = 896
    device = torch.device("cuda")
    job = _job()
    runtime = _Runtime(job)
    monkeypatch.setattr(moe_graph_ops, "get_worker_runtime", lambda: runtime)

    a = torch.zeros((useful_m, k), dtype=torch.int8, device=device)
    a_scales = torch.ones((useful_m, 1), dtype=torch.float32, device=device)
    topk_ids = torch.tensor([[0, 1] for _ in range(useful_m)], dtype=torch.int32, device=device)
    w1 = torch.zeros((num_experts, n_per_expert, k), dtype=torch.int8, device=device)
    w1_scale = torch.ones((num_experts, n_per_expert, 1), dtype=torch.float32, device=device)
    c = torch.empty((useful_m, top_k, n_per_expert), dtype=torch.float16, device=device)

    akoya_useful_moe_gemm1(
        a,
        a_scales,
        c,
        topk_ids,
        w1,
        w1_scale,
        "test.moe",
        num_experts,
        n_per_expert,
        k,
        useful_m,
        top_k,
    )
    torch.cuda.synchronize()
    deadline = time.time() + 5.0
    while not runtime.candidates and time.time() < deadline:
        time.sleep(0.01)
    assert runtime.candidates
    runtime.candidates.clear()

    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        akoya_useful_moe_gemm1(
            a,
            a_scales,
            c,
            topk_ids,
            w1,
            w1_scale,
            "test.moe",
            num_experts,
            n_per_expert,
            k,
            useful_m,
            top_k,
        )
    torch.cuda.synchronize()
    runtime.candidates.clear()
    before = moe_gemm_operators.get_moe_useful_op_registry_stats()["completed_launches"]

    graph.replay()
    graph.replay()
    torch.cuda.synchronize()

    deadline = time.time() + 5.0
    while len(runtime.candidates) < 2 and time.time() < deadline:
        time.sleep(0.01)

    after = moe_gemm_operators.get_moe_useful_op_registry_stats()["completed_launches"]
    assert after >= before + 2
    assert runtime.candidates


def test_moe_signal_refreshes_stale_share_gate_before_candidate(monkeypatch):
    class _Runtime:
        def __init__(self) -> None:
            self.enabled = False
            self.refresh_count = 0
            self.candidates = []

        def share_submission_enabled(self) -> bool:
            return self.enabled

        def refresh_job(self):
            self.refresh_count += 1
            self.enabled = True
            return _job()

        def offer_candidate(self, candidate, job) -> None:
            self.candidates.append((candidate, job))

    monkeypatch.setattr(
        moe_gemm_operators,
        "extract_triggered_tile",
        lambda header: SimpleNamespace(
            row_indices=(0,),
            col_indices=(0,),
            tile_row=0,
            tile_col=0,
            target_words=(0xFFFFFFFF,) * 8,
            register_pairs=((0, 0),),
        ),
    )

    class _NativeOp:
        def copy_snapshot(self, signal):
            return (
                np.zeros((4, 64), dtype=np.int8),
                np.array([0, 1, 2, 3], dtype=np.uint32),
                (4, 4),
            )

        def copy_a_leaf_cvs(self, signal):
            return b"\x55" * moe_gemm_operators._leaf_cvs_byte_count(4, 64)

        def copy_b_leaf_cvs(self, expected_hash_b, signal):
            return b"\x44" * moe_gemm_operators._leaf_cvs_byte_count(4, 64)

    monkeypatch.setattr(
        moe_gemm_operators,
        "_native_op_by_handle",
        lambda native_handle: _NativeOp(),
    )

    runtime = _Runtime()
    job = _job()
    pending = moe_gemm_operators._MoeNativePending(
        runtime=runtime,
        job=job,
        A_q=torch.zeros((2, 64), dtype=torch.int8),
        B_stacked=torch.zeros((4, 64), dtype=torch.int8),
        topk_ids=torch.zeros((2, 1), dtype=torch.int32),
        num_experts=2,
        n_per_expert=2,
        actual_n_per_expert=2,
        top_k=1,
        challenge_rows=1,
        active_m=4,
        job_key=b"\x66" * 32,
        layer_id="test.moe",
        shape="test-shape",
    )
    signal = SimpleNamespace(
        sequence=7,
        expert_index=0,
        host_signal_header_size=1,
        host_signal_header=[0],
        hash_b=[0x88] * 32,
        claimed_hash=[0] * 32,
    )

    moe_gemm_operators._process_native_moe_signal(pending, signal, native_handle=123)

    assert runtime.refresh_count == 1
    assert runtime.candidates
    candidate, offered_job = runtime.candidates[0]
    assert offered_job is job
    assert candidate.source == "vllm_moe_graph"
    assert candidate.native_sequence == 7
    assert candidate.native_handle == 123
    assert candidate.moe_expert_index == 0
    np.testing.assert_array_equal(candidate.moe_routing_data, np.array([0, 1, 2, 3], dtype=np.uint32))


def test_moe_signal_with_mismatched_routing_hash_is_dropped(tmp_path, monkeypatch):
    probe_path = tmp_path / "probe.jsonl"
    monkeypatch.setenv("AKOYA_VLLM_PROBE_FILE", str(probe_path))

    class _Runtime:
        def __init__(self) -> None:
            self.candidates = []

        def share_submission_enabled(self) -> bool:
            return True

        def offer_candidate(self, candidate, job) -> None:
            self.candidates.append((candidate, job))

    monkeypatch.setattr(
        moe_gemm_operators,
        "extract_triggered_tile",
        lambda header: SimpleNamespace(
            row_indices=(0,),
            col_indices=(0,),
            tile_row=0,
            tile_col=0,
            target_words=(0xFFFFFFFF,) * 8,
        ),
    )

    runtime = _Runtime()
    pending = moe_gemm_operators._MoeNativePending(
        runtime=runtime,
        job=_job(),
        A_q=torch.zeros((2, 64), dtype=torch.int8),
        B_stacked=torch.zeros((4, 64), dtype=torch.int8),
        topk_ids=torch.zeros((2, 1), dtype=torch.int32),
        num_experts=2,
        n_per_expert=2,
        actual_n_per_expert=2,
        top_k=1,
        challenge_rows=1,
        active_m=4,
        job_key=b"\x66" * 32,
        layer_id="test.moe",
        shape="test-shape",
    )
    signal = SimpleNamespace(
        sequence=11,
        expert_index=0,
        host_signal_header_size=1,
        host_signal_header=[0],
        routing_hash=[0x99] * 32,
        claimed_hash=[0] * 32,
    )

    moe_gemm_operators._process_native_moe_signal(pending, signal, native_handle=321)

    assert runtime.candidates == []
    events = [line for line in probe_path.read_text(encoding="utf-8").splitlines() if line]
    assert events
    assert '"event":"moe_useful_op_signal_stale_routing"' in events[-1]
    assert '"native_sequence":11' in events[-1]
    assert '"native_handle":321' in events[-1]


def test_moe_signal_missing_b_leaf_cvs_is_not_queued(tmp_path, monkeypatch):
    probe_path = tmp_path / "probe.jsonl"
    monkeypatch.setenv("AKOYA_VLLM_PROBE_FILE", str(probe_path))

    class _Runtime:
        def __init__(self) -> None:
            self.candidates = []

        def share_submission_enabled(self) -> bool:
            return True

        def offer_candidate(self, candidate, job) -> None:
            self.candidates.append((candidate, job))

    class _NativeOp:
        def copy_snapshot(self, signal):
            return None

        def copy_a_leaf_cvs(self, signal):
            return None

        def copy_b_leaf_cvs(self, expected_hash_b, signal):
            return None

    monkeypatch.setattr(
        moe_gemm_operators,
        "_native_op_by_handle",
        lambda native_handle: _NativeOp(),
    )
    monkeypatch.setattr(
        moe_gemm_operators,
        "extract_triggered_tile",
        lambda header: SimpleNamespace(
            row_indices=(0,),
            col_indices=(0,),
            tile_row=0,
            tile_col=0,
            target_words=(0xFFFFFFFF,) * 8,
        ),
    )

    runtime = _Runtime()
    pending = moe_gemm_operators._MoeNativePending(
        runtime=runtime,
        job=_job(),
        A_q=torch.zeros((2, 64), dtype=torch.int8),
        B_stacked=torch.zeros((4, 64), dtype=torch.int8),
        topk_ids=torch.zeros((2, 1), dtype=torch.int32),
        num_experts=2,
        n_per_expert=2,
        actual_n_per_expert=2,
        top_k=1,
        challenge_rows=1,
        active_m=4,
        job_key=b"\x66" * 32,
        layer_id="test.moe",
        shape="test-shape",
    )
    signal = SimpleNamespace(
        sequence=17,
        expert_index=0,
        host_signal_header_size=1,
        host_signal_header=[0],
        hash_b=[0x88] * 32,
        claimed_hash=[0x77] * 32,
    )

    moe_gemm_operators._process_native_moe_signal(pending, signal, native_handle=654)

    assert runtime.candidates == []
    events = [line for line in probe_path.read_text(encoding="utf-8").splitlines() if line]
    assert events
    assert '"event":"moe_useful_op_candidate_dropped_missing_b_leaf_cvs"' in events[-1]
    assert '"native_sequence":17' in events[-1]
    assert '"native_handle":654' in events[-1]


def test_moe_native_fused_gemm1_writes_vllm_output_with_native_owned_padding(monkeypatch):
    if os.getenv("AKOYA_RUN_CUDA_TESTS") != "1":
        pytest.skip("set AKOYA_RUN_CUDA_TESTS=1 to run CUDA MoE diagnostics")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    monkeypatch.setenv("AKOYA_VLLM_MIN_GEMM_M", "128")
    monkeypatch.setenv("AKOYA_VLLM_MIN_TILES", "1")

    class _Runtime:
        def __init__(self) -> None:
            self.candidates = []

        def share_submission_enabled(self) -> bool:
            return False

        def offer_candidate(self, candidate, job) -> None:
            self.candidates.append((candidate, job))

    useful_m = 130
    k = 2048
    num_experts = 4
    top_k = 2
    n_per_expert = 896
    monkeypatch.delenv("AKOYA_VLLM_MOE_PAD_N_TO_256", raising=False)
    device = torch.device("cuda")
    job = _job()
    runtime = _Runtime()

    row_pattern = torch.arange(useful_m, device=device, dtype=torch.int16).reshape(-1, 1)
    col_pattern = torch.arange(k, device=device, dtype=torch.int16).reshape(1, -1)
    a = ((row_pattern + col_pattern) % 5 - 2).to(torch.int8)
    a_scales = torch.ones((useful_m, 1), dtype=torch.float32, device=device)
    topk_ids = torch.tensor(
        [[row % num_experts, (row + 1) % num_experts] for row in range(useful_m)],
        dtype=torch.int32,
        device=device,
    )
    w1 = (
        (torch.arange(num_experts * n_per_expert * k, device=device, dtype=torch.int32)
         .reshape(num_experts, n_per_expert, k) % 7)
        - 3
    ).to(torch.int8)
    w1_scale = torch.ones((num_experts, n_per_expert, 1), dtype=torch.float32, device=device)
    c = torch.full((useful_m, top_k, n_per_expert), -1234.0, dtype=torch.float16, device=device)

    assert launch_native_moe_useful_fused_gemm1(
        A_q=a,
        A_scales=a_scales,
        C=c,
        topk_ids=topk_ids,
        w1=w1,
        w1_scale=w1_scale,
        num_experts=num_experts,
        n_per_expert=n_per_expert,
        k=k,
        num_tokens=useful_m,
        top_k_num=top_k,
        runtime=runtime,
        job=job,
        layer_id="test.moe",
    )
    torch.cuda.synchronize()

    ref = torch.empty_like(c)
    a_f = a.to(torch.float32)
    for row in range(useful_m):
        for slot in range(top_k):
            expert = int(topk_ids[row, slot].item())
            ref[row, slot] = (a_f[row] @ w1[expert].to(torch.float32).T).to(torch.float16)

    assert torch.all(c != -1234.0)
    torch.testing.assert_close(c, ref, atol=0, rtol=0)
    assert runtime.candidates == []


def test_moe_custom_op_writes_vllm_output_through_fused_boundary(monkeypatch):
    if os.getenv("AKOYA_RUN_CUDA_TESTS") != "1":
        pytest.skip("set AKOYA_RUN_CUDA_TESTS=1 to run CUDA MoE diagnostics")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    monkeypatch.setenv("AKOYA_VLLM_MIN_GEMM_M", "128")
    monkeypatch.setenv("AKOYA_VLLM_MIN_TILES", "1")

    class _Runtime:
        def __init__(self, job: WorkerJobSnapshot) -> None:
            self._job = job
            self.candidates = []

        def current_job(self) -> WorkerJobSnapshot:
            return self._job

        def mining_enabled(self) -> bool:
            return True

        def share_submission_enabled(self) -> bool:
            return False

        def offer_candidate(self, candidate, job) -> None:
            self.candidates.append((candidate, job))

    useful_m = 130
    k = 2048
    num_experts = 4
    top_k = 2
    n_per_expert = 896
    device = torch.device("cuda")
    job = _job()
    runtime = _Runtime(job)
    monkeypatch.setattr(moe_graph_ops, "get_worker_runtime", lambda: runtime)

    row_pattern = torch.arange(useful_m, device=device, dtype=torch.int16).reshape(-1, 1)
    col_pattern = torch.arange(k, device=device, dtype=torch.int16).reshape(1, -1)
    a = ((row_pattern + col_pattern) % 5 - 2).to(torch.int8)
    a_scales = torch.ones((useful_m, 1), dtype=torch.float32, device=device)
    topk_ids = torch.tensor(
        [[row % num_experts, (row + 1) % num_experts] for row in range(useful_m)],
        dtype=torch.int32,
        device=device,
    )
    w1 = (
        (torch.arange(num_experts * n_per_expert * k, device=device, dtype=torch.int32)
         .reshape(num_experts, n_per_expert, k) % 7)
        - 3
    ).to(torch.int8)
    w1_scale = torch.ones((num_experts, n_per_expert, 1), dtype=torch.float32, device=device)
    c = torch.full((useful_m, top_k, n_per_expert), -1234.0, dtype=torch.float16, device=device)

    akoya_useful_moe_gemm1(
        a,
        a_scales,
        c,
        topk_ids,
        w1,
        w1_scale,
        "test.moe",
        num_experts,
        n_per_expert,
        k,
        useful_m,
        top_k,
    )
    torch.cuda.synchronize()

    ref = torch.empty_like(c)
    a_f = a.to(torch.float32)
    for row in range(useful_m):
        for slot in range(top_k):
            expert = int(topk_ids[row, slot].item())
            ref[row, slot] = (a_f[row] @ w1[expert].to(torch.float32).T).to(torch.float16)

    assert torch.all(c != -1234.0)
    torch.testing.assert_close(c, ref, atol=0, rtol=0)
    assert runtime.candidates == []
