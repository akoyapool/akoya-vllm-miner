from __future__ import annotations

import ctypes
import os
from types import SimpleNamespace

import numpy as np
import pytest

from akoya_vllm_miner.consensus.adapter import AdapterContext, AdapterSpec
from akoya_vllm_miner.consensus.challenge import generate_a_challenge_rows
from akoya_vllm_miner.consensus.hashing import blake3_digest
from akoya_vllm_miner.consensus.rules import (
    MoEConfiguration,
    compute_noise_for_indices,
    config_from_indices,
    moe_routing_offsets_hash,
)
from akoya_vllm_miner.pool import wire_share as wire_share_module
from akoya_vllm_miner.pool.wire_share import (
    DEFAULT_COL_INDICES,
    DEFAULT_ROW_INDICES,
    build_moe_useful_wire_share_from_b_leaf_cvs,
    build_useful_wire_share_from_leaf_cvs,
    build_moe_useful_wire_share,
    build_useful_b_commitment,
    build_useful_pow_context,
    build_useful_pow_context_from_hash_b,
    build_useful_wire_share,
    choose_useful_tile_indices,
    target_to_u32_words,
)
from akoya_vllm_miner.native.libs import (
    NativeLibraryError,
    PearlCapiNoiseBParams,
    PearlCapiNoisyGemmParams,
    has_symbol,
    load_default_gemm_capi,
)
from akoya_vllm_miner.native.mining_capi import build_leaf_cv_merkle_handle, merkle_root_and_proof
from akoya_vllm_miner.native.tensor_hash import moe_routing_offsets_hash as native_moe_routing_offsets_hash
from akoya_vllm_miner.pool import miner_pb2
from akoya_vllm_miner.runtime.useful_gemm import (
    _NativePowContext,
    _PendingNativeSignal,
    _finalize_pending_signal,
    _hash_native_noised_strips,
    _submit_native_tile_candidate,
)
from akoya_vllm_miner.runtime.worker_runtime import WorkerJobSnapshot


torch = pytest.importorskip("torch")


@pytest.fixture(autouse=True)
def _allow_small_runtime_shapes(monkeypatch):
    monkeypatch.setenv("AKOYA_VLLM_MIN_GEMM_M", "2")
    monkeypatch.setenv("AKOYA_VLLM_MIN_GEMM_N", "1024")
    monkeypatch.setenv("AKOYA_VLLM_MIN_GEMM_K", "1024")
    monkeypatch.setenv("AKOYA_VLLM_MIN_TILES", "1")


class PearlCapiWorkspaceParams(ctypes.Structure):
    _fields_ = [
        ("m", ctypes.c_int32),
        ("n", ctypes.c_int32),
        ("k", ctypes.c_int32),
        ("r", ctypes.c_int32),
        ("bM", ctypes.c_int32),
        ("bN", ctypes.c_int32),
        ("bK", ctypes.c_int32),
        ("cM", ctypes.c_int32),
        ("cN", ctypes.c_int32),
        ("th_num_blocks", ctypes.c_uint32),
        ("th_threads", ctypes.c_uint32),
        ("th_stages", ctypes.c_uint32),
        ("th_leaves", ctypes.c_uint32),
        ("sigma_seed", ctypes.c_uint64),
        ("A", ctypes.c_void_p),
        ("B", ctypes.c_void_p),
        ("AHash", ctypes.c_void_p),
        ("BHash", ctypes.c_void_p),
        ("Key", ctypes.c_void_p),
        ("Roots", ctypes.c_void_p),
        ("CommitA", ctypes.c_void_p),
        ("CommitB", ctypes.c_void_p),
        ("EAL", ctypes.c_void_p),
        ("EAL_fp16", ctypes.c_void_p),
        ("EBR", ctypes.c_void_p),
        ("EBR_fp16", ctypes.c_void_p),
        ("EAR_R_major", ctypes.c_void_p),
        ("EBL_R_major", ctypes.c_void_p),
        ("EAR_K_major", ctypes.c_void_p),
        ("EBL_K_major", ctypes.c_void_p),
        ("AxEBL_fp16", ctypes.c_void_p),
        ("EARxBpEB_fp16", ctypes.c_void_p),
        ("ApEA", ctypes.c_void_p),
        ("BpEB", ctypes.c_void_p),
        ("A_scales", ctypes.c_void_p),
        ("B_scales", ctypes.c_void_p),
        ("C", ctypes.c_void_p),
        ("host_signal_sync", ctypes.c_void_p),
        ("pow_target", ctypes.c_void_p),
        ("pow_key", ctypes.c_void_p),
    ]


def _job() -> WorkerJobSnapshot:
    return WorkerJobSnapshot(
        job_id=b"\x11" * 16,
        sigma=b"\x22" * 32,
        target_nbits=0x1D00FFFF,
        network_target_nbits=0x1D00FFFF,
        block_height=1,
        pool_seed=b"\x33" * 32,
        audit_k=0,
        adapter_seed=b"\x44" * 32,
        adapter_version=1,
        adapter_q=8,
        pool_id=b"\x55" * 32,
    )


class _Runtime:
    def __init__(
        self,
        job: WorkerJobSnapshot,
        *,
        share_submission_enabled: bool = True,
        mining_enabled: bool = True,
    ) -> None:
        self.job = job
        self._share_submission_enabled = share_submission_enabled
        self._mining_enabled = mining_enabled
        self.offered = []

    def current_job(self):
        return self.job

    def mining_enabled(self):
        return self._mining_enabled

    def share_submission_enabled(self):
        return self._share_submission_enabled

    def offer_candidate(self, candidate, job):
        self.offered.append((candidate, job))


def test_graph_capture_freezes_job_per_layer_device_shape():
    from akoya_vllm_miner.runtime import useful_gemm

    first = _job()
    second = WorkerJobSnapshot(
        job_id=b"\xaa" * 16,
        sigma=b"\xbb" * 32,
        target_nbits=0x1B010000,
        network_target_nbits=0x1D00FFFF,
        block_height=2,
        pool_seed=b"\xcc" * 32,
        audit_k=1,
        adapter_seed=b"\xdd" * 32,
        adapter_version=1,
        adapter_q=8,
        pool_id=b"\xee" * 32,
    )

    useful_gemm._CAPTURE_JOBS.clear()
    try:
        assert (
            useful_gemm._job_for_graph_capture(
                first,
                layer_id="model.layers.0.mlp.gate_up_proj",
                device="cuda:0",
                n=28672,
                k=4096,
            )
            is first
        )
        assert (
            useful_gemm._job_for_graph_capture(
                second,
                layer_id="model.layers.0.mlp.gate_up_proj",
                device="cuda:0",
                n=28672,
                k=4096,
            )
            is first
        )
        assert (
            useful_gemm._job_for_graph_capture(
                second,
                layer_id="model.layers.1.mlp.gate_up_proj",
                device="cuda:0",
                n=28672,
                k=4096,
            )
            is second
        )
    finally:
        useful_gemm._CAPTURE_JOBS.clear()


class _ReleaseSlot:
    def __init__(self) -> None:
        self.release_count = 0

    def release(self) -> None:
        self.release_count += 1


def _fake_adapter(k: int, n: int) -> AdapterSpec:
    context = AdapterContext(
        pool_id="pool",
        job_id="job",
        model_id="model",
        layer_id="layer",
        sigma=0,
        adapter_seed=b"\x00" * 32,
    )
    return AdapterSpec(
        context=context,
        b_shape=(k, n),
        k_indices=(0,),
        deltas=np.zeros((1, n), dtype=np.int8),
    )


def _identity_adapter(k: int, n: int) -> AdapterSpec:
    context = AdapterContext(
        pool_id="pool",
        job_id="job",
        model_id="model",
        layer_id="layer",
        sigma=0,
        adapter_seed=b"\x00" * 32,
    )
    return AdapterSpec(
        context=context,
        b_shape=(k, n),
        k_indices=(),
        deltas=np.zeros((0, n), dtype=np.int8),
    )


def test_bytes_to_device_tensor_uses_pinned_transfer_for_cuda(monkeypatch):
    from akoya_vllm_miner.runtime import useful_gemm

    calls = []

    def fake_pinned_numpy_to_device(torch_arg, array, *, device):
        calls.append((torch_arg, array.copy(), device))
        return "cuda-job-key"

    monkeypatch.setattr(useful_gemm, "_pinned_numpy_to_device", fake_pinned_numpy_to_device)
    device = SimpleNamespace(type="cuda")

    result = useful_gemm._bytes_to_device_tensor("torch", b"\x01\x02\x03", device=device)

    assert result == "cuda-job-key"
    assert calls[0][0] == "torch"
    np.testing.assert_array_equal(calls[0][1], np.array([1, 2, 3], dtype=np.uint8))
    assert calls[0][2] is device


def test_native_signal_corruption_target_is_dropped_before_share_offer():
    job = _job()
    runtime = _Runtime(job)
    expected_target = (0, 0, 0, 0, 0, 0, 0, 4)
    corrupt_tile = SimpleNamespace(
        row_indices=(16, 24),
        col_indices=(8448, 8449),
        register_pairs=((16, 8448),),
        num_registers=1,
        tile_row=0,
        tile_col=33,
        target_words=(0xB98D0000, 0xF39C0000, 0x4D420000, 0xBBBBBBBB, 1, 2, 3, 4),
    )
    pow_context = _NativePowContext(
        target_words=expected_target,
        target_tensor=None,
        pow_key=None,
        pow_key_tensor=None,
        job_key=b"\x99" * 32,
        target_bound=1,
    )

    _submit_native_tile_candidate(
        torch=torch,
        runtime=runtime,
        job=job,
        native=SimpleNamespace(),
        tile=corrupt_tile,
        pow_context=pow_context,
        a_native=None,
        a_committed=None,
        a_for_share=None,
        layer_cache=SimpleNamespace(b_t_tensor=None),
        audit_k=1,
        k=2048,
        n=11264,
        payable_m=65,
        committed_m=65,
        native_m=128,
        a_shape=(64, 2048),
        b_shape=(11264, 2048),
        layer_id="model.layers.0.self_attn.qkv_proj",
    )

    assert runtime.offered == []


def test_finalize_pending_signal_releases_slot_on_no_hit():
    slot = _ReleaseSlot()
    job = _job()
    native = SimpleNamespace(
        signal_header_tensor=torch.zeros((768,), dtype=torch.uint8),
        slot=slot,
    )
    pending = _PendingNativeSignal(
        torch=torch,
        runtime=_Runtime(job),
        job=job,
        native=native,
        pow_context=_NativePowContext(
            target_words=(0, 0, 0, 0, 0, 0, 0, 4),
            target_tensor=None,
            pow_key=None,
            pow_key_tensor=None,
            job_key=b"\x99" * 32,
            target_bound=1,
        ),
        a_native=torch.zeros((128, 2048), dtype=torch.int8),
        a_committed=torch.zeros((1, 2048), dtype=torch.int8),
        a_for_share=torch.zeros((1, 2048), dtype=torch.int8),
        layer_cache=SimpleNamespace(b_t_tensor=torch.zeros((16, 2048), dtype=torch.int8)),
        audit_k=1,
        k=2048,
        n=16,
        payable_m=1,
        committed_m=1,
        native_m=128,
        a_shape=(1, 2048),
        b_shape=(16, 2048),
        layer_id="model.layers.0.self_attn.qkv_proj",
    )

    _finalize_pending_signal(pending)

    assert slot.release_count == 1


def _leaf_cvs_for_matrix(matrix: np.ndarray, *, rows: int, cols: int, job_key: bytes) -> bytes:
    data = wire_share_module._matrix_bytes(matrix, rows=rows, cols=cols)
    padded_len = ((len(data) + wire_share_module.LEAF_SIZE - 1) // wire_share_module.LEAF_SIZE) * wire_share_module.LEAF_SIZE
    padded = data + b"\x00" * (padded_len - len(data))
    return b"".join(
        wire_share_module._chunk_cv(
            padded[offset : offset + wire_share_module.LEAF_SIZE],
            offset // wire_share_module.LEAF_SIZE,
            job_key,
        )
        for offset in range(0, padded_len, wire_share_module.LEAF_SIZE)
    )


def _require_cuda_native():
    if os.getenv("AKOYA_RUN_CUDA_TESTS", "").lower() not in {"1", "true", "yes"}:
        pytest.skip("set AKOYA_RUN_CUDA_TESTS=1 to run native CUDA diagnostics")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    info, lib = load_default_gemm_capi()
    if not info.supports_current_sm:
        pytest.skip(f"{info.path} does not support current GPU {info.gpu.sm}")
    for symbol in ("pearl_capi_noise_gen", "pearl_capi_noise_B", "pearl_capi_noisy_gemm_useful"):
        if not has_symbol(lib, symbol):
            pytest.skip(f"{info.path} does not export {symbol}")
    return info, lib


def _configure_plain_noisy_gemm(lib) -> None:
    if not has_symbol(lib, "pearl_capi_noisy_gemm"):
        pytest.skip("native library does not export pearl_capi_noisy_gemm")
    lib.pearl_capi_noisy_gemm.argtypes = [
        ctypes.POINTER(PearlCapiNoisyGemmParams),
        ctypes.c_void_p,
    ]
    lib.pearl_capi_noisy_gemm.restype = ctypes.c_int


def _configure_workspace_iter(lib) -> None:
    for symbol in (
        "pearl_capi_workspace_alloc",
        "pearl_capi_workspace_free",
        "pearl_capi_workspace_install_params",
        "pearl_capi_iter",
        "pearl_capi_lcg_int7_fill",
    ):
        if not has_symbol(lib, symbol):
            pytest.skip(f"native library does not export {symbol}")
    lib.pearl_capi_workspace_install_params.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(PearlCapiWorkspaceParams),
    ]
    lib.pearl_capi_workspace_install_params.restype = ctypes.c_int
    lib.pearl_capi_iter.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.pearl_capi_iter.restype = ctypes.c_int
    lib.pearl_capi_lcg_int7_fill.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_void_p,
    ]
    lib.pearl_capi_lcg_int7_fill.restype = ctypes.c_int


def _tensor_ptr(tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(int(tensor.data_ptr()))


def _key_tensor(value: bytes):
    return torch.from_numpy(np.frombuffer(value, dtype=np.uint8).copy()).to(
        device="cuda",
        dtype=torch.uint8,
    )


def _native_noise_outputs(
    lib,
    *,
    key_a: bytes,
    key_b: bytes,
    m: int = 128,
    n: int = 2048,
    k: int = 2048,
    r: int = 64,
) -> dict[str, object]:
    key_a_t = _key_tensor(key_a)
    key_b_t = _key_tensor(key_b)
    eal = torch.empty((m, r), device="cuda", dtype=torch.int8)
    eal_f16 = torch.empty((m, r), device="cuda", dtype=torch.float16)
    ear_r = torch.empty((k, r), device="cuda", dtype=torch.int8)
    ear_k = torch.empty((r, k), device="cuda", dtype=torch.int8)
    ebl_r = torch.empty((k, r), device="cuda", dtype=torch.int8)
    ebl_k = torch.empty((r, k), device="cuda", dtype=torch.int8)
    ebr = torch.empty((n, r), device="cuda", dtype=torch.int8)
    ebr_f16 = torch.empty((n, r), device="cuda", dtype=torch.float16)
    stream = ctypes.c_void_p(int(torch.cuda.current_stream().cuda_stream))
    rc = int(
        lib.pearl_capi_noise_gen(
            r,
            m,
            n,
            k,
            _tensor_ptr(eal),
            _tensor_ptr(eal_f16),
            _tensor_ptr(ear_r),
            _tensor_ptr(ear_k),
            _tensor_ptr(ebl_r),
            _tensor_ptr(ebl_k),
            _tensor_ptr(ebr),
            _tensor_ptr(ebr_f16),
            _tensor_ptr(key_a_t),
            _tensor_ptr(key_b_t),
            stream,
        )
    )
    if rc != 0:
        raise RuntimeError(f"pearl_capi_noise_gen returned {rc}")
    torch.cuda.current_stream().synchronize()
    return {
        "key_a": key_a_t,
        "key_b": key_b_t,
        "eal": eal,
        "eal_f16": eal_f16,
        "ear_r": ear_r,
        "ear_k": ear_k,
        "ebl_r": ebl_r,
        "ebl_k": ebl_k,
        "ebr": ebr,
        "ebr_f16": ebr_f16,
    }


def _apply_native_sparse_noise(dense_rows: np.ndarray, sparse_k_by_r: np.ndarray) -> np.ndarray:
    return (dense_rows.astype(np.int32) @ sparse_k_by_r.astype(np.int32).T).astype(np.int8)


def _assert_i8_arrays_equal(name: str, actual: np.ndarray, expected: np.ndarray) -> None:
    if np.array_equal(actual, expected):
        return
    mismatch = np.argwhere(actual != expected)
    row, col = (int(v) for v in mismatch[0])
    raise AssertionError(
        f"{name} mismatch count={len(mismatch)} shape={actual.shape} "
        f"first=({row},{col}) actual={int(actual[row, col])} expected={int(expected[row, col])} "
        f"actual_row0={actual[row, :32].tolist()} expected_row0={expected[row, :32].tolist()}"
    )


def _native_bpeb(lib, *, b_tensor, noise: dict[str, object], n: int, k: int, r: int):
    bpeb = torch.empty((n, k), device="cuda", dtype=torch.int8)
    ear_x_bpeb = torch.empty((n, r), device="cuda", dtype=torch.float16)
    stream = ctypes.c_void_p(int(torch.cuda.current_stream().cuda_stream))
    params = PearlCapiNoiseBParams(
        n=n,
        k=k,
        r=r,
        B=_tensor_ptr(b_tensor),
        EAR_K_major=_tensor_ptr(noise["ear_k"]),
        EBL_R_major=_tensor_ptr(noise["ebl_r"]),
        EBR=_tensor_ptr(noise["ebr"]),
        EARxBpEB=_tensor_ptr(ear_x_bpeb),
        BpEB=_tensor_ptr(bpeb),
        workspace=None,
    )
    rc = int(lib.pearl_capi_noise_B(ctypes.byref(params), stream))
    if rc != 0:
        raise RuntimeError(f"pearl_capi_noise_B returned {rc}")
    torch.cuda.current_stream().synchronize()
    return bpeb, SimpleNamespace(
        ebr=noise["ebr"],
        ebr_f16=noise["ebr_f16"],
        ebl_r_major=noise["ebl_r"],
        ebl_k_major=noise["ebl_k"],
        ear_x_bpeb=ear_x_bpeb,
    )


def _bytes_tensor(value: bytes):
    return torch.from_numpy(np.frombuffer(value, dtype=np.uint8).copy()).to(device="cuda", dtype=torch.uint8)


def _u32_words_tensor(words: tuple[int, ...] = (0xFFFFFFFF,) * 8):
    raw = np.asarray(words, dtype=np.uint32).view(np.int32)
    return torch.from_numpy(raw.copy()).to(device="cuda", dtype=torch.int32)


def _tensor_hash_num_blocks(data_size: int) -> int:
    return (int(data_size) + (128 * 1024) - 1) // (128 * 1024)


def _call_noisy_gemm_capi(
    lib,
    case,
    *,
    useful: bool,
    native_prepare: bool = False,
    a_tensor=None,
    b_tensor=None,
    bpeb=None,
    noise: dict[str, object] | None = None,
):
    if useful:
        if not has_symbol(lib, "pearl_capi_noisy_gemm_useful"):
            pytest.skip("native library does not export pearl_capi_noisy_gemm_useful")
    else:
        _configure_plain_noisy_gemm(lib)
    if noise is None:
        noise = _native_noise_outputs(
            lib,
            key_a=case.commit_a,
            key_b=case.commit_b,
            m=case.m,
            n=case.n,
            k=case.k,
            r=case.r,
        )
    if a_tensor is None:
        a_tensor = torch.from_numpy(case.a).to(device="cuda", dtype=torch.int8).contiguous()
    if b_tensor is None:
        b_tensor = torch.from_numpy(case.b).to(device="cuda", dtype=torch.int8).contiguous()
    if bpeb is None:
        bpeb, b_noise_tensors = _native_bpeb(
            lib,
            b_tensor=b_tensor,
            noise=noise,
            n=case.n,
            k=case.k,
            r=case.r,
        )
    else:
        b_noise_tensors = SimpleNamespace(
            ebr=noise["ebr"],
            ebr_f16=noise["ebr_f16"],
            ebl_r_major=noise["ebl_r"],
            ebl_k_major=noise["ebl_k"],
            ear_x_bpeb=torch.empty((case.n, case.r), device="cuda", dtype=torch.float16),
        )

    c_i32 = torch.empty((case.m, case.n), device="cuda", dtype=torch.int32)
    ax_ebl = torch.empty((case.m, case.r), device="cuda", dtype=torch.float16)
    ap_ea = torch.empty((case.m, case.k), device="cuda", dtype=torch.int8)
    scale_a = torch.ones((case.m,), device="cuda", dtype=torch.float32)
    scale_b = torch.ones((case.n,), device="cuda", dtype=torch.float32)
    sync_size = int(lib.pearl_capi_get_host_signal_sync_size())
    header_size = int(lib.pearl_capi_get_host_signal_header_size())
    host_signal_sync = torch.zeros((sync_size,), device="cuda", dtype=torch.uint8)
    host_signal_header = torch.zeros((header_size,), device="cpu", dtype=torch.uint8, pin_memory=True)
    pow_target = _u32_words_tensor()
    pow_key = _bytes_tensor(case.commit_a).view(torch.int32)
    key = _bytes_tensor(case.job_key)
    hash_a = _bytes_tensor(case.hash_a)
    hash_b = _bytes_tensor(case.hash_b)
    roots = torch.empty((int(lib.pearl_capi_get_required_scratchpad_bytes(case.m * case.k, 128)),), device="cuda", dtype=torch.uint8)
    a_leaf_cvs = torch.empty((((case.m * case.k) + 1023) // 1024 * 32,), device="cuda", dtype=torch.uint8)
    commit_b = _bytes_tensor(case.commit_b)
    stream = ctypes.c_void_p(int(torch.cuda.current_stream().cuda_stream))

    params = PearlCapiNoisyGemmParams(
        m=case.m,
        n=case.n,
        k=case.k,
        r=case.r,
        bM=128,
        bN=256,
        bK=128,
        cM=1,
        cN=1,
        A=_tensor_ptr(a_tensor),
        B=_tensor_ptr(b_tensor),
        EAL=_tensor_ptr(noise["eal"]),
        EAL_fp16=_tensor_ptr(noise["eal_f16"]),
        EBR=_tensor_ptr(b_noise_tensors.ebr),
        EBR_fp16=_tensor_ptr(b_noise_tensors.ebr_f16),
        EAR_R_major=_tensor_ptr(noise["ear_r"]),
        EBL_R_major=_tensor_ptr(b_noise_tensors.ebl_r_major),
        EAR_K_major=_tensor_ptr(noise["ear_k"]),
        EBL_K_major=_tensor_ptr(b_noise_tensors.ebl_k_major),
        AxEBL_fp16=_tensor_ptr(ax_ebl),
        EARxBpEB_fp16=_tensor_ptr(b_noise_tensors.ear_x_bpeb),
        ApEA=_tensor_ptr(ap_ea),
        BpEB=_tensor_ptr(bpeb),
        A_scales=_tensor_ptr(scale_a),
        B_scales=_tensor_ptr(scale_b),
        C=_tensor_ptr(c_i32),
        host_signal_header_pinned=ctypes.c_void_p(int(host_signal_header.data_ptr())),
        host_signal_sync=_tensor_ptr(host_signal_sync),
        pow_target=_tensor_ptr(pow_target),
        pow_key=_tensor_ptr(pow_key),
        workspace=None,
        a_hash_m=case.m if native_prepare else 0,
        th_num_blocks=0,
        th_threads=128,
        th_stages=2,
        th_leaves=512,
        device_id=int(torch.cuda.current_device()),
        Key=_tensor_ptr(key) if native_prepare else ctypes.c_void_p(0),
        AHash=_tensor_ptr(hash_a) if native_prepare else ctypes.c_void_p(0),
        BHash=_tensor_ptr(hash_b) if native_prepare else ctypes.c_void_p(0),
        Roots=_tensor_ptr(roots) if native_prepare else ctypes.c_void_p(0),
        ALeafCvs=_tensor_ptr(a_leaf_cvs) if native_prepare else ctypes.c_void_p(0),
        CommitA=_tensor_ptr(pow_key) if native_prepare else ctypes.c_void_p(0),
        CommitB=_tensor_ptr(commit_b) if native_prepare else ctypes.c_void_p(0),
    )
    if useful:
        rc = int(lib.pearl_capi_noisy_gemm_useful(ctypes.byref(params), stream))
    else:
        rc = int(lib.pearl_capi_noisy_gemm(ctypes.byref(params), stream))
    if rc != 0:
        name = "pearl_capi_noisy_gemm_useful" if useful else "pearl_capi_noisy_gemm"
        raise RuntimeError(f"{name} returned {rc}")
    torch.cuda.current_stream().synchronize()
    return SimpleNamespace(
        ap_ea=ap_ea,
        c_i32=c_i32,
        bpeb=bpeb,
        host_signal_header=host_signal_header.numpy().tobytes(),
        a_hash=hash_a,
        commit_a=pow_key,
        noise=noise,
    )


def _call_workspace_iter_capi(lib, case, *, seed_lo: int = 7, sigma_seed: int = 0x0706050403020100):
    _configure_workspace_iter(lib)
    from akoya_vllm_miner.native.tensor_hash import commitment_hash_from_roots, tensor_hash

    stream = ctypes.c_void_p(int(torch.cuda.current_stream().cuda_stream))
    a_tensor = torch.empty((case.m, case.k), device="cuda", dtype=torch.int8)
    b_tensor = torch.from_numpy(case.b).to(device="cuda", dtype=torch.int8).contiguous()
    b_hash_native = tensor_hash(torch, b_tensor, case.job_key).root

    # Compute the B-side noise seed with any valid A hash. CommitB is independent
    # of HashA by Pearl's chained seed derivation, and BpEB is installed once.
    throwaway_a = torch.empty_like(a_tensor)
    rc = int(lib.pearl_capi_lcg_int7_fill(_tensor_ptr(throwaway_a), case.m * case.k, 0, sigma_seed, stream))
    if rc != 0:
        raise RuntimeError(f"pearl_capi_lcg_int7_fill throwaway returned {rc}")
    throwaway_hash_a = tensor_hash(torch, throwaway_a, case.job_key).root
    throwaway_commits = commitment_hash_from_roots(torch, throwaway_hash_a, b_hash_native, case.job_key)
    torch.cuda.current_stream().synchronize()
    install_commit_a = throwaway_commits.commit_a.detach().cpu().numpy().tobytes()
    install_commit_b = throwaway_commits.commit_b.detach().cpu().numpy().tobytes()
    install_noise = _native_noise_outputs(
        lib,
        key_a=install_commit_a,
        key_b=install_commit_b,
        m=case.m,
        n=case.n,
        k=case.k,
        r=case.r,
    )
    bpeb, b_noise = _native_bpeb(lib, b_tensor=b_tensor, noise=install_noise, n=case.n, k=case.k, r=case.r)

    a_hash = torch.empty((32,), device="cuda", dtype=torch.uint8)
    roots = torch.empty((int(lib.pearl_capi_get_required_scratchpad_bytes(case.m * case.k, 128)),), device="cuda", dtype=torch.uint8)
    commit_a = torch.empty((32,), device="cuda", dtype=torch.uint8)
    commit_b = torch.empty((32,), device="cuda", dtype=torch.uint8)
    eal = torch.empty((case.m, case.r), device="cuda", dtype=torch.int8)
    eal_f16 = torch.empty((case.m, case.r), device="cuda", dtype=torch.float16)
    ear_r = torch.empty((case.k, case.r), device="cuda", dtype=torch.int8)
    ear_k = torch.empty((case.r, case.k), device="cuda", dtype=torch.int8)
    ax_ebl = torch.empty((case.m, case.r), device="cuda", dtype=torch.float16)
    ap_ea = torch.empty((case.m, case.k), device="cuda", dtype=torch.int8)
    c_i32 = torch.empty((case.m, case.n), device="cuda", dtype=torch.int32)
    scale_a = torch.ones((case.m,), device="cuda", dtype=torch.float32)
    scale_b = torch.ones((case.n,), device="cuda", dtype=torch.float32)
    sync_size = int(lib.pearl_capi_get_host_signal_sync_size())
    header_size = int(lib.pearl_capi_get_host_signal_header_size())
    host_signal_sync = torch.zeros((sync_size,), device="cuda", dtype=torch.uint8)
    host_signal_header = torch.zeros((header_size,), device="cpu", dtype=torch.uint8, pin_memory=True)
    pow_target = _u32_words_tensor()
    key = _bytes_tensor(case.job_key)
    workspace = ctypes.c_void_p()
    rc = int(
        lib.pearl_capi_workspace_alloc(
            case.m,
            case.n,
            case.k,
            case.r,
            1,
            0,
            ctypes.byref(workspace),
            stream,
        )
    )
    if rc != 0:
        raise RuntimeError(f"pearl_capi_workspace_alloc returned {rc}")
    try:
        params = PearlCapiWorkspaceParams(
            m=case.m,
            n=case.n,
            k=case.k,
            r=case.r,
            bM=128,
            bN=256,
            bK=128,
            cM=1,
            cN=1,
            th_num_blocks=_tensor_hash_num_blocks(case.m * case.k),
            th_threads=128,
            th_stages=2,
            th_leaves=512,
            sigma_seed=sigma_seed,
            A=_tensor_ptr(a_tensor),
            B=_tensor_ptr(b_tensor),
            AHash=_tensor_ptr(a_hash),
            BHash=_tensor_ptr(b_hash_native),
            Key=_tensor_ptr(key),
            Roots=_tensor_ptr(roots),
            CommitA=_tensor_ptr(commit_a),
            CommitB=_tensor_ptr(commit_b),
            EAL=_tensor_ptr(eal),
            EAL_fp16=_tensor_ptr(eal_f16),
            EBR=_tensor_ptr(b_noise.ebr),
            EBR_fp16=_tensor_ptr(b_noise.ebr_f16),
            EAR_R_major=_tensor_ptr(ear_r),
            EBL_R_major=_tensor_ptr(b_noise.ebl_r_major),
            EAR_K_major=_tensor_ptr(ear_k),
            EBL_K_major=_tensor_ptr(b_noise.ebl_k_major),
            AxEBL_fp16=_tensor_ptr(ax_ebl),
            EARxBpEB_fp16=_tensor_ptr(b_noise.ear_x_bpeb),
            ApEA=_tensor_ptr(ap_ea),
            BpEB=_tensor_ptr(bpeb),
            A_scales=_tensor_ptr(scale_a),
            B_scales=_tensor_ptr(scale_b),
            C=_tensor_ptr(c_i32),
            host_signal_sync=_tensor_ptr(host_signal_sync),
            pow_target=_tensor_ptr(pow_target),
            pow_key=_tensor_ptr(commit_a),
        )
        rc = int(lib.pearl_capi_workspace_install_params(workspace, ctypes.byref(params)))
        if rc != 0:
            raise RuntimeError(f"pearl_capi_workspace_install_params returned {rc}")
        rc = int(
            lib.pearl_capi_iter(
                workspace,
                ctypes.c_uint64(seed_lo),
                ctypes.c_void_p(int(host_signal_header.data_ptr())),
                stream,
            )
        )
        if rc != 0:
            raise RuntimeError(f"pearl_capi_iter returned {rc}")
        torch.cuda.current_stream().synchronize()
    finally:
        if workspace.value:
            lib.pearl_capi_workspace_free(workspace, stream)

    return SimpleNamespace(
        a=a_tensor,
        b=b_tensor,
        ap_ea=ap_ea,
        bpeb=bpeb,
        hash_a=a_hash,
        hash_b=b_hash_native,
        commit_a=commit_a,
        commit_b=commit_b,
        install_commit_a=install_commit_a,
        install_commit_b=install_commit_b,
        install_b_noise=install_noise,
        eal=eal,
        ear_r=ear_r,
        host_signal_header=host_signal_header.numpy().tobytes(),
        seed_lo=seed_lo,
        sigma_seed=sigma_seed,
    )


def _fixed_native_case(*, rank: int = 64):
    sigma = b"\x22" * 32
    b_seed = b"\x33" * 32
    k = 2048
    m = 128
    n = 2048
    row_indices = (96, 104)
    col_indices = tuple(512 + value for value in DEFAULT_COL_INDICES)
    config = config_from_indices(
        common_dim=k,
        rank=rank,
        row_indices=row_indices,
        col_indices=col_indices,
    )
    job_key = blake3_digest(sigma + config.to_bytes())
    hash_a = bytes.fromhex("12c5d4fc74f85c350f8c62f6bdc8de41a6a48a88690f7f57f3801f1aa2b92a58")
    hash_b = bytes.fromhex("46c8bf2b250e3511168f5cf07461639b037b2aee427e631b1ef6df728ebcec93")
    commit_b = blake3_digest(job_key + hash_b)
    commit_a = blake3_digest(commit_b + hash_a)
    rng = np.random.default_rng(20260610)
    a = rng.integers(-64, 64, size=(m, k), dtype=np.int16).astype(np.int8)
    b = rng.integers(-64, 64, size=(n, k), dtype=np.int16).astype(np.int8)
    return SimpleNamespace(
        sigma=sigma,
        b_seed=b_seed,
        k=k,
        m=m,
        n=n,
        r=rank,
        row_indices=row_indices,
        col_indices=col_indices,
        config=config,
        job_key=job_key,
        hash_a=hash_a,
        hash_b=hash_b,
        commit_a=commit_a,
        commit_b=commit_b,
        a=a,
        b=b,
    )


def test_target_to_u32_words_packs_little_endian_uint256():
    value = int.from_bytes(bytes(range(32)), "little")

    assert target_to_u32_words(value) == tuple(
        int.from_bytes(bytes(range(i, i + 4)), "little") for i in range(0, 32, 4)
    )


def test_default_hash_tile_matches_nvidia_native_pattern():
    assert DEFAULT_ROW_INDICES == (0, 8)
    assert DEFAULT_COL_INDICES[:6] == (0, 1, 8, 9, 16, 17)
    assert len(DEFAULT_COL_INDICES) == 64


def test_native_offset_pow_context_matches_default_hash_tile_config():
    a = np.zeros((255, 2048), dtype=np.int8)
    hash_b = b"\x99" * 32

    default_context = build_useful_pow_context_from_hash_b(
        sigma=b"\x22" * 32,
        pool_seed=b"\x33" * 32,
        target_nbits=0x1B010000,
        a_matrix=a,
        hash_b=hash_b,
        n=11264,
    )
    native_offset_context = build_useful_pow_context_from_hash_b(
        sigma=b"\x22" * 32,
        pool_seed=b"\x33" * 32,
        target_nbits=0x1B010000,
        a_matrix=a,
        hash_b=hash_b,
        n=11264,
        row_indices=(68, 76),
        col_indices=DEFAULT_COL_INDICES,
    )

    assert default_context.config.to_bytes() == native_offset_context.config.to_bytes()
    assert default_context.job_key == native_offset_context.job_key
    assert default_context.pow_key == native_offset_context.pow_key
    assert default_context.target_words == native_offset_context.target_words


def test_wire_share_uses_native_opened_tile_offsets():
    a = np.zeros((255, 2048), dtype=np.int8)
    b_t = np.zeros((2560, 2048), dtype=np.int8)

    wire = build_useful_wire_share(
        sigma=b"\x22" * 32,
        b_seed=b"\x33" * 32,
        target_nbits=0x207FFFFF,
        a_matrix=a,
        b_t=b_t,
        row_indices=(68, 76),
        col_indices=tuple(256 + col for col in DEFAULT_COL_INDICES),
    )

    assert wire.submission.tile_row == 68
    assert wire.submission.tile_col == 256
    assert wire.config.rows_pattern.to_list() == list(DEFAULT_ROW_INDICES)
    assert wire.config.cols_pattern.to_list() == list(DEFAULT_COL_INDICES)


def test_prepare_a_rows_adds_committed_padding_for_leaf_aligned_proof():
    from akoya_vllm_miner.runtime import useful_gemm

    a = torch.arange(16 * 5632, dtype=torch.int32).remainder(127).to(torch.int8).reshape(16, 5632)
    (
        a_native,
        a_committed,
        a_for_share,
        scale_a_native,
        original_m,
        committed_m,
        native_m,
        challenge_rows,
        payable_m,
    ) = useful_gemm._prepare_a_rows_for_useful_shape(
        torch,
        a,
        torch.ones((16,), dtype=torch.float32),
        b"\x33" * 32,
        audit_k=1,
    )

    assert original_m == 16
    assert challenge_rows == 1
    assert payable_m == 17
    assert committed_m == 18
    assert native_m == 128
    assert a_committed.shape == (18, 5632)
    assert a_native.shape == (128, 5632)
    assert a_for_share.shape == (16, 5632)
    assert scale_a_native.shape == (128,)
    assert torch.equal(a_committed[1:17], a)
    assert bool(torch.all(a_committed[17:] == 0))
    choose_useful_tile_indices(a_rows_with_challenge=committed_m, n=2048, k=5632)


def test_b_hash_layer_cache_default_keeps_all_active_job_entries(monkeypatch):
    from akoya_vllm_miner.runtime import useful_gemm

    useful_gemm._B_HASH_CACHE.clear()
    monkeypatch.setattr(useful_gemm, "_B_HASH_LAYER_CACHE_MAX", 0)
    for index in range(256):
        while useful_gemm._B_HASH_LAYER_CACHE_MAX > 0 and len(useful_gemm._B_HASH_CACHE) >= useful_gemm._B_HASH_LAYER_CACHE_MAX:
            useful_gemm._B_HASH_CACHE.popitem(last=False)
        useful_gemm._B_HASH_CACHE[(index,)] = f"value-{index}"

    assert len(useful_gemm._B_HASH_CACHE) == 256


def test_b_hash_layer_cache_optional_cap_eviction_is_lru_not_whole_cache_clear(monkeypatch):
    from akoya_vllm_miner.runtime import useful_gemm

    useful_gemm._B_HASH_CACHE.clear()
    monkeypatch.setattr(useful_gemm, "_B_HASH_LAYER_CACHE_MAX", 3)
    for index in range(3):
        useful_gemm._B_HASH_CACHE[(index,)] = f"value-{index}"

    useful_gemm._B_HASH_CACHE.move_to_end((0,))
    while useful_gemm._B_HASH_LAYER_CACHE_MAX > 0 and len(useful_gemm._B_HASH_CACHE) >= useful_gemm._B_HASH_LAYER_CACHE_MAX:
        useful_gemm._B_HASH_CACHE.popitem(last=False)
    useful_gemm._B_HASH_CACHE[(3,)] = "value-3"

    assert list(useful_gemm._B_HASH_CACHE.keys()) == [(2,), (0,), (3,)]


def test_merkle_proof_from_leaf_cvs_matches_full_proof():
    key = b"\x77" * 32
    matrix = np.remainder(np.arange(8 * 2048, dtype=np.int32), 127).astype(np.int8).reshape(8, 2048)
    data = wire_share_module._matrix_bytes(matrix, rows=8, cols=2048)
    full = wire_share_module._build_merkle_proof(data, (2, 5), 2048, key)
    padded_len = ((len(data) + wire_share_module.LEAF_SIZE - 1) // wire_share_module.LEAF_SIZE) * wire_share_module.LEAF_SIZE
    padded = data + b"\x00" * (padded_len - len(data))
    leaf_cvs = b"".join(
        wire_share_module._chunk_cv(
            padded[i : i + wire_share_module.LEAF_SIZE],
            i // wire_share_module.LEAF_SIZE,
            key,
        )
        for i in range(0, padded_len, wire_share_module.LEAF_SIZE)
    )

    fast = wire_share_module._build_merkle_proof_from_leaf_cvs(
        leaf_cvs=leaf_cvs,
        row_indices=(2, 5),
        selected_rows=matrix[[2, 5]],
        row_width=2048,
        total_rows=8,
        job_key=key,
    )

    assert fast.root == full.root
    assert fast.leaf_indices == full.leaf_indices
    assert fast.leaf_data == full.leaf_data
    assert fast.siblings == full.siblings


def test_native_merkle_root_and_proof_matches_full_proof(monkeypatch):
    key = b"\x41" * 32
    matrix = np.remainder(np.arange(8 * 2048, dtype=np.int32), 127).astype(np.int8).reshape(8, 2048)
    data = wire_share_module._matrix_bytes(matrix, rows=8, cols=2048)
    monkeypatch.setenv("AKOYA_VLLM_DISABLE_NATIVE_MERKLE", "1")
    full = wire_share_module._build_merkle_proof(data, (2, 5), 2048, key)
    monkeypatch.delenv("AKOYA_VLLM_DISABLE_NATIVE_MERKLE", raising=False)
    try:
        native = merkle_root_and_proof(
            data=data,
            key=key,
            row_indices=(2, 5),
            row_width=2048,
        )
    except (NativeLibraryError, OSError) as exc:
        pytest.skip(f"native mining CAPI unavailable: {exc}")

    assert native.root == full.root
    assert native.total_leaves == full.total_leaves
    assert native.leaf_indices == full.leaf_indices
    assert native.leaf_data == full.leaf_data
    assert native.siblings == full.siblings


def test_native_moe_routing_offsets_hash_matches_verifier_contract():
    if os.getenv("AKOYA_RUN_CUDA_TESTS", "").lower() not in {"1", "true", "yes"}:
        pytest.skip("set AKOYA_RUN_CUDA_TESTS=1 to run native CUDA diagnostics")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    job_key = bytes(range(32))
    routing_end_offsets = (2, 4, 8, 16, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 32)
    expected = moe_routing_offsets_hash(job_key, routing_end_offsets)
    try:
        native = native_moe_routing_offsets_hash(torch, routing_end_offsets, job_key, torch.device("cuda"))
        torch.cuda.synchronize()
        actual = native.detach().cpu().numpy().tobytes()
    except (NativeLibraryError, RuntimeError, OSError) as exc:
        pytest.skip(f"native MoE routing offsets hash unavailable: {exc}")

    assert actual == expected


def test_leaf_cv_cache_retains_stable_b_tree_across_moe_a_roots(monkeypatch):
    key = b"\x42" * 32
    old_max = wire_share_module._LEAF_CV_LAYER_CACHE_MAX
    with wire_share_module._LEAF_CV_LAYER_CACHE_LOCK:
        wire_share_module._LEAF_CV_LAYER_CACHE.clear()
    monkeypatch.setattr(wire_share_module, "_LEAF_CV_LAYER_CACHE_MAX", 128)

    b_matrix = np.remainder(np.arange(32 * 1024, dtype=np.uint32), 256).astype(np.uint8).tobytes()
    b_leaf_cvs = b"".join(
        wire_share_module._chunk_cv(
            b_matrix[i : i + wire_share_module.LEAF_SIZE],
            i // wire_share_module.LEAF_SIZE,
            key,
        )
        for i in range(0, len(b_matrix), wire_share_module.LEAF_SIZE)
    )
    b_root = wire_share_module.prime_leaf_cv_merkle_cache(
        leaf_cvs=b_leaf_cvs,
        job_key=key,
    )

    for index in range(64):
        a_matrix = bytes([index & 0xFF]) * (4 * wire_share_module.LEAF_SIZE)
        a_leaf_cvs = b"".join(
            wire_share_module._chunk_cv(
                a_matrix[i : i + wire_share_module.LEAF_SIZE],
                i // wire_share_module.LEAF_SIZE,
                key,
            )
            for i in range(0, len(a_matrix), wire_share_module.LEAF_SIZE)
        )
        wire_share_module.prime_leaf_cv_merkle_cache(
            leaf_cvs=a_leaf_cvs,
            job_key=key,
        )

    try:
        assert (
            wire_share_module._cached_leaf_cv_layers(
                job_key=key,
                expected_root=b_root,
                leaf_cvs_len=len(b_leaf_cvs),
            )
            is not None
        )
    finally:
        monkeypatch.setattr(wire_share_module, "_LEAF_CV_LAYER_CACHE_MAX", old_max)
        with wire_share_module._LEAF_CV_LAYER_CACHE_LOCK:
            wire_share_module._LEAF_CV_LAYER_CACHE.clear()


def test_merkle_proof_from_leaf_cvs_uses_cached_layers(monkeypatch):
    key = b"\x43" * 32
    matrix = np.remainder(np.arange(8 * 2048, dtype=np.int32), 127).astype(np.int8).reshape(8, 2048)
    data = wire_share_module._matrix_bytes(matrix, rows=8, cols=2048)
    padded_len = ((len(data) + wire_share_module.LEAF_SIZE - 1) // wire_share_module.LEAF_SIZE) * wire_share_module.LEAF_SIZE
    padded = data + b"\x00" * (padded_len - len(data))
    leaf_cvs = b"".join(
        wire_share_module._chunk_cv(
            padded[i : i + wire_share_module.LEAF_SIZE],
            i // wire_share_module.LEAF_SIZE,
            key,
        )
        for i in range(0, padded_len, wire_share_module.LEAF_SIZE)
    )
    root = wire_share_module.prime_leaf_cv_merkle_cache(
        leaf_cvs=leaf_cvs,
        job_key=key,
    )

    def _fail_rebuild(*args, **kwargs):
        raise AssertionError("cached leaf-CV Merkle layers were not reused")

    monkeypatch.setattr(wire_share_module, "_build_merkle_layers_from_leaf_cvs", _fail_rebuild)
    fast = wire_share_module._build_merkle_proof_from_leaf_cvs(
        leaf_cvs=leaf_cvs,
        row_indices=(2, 5),
        selected_rows=matrix[[2, 5]],
        row_width=2048,
        total_rows=8,
        job_key=key,
        expected_root=root,
    )

    assert fast.root == root
    assert fast.leaf_indices == (4, 5, 10, 11)


def test_native_leaf_cv_merkle_handle_reuses_tree_for_multiple_proofs(monkeypatch):
    key = b"\x44" * 32
    matrix = np.remainder(np.arange(16 * 2048, dtype=np.int32), 127).astype(np.int8).reshape(16, 2048)
    data = wire_share_module._matrix_bytes(matrix, rows=16, cols=2048)
    padded_len = ((len(data) + wire_share_module.LEAF_SIZE - 1) // wire_share_module.LEAF_SIZE) * wire_share_module.LEAF_SIZE
    padded = data + b"\x00" * (padded_len - len(data))
    leaf_cvs = b"".join(
        wire_share_module._chunk_cv(
            padded[i : i + wire_share_module.LEAF_SIZE],
            i // wire_share_module.LEAF_SIZE,
            key,
        )
        for i in range(0, padded_len, wire_share_module.LEAF_SIZE)
    )
    expected = wire_share_module._build_merkle_proof_from_leaf_cvs(
        leaf_cvs=leaf_cvs,
        row_indices=(2, 5),
        selected_rows=matrix[[2, 5]],
        row_width=2048,
        total_rows=16,
        job_key=key,
    )

    try:
        handle = build_leaf_cv_merkle_handle(
            leaf_cvs=leaf_cvs,
            key=key,
            num_rows=16,
            row_width=2048,
            expected_root=expected.root,
        )
    except NativeLibraryError as exc:
        pytest.skip(f"native leaf-CV Merkle handle unavailable: {exc}")

    try:
        leaf_indices = wire_share_module._compute_leaf_indices((2, 5), 2048)
        leaf_data = wire_share_module._leaf_data_from_selected_rows(
            row_indices=(2, 5),
            selected_rows=matrix[[2, 5]],
            row_width=2048,
            leaf_indices=leaf_indices,
        )
        native = handle.proof(leaf_data=leaf_data, row_indices=(2, 5))

        second_leaf_indices = wire_share_module._compute_leaf_indices((7, 9), 2048)
        second_leaf_data = wire_share_module._leaf_data_from_selected_rows(
            row_indices=(7, 9),
            selected_rows=matrix[[7, 9]],
            row_width=2048,
            leaf_indices=second_leaf_indices,
        )
        second = handle.proof(leaf_data=second_leaf_data, row_indices=(7, 9))
    finally:
        handle.close()

    assert native.root == expected.root
    assert native.total_leaves == expected.total_leaves
    assert native.leaf_indices == expected.leaf_indices
    assert native.siblings == expected.siblings
    assert second.root == expected.root
    assert second.leaf_indices == second_leaf_indices


def test_wire_share_carries_a_audit_proof_for_challenge_row():
    a = np.zeros((255, 2048), dtype=np.int8)
    b_t = np.zeros((2560, 2048), dtype=np.int8)

    wire = build_useful_wire_share(
        sigma=b"\x22" * 32,
        b_seed=b"\x33" * 32,
        target_nbits=0x207FFFFF,
        a_matrix=a,
        b_t=b_t,
        row_indices=tuple(range(128, 144)),
        col_indices=tuple(range(16)),
    )
    audit = miner_pb2.MerkleProof()
    audit.ParseFromString(wire.submission.audit_proof.siblings)

    assert wire.submission.tile_row == 128
    assert 0 not in wire.submission.a_proof.leaf_indices
    assert 0 in audit.leaf_indices


def test_moe_wire_share_carries_v3_moe_metadata_and_pool_seed():
    sigma = b"\x22" * 76
    pool_seed = b"\x33" * 32
    k = 2048
    m = 128
    num_experts = 4
    top_k = 2
    n_per_expert = 256
    a = (np.remainder(np.arange(m * k, dtype=np.int32), 127) - 63).astype(np.int8).reshape(m, k)
    a[0] = generate_a_challenge_rows(pool_seed, k)[0]
    b_t = (np.remainder(np.arange(num_experts * n_per_expert * k, dtype=np.int32), 127) - 63).astype(
        np.int8
    ).reshape(num_experts * n_per_expert, k)
    routing = np.remainder(np.arange(m * top_k, dtype=np.uint32), m).astype(np.uint32)
    inner_rows = tuple(range(16))
    outer_rows = tuple(range(16, 32))
    for slot, row in zip(inner_rows, outer_rows, strict=True):
        routing[slot] = row
    routing_offsets = (64, 128, 192, m * top_k)

    wire = build_moe_useful_wire_share(
        sigma=sigma,
        pool_seed=pool_seed,
        target_nbits=0x207FFFFF,
        a_matrix=a,
        b_t_stacked=b_t,
        routing_data=routing,
        routing_end_offsets=routing_offsets,
        expert_index=0,
        num_experts=num_experts,
        top_k=top_k,
        inner_row_indices=inner_rows,
        inner_col_indices=tuple(range(16)),
    )

    share = wire.submission
    assert share.protocol_version == 3
    assert share.b_seed == pool_seed
    assert share.n == n_per_expert
    assert share.config_bytes[20:22] == num_experts.to_bytes(2, "little")
    assert share.config_bytes[22:24] == top_k.to_bytes(2, "little")
    assert share.config_bytes[24:] == b"\x00" * 28
    assert share.useful_share.HasField("moe")
    assert share.useful_share.moe.expert_index == 0
    assert tuple(share.useful_share.moe.routing_end_offsets) == routing_offsets
    assert len(share.useful_share.moe.routing_hash) == 32
    assert share.useful_share.moe.routing_proof.total_leaves == 1
    assert share.claimed_hash == wire.computed_hash


def test_moe_wire_share_from_a_b_leaf_cvs_matches_full_builder():
    sigma = b"\x22" * 76
    pool_seed = b"\x33" * 32
    k = 2048
    m = 128
    num_experts = 4
    top_k = 2
    n_per_expert = 256
    inner_rows = tuple(range(16))
    inner_cols = tuple(range(16))
    a = (np.remainder(np.arange(m * k, dtype=np.int32), 127) - 63).astype(np.int8).reshape(m, k)
    a[0] = generate_a_challenge_rows(pool_seed, k)[0]
    b_t = (np.remainder(np.arange(num_experts * n_per_expert * k, dtype=np.int32), 127) - 63).astype(
        np.int8
    ).reshape(num_experts * n_per_expert, k)
    routing = np.remainder(np.arange(m * top_k, dtype=np.uint32), m).astype(np.uint32)
    outer_rows = tuple(range(16, 32))
    for slot, row in zip(inner_rows, outer_rows, strict=True):
        routing[slot] = row
    routing_offsets = (64, 128, 192, m * top_k)

    full = build_moe_useful_wire_share(
        sigma=sigma,
        pool_seed=pool_seed,
        target_nbits=0x207FFFFF,
        a_matrix=a,
        b_t_stacked=b_t,
        routing_data=routing,
        routing_end_offsets=routing_offsets,
        expert_index=0,
        num_experts=num_experts,
        top_k=top_k,
        inner_row_indices=inner_rows,
        inner_col_indices=inner_cols,
    )
    config = config_from_indices(
        common_dim=k,
        rank=64,
        row_indices=inner_rows,
        col_indices=inner_cols,
        moe=MoEConfiguration(experts=num_experts, top_k=top_k),
    )
    job_key = blake3_digest(sigma + config.to_bytes())
    a_leaf_cvs = _leaf_cvs_for_matrix(
        a,
        rows=m,
        cols=k,
        job_key=job_key,
    )
    b_leaf_cvs = _leaf_cvs_for_matrix(
        b_t,
        rows=num_experts * n_per_expert,
        cols=k,
        job_key=job_key,
    )
    global_cols = tuple(inner_cols)
    b_slice = b_t[list(global_cols)]

    fast = build_moe_useful_wire_share_from_b_leaf_cvs(
        sigma=sigma,
        pool_seed=pool_seed,
        target_nbits=0x207FFFFF,
        a_matrix=a,
        b_slice=b_slice,
        b_leaf_cvs=b_leaf_cvs,
        b_total_rows=num_experts * n_per_expert,
        a_leaf_cvs=a_leaf_cvs,
        a_total_rows=m,
        routing_data=routing,
        routing_end_offsets=routing_offsets,
        expert_index=0,
        num_experts=num_experts,
        top_k=top_k,
        inner_row_indices=inner_rows,
        inner_col_indices=inner_cols,
        expected_hash_a=full.hash_a,
        expected_hash_b=full.hash_b,
    )

    assert fast.computed_hash == full.computed_hash
    assert fast.hash_a == full.hash_a
    assert fast.hash_b == full.hash_b
    assert fast.submission.SerializeToString() == full.submission.SerializeToString()


def test_moe_leaf_cv_wire_share_uses_native_claimed_hash_without_python_jackpot(monkeypatch):
    sigma = b"\x22" * 76
    pool_seed = b"\x33" * 32
    k = 2048
    m = 128
    num_experts = 4
    top_k = 2
    n_per_expert = 256
    inner_rows = tuple(range(16))
    inner_cols = tuple(range(16))
    a = (np.remainder(np.arange(m * k, dtype=np.int32), 127) - 63).astype(np.int8).reshape(m, k)
    a[0] = generate_a_challenge_rows(pool_seed, k)[0]
    b_t = (np.remainder(np.arange(num_experts * n_per_expert * k, dtype=np.int32), 127) - 63).astype(
        np.int8
    ).reshape(num_experts * n_per_expert, k)
    routing = np.remainder(np.arange(m * top_k, dtype=np.uint32), m).astype(np.uint32)
    routing_offsets = (64, 128, 192, m * top_k)
    full = build_moe_useful_wire_share(
        sigma=sigma,
        pool_seed=pool_seed,
        target_nbits=0x207FFFFF,
        a_matrix=a,
        b_t_stacked=b_t,
        routing_data=routing,
        routing_end_offsets=routing_offsets,
        expert_index=0,
        num_experts=num_experts,
        top_k=top_k,
        inner_row_indices=inner_rows,
        inner_col_indices=inner_cols,
    )
    config = config_from_indices(
        common_dim=k,
        rank=64,
        row_indices=inner_rows,
        col_indices=inner_cols,
        moe=MoEConfiguration(experts=num_experts, top_k=top_k),
    )
    job_key = blake3_digest(sigma + config.to_bytes())
    a_leaf_cvs = _leaf_cvs_for_matrix(a, rows=m, cols=k, job_key=job_key)
    b_leaf_cvs = _leaf_cvs_for_matrix(b_t, rows=num_experts * n_per_expert, cols=k, job_key=job_key)
    monkeypatch.delenv("AKOYA_VLLM_VERIFY_NATIVE_CLAIMED_HASH", raising=False)
    monkeypatch.setattr(
        wire_share_module,
        "compute_noise_for_indices",
        lambda **_: (_ for _ in ()).throw(AssertionError("Python jackpot path should not run")),
    )

    fast = build_moe_useful_wire_share_from_b_leaf_cvs(
        sigma=sigma,
        pool_seed=pool_seed,
        target_nbits=0x207FFFFF,
        a_matrix=a,
        b_slice=b_t[list(inner_cols)],
        b_leaf_cvs=b_leaf_cvs,
        b_total_rows=num_experts * n_per_expert,
        a_leaf_cvs=a_leaf_cvs,
        a_total_rows=m,
        routing_data=routing,
        routing_end_offsets=routing_offsets,
        expert_index=0,
        num_experts=num_experts,
        top_k=top_k,
        inner_row_indices=inner_rows,
        inner_col_indices=inner_cols,
        expected_hash_a=full.hash_a,
        expected_hash_b=full.hash_b,
        claimed_hash_override=full.computed_hash,
    )

    assert fast.computed_hash == full.computed_hash
    assert fast.submission.claimed_hash == full.computed_hash


def test_moe_wire_share_rejects_out_of_range_signal_values():
    sigma = b"\x22" * 76
    pool_seed = b"\x33" * 32
    k = 2048
    m = 128
    num_experts = 4
    top_k = 2
    n_per_expert = 256
    a = np.zeros((m, k), dtype=np.int8)
    a[0, 0] = 96
    b_t = np.zeros((num_experts * n_per_expert, k), dtype=np.int8)
    routing = np.remainder(np.arange(m * top_k, dtype=np.uint32), m).astype(np.uint32)

    with pytest.raises(ValueError, match="outside Pearl signal range"):
        build_moe_useful_wire_share(
            sigma=sigma,
            pool_seed=pool_seed,
            target_nbits=0x207FFFFF,
            a_matrix=a,
            b_t_stacked=b_t,
            routing_data=routing,
            routing_end_offsets=(64, 128, 192, m * top_k),
            expert_index=0,
            num_experts=num_experts,
            top_k=top_k,
            inner_row_indices=tuple(range(16)),
            inner_col_indices=tuple(range(16)),
        )


def test_native_style_noised_tile_hash_matches_leaf_cv_wire_share():
    sigma = b"\x22" * 32
    b_seed = b"\x33" * 32
    target_nbits = 0x207FFFFF
    k = 2048
    proof_m = 128
    proof_n = 2048
    audit_k = 1
    row_indices = (32, 40)
    col_indices = tuple(256 + value for value in DEFAULT_COL_INDICES)
    rng = np.random.default_rng(1234)
    useful_a = rng.integers(-64, 64, size=(72, k), dtype=np.int16).astype(np.int8)
    b_t = rng.integers(-64, 64, size=(proof_n, k), dtype=np.int16).astype(np.int8)
    challenge = generate_a_challenge_rows(b_seed, k, rows=audit_k)
    a_committed = np.zeros((proof_m, k), dtype=np.int8)
    a_committed[:audit_k, :] = challenge
    a_committed[audit_k : audit_k + useful_a.shape[0], :] = useful_a
    config = config_from_indices(
        common_dim=k,
        rank=64,
        row_indices=row_indices,
        col_indices=col_indices,
    )
    job_key = blake3_digest(sigma + config.to_bytes())
    a_leaf_cvs = _leaf_cvs_for_matrix(a_committed, rows=proof_m, cols=k, job_key=job_key)
    b_leaf_cvs = _leaf_cvs_for_matrix(b_t, rows=proof_n, cols=k, job_key=job_key)
    a_proof = wire_share_module._build_merkle_proof_from_leaf_cvs(
        leaf_cvs=a_leaf_cvs,
        row_indices=row_indices,
        selected_rows=a_committed[list(row_indices)],
        row_width=k,
        total_rows=proof_m,
        job_key=job_key,
    )
    b_proof = wire_share_module._build_merkle_proof_from_leaf_cvs(
        leaf_cvs=b_leaf_cvs,
        row_indices=col_indices,
        selected_rows=b_t[list(col_indices)],
        row_width=k,
        total_rows=proof_n,
        job_key=job_key,
    )
    b_noise_seed = blake3_digest(job_key + b_proof.root)
    a_noise_seed = blake3_digest(b_noise_seed + a_proof.root)
    noise = compute_noise_for_indices(
        k=k,
        rank=64,
        seeds=(b_noise_seed, a_noise_seed),
        a_row_indices=row_indices,
        b_col_indices=col_indices,
    )
    native_style_hash = _hash_native_noised_strips(
        (a_committed[list(row_indices)].astype(np.int16) + noise.a.astype(np.int16)).astype(np.int8),
        (b_t[list(col_indices)].astype(np.int16) + noise.b.astype(np.int16)).astype(np.int8),
        a_noise_seed,
    )

    wire = build_useful_wire_share_from_leaf_cvs(
        sigma=sigma,
        b_seed=b_seed,
        target_nbits=target_nbits,
        a_slice=a_committed[list(row_indices)],
        b_slice=b_t[list(col_indices)],
        a_audit_slice=a_committed[:audit_k],
        a_leaf_cvs=a_leaf_cvs,
        b_leaf_cvs=b_leaf_cvs,
        proof_m=proof_m,
        proof_n=proof_n,
        proof_k=k,
        row_indices=row_indices,
        col_indices=col_indices,
        audit_k=audit_k,
    )

    assert native_style_hash == wire.computed_hash
    assert wire.submission.claimed_hash == native_style_hash
    assert wire.submission.tile_row == row_indices[0]
    assert wire.submission.tile_col == col_indices[0]

    native_claimed_hash = bytes(range(32))
    wire_with_native_claim = build_useful_wire_share_from_leaf_cvs(
        sigma=sigma,
        b_seed=b_seed,
        target_nbits=target_nbits,
        a_slice=a_committed[list(row_indices)],
        b_slice=b_t[list(col_indices)],
        a_audit_slice=a_committed[:audit_k],
        a_leaf_cvs=a_leaf_cvs,
        b_leaf_cvs=b_leaf_cvs,
        proof_m=proof_m,
        proof_n=proof_n,
        proof_k=k,
        row_indices=row_indices,
        col_indices=col_indices,
        audit_k=audit_k,
        claimed_hash_override=native_claimed_hash,
    )

    assert wire_with_native_claim.computed_hash == native_claimed_hash
    assert wire_with_native_claim.submission.claimed_hash == native_claimed_hash


def test_native_01_noise_gen_is_deterministic():
    _, lib = _require_cuda_native()
    case = _fixed_native_case()

    first = _native_noise_outputs(
        lib,
        key_a=case.commit_a,
        key_b=case.commit_b,
        m=case.m,
        n=case.n,
        k=case.k,
        r=case.r,
    )
    second = _native_noise_outputs(
        lib,
        key_a=case.commit_a,
        key_b=case.commit_b,
        m=case.m,
        n=case.n,
        k=case.k,
        r=case.r,
    )

    for name in ("eal", "ear_r", "ear_k", "ebl_r", "ebl_k", "ebr"):
        assert torch.equal(first[name], second[name]), f"{name} changed for identical keys/shape"


def _forced_useful_native_case(lib, case):
    from akoya_vllm_miner.native.useful_capi import useful_gemm_adapted

    native_noise = _native_noise_outputs(
        lib,
        key_a=case.commit_a,
        key_b=case.commit_b,
        m=case.m,
        n=case.n,
        k=case.k,
        r=case.r,
    )
    a_tensor = torch.from_numpy(case.a).to(device="cuda", dtype=torch.int8).contiguous()
    b_tensor = torch.from_numpy(case.b).to(device="cuda", dtype=torch.int8).contiguous()
    bpeb, b_noise_tensors = _native_bpeb(
        lib,
        b_tensor=b_tensor,
        noise=native_noise,
        n=case.n,
        k=case.k,
        r=case.r,
    )
    context = AdapterContext(
        pool_id="pool",
        job_id="job",
        model_id="model",
        layer_id="layer",
        sigma=0,
        adapter_seed=b"\x00" * 32,
    )
    adapter = AdapterSpec(
        context=context,
        b_shape=(case.k, case.n),
        k_indices=(),
        deltas=np.zeros((0, case.n), dtype=np.int8),
    )
    result = useful_gemm_adapted(
        torch=torch,
        a=a_tensor,
        b_t=b_tensor,
        scale_a=torch.tensor(1.0, device="cuda"),
        scale_b=torch.tensor(1.0, device="cuda"),
        out_dtype=torch.float32,
        adapter_context=context,
        adapter=adapter,
        b_star_t_override=b_tensor,
        b_pow_t_override=bpeb,
        b_noise_tensors=b_noise_tensors,
        noise_rank=case.r,
        pow_key=case.commit_a,
        pow_target_words=(0xFFFFFFFF,) * 8,
        force_pow_hit=True,
    )
    return result, bpeb


def test_native_04af_workspace_iter_bpeb_matches_native_noise_factors():
    _, lib = _require_cuda_native()
    case = _fixed_native_case()
    result = _call_workspace_iter_capi(lib, case)
    b_np = result.b.detach().cpu().numpy().astype(np.int8)
    col_indices = case.col_indices
    ebr_cols = result.install_b_noise["ebr"].detach().cpu().numpy().astype(np.int8)[list(col_indices)]
    ebl_r = result.install_b_noise["ebl_r"].detach().cpu().numpy().astype(np.int8)
    native_noise_b = _apply_native_sparse_noise(ebr_cols, ebl_r)
    expected_bpeb = (
        b_np[list(col_indices)].astype(np.int16)
        + native_noise_b.astype(np.int16)
    ).clip(-128, 127).astype(np.int8)
    native_bpeb = (
        result.bpeb.index_select(0, torch.tensor(col_indices, device="cuda", dtype=torch.long))
        .detach()
        .cpu()
        .numpy()
        .astype(np.int8)
    )
    _assert_i8_arrays_equal("iter BpEB from native factors", native_bpeb, expected_bpeb)


def test_native_04af_r128_workspace_iter_bpeb_matches_native_noise_factors():
    _, lib = _require_cuda_native()
    case = _fixed_native_case(rank=128)
    result = _call_workspace_iter_capi(lib, case)
    b_np = result.b.detach().cpu().numpy().astype(np.int8)
    col_indices = case.col_indices
    ebr_cols = result.install_b_noise["ebr"].detach().cpu().numpy().astype(np.int8)[list(col_indices)]
    ebl_r = result.install_b_noise["ebl_r"].detach().cpu().numpy().astype(np.int8)
    native_noise_b = _apply_native_sparse_noise(ebr_cols, ebl_r)
    expected_bpeb = (
        b_np[list(col_indices)].astype(np.int16)
        + native_noise_b.astype(np.int16)
    ).clip(-128, 127).astype(np.int8)
    native_bpeb = (
        result.bpeb.index_select(0, torch.tensor(col_indices, device="cuda", dtype=torch.long))
        .detach()
        .cpu()
        .numpy()
        .astype(np.int8)
    )
    _assert_i8_arrays_equal("iter R128 BpEB from native factors", native_bpeb, expected_bpeb)


def test_native_04ah_workspace_iter_apea_matches_native_noise_factors():
    _, lib = _require_cuda_native()
    case = _fixed_native_case()
    result = _call_workspace_iter_capi(lib, case)
    a_np = result.a.detach().cpu().numpy().astype(np.int8)
    row_indices = case.row_indices
    eal_rows = result.eal.detach().cpu().numpy().astype(np.int8)[list(row_indices)]
    ear_r = result.ear_r.detach().cpu().numpy().astype(np.int8)
    native_noise_a = _apply_native_sparse_noise(eal_rows, ear_r)
    expected_ap_ea = (
        a_np[list(row_indices)].astype(np.int16)
        + native_noise_a.astype(np.int16)
    ).clip(-128, 127).astype(np.int8)
    native_ap_ea = (
        result.ap_ea.index_select(0, torch.tensor(row_indices, device="cuda", dtype=torch.long))
        .detach()
        .cpu()
        .numpy()
        .astype(np.int8)
    )
    _assert_i8_arrays_equal("iter ApEA from native factors", native_ap_ea, expected_ap_ea)


def test_native_04ah_r128_workspace_iter_apea_matches_native_noise_factors():
    _, lib = _require_cuda_native()
    case = _fixed_native_case(rank=128)
    result = _call_workspace_iter_capi(lib, case)
    a_np = result.a.detach().cpu().numpy().astype(np.int8)
    row_indices = case.row_indices
    eal_rows = result.eal.detach().cpu().numpy().astype(np.int8)[list(row_indices)]
    ear_r = result.ear_r.detach().cpu().numpy().astype(np.int8)
    native_noise_a = _apply_native_sparse_noise(eal_rows, ear_r)
    expected_ap_ea = (
        a_np[list(row_indices)].astype(np.int16)
        + native_noise_a.astype(np.int16)
    ).clip(-128, 127).astype(np.int8)
    native_ap_ea = (
        result.ap_ea.index_select(0, torch.tensor(row_indices, device="cuda", dtype=torch.long))
        .detach()
        .cpu()
        .numpy()
        .astype(np.int8)
    )
    _assert_i8_arrays_equal("iter R128 ApEA from native factors", native_ap_ea, expected_ap_ea)


def test_native_04a_plain_and_useful_match_without_native_prepare():
    _, lib = _require_cuda_native()
    case = _fixed_native_case()
    noise = _native_noise_outputs(
        lib,
        key_a=case.commit_a,
        key_b=case.commit_b,
        m=case.m,
        n=case.n,
        k=case.k,
        r=case.r,
    )
    a_tensor = torch.from_numpy(case.a).to(device="cuda", dtype=torch.int8).contiguous()
    b_tensor = torch.from_numpy(case.b).to(device="cuda", dtype=torch.int8).contiguous()
    bpeb, _ = _native_bpeb(lib, b_tensor=b_tensor, noise=noise, n=case.n, k=case.k, r=case.r)

    plain = _call_noisy_gemm_capi(
        lib,
        case,
        useful=False,
        native_prepare=False,
        a_tensor=a_tensor,
        b_tensor=b_tensor,
        bpeb=bpeb,
        noise=noise,
    )
    useful = _call_noisy_gemm_capi(
        lib,
        case,
        useful=True,
        native_prepare=False,
        a_tensor=a_tensor,
        b_tensor=b_tensor,
        bpeb=bpeb,
        noise=noise,
    )

    plain_ap_ea = plain.ap_ea.detach().cpu().numpy().astype(np.int8)
    useful_ap_ea = useful.ap_ea.detach().cpu().numpy().astype(np.int8)
    _assert_i8_arrays_equal("plain/useful ApEA", useful_ap_ea, plain_ap_ea)


def test_native_04b_useful_native_prepare_matches_manual_prepare():
    _, lib = _require_cuda_native()
    case = _fixed_native_case()
    a_tensor = torch.from_numpy(case.a).to(device="cuda", dtype=torch.int8).contiguous()
    b_tensor = torch.from_numpy(case.b).to(device="cuda", dtype=torch.int8).contiguous()

    from akoya_vllm_miner.native.tensor_hash import commitment_hash_from_roots, tensor_hash

    hash_a = tensor_hash(torch, a_tensor, case.job_key).root
    hash_b = tensor_hash(torch, b_tensor, case.job_key).root
    commits = commitment_hash_from_roots(torch, hash_a, hash_b, case.job_key)
    torch.cuda.current_stream().synchronize()
    commit_a = commits.commit_a.detach().cpu().numpy().tobytes()
    commit_b = commits.commit_b.detach().cpu().numpy().tobytes()
    manual_case = SimpleNamespace(**vars(case))
    manual_case.hash_a = hash_a.detach().cpu().numpy().tobytes()
    manual_case.commit_a = commit_a
    manual_case.commit_b = commit_b

    manual_noise = _native_noise_outputs(
        lib,
        key_a=manual_case.commit_a,
        key_b=manual_case.commit_b,
        m=manual_case.m,
        n=manual_case.n,
        k=manual_case.k,
        r=manual_case.r,
    )
    bpeb, _ = _native_bpeb(
        lib,
        b_tensor=b_tensor,
        noise=manual_noise,
        n=manual_case.n,
        k=manual_case.k,
        r=manual_case.r,
    )
    plain = _call_noisy_gemm_capi(
        lib,
        manual_case,
        useful=False,
        native_prepare=False,
        a_tensor=a_tensor,
        b_tensor=b_tensor,
        bpeb=bpeb,
        noise=manual_noise,
    )
    useful = _call_noisy_gemm_capi(
        lib,
        manual_case,
        useful=True,
        native_prepare=True,
        a_tensor=a_tensor,
        b_tensor=b_tensor,
        bpeb=bpeb,
        noise=manual_noise,
    )

    useful_hash_a = useful.a_hash.detach().cpu().numpy().tobytes()
    useful_commit_a = useful.commit_a.detach().cpu().numpy().tobytes()
    assert useful_hash_a == manual_case.hash_a
    assert useful_commit_a == manual_case.commit_a
    _assert_i8_arrays_equal(
        "native-prepare/plain ApEA",
        useful.ap_ea.detach().cpu().numpy().astype(np.int8),
        plain.ap_ea.detach().cpu().numpy().astype(np.int8),
    )


def test_real_useful_capi_native_hit_hash_matches_wire_share(monkeypatch):
    if os.getenv("AKOYA_RUN_CUDA_TESTS", "").lower() not in {"1", "true", "yes"}:
        pytest.skip("set AKOYA_RUN_CUDA_TESTS=1 to run native CUDA share construction test")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")

    from akoya_vllm_miner.runtime import useful_gemm

    monkeypatch.setenv("AKOYA_VLLM_DEBUG_VERIFY_NATIVE_HASH", "1")
    useful_gemm._B_HASH_CACHE.clear()
    job = WorkerJobSnapshot(
        job_id=b"\x11" * 16,
        sigma=b"\x22" * 32,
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
    runtime = _Runtime(job)
    real_useful_gemm_adapted = useful_gemm.useful_gemm_adapted
    captured = {}

    def force_native_hit(**kwargs):
        captured.update(
            {
                "pow_key_tensor": kwargs["pow_key_tensor"],
                "native_a_hash_tensor": kwargs["native_a_hash_tensor"],
                "native_b_hash_tensor": kwargs["native_b_hash_tensor"],
                "native_commit_b_tensor": kwargs["native_commit_b_tensor"],
                "native_job_key_tensor": kwargs["native_job_key_tensor"],
            }
        )
        kwargs["force_pow_hit"] = True
        result = real_useful_gemm_adapted(**kwargs)
        captured["native_result"] = result
        return result

    monkeypatch.setattr(useful_gemm, "get_worker_runtime", lambda: runtime)
    monkeypatch.setattr(useful_gemm, "useful_gemm_adapted", force_native_hit)

    generator = torch.Generator(device="cpu").manual_seed(1234)
    a = torch.randint(-64, 64, (127, 2048), generator=generator, dtype=torch.int16).to(
        device="cuda",
        dtype=torch.int8,
    )
    b = torch.randint(-64, 64, (2048, 2048), generator=generator, dtype=torch.int16).to(
        device="cuda",
        dtype=torch.int8,
    )

    useful_gemm.akoya_useful_gemm(
        torch=torch,
        a=a,
        b=b,
        scale_a=torch.tensor(1.0, device="cuda"),
        scale_b=torch.tensor(1.0, device="cuda"),
        out_dtype=torch.float32,
        layer=SimpleNamespace(prefix="model.layers.0.mlp.down_proj"),
    )

    assert len(runtime.offered) == 1
    candidate, _ = runtime.offered[0]
    wire = build_useful_wire_share_from_leaf_cvs(
        sigma=job.sigma,
        b_seed=job.pool_seed,
        target_nbits=job.target_nbits,
        a_slice=candidate.a_matrix,
        b_slice=candidate.b_t,
        a_audit_slice=candidate.a_audit_slice,
        a_leaf_cvs=candidate.a_leaf_cvs,
        b_leaf_cvs=candidate.b_leaf_cvs,
        proof_m=candidate.proof_m,
        proof_n=candidate.proof_n,
        proof_k=candidate.proof_k,
        row_indices=candidate.row_indices,
        col_indices=candidate.col_indices,
        audit_k=job.audit_k,
    )
    native_hash_a = captured["native_a_hash_tensor"].detach().cpu().numpy().astype(np.uint8).tobytes()
    native_hash_b = captured["native_b_hash_tensor"].detach().cpu().numpy().astype(np.uint8).tobytes()
    native_pow_key = captured["pow_key_tensor"].detach().cpu().numpy().astype(np.uint8).tobytes()
    native_commit_b = captured["native_commit_b_tensor"].detach().cpu().numpy().astype(np.uint8).tobytes()
    config = config_from_indices(
        common_dim=candidate.proof_k,
        rank=64,
        row_indices=candidate.row_indices,
        col_indices=candidate.col_indices,
    )
    job_key = blake3_digest(job.sigma + config.to_bytes())
    expected_commit_b = blake3_digest(job_key + wire.hash_b)
    expected_pow_key = blake3_digest(expected_commit_b + wire.hash_a)

    assert native_hash_a == wire.hash_a
    assert native_hash_b == wire.hash_b
    assert native_commit_b == expected_commit_b
    assert native_pow_key == expected_pow_key
    b_noise_seed = expected_commit_b
    a_noise_seed = expected_pow_key
    expected_noise = compute_noise_for_indices(
        k=candidate.proof_k,
        rank=64,
        seeds=(b_noise_seed, a_noise_seed),
        a_row_indices=candidate.row_indices,
        b_col_indices=candidate.col_indices,
    )
    expected_ap_ea = (
        candidate.a_matrix.astype(np.int16) + expected_noise.a.astype(np.int16)
    ).astype(np.int8)
    expected_bpeb = (
        candidate.b_t.astype(np.int16) + expected_noise.b.astype(np.int16)
    ).astype(np.int8)
    native_result = captured["native_result"]
    row_index_tensor = torch.tensor(candidate.row_indices, device="cuda", dtype=torch.long)
    col_index_tensor = torch.tensor(candidate.col_indices, device="cuda", dtype=torch.long)
    native_ap_ea = (
        native_result.ap_ea.index_select(0, row_index_tensor)
        .detach()
        .cpu()
        .numpy()
        .astype(np.int8)
    )
    native_bpeb = (
        native_result.b_pow_t.index_select(0, col_index_tensor)
        .detach()
        .cpu()
        .numpy()
        .astype(np.int8)
    )

    assert native_ap_ea.tolist() == expected_ap_ea.tolist()
    assert native_bpeb.tolist() == expected_bpeb.tolist()

    assert wire.submission.claimed_hash == wire.computed_hash
    if candidate.native_data_hash is not None:
        assert len(candidate.native_data_hash) == 32


@pytest.mark.parametrize(
    ("layer_id", "m", "n", "k"),
    [
        ("model.layers.0.self_attn.qkv_proj", 64, 2560, 2048),
        ("model.layers.0.self_attn.o_proj", 64, 2048, 2048),
        ("model.layers.0.mlp.gate_up_proj", 64, 11264, 2048),
        ("model.layers.0.mlp.down_proj", 64, 2048, 5632),
    ],
)
def test_real_runtime_useful_gemm_tinyllama_shapes_match_reference_output(
    monkeypatch,
    layer_id,
    m,
    n,
    k,
):
    if os.getenv("AKOYA_RUN_CUDA_TESTS", "").lower() not in {"1", "true", "yes"}:
        pytest.skip("set AKOYA_RUN_CUDA_TESTS=1 to run native CUDA runtime output test")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")

    from akoya_vllm_miner.runtime import useful_gemm

    monkeypatch.setenv("AKOYA_VLLM_B_HASH_CACHE", "auto")
    monkeypatch.setenv("AKOYA_VLLM_SYNC_NATIVE_SIGNAL", "1")
    monkeypatch.delenv("AKOYA_VLLM_DEBUG_VERIFY_NATIVE_HASH", raising=False)
    useful_gemm._B_HASH_CACHE.clear()
    job = WorkerJobSnapshot(
        job_id=b"\x11" * 16,
        sigma=b"\x22" * 32,
        target_nbits=0,
        network_target_nbits=0,
        block_height=1,
        pool_seed=b"\x33" * 32,
        audit_k=1,
        adapter_seed=b"\x44" * 32,
        adapter_version=1,
        adapter_q=8,
        pool_id=b"\x55" * 32,
    )
    runtime = _Runtime(job)
    monkeypatch.setattr(useful_gemm, "get_worker_runtime", lambda: runtime)

    generator = torch.Generator(device="cpu").manual_seed(202606104)
    a = torch.randint(-63, 64, (m, k), generator=generator, dtype=torch.int16).to(
        device="cuda",
        dtype=torch.int8,
    )
    b = torch.randint(-63, 64, (n, k), generator=generator, dtype=torch.int16).to(
        device="cuda",
        dtype=torch.int8,
    )
    scale_a = torch.ones((m,), device="cuda")
    scale_b = torch.ones((n,), device="cuda")

    result = useful_gemm.akoya_useful_gemm(
        torch=torch,
        a=a,
        b=b,
        scale_a=scale_a,
        scale_b=scale_b,
        out_dtype=torch.bfloat16,
        layer=SimpleNamespace(prefix=layer_id),
    )

    assert result is not None
    torch.cuda.current_stream().synchronize()
    sample_cols = np.unique(np.array([0, min(n - 1, n // 3), min(n - 1, n // 2), n - 1]))
    a_cpu = a.detach().cpu().numpy().astype(np.int32)
    b_cpu = b.detach().cpu().numpy().astype(np.int32)
    expected_np = a_cpu @ b_cpu[sample_cols].T
    expected = (
        torch.from_numpy(expected_np)
        .to(device="cuda", dtype=torch.bfloat16)
        .cpu()
        .to(torch.float32)
        .numpy()
    )
    result_np = result.detach().cpu().to(torch.float32).numpy()[:, sample_cols]

    assert result.shape == (m, n)
    np.testing.assert_array_equal(result_np, expected)
    assert runtime.offered == []


def test_native_hash_recheck_is_debug_only_by_default(monkeypatch):
    from akoya_vllm_miner.runtime import useful_gemm

    monkeypatch.delenv("AKOYA_VLLM_DEBUG_VERIFY_NATIVE_HASH", raising=False)

    assert useful_gemm._debug_native_hash_verify_enabled() is False


def test_native_hash_recheck_can_be_enabled_for_diagnostics(monkeypatch):
    from akoya_vllm_miner.runtime import useful_gemm

    monkeypatch.setenv("AKOYA_VLLM_DEBUG_VERIFY_NATIVE_HASH", "1")

    assert useful_gemm._debug_native_hash_verify_enabled() is True


def test_useful_gemm_installs_pow_context_and_does_not_queue_without_native_signal(monkeypatch):
    from akoya_vllm_miner.runtime import useful_gemm

    useful_gemm._B_HASH_CACHE.clear()
    job = _job()
    runtime = _Runtime(job)
    captured = {}

    def fake_useful_gemm_adapted(**kwargs):
        captured.update(kwargs)
        a = kwargs["a"]
        b_t = kwargs["b_t"]
        return SimpleNamespace(
            scaled=torch.zeros((a.shape[0], b_t.shape[0]), dtype=kwargs["out_dtype"]),
            adapter=_fake_adapter(b_t.shape[1], b_t.shape[0]),
            ap_ea=a,
            native_pow_signal=False,
            row_indices=(),
            col_indices=(),
            tile_row=-1,
            tile_col=-1,
            native_library="fake",
            target_words=(),
        )

    monkeypatch.setattr(useful_gemm, "get_worker_runtime", lambda: runtime)
    monkeypatch.setattr(useful_gemm, "useful_gemm_adapted", fake_useful_gemm_adapted)

    a = torch.arange(26 * 2048, dtype=torch.int32).remainder(127).to(torch.int8).reshape(26, 2048)
    b = torch.zeros((2560, 2048), dtype=torch.int8)
    result = useful_gemm.akoya_useful_gemm(
        torch=torch,
        a=a,
        b=b,
        scale_a=torch.tensor(1.0),
        scale_b=torch.tensor(1.0),
        out_dtype=torch.float32,
        layer=SimpleNamespace(prefix="model.layers.0.mlp.down_proj"),
    )

    native_a = captured["a"]
    share_a = a.numpy().astype(np.int8).copy()
    b_star_t = captured["b_star_t_override"].numpy().astype(np.int8).copy()
    row_indices, col_indices = choose_useful_tile_indices(
        a_rows_with_challenge=1 + int(share_a.shape[0]),
        n=int(b_star_t.shape[0]),
        k=2048,
    )
    expected = build_useful_pow_context(
        sigma=job.sigma,
        b_seed=job.pool_seed,
        target_nbits=job.target_nbits,
        a_matrix=share_a,
        b_t=b_star_t,
        row_indices=row_indices,
        col_indices=col_indices,
    )
    expected_config = config_from_indices(
        common_dim=2048,
        rank=useful_gemm.WIRE_RANK,
        row_indices=row_indices,
        col_indices=col_indices,
    )

    assert result.shape == (26, 2560)
    assert native_a.shape == (128, 2048)
    assert np.array_equal(native_a[0].numpy(), generate_a_challenge_rows(job.pool_seed, 2048)[0])
    assert torch.equal(native_a[1 : 1 + a.shape[0]], a)
    assert bool(torch.all(native_a[1 + a.shape[0] :] == 0))
    assert captured["adapter"] is not None
    assert captured["b_star_t_override"] is not None
    assert captured["pow_target_words"] == expected.target_words
    assert captured["pow_key"] is None
    assert captured["pow_key_tensor"] is not None
    assert captured["native_job_key"] == expected.job_key
    assert captured["native_pool_seed"] == job.pool_seed
    assert captured["native_config_bytes"] == expected_config.to_bytes()
    assert captured["native_audit_k"] == max(1, int(job.audit_k or 1))
    assert captured["native_b_hash_tensor"] is not None
    assert captured["native_b_leaf_cvs_tensor"] is not None
    expected_roots_blocks = (
        max(int(native_a.numel()), int(b.numel())) + useful_gemm.TENSOR_HASH_THREADS * useful_gemm.LEAF_SIZE - 1
    ) // (useful_gemm.TENSOR_HASH_THREADS * useful_gemm.LEAF_SIZE)
    assert captured["native_hash_roots_tensor"].numel() == expected_roots_blocks * 32
    assert runtime.offered == []


def test_useful_gemm_skips_zero_correction_for_identity_adapter(monkeypatch):
    from akoya_vllm_miner.runtime import useful_gemm

    useful_gemm._B_HASH_CACHE.clear()
    job = _job()
    runtime = _Runtime(job)
    captured = {}

    def fake_useful_gemm_adapted(**kwargs):
        a = kwargs["a"]
        b_t = kwargs["b_t"]
        scaled = torch.arange(
            a.shape[0] * b_t.shape[0],
            dtype=kwargs["out_dtype"],
        ).reshape(a.shape[0], b_t.shape[0])
        captured["scaled"] = scaled
        captured["native_m"] = a.shape[0]
        return SimpleNamespace(
            scaled=scaled,
            adapter=_identity_adapter(b_t.shape[1], b_t.shape[0]),
            ap_ea=a,
            native_pow_signal=False,
            row_indices=(),
            col_indices=(),
            tile_row=-1,
            tile_col=-1,
            native_library="fake",
            target_words=(),
            b_hash_cache_stats={"mode": "bhash", "hits": 0, "misses": 0, "entries": 0, "bytes": 0},
        )

    monkeypatch.setattr(useful_gemm, "get_worker_runtime", lambda: runtime)
    monkeypatch.setattr(useful_gemm, "useful_gemm_adapted", fake_useful_gemm_adapted)
    monkeypatch.setattr(
        useful_gemm,
        "_torch_correction",
        lambda *_, **__: (_ for _ in ()).throw(AssertionError("identity adapter correction is a no-op")),
    )

    a = torch.ones((26, 2048), dtype=torch.int8)
    b = torch.zeros((2560, 2048), dtype=torch.int8)
    result = useful_gemm.akoya_useful_gemm(
        torch=torch,
        a=a,
        b=b,
        scale_a=torch.tensor(1.0),
        scale_b=torch.tensor(1.0),
        out_dtype=torch.float32,
        layer=SimpleNamespace(prefix="model.layers.0.mlp.down_proj"),
    )

    assert result is not None
    torch.testing.assert_close(result, captured["scaled"][1:27, :])
    assert runtime.offered == []


def test_useful_gemm_returns_none_when_no_job(monkeypatch):
    from akoya_vllm_miner.runtime import useful_gemm

    monkeypatch.setattr(useful_gemm, "get_worker_runtime", lambda: None)

    result = useful_gemm.akoya_useful_gemm(
        torch=torch,
        a=torch.ones((26, 2048), dtype=torch.int8),
        b=torch.zeros((2560, 2048), dtype=torch.int8),
        scale_a=torch.tensor(1.0),
        scale_b=torch.tensor(1.0),
        out_dtype=torch.float32,
        layer=SimpleNamespace(prefix="model.layers.0.mlp.down_proj"),
    )

    assert result is None


def test_useful_gemm_skips_pre_ready_profile_work_when_mining_paused(monkeypatch):
    from akoya_vllm_miner.runtime import useful_gemm

    runtime = _Runtime(_job(), mining_enabled=False)
    monkeypatch.setattr(useful_gemm, "get_worker_runtime", lambda: runtime)
    monkeypatch.setattr(
        useful_gemm,
        "useful_gemm_adapted",
        lambda **_: (_ for _ in ()).throw(AssertionError("native useful GEMM should not launch")),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    result = useful_gemm.akoya_useful_gemm(
        torch=torch,
        a=torch.ones((26, 2048), dtype=torch.int8),
        b=torch.zeros((2560, 2048), dtype=torch.int8),
        scale_a=torch.tensor(1.0),
        scale_b=torch.tensor(1.0),
        out_dtype=torch.float32,
        layer=SimpleNamespace(prefix="model.layers.0.mlp.down_proj"),
    )

    assert result is None
    assert runtime.offered == []


def test_useful_gemm_runtime_shape_gate_blocks_small_profile_shape(monkeypatch):
    from akoya_vllm_miner.runtime import useful_gemm

    monkeypatch.setenv("AKOYA_VLLM_MIN_GEMM_M", "1024")
    monkeypatch.setenv("AKOYA_VLLM_MIN_GEMM_N", "1024")
    monkeypatch.setenv("AKOYA_VLLM_MIN_GEMM_K", "1024")
    monkeypatch.setenv("AKOYA_VLLM_MIN_TILES", "8192")

    runtime = _Runtime(_job())
    monkeypatch.setattr(useful_gemm, "get_worker_runtime", lambda: runtime)
    monkeypatch.setattr(
        useful_gemm,
        "useful_gemm_adapted",
        lambda **_: (_ for _ in ()).throw(AssertionError("native useful GEMM should not launch")),
    )

    result = useful_gemm.akoya_useful_gemm(
        torch=torch,
        a=torch.ones((512, 2048), dtype=torch.int8),
        b=torch.zeros((11264, 2048), dtype=torch.int8),
        scale_a=torch.tensor(1.0),
        scale_b=torch.tensor(1.0),
        out_dtype=torch.float32,
        layer=SimpleNamespace(prefix="model.layers.0.mlp.gate_up_proj"),
    )

    assert result is None
    assert runtime.offered == []


def test_useful_gemm_queues_candidate_only_when_native_signal_fires(monkeypatch):
    from akoya_vllm_miner.runtime import useful_gemm

    useful_gemm._B_HASH_CACHE.clear()
    job = _job()
    runtime = _Runtime(job)

    def fake_useful_gemm_adapted(**kwargs):
        a = kwargs["a"]
        b_t = kwargs["b_t"]
        return SimpleNamespace(
            scaled=torch.zeros((a.shape[0], b_t.shape[0]), dtype=kwargs["out_dtype"]),
            adapter=_fake_adapter(b_t.shape[1], b_t.shape[0]),
            ap_ea=a,
            native_pow_signal=True,
            row_indices=(0, 1),
            col_indices=tuple(range(16)),
            tile_row=0,
            tile_col=0,
            native_library="fake",
            target_words=kwargs["pow_target_words"],
        )

    monkeypatch.setattr(useful_gemm, "get_worker_runtime", lambda: runtime)
    monkeypatch.setattr(useful_gemm, "useful_gemm_adapted", fake_useful_gemm_adapted)

    a = torch.ones((26, 2048), dtype=torch.int8)
    b = torch.zeros((2560, 2048), dtype=torch.int8)
    useful_gemm.akoya_useful_gemm(
        torch=torch,
        a=a,
        b=b,
        scale_a=torch.tensor(1.0),
        scale_b=torch.tensor(1.0),
        out_dtype=torch.float32,
        layer=SimpleNamespace(prefix="model.layers.0.mlp.down_proj"),
    )

    assert len(runtime.offered) == 1
    candidate, candidate_job = runtime.offered[0]
    assert candidate_job is job
    assert candidate.native_pow_signal is True
    assert candidate.row_indices == (0, 1)
    assert candidate.col_indices == tuple(range(16))
    assert candidate.native_tile_row == 0
    assert candidate.native_tile_col == 0
    assert candidate.a_matrix.shape == (26, 2048)
    assert np.array_equal(candidate.a_matrix[:26], a.numpy())


def test_useful_gemm_queues_native_signal_without_challenge_row(monkeypatch):
    from akoya_vllm_miner.runtime import useful_gemm

    useful_gemm._B_HASH_CACHE.clear()
    job = _job()
    runtime = _Runtime(job)

    def fake_useful_gemm_adapted(**kwargs):
        a = kwargs["a"]
        b_t = kwargs["b_t"]
        return SimpleNamespace(
            scaled=torch.zeros((a.shape[0], b_t.shape[0]), dtype=kwargs["out_dtype"]),
            adapter=_fake_adapter(b_t.shape[1], b_t.shape[0]),
            ap_ea=a,
            native_pow_signal=True,
            row_indices=(2, 3),
            col_indices=tuple(range(16)),
            tile_row=2,
            tile_col=0,
            native_library="fake",
            target_words=kwargs["pow_target_words"],
        )

    monkeypatch.setattr(useful_gemm, "get_worker_runtime", lambda: runtime)
    monkeypatch.setattr(useful_gemm, "useful_gemm_adapted", fake_useful_gemm_adapted)

    useful_gemm.akoya_useful_gemm(
        torch=torch,
        a=torch.ones((26, 2048), dtype=torch.int8),
        b=torch.zeros((2560, 2048), dtype=torch.int8),
        scale_a=torch.tensor(1.0),
        scale_b=torch.tensor(1.0),
        out_dtype=torch.float32,
        layer=SimpleNamespace(prefix="model.layers.0.mlp.down_proj"),
    )

    assert len(runtime.offered) == 1
    candidate, _ = runtime.offered[0]
    assert candidate.row_indices == (2, 3)


def test_useful_gemm_defers_pending_native_signal_to_poller(monkeypatch):
    from akoya_vllm_miner.runtime import useful_gemm

    useful_gemm._B_HASH_CACHE.clear()
    job = _job()
    runtime = _Runtime(job)
    queued = []

    def fake_useful_gemm_adapted(**kwargs):
        a = kwargs["a"]
        b_t = kwargs["b_t"]
        return SimpleNamespace(
            scaled=torch.zeros((a.shape[0], b_t.shape[0]), dtype=kwargs["out_dtype"]),
            adapter=_fake_adapter(b_t.shape[1], b_t.shape[0]),
            ap_ea=a,
            native_pow_signal=False,
            row_indices=(),
            col_indices=(),
            tile_row=-1,
            tile_col=-1,
            native_library="fake",
            target_words=(),
            signal_event=object(),
            signal_header_tensor=torch.zeros((128,), dtype=torch.uint8),
        )

    monkeypatch.setattr(useful_gemm, "get_worker_runtime", lambda: runtime)
    monkeypatch.setattr(useful_gemm, "useful_gemm_adapted", fake_useful_gemm_adapted)
    monkeypatch.setattr(useful_gemm, "_enqueue_pending_signal", lambda pending: queued.append(pending))

    useful_gemm.akoya_useful_gemm(
        torch=torch,
        a=torch.ones((26, 2048), dtype=torch.int8),
        b=torch.zeros((2560, 2048), dtype=torch.int8),
        scale_a=torch.tensor(1.0),
        scale_b=torch.tensor(1.0),
        out_dtype=torch.float32,
        layer=SimpleNamespace(prefix="model.layers.0.mlp.down_proj"),
    )

    assert len(queued) == 1
    assert queued[0].job is job
    assert queued[0].runtime is runtime
    assert runtime.offered == []


def test_graph_persistent_poller_keeps_empty_poll_registered(monkeypatch):
    from akoya_vllm_miner.runtime import useful_gemm

    events = []
    job = _job()
    runtime = _Runtime(job)
    pow_context = useful_gemm._NativePowContext(
        target_words=(0xFFFFFFFF,) * 8,
        target_tensor=None,
        pow_key=b"\x00" * 32,
        pow_key_tensor=None,
        job_key=b"\x01" * 32,
        target_bound=(1 << 256) - 1,
    )
    pending = useful_gemm._PendingNativeSignal(
        torch=torch,
        runtime=runtime,
        job=job,
        native=SimpleNamespace(
            signal_poller=lambda: b"",
            graph_signal_persistent=True,
            slot=object(),
        ),
        pow_context=pow_context,
        a_native=torch.zeros((2, 2048), dtype=torch.int8),
        a_committed=torch.zeros((2, 2048), dtype=torch.int8),
        a_for_share=torch.zeros((2, 2048), dtype=torch.int8),
        layer_cache=SimpleNamespace(),
        audit_k=1,
        k=2048,
        n=2560,
        payable_m=2,
        committed_m=2,
        native_m=128,
        a_shape=(2, 2048),
        b_shape=(2560, 2048),
        layer_id="model.layers.0.self_attn.qkv_proj",
        persistent=True,
    )

    monkeypatch.setattr(useful_gemm, "emit_probe", lambda event, **payload: events.append(event))

    assert useful_gemm._finalize_pending_signal(pending) is True
    assert events == []
    assert runtime.offered == []


def test_graph_persistent_poller_discards_capture_signal_while_mining_paused(monkeypatch):
    from akoya_vllm_miner.runtime import useful_gemm

    events = []
    releases = []
    job = _job()
    runtime = _Runtime(job, share_submission_enabled=False)
    pow_context = useful_gemm._NativePowContext(
        target_words=(0xFFFFFFFF,) * 8,
        target_tensor=None,
        pow_key=b"\x00" * 32,
        pow_key_tensor=None,
        job_key=b"\x01" * 32,
        target_bound=(1 << 256) - 1,
    )
    class _Slot:
        def release(self):
            releases.append(True)

    pending = useful_gemm._PendingNativeSignal(
        torch=torch,
        runtime=runtime,
        job=job,
        native=SimpleNamespace(
            signal_poller=lambda: b"non-empty",
            graph_signal_persistent=True,
            slot=_Slot(),
        ),
        pow_context=pow_context,
        a_native=torch.zeros((2, 2048), dtype=torch.int8),
        a_committed=torch.zeros((2, 2048), dtype=torch.int8),
        a_for_share=torch.zeros((2, 2048), dtype=torch.int8),
        layer_cache=SimpleNamespace(),
        audit_k=1,
        k=2048,
        n=2560,
        payable_m=2,
        committed_m=2,
        native_m=128,
        a_shape=(2, 2048),
        b_shape=(2560, 2048),
        layer_id="model.layers.0.self_attn.qkv_proj",
        persistent=True,
    )

    monkeypatch.setattr(useful_gemm, "emit_probe", lambda event, **payload: events.append(event))
    monkeypatch.setattr(useful_gemm, "_PAUSED_SIGNAL_LOGGED", False)
    monkeypatch.setattr(
        useful_gemm,
        "extract_triggered_tile",
        lambda _: SimpleNamespace(row_indices=(0, 1), col_indices=tuple(range(16))),
    )
    monkeypatch.setattr(
        useful_gemm,
        "_submit_native_tile_candidate",
        lambda **_: (_ for _ in ()).throw(AssertionError("paused mining must not submit")),
    )

    assert useful_gemm._finalize_pending_signal(pending) is True
    assert "useful_gemm_signal_discarded_mining_paused" in events
    assert runtime.offered == []
    assert releases == [True]


def test_refresh_native_dense_useful_jobs_updates_existing_graph_slots(monkeypatch):
    from akoya_vllm_miner.runtime import useful_gemm

    calls = []
    slot_config = config_from_indices(
        common_dim=4096,
        rank=64,
        row_indices=(32, 40),
        col_indices=(2048, 2049, 2056, 2057),
    )

    class _Slot:
        m = 1024
        n = 28672
        k = 4096
        r = 64

        @property
        def current_config_bytes(self):
            return slot_config.to_bytes()

        def update_job(self, **kwargs):
            calls.append(kwargs)

    monkeypatch.setattr(useful_gemm, "iter_useful_graph_op_slots", lambda: [_Slot()])
    monkeypatch.setattr(useful_gemm, "_is_current_stream_capturing", lambda _: False)

    job = _job()
    useful_gemm.refresh_native_dense_useful_jobs(job)

    assert len(calls) == 1
    assert calls[0]["job_key"] == blake3_digest(job.sigma + slot_config.to_bytes())
    assert calls[0]["pool_seed"] == job.pool_seed
    assert calls[0]["config_bytes"] == slot_config.to_bytes()
    assert calls[0]["audit_k"] == 1


def test_graph_persistent_finalizer_uses_current_job_context(monkeypatch):
    from akoya_vllm_miner.runtime import useful_gemm

    capture_job = _job()
    current_job = WorkerJobSnapshot(
        job_id=b"\xaa" * 16,
        sigma=b"\xbb" * 32,
        target_nbits=0x1B010000,
        network_target_nbits=0x1D00FFFF,
        block_height=2,
        pool_seed=b"\xcc" * 32,
        audit_k=3,
        adapter_seed=b"\xdd" * 32,
        adapter_version=1,
        adapter_q=8,
        pool_id=b"\xee" * 32,
    )
    runtime = _Runtime(current_job)
    config = config_from_indices(
        common_dim=2048,
        rank=64,
        row_indices=DEFAULT_ROW_INDICES,
        col_indices=DEFAULT_COL_INDICES,
    )
    stale_pow = useful_gemm._NativePowContext(
        target_words=(1,) * 8,
        target_tensor=None,
        pow_key=b"\x01" * 32,
        pow_key_tensor=None,
        job_key=b"\x02" * 32,
        target_bound=1,
    )
    refreshed_pow = useful_gemm._NativePowContext(
        target_words=(0xFFFFFFFF,) * 8,
        target_tensor=None,
        pow_key=b"\x03" * 32,
        pow_key_tensor=None,
        job_key=blake3_digest(current_job.sigma + config.to_bytes()),
        target_bound=(1 << 256) - 1,
    )
    stale_cache = SimpleNamespace(
        config=config,
        job_key=b"\x04" * 32,
        b_t_tensor=torch.zeros((2560, 2048), dtype=torch.int8),
    )
    refreshed_cache = SimpleNamespace(
        config=config,
        job_key=refreshed_pow.job_key,
        b_t_tensor=stale_cache.b_t_tensor,
    )
    captured = {}

    monkeypatch.setattr(useful_gemm, "_get_layer_cache", lambda *args, **kwargs: refreshed_cache)
    monkeypatch.setattr(useful_gemm, "_build_pow_context", lambda *args, **kwargs: refreshed_pow)
    monkeypatch.setattr(useful_gemm, "emit_probe", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        useful_gemm,
        "extract_triggered_tile",
        lambda _: SimpleNamespace(
            row_indices=DEFAULT_ROW_INDICES,
            col_indices=DEFAULT_COL_INDICES,
            target_words=refreshed_pow.target_words,
            tile_row=0,
            tile_col=0,
            register_pairs=(),
            num_registers=0,
            claimed_hash=b"",
        ),
    )
    monkeypatch.setattr(
        useful_gemm,
        "_submit_native_tile_candidate",
        lambda **kwargs: captured.update(kwargs),
    )

    pending = useful_gemm._PendingNativeSignal(
        torch=torch,
        runtime=runtime,
        job=capture_job,
        native=SimpleNamespace(
            signal_poller=lambda: b"non-empty",
            graph_signal_persistent=True,
            slot=object(),
        ),
        pow_context=stale_pow,
        a_native=torch.zeros((128, 2048), dtype=torch.int8),
        a_committed=torch.zeros((128, 2048), dtype=torch.int8),
        a_for_share=torch.zeros((127, 2048), dtype=torch.int8),
        layer_cache=stale_cache,
        audit_k=1,
        k=2048,
        n=2560,
        payable_m=128,
        committed_m=128,
        native_m=128,
        a_shape=(127, 2048),
        b_shape=(2560, 2048),
        layer_id="model.layers.0.mlp.gate_up_proj",
        persistent=True,
    )

    assert useful_gemm._finalize_pending_signal(pending) is True
    assert captured["job"] is current_job
    assert captured["pow_context"] is refreshed_pow
    assert captured["layer_cache"] is refreshed_cache
    assert captured["audit_k"] == 3


def test_nonpersistent_empty_signal_is_normal_no_share(monkeypatch):
    from akoya_vllm_miner.runtime import useful_gemm

    events = []
    job = _job()
    runtime = _Runtime(job)
    pow_context = useful_gemm._NativePowContext(
        target_words=(0xFFFFFFFF,) * 8,
        target_tensor=None,
        pow_key=b"\x00" * 32,
        pow_key_tensor=None,
        job_key=b"\x01" * 32,
        target_bound=(1 << 256) - 1,
    )
    pending = useful_gemm._PendingNativeSignal(
        torch=torch,
        runtime=runtime,
        job=job,
        native=SimpleNamespace(signal_poller=lambda: b"", slot=None),
        pow_context=pow_context,
        a_native=torch.zeros((2, 2048), dtype=torch.int8),
        a_committed=torch.zeros((2, 2048), dtype=torch.int8),
        a_for_share=torch.zeros((2, 2048), dtype=torch.int8),
        layer_cache=SimpleNamespace(),
        audit_k=1,
        k=2048,
        n=2560,
        payable_m=2,
        committed_m=2,
        native_m=128,
        a_shape=(2, 2048),
        b_shape=(2560, 2048),
        layer_id="model.layers.0.self_attn.qkv_proj",
        persistent=False,
    )

    monkeypatch.setattr(useful_gemm, "emit_probe", lambda event, **payload: events.append(event))

    assert useful_gemm._finalize_pending_signal(pending) is False
    assert events == ["useful_gemm_no_native_share"]
    assert runtime.offered == []


def test_useful_skip_stats_are_aggregated(monkeypatch):
    from akoya_vllm_miner.runtime import useful_gemm

    events = []
    ticks = iter([100.2, 101.3, 101.3])
    monkeypatch.setenv("AKOYA_VLLM_STATS_INTERVAL_SEC", "1.0")
    monkeypatch.setattr(useful_gemm, "emit_probe", lambda event, **payload: events.append((event, payload)))
    monkeypatch.setattr(useful_gemm.time, "monotonic", lambda: next(ticks))
    useful_gemm._SKIP_STATS_STARTED_AT = 100.0
    useful_gemm._SKIP_STATS_TOTAL = 0
    useful_gemm._SKIP_STATS_BY_REASON = {}
    useful_gemm._SKIP_STATS_BY_SHAPE = {}

    useful_gemm._emit_useful_skip(
        "useful_gemm_fallback_no_config",
        m=2,
        native_m=128,
        n=2560,
        k=2048,
        reason="native NVIDIA proof pattern is outside proof dimensions",
    )
    useful_gemm._emit_useful_skip(
        "useful_gemm_fallback_no_config",
        m=3,
        native_m=128,
        n=2560,
        k=2048,
        reason="native NVIDIA proof pattern is outside proof dimensions",
    )

    assert [event for event, _ in events] == [
        "useful_gemm_fallback_no_config",
        "useful_gemm_fallback_no_config",
        "useful_gemm_skip_stats",
    ]
    stats = events[-1][1]
    assert stats["skipped"] == 2
    assert stats["by_reason"] == {"native NVIDIA proof pattern is outside proof dimensions": 2}
    assert stats["by_shape"] == {
        "m=2,native_m=128,n=2560,k=2048": 1,
        "m=3,native_m=128,n=2560,k=2048": 1,
    }


def test_useful_gemm_reuses_native_b_output_buffers_for_no_hit_calls(monkeypatch):
    from akoya_vllm_miner.runtime import useful_gemm

    useful_gemm._B_HASH_CACHE.clear()
    job = _job()
    runtime = _Runtime(job)
    captured = []

    def fake_useful_gemm_adapted(**kwargs):
        captured.append(kwargs)
        a = kwargs["a"]
        b_t = kwargs["b_t"]
        return SimpleNamespace(
            scaled=torch.zeros((a.shape[0], b_t.shape[0]), dtype=kwargs["out_dtype"]),
            adapter=kwargs["adapter"],
            ap_ea=a,
            native_pow_signal=False,
            row_indices=(),
            col_indices=(),
            tile_row=-1,
            tile_col=-1,
            native_library="fake",
            target_words=(),
            b_hash_cache_stats={"mode": "bhash", "hits": 1, "misses": 1, "entries": 1, "bytes": 128},
        )

    monkeypatch.setattr(useful_gemm, "get_worker_runtime", lambda: runtime)
    monkeypatch.setattr(useful_gemm, "useful_gemm_adapted", fake_useful_gemm_adapted)

    a = torch.ones((26, 2048), dtype=torch.int8)
    b = torch.zeros((2560, 2048), dtype=torch.int8)
    for _ in range(2):
        useful_gemm.akoya_useful_gemm(
            torch=torch,
            a=a,
            b=b,
            scale_a=torch.tensor(1.0),
            scale_b=torch.tensor(1.0),
            out_dtype=torch.float32,
            layer=SimpleNamespace(prefix="model.layers.0.mlp.down_proj"),
        )

    assert len(captured) == 2
    assert captured[0]["native_b_hash_tensor"] is captured[1]["native_b_hash_tensor"]
    assert captured[0]["native_b_leaf_cvs_tensor"] is captured[1]["native_b_leaf_cvs_tensor"]
    assert captured[0]["native_job_key_tensor"] is captured[1]["native_job_key_tensor"]
    assert "b_pow_t_override" not in captured[0]
    assert "b_noise_tensors" not in captured[0]
    assert runtime.offered == []


def test_pow_context_can_reuse_cached_hash_b():
    a = np.zeros((255, 2048), dtype=np.int8)
    b_t = np.zeros((2560, 2048), dtype=np.int8)
    commitment = build_useful_b_commitment(sigma=b"\x22" * 32, b_t=b_t, k=2048)

    expected = build_useful_pow_context(
        sigma=b"\x22" * 32,
        b_seed=b"\x33" * 32,
        target_nbits=0x207FFFFF,
        a_matrix=a,
        b_t=b_t,
    )
    reused = build_useful_pow_context_from_hash_b(
        sigma=b"\x22" * 32,
        b_seed=b"\x33" * 32,
        target_nbits=0x207FFFFF,
        a_matrix=a,
        hash_b=commitment.hash_b,
        n=commitment.n,
    )

    assert reused.hash_b == expected.hash_b
    assert reused.pow_key == expected.pow_key
    assert reused.target_words == expected.target_words


def test_pow_tensor_cache_reuses_larger_allocation_during_cuda_graph_capture(monkeypatch):
    from akoya_vllm_miner.runtime import useful_gemm

    class _FakeCuda:
        capturing = False

        @classmethod
        def is_current_stream_capturing(cls):
            return cls.capturing

    class _FakeTorch:
        cuda = _FakeCuda
        uint8 = "uint8"

        @staticmethod
        def empty(shape, *, device, dtype):
            return SimpleNamespace(shape=tuple(shape), device=device, dtype=dtype)

    def fake_pinned_numpy_to_device(_torch, array, *, device):
        return SimpleNamespace(shape=tuple(array.shape), device=device, dtype=str(array.dtype))

    useful_gemm._POW_TENSOR_CACHE.clear()
    monkeypatch.setattr(useful_gemm, "_pinned_numpy_to_device", fake_pinned_numpy_to_device)
    target_words = (0, 0, 0, 0, 0, 0, 0, 4)
    job_key = b"\x44" * 32

    try:
        large = useful_gemm._get_pow_tensor_cache(
            _FakeTorch,
            device="cuda:0",
            target_words=target_words,
            job_key=job_key,
            a_data_size=2176 * 4096,
            b_data_size=28672 * 4096,
            leaf_count=139264,
            roots_blocks=224,
        )

        _FakeCuda.capturing = True
        smaller = useful_gemm._get_pow_tensor_cache(
            _FakeTorch,
            device="cuda:0",
            target_words=target_words,
            job_key=b"\x55" * 32,
            a_data_size=640 * 4096,
            b_data_size=28672 * 4096,
            leaf_count=40960,
            roots_blocks=224,
        )

        assert smaller is large
        with pytest.raises(RuntimeError, match="pow tensor cache miss during CUDA graph capture"):
            useful_gemm._get_pow_tensor_cache(
                _FakeTorch,
                device="cuda:0",
                target_words=target_words,
                job_key=job_key,
                a_data_size=4096 * 4096,
                b_data_size=28672 * 4096,
                leaf_count=262144,
                roots_blocks=256,
            )
    finally:
        _FakeCuda.capturing = False
        useful_gemm._POW_TENSOR_CACHE.clear()
