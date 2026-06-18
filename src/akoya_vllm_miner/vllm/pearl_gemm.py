from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum
from threading import Lock, Semaphore
from typing import Any
import ctypes

import torch
from blake3 import blake3

__build_arch__ = "akoya-shim"
__pearl_gemm_arch_flag__ = "akoya-shim"

kEALScaleFactorDenoise = 1.0
kEBRScaleFactorDenoise = 1.0
BLAKE3_DIGEST_SIZE_U32 = 8


class HostSignalStatus(IntEnum):
    kSignalIdle = 0
    kSignalTriggered = 1


@dataclass
class _MmaTileSize:
    m: int = 1
    n: int = 1
    k: int = 1


@dataclass
class HostSignalHeader:
    status: HostSignalStatus = HostSignalStatus.kSignalIdle
    tileCoord: tuple[int, int, int] = (0, 0, 0)
    mma_tile_size: _MmaTileSize = field(default_factory=_MmaTileSize)
    thread_rows: tuple[int, ...] = ()
    thread_cols: tuple[int, ...] = ()


@dataclass
class ProofTileIndices:
    A_row_indices: list[int]
    B_column_indices: list[int]


def get_host_signal_header_size() -> int:
    return 768


def get_host_signal_sync_size() -> int:
    return 8


def get_required_scratchpad_bytes(matrix_bytes: int) -> int:
    return max(4096, int(matrix_bytes))


def make_pow_target_tensor(value: int, device: str | torch.device = "cuda") -> torch.Tensor:
    result = torch.empty((BLAKE3_DIGEST_SIZE_U32,), dtype=torch.uint32, device=device)
    for i in range(BLAKE3_DIGEST_SIZE_U32):
        result[i] = value & 0xFFFFFFFF
        value >>= 32
    return result


class HostSignalHeaderPinnedPool:
    def __init__(self, pool_size: int = 128) -> None:
        self._pool_size = pool_size
        self._available_buffers: deque[torch.Tensor] = deque()
        self._used_buffers: set[int] = set()
        self._lock = Lock()
        self._semaphore = Semaphore(pool_size)

        for _ in range(pool_size):
            try:
                buffer = torch.zeros(
                    (get_host_signal_header_size(),),
                    dtype=torch.int8,
                    pin_memory=torch.cuda.is_available(),
                )
            except RuntimeError:
                buffer = torch.zeros((get_host_signal_header_size(),), dtype=torch.int8)
            self._available_buffers.append(buffer)

    def acquire(self) -> torch.Tensor:
        self._semaphore.acquire()
        with self._lock:
            buffer = self._available_buffers.popleft()
            self._used_buffers.add(id(buffer))
            return buffer

    def release(self, buffer: torch.Tensor) -> None:
        with self._lock:
            if id(buffer) not in self._used_buffers:
                raise ValueError("Attempted to release unused buffer")
            self._used_buffers.remove(id(buffer))
            buffer.zero_()
            self._available_buffers.append(buffer)
        self._semaphore.release()


def get_host_signal_header(host_signal_header_pinned: torch.Tensor) -> HostSignalHeader:
    if host_signal_header_pinned.numel() >= 4:
        raw_status = int(host_signal_header_pinned.view(torch.int32)[0].item())
        if raw_status == HostSignalStatus.kSignalTriggered:
            return HostSignalHeader(status=HostSignalStatus.kSignalTriggered)
    return HostSignalHeader()


def extract_indices(header: HostSignalHeader) -> ProofTileIndices:
    row_tile_coord = header.tileCoord[0] * header.mma_tile_size.m
    col_tile_coord = header.tileCoord[1] * header.mma_tile_size.n
    return ProofTileIndices(
        A_row_indices=[row_tile_coord + r for r in sorted(set(header.thread_rows))],
        B_column_indices=[col_tile_coord + c for c in sorted(set(header.thread_cols))],
    )


def _row_scales(scale: torch.Tensor, rows: int, device: torch.device) -> torch.Tensor:
    return scale.to(device=device, dtype=torch.float32).reshape(rows, -1)[:, 0]


def gemm(
    *,
    A: torch.Tensor,
    B: torch.Tensor,
    A_scales: torch.Tensor,
    B_scales: torch.Tensor,
    C: torch.Tensor,
    **_: Any,
) -> None:
    acc = torch.matmul(A.to(torch.float32), B.to(torch.float32).t())
    scaled = acc * _row_scales(A_scales, A.shape[0], A.device).unsqueeze(1)
    scaled = scaled * _row_scales(B_scales, B.shape[0], B.device).unsqueeze(0)
    C.copy_(scaled.to(C.dtype))


def quantize(
    x: torch.Tensor,
    x_q: torch.Tensor,
    x_s: torch.Tensor,
    *,
    fast_math: bool = True,
    max_val: int = 63,
    smooth_scale: torch.Tensor | None = None,
) -> None:
    del fast_math
    work = x if smooth_scale is None else x * smooth_scale
    max_abs = work.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
    scale = max_abs / float(max_val)
    q = torch.round(work / scale).clamp(-max_val, max_val)
    x_q.copy_(q.to(torch.int8))
    x_s.copy_(scale.to(torch.float32))


def tensor_hash(
    matrix_uint8: torch.Tensor,
    key_tensor: torch.Tensor,
    out: torch.Tensor,
    scratchpad: torch.Tensor | None = None,
) -> None:
    del scratchpad
    digest = blake3(key=bytes(key_tensor.detach().cpu().tolist())[:32])
    digest.update(matrix_uint8.detach().cpu().contiguous().numpy().tobytes())
    out.copy_(torch.tensor(list(digest.digest()), dtype=torch.uint8, device=out.device))


def commitment_hash_from_merkle_roots(
    A_tensor_hash: torch.Tensor,
    B_tensor_hash: torch.Tensor,
    key_tensor: torch.Tensor,
    commitment_hash_A_tensor: torch.Tensor,
    commitment_hash_B_tensor: torch.Tensor,
    **kwargs: Any,
) -> None:
    key = bytes(key_tensor.detach().cpu().tolist())[:32]
    routing_root = kwargs.get("routing_root")
    offsets_hash = kwargs.get("offsets_hash")
    if routing_root is not None and offsets_hash is not None:
        hash_a = A_tensor_hash.detach().cpu().contiguous().numpy().tobytes()
        hash_b = B_tensor_hash.detach().cpu().contiguous().numpy().tobytes()
        routing = routing_root.detach().cpu().contiguous().numpy().tobytes()
        offsets = offsets_hash.detach().cpu().contiguous().numpy().tobytes()
        b_seed = blake3(key + hash_b).digest()
        router = blake3(routing + offsets).digest()
        activations = blake3(hash_a + router).digest()
        a_seed = blake3(b_seed + activations).digest()
        commitment_hash_A_tensor.copy_(
            torch.tensor(list(a_seed), dtype=torch.uint8, device=commitment_hash_A_tensor.device)
        )
        commitment_hash_B_tensor.copy_(
            torch.tensor(list(b_seed), dtype=torch.uint8, device=commitment_hash_B_tensor.device)
        )
        return
    h_a = blake3(key=key)
    h_a.update(A_tensor_hash.detach().cpu().contiguous().numpy().tobytes())
    h_a.update(b"A")
    h_b = blake3(key=key)
    h_b.update(B_tensor_hash.detach().cpu().contiguous().numpy().tobytes())
    h_b.update(b"B")
    commitment_hash_A_tensor.copy_(
        torch.tensor(list(h_a.digest()), dtype=torch.uint8, device=commitment_hash_A_tensor.device)
    )
    commitment_hash_B_tensor.copy_(
        torch.tensor(list(h_b.digest()), dtype=torch.uint8, device=commitment_hash_B_tensor.device)
    )


def noise_gen(**kwargs: Any) -> None:
    for name in ("EAL", "EAL_fp16", "EAR_R_major", "EAR_K_major", "EBL_R_major", "EBL_K_major", "EBR", "EBR_fp16"):
        tensor = kwargs.get(name)
        if tensor is not None:
            tensor.zero_()


def denoise_converter(**kwargs: Any) -> None:
    if kwargs.get("EARxBpEB_in") is not None and kwargs.get("EARxBpEB_out") is not None:
        kwargs["EARxBpEB_out"].copy_(kwargs["EARxBpEB_in"].to(kwargs["EARxBpEB_out"].dtype))
    if kwargs.get("AxEBL_in") is not None and kwargs.get("AxEBL_out") is not None:
        kwargs["AxEBL_out"].copy_(kwargs["AxEBL_in"].to(kwargs["AxEBL_out"].dtype))


def noise_A(*_: Any, **__: Any) -> None:
    raise RuntimeError("Akoya Pearl GEMM compatibility layer does not implement Pearl noise_A")


def noise_B(*_: Any, **__: Any) -> None:
    raise RuntimeError("Akoya Pearl GEMM compatibility layer does not implement Pearl noise_B")


def noisy_gemm(*args: Any, **kwargs: Any) -> None:
    if {"A", "B", "A_scales", "B_scales", "C"}.issubset(kwargs):
        if _native_prepared_noisy_gemm_available(kwargs):
            try:
                _native_prepared_noisy_gemm(**kwargs)
                return
            except Exception:
                if kwargs.get("strict_native", False):
                    raise
        gemm(
            A=kwargs["A"],
            B=kwargs["B"],
            A_scales=kwargs["A_scales"],
            B_scales=kwargs["B_scales"],
            C=kwargs["C"],
        )
        return
    raise RuntimeError("Akoya Pearl GEMM compatibility layer noisy_gemm requires keyword tensors")


def _ptr(tensor: torch.Tensor | None) -> ctypes.c_void_p:
    return ctypes.c_void_p(0) if tensor is None else ctypes.c_void_p(int(tensor.data_ptr()))


def _native_prepared_noisy_gemm_available(kwargs: dict[str, Any]) -> bool:
    required = {
        "EAL",
        "EAL_fp16",
        "EBR",
        "EBR_fp16",
        "EAR_R_major",
        "EBL_R_major",
        "EAR_K_major",
        "EBL_K_major",
        "AxEBL_fp16",
        "EARxBpEB_fp16",
        "ApEA",
        "BpEB",
        "host_signal_header_pinned",
        "host_signal_sync",
        "pow_target",
        "pow_key",
    }
    if not required.issubset(kwargs):
        return False
    return (
        isinstance(kwargs["A"], torch.Tensor)
        and kwargs["A"].device.type == "cuda"
        and isinstance(kwargs["B"], torch.Tensor)
        and kwargs["B"].device.type == "cuda"
    )


def _native_prepared_noisy_gemm(**kwargs: Any) -> None:
    from akoya_vllm_miner.native.libs import (
        PearlCapiNoiseBParams,
        PearlCapiNoisyGemmParams,
        has_symbol,
        load_default_gemm_capi,
    )

    _info, lib = load_default_gemm_capi()
    if not has_symbol(lib, "pearl_capi_noisy_gemm_useful"):
        raise RuntimeError("native library does not export pearl_capi_noisy_gemm_useful")
    if not has_symbol(lib, "pearl_capi_noise_B"):
        raise RuntimeError("native library does not export pearl_capi_noise_B")

    A: torch.Tensor = kwargs["A"].contiguous()
    B: torch.Tensor = kwargs["B"].contiguous()
    C: torch.Tensor = kwargs["C"]
    A_scales: torch.Tensor = kwargs["A_scales"].contiguous()
    B_scales: torch.Tensor = kwargs["B_scales"].contiguous()
    m, k = A.shape
    n = B.shape[0]
    r = int(kwargs["EAL"].shape[1])
    stream = ctypes.c_void_p(int(torch.cuda.current_stream(A.device).cuda_stream))

    if kwargs.get("run_noising_B", True):
        nb = PearlCapiNoiseBParams(
            n=int(n),
            k=int(k),
            r=int(r),
            B=_ptr(B),
            EAR_K_major=_ptr(kwargs["EAR_K_major"]),
            EBL_R_major=_ptr(kwargs["EBL_R_major"]),
            EBR=_ptr(kwargs["EBR"]),
            EARxBpEB=_ptr(kwargs["EARxBpEB_fp16"]),
            BpEB=_ptr(kwargs["BpEB"]),
            workspace=ctypes.c_void_p(0),
        )
        rc = int(lib.pearl_capi_noise_B(ctypes.byref(nb), stream))
        if rc != 0:
            raise RuntimeError(f"pearl_capi_noise_B returned {rc}")

    c_i32 = torch.empty((m, n), dtype=torch.int32, device=A.device)
    params = PearlCapiNoisyGemmParams(
        m=int(m),
        n=int(n),
        k=int(k),
        r=int(r),
        bM=int(kwargs.get("tile_size_m", 128)),
        bN=int(kwargs.get("tile_size_n", 256)),
        bK=int(kwargs.get("tile_size_k", 128)),
        cM=1,
        cN=1,
        A=_ptr(A),
        B=_ptr(B),
        EAL=_ptr(kwargs["EAL"]),
        EAL_fp16=_ptr(kwargs["EAL_fp16"]),
        EBR=_ptr(kwargs["EBR"]),
        EBR_fp16=_ptr(kwargs["EBR_fp16"]),
        EAR_R_major=_ptr(kwargs["EAR_R_major"]),
        EBL_R_major=_ptr(kwargs["EBL_R_major"]),
        EAR_K_major=_ptr(kwargs["EAR_K_major"]),
        EBL_K_major=_ptr(kwargs["EBL_K_major"]),
        AxEBL_fp16=_ptr(kwargs["AxEBL_fp16"]),
        EARxBpEB_fp16=_ptr(kwargs["EARxBpEB_fp16"]),
        ApEA=_ptr(kwargs["ApEA"]),
        BpEB=_ptr(kwargs["BpEB"]),
        A_scales=_ptr(A_scales),
        B_scales=_ptr(B_scales),
        C=_ptr(c_i32),
        host_signal_header_pinned=_ptr(kwargs["host_signal_header_pinned"]),
        host_signal_sync=_ptr(kwargs["host_signal_sync"]),
        pow_target=_ptr(kwargs["pow_target"]),
        pow_key=_ptr(kwargs["pow_key"]),
        workspace=ctypes.c_void_p(0),
        a_hash_m=0,
        th_num_blocks=0,
        th_threads=128,
        th_stages=2,
        th_leaves=512,
        device_id=int(A.device.index if A.device.index is not None else torch.cuda.current_device()),
        Key=ctypes.c_void_p(0),
        AHash=ctypes.c_void_p(0),
        BHash=ctypes.c_void_p(0),
        Roots=ctypes.c_void_p(0),
        ALeafCvs=ctypes.c_void_p(0),
        CommitA=ctypes.c_void_p(0),
        CommitB=ctypes.c_void_p(0),
        UsefulBCache=ctypes.c_void_p(0),
        BLeafCvs=ctypes.c_void_p(0),
    )
    rc = int(lib.pearl_capi_noisy_gemm_useful(ctypes.byref(params), stream))
    if rc != 0:
        raise RuntimeError(f"pearl_capi_noisy_gemm_useful returned {rc}")

    scaled = c_i32.to(torch.float32)
    scaled = scaled * A_scales.to(torch.float32).reshape(-1, 1)
    scaled = scaled * B_scales.to(torch.float32).reshape(1, -1)
    C.copy_(scaled.to(C.dtype))


__all__ = [
    "HostSignalHeaderPinnedPool",
    "HostSignalStatus",
    "ProofTileIndices",
    "commitment_hash_from_merkle_roots",
    "denoise_converter",
    "extract_indices",
    "gemm",
    "get_host_signal_header",
    "get_host_signal_header_size",
    "get_host_signal_sync_size",
    "get_required_scratchpad_bytes",
    "kEALScaleFactorDenoise",
    "kEBRScaleFactorDenoise",
    "make_pow_target_tensor",
    "noise_A",
    "noise_B",
    "noise_gen",
    "noisy_gemm",
    "quantize",
    "tensor_hash",
]
