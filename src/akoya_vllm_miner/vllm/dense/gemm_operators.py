from __future__ import annotations

import ctypes

import torch
from akoya_vllm_miner.vllm.pearl_gemm import gemm

from akoya_vllm_miner.vllm.config import config


def pearl_gemm_vanilla(
    A: torch.Tensor,
    B: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    if out_dtype not in (torch.bfloat16, torch.float16):
        raise AssertionError("Pearl GEMM output dtype must be bfloat16 or float16")

    C = torch.empty((A.shape[0], B.shape[0]), dtype=out_dtype, device=A.device)
    gemm(
        A=A,
        B=B,
        A_scales=scale_a,
        B_scales=scale_b,
        C=C,
        tile_size_m=config.settings.tile_size_m,
        tile_size_n=config.settings.tile_size_n,
        tile_size_k=config.settings.tile_size_k,
    )
    return C


def pearl_gemm_noisy(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: torch.dtype,
    layer: torch.nn.Module | None = None,
    submit_block: bool = True,
) -> torch.Tensor:
    del layer, submit_block
    return pearl_gemm_vanilla(a, b, scale_a, scale_b, out_dtype)


def generate_noise_factors(
    m: int,
    n: int,
    k: int,
    r: int,
    commitment_hash_A: torch.Tensor,
    commitment_hash_B: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    tensors = (
        torch.empty((m, r), dtype=torch.int8, device=device),
        torch.empty((k, r), dtype=torch.int8, device=device),
        torch.empty((k, r), dtype=torch.int8, device=device),
        torch.empty((r, k), dtype=torch.int8, device=device),
        torch.empty((r, k), dtype=torch.int8, device=device),
        torch.empty((n, r), dtype=torch.int8, device=device),
        torch.empty((m, r), dtype=torch.float16, device=device),
        torch.empty((n, r), dtype=torch.float16, device=device),
    )
    from akoya_vllm_miner.native.libs import has_symbol, load_default_gemm_capi

    _info, lib = load_default_gemm_capi()
    if not has_symbol(lib, "pearl_capi_noise_gen"):
        raise RuntimeError("native library does not export pearl_capi_noise_gen")
    stream = ctypes.c_void_p(int(torch.cuda.current_stream(device).cuda_stream))
    rc = int(
        lib.pearl_capi_noise_gen(
            int(r),
            int(m),
            int(n),
            int(k),
            ctypes.c_void_p(int(tensors[0].data_ptr())),
            ctypes.c_void_p(int(tensors[6].data_ptr())),
            ctypes.c_void_p(int(tensors[1].data_ptr())),
            ctypes.c_void_p(int(tensors[3].data_ptr())),
            ctypes.c_void_p(int(tensors[2].data_ptr())),
            ctypes.c_void_p(int(tensors[4].data_ptr())),
            ctypes.c_void_p(int(tensors[5].data_ptr())),
            ctypes.c_void_p(int(tensors[7].data_ptr())),
            ctypes.c_void_p(int(commitment_hash_A.contiguous().data_ptr())),
            ctypes.c_void_p(int(commitment_hash_B.contiguous().data_ptr())),
            stream,
        )
    )
    if rc != 0:
        raise RuntimeError(f"pearl_capi_noise_gen returned {rc}")
    return tensors
