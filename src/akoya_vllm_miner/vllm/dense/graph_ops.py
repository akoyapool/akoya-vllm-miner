from __future__ import annotations

from types import SimpleNamespace

import torch

from akoya_vllm_miner.runtime.memory_diag import memory_diag_enabled, memory_diag_stage
from akoya_vllm_miner.runtime.probe import emit_probe
from akoya_vllm_miner.runtime.useful_gemm import akoya_useful_gemm

from .gemm_operators import pearl_gemm_vanilla


def dtype_code(dtype: torch.dtype) -> int:
    if dtype is torch.bfloat16:
        return 1
    if dtype is torch.float16:
        return 2
    if dtype is torch.float32:
        return 3
    raise TypeError(f"unsupported Akoya useful op output dtype: {dtype}")


def dtype_from_code(code: int) -> torch.dtype:
    if int(code) == 1:
        return torch.bfloat16
    if int(code) == 2:
        return torch.float16
    if int(code) == 3:
        return torch.float32
    raise TypeError(f"unsupported Akoya useful op output dtype code: {code}")


@torch.library.custom_op("akoya_vllm::useful_linear", mutates_args=())
def akoya_useful_linear(
    a: torch.Tensor,
    b_t: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    layer_name: str,
    out_dtype_code: int,
) -> torch.Tensor:
    out_dtype = dtype_from_code(out_dtype_code)
    if memory_diag_enabled("custom_vanilla"):
        emit_probe(
            "memory_diag_boundary",
            stage=memory_diag_stage(),
            boundary="custom_op_vanilla",
            shape=f"A={tuple(a.shape)} B_t={tuple(b_t.shape)}",
            layer=layer_name,
        )
        return pearl_gemm_vanilla(
            a.contiguous(),
            b_t.contiguous(),
            scale_a=scale_a.contiguous(),
            scale_b=scale_b.contiguous(),
            out_dtype=out_dtype,
        )
    if memory_diag_enabled("custom_empty"):
        emit_probe(
            "memory_diag_boundary",
            stage=memory_diag_stage(),
            boundary="custom_op_empty_return",
            shape=f"A={tuple(a.shape)} B_t={tuple(b_t.shape)}",
            layer=layer_name,
        )
        return torch.empty((a.shape[0], b_t.shape[0]), device=a.device, dtype=out_dtype)
    useful_result = akoya_useful_gemm(
        torch=torch,
        a=a.contiguous(),
        b=b_t.contiguous(),
        scale_a=scale_a.contiguous(),
        scale_b=scale_b.contiguous(),
        out_dtype=out_dtype,
        layer=SimpleNamespace(prefix=layer_name),
    )
    if useful_result is not None:
        return useful_result
    return pearl_gemm_vanilla(
        a.contiguous(),
        b_t.contiguous(),
        scale_a=scale_a.contiguous(),
        scale_b=scale_b.contiguous(),
        out_dtype=out_dtype,
    )


@akoya_useful_linear.register_fake
def _akoya_useful_linear_fake(
    a: torch.Tensor,
    b_t: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    layer_name: str,
    out_dtype_code: int,
) -> torch.Tensor:
    del scale_a, scale_b, layer_name
    return torch.empty((a.shape[0], b_t.shape[0]), device=a.device, dtype=dtype_from_code(out_dtype_code))
