from __future__ import annotations

import torch
from akoya_vllm_miner.vllm.pearl_gemm import quantize

from akoya_vllm_miner.vllm.mining_state import get_async_manager

MAX_VAL_7BIT = 63
MAX_VAL_8BIT = 127


def quantize_kernel(
    x: torch.Tensor,
    max_val: int = MAX_VAL_7BIT,
    smooth_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, None]:
    fast_math = get_async_manager()._conf.quantization_fast_math
    num_tokens, _ = x.shape
    x_q = torch.empty_like(x, dtype=torch.int8)
    x_s = torch.empty((num_tokens, 1), dtype=torch.float32, device=x.device)
    quantize(x, x_q, x_s, fast_math=fast_math, max_val=max_val, smooth_scale=smooth_scale)
    return x_q, x_s, None


def quant_7bit(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None]:
    return quantize_kernel(x, max_val=MAX_VAL_7BIT)


def quant_8bit(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None]:
    return quantize_kernel(x, max_val=MAX_VAL_8BIT)


def quant_7bit_smooth(
    x: torch.Tensor,
    smooth_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, None]:
    return quantize_kernel(x, max_val=MAX_VAL_7BIT, smooth_scale=smooth_scale)


def quant_8bit_smooth(
    x: torch.Tensor,
    smooth_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, None]:
    return quantize_kernel(x, max_val=MAX_VAL_8BIT, smooth_scale=smooth_scale)
