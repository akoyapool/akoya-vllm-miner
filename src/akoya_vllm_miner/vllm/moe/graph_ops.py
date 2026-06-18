from __future__ import annotations

import torch

from akoya_vllm_miner.runtime.probe import emit_probe
from akoya_vllm_miner.runtime.worker_runtime import get_worker_runtime

from akoya_vllm_miner.vllm.moe.gemm_operators import launch_native_moe_useful_fused_gemm1


def _mine_during_compile_enabled() -> bool:
    import os

    return os.getenv("AKOYA_VLLM_MINE_DURING_COMPILE", "1").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _is_cuda_graph_capturing() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


def _torch_is_compiling() -> bool:
    compiler = getattr(torch, "compiler", None)
    is_compiling = getattr(compiler, "is_compiling", None)
    if is_compiling is not None:
        return bool(is_compiling())
    dynamo = getattr(torch, "_dynamo", None)
    is_compiling = getattr(dynamo, "is_compiling", None)
    return bool(is_compiling()) if is_compiling is not None else False


@torch.library.custom_op("akoya_vllm::useful_moe_gemm1", mutates_args=("c",))
def akoya_useful_moe_gemm1(
    a_q: torch.Tensor,
    a_scales: torch.Tensor,
    c: torch.Tensor,
    topk_ids: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    layer_name: str,
    num_experts: int,
    n_per_expert: int,
    k: int,
    num_tokens: int,
    top_k_num: int,
) -> None:
    runtime = get_worker_runtime()
    if runtime is None:
        emit_probe("moe_useful_op_skip", reason="no_runtime", layer=layer_name)
        raise RuntimeError("Akoya MoE useful op requires a worker runtime")
    job = runtime.current_job()
    if job is None:
        emit_probe("moe_useful_op_skip", reason="no_job", layer=layer_name)
        raise RuntimeError("Akoya MoE useful op requires a current pool job")
    mining_enabled = getattr(runtime, "mining_enabled", None)
    if (
        mining_enabled is not None
        and not bool(mining_enabled())
        and not (
            _mine_during_compile_enabled()
            and (_torch_is_compiling() or _is_cuda_graph_capturing())
        )
    ):
        emit_probe("moe_useful_op_skip", reason="mining_paused", layer=layer_name)
        raise RuntimeError("Akoya MoE useful op called while mining is paused")

    ok = launch_native_moe_useful_fused_gemm1(
        A_q=a_q,
        A_scales=a_scales,
        C=c,
        topk_ids=topk_ids,
        w1=w1,
        w1_scale=w1_scale,
        num_experts=int(num_experts),
        n_per_expert=int(n_per_expert),
        k=int(k),
        num_tokens=int(num_tokens),
        top_k_num=int(top_k_num),
        runtime=runtime,
        job=job,
        layer_id=layer_name,
    )
    if not ok:
        raise RuntimeError("Akoya MoE useful op failed to launch")
    return None


@akoya_useful_moe_gemm1.register_fake
def _akoya_useful_moe_gemm1_fake(
    a_q: torch.Tensor,
    a_scales: torch.Tensor,
    c: torch.Tensor,
    topk_ids: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    layer_name: str,
    num_experts: int,
    n_per_expert: int,
    k: int,
    num_tokens: int,
    top_k_num: int,
) -> None:
    del a_q, a_scales, c, topk_ids, w1, w1_scale
    del layer_name, num_experts, n_per_expert, k, num_tokens, top_k_num
    return None
