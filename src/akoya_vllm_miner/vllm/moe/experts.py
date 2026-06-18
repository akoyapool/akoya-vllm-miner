from __future__ import annotations

import os
from typing import Any

import torch
import triton.language as tl
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from akoya_vllm_miner.vllm.pearl_gemm import get_host_signal_sync_size
from vllm import _custom_ops as ops
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.fused_moe import (
    invoke_fused_moe_triton_kernel,
    try_get_optimal_moe_config,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import TopKWeightAndReduceNoOP
from vllm.model_executor.layers.fused_moe.utils import _resize_cache
from vllm.platforms import current_platform

from akoya_vllm_miner.runtime.probe import emit_probe
from akoya_vllm_miner.runtime.worker_runtime import get_worker_runtime
from akoya_vllm_miner.pool.wire_share import choose_useful_tile_indices

from akoya_vllm_miner.vllm.config import config as pearl_config
from akoya_vllm_miner.vllm.dense.gemm_operators import generate_noise_factors
from akoya_vllm_miner.vllm.mining_state import get_pinned_pool
from akoya_vllm_miner.vllm.moe.gemm_operators import (
    pearl_moe_expert_gemm,
    permute_a_side_to_expert_order,
    prepare_moe_noising,
    prepend_challenge_rows_for_moe,
    prime_moe_useful_graph_state,
    schedule_moe_status_check,
)
from akoya_vllm_miner.vllm.moe.graph_ops import akoya_useful_moe_gemm1
from akoya_vllm_miner.vllm.moe.method import W13_SMOOTH_SHARED_EXPERT_INDEX
from akoya_vllm_miner.vllm.dense.quantization_operators import quant_7bit, quant_7bit_smooth
from akoya_vllm_miner.vllm.dense.kernels import _layer_matches_configured_filter

_GEMM2_TOP_K = 1
_MIN_COMPUTE_CAPABILITY_MAJOR = 8
GLOBAL_NUM_EXPERTS_INFER_FROM_WEIGHTS = -1
_MOE_GATE_LOGGED: set[str] = set()

_SUPPORTED_ACTIVATIONS = frozenset(
    {
        MoEActivation.SILU,
        MoEActivation.GELU,
        MoEActivation.SILU_NO_MUL,
        MoEActivation.GELU_NO_MUL,
    }
)

_TORCH_TO_TRITON_DTYPE: dict[torch.dtype, tl.dtype] = {
    torch.bfloat16: tl.bfloat16,
    torch.float16: tl.float16,
    torch.float32: tl.float32,
}


def _bool_env(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


def _torch_dtype_to_triton_compute_type(dtype: torch.dtype) -> tl.dtype:
    result = _TORCH_TO_TRITON_DTYPE.get(dtype)
    if result is None:
        raise ValueError(f"Unsupported activation dtype for MoE compute_type: {dtype}")
    return result


def _moe_layer_name(layer: torch.nn.Module | None) -> str:
    if layer is None:
        return "moe"
    return (
        getattr(layer, "akoya_layer_name", None)
        or getattr(layer, "prefix", None)
        or getattr(layer, "name", None)
        or "moe"
    )


def _emit_moe_gate_once(reason: str, *, layer_name: str, m: int, n: int, k: int, top_k: int) -> None:
    key = f"{reason}:{layer_name}:{m}:{n}:{k}:{top_k}"
    if key in _MOE_GATE_LOGGED:
        return
    _MOE_GATE_LOGGED.add(key)
    emit_probe(
        "moe_mining_gate",
        enabled=reason == "enabled",
        reason=reason,
        layer_name=layer_name,
        m=int(m),
        n=int(n),
        k=int(k),
        top_k=int(top_k),
    )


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


def _mine_during_compile_enabled() -> bool:
    return os.getenv("AKOYA_VLLM_MINE_DURING_COMPILE", "1").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _pre_ready_graph_path_allowed() -> bool:
    return _mine_during_compile_enabled() and (
        _torch_is_compiling() or _is_cuda_graph_capturing()
    )


def _map_topk_ids_to_local(
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor | None,
) -> torch.Tensor:
    if expert_map is None:
        return topk_ids
    mapped = expert_map[topk_ids]
    return torch.clamp_min(mapped, 0)


def _moe_shape_gate_reason(job: Any, *, num_tokens: int, n_per_expert: int, k: int) -> str:
    """Validate MoE mining against release policy and Pearl proof shape."""
    challenge_rows = max(1, int(getattr(job, "audit_k", 1) or 1))
    padded_n = ((int(n_per_expert) + 255) // 256) * 256 if os.getenv(
        "AKOYA_VLLM_MOE_PAD_N_TO_256", "1"
    ).lower() not in {"0", "false", "no"} else int(n_per_expert)
    num_experts = int(os.getenv("AKOYA_VLLM_MOE_GATE_EXPERTS", "16"))
    if not pearl_config.should_use_moe_gemm(
        m=int(num_tokens),
        n_per_expert=padded_n,
        k=int(k),
        num_experts=num_experts,
    ):
        return "shape_policy"
    try:
        choose_useful_tile_indices(
            a_rows_with_challenge=int(num_tokens) + challenge_rows,
            n=padded_n,
            k=int(k),
            r=int(pearl_config.settings.noise_rank),
        )
    except ValueError:
        return "shape_policy"
    return "enabled"


def _moe_mining_gate_reason(
    runtime: Any,
    job: Any,
    *,
    layer_name: str,
    num_tokens: int,
    n_per_expert: int,
    k: int,
) -> str:
    if runtime is None:
        return "no_runtime"
    if job is None:
        return "no_job"
    if (
        hasattr(runtime, "mining_enabled")
        and not runtime.mining_enabled()
        and not _pre_ready_graph_path_allowed()
    ):
        return "mining_paused"
    if pearl_config.settings.no_mining:
        return "mining_disabled"
    if not _layer_matches_configured_filter(layer_name):
        return "layer_disabled"
    return _moe_shape_gate_reason(
        job,
        num_tokens=num_tokens,
        n_per_expert=n_per_expert,
        k=k,
    )


class PearlMoEExperts(mk.FusedMoEExpertsModular):
    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        layer: torch.nn.Module | None = None,
    ):
        super().__init__(moe_config, quant_config)
        self._layer = layer

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        if not current_platform.is_cuda_alike():
            return False
        return current_platform.get_device_capability()[0] >= _MIN_COMPUTE_CAPABILITY_MAJOR

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return True

    @staticmethod
    def _supports_quant_scheme(weight_key: Any, activation_key: Any) -> bool:
        return (weight_key, activation_key) == (None, None)

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation in _SUPPORTED_ACTIVATIONS

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return not (
            moe_parallel_config.use_fi_nvl_two_sided_kernels
            or moe_parallel_config.use_fi_nvl_one_sided_kernels
        )

    def supports_expert_map(self) -> bool:
        return True

    def workspace_dtype(self, act_dtype: torch.dtype) -> torch.dtype:
        return act_dtype

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    def _get_smooth_scale(self, attr: str) -> torch.Tensor | None:
        if self._layer is None:
            return None
        scale = getattr(self._layer, attr, None)
        if scale is None or scale.numel() == 0:
            return None
        return scale

    def _int8_w8a8_triton_kwargs(self) -> dict[str, Any]:
        return {
            "use_fp8_w8a8": False,
            "use_int8_w8a8": True,
            "use_int8_w8a16": False,
            "use_int4_w4a16": False,
            "per_channel_quant": self.per_act_token_quant,
        }

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        del global_num_experts, local_num_experts, expert_tokens_meta
        activation_out_dim = self.adjust_N_for_activation(N, activation)
        workspace1 = (M, topk, max(activation_out_dim, K))
        workspace2 = (M, topk, max(N, K))
        output = (M, K)
        return (workspace1, workspace2, output)

    def _quant_a_7bit(self, hidden_states: torch.Tensor, K: int):
        w13_smooth = self._get_smooth_scale("w13_smooth_quant_scale")
        if w13_smooth is not None:
            smooth = w13_smooth[W13_SMOOTH_SHARED_EXPERT_INDEX, :K]
            return quant_7bit_smooth(hidden_states, smooth_scale=smooth)
        return quant_7bit(hidden_states)

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        del a1q_scale, a2_scale, expert_tokens_meta
        assert hidden_states.is_contiguous()
        assert hidden_states.dim() == 2

        E, num_tokens, N, K, top_k_num = self.moe_problem_size(hidden_states, w1, w2, topk_ids)
        if global_num_experts == GLOBAL_NUM_EXPERTS_INFER_FROM_WEIGHTS:
            global_num_experts = E

        runtime = get_worker_runtime()
        job = runtime.current_job() if runtime is not None else None
        layer_name = _moe_layer_name(self._layer)
        gate_reason = _moe_mining_gate_reason(
            runtime,
            job,
            layer_name=layer_name,
            num_tokens=num_tokens,
            n_per_expert=N,
            k=K,
        )
        should_mine = gate_reason == "enabled"
        _emit_moe_gate_once(gate_reason, layer_name=layer_name, m=num_tokens, n=N, k=K, top_k=top_k_num)

        A_q, A_scales, _ = self._quant_a_7bit(hidden_states, K)
        if (
            gate_reason == "mining_paused"
            and job is not None
            and _mine_during_compile_enabled()
            and not _is_cuda_graph_capturing()
            and _moe_shape_gate_reason(
                job,
                num_tokens=num_tokens,
                n_per_expert=N,
                k=K,
            )
            == "enabled"
        ):
            prime_moe_useful_graph_state(
                A_q=A_q,
                topk_ids=topk_ids,
                job=job,
                num_experts=int(E),
                n_per_expert=int(N),
                k=int(K),
                num_tokens=int(num_tokens),
                top_k_num=int(top_k_num),
            )

        intermediate_cache1 = _resize_cache(workspace2, (num_tokens, top_k_num, N))
        cache2_dim = self.adjust_N_for_activation(N, activation)
        intermediate_cache2 = _resize_cache(workspace13, (num_tokens * top_k_num, cache2_dim))
        intermediate_cache3 = _resize_cache(workspace2, (num_tokens, top_k_num, K))

        triton_config = try_get_optimal_moe_config(w1.shape, w2.shape, top_k_num, None, num_tokens)
        sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
            topk_ids,
            triton_config["BLOCK_SIZE_M"],
            global_num_experts,
            expert_map,
        )
        gemm1_compute_type = _torch_dtype_to_triton_compute_type(hidden_states.dtype)

        if (
            should_mine
            and job is not None
            and runtime is not None
            and _bool_env("AKOYA_VLLM_MOE_EAGER_MINING", False)
        ):
            try:
                self._apply_per_expert_gemm1(
                    A_q=A_q,
                    A_scales=A_scales,
                    intermediate_cache1=intermediate_cache1,
                    topk_ids=topk_ids,
                    topk_weights=topk_weights,
                    w1=w1,
                    E=E,
                    N=N,
                    K=K,
                    num_tokens=num_tokens,
                    top_k_num=top_k_num,
                    apply_router_weight_on_input=apply_router_weight_on_input,
                    runtime=runtime,
                    job=job,
                )
            except Exception as exc:
                emit_probe("moe_useful_mining_error", error=str(exc))
                raise
        else:
            native_fused_gemm1 = False
            if (
                should_mine
                and job is not None
                and runtime is not None
                and not apply_router_weight_on_input
            ):
                challenge_rows = max(1, int(getattr(job, "audit_k", 1) or 1))
                payable_m = int(num_tokens) + challenge_rows
                padded_n = ((int(N) + 255) // 256) * 256 if os.getenv(
                    "AKOYA_VLLM_MOE_PAD_N_TO_256", "1"
                ).lower() not in {"0", "false", "no"} else int(N)
                if not pearl_config.should_use_moe_gemm(
                    m=int(num_tokens),
                    n_per_expert=padded_n,
                    k=int(K),
                    num_experts=int(E),
                ):
                    emit_probe(
                        "moe_useful_op_skip",
                        reason="policy_shape_gate",
                        useful_m=int(num_tokens),
                        payable_m=payable_m,
                        n_per_expert=padded_n,
                        k=int(K),
                        num_experts=int(E),
                    )
                elif payable_m < 128:
                    emit_probe(
                        "moe_useful_op_skip",
                        reason="native_min_m",
                        active_m=payable_m,
                        useful_m=int(num_tokens),
                    )
                else:
                    try:
                        akoya_useful_moe_gemm1(
                            A_q,
                            A_scales,
                            intermediate_cache1,
                            topk_ids,
                            w1,
                            self.w1_scale,
                            layer_name,
                            int(E),
                            int(N),
                            int(K),
                            int(num_tokens),
                            int(top_k_num),
                        )
                        native_fused_gemm1 = True
                    except Exception as exc:
                        emit_probe("moe_useful_mining_error", error=str(exc))
                        raise
            elif should_mine and apply_router_weight_on_input:
                emit_probe(
                    "moe_useful_op_skip",
                    reason="router_weight_on_input_not_native",
                    m=int(num_tokens),
                    n=int(N),
                    k=int(K),
                )
            if not native_fused_gemm1:
                invoke_fused_moe_triton_kernel(
                    A=A_q,
                    B=w1,
                    C=intermediate_cache1,
                    A_scale=A_scales,
                    B_scale=self.w1_scale,
                    topk_weights=topk_weights if apply_router_weight_on_input else None,
                    sorted_token_ids=sorted_token_ids,
                    expert_ids=expert_ids,
                    num_tokens_post_padded=num_tokens_post_padded,
                    mul_routed_weight=apply_router_weight_on_input,
                    top_k=top_k_num,
                    config=triton_config,
                    compute_type=gemm1_compute_type,
                    **self._int8_w8a8_triton_kwargs(),
                )

        self.activation(activation, intermediate_cache2, intermediate_cache1.view(-1, N))
        local_topk_ids = _map_topk_ids_to_local(topk_ids, expert_map)
        w2_smooth_per_token = self._w2_smooth_per_token(local_topk_ids)
        if w2_smooth_per_token is not None:
            qintermediate_cache2, a2q_scale, _ = quant_7bit_smooth(
                intermediate_cache2,
                smooth_scale=w2_smooth_per_token,
            )
        else:
            qintermediate_cache2, a2q_scale, _ = quant_7bit(intermediate_cache2)
        gemm2_compute_type = _torch_dtype_to_triton_compute_type(hidden_states.dtype)
        invoke_fused_moe_triton_kernel(
            qintermediate_cache2,
            w2,
            intermediate_cache3,
            a2q_scale,
            self.w2_scale,
            topk_weights,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            not apply_router_weight_on_input,
            _GEMM2_TOP_K,
            triton_config,
            compute_type=gemm2_compute_type,
            **self._int8_w8a8_triton_kwargs(),
        )
        ops.moe_sum(intermediate_cache3, output)

    def _apply_per_expert_gemm1(
        self,
        *,
        A_q: torch.Tensor,
        A_scales: torch.Tensor,
        intermediate_cache1: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        w1: torch.Tensor,
        E: int,
        N: int,
        K: int,
        num_tokens: int,
        top_k_num: int,
        apply_router_weight_on_input: bool,
        runtime,
        job,
    ) -> None:
        A_q_expanded, A_scales_expanded, topk_ids_expanded, challenge_rows = (
            prepend_challenge_rows_for_moe(
                A_q=A_q,
                A_scales=A_scales,
                topk_ids=topk_ids,
                pool_seed=job.pool_seed,
                audit_k=max(1, int(job.audit_k or 1)),
                num_experts=E,
            )
        )
        B_stacked = w1.reshape(E * N, K).contiguous()
        ctx = prepare_moe_noising(
            A_q=A_q_expanded,
            topk_ids=topk_ids_expanded,
            B_stacked=B_stacked,
            num_experts=E,
            job=job,
        )
        (
            EAL,
            EAR_R_major,
            EBL_R_major,
            EAR_K_major,
            EBL_K_major,
            EBR,
            EAL_fp16,
            EBR_fp16,
        ) = generate_noise_factors(
            int(A_q_expanded.shape[0]),
            int(B_stacked.shape[0]),
            K,
            ctx.noise_rank,
            ctx.commitment_hash_A,
            ctx.commitment_hash_B,
            A_q.device,
        )
        layout = ctx.routing_layout
        A_q_by_expert, A_scales_by_expert, EAL_by_expert, EAL_fp16_by_expert = (
            permute_a_side_to_expert_order(layout, A_q_expanded, A_scales_expanded, EAL, EAL_fp16)
        )

        cache_flat = intermediate_cache1.view(-1, N)
        out_dtype = cache_flat.dtype
        total_routed_slots = int(A_q_expanded.shape[0]) * top_k_num
        gemm1_output_by_slot = torch.empty((total_routed_slots, N), dtype=out_dtype, device=w1.device)
        host_signal_sync = torch.zeros(get_host_signal_sync_size(), dtype=torch.int8, device=w1.device)
        pow_headers = [get_pinned_pool().acquire() for _ in range(E)]

        tile_m = pearl_config.settings.tile_size_m
        tile_n = pearl_config.settings.tile_size_n
        tile_k = pearl_config.settings.tile_size_k

        try:
            for expert_index in range(E):
                routing_start, expert_slot_count = layout.expert_slice(expert_index)
                if expert_slot_count == 0:
                    continue
                expert_weight_start = expert_index * N
                expert_weight_end = expert_weight_start + N
                expert_output = gemm1_output_by_slot[
                    routing_start : routing_start + expert_slot_count
                ]
                pearl_moe_expert_gemm(
                    A_q_e=A_q_by_expert[routing_start : routing_start + expert_slot_count],
                    B_e=B_stacked[expert_weight_start:expert_weight_end],
                    A_scales_e=A_scales_by_expert[
                        routing_start : routing_start + expert_slot_count
                    ],
                    B_scales_e=self.w1_scale[expert_index],
                    EAL_e=EAL_by_expert[routing_start : routing_start + expert_slot_count],
                    EAL_fp16_e=EAL_fp16_by_expert[
                        routing_start : routing_start + expert_slot_count
                    ],
                    EBR_e=EBR[expert_weight_start:expert_weight_end],
                    EBR_fp16_e=EBR_fp16[expert_weight_start:expert_weight_end],
                    EAR_R_major=EAR_R_major,
                    EBL_R_major=EBL_R_major,
                    EAR_K_major=EAR_K_major,
                    EBL_K_major=EBL_K_major,
                    C_e=expert_output,
                    host_signal_header_pinned=pow_headers[expert_index],
                    host_signal_sync=host_signal_sync,
                    pow_target=ctx.pow_target,
                    pow_key=ctx.pow_key,
                    tile_size_m=tile_m,
                    tile_size_n=tile_n,
                    tile_size_k=tile_k,
                )

                expert_slot_indices = layout.slot_indices[
                    routing_start : routing_start + expert_slot_count
                ]
                useful_mask = expert_slot_indices >= challenge_rows * top_k_num
                if not bool(useful_mask.any()):
                    continue
                useful_slots = expert_slot_indices[useful_mask] - (challenge_rows * top_k_num)
                useful_output = expert_output[useful_mask]
                if apply_router_weight_on_input:
                    expert_weights = topk_weights.reshape(-1)[useful_slots]
                    useful_output = useful_output * expert_weights.unsqueeze(-1)
                cache_flat[useful_slots] = useful_output
        except Exception:
            for header in pow_headers:
                get_pinned_pool().release(header)
            raise

        event = torch.cuda.Event()
        event.record()
        schedule_moe_status_check(
            event=event,
            runtime=runtime,
            job=job,
            pow_headers=pow_headers,
            A_q_expanded=A_q_expanded,
            B_stacked=B_stacked,
            routing_data=layout.token_indices,
            routing_offsets=layout.routing_offsets_host,
            num_experts=E,
            n_per_expert=N,
            top_k=top_k_num,
            challenge_rows=challenge_rows,
            layer_id=_moe_layer_name(self._layer),
        )
        emit_probe(
            "moe_useful_gemm_launched",
            job_id=job.job_id.hex(),
            m=int(A_q_expanded.shape[0]),
            useful_m=num_tokens,
            n_per_expert=N,
            k=K,
            experts=E,
            top_k=top_k_num,
        )

    def _w2_smooth_per_token(
        self,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor | None:
        w2_smooth = self._get_smooth_scale("w2_smooth_quant_scale")
        if w2_smooth is None:
            return None
        return w2_smooth[topk_ids.reshape(-1)]
