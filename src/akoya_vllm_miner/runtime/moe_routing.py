from __future__ import annotations

import torch


def get_build_routing_data_scratchpad_bytes(num_routed_slots: int) -> int:
    return max(1, int(num_routed_slots)) * 8


def build_routing_data(
    topk_ids: torch.Tensor,
    routing_data: torch.Tensor,
    slot_indices: torch.Tensor,
    routing_offsets: torch.Tensor,
    routing_scratchpad: torch.Tensor | None,
    num_experts: int,
) -> None:
    del routing_scratchpad
    if topk_ids.ndim != 2:
        raise ValueError("topk_ids must be a 2D tensor")
    flat_experts = topk_ids.to(torch.int32).reshape(-1)
    flat_slots = torch.arange(flat_experts.numel(), device=topk_ids.device, dtype=torch.int32)
    order = torch.argsort(flat_experts, stable=True)
    sorted_experts = flat_experts[order]
    sorted_slots = flat_slots[order]
    top_k = int(topk_ids.shape[1])
    routing_data.copy_(torch.div(sorted_slots, top_k, rounding_mode="floor").to(torch.int32))
    slot_indices.copy_(sorted_slots.to(torch.int32))
    counts = torch.bincount(sorted_experts.to(torch.int64), minlength=int(num_experts))[
        : int(num_experts)
    ]
    routing_offsets.copy_(torch.cumsum(counts, dim=0).to(torch.int32))
