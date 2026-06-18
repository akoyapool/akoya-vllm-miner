from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from akoya_vllm_miner.runtime.moe_routing import (  # noqa: E402
    build_routing_data,
    get_build_routing_data_scratchpad_bytes,
)


def test_build_routing_data_groups_slots_by_expert():
    topk_ids = torch.tensor([[1, 0], [2, 1], [0, 2]], dtype=torch.int32)
    routed_slots = int(topk_ids.numel())
    routing_data = torch.empty(routed_slots, dtype=torch.int32)
    slot_indices = torch.empty(routed_slots, dtype=torch.int32)
    routing_offsets = torch.empty(3, dtype=torch.int32)

    build_routing_data(
        topk_ids,
        routing_data,
        slot_indices,
        routing_offsets,
        routing_scratchpad=None,
        num_experts=3,
    )

    assert routing_data.tolist() == [0, 2, 0, 1, 1, 2]
    assert slot_indices.tolist() == [1, 4, 0, 3, 2, 5]
    assert routing_offsets.tolist() == [2, 4, 6]


def test_routing_scratchpad_size_is_nonzero():
    assert get_build_routing_data_scratchpad_bytes(0) == 8
    assert get_build_routing_data_scratchpad_bytes(4) == 32
