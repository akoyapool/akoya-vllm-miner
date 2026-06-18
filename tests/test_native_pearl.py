from __future__ import annotations

import pytest

from akoya_vllm_miner.consensus.adapter import AdapterContext, apply_adapter, derive_adapter
from akoya_vllm_miner.native.pearl import is_available, verify_adapted_plain_proof


pytestmark = pytest.mark.native_pearl


def test_adapted_b_passes_native_plain_proof_when_binding_available(int7_matrix):
    if not is_available():
        pytest.skip("pearl_mining binding is not installed")

    a = int7_matrix(16, 1024, 51)
    b = int7_matrix(1024, 16, 52)
    adapter = derive_adapter(
        AdapterContext(
            pool_id="akoya-a",
            job_id="native-job",
            model_id="toy/int7",
            layer_id="layers.0.mlp.down_proj",
            sigma=30,
            adapter_seed=b"n" * 32,
        ),
        b,
        q=8,
    )
    b_star = apply_adapter(b, adapter)

    result = verify_adapted_plain_proof(a_matrix=a, b_star=b_star)

    assert result.available
    assert result.ok, result.message
