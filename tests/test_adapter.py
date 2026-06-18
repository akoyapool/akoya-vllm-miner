from __future__ import annotations

import numpy as np

from akoya_vllm_miner.consensus.adapter import (
    AdapterContext,
    adapter_overhead_ratio,
    apply_adapter,
    correction,
    derive_adapter,
)


def context(seed: bytes = b"a" * 32) -> AdapterContext:
    return AdapterContext(
        pool_id="akoya-a",
        job_id="job-1",
        model_id="toy/int7",
        layer_id="layers.0.mlp.down_proj",
        sigma=5,
        adapter_seed=seed,
    )


def test_adapter_is_deterministic(int7_matrix):
    b = int7_matrix(1024, 16, 10)

    one = derive_adapter(context(), b, q=8)
    two = derive_adapter(context(), b, q=8)

    assert one.k_indices == two.k_indices
    assert np.array_equal(one.deltas, two.deltas)
    assert one.fingerprint() == two.fingerprint()


def test_adapter_seed_separates_hash_b_material(int7_matrix):
    b = int7_matrix(1024, 16, 11)

    one = derive_adapter(context(b"a" * 32), b, q=8)
    two = derive_adapter(context(b"b" * 32), b, q=8)

    assert one.fingerprint() != two.fingerprint()
    assert one.k_indices != two.k_indices or not np.array_equal(one.deltas, two.deltas)


def test_adapter_respects_int7_headroom():
    b = np.full((1024, 16), 64, dtype=np.int8)

    spec = derive_adapter(context(), b, q=8)
    b_star = apply_adapter(b, spec)

    assert b_star.max() <= 64
    assert b_star.min() >= -64
    for i, k_idx in enumerate(spec.k_indices):
        positive_overflows = spec.deltas[i] == 1
        assert not np.any(positive_overflows & (b[k_idx] == 64))


def test_sparse_correction_recovers_unadapted_gemm(int7_matrix):
    a = int7_matrix(16, 1024, 12)
    b = int7_matrix(1024, 16, 13)
    spec = derive_adapter(context(), b, q=8)
    b_star = apply_adapter(b, spec)

    baseline = a.astype(np.int32) @ b.astype(np.int32)
    adapted = a.astype(np.int32) @ b_star.astype(np.int32)
    corrected = adapted - correction(a, spec)

    assert np.array_equal(corrected, baseline)


def test_adapter_q8_overhead_is_under_two_percent(int7_matrix):
    b = int7_matrix(1024, 16, 14)
    spec = derive_adapter(context(), b, q=8)

    assert adapter_overhead_ratio(spec) < 0.02
