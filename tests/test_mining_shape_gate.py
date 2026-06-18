from __future__ import annotations

from vllm_miner.config import Config


def test_default_shape_gate_allows_large_prefill_batches():
    config = Config()

    assert config.should_use_noisy_gemm(m=1024, n=2048, k=1024) is True
    assert config.should_use_noisy_gemm(m=1024, n=2048, k=2048) is True
    assert config.should_use_noisy_gemm(m=1024, n=5632, k=2048) is True
    assert config.should_use_noisy_gemm(m=1024, n=11264, k=2048) is True


def test_default_shape_gate_skips_small_decode_and_prefill_gemms():
    config = Config()

    assert config.should_use_noisy_gemm(m=1, n=2048, k=2048) is False
    assert config.should_use_noisy_gemm(m=7, n=2048, k=2048) is False
    assert config.should_use_noisy_gemm(m=26, n=11264, k=2048) is False
    assert config.should_use_noisy_gemm(m=640, n=11264, k=2048) is False


def test_default_moe_shape_gate_uses_dense_min_m_policy():
    config = Config()

    assert config.should_use_moe_gemm(
        m=1023,
        n_per_expert=1024,
        k=4096,
        num_experts=16,
    ) is False
    assert config.should_use_moe_gemm(
        m=1024,
        n_per_expert=1024,
        k=4096,
        num_experts=16,
    ) is True


def test_moe_shape_gate_does_not_require_dense_per_expert_n():
    config = Config()

    assert config.should_use_moe_gemm(
        m=1024,
        n_per_expert=1024,
        k=4096,
        num_experts=16,
    ) is True


def test_default_shape_gate_skips_native_unaligned_n():
    config = Config()

    assert config.should_use_noisy_gemm(m=1024, n=250, k=2048) is False
    assert config.should_use_noisy_gemm(m=1024, n=257, k=2048) is False


def test_default_shape_gate_skips_invalid_k_for_r64():
    config = Config()

    assert config.should_use_noisy_gemm(m=1024, n=2048, k=960) is False
    assert config.should_use_noisy_gemm(m=1024, n=2048, k=1000) is False
    assert config.should_use_noisy_gemm(m=1024, n=2048, k=32768) is False


def test_shape_gate_thresholds_are_env_tunable(monkeypatch):
    monkeypatch.setenv("AKOYA_VLLM_MIN_GEMM_M", "128")
    monkeypatch.setenv("AKOYA_VLLM_MIN_GEMM_N", "2048")
    monkeypatch.setenv("AKOYA_VLLM_MIN_TILES", "1")
    config = Config()

    assert config.should_use_noisy_gemm(m=26, n=2048, k=2048) is False
    assert config.should_use_noisy_gemm(m=128, n=2048, k=2048) is True


def test_shape_gate_reads_runtime_env_after_config_construction(monkeypatch):
    config = Config()

    assert config.should_use_noisy_gemm(m=1024, n=2048, k=2048) is True

    monkeypatch.setenv("AKOYA_VLLM_MIN_GEMM_M", "2048")

    assert config.should_use_noisy_gemm(m=1024, n=2048, k=2048) is False
    assert config.should_use_noisy_gemm(m=2048, n=2048, k=2048) is True


def test_shape_gate_tile_threshold_is_env_tunable(monkeypatch):
    monkeypatch.setenv("AKOYA_VLLM_MIN_GEMM_M", "2")
    monkeypatch.setenv("AKOYA_VLLM_MIN_TILES", "1024")
    config = Config()

    assert config.should_use_noisy_gemm(m=32, n=2048, k=2048) is False
    assert config.should_use_noisy_gemm(m=64, n=2048, k=2048) is True


def test_shape_gate_decode_mining_requires_explicit_opt_in(monkeypatch):
    monkeypatch.setenv("AKOYA_VLLM_MIN_GEMM_M", "32")
    monkeypatch.setenv("AKOYA_VLLM_MIN_TILES", "1")
    config = Config()

    assert config.should_use_noisy_gemm(m=8, n=2048, k=2048) is False

    monkeypatch.setenv("AKOYA_VLLM_MINE_DECODE", "1")
    config = Config()

    assert config.should_use_noisy_gemm(m=8, n=2048, k=2048) is True
