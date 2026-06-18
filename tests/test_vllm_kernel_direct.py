from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")


def test_pearl_shim_quantize_applies_reciprocal_smooth_scale():
    from akoya_vllm_miner.vllm.pearl_gemm import quantize

    x = torch.tensor([[2.0, 4.0]], dtype=torch.float32)
    smooth_scale = torch.tensor([[0.5, 2.0]], dtype=torch.float32)
    x_q = torch.empty_like(x, dtype=torch.int8)
    x_s = torch.empty((1, 1), dtype=torch.float32)

    quantize(x, x_q, x_s, max_val=63, smooth_scale=smooth_scale)

    expected_work = x * smooth_scale
    expected_scale = expected_work.abs().amax(dim=1, keepdim=True) / 63.0
    expected_q = torch.round(expected_work / expected_scale).to(torch.int8)
    assert torch.equal(x_q, expected_q)
    assert torch.allclose(x_s, expected_scale)


def test_pearl_kernel_apply_weights_has_compile_safe_vanilla_path(monkeypatch):
    pytest.importorskip("vllm")
    import vllm_miner.vllm_kernels as kernels

    monkeypatch.setenv("AKOYA_VLLM_POOL_ENABLED", "1")
    monkeypatch.setattr(kernels, "_torch_is_compiling", lambda: True)
    monkeypatch.setattr(
        kernels,
        "akoya_useful_linear",
        lambda *_, **__: (_ for _ in ()).throw(AssertionError("Akoya custom op should not run during compile")),
    )
    monkeypatch.setattr(
        kernels,
        "pearl_gemm_vanilla",
        lambda a, b, scale_a, scale_b, out_dtype: torch.full((a.shape[0], b.shape[0]), 13, dtype=out_dtype),
    )

    kernel = kernels.PearlKernel.__new__(kernels.PearlKernel)
    kernel.mining_enabled = True
    kernel.activation_bits = 8
    kernel.w_q_name = "weight"
    kernel.w_s_name = "weight_scale"
    kernel.i_s_name = "input_scale"
    kernel.i_zp_name = "input_zero_point"
    kernel.azp_adj_name = "azp_adj"
    kernel._get_layer_params = lambda layer: (
        layer.weight,
        layer.weight_scale,
        None,
        None,
        None,
    )

    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(torch.zeros((5, 3), dtype=torch.int8), requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(torch.ones((5, 1), dtype=torch.float32), requires_grad=False)

    result = kernel.apply_weights(layer, torch.ones((2, 3), dtype=torch.float16))

    assert result.shape == (2, 5)
    assert result[0, 0].item() == 13


def test_pearl_kernel_compile_path_uses_graph_useful_op_when_enabled(monkeypatch):
    pytest.importorskip("vllm")
    import vllm_miner.vllm_kernels as kernels

    monkeypatch.setenv("AKOYA_VLLM_POOL_ENABLED", "1")
    monkeypatch.setenv("AKOYA_VLLM_MINE_DURING_COMPILE", "1")
    monkeypatch.setattr(kernels, "_torch_is_compiling", lambda: True)
    monkeypatch.setattr(kernels.config, "should_use_noisy_gemm", lambda m, n, k: True)
    monkeypatch.setattr(
        kernels,
        "pearl_gemm_vanilla",
        lambda *_, **__: (_ for _ in ()).throw(AssertionError("vanilla GEMM should not run")),
    )
    called = {}

    def fake_useful_linear(a, b, scale_a, scale_b, layer_name, out_dtype_code):
        del scale_a, scale_b, out_dtype_code
        called["shape"] = (tuple(a.shape), tuple(b.shape))
        called["layer_name"] = layer_name
        return torch.full((a.shape[0], b.shape[0]), 17, dtype=torch.float16)

    monkeypatch.setattr(kernels, "akoya_useful_linear", fake_useful_linear)

    kernel = kernels.PearlKernel.__new__(kernels.PearlKernel)
    kernel.mining_enabled = True
    kernel.w_q_name = "weight"
    kernel.w_s_name = "weight_scale"
    kernel.i_s_name = "input_scale"
    kernel.i_zp_name = "input_zero_point"
    kernel.azp_adj_name = "azp_adj"
    kernel._get_layer_params = lambda layer: (
        layer.weight,
        layer.weight_scale,
        None,
        None,
        None,
    )

    layer = torch.nn.Module()
    layer.prefix = "model.layers.0.self_attn.qkv_proj"
    layer.weight = torch.nn.Parameter(torch.zeros((5, 3), dtype=torch.int8), requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(torch.ones((5, 1), dtype=torch.float32), requires_grad=False)

    result = kernel.apply_weights(layer, torch.ones((2, 3), dtype=torch.float16))

    assert called["shape"] == ((2, 3), (5, 3))
    assert called["layer_name"] == "model.layers.0.self_attn.qkv_proj"
    assert result.shape == (2, 5)
    assert result[0, 0].item() == 17


def test_pearl_kernel_calls_akoya_useful_custom_op(monkeypatch, tmp_path):
    pytest.importorskip("vllm")
    import vllm_miner.vllm_kernels as kernels
    from akoya_vllm_miner.progress import RUNTIME_COUNTERS

    probe_path = tmp_path / "probe.jsonl"
    monkeypatch.setenv("AKOYA_VLLM_PROBE_FILE", str(probe_path))
    monkeypatch.setenv("AKOYA_VLLM_PROBE_LEVEL", "verbose")
    monkeypatch.setenv("AKOYA_VLLM_POOL_ENABLED", "1")
    monkeypatch.delenv("AKOYA_VLLM_LAYER_IDS", raising=False)
    monkeypatch.delenv("AKOYA_VLLM_LAYER_PATTERNS", raising=False)
    monkeypatch.setattr(
        kernels,
        "quant_8bit",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("useful layer should use mining 7-bit quantization")
        ),
    )
    called = {}
    before = RUNTIME_COUNTERS.as_dict()

    def fake_useful_linear(a, b, scale_a, scale_b, layer_name, out_dtype_code):
        del scale_a, scale_b, layer_name, out_dtype_code
        called["shape"] = (tuple(a.shape), tuple(b.shape))
        return torch.full((a.shape[0], b.shape[0]), 3, dtype=torch.float16)

    monkeypatch.setattr(kernels, "akoya_useful_linear", fake_useful_linear)
    monkeypatch.setattr(kernels.config, "should_use_noisy_gemm", lambda m, n, k: True)

    kernel = kernels.PearlKernel.__new__(kernels.PearlKernel)
    kernel.mining_enabled = True
    kernel.w_q_name = "weight"
    kernel.w_s_name = "weight_scale"
    kernel.i_s_name = "input_scale"
    kernel.i_zp_name = "input_zero_point"
    kernel.azp_adj_name = "azp_adj"
    kernel._get_layer_params = lambda layer: (
        layer.weight,
        layer.weight_scale,
        None,
        None,
        None,
    )

    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(torch.zeros((5, 3), dtype=torch.int8), requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(torch.ones((5, 1), dtype=torch.float32), requires_grad=False)

    x = torch.ones((2, 3), dtype=torch.float16)
    result = kernel.apply_weights(layer, x)

    assert called["shape"] == ((2, 3), (5, 3))
    assert result.shape == (2, 5)
    assert result[0, 0].item() == 3
    after = RUNTIME_COUNTERS.as_dict()
    assert after["akoya_vllm_pearl_kernel_apply_total"] == (
        before["akoya_vllm_pearl_kernel_apply_total"] + 1
    )
    assert after["akoya_vllm_pearl_kernel_eligible_total"] == (
        before["akoya_vllm_pearl_kernel_eligible_total"] + 1
    )
    events = [json.loads(line)["event"] for line in probe_path.read_text(encoding="utf-8").splitlines()]
    assert "pearl_kernel_apply" in events
    assert "pearl_kernel_eligible" in events


def test_pearl_kernel_records_skipped_small_decode(monkeypatch):
    pytest.importorskip("vllm")
    import vllm_miner.vllm_kernels as kernels
    from akoya_vllm_miner.progress import RUNTIME_COUNTERS

    before = RUNTIME_COUNTERS.as_dict()
    monkeypatch.setattr(kernels.config, "should_use_noisy_gemm", lambda m, n, k: False)

    kernel = kernels.PearlKernel.__new__(kernels.PearlKernel)
    kernel.mining_enabled = True
    kernel.w_q_name = "weight"
    kernel.w_s_name = "weight_scale"
    kernel.i_s_name = "input_scale"
    kernel.i_zp_name = "input_zero_point"
    kernel.azp_adj_name = "azp_adj"
    kernel._get_layer_params = lambda layer: (
        layer.weight,
        layer.weight_scale,
        None,
        None,
        None,
    )

    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(torch.zeros((5, 3), dtype=torch.int8), requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(torch.ones((5, 1), dtype=torch.float32), requires_grad=False)
    monkeypatch.setattr(
        kernels,
        "pearl_gemm_vanilla",
        lambda a, b, scale_a, scale_b, out_dtype: torch.zeros((a.shape[0], b.shape[0]), dtype=out_dtype),
    )

    result = kernel.apply_weights(layer, torch.ones((1, 3), dtype=torch.float16))

    assert result.shape == (1, 5)
    after = RUNTIME_COUNTERS.as_dict()
    assert after["akoya_vllm_pearl_kernel_apply_total"] == (
        before["akoya_vllm_pearl_kernel_apply_total"] + 1
    )
    assert after["akoya_vllm_pearl_kernel_skipped_total"] == (
        before["akoya_vllm_pearl_kernel_skipped_total"] + 1
    )


def test_pearl_kernel_no_pool_uses_vanilla_without_akoya_wrapper(monkeypatch):
    pytest.importorskip("vllm")
    import vllm_miner.vllm_kernels as kernels

    monkeypatch.setenv("AKOYA_VLLM_POOL_ENABLED", "0")
    monkeypatch.setattr(kernels.config, "should_use_noisy_gemm", lambda m, n, k: True)
    monkeypatch.setattr(
        kernels,
        "akoya_useful_linear",
        lambda *_, **__: (_ for _ in ()).throw(AssertionError("Akoya custom op should be disabled")),
    )
    monkeypatch.setattr(
        kernels,
        "pearl_gemm_vanilla",
        lambda a, b, scale_a, scale_b, out_dtype: torch.full((a.shape[0], b.shape[0]), 5, dtype=out_dtype),
    )

    kernel = kernels.PearlKernel.__new__(kernels.PearlKernel)
    kernel.mining_enabled = True
    kernel.w_q_name = "weight"
    kernel.w_s_name = "weight_scale"
    kernel.i_s_name = "input_scale"
    kernel.i_zp_name = "input_zero_point"
    kernel.azp_adj_name = "azp_adj"
    kernel._get_layer_params = lambda layer: (
        layer.weight,
        layer.weight_scale,
        None,
        None,
        None,
    )

    layer = torch.nn.Module()
    layer.prefix = "model.layers.0.self_attn.qkv_proj"
    layer.weight = torch.nn.Parameter(torch.zeros((5, 3), dtype=torch.int8), requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(torch.ones((5, 1), dtype=torch.float32), requires_grad=False)

    result = kernel.apply_weights(layer, torch.ones((2, 3), dtype=torch.float16))

    assert result.shape == (2, 5)
    assert result[0, 0].item() == 5


def test_pearl_kernel_uses_vanilla_for_non_eligible_layer(monkeypatch):
    pytest.importorskip("vllm")
    import vllm_miner.vllm_kernels as kernels

    monkeypatch.setenv("AKOYA_VLLM_POOL_ENABLED", "1")
    monkeypatch.setenv("AKOYA_VLLM_LAYER_IDS", "model.layers.0.self_attn.qkv_proj")
    monkeypatch.delenv("AKOYA_VLLM_LAYER_PATTERNS", raising=False)
    monkeypatch.setattr(kernels.config, "should_use_noisy_gemm", lambda m, n, k: True)
    quantized = {}
    monkeypatch.setattr(
        kernels,
        "quant_7bit",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("non-mining layer should not use mining 7-bit quantization")
        ),
    )

    def fake_quant_8bit(x):
        quantized["used"] = "8bit"
        return x.to(torch.int8), torch.ones((x.shape[0], 1), dtype=torch.float32), None

    monkeypatch.setattr(kernels, "quant_8bit", fake_quant_8bit)
    monkeypatch.setattr(
        kernels,
        "akoya_useful_linear",
        lambda *_, **__: (_ for _ in ()).throw(AssertionError("useful custom op should be skipped")),
    )
    monkeypatch.setattr(
        kernels,
        "pearl_gemm_vanilla",
        lambda a, b, scale_a, scale_b, out_dtype: torch.full((a.shape[0], b.shape[0]), 7, dtype=out_dtype),
    )

    kernel = kernels.PearlKernel.__new__(kernels.PearlKernel)
    kernel.mining_enabled = True
    kernel.activation_bits = 8
    kernel.w_q_name = "weight"
    kernel.w_s_name = "weight_scale"
    kernel.i_s_name = "input_scale"
    kernel.i_zp_name = "input_zero_point"
    kernel.azp_adj_name = "azp_adj"
    kernel._get_layer_params = lambda layer: (
        layer.weight,
        layer.weight_scale,
        None,
        None,
        None,
    )

    layer = torch.nn.Module()
    layer.prefix = "model.layers.1.self_attn.qkv_proj"
    layer.weight = torch.nn.Parameter(torch.zeros((5, 3), dtype=torch.int8), requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(torch.ones((5, 1), dtype=torch.float32), requires_grad=False)

    result = kernel.apply_weights(layer, torch.ones((2, 3), dtype=torch.float16))

    assert result.shape == (2, 5)
    assert result[0, 0].item() == 7
    assert quantized["used"] == "8bit"


def test_pearl_kernel_no_layer_allowlist_means_all_pool_layers_are_eligible(monkeypatch):
    pytest.importorskip("vllm")
    import vllm_miner.vllm_kernels as kernels

    monkeypatch.setenv("AKOYA_VLLM_POOL_ENABLED", "1")
    monkeypatch.delenv("AKOYA_VLLM_LAYER_IDS", raising=False)
    monkeypatch.delenv("AKOYA_VLLM_LAYER_PATTERNS", raising=False)

    assert kernels._layer_is_mining_eligible("model.layers.23.mlp.down_proj")


def test_pearl_kernel_layer_pattern_filter_matches_globs(monkeypatch):
    pytest.importorskip("vllm")
    import vllm_miner.vllm_kernels as kernels

    monkeypatch.setenv("AKOYA_VLLM_POOL_ENABLED", "1")
    monkeypatch.delenv("AKOYA_VLLM_LAYER_IDS", raising=False)
    monkeypatch.setenv("AKOYA_VLLM_LAYER_PATTERNS", "model.layers.*.mlp.gate_up_proj")

    assert kernels._layer_is_mining_eligible("model.layers.3.mlp.gate_up_proj")
    assert not kernels._layer_is_mining_eligible("model.layers.3.self_attn.qkv_proj")


def test_layer_pattern_matcher_supports_star_without_fnmatch(monkeypatch):
    pytest.importorskip("vllm")
    import vllm_miner.vllm_kernels as kernels

    assert kernels._layer_pattern_matches("model.layers.3.mlp.gate_up_proj", "model.layers.*.mlp.*")
    assert kernels._layer_pattern_matches("model.layers.3.mlp.gate_up_proj", "*.gate_up_proj")
    assert kernels._layer_pattern_matches("model.layers.3.mlp.gate_up_proj", "model.layers.3.*")
    assert not kernels._layer_pattern_matches("model.layers.3.mlp.down_proj", "*.gate_up_proj")


def test_pearl_kernel_exact_layer_ids_and_patterns_are_additive(monkeypatch):
    pytest.importorskip("vllm")
    import vllm_miner.vllm_kernels as kernels

    monkeypatch.setenv("AKOYA_VLLM_POOL_ENABLED", "1")
    monkeypatch.setenv("AKOYA_VLLM_LAYER_IDS", "model.layers.0.self_attn.qkv_proj")
    monkeypatch.setenv("AKOYA_VLLM_LAYER_PATTERNS", "model.layers.*.mlp.down_proj")

    assert kernels._layer_is_mining_eligible("model.layers.0.self_attn.qkv_proj")
    assert kernels._layer_is_mining_eligible("model.layers.7.mlp.down_proj")
    assert not kernels._layer_is_mining_eligible("model.layers.7.mlp.gate_up_proj")


def test_pearl_kernel_uses_custom_op_fallback_when_no_akoya_job(monkeypatch):
    pytest.importorskip("vllm")
    import vllm_miner.vllm_kernels as kernels

    monkeypatch.setenv("AKOYA_VLLM_POOL_ENABLED", "1")
    monkeypatch.setenv("AKOYA_VLLM_LAYER_IDS", "model.layers.0.self_attn.qkv_proj")
    monkeypatch.setattr(kernels.config, "should_use_noisy_gemm", lambda m, n, k: True)
    called = {}

    def fake_useful_linear(a, b, scale_a, scale_b, layer_name, out_dtype_code):
        del scale_a, scale_b, out_dtype_code
        called["shape"] = (tuple(a.shape), tuple(b.shape))
        called["layer_name"] = layer_name
        return torch.full((a.shape[0], b.shape[0]), 11, dtype=torch.float16)

    monkeypatch.setattr(kernels, "akoya_useful_linear", fake_useful_linear)

    kernel = kernels.PearlKernel.__new__(kernels.PearlKernel)
    kernel.mining_enabled = True
    kernel.w_q_name = "weight"
    kernel.w_s_name = "weight_scale"
    kernel.i_s_name = "input_scale"
    kernel.i_zp_name = "input_zero_point"
    kernel.azp_adj_name = "azp_adj"
    kernel._get_layer_params = lambda layer: (
        layer.weight,
        layer.weight_scale,
        None,
        None,
        None,
    )

    layer = torch.nn.Module()
    layer.prefix = "model.layers.0.self_attn.qkv_proj"
    layer.weight = torch.nn.Parameter(torch.zeros((5, 3), dtype=torch.int8), requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(torch.ones((5, 1), dtype=torch.float32), requires_grad=False)

    result = kernel.apply_weights(layer, torch.ones((2, 3), dtype=torch.float16))

    assert called["shape"] == ((2, 3), (5, 3))
    assert called["layer_name"] == "model.layers.0.self_attn.qkv_proj"
    assert result.shape == (2, 5)
    assert result[0, 0].item() == 11


def test_mining_kernel_constructor_does_not_own_pool_connection(monkeypatch):
    pytest.importorskip("vllm")
    import vllm_miner.vllm_kernels as kernels

    kernel = kernels.PearlKernel.__new__(kernels.PearlKernel)
    monkeypatch.setattr(
        kernels.Int8ScaledMMLinearKernel,
        "__init__",
        lambda self, c, layer_param_names: None,
    )

    kernels.PearlKernel.__init__(
        kernel,
        c=object(),
        layer_param_names=["weight", "weight_scale", "input_scale", "input_zero_point", "azp_adj"],
        mining_enabled=True,
    )

    assert kernel.mining_enabled is True
    assert kernel.w_q_name == "weight"
