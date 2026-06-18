from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


pytestmark = pytest.mark.vllm


def _fresh_vllm_timeout_seconds() -> float:
    return float(os.getenv("AKOYA_VLLM_TEST_FRESH_IMPORT_TIMEOUT", "240"))


def _pearl_model_config_path() -> Path | None:
    configured = os.getenv("AKOYA_VLLM_TEST_PEARL_CONFIG", "").strip()
    candidates = [Path(configured)] if configured else []
    candidates.append(Path("models/tinyllama-pearl-int7/config.json"))
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _first_quant_scheme_dict(pearl_config):
    for layer_name in (
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.mlp.gate_proj",
        "model.layers.0.mlp.experts",
    ):
        scheme_dict = pearl_config.get_scheme_dict(None, layer_name)
        if scheme_dict is not None:
            return scheme_dict
    for scheme_dict in pearl_config.target_scheme_map.values():
        if scheme_dict.get("weights") is not None and scheme_dict.get("input_activations") is not None:
            return scheme_dict
    return None


def test_vllm_environment_probe():
    if importlib.util.find_spec("vllm") is None:
        pytest.skip("vLLM is not installed in this environment")

    import vllm  # type: ignore[import-not-found]

    assert vllm is not None


def test_vllm_general_plugin_registers_pearl_in_fresh_process():
    if importlib.util.find_spec("vllm") is None:
        pytest.skip("vLLM is not installed in this environment")

    code = """
from vllm.plugins import load_general_plugins
load_general_plugins()
from vllm.model_executor.layers.quantization import get_quantization_config
cls = get_quantization_config("pearl")
print(cls.__module__ + ":" + cls.__name__)
"""
    env = os.environ.copy()
    env["VLLM_PLUGINS"] = "akoya_vllm_miner"
    result = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        timeout=_fresh_vllm_timeout_seconds(),
    )

    assert result.returncode == 0, result.stderr
    assert "akoya_vllm_miner.vllm.quantization.config:PearlConfig" in result.stdout


def test_vllm_plugin_and_scheme_emit_probe_events_in_fresh_process(tmp_path):
    if importlib.util.find_spec("vllm") is None:
        pytest.skip("vLLM is not installed in this environment")
    if not Path("models/tinyllama-pearl-int7/config.json").exists():
        pytest.skip("local Pearl-quantized TinyLlama config is not available")

    probe_path = tmp_path / "probe.jsonl"
    code = """
import json
from pathlib import Path
from vllm.plugins import load_general_plugins
load_general_plugins()
from vllm.model_executor.layers.quantization import get_quantization_config
cls = get_quantization_config("pearl")
config_data = json.loads(Path("models/tinyllama-pearl-int7/config.json").read_text())
pearl_config = cls.from_config(config_data["quantization_config"])
scheme_dict = pearl_config.get_scheme_dict(None, "model.layers.0.self_attn.q_proj")
pearl_config._get_scheme_from_parts(
    scheme_dict["weights"],
    scheme_dict["input_activations"],
    scheme_dict.get("format"),
    "model.layers.0.self_attn.q_proj",
)
"""
    env = os.environ.copy()
    env["VLLM_PLUGINS"] = "akoya_vllm_miner"
    env["AKOYA_VLLM_PROBE_FILE"] = str(probe_path)
    result = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        timeout=_fresh_vllm_timeout_seconds(),
    )

    assert result.returncode == 0, result.stderr
    events = [json.loads(line)["event"] for line in probe_path.read_text(encoding="utf-8").splitlines()]
    assert "plugin_registered" in events
    assert "pearl_config_from_config" in events
    assert "pearl_scheme_selected" in events


def test_tinyllama_quantization_config_resolves_mining_scheme():
    if importlib.util.find_spec("vllm") is None:
        pytest.skip("vLLM is not installed in this environment")

    model_config = _pearl_model_config_path()
    if model_config is None:
        pytest.skip("local Pearl-quantized TinyLlama config is not available")

    from vllm_miner.vllm_config import PearlConfig
    from vllm_miner.vllm_scheme import PearlScheme

    config_data = json.loads(model_config.read_text(encoding="utf-8"))
    pearl_config = PearlConfig.from_config(config_data["quantization_config"])
    scheme_dict = _first_quant_scheme_dict(pearl_config)

    assert scheme_dict is not None
    scheme = pearl_config._get_scheme_from_parts(
        scheme_dict["weights"],
        scheme_dict["input_activations"],
        scheme_dict.get("format"),
        "model.layers.0.self_attn.q_proj",
    )

    assert isinstance(scheme, PearlScheme)
    assert scheme.mining_enabled is True
    assert scheme.activation_bits == 7


def test_pearl_int7_scheme_keeps_activation_bits_for_non_mining_paths():
    if importlib.util.find_spec("vllm") is None:
        pytest.skip("vLLM is not installed in this environment")

    model_config = _pearl_model_config_path()
    if model_config is None:
        pytest.skip("local Pearl-quantized config is not available")

    from vllm_miner.vllm_config import PearlConfig

    config_data = json.loads(model_config.read_text(encoding="utf-8"))
    pearl_config = PearlConfig.from_config(config_data["quantization_config"])
    scheme_dict = _first_quant_scheme_dict(pearl_config)
    assert scheme_dict is not None
    scheme = pearl_config._get_scheme_from_parts(
        scheme_dict["weights"],
        scheme_dict["input_activations"],
        scheme_dict.get("format"),
        "model.layers.0.self_attn.q_proj",
    )

    assert scheme.activation_bits == 7

    from akoya_vllm_miner.vllm.dense.kernels import PearlKernel
    from vllm.model_executor.kernels.linear.scaled_mm import Int8ScaledMMLinearLayerConfig

    kernel = PearlKernel(
        c=Int8ScaledMMLinearLayerConfig(
            is_channelwise=True,
            is_static_input_scheme=False,
            input_symmetric=True,
        ),
        layer_param_names=["weight", "weight_scale", "input_scale", "input_zero_point", "azp_adj"],
        mining_enabled=False,
        activation_bits=scheme.activation_bits,
    )
    assert kernel.activation_bits == 7


def test_pearl_quantization_config_selects_moe_method_for_fused_moe_layer():
    if importlib.util.find_spec("vllm") is None:
        pytest.skip("vLLM is not installed in this environment")

    model_config = _pearl_model_config_path()
    if model_config is None:
        pytest.skip("local Pearl-quantized config is not available")

    import torch
    from vllm.model_executor.layers.fused_moe import FusedMoE
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )
    from vllm_miner.pearl_moe_method import PearlMoEMethod
    from vllm_miner.vllm_config import PearlConfig

    config_data = json.loads(model_config.read_text(encoding="utf-8"))
    pearl_config = PearlConfig.from_config(config_data["quantization_config"])
    moe_config = FusedMoEConfig(
        num_experts=4,
        experts_per_token=2,
        hidden_dim=2048,
        intermediate_size_per_partition=256,
        num_local_experts=4,
        num_logical_experts=4,
        activation=MoEActivation.SILU,
        device="cpu",
        routing_method=RoutingMethodType.Default,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=torch.bfloat16,
    )
    layer = object.__new__(FusedMoE)
    layer.moe_config = moe_config

    method = pearl_config.get_quant_method(layer, "model.layers.0.moe")

    assert isinstance(method, PearlMoEMethod)
    assert method.moe is moe_config


def test_pearl_moe_method_uses_dpep_prepare_finalize_for_expert_parallel():
    if importlib.util.find_spec("vllm") is None:
        pytest.skip("vLLM is not installed in this environment")

    import torch
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )
    from vllm.model_executor.layers.fused_moe.prepare_finalize import (
        MoEPrepareAndFinalizeNaiveDPEPModular,
    )
    from vllm_miner.pearl_moe_method import PearlMoEMethod

    moe_config = FusedMoEConfig(
        num_experts=4,
        experts_per_token=2,
        hidden_dim=2048,
        intermediate_size_per_partition=256,
        num_local_experts=2,
        num_logical_experts=4,
        activation=MoEActivation.SILU,
        device="cpu",
        routing_method=RoutingMethodType.Default,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=torch.bfloat16,
    )
    method = PearlMoEMethod(moe_config)
    layer = SimpleNamespace(
        w13_weight_scale=torch.ones(2, 512, 1),
        w2_weight_scale=torch.ones(2, 2048, 1),
        expert_map=torch.tensor([0, 1, -1, -1], dtype=torch.int32),
    )

    method._setup_kernel(layer)

    prepare_finalize = getattr(method.moe_kernel, "prepare_finalize", None)
    if prepare_finalize is None:
        prepare_finalize = getattr(method.moe_kernel, "_prepare_finalize", None)
    assert isinstance(prepare_finalize, MoEPrepareAndFinalizeNaiveDPEPModular)


def test_pearl_moe_w2_smooth_scale_uses_tp_sharded_loader(monkeypatch):
    if importlib.util.find_spec("vllm") is None:
        pytest.skip("vLLM is not installed in this environment")

    import torch
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )
    import akoya_vllm_miner.vllm.moe.method as moe_method
    from vllm_miner.pearl_moe_method import PearlMoEMethod

    moe_config = FusedMoEConfig(
        num_experts=2,
        experts_per_token=1,
        hidden_dim=2048,
        intermediate_size_per_partition=384,
        num_local_experts=2,
        num_logical_experts=2,
        activation=MoEActivation.SILU,
        device="cpu",
        routing_method=RoutingMethodType.Default,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=torch.bfloat16,
    )
    method = PearlMoEMethod(moe_config)
    layer = torch.nn.Module()

    method.create_weights(
        layer,
        num_experts=2,
        hidden_size=2048,
        intermediate_size_per_partition=384,
        params_dtype=torch.bfloat16,
    )

    monkeypatch.setattr(moe_method, "_tp_rank", lambda: 1)
    loader = getattr(layer.w2_smooth_quant_scale, "weight_loader")
    loaded = torch.arange(768, dtype=torch.bfloat16)
    success = loader(
        layer.w2_smooth_quant_scale,
        loaded,
        "w2_smooth_quant_scale",
        shard_id="w2",
        expert_id=0,
        return_success=True,
    )

    assert success is True
    assert torch.equal(layer.w2_smooth_quant_scale.data[0], loaded[384:])
    assert getattr(layer.w13_weight_scale, "quant_method") == "channel"
