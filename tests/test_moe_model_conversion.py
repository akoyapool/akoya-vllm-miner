from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")


def _load_converter():
    path = Path(__file__).resolve().parents[1] / "tools" / "convert_moe_to_pearl_int7.py"
    spec = importlib.util.spec_from_file_location("convert_moe_to_pearl_int7", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_phi_moe_expert_key_detection_and_scale_name():
    converter = _load_converter()
    key = "model.layers.0.block_sparse_moe.experts.13.w2.weight"
    assert converter.is_moe_expert_weight(key)
    assert converter.scale_name_for_weight(key) == (
        "model.layers.0.block_sparse_moe.experts.13.w2.weight_scale"
    )

    assert not converter.is_moe_expert_weight("model.layers.0.self_attn.q_proj.weight")
    assert not converter.is_moe_expert_weight("model.layers.0.block_sparse_moe.gate.weight")
    assert converter.is_moe_expert_weight("model.language_model.layers.0.experts.gate_up_proj")
    assert converter.is_moe_expert_weight("model.language_model.layers.0.experts.down_proj")


def test_quantize_int7_channel_uses_per_output_channel_scale():
    converter = _load_converter()
    weight = torch.tensor(
        [
            [0.0, 63.0, -63.0, 31.5],
            [0.0, 2.0, -4.0, 1.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )

    quantized, scale = converter.quantize_int7_channel(weight)

    assert quantized.dtype == torch.int8
    assert scale.dtype == torch.float32
    assert quantized.tolist() == [
        [0, 63, -63, 32],
        [0, 31, -63, 16],
        [0, 0, 0, 0],
    ]
    assert torch.allclose(scale[:, 0], torch.tensor([1.0, 4.0 / 63.0, 1.0]))
    assert int(quantized.min()) >= -63
    assert int(quantized.max()) <= 63


def test_phi_moe_quantization_config_targets_only_fused_moe():
    converter = _load_converter()
    config = converter._quantization_config()

    group = config["config_groups"]["group_0"]
    assert group["targets"] == ["FusedMoE"]
    assert group["weights"]["num_bits"] == 7
    assert group["weights"]["strategy"] == "channel"
    assert group["input_activations"]["num_bits"] == 7
    assert group["input_activations"]["strategy"] == "token"


def test_gemma4_stacked_gate_up_splits_to_per_expert_gate_and_up():
    converter = _load_converter()
    name = "model.language_model.layers.0.experts.gate_up_proj"
    weight = torch.tensor(
        [
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]],
            [[-1.0, -2.0], [-3.0, -4.0], [-5.0, -6.0], [-7.0, -8.0]],
        ],
        dtype=torch.float32,
    )

    tensors, stats = converter.convert_tensor(name, weight)

    assert stats.source_expert_tensors == 1
    assert stats.output_expert_weights == 4
    assert "model.language_model.layers.0.experts.0.gate_proj" in tensors
    assert "model.language_model.layers.0.experts.0.up_proj" in tensors
    assert "model.language_model.layers.0.experts.1.gate_proj.weight_scale" in tensors
    assert tensors["model.language_model.layers.0.experts.0.gate_proj"].dtype == torch.int8
    assert tensors["model.language_model.layers.0.experts.0.gate_proj"].shape == (2, 2)
    assert tensors["model.language_model.layers.0.experts.0.up_proj"].shape == (2, 2)


def test_gemma4_stacked_down_splits_to_per_expert_down():
    converter = _load_converter()
    name = "model.language_model.layers.1.experts.down_proj"
    weight = torch.arange(12, dtype=torch.float32).reshape(2, 3, 2)

    tensors, stats = converter.convert_tensor(name, weight)

    assert stats.source_expert_tensors == 1
    assert stats.output_expert_weights == 2
    assert "model.language_model.layers.1.experts.0.down_proj" in tensors
    assert "model.language_model.layers.1.experts.0.down_proj.weight_scale" in tensors
    assert tensors["model.language_model.layers.1.experts.0.down_proj"].shape == (3, 2)


def test_gemma4_metadata_copies_chat_template_jinja(tmp_path):
    converter = _load_converter()
    source = tmp_path / "source"
    output = tmp_path / "output"
    source.mkdir()
    output.mkdir()
    (source / "config.json").write_text('{"model_type": "gemma4", "dtype": "bfloat16"}\n')
    (source / "tokenizer_config.json").write_text('{"bos_token": "<bos>"}\n')
    (source / "processor_config.json").write_text('{"processor_class": "Gemma4Processor"}\n')
    (source / "chat_template.jinja").write_text("{{ bos_token }}")

    converter._copy_metadata_files(source, output)

    assert (output / "chat_template.jinja").read_text() == "{{ bos_token }}"
    tokenizer_config = json.loads((output / "tokenizer_config.json").read_text())
    processor_config = json.loads((output / "processor_config.json").read_text())
    assert "chat_template" not in tokenizer_config
    assert "chat_template" not in processor_config
