from __future__ import annotations

import http.server
import json
import os
import socketserver
import sys
import threading
import types
from types import SimpleNamespace

import pytest

from akoya_vllm_miner.runtime.openai_server import (
    DEFAULT_POOL_ADDRESS,
    _build_forwarded_vllm_args,
    _build_parser,
    _configure_pool_environment,
    _configure_vllm_cache_environment,
    _install_vllm_ready_mining_gate,
    _mine_during_compile_enabled,
    _model_config_moe_shape,
    _model_reference_looks_moe,
    _start_vllm_health_share_gate,
    _validate_model_reference,
)


@pytest.fixture(autouse=True)
def _restore_akoya_environment():
    saved = {key: value for key, value in os.environ.items() if key.startswith("AKOYA_")}
    yield
    for key in list(os.environ):
        if key.startswith("AKOYA_"):
            os.environ.pop(key, None)
    os.environ.update(saved)


def test_no_pool_main_starts_without_coordinator_state(monkeypatch):
    import akoya_vllm_miner.runtime.openai_server as openai_server

    calls = []

    def fake_run_server(vllm_args):
        calls.append(vllm_args)

    class FakeFlexibleArgumentParser:
        pass

    class FakeVllmParser:
        def parse_args(self, forwarded):
            return SimpleNamespace(forwarded=list(forwarded))

    def fake_make_arg_parser(_parser):
        return FakeVllmParser()

    original_find_spec = openai_server.importlib.util.find_spec

    def fake_find_spec(name):
        if name in {"vllm", "vllm_miner"}:
            return SimpleNamespace(name=name)
        return original_find_spec(name)

    vllm_module = types.ModuleType("vllm")
    entrypoints_module = types.ModuleType("vllm.entrypoints")
    openai_module = types.ModuleType("vllm.entrypoints.openai")
    api_server_module = types.ModuleType("vllm.entrypoints.openai.api_server")
    api_server_module.run_server = fake_run_server
    cli_args_module = types.ModuleType("vllm.entrypoints.openai.cli_args")
    cli_args_module.make_arg_parser = fake_make_arg_parser
    utils_module = types.ModuleType("vllm.utils")
    argparse_utils_module = types.ModuleType("vllm.utils.argparse_utils")
    argparse_utils_module.FlexibleArgumentParser = FakeFlexibleArgumentParser

    for name, module in {
        "vllm": vllm_module,
        "vllm.entrypoints": entrypoints_module,
        "vllm.entrypoints.openai": openai_module,
        "vllm.entrypoints.openai.api_server": api_server_module,
        "vllm.entrypoints.openai.cli_args": cli_args_module,
        "vllm.utils": utils_module,
        "vllm.utils.argparse_utils": argparse_utils_module,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)

    monkeypatch.setattr(openai_server.importlib.util, "find_spec", fake_find_spec)
    monkeypatch.setattr(
        "sys.argv",
        [
            "akoya-vllm-openai-server",
            "--model",
            "pearl-ai/Llama-3.1-8B-Instruct-pearl",
            "--no-pool",
            "--no-metrics",
        ],
    )
    monkeypatch.setenv("AKOYA_VLLM_COORDINATOR_ENDPOINT", "tcp:127.0.0.1:1")
    monkeypatch.setenv("AKOYA_VLLM_DISABLE_PLUGIN", "1")

    assert openai_server.main() == 0
    assert calls
    assert calls[0].forwarded == [
        "--model",
        "pearl-ai/Llama-3.1-8B-Instruct-pearl",
    ]
    assert os.environ["AKOYA_VLLM_POOL_ENABLED"] == "0"
    assert "AKOYA_VLLM_COORDINATOR_ENDPOINT" not in os.environ
    assert os.environ["VLLM_USE_DEEP_GEMM"] == "0"
    assert os.environ["VLLM_DEEP_GEMM_WARMUP"] == "skip"


def test_openai_server_defaults_to_tls_akoya_pool():
    args = _build_parser().parse_args(["--model", "model-path", "--wallet", "wallet"])

    assert DEFAULT_POOL_ADDRESS == "https://pool-v2.akoyapool.com:443"
    assert args.pool_address == DEFAULT_POOL_ADDRESS
    assert args.no_pool is False


def test_openai_server_allows_local_plaintext_pool_override():
    args = _build_parser().parse_args(
        [
            "--model",
            "model-path",
            "--wallet",
            "wallet",
            "--pool-address",
            "http://127.0.0.1:9050/",
        ]
    )

    assert args.pool_address == "http://127.0.0.1:9050/"


def test_openai_server_can_serve_without_pool():
    args = _build_parser().parse_args(["--model", "model-path", "--no-pool"])

    assert args.no_pool is True


def test_no_pool_clears_inherited_coordinator_endpoint(monkeypatch):
    monkeypatch.setenv("AKOYA_VLLM_COORDINATOR_ENDPOINT", "tcp:127.0.0.1:1")
    monkeypatch.setenv("AKOYA_VLLM_INFERENCE_STREAM_MODE", "reserved")
    args = _build_parser().parse_args(["--model", "model-path", "--no-pool"])

    _configure_pool_environment(args)

    assert os.environ["AKOYA_VLLM_POOL_ENABLED"] == "0"
    assert os.environ["AKOYA_VLLM_INFERENCE_STREAM_MODE"] == "off"
    assert "AKOYA_VLLM_COORDINATOR_ENDPOINT" not in os.environ


def test_pool_mining_keeps_normal_vllm_graph_defaults():
    args = _build_parser().parse_args(["--model", "model-path", "--wallet", "wallet"])

    forwarded = _build_forwarded_vllm_args(args)

    assert "--disable-log-stats" not in forwarded
    assert forwarded == ["--model", "model-path"]
    assert "--enforce-eager" not in forwarded
    assert "--compilation-config" not in forwarded
    assert "--max-model-len" not in forwarded
    assert "--gpu-memory-utilization" not in forwarded
    assert "--max-num-batched-tokens" not in forwarded
    assert "--max-num-seqs" not in forwarded


def test_no_pool_keeps_normal_vllm_compile_default():
    args = _build_parser().parse_args(["--model", "model-path", "--no-pool"])

    forwarded = _build_forwarded_vllm_args(args)

    assert forwarded == ["--model", "model-path"]
    assert "--enforce-eager" not in forwarded


def test_explicit_vllm_eager_choice_is_respected():
    args = _build_parser().parse_args(
        ["--model", "model-path", "--wallet", "wallet", "--", "--enforce-eager"]
    )

    forwarded = _build_forwarded_vllm_args(args)

    assert forwarded[:2] == ["--model", "model-path"]
    assert "--enforce-eager" in forwarded


def test_pool_moe_model_keeps_graph_default(tmp_path, monkeypatch):
    model_dir = tmp_path / "phi-tiny-moe-pearl-int7"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        """
        {
          "architectures": ["PhiMoEForCausalLM"],
          "quantization_config": {
            "config_groups": {
              "group_0": {
                "targets": ["FusedMoE"]
              }
            }
          }
        }
        """,
        encoding="utf-8",
    )
    args = _build_parser().parse_args(
        ["--model", str(model_dir), "--wallet", "wallet"]
    )

    forwarded = _build_forwarded_vllm_args(args)

    assert _model_reference_looks_moe(str(model_dir)) is True
    assert forwarded[:2] == ["--model", str(model_dir)]
    assert "--enforce-eager" not in forwarded


def test_pool_moe_graph_default_ignores_legacy_opt_in_env(tmp_path, monkeypatch):
    monkeypatch.setenv("AKOYA_VLLM_ALLOW_MOE_CUDA_GRAPHS", "0")
    model_dir = tmp_path / "phi-tiny-moe-pearl-int7"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        '{"architectures":["PhiMoEForCausalLM"],"num_local_experts":16}',
        encoding="utf-8",
    )
    args = _build_parser().parse_args(
        ["--model", str(model_dir), "--wallet", "wallet"]
    )

    forwarded = _build_forwarded_vllm_args(args)

    assert "--enforce-eager" not in forwarded


def test_no_pool_moe_model_keeps_normal_graph_default(tmp_path, monkeypatch):
    monkeypatch.delenv("AKOYA_VLLM_ALLOW_MOE_CUDA_GRAPHS", raising=False)
    model_dir = tmp_path / "phi-tiny-moe-pearl-int7"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        '{"architectures":["PhiMoEForCausalLM"],"num_local_experts":16}',
        encoding="utf-8",
    )
    args = _build_parser().parse_args(["--model", str(model_dir), "--no-pool"])

    forwarded = _build_forwarded_vllm_args(args)

    assert "--enforce-eager" not in forwarded


def test_explicit_moe_eager_choice_is_not_duplicated(tmp_path, monkeypatch):
    model_dir = tmp_path / "phi-tiny-moe-pearl-int7"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        '{"architectures":["PhiMoEForCausalLM"],"num_experts_per_tok":2}',
        encoding="utf-8",
    )
    args = _build_parser().parse_args(
        ["--model", str(model_dir), "--wallet", "wallet", "--", "--enforce-eager"]
    )

    forwarded = _build_forwarded_vllm_args(args)

    assert forwarded.count("--enforce-eager") == 1


def test_gemma_e2b_model_reference_is_not_treated_as_moe(monkeypatch):
    monkeypatch.delenv("AKOYA_VLLM_ALLOW_MOE_CUDA_GRAPHS", raising=False)
    args = _build_parser().parse_args(
        ["--model", "google/gemma-4-E2B", "--wallet", "wallet"]
    )

    forwarded = _build_forwarded_vllm_args(args)

    assert _model_reference_looks_moe("google/gemma-4-E2B") is False
    assert "--enforce-eager" not in forwarded


def test_explicit_vllm_compilation_choice_is_respected():
    args = _build_parser().parse_args(
        [
            "--model",
            "model-path",
            "--wallet",
            "wallet",
            "--",
            "--compilation-config",
            '{"mode":3}',
        ]
    )

    forwarded = _build_forwarded_vllm_args(args)

    assert forwarded.count("--compilation-config") == 1
    assert forwarded[-2:] == ["--compilation-config", '{"mode":3}']


def test_vllm_overrides_are_forwarded_when_explicit():
    args = _build_parser().parse_args(
        [
            "--model",
            "model-path",
            "--wallet",
            "wallet",
            "--host",
            "127.0.0.1",
            "--port",
            "8001",
            "--max-model-len",
            "512",
            "--gpu-memory-utilization",
            "0.85",
            "--max-num-batched-tokens",
            "1024",
            "--max-num-seqs",
            "1",
        ]
    )

    forwarded = _build_forwarded_vllm_args(args)

    assert forwarded == [
        "--model",
        "model-path",
        "--host",
        "127.0.0.1",
        "--port",
        "8001",
        "--max-model-len",
        "512",
        "--gpu-memory-utilization",
        "0.85",
        "--max-num-batched-tokens",
        "1024",
        "--max-num-seqs",
        "1",
    ]


def test_vllm_args_after_separator_are_forwarded():
    args = _build_parser().parse_args(
        [
            "--model",
            "model-path",
            "--wallet",
            "wallet",
            "--",
            "--tensor-parallel-size",
            "4",
            "--served-model-name",
            "akoya-test",
        ]
    )

    forwarded = _build_forwarded_vllm_args(args)

    assert forwarded[-4:] == [
        "--tensor-parallel-size",
        "4",
        "--served-model-name",
        "akoya-test",
    ]


def test_missing_local_model_path_fails_before_vllm_traceback(tmp_path):
    missing = tmp_path / "models" / "tinyllama-pearl-int7"

    try:
        _validate_model_reference(str(missing))
    except SystemExit as exc:
        message = str(exc)
    else:  # pragma: no cover
        raise AssertionError("missing local model path should fail")

    assert "Model path not found" in message
    assert "tinyllama-pearl-int7" in message


def test_huggingface_model_id_does_not_require_local_path():
    _validate_model_reference("pearl-ai/Llama-3.1-8B-Instruct-pearl")


def test_pool_config_is_exported_for_engine_process(monkeypatch):
    env_keys = [
        "AKOYA_VLLM_POOL_ENABLED",
        "AKOYA_POOL_ADDRESS",
        "AKOYA_WALLET",
        "AKOYA_WORKER_NAME",
        "AKOYA_VLLM_LAYER_IDS",
        "AKOYA_VLLM_LAYER_PATTERNS",
        "AKOYA_VLLM_MINE_DURING_COMPILE",
        "AKOYA_VLLM_INFERENCE_STREAM_MODE",
        "AKOYA_VLLM_POOL_INFERENCE_CONCURRENCY",
        "AKOYA_VLLM_LOCAL_REQUEST_RESERVE",
        "AKOYA_VLLM_POOL_INFERENCE_QUEUE",
        "AKOYA_VLLM_POOL_INFERENCE_TIMEOUT",
    ]
    for key in env_keys:
        monkeypatch.delenv(key, raising=False)

    args = _build_parser().parse_args(
        [
            "--model",
            "model-path",
            "--wallet",
            "wallet",
            "--pool-address",
            "http://127.0.0.1:9050/",
            "--worker",
            "worker-a",
            "--layer-id",
            "layer.0",
            "--layer-id",
            "layer.1",
        ]
    )

    _configure_pool_environment(args)

    assert os.environ["AKOYA_VLLM_POOL_ENABLED"] == "1"
    assert os.environ["AKOYA_POOL_ADDRESS"] == "http://127.0.0.1:9050/"
    assert os.environ["AKOYA_WALLET"] == "wallet"
    assert os.environ["AKOYA_WORKER_NAME"] == "worker-a"
    assert os.environ["AKOYA_VLLM_LAYER_IDS"] == "layer.0,layer.1"
    assert "AKOYA_VLLM_LAYER_PATTERNS" not in os.environ
    assert os.environ["AKOYA_VLLM_MINE_DURING_COMPILE"] == "1"
    assert os.environ["AKOYA_VLLM_INFERENCE_STREAM_MODE"] == "reserved"
    assert os.environ["AKOYA_VLLM_POOL_INFERENCE_CONCURRENCY"] == "1"
    assert os.environ["AKOYA_VLLM_LOCAL_REQUEST_RESERVE"] == "1"
    assert os.environ["AKOYA_VLLM_POOL_INFERENCE_QUEUE"] == "128"
    assert os.environ["AKOYA_VLLM_POOL_INFERENCE_TIMEOUT"] == "120.0"


def test_pool_config_exports_gpu_model_override(monkeypatch):
    monkeypatch.delenv("AKOYA_GPU_MODEL", raising=False)
    monkeypatch.delenv("AKOYA_GPU_MODEL_OVERRIDE", raising=False)
    args = _build_parser().parse_args(
        [
            "--model",
            "model-path",
            "--wallet",
            "wallet",
            "--gpu-model",
            "AKOYA-LOCAL-LOWDIFF",
        ]
    )

    _configure_pool_environment(args)

    assert os.environ["AKOYA_GPU_MODEL"] == "AKOYA-LOCAL-LOWDIFF"
    assert os.environ["AKOYA_GPU_MODEL_OVERRIDE"] == "AKOYA-LOCAL-LOWDIFF"


def test_pool_config_without_gpu_model_override_uses_detection_default(monkeypatch):
    monkeypatch.delenv("AKOYA_GPU_MODEL", raising=False)
    monkeypatch.delenv("AKOYA_GPU_MODEL_OVERRIDE", raising=False)
    args = _build_parser().parse_args(["--model", "model-path", "--wallet", "wallet"])

    _configure_pool_environment(args)

    assert os.environ["AKOYA_GPU_MODEL"] == "unknown"
    assert "AKOYA_GPU_MODEL_OVERRIDE" not in os.environ


def test_inference_stream_knobs_are_exported_for_future_pool_stream(monkeypatch):
    args = _build_parser().parse_args(
        [
            "--model",
            "model-path",
            "--wallet",
            "wallet",
            "--inference-stream-mode",
            "reserved",
            "--pool-inference-concurrency",
            "3",
            "--local-request-reserve",
            "5",
            "--pool-inference-queue",
            "64",
            "--pool-inference-timeout",
            "45",
        ]
    )

    _configure_pool_environment(args)

    assert os.environ["AKOYA_VLLM_INFERENCE_STREAM_MODE"] == "reserved"
    assert os.environ["AKOYA_VLLM_POOL_INFERENCE_CONCURRENCY"] == "3"
    assert os.environ["AKOYA_VLLM_LOCAL_REQUEST_RESERVE"] == "5"
    assert os.environ["AKOYA_VLLM_POOL_INFERENCE_QUEUE"] == "64"
    assert os.environ["AKOYA_VLLM_POOL_INFERENCE_TIMEOUT"] == "45.0"


def test_pool_inference_stream_pool_mode_is_explicit_cli_opt_in(monkeypatch):
    args = _build_parser().parse_args(
        [
            "--model",
            "model-path",
            "--wallet",
            "wallet",
            "--inference-stream-mode",
            "pool",
        ]
    )

    _configure_pool_environment(args)

    assert os.environ["AKOYA_VLLM_INFERENCE_STREAM_MODE"] == "pool"


def test_pool_config_exports_layer_patterns(monkeypatch):
    monkeypatch.delenv("AKOYA_VLLM_LAYER_IDS", raising=False)
    monkeypatch.delenv("AKOYA_VLLM_LAYER_PATTERNS", raising=False)
    args = _build_parser().parse_args(
        [
            "--model",
            "model-path",
            "--wallet",
            "wallet",
            "--pool-address",
            "http://127.0.0.1:9050/",
            "--layer-pattern",
            "model.layers.*.mlp.gate_up_proj",
            "--layer-pattern",
            "model.layers.*.self_attn.qkv_proj",
        ]
    )

    _configure_pool_environment(args)

    assert "AKOYA_VLLM_LAYER_IDS" not in os.environ
    assert (
        os.environ["AKOYA_VLLM_LAYER_PATTERNS"]
        == "model.layers.*.mlp.gate_up_proj,model.layers.*.self_attn.qkv_proj"
    )


def test_pool_config_exports_moe_shape_from_cli(monkeypatch):
    args = _build_parser().parse_args(
        [
            "--model",
            "model-path",
            "--wallet",
            "wallet",
            "--moe-e",
            "16",
            "--moe-top-k",
            "2",
        ]
    )

    _configure_pool_environment(args)

    assert os.environ["AKOYA_VLLM_MOE_E"] == "16"
    assert os.environ["AKOYA_VLLM_MOE_TOP_K"] == "2"


def test_pool_config_exports_moe_shape_from_local_config(tmp_path):
    model_dir = tmp_path / "phi-tiny-moe-pearl-int7"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        '{"architectures":["PhiMoEForCausalLM"],"num_local_experts":8,"num_experts_per_tok":2}',
        encoding="utf-8",
    )
    args = _build_parser().parse_args(
        [
            "--model",
            str(model_dir),
            "--wallet",
            "wallet",
        ]
    )

    _configure_pool_environment(args)

    assert os.environ["AKOYA_VLLM_MOE_E"] == "8"
    assert os.environ["AKOYA_VLLM_MOE_TOP_K"] == "2"
    assert _model_config_moe_shape({"num_local_experts": 8, "num_experts_per_tok": 2}) == (8, 2)


def test_pool_config_exports_moe_shape_from_nested_gemma4_config(tmp_path):
    model_dir = tmp_path / "gemma-4-26b-a4b-pearl-int7"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Gemma4ForConditionalGeneration"],
                "model_type": "gemma4",
                "text_config": {
                    "enable_moe_block": True,
                    "num_experts": 128,
                    "top_k_experts": 8,
                    "moe_intermediate_size": 704,
                },
                "quantization_config": {
                    "config_groups": {"group_0": {"targets": ["FusedMoE"]}},
                },
            }
        ),
        encoding="utf-8",
    )
    args = _build_parser().parse_args(
        [
            "--model",
            str(model_dir),
            "--wallet",
            "wallet",
        ]
    )

    _configure_pool_environment(args)

    assert os.environ["AKOYA_VLLM_MOE_E"] == "128"
    assert os.environ["AKOYA_VLLM_MOE_TOP_K"] == "8"


def test_pool_config_rejects_moe_model_without_shape():
    args = _build_parser().parse_args(
        [
            "--model",
            "microsoft/Phi-tiny-MoE-instruct",
            "--wallet",
            "wallet",
        ]
    )

    with pytest.raises(SystemExit, match="MoE model shape is required"):
        _configure_pool_environment(args)


def test_pool_config_explicit_layer_filter_replaces_env_filter(monkeypatch):
    monkeypatch.setenv("AKOYA_VLLM_LAYER_IDS", "old.layer")
    monkeypatch.setenv("AKOYA_VLLM_LAYER_PATTERNS", "old.*")
    args = _build_parser().parse_args(
        [
            "--model",
            "model-path",
            "--wallet",
            "wallet",
            "--pool-address",
            "http://127.0.0.1:9050/",
            "--layer-id",
            "new.layer",
        ]
    )

    _configure_pool_environment(args)

    assert os.environ["AKOYA_VLLM_LAYER_IDS"] == "new.layer"
    assert "AKOYA_VLLM_LAYER_PATTERNS" not in os.environ


def test_pool_config_explicit_pattern_filter_replaces_env_filter(monkeypatch):
    monkeypatch.setenv("AKOYA_VLLM_LAYER_IDS", "old.layer")
    monkeypatch.setenv("AKOYA_VLLM_LAYER_PATTERNS", "old.*")
    args = _build_parser().parse_args(
        [
            "--model",
            "model-path",
            "--wallet",
            "wallet",
            "--pool-address",
            "http://127.0.0.1:9050/",
            "--layer-pattern",
            "model.layers.*.mlp.down_proj",
        ]
    )

    _configure_pool_environment(args)

    assert "AKOYA_VLLM_LAYER_IDS" not in os.environ
    assert os.environ["AKOYA_VLLM_LAYER_PATTERNS"] == "model.layers.*.mlp.down_proj"


def test_pool_config_respects_explicit_compile_mining_override(monkeypatch):
    monkeypatch.setenv("AKOYA_VLLM_MINE_DURING_COMPILE", "0")
    args = _build_parser().parse_args(
        [
            "--model",
            "model-path",
            "--wallet",
            "wallet",
            "--pool-address",
            "http://127.0.0.1:9050/",
        ]
    )

    _configure_pool_environment(args)

    assert os.environ["AKOYA_VLLM_MINE_DURING_COMPILE"] == "0"


def test_compile_mining_gate_defaults_on_for_cuda_graph_capture(monkeypatch):
    monkeypatch.delenv("AKOYA_VLLM_MINE_DURING_COMPILE", raising=False)

    assert _mine_during_compile_enabled() is True


def test_compile_mining_gate_can_be_disabled(monkeypatch):
    monkeypatch.setenv("AKOYA_VLLM_MINE_DURING_COMPILE", "0")

    assert _mine_during_compile_enabled() is False


def test_pool_config_preserves_env_layer_filter(monkeypatch):
    monkeypatch.setenv("AKOYA_VLLM_LAYER_IDS", " layer.env.0,layer.env.1 ")
    args = _build_parser().parse_args(
        [
            "--model",
            "model-path",
            "--wallet",
            "wallet",
            "--pool-address",
            "http://127.0.0.1:9050/",
        ]
    )

    _configure_pool_environment(args)

    assert os.environ["AKOYA_VLLM_LAYER_IDS"] == "layer.env.0,layer.env.1"


def test_pool_config_preserves_env_layer_patterns(monkeypatch):
    monkeypatch.delenv("AKOYA_VLLM_LAYER_IDS", raising=False)
    monkeypatch.setenv("AKOYA_VLLM_LAYER_PATTERNS", " model.layers.*.mlp.gate_up_proj ")
    args = _build_parser().parse_args(
        [
            "--model",
            "model-path",
            "--wallet",
            "wallet",
            "--pool-address",
            "http://127.0.0.1:9050/",
        ]
    )

    _configure_pool_environment(args)

    assert os.environ["AKOYA_VLLM_LAYER_PATTERNS"] == "model.layers.*.mlp.gate_up_proj"


def test_pool_config_without_layer_filter_mines_all_eligible_layers(monkeypatch):
    monkeypatch.delenv("AKOYA_VLLM_LAYER_IDS", raising=False)
    monkeypatch.delenv("AKOYA_VLLM_LAYER_PATTERNS", raising=False)
    args = _build_parser().parse_args(
        [
            "--model",
            "model-path",
            "--wallet",
            "wallet",
            "--pool-address",
            "http://127.0.0.1:9050/",
        ]
    )

    _configure_pool_environment(args)

    assert "AKOYA_VLLM_LAYER_IDS" not in os.environ
    assert "AKOYA_VLLM_LAYER_PATTERNS" not in os.environ


def test_vllm_cache_root_is_scoped_by_akoya_layer_filter(monkeypatch, tmp_path):
    for key in (
        "VLLM_CACHE_ROOT",
        "AKOYA_VLLM_CACHE_ROOT",
        "AKOYA_VLLM_LAYER_IDS",
        "AKOYA_VLLM_LAYER_PATTERNS",
        "AKOYA_VLLM_POOL_ENABLED",
        "AKOYA_VLLM_MINE_DURING_COMPILE",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("AKOYA_VLLM_CACHE_ROOT", str(tmp_path))
    args = _build_parser().parse_args(
        [
            "--model",
            "model-path",
            "--wallet",
            "wallet",
            "--pool-address",
            "http://127.0.0.1:9050/",
            "--layer-id",
            "layer.0",
        ]
    )

    _configure_pool_environment(args)
    _configure_vllm_cache_environment(args)
    first = os.environ["VLLM_CACHE_ROOT"]

    monkeypatch.delenv("VLLM_CACHE_ROOT", raising=False)
    args = _build_parser().parse_args(
        [
            "--model",
            "model-path",
            "--wallet",
            "wallet",
            "--pool-address",
            "http://127.0.0.1:9050/",
            "--layer-id",
            "layer.1",
        ]
    )
    _configure_pool_environment(args)
    _configure_vllm_cache_environment(args)
    second = os.environ["VLLM_CACHE_ROOT"]

    assert first.startswith(str(tmp_path))
    assert second.startswith(str(tmp_path))
    assert first != second

    monkeypatch.delenv("VLLM_CACHE_ROOT", raising=False)
    args = _build_parser().parse_args(
        [
            "--model",
            "model-path",
            "--wallet",
            "wallet",
            "--pool-address",
            "http://127.0.0.1:9050/",
            "--layer-pattern",
            "model.layers.*.mlp.gate_up_proj",
        ]
    )
    _configure_pool_environment(args)
    _configure_vllm_cache_environment(args)
    third = os.environ["VLLM_CACHE_ROOT"]

    assert third.startswith(str(tmp_path))
    assert third not in {first, second}


def test_vllm_cache_root_respects_caller_override(monkeypatch):
    monkeypatch.setenv("VLLM_CACHE_ROOT", "/tmp/caller-vllm-cache")
    monkeypatch.setenv("AKOYA_VLLM_CACHE_ROOT", "/tmp/akoya-vllm-cache")
    args = _build_parser().parse_args(["--model", "model-path", "--wallet", "wallet"])

    _configure_vllm_cache_environment(args)

    assert os.environ["VLLM_CACHE_ROOT"] == "/tmp/caller-vllm-cache"


def test_unspecified_vllm_capacity_is_not_exported_as_fake_limit(monkeypatch):
    for key in ("AKOYA_MAX_MODEL_LEN", "AKOYA_MAX_BATCH_TOKENS"):
        monkeypatch.delenv(key, raising=False)
    args = _build_parser().parse_args(
        [
            "--model",
            "model-path",
            "--wallet",
            "wallet",
            "--pool-address",
            "http://127.0.0.1:9050/",
        ]
    )

    _configure_pool_environment(args)

    assert "AKOYA_MAX_MODEL_LEN" not in os.environ
    assert "AKOYA_MAX_BATCH_TOKENS" not in os.environ


def test_mining_gate_opens_after_vllm_server_is_ready():
    calls = []

    async def serve_http(*args, **kwargs):
        calls.append(("serve", args, kwargs))
        return "shutdown-task"

    coordinator = SimpleNamespace(set_worker_mining_enabled=lambda enabled: calls.append(("gate", enabled)))
    api_server = SimpleNamespace(serve_http=serve_http)

    _install_vllm_ready_mining_gate(api_server, coordinator)

    import asyncio

    result = asyncio.run(api_server.serve_http("app", port=8000))

    assert result == "shutdown-task"
    assert calls[0] == ("gate", True)
    assert calls[1][0] == "serve"


def test_health_gate_opens_share_submission_after_vllm_health_is_ready():
    class _HealthHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - stdlib callback name
            if self.path != "/health":
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.end_headers()

        def log_message(self, format, *args):  # noqa: A002, N802 - stdlib callback name
            return

    class _Coordinator:
        def __init__(self) -> None:
            self.worker_gate = threading.Event()
            self.share_gate = threading.Event()

        def set_worker_mining_enabled(self, enabled: bool) -> None:
            if enabled:
                self.worker_gate.set()

        def set_share_submission_enabled(self, enabled: bool) -> None:
            if enabled:
                self.share_gate.set()

    with socketserver.TCPServer(("127.0.0.1", 0), _HealthHandler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        coordinator = _Coordinator()

        _start_vllm_health_share_gate(
            coordinator,
            host="127.0.0.1",
            port=int(server.server_address[1]),
        )

        assert coordinator.worker_gate.wait(2.0)
        assert coordinator.share_gate.wait(2.0)
        server.shutdown()
