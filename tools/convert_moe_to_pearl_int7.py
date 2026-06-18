#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file


DEFAULT_SOURCE = "microsoft/Phi-tiny-MoE-instruct"
DEFAULT_OUTPUT = Path("models/moe-pearl-int7")

PHI_EXPERT_WEIGHT_RE = re.compile(
    r"^model\.layers\.\d+\.block_sparse_moe\.experts\.\d+\.w[123]\.weight$"
)
GEMMA4_STACKED_GATE_UP_RE = re.compile(
    r"^(?P<prefix>model\.language_model\.layers\.\d+)\.experts\.gate_up_proj$"
)
GEMMA4_STACKED_DOWN_RE = re.compile(
    r"^(?P<prefix>model\.language_model\.layers\.\d+)\.experts\.down_proj$"
)
GEMMA4_PER_EXPERT_RE = re.compile(
    r"^model\.language_model\.layers\.\d+\.experts\.\d+\."
    r"(gate_proj|up_proj|down_proj)$"
)


@dataclass(frozen=True)
class ConversionStats:
    source_expert_tensors: int = 0
    output_expert_weights: int = 0
    output_scale_tensors: int = 0

    def __add__(self, other: "ConversionStats") -> "ConversionStats":
        return ConversionStats(
            source_expert_tensors=self.source_expert_tensors + other.source_expert_tensors,
            output_expert_weights=self.output_expert_weights + other.output_expert_weights,
            output_scale_tensors=self.output_scale_tensors + other.output_scale_tensors,
        )


def _quantization_config() -> dict:
    return {
        "quant_method": "pearl",
        "format": "mixed-precision",
        "global_compression_ratio": None,
        "ignore": [],
        "kv_cache_scheme": None,
        "quantization_status": "compressed",
        "sparsity_config": {},
        "transform_config": {},
        "version": "0.13.0",
        "config_groups": {
            "group_0": {
                "format": "int-quantized",
                "targets": ["FusedMoE"],
                "weights": {
                    "actorder": None,
                    "block_structure": None,
                    "dynamic": False,
                    "group_size": None,
                    "num_bits": 7,
                    "observer": "minmax",
                    "observer_kwargs": {},
                    "strategy": "channel",
                    "symmetric": True,
                    "type": "int",
                },
                "input_activations": {
                    "actorder": None,
                    "block_structure": None,
                    "dynamic": True,
                    "group_size": None,
                    "num_bits": 7,
                    "observer": None,
                    "observer_kwargs": {},
                    "strategy": "token",
                    "symmetric": True,
                    "type": "int",
                },
                "output_activations": None,
            }
        },
    }


def is_moe_expert_weight(name: str) -> bool:
    return (
        bool(PHI_EXPERT_WEIGHT_RE.match(name))
        or bool(GEMMA4_STACKED_GATE_UP_RE.match(name))
        or bool(GEMMA4_STACKED_DOWN_RE.match(name))
        or bool(GEMMA4_PER_EXPERT_RE.match(name))
    )


def scale_name_for_weight(name: str) -> str:
    if name.endswith(".weight"):
        return name[: -len(".weight")] + ".weight_scale"
    return f"{name}.weight_scale"


def quantize_int7_channel(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if weight.dim() != 2:
        raise ValueError(f"expected 2-D expert weight, got shape={tuple(weight.shape)}")
    source = weight.to(torch.float32)
    scale = source.abs().amax(dim=1, keepdim=True) / 63.0
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    quantized = torch.round(source / scale).clamp(-63, 63).to(torch.int8)
    return quantized.contiguous(), scale.to(torch.float32).contiguous()


def _split_gemma4_gate_up_name(base_name: str, expert_index: int, shard_id: int) -> str:
    match = GEMMA4_STACKED_GATE_UP_RE.match(base_name)
    if not match:
        raise ValueError(f"not a Gemma 4 stacked gate/up tensor: {base_name}")
    proj = "gate_proj" if shard_id == 0 else "up_proj"
    return f"{match.group('prefix')}.experts.{expert_index}.{proj}"


def _split_gemma4_down_name(base_name: str, expert_index: int) -> str:
    match = GEMMA4_STACKED_DOWN_RE.match(base_name)
    if not match:
        raise ValueError(f"not a Gemma 4 stacked down tensor: {base_name}")
    return f"{match.group('prefix')}.experts.{expert_index}.down_proj"


def _add_quantized(tensors: dict[str, torch.Tensor], name: str, weight: torch.Tensor) -> None:
    quantized, scale = quantize_int7_channel(weight)
    tensors[name] = quantized
    tensors[scale_name_for_weight(name)] = scale


def convert_tensor(name: str, tensor: torch.Tensor) -> tuple[dict[str, torch.Tensor], ConversionStats]:
    if PHI_EXPERT_WEIGHT_RE.match(name) or GEMMA4_PER_EXPERT_RE.match(name):
        tensors: dict[str, torch.Tensor] = {}
        _add_quantized(tensors, name, tensor)
        return tensors, ConversionStats(1, 1, 1)

    if GEMMA4_STACKED_GATE_UP_RE.match(name):
        if tensor.dim() != 3:
            raise ValueError(f"expected Gemma 4 gate_up tensor to be 3-D, got {tuple(tensor.shape)}")
        if tensor.shape[1] % 2 != 0:
            raise ValueError(f"Gemma 4 gate_up tensor has odd fused dimension: {tuple(tensor.shape)}")
        tensors = {}
        experts = int(tensor.shape[0])
        half = int(tensor.shape[1] // 2)
        for expert_index in range(experts):
            _add_quantized(
                tensors,
                _split_gemma4_gate_up_name(name, expert_index, 0),
                tensor[expert_index, :half, :],
            )
            _add_quantized(
                tensors,
                _split_gemma4_gate_up_name(name, expert_index, 1),
                tensor[expert_index, half:, :],
            )
        return tensors, ConversionStats(1, experts * 2, experts * 2)

    if GEMMA4_STACKED_DOWN_RE.match(name):
        if tensor.dim() != 3:
            raise ValueError(f"expected Gemma 4 down tensor to be 3-D, got {tuple(tensor.shape)}")
        tensors = {}
        experts = int(tensor.shape[0])
        for expert_index in range(experts):
            _add_quantized(tensors, _split_gemma4_down_name(name, expert_index), tensor[expert_index])
        return tensors, ConversionStats(1, experts, experts)

    return {name: tensor.contiguous()}, ConversionStats()


def _copy_metadata_files(source_dir: Path, output_dir: Path) -> None:
    copied = {"config.json"}
    for filename in [
        "added_tokens.json",
        "generation_config.json",
        "preprocessor_config.json",
        "processor_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "tokenizer.json",
        "tokenizer_config.json",
    ]:
        src = source_dir / filename
        if src.exists():
            shutil.copy2(src, output_dir / filename)
            copied.add(filename)

    config_path = source_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["quantization_config"] = _quantization_config()
    config.setdefault("torch_dtype", config.get("dtype", "bfloat16"))
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    for src in source_dir.iterdir():
        if src.name in copied:
            continue
        if src.suffix.lower() in {".py", ".md", ".txt", ".json"} and not src.name.endswith(
            ".safetensors.index.json"
        ):
            shutil.copy2(src, output_dir / src.name)


def _iter_shard_names(index: dict) -> list[str]:
    return sorted(set(index["weight_map"].values()))


def _tensor_nbytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def convert_checkpoint(source_dir: Path, output_dir: Path) -> ConversionStats:
    index_path = source_dir / "model.safetensors.index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"missing source index: {index_path}")

    index = json.loads(index_path.read_text(encoding="utf-8"))
    output_weight_map: dict[str, str] = {}
    total_size = 0
    stats = ConversionStats()

    for shard_name in _iter_shard_names(index):
        src_shard = source_dir / shard_name
        tensors: dict[str, torch.Tensor] = {}
        with safe_open(src_shard, framework="pt", device="cpu") as handle:
            for name in handle.keys():
                converted, converted_stats = convert_tensor(name, handle.get_tensor(name))
                tensors.update(converted)
                stats += converted_stats

        out_shard = output_dir / shard_name
        save_file(tensors, out_shard, metadata={"format": "pt"})
        for name, tensor in tensors.items():
            output_weight_map[name] = shard_name
            total_size += _tensor_nbytes(tensor)
        print(
            f"converted {shard_name}: tensors={len(tensors)} "
            f"expert_weights={stats.output_expert_weights}"
        )

    output_index = {
        "metadata": {"total_size": total_size},
        "weight_map": dict(sorted(output_weight_map.items())),
    }
    (output_dir / "model.safetensors.index.json").write_text(
        json.dumps(output_index, indent=2) + "\n",
        encoding="utf-8",
    )

    if stats.output_expert_weights == 0:
        raise RuntimeError("no MoE expert weights were converted")
    return stats


def _download_snapshot(repo_id: str, revision: str | None) -> Path:
    patterns: Iterable[str] = [
        "*.json",
        "*.safetensors",
        "*.py",
        "*.md",
        "*.txt",
    ]
    return Path(snapshot_download(repo_id=repo_id, revision=revision, allow_patterns=list(patterns)))


def _download_metadata(repo_id: str, revision: str | None) -> tuple[Path, Path]:
    config_path = Path(hf_hub_download(repo_id, "config.json", revision=revision))
    index_path = Path(hf_hub_download(repo_id, "model.safetensors.index.json", revision=revision))
    return config_path, index_path


def _dry_run(repo_id: str, revision: str | None) -> int:
    config_path, index_path = _download_metadata(repo_id, revision)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    index = json.loads(index_path.read_text(encoding="utf-8"))
    names = sorted(index["weight_map"].keys())
    matched = [name for name in names if is_moe_expert_weight(name)]
    text_config = config.get("text_config", {})
    experts = int(text_config.get("num_experts") or config.get("num_experts") or 0)
    stacked_gate_up = sum(1 for name in matched if GEMMA4_STACKED_GATE_UP_RE.match(name))
    stacked_down = sum(1 for name in matched if GEMMA4_STACKED_DOWN_RE.match(name))
    expected_output_weights = len(matched)
    if experts:
        expected_output_weights += stacked_gate_up * (experts * 2 - 1)
        expected_output_weights += stacked_down * (experts - 1)
    print(f"repo={repo_id}")
    print(f"config={config_path}")
    print(f"index={index_path}")
    print(f"matched_source_expert_tensors={len(matched)}")
    print(f"gemma4_num_experts={experts}")
    print(f"expected_output_expert_weights={expected_output_weights}")
    for name in matched[:120]:
        print(name)
    if len(matched) > 120:
        print(f"... {len(matched) - 120} more")
    return 0 if matched else 2


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a Pearl int7 MoE artifact.")
    parser.add_argument("--source", default=DEFAULT_SOURCE, help="Hugging Face repo id.")
    parser.add_argument("--revision", default=None, help="Optional Hugging Face revision.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output model directory.")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output directory.")
    parser.add_argument("--dry-run", action="store_true", help="Inspect matching MoE tensors only.")
    args = parser.parse_args()

    if args.dry_run:
        return _dry_run(args.source, args.revision)

    output_dir = args.output.resolve()
    if output_dir.exists():
        if not args.overwrite:
            raise SystemExit(f"output already exists: {output_dir} (pass --overwrite to replace it)")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    source_dir = _download_snapshot(args.source, args.revision)
    _copy_metadata_files(source_dir, output_dir)
    stats = convert_checkpoint(source_dir, output_dir)
    print(
        f"Wrote Pearl int7 MoE artifact to {output_dir} "
        f"(source_expert_tensors={stats.source_expert_tensors}, "
        f"expert_weights={stats.output_expert_weights})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
