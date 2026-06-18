#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Iterable

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file


DEFAULT_SOURCE = "microsoft/Phi-tiny-MoE-instruct"
DEFAULT_OUTPUT = Path("models/phi-tiny-moe-pearl-int7")
EXPERT_WEIGHT_RE = re.compile(
    r"^model\.layers\.\d+\.block_sparse_moe\.experts\.\d+\.w[123]\.weight$"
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
    return bool(EXPERT_WEIGHT_RE.match(name))


def scale_name_for_weight(name: str) -> str:
    if not name.endswith(".weight"):
        raise ValueError(f"expected a weight name, got {name!r}")
    return name[: -len(".weight")] + ".weight_scale"


def quantize_int7_channel(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if weight.dim() != 2:
        raise ValueError(f"expected 2-D expert weight, got shape={tuple(weight.shape)}")
    source = weight.to(torch.float32)
    scale = source.abs().amax(dim=1, keepdim=True) / 63.0
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    quantized = torch.round(source / scale).clamp(-63, 63).to(torch.int8)
    return quantized.contiguous(), scale.to(torch.float32).contiguous()


def _copy_metadata_files(source_dir: Path, output_dir: Path) -> None:
    copied = {"config.json"}
    for filename in [
        "added_tokens.json",
        "generation_config.json",
        "special_tokens_map.json",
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
    config.setdefault("torch_dtype", "bfloat16")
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


def convert_checkpoint(source_dir: Path, output_dir: Path) -> None:
    index_path = source_dir / "model.safetensors.index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"missing source index: {index_path}")

    index = json.loads(index_path.read_text(encoding="utf-8"))
    output_weight_map: dict[str, str] = {}
    total_size = 0
    converted_expert_weights = 0

    for shard_name in _iter_shard_names(index):
        src_shard = source_dir / shard_name
        tensors: dict[str, torch.Tensor] = {}
        with safe_open(src_shard, framework="pt", device="cpu") as handle:
            for name in handle.keys():
                tensor = handle.get_tensor(name)
                if is_moe_expert_weight(name):
                    quantized, scale = quantize_int7_channel(tensor)
                    tensors[name] = quantized
                    tensors[scale_name_for_weight(name)] = scale
                    converted_expert_weights += 1
                else:
                    tensors[name] = tensor.contiguous()

        out_shard = output_dir / shard_name
        save_file(tensors, out_shard, metadata={"format": "pt"})
        for name, tensor in tensors.items():
            output_weight_map[name] = shard_name
            total_size += _tensor_nbytes(tensor)

    output_index = {
        "metadata": {"total_size": total_size},
        "weight_map": dict(sorted(output_weight_map.items())),
    }
    (output_dir / "model.safetensors.index.json").write_text(
        json.dumps(output_index, indent=2) + "\n",
        encoding="utf-8",
    )

    if converted_expert_weights == 0:
        raise RuntimeError("no MoE expert weights were converted; source model is not a PhiMoE checkpoint")


def _download_snapshot(repo_id: str, revision: str | None) -> Path:
    patterns: Iterable[str] = [
        "*.json",
        "*.safetensors",
        "*.py",
        "*.md",
        "*.txt",
    ]
    return Path(snapshot_download(repo_id=repo_id, revision=revision, allow_patterns=list(patterns)))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create a local Pearl int7 MoE artifact from microsoft/Phi-tiny-MoE-instruct."
    )
    parser.add_argument("--source", default=DEFAULT_SOURCE, help="Hugging Face repo id.")
    parser.add_argument("--revision", default=None, help="Optional Hugging Face revision.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output model directory.")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output directory.")
    args = parser.parse_args()

    output_dir = args.output.resolve()
    if output_dir.exists():
        if not args.overwrite:
            raise SystemExit(f"output already exists: {output_dir} (pass --overwrite to replace it)")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    source_dir = _download_snapshot(args.source, args.revision)
    _copy_metadata_files(source_dir, output_dir)
    convert_checkpoint(source_dir, output_dir)
    print(f"Wrote Pearl int7 MoE artifact to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
