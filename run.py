#!/usr/bin/env python3
from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def _default_run_dir() -> Path:
    if os.name != "nt":
        cache_home = os.environ.get("XDG_CACHE_HOME")
        if cache_home:
            return Path(cache_home) / "akoya-vllm-miner"
        home = os.environ.get("HOME")
        if home:
            return Path(home) / ".cache" / "akoya-vllm-miner"
    return ROOT / ".akoya-run"


RUN_DIR = Path(os.environ.get("RUN_DIR", _default_run_dir()))
ENV_FILE = RUN_DIR / "env.sh"


def _venv_python() -> Path:
    if os.name == "nt":
        return RUN_DIR / ".venv" / "Scripts" / "python.exe"
    return RUN_DIR / ".venv" / "bin" / "python"


def _load_env_file(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    if not path.exists():
        return env

    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or not line.startswith("export "):
            continue
        parts = shlex.split(line)
        if len(parts) != 2 or "=" not in parts[1]:
            continue
        key, value = parts[1].split("=", 1)
        env[key] = value
    return env


def _prepend_env_path(env: dict[str, str], key: str, value: Path) -> None:
    existing = env.get(key, "")
    parts = [part for part in existing.split(os.pathsep) if part]
    text = str(value)
    env[key] = os.pathsep.join([text, *[part for part in parts if part != text]])


def _with_cuda_toolkit_env(
    env: dict[str, str],
    cuda_home: Path | None = None,
) -> dict[str, str]:
    if os.name == "nt" and cuda_home is None:
        return env

    selected_cuda = cuda_home or Path(env.get("CUDA_HOME", "/usr/local/cuda"))
    if not selected_cuda.exists():
        return env

    env["CUDA_HOME"] = str(selected_cuda)
    cuda_bin = selected_cuda / "bin"
    cuda_lib64 = selected_cuda / "lib64"
    if cuda_bin.is_dir():
        _prepend_env_path(env, "PATH", cuda_bin)
    if cuda_lib64.is_dir():
        _prepend_env_path(env, "LD_LIBRARY_PATH", cuda_lib64)
    return env


def _missing_runtime_modules(python: Path, env: dict[str, str]) -> list[str]:
    code = """
import importlib.util
missing = [name for name in ("vllm", "vllm_miner") if importlib.util.find_spec(name) is None]
print("\\n".join(missing))
"""
    result = subprocess.run(
        [str(python), "-c", code],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    if result.returncode != 0:
        return ["vllm", "vllm_miner"]
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def main() -> int:
    python = _venv_python()
    if not python.exists():
        print("Akoya vLLM is not built yet. Run: bash ./build.sh", file=sys.stderr)
        return 1

    env = os.environ.copy()
    env.update(_load_env_file(ENV_FILE))
    _prepend_env_path(env, "PATH", python.parent)
    env = _with_cuda_toolkit_env(env)
    if env.get("AKOYA_MODEL") and not env.get("AKOYA_VLLM_MODEL"):
        env["AKOYA_VLLM_MODEL"] = env["AKOYA_MODEL"]

    missing = _missing_runtime_modules(python, env)
    if missing:
        print(
            "Akoya vLLM runtime is incomplete. Missing Python module(s): "
            + ", ".join(missing),
            file=sys.stderr,
        )
        print(
            "Install the Akoya release wheelhouse and rerun: "
            "bash ./build.sh --wheelhouse /path/to/wheelhouse",
            file=sys.stderr,
        )
        return 1

    command = [
        str(python),
        "-m",
        "akoya_vllm_miner.runtime.openai_server",
        *sys.argv[1:],
    ]
    os.execvpe(str(python), command, env)
    return 127


if __name__ == "__main__":
    raise SystemExit(main())
