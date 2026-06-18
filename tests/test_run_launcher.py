from __future__ import annotations

import importlib.util
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _load_run_module():
    spec = importlib.util.spec_from_file_location("akoya_run_launcher", ROOT / "run.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cuda_toolkit_env_is_preferred_over_existing_path(tmp_path):
    launcher = _load_run_module()
    cuda_home = tmp_path / "cuda"
    cuda_bin = cuda_home / "bin"
    cuda_lib64 = cuda_home / "lib64"
    cuda_bin.mkdir(parents=True)
    cuda_lib64.mkdir()

    env = {
        "PATH": os.pathsep.join(["/usr/bin", str(cuda_bin)]),
        "LD_LIBRARY_PATH": "/legacy/cuda/lib64",
    }

    updated = launcher._with_cuda_toolkit_env(env, cuda_home=cuda_home)

    assert updated["CUDA_HOME"] == str(cuda_home)
    assert updated["PATH"].split(os.pathsep)[0] == str(cuda_bin)
    assert updated["PATH"].split(os.pathsep).count(str(cuda_bin)) == 1
    assert updated["LD_LIBRARY_PATH"].split(os.pathsep)[0] == str(cuda_lib64)
