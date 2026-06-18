from __future__ import annotations

import re
import tomllib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PUBLIC_TEXT_GLOBS = (
    "README.md",
    "pyproject.toml",
    "build.sh",
    "run.py",
    "docs/**/*.md",
    "src/**/*.py",
    "scripts/*",
)
LOCAL_PATH_PATTERNS = (
    re.compile("/mnt/" + r"u/", re.IGNORECASE),
    re.compile(r"[A-Z]:" + r"\\"),
    re.compile("C:" + r"\\Users\\", re.IGNORECASE),
    re.compile("/" + r"home/[A-Za-z0-9_.-]+"),
)
REMOVED_PUBLIC_REFERENCES = (
    "akoya-vllm-demo",
    "sitecustomize",
    "capture-only",
    "seed_easy_sigma",
    "vllm_useful_mining_smoke",
    "vllm_openai_server_smoke",
    "vllm_pool_submit_smoke",
    "useful_capi_cuda_smoke",
    "pool_register_v3_smoke",
    "pool_v3_job_smoke",
)
REMOVED_TRACKED_FILENAME_TOKENS = (
    "smoke",
    "demo",
    "debug",
    "scratch",
    "probe2",
    "probe3",
)
LOW_LEVEL_DOC_COMMANDS = (
    "akoya-vllm-openai-server",
    "akoya-vllm-native-preflight",
)


def _requirement_name(spec: str) -> str:
    return (
        re.split(r"\s*(?:[<>=!~;]|\[)", spec.strip(), maxsplit=1)[0]
        .lower()
        .replace("_", "-")
    )


def _public_text_files() -> list[Path]:
    files: set[Path] = set()
    for pattern in PUBLIC_TEXT_GLOBS:
        files.update(path for path in ROOT.glob(pattern) if path.is_file())
    return sorted(files)


def test_public_files_do_not_contain_local_absolute_paths():
    offenders: list[str] = []
    for path in _public_text_files():
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pattern in LOCAL_PATH_PATTERNS:
            if pattern.search(text):
                offenders.append(str(path.relative_to(ROOT)))
                break

    assert offenders == []


def test_removed_debug_paths_are_not_public_surface():
    offenders: list[str] = []
    for path in _public_text_files():
        text = path.read_text(encoding="utf-8", errors="ignore")
        if any(token in text for token in REMOVED_PUBLIC_REFERENCES):
            offenders.append(str(path.relative_to(ROOT)))

    assert offenders == []


def test_tracked_filenames_do_not_expose_temporary_tools():
    offenders: list[str] = []
    ignored_parts = {".git", ".akoya-run", ".akoya-validate", ".pytest_cache", "__pycache__"}
    for path in ROOT.rglob("*"):
        relative = path.relative_to(ROOT)
        if any(part in ignored_parts for part in relative.parts):
            continue
        if not path.is_file():
            continue
        if any(token in path.name.lower() for token in REMOVED_TRACKED_FILENAME_TOKENS):
            offenders.append(str(relative))

    assert offenders == []


def test_internal_memory_investigation_doc_is_not_public_release_doc():
    assert not (ROOT / "docs" / "useful-vllm-memory-analysis.md").exists()


def test_public_docs_use_build_and_run_entrypoints_only():
    offenders: list[str] = []
    for path in [ROOT / "README.md", *sorted((ROOT / "docs").glob("**/*.md"))]:
        text = path.read_text(encoding="utf-8", errors="ignore")
        if any(token in text for token in LOW_LEVEL_DOC_COMMANDS):
            offenders.append(str(path.relative_to(ROOT)))

    assert offenders == []


def test_readme_disambiguates_dense_gemma_from_moe_validation():
    text = (ROOT / "README.md").read_text(encoding="utf-8")

    assert "google/gemma-4-E2B" in text
    assert "dense effective-parameter models, not MoE models" in text
    assert "google/gemma-4-26B-A4B" in text
    assert "microsoft/Phi-tiny-MoE-instruct" in text
    assert "V3 MoE registration advertises the model's expert count and top-k routing shape" in text
    assert "--moe-e 8" in text
    assert "--moe-top-k 2" in text
    assert "Pass vLLM `--enforce-eager` explicitly only for debugging" in text


def test_only_supported_public_setup_script_remains():
    scripts_dir = ROOT / "scripts"
    scripts = sorted(path.name for path in scripts_dir.iterdir() if path.is_file()) if scripts_dir.exists() else []

    assert scripts == []
    assert (ROOT / "build.sh").is_file()
    assert (ROOT / "run.py").is_file()


def test_supported_console_scripts_are_present():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    scripts = data["project"]["scripts"]

    assert scripts == {
        "akoya-vllm-native-preflight": "akoya_vllm_miner.native.libs:main",
        "akoya-vllm-openai-server": "akoya_vllm_miner.runtime.openai_server:main",
    }
    assert data["project"]["entry-points"]["vllm.general_plugins"] == {
        "akoya_vllm_miner": "akoya_vllm_miner.runtime.plugin:register"
    }


def test_requirements_cover_project_runtime_dependencies():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project_deps = {
        _requirement_name(spec)
        for spec in data["project"]["dependencies"]
    }
    requirements = {
        _requirement_name(line)
        for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }

    assert project_deps - requirements == set()


def test_vllm_extra_includes_flashinfer_jit_executable_dependency():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    vllm_deps = {
        _requirement_name(spec)
        for spec in data["project"]["optional-dependencies"]["vllm"]
    }
    requirements = {
        _requirement_name(line)
        for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }

    assert "ninja" in vllm_deps
    assert "ninja" in requirements


def test_readme_keeps_beginner_build_and_run_path_prominent():
    text = (ROOT / "README.md").read_text(encoding="utf-8")

    assert "bash ./build.sh" in text
    assert "python3 ./run.py --wallet" in text
    assert "It does not install packages into your system Python" in text


def test_package_includes_runtime_and_vllm_compat_namespace():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")

    assert '"src/akoya_vllm_miner"' in text
    assert '"src/vllm_miner"' in text
