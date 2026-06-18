#!/usr/bin/env bash
set -euo pipefail

AKOYA_VLLM_DIR="${AKOYA_VLLM_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
AKOYA_WHEELHOUSE="${AKOYA_WHEELHOUSE:-$AKOYA_VLLM_DIR/wheelhouse}"
AKOYA_NATIVE_LIB_DIR="${AKOYA_NATIVE_LIB_DIR:-$AKOYA_VLLM_DIR/native/lib}"
if [[ -z "${RUN_DIR:-}" ]]; then
  if [[ -n "${HOME:-}" ]]; then
    RUN_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/akoya-vllm-miner"
  else
    RUN_DIR="$AKOYA_VLLM_DIR/.akoya-run"
  fi
fi
PYTHON_BIN="${PYTHON_BIN:-python3}"
DEFAULT_POOL_ADDRESS="https://pool-v2.akoyapool.com:443"
DEFAULT_MODEL="pearl-ai/Llama-3.1-8B-Instruct-pearl"
AKOYA_POOL_ADDRESS="${AKOYA_POOL_ADDRESS:-$DEFAULT_POOL_ADDRESS}"
AKOYA_WALLET="${AKOYA_WALLET:-}"
AKOYA_MODEL="${AKOYA_MODEL:-$DEFAULT_MODEL}"
AKOYA_WORKER_NAME="${AKOYA_WORKER_NAME:-akoya-vllm}"
AKOYA_VLLM_HOST="${AKOYA_VLLM_HOST:-}"
AKOYA_VLLM_PORT="${AKOYA_VLLM_PORT:-}"
AKOYA_MAX_MODEL_LEN="${AKOYA_MAX_MODEL_LEN:-}"
AKOYA_GPU_MEMORY_UTILIZATION="${AKOYA_GPU_MEMORY_UTILIZATION:-}"
RUN_PREFLIGHT=1
MIN_PYTHON_VERSION="3.12"

if [[ -z "${CUDA_HOME:-}" && -d /usr/local/cuda ]]; then
  export CUDA_HOME=/usr/local/cuda
fi
if [[ -n "${CUDA_HOME:-}" && -d "$CUDA_HOME/bin" ]]; then
  export PATH="$CUDA_HOME/bin:$PATH"
fi
if [[ -n "${CUDA_HOME:-}" && -d "$CUDA_HOME/lib64" ]]; then
  export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
fi

usage() {
  cat <<EOF
Usage:
  bash ./build.sh [options]

Options:
  --wallet <address>       Akoya wallet address. Can also use AKOYA_WALLET.
  --model <path-or-id>     Pearl-quantized model path or id. Default: $DEFAULT_MODEL
  --pool-address <url>     Pool endpoint. Default: $DEFAULT_POOL_ADDRESS
  --worker <name>          Worker name. Default: $AKOYA_WORKER_NAME
  --host <host>            Optional OpenAI server host override.
  --port <port>            Optional OpenAI server port override.
  --run-dir <path>         Run environment directory. Default: $RUN_DIR
  --python <path>          Python executable. Default: $PYTHON_BIN
  --native-lib-dir <path>  Native useful GEMM library directory.
  --wheelhouse <path>      Release wheelhouse directory.
  --skip-preflight         Do not run the native GPU library check during setup.
  -h, --help               Show this help.

One-command start:
  bash ./build.sh
  python3 ./run.py --wallet <wallet> --worker useful-0
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --wallet)
      AKOYA_WALLET="${2:?missing value for --wallet}"
      shift 2
      ;;
    --model)
      AKOYA_MODEL="${2:?missing value for --model}"
      shift 2
      ;;
    --pool-address)
      AKOYA_POOL_ADDRESS="${2:?missing value for --pool-address}"
      shift 2
      ;;
    --worker)
      AKOYA_WORKER_NAME="${2:?missing value for --worker}"
      shift 2
      ;;
    --host)
      AKOYA_VLLM_HOST="${2:?missing value for --host}"
      shift 2
      ;;
    --port)
      AKOYA_VLLM_PORT="${2:?missing value for --port}"
      shift 2
      ;;
    --run-dir)
      RUN_DIR="${2:?missing value for --run-dir}"
      shift 2
      ;;
    --python)
      PYTHON_BIN="${2:?missing value for --python}"
      shift 2
      ;;
    --native-lib-dir)
      AKOYA_NATIVE_LIB_DIR="${2:?missing value for --native-lib-dir}"
      shift 2
      ;;
    --wheelhouse)
      AKOYA_WHEELHOUSE="${2:?missing value for --wheelhouse}"
      shift 2
      ;;
    --skip-preflight)
      RUN_PREFLIGHT=0
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ ! -d "$AKOYA_WHEELHOUSE" ]] || ! compgen -G "$AKOYA_WHEELHOUSE/*.whl" > /dev/null; then
  WHEELHOUSE_HAS_WHEELS=0
else
  WHEELHOUSE_HAS_WHEELS=1
fi

if [[ "$WHEELHOUSE_HAS_WHEELS" -eq 0 ]]; then
  cat <<EOF
Source checkout mode: no release wheelhouse found at:
  $AKOYA_WHEELHOUSE

Installing this repo from source and using normal Python package indexes for public dependencies.
Official release bundles should include wheelhouse/ for the Akoya vLLM/Pearl runtime wheels.
EOF
fi

python_exists() {
  if [[ "$PYTHON_BIN" == */* ]]; then
    [[ -x "$PYTHON_BIN" ]]
  else
    command -v "$PYTHON_BIN" >/dev/null 2>&1
  fi
}

install_uv_python() {
  if ! command -v uv >/dev/null 2>&1; then
    return 1
  fi
  echo "Installing Python $MIN_PYTHON_VERSION with uv for the Akoya run environment."
  uv python install "$MIN_PYTHON_VERSION"
  PYTHON_BIN="$(uv python find "$MIN_PYTHON_VERSION")"
}

if ! python_exists; then
  echo "Python executable not found: $PYTHON_BIN"
  if ! install_uv_python; then
    cat >&2 <<EOF

Install Python $MIN_PYTHON_VERSION or newer, then rerun:

  bash ./build.sh --python python3.12

On Ubuntu/WSL with deadsnakes enabled:

  sudo apt install python3.12 python3.12-venv python3.12-dev
EOF
    exit 1
  fi
fi

if ! "$PYTHON_BIN" - <<'PY'
import sys
if sys.version_info < (3, 12):
    raise SystemExit(1)
PY
then
  current_version="$("$PYTHON_BIN" -c 'import sys; print(sys.version.split()[0])' 2>/dev/null || echo unknown)"
  echo "Python $MIN_PYTHON_VERSION or newer is required, got $current_version from: $PYTHON_BIN"
  if ! install_uv_python; then
    cat >&2 <<EOF

Install Python $MIN_PYTHON_VERSION or newer, then rerun:

  bash ./build.sh --python python3.12

On Ubuntu/WSL with deadsnakes enabled:

  sudo apt install python3.12 python3.12-venv python3.12-dev
EOF
    exit 1
  fi
fi

echo "Using Python: $PYTHON_BIN"

if [[ ! -d "$AKOYA_NATIVE_LIB_DIR" ]]; then
  cat >&2 <<EOF
Missing native useful GEMM artifacts:
  $AKOYA_NATIVE_LIB_DIR

Copy the release native/lib bundle into the repo or set AKOYA_NATIVE_LIB_DIR before running this script.
EOF
  exit 1
fi

mkdir -p "$RUN_DIR"
if [[ -d "$RUN_DIR/.venv" ]]; then
  rm -rf "$RUN_DIR/.venv"
fi
"$PYTHON_BIN" -m venv "$RUN_DIR/.venv"
source "$RUN_DIR/.venv/bin/activate"
python -m pip install --upgrade wheel
if [[ "$WHEELHOUSE_HAS_WHEELS" -eq 1 ]]; then
  python -m pip install "$AKOYA_WHEELHOUSE"/*.whl
  python -m pip install --find-links "$AKOYA_WHEELHOUSE" -r "$AKOYA_VLLM_DIR/requirements.txt"
  python -m pip install --no-deps --find-links "$AKOYA_WHEELHOUSE" "$AKOYA_VLLM_DIR"
else
  python -m pip install -r "$AKOYA_VLLM_DIR/requirements.txt"
  python -m pip install --no-deps "$AKOYA_VLLM_DIR"
fi

missing_runtime_modules="$(
  python - <<'PY'
import importlib.util

missing = [name for name in ("vllm", "vllm_miner") if importlib.util.find_spec(name) is None]
print(" ".join(missing))
PY
)"
if [[ -n "$missing_runtime_modules" ]]; then
  cat >&2 <<EOF

Warning: the run environment is missing runtime module(s): $missing_runtime_modules

The native preflight can still run, but the OpenAI server will not start until these are installed.
Use an Akoya release wheelhouse, or set AKOYA_WHEELHOUSE to a directory containing the vLLM/Pearl runtime wheels and rerun:

  bash ./build.sh --wheelhouse /path/to/wheelhouse --model <model> --wallet <wallet>
EOF
fi

cat > "$RUN_DIR/env.sh" <<EOF
export AKOYA_NATIVE_LIB_DIR="$AKOYA_NATIVE_LIB_DIR"
export AKOYA_POOL_ADDRESS="$AKOYA_POOL_ADDRESS"
export AKOYA_WALLET="$AKOYA_WALLET"
export AKOYA_MODEL="$AKOYA_MODEL"
export AKOYA_VLLM_MODEL="$AKOYA_MODEL"
export AKOYA_WORKER_NAME="$AKOYA_WORKER_NAME"
EOF

if [[ -n "$AKOYA_VLLM_HOST" ]]; then
  echo "export AKOYA_VLLM_HOST=\"$AKOYA_VLLM_HOST\"" >> "$RUN_DIR/env.sh"
fi
if [[ -n "$AKOYA_VLLM_PORT" ]]; then
  echo "export AKOYA_VLLM_PORT=\"$AKOYA_VLLM_PORT\"" >> "$RUN_DIR/env.sh"
fi
if [[ -n "$AKOYA_MAX_MODEL_LEN" ]]; then
  echo "export AKOYA_MAX_MODEL_LEN=\"$AKOYA_MAX_MODEL_LEN\"" >> "$RUN_DIR/env.sh"
fi
if [[ -n "$AKOYA_GPU_MEMORY_UTILIZATION" ]]; then
  echo "export AKOYA_GPU_MEMORY_UTILIZATION=\"$AKOYA_GPU_MEMORY_UTILIZATION\"" >> "$RUN_DIR/env.sh"
fi

if [[ -n "${CUDA_HOME:-}" ]]; then
  cat >> "$RUN_DIR/env.sh" <<EOF
export CUDA_HOME="$CUDA_HOME"
EOF
fi

if [[ "$RUN_PREFLIGHT" -eq 1 ]]; then
  akoya-vllm-native-preflight
fi

cat <<EOF

Build complete.

Start the Akoya useful vLLM OpenAI server with:

  python3 ./run.py

The server defaults to Akoya Pool at https://pool-v2.akoyapool.com:443.
Pass --pool-address only for testnet, staging, or local development.
EOF
