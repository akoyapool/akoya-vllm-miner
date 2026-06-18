#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
RUN_DIR="${RUN_DIR:-$ROOT_DIR/.akoya-validate/run}"
AKOYA_NATIVE_LIB_DIR="${AKOYA_NATIVE_LIB_DIR:-$ROOT_DIR/native/lib}"
AKOYA_MINER_DIR="${AKOYA_MINER_DIR:-}"
NATIVE_ARCH="${PEARL_GEMM_ARCH:-}"
BUILD_NATIVE_FROM_AKOYA_MINER=auto
RUN_BUILD=1
RUN_CPU_TESTS=1
RUN_CUDA_TESTS=1
RUN_AKOYA_MINER_TESTS=auto
RUN_OPENAI_SMOKE=0
MODEL=""
POOL_ADDRESS=""
WALLET=""
WORKER_NAME="validation"
HOST="127.0.0.1"
PORT="8000"
LOAD_REQUESTS=256
LOAD_RATE=32
LOAD_CONCURRENCY=32
LOAD_MAX_TOKENS=32

usage() {
  cat <<EOF
Usage:
  bash ./validate-gpu.sh [options]

Common rented-server validation:
  bash ./validate-gpu.sh --python python3.12

Options:
  --python <path>             Python executable for build.sh. Default: $PYTHON_BIN
  --native-lib-dir <path>     Native artifact directory. Default: $AKOYA_NATIVE_LIB_DIR
  --run-dir <path>            Isolated validation venv/cache dir. Default: $RUN_DIR
  --skip-build                Reuse the existing run dir/venv.
  --skip-cpu-tests            Skip Python CPU tests.
  --skip-cuda-tests           Skip CUDA/native diagnostics.
  --akoya-miner-dir <path>    Optional akoya-miner checkout for native/C# tests.
  --native-arch <arch>        Native arch profile: ampere|ada|h100|b200|blackwell.
  --skip-native-build         Do not build/stage native libs from akoya-miner.
  --require-native-build      Fail unless akoya-miner native build/stage succeeds.
  --skip-akoya-miner-tests    Do not run akoya-miner tests even if available.
  --require-akoya-miner-tests Fail if akoya-miner tests cannot be run.
  --openai-smoke              Start run.py and exercise the OpenAI API.
  --model <path-or-id>        Model for --openai-smoke.
  --pool-address <url>        Pool endpoint for --openai-smoke; omitted uses --no-pool.
  --wallet <address>          Wallet for --openai-smoke pool mode.
  --worker <name>             Worker name for --openai-smoke. Default: $WORKER_NAME
  --host <host>               OpenAI host. Default: $HOST
  --port <port>               OpenAI port. Default: $PORT
  --load-requests <n>         Requests for OpenAI smoke. Default: $LOAD_REQUESTS
  --load-rate <n>             Request rate for OpenAI smoke. Default: $LOAD_RATE
  --load-concurrency <n>      Concurrency for OpenAI smoke. Default: $LOAD_CONCURRENCY
  --load-max-tokens <n>       Max tokens for OpenAI smoke. Default: $LOAD_MAX_TOKENS
  -h, --help                  Show this help.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --python) PYTHON_BIN="${2:?missing value for --python}"; shift 2 ;;
    --native-lib-dir) AKOYA_NATIVE_LIB_DIR="${2:?missing value for --native-lib-dir}"; shift 2 ;;
    --run-dir) RUN_DIR="${2:?missing value for --run-dir}"; shift 2 ;;
    --skip-build) RUN_BUILD=0; shift ;;
    --skip-cpu-tests) RUN_CPU_TESTS=0; shift ;;
    --skip-cuda-tests) RUN_CUDA_TESTS=0; shift ;;
    --akoya-miner-dir) AKOYA_MINER_DIR="${2:?missing value for --akoya-miner-dir}"; shift 2 ;;
    --native-arch) NATIVE_ARCH="${2:?missing value for --native-arch}"; shift 2 ;;
    --skip-native-build) BUILD_NATIVE_FROM_AKOYA_MINER=0; shift ;;
    --require-native-build) BUILD_NATIVE_FROM_AKOYA_MINER=require; shift ;;
    --skip-akoya-miner-tests) RUN_AKOYA_MINER_TESTS=0; shift ;;
    --require-akoya-miner-tests) RUN_AKOYA_MINER_TESTS=require; shift ;;
    --openai-smoke) RUN_OPENAI_SMOKE=1; shift ;;
    --model) MODEL="${2:?missing value for --model}"; shift 2 ;;
    --pool-address) POOL_ADDRESS="${2:?missing value for --pool-address}"; shift 2 ;;
    --wallet) WALLET="${2:?missing value for --wallet}"; shift 2 ;;
    --worker) WORKER_NAME="${2:?missing value for --worker}"; shift 2 ;;
    --host) HOST="${2:?missing value for --host}"; shift 2 ;;
    --port) PORT="${2:?missing value for --port}"; shift 2 ;;
    --load-requests) LOAD_REQUESTS="${2:?missing value for --load-requests}"; shift 2 ;;
    --load-rate) LOAD_RATE="${2:?missing value for --load-rate}"; shift 2 ;;
    --load-concurrency) LOAD_CONCURRENCY="${2:?missing value for --load-concurrency}"; shift 2 ;;
    --load-max-tokens) LOAD_MAX_TOKENS="${2:?missing value for --load-max-tokens}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "$AKOYA_MINER_DIR" && -d "$ROOT_DIR/../akoya-miner" ]]; then
  AKOYA_MINER_DIR="$(cd "$ROOT_DIR/../akoya-miner" && pwd)"
fi

detect_native_arch() {
  if [[ -n "$NATIVE_ARCH" ]]; then
    echo "$NATIVE_ARCH"
    return
  fi
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo ""
    return
  fi
  local cap
  cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d '[:space:]')"
  case "$cap" in
    8.0|8.6|8.7) echo ampere ;;
    8.9) echo ada ;;
    9.0) echo h100 ;;
    10.*) echo b200 ;;
    12.*) echo blackwell ;;
    *) echo "" ;;
  esac
}

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOG_DIR="$ROOT_DIR/.akoya-validate/$STAMP"
mkdir -p "$LOG_DIR"
exec > >(tee "$LOG_DIR/validate.log") 2>&1

export AKOYA_NATIVE_LIB_DIR
export RUN_DIR

echo "Akoya vLLM GPU validation"
echo "root=$ROOT_DIR"
echo "log_dir=$LOG_DIR"
echo "python=$PYTHON_BIN"
echo "run_dir=$RUN_DIR"
echo "native_lib_dir=$AKOYA_NATIVE_LIB_DIR"
cd "$ROOT_DIR"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi | tee "$LOG_DIR/nvidia-smi.txt"
else
  echo "nvidia-smi not found"
fi

run_native_build=0
if [[ "$BUILD_NATIVE_FROM_AKOYA_MINER" == "require" ]]; then
  run_native_build=1
elif [[ "$BUILD_NATIVE_FROM_AKOYA_MINER" == "auto" && -n "$AKOYA_MINER_DIR" && -d "$AKOYA_MINER_DIR" ]]; then
  run_native_build=1
fi

if [[ "$run_native_build" == "1" ]]; then
  if [[ -z "$AKOYA_MINER_DIR" || ! -d "$AKOYA_MINER_DIR" ]]; then
    echo "akoya-miner directory was required for native build but not found" >&2
    exit 1
  fi
  ARCH_TO_BUILD="$(detect_native_arch)"
  if [[ -z "$ARCH_TO_BUILD" ]]; then
    echo "Could not detect native arch. Pass --native-arch ampere|ada|h100|b200|blackwell." >&2
    exit 1
  fi
  echo
  echo "== akoya-miner native build/stage =="
  echo "akoya_miner_dir=$AKOYA_MINER_DIR"
  echo "native_arch=$ARCH_TO_BUILD"
  (
    cd "$AKOYA_MINER_DIR"
    PEARL_GEMM_ARCH="$ARCH_TO_BUILD" BACKEND=cuda bash ./build.sh
  ) 2>&1 | tee "$LOG_DIR/akoya-miner-build.log"
  mkdir -p "$AKOYA_NATIVE_LIB_DIR"
  cp "$AKOYA_MINER_DIR/out/libpearl_gemm_capi.so" \
    "$AKOYA_NATIVE_LIB_DIR/libpearl_gemm_capi_${ARCH_TO_BUILD}.so"
  cp "$AKOYA_MINER_DIR/out/libpearl_gemm_capi.so" \
    "$AKOYA_NATIVE_LIB_DIR/libpearl_gemm_capi.so"
  if [[ -f "$AKOYA_MINER_DIR/out/libpearl_mining_capi.so" ]]; then
    cp "$AKOYA_MINER_DIR/out/libpearl_mining_capi.so" \
      "$AKOYA_NATIVE_LIB_DIR/libpearl_mining_capi.so"
  fi
  echo "staged_native_library=$AKOYA_NATIVE_LIB_DIR/libpearl_gemm_capi_${ARCH_TO_BUILD}.so"
elif [[ "$BUILD_NATIVE_FROM_AKOYA_MINER" == "auto" ]]; then
  echo
  echo "== akoya-miner native build/stage =="
  echo "Skipped: no akoya-miner checkout detected. Use --akoya-miner-dir or --require-native-build."
fi

if [[ "$RUN_BUILD" == "1" ]]; then
  echo
  echo "== build.sh =="
  bash "$ROOT_DIR/build.sh" \
    --python "$PYTHON_BIN" \
    --run-dir "$RUN_DIR" \
    --native-lib-dir "$AKOYA_NATIVE_LIB_DIR" \
    2>&1 | tee "$LOG_DIR/build.log"
fi

VENV_PY="$RUN_DIR/.venv/bin/python"
if [[ ! -x "$VENV_PY" ]]; then
  echo "Validation Python not found: $VENV_PY" >&2
  exit 1
fi

echo
echo "== native preflight =="
"$VENV_PY" -m akoya_vllm_miner.native.libs 2>&1 | tee "$LOG_DIR/native-preflight.log"

if [[ "$RUN_CPU_TESTS" == "1" ]]; then
  echo
  echo "== Python CPU tests =="
  "$VENV_PY" -m pytest -q 2>&1 | tee "$LOG_DIR/pytest-cpu.log"
fi

if [[ "$RUN_CUDA_TESTS" == "1" ]]; then
  echo
  echo "== Python CUDA/native diagnostics =="
  AKOYA_RUN_CUDA_TESTS=1 "$VENV_PY" -m pytest -q \
    tests/test_native_libs.py \
    tests/test_host_signal.py \
    tests/test_useful_capi.py \
    tests/test_graph_ops.py \
    tests/test_useful_gemm_runtime.py \
    tests/test_moe_runtime.py \
    2>&1 | tee "$LOG_DIR/pytest-cuda.log"
fi

run_akoya_miner_tests=0
if [[ "$RUN_AKOYA_MINER_TESTS" == "require" ]]; then
  run_akoya_miner_tests=1
elif [[ "$RUN_AKOYA_MINER_TESTS" == "auto" && -n "$AKOYA_MINER_DIR" && -d "$AKOYA_MINER_DIR" ]]; then
  run_akoya_miner_tests=1
fi

if [[ "$run_akoya_miner_tests" == "1" ]]; then
  if [[ -z "$AKOYA_MINER_DIR" || ! -d "$AKOYA_MINER_DIR" ]]; then
    echo "akoya-miner directory was required but not found" >&2
    exit 1
  fi
  if ! command -v dotnet >/dev/null 2>&1; then
    echo "dotnet was required for akoya-miner tests but was not found" >&2
    exit 1
  fi
  echo
  echo "== akoya-miner focused native tests =="
  (
    cd "$AKOYA_MINER_DIR"
    dotnet test tests/Akoya.Miner.Tests/Akoya.Miner.Tests.csproj -c Release \
      --filter "FullyQualifiedName~HostSignal" &&
    AKOYA_RUN_CUDA_TESTS=1 dotnet test tests/Akoya.PearlGemm.Tests/Akoya.PearlGemm.Tests.csproj -c Release \
      --filter "FullyQualifiedName~Useful"
  ) 2>&1 | tee "$LOG_DIR/akoya-miner-tests.log"
elif [[ "$RUN_AKOYA_MINER_TESTS" == "auto" ]]; then
  echo
  echo "== akoya-miner focused native tests =="
  echo "Skipped: no akoya-miner checkout detected. Use --akoya-miner-dir to enable."
fi

SERVER_PID=""
cleanup() {
  if [[ -n "$SERVER_PID" ]]; then
    kill "$SERVER_PID" >/dev/null 2>&1 || true
    wait "$SERVER_PID" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

if [[ "$RUN_OPENAI_SMOKE" == "1" ]]; then
  if [[ -z "$MODEL" ]]; then
    echo "--openai-smoke requires --model" >&2
    exit 2
  fi
  echo
  echo "== OpenAI server smoke =="
  PROBE_FILE="$LOG_DIR/probe.jsonl"
  SERVER_LOG="$LOG_DIR/openai-server.log"
  RUN_ARGS=(
    "$ROOT_DIR/run.py"
    --model "$MODEL"
    --host "$HOST"
    --port "$PORT"
  )
  if [[ -n "$POOL_ADDRESS" ]]; then
    if [[ -z "$WALLET" ]]; then
      echo "--pool-address requires --wallet for pool mode" >&2
      exit 2
    fi
    RUN_ARGS+=(--pool-address "$POOL_ADDRESS" --wallet "$WALLET" --worker "$WORKER_NAME")
  else
    RUN_ARGS+=(--no-pool)
  fi

  AKOYA_VLLM_PROBE_FILE="$PROBE_FILE" "$VENV_PY" "${RUN_ARGS[@]}" >"$SERVER_LOG" 2>&1 &
  SERVER_PID="$!"

  for _ in $(seq 1 120); do
    if curl -fsS "http://$HOST:$PORT/health" >/dev/null 2>&1; then
      break
    fi
    if ! kill -0 "$SERVER_PID" >/dev/null 2>&1; then
      echo "OpenAI server exited early; see $SERVER_LOG" >&2
      exit 1
    fi
    sleep 1
  done
  curl -fsS "http://$HOST:$PORT/health" >/dev/null

  "$VENV_PY" "$ROOT_DIR/tools/load_openai.py" \
    --url "http://$HOST:$PORT" \
    --requests "$LOAD_REQUESTS" \
    --rate "$LOAD_RATE" \
    --concurrency "$LOAD_CONCURRENCY" \
    --max-tokens "$LOAD_MAX_TOKENS" \
    2>&1 | tee "$LOG_DIR/openai-load.log"

  "$VENV_PY" "$ROOT_DIR/tools/summarize_probe.py" "$PROBE_FILE" 2>&1 | tee "$LOG_DIR/probe-summary.log" || true
fi

echo
echo "Validation complete."
echo "logs=$LOG_DIR"
