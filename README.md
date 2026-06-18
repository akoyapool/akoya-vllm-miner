<p align="center">
  <img src="card.png" alt="Akoya Miner" />
</p>

# Akoya vLLM Miner

Akoya vLLM Miner lets your NVIDIA GPU earn Pearl mining rewards while it runs an
AI language model. It behaves like a normal AI text server — the same API that
tools built for OpenAI or vLLM already use — and mines in the background
whenever the model is doing real work.

You start it with one command, point it at your Pearl wallet, and it connects to
the Akoya pool automatically.

---

## What You Need

- A computer with an **NVIDIA GPU** running **Linux** (or **Windows with WSL**).
- **Python 3.12 or newer.**
- An **Akoya wallet address** (it starts with `prl1...`).

That's it. The installer downloads everything else for you.

---

## Step 1 — Install

From inside the project folder, run:

```bash
git clone https://github.com/akoyapool/akoya-vllm-miner.git
cd akoya-vllm-miner
bash ./build.sh
```

This sets up a private, self-contained environment just for the miner.
It does not install packages into your system Python, so nothing else on your
computer is affected.

---

## Step 2 — Start Mining

Replace the wallet with your own Akoya address and give your machine a name:

```bash
python3 ./run.py --wallet "prl1youraddresshere" --worker "rig01"
```

That's all. The miner will:

1. Download the default AI model the first time you run it.
2. Connect to the Akoya pool.
3. Start serving the model and mining in the background.

> **Tip:** Mining only happens while the model is actually working on requests.
> An idle server holds the model in memory but does not earn shares until it
> handles work. See [Sending Requests](#sending-requests) below to give it
> something to do.

---

## Choosing a Model for Your GPU

The default model suits most GPUs with 12 GB or more. If you have less memory,
or a much larger card, pick one from the list below and add it with `--model`:

```bash
python3 ./run.py --wallet "prl1youraddresshere" --worker "rig01" \
  --model pearl-ai/Llama-3.1-8B-Instruct-pearl
```

| Your GPU memory (approx.) | Recommended model | Value for `--model` |
| --- | --- | --- |
| 8–12 GB | TinyLlama (small test model) | `./models/tinyllama-pearl-int7` |
| 12–32 GB | Pearl Llama 3.1 8B *(default)* | `pearl-ai/Llama-3.1-8B-Instruct-pearl` |
| 32–48 GB | Pearl Qwen3 30B-A3B | `pearl-ai/Qwen3-30B-A3B-Instruct-2507-pearl` |
| 48–80 GB | Pearl Gemma 31B | `pearl-ai/Gemma-4-31B-it-pearl` |
| 80 GB+ or multi-GPU | Pearl Llama 3.3 70B | `pearl-ai/Llama-3.3-70B-Instruct-pearl` |

Models with a `pearl-ai/...` name download automatically from Hugging Face the
first time you use them. You can browse them here:
<https://huggingface.co/pearl-ai>.

Only **Pearl** models earn mining shares. Ordinary models can still serve text,
but they will not mine.

---

## Just Want to Test It First?

You can try the miner with a small model without downloading a large one. These
test models are tiny and run on modest hardware:

```bash
# Smallest test model (about 1.2 GB)
mkdir -p models
curl -L https://get.akoyapool.com/models/tinyllama-pearl-int7.tar.gz | tar -xz -C models

python3 ./run.py \
  --wallet "prl1youraddresshere" \
  --worker "test-rig" \
  --model ./models/tinyllama-pearl-int7
```

A second, slightly larger test model is also available
(`phi-tiny-moe-pearl-int7`, about 4.4 GB) for trying mixture-of-experts models.
See [Advanced Usage](#advanced-usage).

These small models are for checking that everything works end to end. They are
not meant for serious mining.

---

## Sending Requests

The miner runs a normal AI text server on `http://127.0.0.1:8000`. You can talk
to it the same way you would any OpenAI-style API:

```bash
curl http://127.0.0.1:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"pearl-ai/Llama-3.1-8B-Instruct-pearl","prompt":"Say one word","max_tokens":4}'
```

Chat apps can use `/v1/chat/completions` exactly as they would with vLLM. Every
request the model handles also produces mining work.

---

## Is It Working?

When things are running correctly you'll see log lines such as:

- `registered Akoya vLLM instance` — connected to the pool.
- `Akoya job received` — the pool sent mining work.
- `useful GEMM rate` — the model is mining while it works.
- `share submitted` / `share result accepted=True` — shares are being accepted.

You can also check live numbers in your browser or with:

```bash
curl http://127.0.0.1:8000/metrics | grep akoya_vllm
```

---

## Common Problems

- **"--wallet is required"** — add `--wallet "prl1..."` to the command.
- **Wallet network mismatch** — make sure your wallet prefix matches the network
  you are connecting to (mainnet, testnet, or local).
- **No `useful GEMM rate` logs** — the server hasn't handled a request yet, or
  the model isn't a Pearl model. Send it a request (see above).
- **Out of memory at startup** — pick a smaller model from the table, or add
  `-- --gpu-memory-utilization 0.85` to the command.
- **"could not find Akoya GEMM CAPI library"** — the GPU native library bundle is
  missing. Put it in `native/lib`, or set `AKOYA_NATIVE_LIB_DIR` to its folder.
- **Repeated share rejects** — check your internet connection, wallet, and that
  the model is a Pearl model. Also make sure your system clock is correct.

More help is in [docs/operations.md](docs/operations.md).

---

## Advanced Usage

Most people never need the options below. They are here for power users and for
local testing and development.

### Serve without mining

```bash
python3 ./run.py --no-pool --model pearl-ai/Llama-3.1-8B-Instruct-pearl
```

### Offer your server for pool-routed inference

By default the miner connects to the pool only for mining. Your local server is
**not** exposed to Akoya-routed inference requests unless you opt in:

```bash
python3 ./run.py \
  --wallet "prl1youraddresshere" \
  --worker "rig01" \
  --inference-stream-mode pool
```

### Pass extra vLLM options

Anything after `--` is handed straight to vLLM:

```bash
python3 ./run.py \
  --wallet "prl1youraddresshere" \
  --worker "rig-multi" \
  --model pearl-ai/Llama-3.3-70B-Instruct-pearl \
  -- --tensor-parallel-size 4 --max-model-len 8192
```

Pass vLLM `--enforce-eager` explicitly only for debugging. Normal runs use CUDA
graph mode so mining matches normal vLLM performance.

### Build options

```bash
bash ./build.sh --python python3.12          # use a specific Python
bash ./build.sh --wheelhouse /path/to/wheels # build from a local wheelhouse
bash ./build.sh --native-lib-dir /path/lib   # native libraries outside the repo
```

### MoE models

For local mixture-of-experts testing, use the `phi-tiny-moe-pearl-int7` test
model:

```bash
mkdir -p models
curl -L https://get.akoyapool.com/models/phi-tiny-moe-pearl-int7.tar.gz | tar -xz -C models

python3 ./run.py \
  --wallet "prl1youraddresshere" \
  --worker "moe-test" \
  --model ./models/phi-tiny-moe-pearl-int7 \
  --moe-e 8 \
  --moe-top-k 2
```

It is a small functional MoE based on `microsoft/Phi-tiny-MoE-instruct`, useful
for proving routing and pool verification — not a production serving model.

MoE registration advertises the model's expert count and top-k routing shape.
For local model paths, `run.py` reads common Hugging Face config fields
automatically. For remote or custom MoE models, pass the shape explicitly with
`--moe-e` and `--moe-top-k` as shown above.

### Mining and metrics tuning

Detailed mining policy, environment variables, the full metrics list, and
operational notes live in [docs/operations.md](docs/operations.md).

---

## Repository Layout

```text
akoya-vllm-miner/
├── build.sh                 # one-shot installer
├── run.py                   # the command you run to start the miner
├── requirements.txt         # packages installed by build.sh
├── native/lib/              # GPU native libraries (release bundle)
├── models/                  # optional local Pearl models
├── src/                     # miner source code
├── tests/                   # automated tests
└── tools/                   # maintainer helper scripts
```

---

## Tests

For developers checking out the source:

```bash
python -m pytest -q
python -m pip wheel . --no-deps
```

Full GPU and pool testing additionally needs the release native libraries, a
CUDA GPU, a Pearl model, and an Akoya endpoint.

---
