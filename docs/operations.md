# Operations

This miner has one supported runtime flow:

1. Run `bash ./build.sh` once to prepare the private run environment. On Linux/WSL this defaults to `~/.cache/akoya-vllm-miner`.
2. Start the server with `python3 ./run.py --wallet <wallet> --worker <worker>`.
3. Register with Akoya Edge as protocol V3 unless `--no-pool` is set.
4. Receive a job containing V3 `pool_seed` (wire field `b_seed`), sigma, target, and useful metadata.
5. Serve normal OpenAI-compatible vLLM requests.
6. Run useful GEMM mining only during request execution.
7. Submit V3 share candidates asynchronously.
8. Log accepted, rejected, and block-candidate results.

There is exactly one Akoya pool connection per vLLM instance. Multi-GPU workers/ranks connect to the local coordinator over IPC, receive the current job snapshot, and forward serialized share candidates back to that coordinator. Workers must not open their own Akoya gRPC sessions.

The default pool address is `https://pool-v2.akoyapool.com:443`, which uses TLS. Use an `https://` endpoint for testnet or staging. Use `http://` only for local plaintext development.

## Expected Logs

- `registered Akoya vLLM instance protocol=3`: the single pool registration for this vLLM instance succeeded.
- `Akoya pool coordinator started`: the local worker IPC endpoint is ready.
- `Akoya worker connected`: a vLLM worker/rank connected to the local coordinator.
- `Akoya job received`: the coordinator received a pool mining job and published it to workers.
- `Akoya pool inference stream reserved but not connected`: the inference-routing boundary is active but no `InferenceRequestStream` has been opened.
- `Akoya pool inference stream connecting`: `--inference-stream-mode pool` opened the parallel inference stream.
- `Akoya inference stream accepted`: Edge accepted the miner's inference stream hello and can dispatch requests.
- `useful GEMM rate`: eligible Pearl GEMMs are reaching the useful native path. Startup profiling and warmup GEMMs may mine too.
- `share submitted`: a candidate was serialized and sent to Edge.
- `share result accepted=True`: Edge accepted the share.
- `block candidate found`: Edge reported the submitted share as a block candidate.

Pool-routed inference uses a separate `InferenceRequestStream` boundary alongside `MiningStream`. The boundary is `reserved` by default: it records the local OpenAI endpoint, model identity, and admission limits, but it does not open a second pool stream. This lets users mine while keeping their local vLLM server private. When running an E2E inference test or explicitly offering capacity to Akoya, start with `--inference-stream-mode pool` to open the stream after the normal V3 registration. The stream carries pool-dispatched inference requests, response delivery, cancellation, and inference payout/slashing signals. It is intentionally not part of the mining stream.

The inference stream shares the same vLLM instance as local user traffic. Pool-routed requests are submitted through the same local OpenAI-compatible server and constrained by their own concurrency budget so local requests continue to interleave normally. Useful mining remains active underneath those routed requests exactly as it does for local requests.

## Common Failures

- `could not find Akoya GEMM CAPI library`: set `AKOYA_NATIVE_LIB_DIR` to the native artifact directory.
- `selected library does not support the current GPU SM`: use a native bundle built for the GPU architecture.
- missing `pearl_capi_noisy_gemm_useful`: the native bundle is headless-only and cannot serve useful output.
- pool registration failure: check `--pool-address`, `--wallet`, and Edge protocol V3 support.
- no useful GEMM rate logs: the model is not using Pearl quantized GEMMs or requests are not reaching eligible shapes.
- repeated share rejects: check Edge target, sigma/job freshness, and V3 `pool_seed` binding.
- `useful_slot_exhausted`: all native useful GEMM slots are busy and overflow is disabled or failed. Increase `AKOYA_VLLM_SLOT_POOL_SIZE` or leave `AKOYA_VLLM_SLOT_OVERFLOW=1`; the runtime intentionally does not silently drop mining work.
- wallet required: pass `--wallet` or set `AKOYA_WALLET`, unless you are intentionally using `--no-pool`.

## Native Slot Pool

Useful GEMM results are asynchronous. Every in-flight call owns a slot containing its host signal state, pinned signal header, scratch buffers, completion event, and share metadata until the poller has consumed the result. The default is `AKOYA_VLLM_SLOT_POOL_SIZE=128` per device with `AKOYA_VLLM_SLOT_OVERFLOW=1`, matching the release priority of correctness over silently missed mining work.

## Metrics

Akoya metrics are registered into vLLM's existing Prometheus exporter. Scrape the same server and port used for OpenAI requests:

```bash
curl http://127.0.0.1:8000/metrics | grep akoya_vllm
```

There is no separate Akoya metrics endpoint. The implementation uses an internal JSONL spool file only because vLLM's API/coordinator process and EngineCore process both need to contribute metrics.

Core operational metrics:

- `akoya_vllm_coordinator_up`: coordinator process state.
- `akoya_vllm_pool_registered`: successful pool registration by pool id.
- `akoya_vllm_jobs_received_total`: jobs received from Edge.
- `akoya_vllm_current_job_target_nbits`: current pool-assigned target.
- `akoya_vllm_worker_mining_enabled`: request-time share submission gate.
- `akoya_vllm_inference_stream_connected`: pool-routed inference stream state.
- `akoya_vllm_pool_inference_concurrency`: configured pool-routed inference concurrency budget.
- `akoya_vllm_local_request_reserve`: configured local request reserve for interleaving.
- `akoya_vllm_pool_inference_requests_started_total`: pool-routed requests executed by this miner.
- `akoya_vllm_pool_inference_requests_finished_total`: pool-routed requests completed by this miner.
- `akoya_vllm_request_gemms_total`: request GEMMs reaching the useful runtime.
- `akoya_vllm_useful_capi_calls_total`: useful native calls made by the runtime.
- `akoya_vllm_useful_hashes_per_second`: aggregate useful hash rate.
- `akoya_vllm_useful_tmads_per_second`: aggregate useful TMAD/s.
- `akoya_vllm_expected_seconds_per_open`: expected seconds per target hit at current difficulty.
- `akoya_vllm_layer_hashes_per_second{layer_id=...}`: per-layer useful contribution.
- `akoya_vllm_layer_avg_total_ms{layer_id=...}`: per-layer request-path cost.
- `akoya_vllm_useful_op_completed_launches_delta`: CUDA graph/native replay activity.
- `akoya_vllm_useful_op_native_reported_device_bytes`: native useful-op VRAM.
- `akoya_vllm_useful_op_overwritten_signals`: signal ownership health; should stay zero.
- `akoya_vllm_native_signal_corruption_total`: native target/ownership mismatch; should stay zero.
- `akoya_vllm_gpu_memory_used_bytes`: GPU memory from `nvidia-smi`.
- `akoya_vllm_share_results_total`: accepted/rejected/block share outcomes.
- `akoya_vllm_share_rejects_total{reason=...}`: local reject accounting.

Use `--no-metrics` only when you explicitly do not want Akoya metrics added to vLLM's `/metrics` output.
