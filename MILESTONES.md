# Milestones & Colab Credit Ledger

## Execution Plan (8 Weeks, Depth-First)

### Weeks 1–2: Reproducible Baseline & Profiler Trace
- [x] Scaffold repo, roofline calculator, synthetic multilingual workload generator, naive streaming server (`mock` + `hf`), and SSE benchmark harness.
- [x] Complete [Lesson 1](lessons/01-prefill-vs-decode-and-metrics.md) roofline + mock baseline verification.
- [x] Harden benchmark harness (fake-SSE preflight tests, warmup, `/metrics/reset`, server queue-wait separation, true TPOT) & write [Lesson 2](lessons/02-profiling-and-first-gpu-baseline.md) + `profile_trace.py`.
- [x] Run Week 2 baseline + isolated GPU profile on Colab **L4** (`Qwen2.5-3B-Instruct`, 3 repeats across `short`, `long`, `mixed`).
- [x] Save raw CSVs, JSONs, and `torch_profiler_table.txt` to [`results/week2_l4_report.md`](results/week2_l4_report.md) and diagnose the top bottlenecks before touching Week 3.

### Weeks 3–4: Continuous Batching, Chunked Prefill, Paged KV & Live Visualizer
- [x] Implement continuous batching (iteration-level scheduling) + `HFPagedModelRunner` packed forward pass (`prefill_lab/scheduler.py`, `prefill_lab/engine.py`).
- [x] Implement block-table KV allocation (`PagedKVBlockManager` + `TensorPagedKVCache`) + prefix caching + LIFO preemption + cancellation (`prefill_lab/kv_cache.py`).
- [x] Implement chunked prefill (`policy="chunked"`) and verify on CPU tests + [Lesson 3](lessons/03-continuous-batching-paged-kv-and-chunked-prefill.md).
- [ ] Verify token-for-token greedy parity on Colab L4 against Week 2 `greedy_reference_token_ids` and run matched `fifo` vs `continuous` vs `chunked` L4 sweeps.
- [ ] Build the live browser Queue & KV-Cache Visualizer driven by real engine telemetry events (with offline replay mode).
- [ ] **Week 4 Go/No-Go Gate:** Correct engine + repeatable benchmark + measured bottleneck + working live trace. *(If behind, cut second external baseline and visual polish before proceeding.)*

### Weeks 5–6: Targeted Optimization, First Triton Kernel & Matched vLLM V1 Showdown
- [ ] Write one Triton kernel targeting a profiler-proven bottleneck (e.g., paged KV append/gather, fused RMSNorm+RoPE, or FP8 KV quantization) + CUDA Graph decode capture.
- [ ] Run matched head-to-head load sweeps against **vLLM V1** (same GPU, model, precision, traces, repeated runs).
- [ ] Document the exact gap vs. vLLM V1 and at least one workload where our optimization hurts.
- [ ] *(Optional if ahead)* Add **SGLang** comparison and 2026 ablations (FP8 vs AWQ, EAGLE-3/MTP, FlashInfer, guided decoding overhead).

### Weeks 7–8: Final Sweeps, Unit Economics & Public Flagship Launch
- [ ] Run final repeated sweeps on A100 (and optional short H100 comparison) with one-command reproduction script.
- [ ] Compute real $/1M-token cost curves across L4, A100, H100, H200, and B200.
- [ ] Publish final engineering writeup, interactive replayable visualizer demo, load curves, and raw benchmark CSVs.
- [ ] *(Separate study notes)* 2026 distributed frontier digest (`llm-d`/GAIE, NIXL, Mooncake, LMCache, DeepEP, NVIDIA Dynamo, NSA, Hybrid Mamba, RL rollout serving).

---

## Colab Credit Ledger

Starting balance: **1,000.0 compute units** (target spend: 420–540 units).

| Date | Phase | GPU | Duration | Units Used | Remaining | Notes / Commit |
|---|---|---|---:|---:|---:|---|
| 2026-12-25 | Week 1 scaffold | Local | 0h | 0.0 | 1,000.0 | Initial repo + mock baseline |
| 2026-12-26 | Week 2 L4 profile + 3x sweeps | Colab L4 (~2.73 u/hr) | ~0.15h | 0.41 | 999.35 | `profile_trace.py` + `nsys` + 9 HF baseline sweeps (`Qwen2.5-3B-Instruct`) |
