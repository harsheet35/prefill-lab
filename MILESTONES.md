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
- [x] Build the live browser Queue & KV-Cache Visualizer driven by real engine telemetry events (with offline replay mode) (`visualizer/index.html`).
- [x] Run [`notebooks/02_week4_paged_engine_l4.ipynb`](notebooks/02_week4_paged_engine_l4.ipynb) on Colab L4 — verified greedy parity (32/32 unchunked + 64-tok APC hit, 31/32 BF16 chunk-packed), captured matched `fifo` vs `continuous` vs `chunked` + solo-long tradeoff ([`results/week4_l4_report.md`](results/week4_l4_report.md)), and bundled **100% real L4 traces** into `visualizer/traces/`.

### Weeks 5–6: Targeted Optimization, First Triton Kernel & Matched vLLM V1 Showdown
- [x] Write custom Triton kernels targeting Week 2's profiler bottlenecks (`fused_rmsnorm` + `paged_kv_write` in `prefill_lab/triton_kernels.py`), wired into `TensorPagedKVCache` + [Lesson 5](lessons/05-triton-kernels-cuda-graphs-and-vllm-v1.md).
- [x] Build turnkey matched head-to-head notebook vs **vLLM V1** ([`notebooks/03_week5_6_triton_and_vllm_v1.ipynb`](notebooks/03_week5_6_triton_and_vllm_v1.ipynb)).
- [x] Verify custom Triton kernels (`fused_rmsnorm` 2.28–2.66x speedup `max_diff=0.0`, `paged_kv_write` 1.19–1.36x `bit_exact=True`) on Colab GPU; kernel measurements are separate from serving results.
- [x] Completed six matched L4 runs and verified all 144 measured requests. See the [vLLM V1 comparison](results/week6_l4_report.md).
- [x] Profiled batches 1, 8 and 16 and ran [four matched serving configurations](results/decode_l4_report.md) on an L4.
- [x] Captured decode graphs for 1 to 16 sequences. [Compared eager, replay and vLLM](results/graphs_l4_report.md) under two loads and checked all logits at 1,320 positions.

### Weeks 7–8: Final Sweeps, Unit Economics & Public Flagship Launch
- [x] Build real $/1M-token & break-even unit economics calculator across L4, A100, H100, H200, and B200 (`prefill_lab/unit_economics.py`).
- [x] Write 2025–2026 distributed frontier digest ([Lesson 6](lessons/06-unit-economics-and-2026-inference-frontier.md)).
- [x] Polish flagship `README.md` + one-command local reproduction (`scripts/repro_local.sh`).
- [x] Deployed live interactive visualizer with real L4 traces to GitHub Pages (`https://harsheet35.github.io/prefill-lab/`).
- [ ] Share final GPU sweep charts + recorded visualizer clip on X / LinkedIn.

---

## Colab Credit Ledger

Starting balance: **1,000.0 compute units** (target spend: 420–540 units).

| Date | Phase | GPU | Duration | Units Used | Remaining | Notes / Commit |
|---|---|---|---:|---:|---:|---|
| 2026-12-25 | Week 1 scaffold | Local | 0h | 0.0 | 1,000.0 | Initial repo + mock baseline |
| 2026-12-26 | Week 2 L4 profile + 3x sweeps | Colab L4 (~2.73 u/hr) | ~0.15h | 0.41 | 999.35 | `profile_trace.py` + `nsys` + 9 HF baseline sweeps (`Qwen2.5-3B-Instruct`) |
| 2026-12-27 | Week 4 L4 parity + policy showdown + Week 5 Triton bench | Colab L4 + T4 fallback | ~0.25h | ~0.65 | ~998.7 | `verify_parity.py`, 6 matched L4 sweeps, solo-long tradeoff, real L4 visualizer traces, Triton micro-bench |
