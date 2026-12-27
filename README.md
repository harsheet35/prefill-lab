# prefill-lab

A single-GPU LLM serving engine built from first principles, paired with a **live browser Queue & KV-Cache Visualizer**, custom **Triton kernels**, and reproducible benchmarks against **vLLM V1**.

## Core Question

> **Can continuous batching, chunked prefill, and paged KV management keep short multilingual assistant turns responsive when long prompts enter the queue — and where does a custom single-GPU engine still lose to vLLM V1?**

---

## 60-Second Architecture & Real L4 Findings

```text
Synthetic Multilingual Traffic (EN / HI / TA / Hinglish / ES / JA)
       │
       ▼
OpenAI-Compatible SSE Server  ──►  WS /ws/telemetry  ──►  Live Browser Visualizer
(server_naive.py / server_engine.py)                      (KV block grid + step spikes)
       │
       ▼
Iteration-Level Scheduler (FIFO | Continuous | Chunked Prefill budget=256)
  ├─ PagedKVBlockManager (block_size=16, prefix-chained APC, ref_count, LRU eviction, LIFO preemption)
  └─ Packed Forward Pass (HFPagedModelRunner + Triton fused RMSNorm & Paged KV Write)
```

### Real Hardware Baseline Captured on NVIDIA L4 (`Qwen/Qwen2.5-3B-Instruct`, BF16, SDPA)
Full report & raw CSVs: [`results/week2_l4_report.md`](results/week2_l4_report.md) (3 repeats per regime, <0.6% variance, `0.41` Colab compute units).

| Measurement (`Qwen2.5-3B`, L4) | Measured | Roofline / Target | Diagnosis |
|---|---:|---:|---|
| **Isolated Decode ITL (`B=1`)** | `38.2–42.2 ms/tok` | `20.6–20.8 ms/tok` | `1.84x–2.05x` gap; `torch.profiler` showed **`1.145s` CPU vs `412.7ms` CUDA** (`aten::mul` 4x & `aten::add` 9.5x launch-bound) |
| **HF `DynamicCache` Churn** | `2,320` `aten::cat` calls (`1.03 GB`) | `0` `aten::cat` calls | Fixed by pre-allocated `TensorPagedKVCache` + Triton `paged_kv_write` |
| **Naive FIFO `mixed` (`0.8 QPS`)** | Short p95 TTFT **`26.6–26.9 s`** | Prefill only **`120 ms`** | **99.5% FIFO queue wait** (`0.335 req/s` achieved < `0.8 QPS` offered); SLO pass `12.5%`; goodput cost **`$39.50/1M`** |
| **Multilingual BPE Fertility** | 2 Hindi prompts → **`5,116`** real tokens | ~1,800 target | Indic scripts expand ~1.4x more BPE tokens than English, amplifying prefill stalls |

### Where Each Optimization Wins — and Where It Loses
- **Continuous batching** breaks `B=1` weight-read waste (lifting throughput 3x–8x and collapsing FIFO queue wait), **but** unchunked long prefills still freeze active decode users.
- **Chunked prefill (`budget=256`)** bounds max step latency and keeps active decode smooth under mixed load, **but hurts isolated `B=1` long-prompt TTFT** because weights are re-read across multiple prefill chunks (tested explicitly in [`tests/test_week3_engine.py`](tests/test_week3_engine.py)).
- **Why vLLM V1 still wins:** FlashInfer/FlashAttention paged kernels read non-contiguous blocks directly without a gather copy, bucketed CUDA Graphs eliminate remaining Python launch bubbles, and a ZeroMQ multiprocess EngineCore removes HTTP/tokenization GIL contention.

---

## One-Command Local Reproduction (0 GPU Credits)

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/).

```bash
./scripts/repro_local.sh
```

Launch the **Live Queue & KV-Cache Visualizer** locally:

```bash
uv run uvicorn prefill_lab.server_engine:create_engine_app --factory --port 8000
# Open http://127.0.0.1:8000/ — scrub FIFO / Continuous / Chunked traces or connect Live WS
```

---

## Turnkey Colab GPU Notebooks (Auto-Archive & `runtime.unassign()`)

| Notebook | Purpose | GPU |
|---|---|---|
| [`notebooks/01_week1_colab_baseline.ipynb`](notebooks/01_week1_colab_baseline.ipynb) | Isolated `torch.profiler` + `nsys` trace, greedy reference token IDs, 3x naive FIFO sweeps | L4 (~0.41 units) |
| [`notebooks/02_week4_paged_engine_l4.ipynb`](notebooks/02_week4_paged_engine_l4.ipynb) | Bit-for-bit greedy parity (`verify_parity.py`), matched `fifo` vs `continuous` vs `chunked` sweeps, solo-long tradeoff, real L4 visualizer traces | L4 (~0.6 units) |
| [`notebooks/03_week5_6_triton_and_vllm_v1.ipynb`](notebooks/03_week5_6_triton_and_vllm_v1.ipynb) | Triton `fused_rmsnorm` + `paged_kv_write` CUDA-Event micro-benchmark & matched head-to-head vs **vLLM V1** | L4 / A100 |

---

## Repository Map & Curriculum

```text
prefill-lab/
├── prefill_lab/
│   ├── roofline.py          # First-principles GPU roofline & KV-cache math (L4 -> B200)
│   ├── workload.py          # Deterministic multilingual trace generator + SHA-256 hash
│   ├── server_naive.py      # Week 1-2 FIFO baseline (mock + HF) with server queue-wait telemetry
│   ├── profile_trace.py     # Isolated CUDA-Event + torch.profiler + NVTX (nsys) profiler
│   ├── kv_cache.py          # PagedKVBlockManager (APC + LRU) + pre-allocated TensorPagedKVCache
│   ├── scheduler.py         # Iteration-level scheduler (FIFO / Continuous / Chunked + preemption)
│   ├── engine.py            # AsyncServingEngine + packed HFPagedModelRunner + UTF-8 streaming
│   ├── server_engine.py     # OpenAI SSE server + /metrics/trace + WS /ws/telemetry + Visualizer UI
│   ├── triton_kernels.py    # Fused Triton RMSNorm & Paged KV Write kernels + CUDA micro-bench
│   ├── verify_parity.py     # Greedy token-for-token parity verifier vs Week 2 HF reference
│   └── unit_economics.py    # Real $/1M goodput & self-host vs API break-even calculator
├── benchmarks/              # Hardened SSE benchmark harness & trace capture script
├── visualizer/              # Self-contained live & offline-replay Queue + KV-Cache Visualizer
├── lessons/                 # 6 first-principles systems lessons (what, why, how, tradeoffs)
├── notebooks/               # 3 turnkey Colab notebooks
├── results/                 # Pinned Week 2 L4 report, raw CSVs, summaries & profiler tables
├── tests/                   # 14+ deterministic CPU tests (fake-SSE preflight, KV, policies, math)
└── MILESTONES.md            # 8-week tracker + Colab compute unit ledger
```

### Lessons
1. [`01-prefill-vs-decode-and-metrics.md`](lessons/01-prefill-vs-decode-and-metrics.md) — Roofline physics, KV cache math, and honest serving metrics
2. [`02-profiling-and-first-gpu-baseline.md`](lessons/02-profiling-and-first-gpu-baseline.md) — Async CUDA execution, `torch.profiler` vs `nsys`, and 6 benchmark traps
3. [`03-continuous-batching-paged-kv-and-chunked-prefill.md`](lessons/03-continuous-batching-paged-kv-and-chunked-prefill.md) — Iteration-level scheduling, PagedAttention block tables, APC, and chunked prefill tradeoffs
4. [`04-parity-telemetry-and-l4-policy-showdown.md`](lessons/04-parity-telemetry-and-l4-policy-showdown.md) — Greedy parity verification, live telemetry, and solo-long losing regimes
5. [`05-triton-kernels-cuda-graphs-and-vllm-v1.md`](lessons/05-triton-kernels-cuda-graphs-and-vllm-v1.md) — Triton kernel fusion, bucketed CUDA Graphs, and explaining the gap to vLLM V1
6. [`06-unit-economics-and-2026-inference-frontier.md`](lessons/06-unit-economics-and-2026-inference-frontier.md) — Self-host vs API unit economics and the 2025–2026 distributed frontier (`llm-d`/GAIE, NIXL, Mooncake, NVFP4, FA4, MLA/FlashMLA, DeepEP, EAGLE-3/MTP, NSA)
