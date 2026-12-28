# prefill-lab

A single-GPU LLM serving engine built from first principles, paired with a [**live browser Queue & KV-Cache Visualizer**](https://harsheet35.github.io/prefill-lab/), custom **Triton PagedAttention & CUDA Graph replay**, and matched benchmarks against **vLLM V1** on an NVIDIA L4.

- **Live interactive visualizer (100% real L4 traces, $0 GPU needed):** https://harsheet35.github.io/prefill-lab/
- **Headline result (Qwen2.5-3B BF16, NVIDIA L4):** Batch-16 decode latency dropped **`279.93 ms → 40.79 ms`** (batched Triton PagedAttention) **`→ 28.88 ms`** (CUDA Graph replay) — closing **94.0%** of the gap to **vLLM V1 (`28.11 ms`)** while hitting **72/72** SLO passes at 2 req/s.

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

### Real Hardware Results Captured on NVIDIA L4 (`Qwen/Qwen2.5-3B-Instruct`, BF16)
Full reports & raw CSVs: [`results/week2_l4_report.md`](results/week2_l4_report.md) and [`results/week4_l4_report.md`](results/week4_l4_report.md) (visualizer replays **100% real L4 telemetry** from `visualizer/traces/`).

| Experiment (`Qwen2.5-3B`, L4, `mixed` `0.8 QPS`, `seed=42`) | Short TTFT p95 | Output (tok/s) | GPU Steps | Key Finding |
|---|---:|---:|---:|---|
| **Week 2 HF Naive FIFO (`DynamicCache`)** | `26,554–26,862 ms` | `24.7–24.9` | — | **99.5% queue wait**; `torch.profiler` showed `1.145s` CPU vs `412.7ms` CUDA & `2,320` `aten::cat` calls (`1.03 GB`) |
| **Week 4 `hf-paged:fifo`** | `43,308–44,115 ms` | `17.9–18.1` | `1,216` | Zero `aten::cat`; `1,212` prefix hits; `B=1` still collapses queue |
| **Week 4 `hf-paged:continuous`** | **`270.6–278.2 ms`** *(160x ↓)* | **`42.4–43.2`** *(2.4x ↑)* | **`205`** *(5.9x ↓)* | Crushes short TTFT; max decode ITL spikes to `326.9 ms` during long prefills |
| **Week 4 `hf-paged:chunked` (`budget=256`)** | **`487.6–638.6 ms`** *(89x ↓)* | **`42.4–43.4`** *(2.4x ↑)* | **`197`** *(6.2x ↓)* | Lowers max ITL spike (`294.1 ms`); **hurts solo `B=1` 2,558-tok Hindi prefill 2.04x** (`346ms → 706ms`) |
| **Week 5 Custom Triton Kernels** | — | — | — | `fused_rmsnorm` **`2.28–2.66x`** faster (`max_diff=0.0`); `paged_kv_write` **`1.19–1.36x`** faster (`bit_exact=True`) |

### CUDA Graph replay on L4

At batch 16, a decode step took **40.94 ms** with eager Triton, **28.88 ms** with CUDA Graphs and **28.11 ms** with vLLM V1. Replay matched eager Triton exactly on 1,320 controlled logit comparisons. Under HTTP load it closed **36%** of the throughput gap at 2 requests/s and **18%** at 8 requests/s. Mixed prefill and decode steps still run eagerly.

[Profiles, latency targets and serving traces](results/graphs_l4_report.md)

### Earlier batched decode vs vLLM V1 on L4

At **2 requests/s**, batched Triton decode raised Prefill Lab throughput from **47.67 to 119.55 output tokens/s**. vLLM reached **131.26**. The optimized engine met both latency targets on 71/72 requests. vLLM passed 72/72.

At batch 16, decode step time fell from 279.93 to 40.79 ms. The Triton kernel changes BF16 reduction order. It matched 764 of 768 greedy choices on mixed prompts with identical histories. The PyTorch alternative matched every checked logit but missed the decode latency target.

[Decode profiles, controlled comparisons and numerical checks](results/decode_l4_report.md) · [Earlier baseline](results/week6_l4_report.md)

### Earlier correctness and workload checks

- **Greedy parity (`verify_parity.py` on L4):** **32/32 exact match** on unchunked short & long (with 64-token prefix cache hit) and **31/32** when concurrently chunk-packed (classic BF16 1-ULP cuBLAS reduction flip at token #31).
- **Multilingual BPE fertility:** 2 Hindi prompts expanded to **`5,116`** real tokens (~1.4x target), directly amplifying prefill stalls on Indic traffic.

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
| [`notebooks/03_week5_6_triton_and_vllm_v1.ipynb`](notebooks/03_week5_6_triton_and_vllm_v1.ipynb) | Triton `fused_rmsnorm` + `paged_kv_write` CUDA-Event micro-benchmark & matched head-to-head vs **vLLM V1** | L4 |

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
