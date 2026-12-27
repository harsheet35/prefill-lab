# Week 2 Baseline Report: Naive PyTorch Serving on NVIDIA L4

- **Hardware:** NVIDIA L4 (22.03 GB VRAM), CUDA 13.0, PyTorch `2.14.1+cu130`, Transformers `5.24.1`
- **Model:** `Qwen/Qwen2.5-3B-Instruct`, `bfloat16`, `sdpa`, HuggingFace `DynamicCache`
- **Git commit:** `ccb8c4d` | **Colab cost:** `0.41 compute units` (`999.76 -> 999.35`, ~2.73 units/hr)
- **Raw artifacts:** [`week2_l4_profile/`](week2_l4_profile/) and [`week2_l4_baseline/`](week2_l4_baseline/) *(large `l4_isolated.nsys-rep` and `torch_profiler_long_trace.json` excluded from git)*

---

## 1. Isolated Single-Request Profile vs. Roofline (`B = 1`, warmed)

| Shape | Prompt Tokens | Prefill Wall (ms) | Roofline Floor (ms) | Prefill Gap | Decode ITL Wall (ms/tok) | Roofline ITL Floor (ms/tok) | ITL Gap | Peak VRAM (GB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Short** | 145 | 42.51 | 20.60 | **2.06x** | 42.18 | 20.62 | **2.05x** | 5.803 |
| **Long** | 1,458 | 190.40 | 79.65 | **2.39x** | 38.20 | 20.78 | **1.84x** | 6.224 |

### What `torch.profiler` revealed (Long prompt, 15 decode steps)
- **Prefill is GPU-bound:** `CPU total = 86.1 ms` vs `CUDA total = 187.1 ms` (CUTLASS / Ampere BF16 Tensor Core GEMMs dominate).
- **Decode is split between HBM-bound GEMV (`gemvx`, 62% of CUDA time) and heavy Python eager launch overhead:**
  - `prof_long:decode` spent **`1.145 s` on CPU** vs **`412.7 ms` on CUDA** (`27.5 ms/tok` GPU time, only `1.32x` above the `20.78 ms/tok` HBM floor).
  - `aten::mul` (5,264 calls): `20.67 µs` CPU avg vs `5.16 µs` CUDA avg (**4.0x CPU launch-bound**).
  - `aten::add` (3,488 calls): `21.31 µs` CPU avg vs `2.24 µs` CUDA avg (**9.5x CPU launch-bound**).
  - `aten::cat` (2,320 calls, HuggingFace `DynamicCache` KV concatenation): `21.59 µs` CPU avg vs `4.87 µs` CUDA avg, churning **`1.03 GB` of CUDA allocations** across just 16 tokens.

**Direct architectural motivation for Weeks 3–6:**
1. Pre-allocated **Paged KV block tables** eliminate `DynamicCache` `aten::cat` copies and memory churn.
2. **Continuous batching + chunked prefill** lifts decode batch size above `B = 1` where 99% of L4 compute currently sits idle.
3. **CUDA Graphs + Triton kernel fusion** eliminate eager Python kernel-launch bubbles during decode.

---

## 2. Naive FIFO Serving Sweeps (Offered QPS = `0.8`, `n = 16`, `seed = 42`, 3 repeats)

SLOs: `TTFT <= 1500 ms`, `TPOT <= 60 ms`. GPU reference rate: `$0.45 / hr`.

| Regime (3-run range) | Achieved (req/s) | Goodput (req/s) | Output (tok/s) | Overall TTFT p50 / p95 (ms) | Short TTFT p50 / p95 (ms) | Short Queue Wait p95 (ms) | Short Prefill p50 (ms) | TPOT p50 (ms) | SLO Pass | Peak VRAM (GB) | $/1M Good Out |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **short** | 0.402–0.406 | 0.025 | 25.3–25.5 | 14,872–15,004 / 22,883–23,294 | 14,872–15,004 / 22,883–23,294 | 22,793–23,200 | 84–86 | 38.2–38.5 | 6.2% | 5.774 | $76.88–77.66 |
| **long** | 0.247–0.249 | 0.015–0.016 | 23.8–23.9 | 19,203–19,483 / 41,143–41,287 | — | — | — | 38.8–39.1 | 6.2% | 6.047 | $83.83–84.19 |
| **mixed** | 0.333–0.335 | 0.042 | 24.7–24.9 | 20,187–20,429 / 26,495–26,860 | **24,141–24,498 / 26,554–26,862** | **26,447–26,758** | **120–121** | 38.0–38.7 | 12.5% (10% short) | 6.045 | $39.50–39.79 |

### Key Findings
1. **Repeatability is tight (<0.6% variance across repeats):** Peak VRAM is identical to 3 decimal places across every repeat (`5.774`, `6.047`, `6.045 GB`), confirming `/metrics/reset` and warmup eliminated cold-start and carryover contamination.
2. **99.5% of TTFT is FIFO queue wait, not prefill compute:** In `mixed`, short turns only need **`120 ms`** of actual prefill compute, yet experience **`26.6–26.9 s` p95 TTFT** (`26.5–26.8 s` queue wait) because naive FIFO throughput (`0.335 req/s`) falls below the `0.8 req/s` arrival rate. Adding 6 long prompts increases short-turn p50 TTFT by **+63%** (`14.9 s -> 24.2 s`).
3. **Goodput cost exposes why raw tok/s lies:** Raw cost is `~$5.02 / 1M tok`, while SLO-compliant goodput cost explodes to **`$39.50–$84.19 / 1M tok`** because 87.5–93.8% of requests breach the 1.5s TTFT budget.
4. **Multilingual BPE fertility matters in real serving:** Under Qwen2.5's tokenizer, 2 long Hindi (`hi`) requests produced **5,116 real prompt tokens** (~2,558 tokens/req) compared to ~1,800 target tokens, while a short Tamil (`ta`) turn tokenized to **158 tokens** vs ~86 tokens for Spanish (`es`).
