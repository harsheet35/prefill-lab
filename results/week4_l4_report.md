# Week 4–5 Real GPU Report: Greedy Parity, L4 Policy Showdown & Triton Kernel Micro-Benchmarks

- **Primary Hardware:** NVIDIA L4 (22.03 GB VRAM), CUDA 13.0, PyTorch `2.14.1+cu130`, Transformers `5.24.1`
- **Model:** `Qwen/Qwen2.5-3B-Instruct`, `bfloat16`, `HFPagedModelRunner` (`TensorPagedKVCache`, `block_size=16`, `1,024` blocks, APC enabled)
- **Workload:** Synthetic multilingual `mixed` (`EN/HI/TA/Hinglish/ES`, `n=16`, `qps=0.8`, `seed=42`, warmed, 2 repeats per policy)
- **Visualizer Replay Traces (100% real L4 GPU telemetry):** [`visualizer/traces/`](../visualizer/traces/) (`fifo_trace.json`, `continuous_trace.json`, `chunked_trace.json`)

---

## 1. Gate 1: Greedy Parity vs. Week 2 HuggingFace Reference (`verify_parity.py`)

| Test Case | Cached Prefix Tokens | Exact Token Match | Notes |
|---|---:|---|---|
| `short-1` (unchunked paged KV) | `0` | **32 / 32 (100%)** | Bit-for-bit identical to Week 2 HF reference |
| `long-1` (unchunked paged KV + APC) | `64` | **32 / 32 (100%)** | Bit-for-bit identical *with 64-token prefix cache hit* |
| `short-chunk` (chunked `budget=128`, packed with `long-chunk`) | `0` | **31 / 32** (`first_diff=31`) | Classic BF16 1-ULP batch-invariance flip on final token #31 when packing short + long into one cuBLAS GEMM |

---

## 2. Gate 2: Matched NVIDIA L4 Policy Showdown (`mixed`, `qps=0.8`, `n=16`, `seed=42`)

| Policy (`hf-paged`) | GPU Steps | Output (tok/s) | Short TTFT p50 / p95 (ms) | Long TTFT p50 / p95 (ms) | TPOT p50 (ms) | Max Server ITL (ms) | Prefix Hits (blocks) | Peak VRAM (GB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`fifo`** (r1 / r2) | **1,216** | `17.9–18.1` | `38,701–39,527` / **`43,308–44,115`** | `13,989–14,521` / `32,984–33,867` | `54.9–55.1` | `68.1` | `1,212` | `6.34–6.56` |
| **`continuous`** (r1 / r2) | **205** *(5.9x fewer)* | **`42.4–43.2`** *(2.4x)* | `155.6–167.9` / **`270.6–278.2`** *(160x faster!)* | `110.1–273.7` / `198.5–440.6` | `212.2–219.7` | `326.9` | `1,212` | `6.34–6.56` |
| **`chunked`** (`budget=256`, r1 / r2) | **197** *(6.2x fewer)* | **`42.4–43.4`** *(2.4x)* | `277.9–299.7` / **`487.6–638.6`** *(89x faster)* | `212.8–683.8` / `258.8–1,412.9` | `203.5–204.0` | **`294.1`** *(lower spike)* | `1,211` | `6.34–6.36` |

### Three Honest Engineering Takeaways
1. **Continuous batching + APC collapses short-turn TTFT 160x (`43.3s -> 270.6ms`)** and cuts total forward passes **6.2x** (`1,216 -> 197` steps) at identical peak VRAM (`6.34 GB`).
2. **Why `tpot_p50` rose to `204–212 ms` under concurrency (the real bottleneck our custom engine still loses on):** Inside all 36 layers of `HFPagedModelRunner._forward_packed()`, attention loops per sequence in Python (`gather_kv()` + `repeat_interleave()` + `SDPA`). At `B ≈ 8–10` active requests, that fires `~360` sequential Python/gather dispatches per decode step! Replacing that Python gather loop with a fused **FlashInfer/FlashAttention PagedAttention** kernel + **bucketed CUDA Graphs** is the exact gap to **vLLM V1**.
3. **Where Chunked Prefill explicitly HURTS (Solo Long Prompt Tradeoff, `B = 1`, 2,558 Hindi tokens, 0 prefix hit):**

| Policy (solo `B=1`, 2,558 tok) | Queue Wait (ms) | Prefill Compute (ms) | Decode p95 ITL (ms) |
|---|---:|---:|---:|
| **`continuous` (unchunked)** | `0.05` | **`346.18`** | `58.40` |
| **`chunked` (`budget=256`)** | `0.05` | **`706.49`** *(2.04x slower!)* | `65.92` |

Splitting a solo 2,558-token prompt into 10 chunks reloads the 6.18 GB BF16 weights 10 times instead of once, doubling isolated prefill latency — proving why chunked prefill is a deliberate **concurrency tradeoff**, never a free lunch.

---

## 3. Custom Triton Kernel Micro-Benchmarks (`prefill_lab/triton_kernels.py`)

Measured with CUDA Events (200 iterations, 25 warmup, `hidden_size=2048`, `Qwen2.5-3B` KV geometry) on real Colab GPU (`HAS_TRITON=True`, Tesla T4 fallback during L4/A100 capacity pinch):

| Tokens | `fused_rmsnorm` PyTorch | `fused_rmsnorm` Triton | Speedup | Parity (`max_diff`) | `paged_kv_write` PyTorch | `paged_kv_write` Triton | Speedup | Parity |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **1** | `101.9–108.4 µs` | **`41.9–47.5 µs`** | **2.28–2.44x** | `0.00e+00` | `30.5–35.7 µs` | **`23.2–26.2 µs`** | **1.31–1.36x** | `bit_exact=True` |
| **16** | `112.8–152.2 µs` | **`46.7–65.2 µs`** | **2.33–2.42x** | `0.00e+00` | `31.0–32.4 µs` | **`26.0–26.1 µs`** | **1.19–1.24x** | `bit_exact=True` |
| **64** | `111.8–133.3 µs` | **`47.1–57.6 µs`** | **2.31–2.37x** | `0.00e+00` | `32.7–40.0 µs` | **`26.1–35.5 µs`** | **1.12–1.25x** | `bit_exact=True` |
| **256** | `100.8–118.9 µs` | **`44.0–44.7 µs`** | **2.29–2.66x** | `0.00e+00` | `29.6–31.4 µs` | **`23.7–25.1 µs`** | **1.25x** | `bit_exact=True` |
