# Lesson 05: Triton Kernel Fusion, CUDA Graphs, and Explaining the Gap to vLLM V1

> **Goal:** Attack the exact CPU-launch and memory-churn bottlenecks exposed by our Week 2 L4 profiler trace (`aten::mul` 4x launch-bound, `aten::add` 9.5x launch-bound, `aten::cat` 2,320 calls), understand how Triton and CUDA Graphs close that gap, and run a fair, matched benchmark against **vLLM V1** — explicitly explaining every remaining millisecond of difference.

---

## 1. Why Write a Triton Kernel Instead of Staying in Eager PyTorch (or Jumping Straight to Raw CUDA)?

Look at what eager PyTorch executes for a single `RMSNorm(x)` over shape `[N, 2048]`:
1. `x.pow(2)` → **Kernel #1** (reads `x` from HBM, writes `x^2` to HBM)
2. `.mean(-1)` → **Kernel #2** (reads `x^2` from HBM, writes `var` to HBM)
3. `(var + eps).rsqrt()` → **Kernel #3** (reads `var`, writes `inv_rms`)
4. `x * inv_rms * w` → **Kernel #4 & #5** (reads `x`, `inv_rms`, `w`, writes `y`)

In Week 2's L4 trace, each tiny elementwise kernel ran in **2–5 µs on GPU** while Python spent **21 µs on CPU** launching it — AND pushed intermediate tensors back and forth across HBM 4 times!

### How `_fused_rmsnorm_kernel` in [`prefill_lab/triton_kernels.py`](../prefill_lab/triton_kernels.py) fixes it
- **One program per token row** (`pid = tl.program_id(0)`).
- Loads the entire `hidden_size = 2048` row into **SRAM / registers once**, computes `mean_sq` and `rsqrt` inside fast on-chip SRAM, multiplies by `weight`, and writes `y` to HBM **once**.
- **Result:** 1 kernel launch instead of 5, and ~4x less HBM traffic!
- **Why Triton instead of raw CUDA C++?** Triton auto-generates coalesced memory access, shared-memory tiling, and warp reductions from 20 lines of Python while hitting ~80–95% of hand-tuned CUDA bandwidth. Reserve raw CUDA / CuTe-DSL for tensor-core GEMMs and FlashAttention-4.

### Our second kernel: `_paged_kv_write_kernel`
In Week 3's `TensorPagedKVCache.write_tokens()`, each scheduled sequence built Python lists `block_ids` and `slot_offsets`, allocated small `torch.tensor` index buffers on GPU, and executed indexed scatter per sequence × 36 layers. `_paged_kv_write_kernel` fuses writing an entire packed batch of `K` and `V` directly into `[num_blocks, num_kv_heads, block_size, head_dim]` in **one launch per layer** with bit-exact parity.

---

## 2. Why Triton Fusion Alone Still Leaves Latency on the Table → CUDA Graphs

Even after fusing RMSNorm and KV writes, a 36-layer Transformer still launches ~200–250 kernels per decode step. At `B = 1..8`, Python dispatch overhead still creates white-space gaps between kernels on the GPU timeline.

### How CUDA Graphs fix decode launch bubbles
1. **Capture once:** Run a dummy decode step of fixed shape `B` inside `torch.cuda.CUDAGraph()` — CUDA records the exact sequence of ~250 kernel launches and tensor addresses into a static device-side graph.
2. **Replay in 1 launch:** On real decode steps, overwrite the static input buffer and call `graph.replay()` — **1 CPU call (~5 µs)** fires all 250 GPU kernels back-to-back with zero gaps!

### Why NOT use one CUDA Graph for everything?
CUDA Graphs require **static tensor shapes and fixed memory addresses**:
- **Variable-length prefills** (145 tokens, 1,458 tokens, 2,558 tokens) change shapes every request → eager execution (prefill is already compute-bound anyway, as Week 2 proved: `CPU 86ms < CUDA 187ms`!).
- **Decode batches** have predictable small shapes → production engines (**vLLM V1**, **SGLang**) capture a ladder of bucketed CUDA Graphs (`B ∈ {1, 2, 4, 8, 16, 32, 64}`), padding a batch of 6 up to the `B=8` graph!

---

## 3. Why vLLM V1 Still Beats Our Custom Python Engine (Know Every Millisecond of the Gap)

Beating vLLM V1 from scratch in Python is NOT the goal — **measuring and explaining the exact gap** is what impresses ML systems interviewers:

| Layer | `prefill-lab` (Weeks 3–5) | **vLLM V1** | Impact on L4 / A100 |
|---|---|---|---|
| **Paged Attention Kernel** | Pure-PyTorch `gather_kv()` copies blocks into contiguous view before SDPA | **FlashInfer / FlashAttention PagedAttention** reads non-contiguous blocks *directly* inside attention SRAM (zero gather copy!) | Major win at high concurrency & long contexts |
| **Decode Dispatch** | Eager Python loop (+ Triton fused RMSNorm & KV write) | **Bucketed CUDA Graphs** + C++/ZMQ decoupled multiprocess core | Cuts B=1..8 decode ITL close to HBM roofline |
| **Linear Projections** | Standard BF16 `q_proj`, `k_proj`, `v_proj` (3 launches) + `gate_proj`, `up_proj` (2 launches) | **Fused QKV + Fused Gate-Up** single GEMM + optional **FP8** weights/KV | Cuts weight reads 2x (FP8) & fewer GEMM launches |
| **HTTP / Tokenization** | Same Python process as scheduler loop | Separate API server process talking to EngineCore over ZeroMQ | Eliminates GIL contention at high QPS |

---

## 4. Hands-On Verification (`03_week5_6_triton_and_vllm_v1.ipynb`)

Run [`notebooks/03_week5_6_triton_and_vllm_v1.ipynb`](../notebooks/03_week5_6_triton_and_vllm_v1.ipynb) on Colab L4 (or A100 for high-concurrency sweep):
1. Run `python -m prefill_lab.triton_kernels --bench` — verify **bit-exact** `paged_kv_write` and `<1e-2` BF16 `fused_rmsnorm` parity plus achieved GB/s vs. L4's 300 GB/s HBM peak.
2. Run **matched `mixed` sweeps** (`Qwen/Qwen2.5-3B-Instruct`, BF16, `seed=42`, `budget=256`, prefix caching ON) comparing `prefill-lab (hf-paged:chunked)` vs. `vLLM V1`.
3. Inspect the exact ratio on `output_tok_s`, `short p95 TTFT`, `p50/p95 TPOT`, `goodput`, and `$/1M good tokens`, and tie each factor back to the table above.
