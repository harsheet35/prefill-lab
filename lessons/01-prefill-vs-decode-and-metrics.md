# Lesson 01: Prefill vs. Decode, Roofline Math, KV Cache, and Honest Serving Metrics

> **Goal:** Before touching vLLM, Triton, or PagedAttention, understand the two opposite hardware regimes inside every Transformer forward pass, why a naive FastAPI server collapses under mixed traffic, and which metrics actually prove an optimization worked.

---

## 1. What Happens Inside One LLM Request?

Autoregressive LLM generation splits into two physically different phases:

### Phase A: Prefill (Prompt Processing)
- You feed all $P$ prompt tokens into the model **at once** as a matrix of shape $[B \times P, d_{\text{model}}]$.
- Every linear layer performs a large **matrix-matrix multiplication (GEMM)**:
  $$[B \cdot P, d_{\text{in}}] \times [d_{\text{in}}, d_{\text{out}}]$$
- You read the model weights from GPU High Bandwidth Memory (HBM) **once**, and reuse those weights across all $B \cdot P$ tokens.
- **Result:** High arithmetic intensity (many FLOPs per byte loaded). Tensor Cores saturate quickly. **Prefill is compute-bound.**
- **Side effect:** Prefill populates the **KV cache** for all $P$ prompt tokens and produces the first output token.

### Phase B: Decode (Token-by-Token Generation)
- Now you generate output tokens one at a time ($T = 1$ new token per request per step), because token $t+1$ depends on token $t$.
- Every linear layer performs a skinny **vector-matrix / skinny-matrix multiplication (GEMV)** of shape $[B, d_{\text{in}}] \times [d_{\text{in}}, d_{\text{out}}]$.
- At batch size $B = 1$, you load **all model weights** (e.g., 14 GB for a 7B BF16 model) from HBM just to compute **one token**.
- **Result:** Arithmetic intensity is tiny (~1 FLOP/byte at $B=1$). Tensor Cores sit >95% idle waiting for HBM. **Decode is memory-bandwidth-bound.**

---

## 2. The Roofline Model (Why Batch Size Changes Everything)

Every GPU has two physical speed limits:
1. **Peak Compute** $C$ (FLOP/s, e.g., BF16 Tensor Core TFLOP/s)
2. **Peak HBM Bandwidth** $BW$ (Bytes/s)

The **ridge point** is the minimum arithmetic intensity (FLOPs per byte moved from HBM) required to saturate compute:

$$\text{Ridge Point} = \frac{C}{BW} \quad \left[\frac{\text{FLOPs}}{\text{Byte}}\right]$$

| GPU | BF16 Dense Tensor (TFLOP/s) | HBM Bandwidth (TB/s) | Ridge Point (FLOP/Byte) |
|---|---:|---:|---:|
| **L4** (24 GB) | 121 | 0.30 | ~403 |
| **A100-80GB SXM** | 312 | 2.04 | ~153 |
| **H100 SXM** | 989 | 3.35 | ~295 |
| **H200 SXM** | 989 | 4.80 | ~206 |
| **B200 SXM** | 2,250 | 8.00 | ~281 |

Now check a linear projection $Y = XW$ in BF16 (2 bytes/parameter) for $N$ tokens in the step ($N = B \cdot P$ in prefill, $N = B$ in decode):
- **FLOPs:** $\approx 2 \cdot N \cdot d_{\text{in}} \cdot d_{\text{out}}$
- **Bytes loaded (weights dominate when $N \ll d$):** $\approx 2 \cdot d_{\text{in}} \cdot d_{\text{out}}$ bytes
- **Arithmetic Intensity:**
  $$I \approx \frac{2 \cdot N \cdot d_{\text{in}} \cdot d_{\text{out}}}{2 \cdot d_{\text{in}} \cdot d_{\text{out}}} = N \text{ FLOPs/Byte}$$

Look at what that simple equation tells you immediately:
- **Decode at $B = 1$:** $I \approx 1$ FLOP/Byte, while an A100 needs **153** FLOP/Byte to saturate compute. You are utilizing **<1% of the GPU's compute**.
- **Decode theoretical floor at $B = 1$** for a 7B BF16 model (14 GB weights) on an A100 (2.04 TB/s):
  $$\text{ITL}_{\min} \approx \frac{14\text{ GB}}{2040\text{ GB/s}} \approx 6.9\text{ ms/token} \quad (\le 145\text{ tok/s})$$
  No software trick in BF16 can beat physics — only reading **fewer bytes** (FP8/FP4 quantization, MoE sparsity) or amortizing the same weight read across **more tokens per step** (batching, speculative decoding / MTP / EAGLE-3).
- **Why batching works in decode:** Increasing batch size $B$ from $1 \to 64$ loads the same 14 GB of weights once, multiplying aggregate throughput nearly linearly until either:
  1. $B$ reaches the ridge point (~153 on A100), **or**
  2. **KV cache reads** overtake weight reads and exhaust VRAM.

Run `uv run python -m prefill_lab.roofline --model qwen2.5-7b --gpu a100-80gb` to see these numbers live.

---

## 3. Why KV Cache Exists (and Why It Becomes the Second Wall)

Without a KV cache, generating token $t$ recomputes attention Keys and Values for all $t-1$ previous tokens, making a length-$S$ generation $O(S^2)$ in prefill-like work.

Caching $K$ and $V$ turns each decode step into $O(S)$ memory reads, at the cost of VRAM:

$$\text{KV bytes per request} = 2 \times L \times n_{kv} \times d_h \times S \times b$$

Where:
- $2$: Key and Value tensors
- $L$: number of Transformer layers
- $n_{kv}$: number of KV heads (smaller than query heads when using **GQA**!)
- $d_h$: head dimension
- $S$: sequence length (prompt + generated tokens)
- $b$: bytes per element (`2` for BF16/FP16, `1` for FP8)

### Why GQA and MLA exist ("Why not standard Multi-Head Attention?")
- **Standard MHA** (e.g., Llama-1 7B: $L=32, n_{kv}=32, d_h=128$) burns **512 KB per token** in BF16. At 8k context, one request eats **4 GB** of KV cache.
- **GQA** (e.g., Qwen2.5-7B: $L=28, n_{kv}=4, d_h=128$) burns **56 KB per token** (~9x smaller!).
- **MLA (Multi-head Latent Attention, DeepSeek-V2/V3/R1)** projects $K,V$ into a compressed low-rank latent vector and caches only the latent, shrinking KV cache another ~5–10x while keeping expressivity.

Even with GQA, KV cache grows dynamically per request and cannot be predicted upfront (you do not know when EOS will fire). Pre-allocating contiguous `max_seq_len` buffers wastes 60–80% of VRAM via internal fragmentation — which is why **PagedAttention** (Week 3) splits KV cache into fixed-size non-contiguous blocks like OS virtual memory.

---

## 4. Why Not Just Serve `model.generate()` Behind FastAPI?

That is literally what `prefill_lab/server_naive.py` does as our Week 1 baseline — so you can measure its exact failure modes:

1. **Head-of-line (HoL) blocking:** While one 4,000-token prompt runs prefill (or finishes a long generation), a 30-token short chat request sits frozen in the queue. Its **p95 TTFT explodes**.
2. **Static batching waste (even if you add naive batching):** If you batch 8 requests together in `model.generate()`, short requests that finish at token 20 sit idle holding GPU slots until the slowest request finishes at token 500.
3. **Zero prefix sharing:** Ten multilingual assistant turns sharing the same 1,500-token system prompt recompute those 1,500 tokens ten separate times.
4. **No memory admission control:** Unbounded KV growth causes sudden CUDA OOM crashes under load spikes instead of graceful queuing or preemption.

This sets up our repo's core research question:
> *Can continuous batching, chunked prefill, and paged KV management keep short multilingual assistant turns responsive when long prompts enter the queue?*

---

## 5. Why Average Latency Lies (Our Metric Contract)

Never evaluate an inference engine on "average latency" or single-request tok/s. Every benchmark in this repo reports:

| Metric | Definition | Why It Matters |
|---|---|---|
| **TTFT** (`p50`, `p95`) | Time from request sent → first non-empty token arrives | User-perceived responsiveness; dominated by queue wait + prefill |
| **ITL / TPOT** (`p50`, `p95`) | Time between consecutive output tokens | Streaming smoothness; dominated by decode HBM bandwidth + prefill stalls |
| **Goodput** (req/s) | Completed requests/sec meeting **both** TTFT ≤ SLO *and* p95 ITL ≤ SLO | Real serving capacity; high raw tok/s is useless if p95 TTFT breaks SLA |
| **Peak VRAM** (GB) | Max GPU memory allocated during sweep | Determines OOM ceiling and max concurrent KV blocks |
| **Failures / Timeouts** | Failed, errored, or cancelled requests | Exposes OOM crashes and dropped connections under pressure |
| **Cost per 1M tokens** | $\frac{\text{GPU \$/hr} \div 3600}{\text{good output tok/s}} \times 10^6$ | Connects systems engineering directly to unit economics |

**Why not just maximize throughput (tok/s)?**
You can always boost raw throughput by cranking batch size or delaying requests to pack huge batches — while destroying TTFT and ITL. Goodput under a latency budget forces honest tradeoffs.

---

## 6. Hands-On Exercises (Do Locally — 0 Colab Units)

1. **Roofline intuition:** Run the roofline calculator across `L4`, `A100-80GB`, `H100`, and `B200` for `qwen2.5-7b`:
   ```bash
   uv run python -m prefill_lab.roofline --model qwen2.5-7b --compare-gpus
   ```
   *Question to answer:* At batch size `B=16` and `S=4096` tokens, which takes more HBM bandwidth per decode step — reading model weights or reading the KV cache?

2. **Reproduce Head-of-Line Blocking locally:**
   Start the naive server in `mock` mode (physics-calibrated delays, 0 GPU needed):
   ```bash
   uv run uvicorn prefill_lab.server_naive:create_app --factory --port 8000
   ```
   Run the benchmark harness on `short` vs `mixed` workloads with the exact same QPS and seed:
   ```bash
   uv run python benchmarks/bench_serve.py --base-url http://127.0.0.1:8000 --regime short --num-requests 20 --qps 2.5 --seed 42
   uv run python benchmarks/bench_serve.py --base-url http://127.0.0.1:8000 --regime mixed --num-requests 20 --qps 2.5 --seed 42
   ```
   Compare `short-turn p95 TTFT` in the `short` regime vs the `mixed` regime. Notice how a handful of long prompts destroys short-turn responsiveness even before VRAM is full.

3. **Run on Colab L4 (next step):** Open `notebooks/01_week1_colab_baseline.ipynb`, run the same `short`, `long`, and `mixed` traces on real `Qwen2.5-3B-Instruct`, and inspect the real `nsys` / `torch.profiler` trace.
