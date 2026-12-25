# Lesson 02: Async CUDA Execution, Profiling (`torch.profiler` vs. `nsys`), and Benchmark Traps

> **Goal:** Before optimizing anything, learn how to *actually* measure a GPU without fooling yourself, quantify the real gap between `roofline.py` and HuggingFace eager execution on a Colab L4, and collect clean baseline traces + greedy reference outputs for Weeks 3–4.

---

## 1. The #1 GPU Measurement Trap: Asynchronous CUDA Execution

When Python executes `y = model(input_ids)`:
- The **CPU (host)** does **not** wait for the GPU to finish math.
- The CPU pushes kernel launch commands into a **CUDA stream queue** and returns immediately (in microseconds).
- The **GPU (device)** executes those queued kernels asynchronously milliseconds later.

### Why naive `time.perf_counter()` lies
```python
t0 = time.perf_counter()
out = model(input_ids=input_ids, use_cache=True)  # enqueues kernels, returns immediately!
t1 = time.perf_counter()  # WRONG: measures CPU kernel-launch time, NOT GPU execution!
```

### How to measure GPU time honestly (and why CUDA Events beat naive sync)
1. **CUDA Events (`torch.cuda.Event(enable_timing=True)`):** Drop start/end markers *directly into the CUDA stream*, then call `torch.cuda.synchronize()` **once at the phase boundary** (after prefill or after the full decode loop) and read `start.elapsed_time(end)`.
2. **Why NOT call `torch.cuda.synchronize()` after every single token in a serving server?**
   Forcing a host-device barrier on every token drains the CUDA stream pipeline and stalls the CPU from queuing the next step's kernels. In `server_naive.py`, we never insert manual per-token syncs; in `profile_trace.py`, we sync **only** at the prefill/decode phase boundaries.
3. **Why did `model.generate()` still return real timestamps earlier?**
   Because sampling/EOS checks read a token ID tensor back to the CPU (`.item()`), which forces an implicit device-to-host sync each step. As soon as you isolate a raw forward pass without `.item()`, missing `torch.cuda.synchronize()` ruins your timer.

---

## 2. Why `roofline.py` Predicts Faster ITL Than Eager PyTorch (and How to Prove Why)

Look at what `roofline.py` models vs. what actually happens on an L4 with `Qwen2.5-3B-Instruct`:
- **Roofline floor (BF16, B=1 on L4):**
  - 3.09B params × 2 bytes ≈ **6.18 GB** weights
  - L4 HBM bandwidth = **300 GB/s**
  - Theoretical floor: $6.18 / 300 \approx \mathbf{20.6\text{ ms/tok}}$
- **Actual eager PyTorch ITL on L4:** often **30–50+ ms/tok** (a **1.5x–2.5x gap**!).

### Where do the missing milliseconds go?
Each decode step of a 36-layer Transformer launches **hundreds of tiny CUDA kernels** (RMSNorm, QKV proj, RoPE, KV cache concat/copy, SDPA attention, O proj, Gate/Up/Down MLP, residual adds). In eager PyTorch:
- Python spends **CPU time** dispatching each op, checking shapes, updating `DynamicCache`, and launching kernels.
- If a tiny kernel finishes on the GPU in 15 µs while Python takes 40 µs to launch the next one, **the GPU sits idle with white-space bubbles between kernels** ("CPU launch-bound", not HBM-bound!).

This is why modern serving engines rely on **three distinct fixes** (which we will build/measure in Weeks 3–6):
1. **CUDA Graphs (decode):** Record all ~300 decode kernels once and replay them with a **single CPU launch** — killing Python launch bubbles.
2. **Kernel fusion (Triton / FlashInfer):** Fuse RMSNorm + residual or RoPE + KV cache write into 1 kernel instead of 4, cutting both launch overhead and intermediate HBM reads/writes.
3. **Engine core in C++ / multiprocess loop (vLLM V1):** Keep HTTP, tokenization, and scheduling off the GPU dispatch thread.

---

## 3. `torch.profiler` vs. NVIDIA Nsight Systems (`nsys`): What Each Tool Reveals

Do not treat them as interchangeable:

| Tool | What It Shows Best | When to Use It |
|---|---|---|
| **`torch.profiler`** | Operator breakdown (`key_averages().table(sort_by="cuda_time_total")`), PyTorch op → CUDA kernel mapping, CUDA memory allocations | First stop on Colab: find which ops burn GPU time (GEMM vs. attention vs. `cat`/copy vs. elementwise) |
| **NVIDIA `nsys`** | Full system timeline: CPU threads, CUDA streams, **white-space GPU idle gaps**, H2D/D2H memory copies, NVTX phase labels (`prefill` vs. `decode`) | Diagnosing launch bubbles, synchronization stalls, and CPU-GPU pipeline stalls |

### Two strict profiling rules
1. **Never profile inside a benchmark sweep.** Instrumentation slows execution and skews TTFT/ITL. Keep `bench_serve.py` (clean latency) and `profile_trace.py` (profiling) completely separate.
2. **Profile ONE warmed, isolated request.** `nsys` records the entire process; concurrent requests interleave kernels and make the timeline unreadable.

---

## 4. Six Benchmark Methodology Traps We Just Fixed (Before Spending 1 Credit)

Why so many public LLM benchmarks are misleading — and what our hardened Week 1–2 harness enforces:

1. **SSE chunks ≠ tokens:** For Hindi/Tamil/Japanese UTF-8 text, `TextIteratorStreamer` can buffer multi-byte characters or emit multiple tokens in a single SSE chunk. Counting chunks as tokens invents fake ITL and fake tok/s.
   - *Fix:* Send `stream_options={"include_usage": True}`, use server-reported `completion_tokens`, compute true **TPOT = `(last_content_t - first_content_t) / (completion_tokens - 1)`** (undefined below 2 tokens), and label client chunk gaps honestly as **inter-chunk latency (ICL)**.
2. **Role-only chunks & empty deltas:** OpenAI-compatible servers often emit an initial `{"role": "assistant"}` chunk or empty `content: ""` before the first token is actually generated.
   - *Fix:* TTFT ends only on the **first non-empty generated content string**; premature EOF before `[DONE]` fails closed.
3. **Dropping failures from SLO pass rates:** Computing `slo_pass_rate = good / succeeded` hides HTTP 429s, OOMs, and timeouts.
   - *Fix:* Failures always remain in the denominator (`good / offered`).
4. **Conflating queue wait with prefill compute:** Client-side TTFT equals `schedule_lag + network + server_queue_wait + prefill_compute`. Comparing client TTFT directly against `roofline.py` under load compares apples to oranges.
   - *Fix:* `server_naive.py` records per-request `queue_wait_ms`, `prefill_ms`, and `queue_depth_at_enqueue`; `bench_serve.py` joins them onto every CSV row.
5. **Cold-start & stale VRAM contamination:** First 2–4 requests pay CUDA context init + cuBLAS heuristic tuning. And `torch.cuda.max_memory_allocated()` sticks at the lifetime high watermark across runs.
   - *Fix:* Warm both `short` and `long` shapes first, then call `POST /metrics/reset` before every measured sweep.
6. **Latin-biased token heuristics:** `chars / 3.2` under-counts Indic/CJK BPE tokens significantly.
   - *Fix:* Script-aware fallback in `workload.py` + real HF tokenizer counts logged in `usage.prompt_tokens` and `tokens_by_language` in every summary JSON.

---

## 5. Hands-On Checklist (Lesson 2 — Colab L4 First, ~15–20 Credits)

1. **Run the CPU preflight suite locally first (0 credits):**
   ```bash
   uv run pytest -q
   ```
   Verify all fake-SSE edge cases (role-only delta, split UTF-8, premature EOF, HTTP 429, timeout, empty output, 1-token undefined TPOT, reset peak VRAM) pass before booting a GPU.
2. **Open [`notebooks/01_week1_colab_baseline.ipynb`](../notebooks/01_week1_colab_baseline.ipynb) on a Colab L4 (do NOT use A100 yet):**
   - Run warmup + **3 repeated runs** each for `short`, `long`, and `mixed` workloads (`seed=42`).
   - Run `python -m prefill_lab.profile_trace --model Qwen/Qwen2.5-3B-Instruct --gpu l4`.
   - Save `results/week2_l4/` (CSVs, JSONs, `profile_summary.json`, `torch_profiler_table.txt`) and commit back to `harsheet35/prefill-lab`.
   - Let `runtime.unassign()` release the L4 immediately.
3. **Diagnose your real trace before touching Week 3 code:**
   - What is your actual `prefill_gap_ratio` and `itl_gap_ratio` vs. `roofline.py`?
   - Which top 3 CUDA operators dominate `torch_profiler_table.txt`?
   - How much did `short` p95 TTFT degrade in `mixed` vs. `short`, and what fraction of that TTFT was `server_queue_wait_p95_ms` vs. `server_prefill_p50_ms`?
