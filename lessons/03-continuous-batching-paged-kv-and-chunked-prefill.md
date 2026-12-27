# Lesson 03: Continuous Batching, Paged KV Cache, Prefix Caching, and Chunked Prefill

> **Goal:** Turn our Week 2 L4 profiler findings directly into code. Build a real iteration-level serving engine from scratch that fixes all three measured bottlenecks — FIFO queue collapse (`26.6 s` short-turn p95 TTFT), `DynamicCache` `aten::cat` memory churn (`2,320` calls / `1.03 GB`), and prefill-induced decode ITL stalls — and understand **exactly where each technique wins and where it hurts**.

---

## 1. Why Static Batching Fails → Continuous (Iteration-Level) Batching

In Week 2 on the L4, naive FIFO achieved only **`25 tok/s` (`0.335 req/s`)** against an offered load of `0.8 req/s`, causing a 26.6-second queue pileup.

### Why not just batch 8 requests together with `model.generate()` (Static Batching)?
1. **Padding waste:** A 100-token short turn and a 2,500-token Hindi prompt in the same static tensor force 2,400 wasted pad tokens on the short turn.
2. **Slowest-request barrier (straggler waste):** If Request A finishes at token 20 while Request B runs to token 200, Request A's GPU slot and KV memory sit dead for 180 iterations.

### How Continuous Batching (Orca) works
Instead of scheduling at the **request** level, schedule at every **single forward-pass iteration**:
- The instant Request A emits EOS, its KV blocks are freed and Request C joins the very next step.
- All active decode requests pack their 1 new token into a single `[1, N, hidden]` tensor so every linear projection (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `mlp`) reads the 6.18 GB of weights from HBM **once** across the whole batch instead of `N` times!

---

## 2. Why Continuous Batching Alone Still Breaks ITL → Chunked Prefill

Now suppose 8 short chat turns are smoothly decoding at `30 ms/tok`, and a **2,500-token Hindi prompt** enters the queue:

- Under plain **continuous batching** (`policy="continuous"`), the scheduler runs the entire 2,500-token prefill in a single step (~280–350 ms on L4).
- Every active decode user freezes for **~350 ms** waiting for that prefill step to finish → **decode p95 ITL/TPOT spikes 8–10x!**

### How Chunked Prefill (Sarathi-Serve / vLLM V1) fixes it
Give every single forward pass a strict **token budget** (`max_num_batched_tokens`, e.g., `256` tokens):
1. **Schedule all running decode requests first** (`1` token each — e.g., `8` tokens).
2. **Spend the remaining budget** (`256 - 8 = 248` tokens) on a **slice** of the waiting long prompt!
3. Run **both** the 8 decode tokens and the 248 prefill tokens **in the exact same packed forward pass**!

### Why this is subtle in implementation (two classic traps!)
1. **Chunked causal attention mask trap:** PyTorch's `scaled_dot_product_attention(..., is_causal=True)` aligns the causal diagonal to the **top-left** corner (`k <= q`). For chunk 2 of a prompt starting at `start_pos = 256` with `q_len = 248` and `kv_len = 504`, top-left alignment is WRONG — query `0` (absolute position `256`) must attend to keys `0..256`, NOT just key `0`! You must construct a **bottom-right-aligned** mask (`k_pos <= start_pos + q_offset`). See `_forward_packed()` in `prefill_lab/engine.py`.
2. **Where Chunked Prefill HURTS (the honest tradeoff!):**
   - If the server is idle with only **one** 2,500-token request (`B = 1`), splitting prefill into ten 256-token chunks reloads the 6.18 GB model weights **10 times instead of once**, making isolated long-prompt TTFT **slower** than unchunked prefill!
   - Chunked prefill trades slightly higher isolated long-prompt TTFT in exchange for protecting **active decode ITL** and **short-turn responsiveness** under mixed load.

---

## 3. Why `DynamicCache` Hurt Us → Paged KV Block Tables + Automatic Prefix Caching

Our Week 2 `torch.profiler` table showed HuggingFace `DynamicCache` calling `aten::cat` **2,320 times** and churning **1.03 GB** of CUDA allocations across just 16 tokens. Why? Because `DynamicCache` allocates a brand-new contiguous tensor and copies the entire growing history on every layer of every token!

### How `PagedKVBlockManager` + `TensorPagedKVCache` fixes it
Inspired by OS virtual memory (vLLM PagedAttention):
1. Pre-allocate **one fixed tensor pool** at startup:
   ```text
   [num_layers, 2 (K/V), num_blocks, num_kv_heads, block_size (16), head_dim]
   ```
   Zero `aten::cat` calls ever happen during serving.
2. Each sequence owns a small logical-to-physical **`block_table: list[int]`**. Logical token `pos` lives at:
   - `physical_block = block_table[pos // block_size]`
   - `slot_offset    = pos % block_size`
3. **Zero external fragmentation**, and internal fragmentation is bounded to at most `block_size - 1 = 15` tokens per active sequence.

### Automatic Prefix Caching (APC) & the Chunked-Prefill Race Condition
- Every **full** block (`16` tokens) gets a **prefix-chained hash**: `H(parent_hash || token_ids[0..15])`.
- When 10 multilingual assistant requests share `SHARED_SYSTEM_PROMPT`, blocks `0..K` hash identically → `ref_count += 1` → **prefill skips those tokens completely!**
- When a request finishes, cached full blocks drop to `ref_count == 0` and move into an **LRU eviction queue** (reused immediately if a similar prompt arrives, evicted oldest-first only when free blocks run out).
- **Critical correctness invariant (race condition we prevented):** Under chunked prefill, you must **NEVER** publish a block's prefix hash at allocation time before its K,V tensors are computed! `mark_tokens_computed()` publishes block hashes **only after** `execute_step()` writes those tokens into the KV pool.

---

## 4. Handling Memory Pressure & Cancellation (Why Not Just Crash with CUDA OOM?)

Because decode length is unknown upfront, running sequences can gradually exhaust `num_kv_blocks`:
- **Preemption (LIFO Recompute):** If a running decode sequence needs a fresh block and `available_blocks == 0`, our scheduler evicts the most recently admitted running request, frees its KV blocks, folds its generated tokens into its prompt prefix, and puts it at the front of `waiting`.
- **Why recompute instead of CPU swap for 3B–7B models?** Recomputing a 500-token prefill on L4/A100 takes ~30–60 ms, often comparable to or faster than PCIe Gen4 H2D/D2H KV swap — and requires zero extra host-RAM staging buffers.
- **Cancellation:** If an HTTP client disconnects mid-stream, `engine.cancel_request()` immediately drops the sequence and frees every block in `block_table` (zero leaked KV memory).

---

## 5. Hands-On Verification (Local, 0 Colab Credits)

Run the full Week 3 suite + head-to-head `fifo` vs `continuous` vs `chunked` comparison right now:

```bash
# 1. Run all unit + engine + policy comparison tests
uv run pytest -v

# 2. Compare FIFO vs Continuous vs Chunked on the exact same mixed workload (seed=42)
# Terminal 1 (swap PREFILL_LAB_POLICY between fifo, continuous, chunked):
PREFILL_LAB_POLICY=chunked MOCK_TIME_SCALE=0.25 \
  uv run uvicorn prefill_lab.server_engine:create_engine_app --factory --port 8000

# Terminal 2:
uv run python benchmarks/bench_serve.py --regime mixed --num-requests 20 --qps 4.0 --seed 42
```

**What to watch for before Lesson 4 (Live Visualizer + Real Colab L4 Parity & Sweep):**
1. Compare **Short TTFT p95** across `fifo` vs `continuous` vs `chunked`.
2. Compare **Decode p95 ICL/TPOT** across `continuous` vs `chunked` — watch how `continuous` spikes when long prompts run unchunked prefill, while `chunked` holds decode steady!
3. Check `cached_prefix_tokens` and `kv_stats.prefix_hits` in `/metrics/snapshot` — verify shared system-prompt blocks get reused across multilingual requests!
