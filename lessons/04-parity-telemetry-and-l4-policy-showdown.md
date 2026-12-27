# Lesson 04: Greedy Parity Verification, Live Engine Telemetry & the L4 Policy Showdown

> **Goal:** Pass the **Week 4 Go/No-Go Gate** — prove bit-for-bit greedy correctness against Week 2's HuggingFace reference, drive the browser Queue & KV-Cache Visualizer from real L4 telemetry events, and measure exact head-to-head numbers across `fifo`, `continuous`, and `chunked` prefill (including the solo-long case where chunked prefill loses).

---

## 1. Why Greedy Parity MUST Run Before Benchmarking

Fast wrong outputs are worthless. Writing a custom packed forward pass + paged KV block table + chunked causal attention mask introduces four subtle ways to silently corrupt model quality:
1. **Wrong RoPE `position_ids`:** Passing `[0..q_len-1]` instead of `[start_pos..start_pos+q_len-1]` for chunk 2 or decode steps scrambles positional embeddings.
2. **Top-left vs. bottom-right causal mask:** Using PyTorch `is_causal=True` when `start_pos > 0` and `q_len > 1` masks out almost the entire cached prefix.
3. **KV scatter/gather slot mismatch:** Writing to `block_table[p // block_size]` at wrong `p % block_size` overwrites neighbor tokens.
4. **Premature prefix-cache hit:** Reusing a block hash before its K,V tensors were computed reads uninitialized GPU memory (`torch.empty`).

[`prefill_lab/verify_parity.py`](../prefill_lab/verify_parity.py) tests **all four** simultaneously by comparing greedy token IDs from our custom `HFPagedModelRunner` (both unchunked AND `budget=128` chunked concurrent batching with prefix caching enabled) bit-for-bit against the exact `greedy_reference_token_ids` captured in Week 2's [`results/week2_l4_profile/profile_summary.json`](../results/week2_l4_profile/profile_summary.json).

---

## 2. How the Live Browser Visualizer Works (Zero Overhead, Offline Replayable)

Why not inspect serving behavior from static CSV averages alone? A single `p95` number hides *how* a 2,500-token prompt stalls active decodes or how shared system-prompt blocks light up across requests.

[`visualizer/index.html`](../visualizer/index.html) consumes `StepTelemetryFrame` snapshots emitted once per scheduler iteration (~1–2 µs Python dict append):
- **Live mode:** Connects to `WS /ws/telemetry` when `server_engine.py` runs locally (`uv run uvicorn prefill_lab.server_engine:create_engine_app --factory --port 8000` → open `http://127.0.0.1:8000/`).
- **Offline replay mode:** Loads real captured JSON traces (`visualizer/traces/{fifo,continuous,chunked}_trace.json`) so any reviewer on GitHub, LinkedIn, or X can scrub step-by-step through **real NVIDIA L4 telemetry** with **$0 GPU cost**.

What to inspect while scrubbing:
- **Physical KV block grid:** Watch `SHARED PREFIX (cyan)` blocks light up when multiple multilingual assistant requests reuse `SHARED_SYSTEM_PROMPT`, then turn `LRU CACHED (amber)` when requests finish.
- **Step Latency Timeline:** Watch `CONTINUOUS` throw tall red stall spikes (>150–300 ms) whenever a long prompt prefills, while `CHUNKED` caps every step in steady cyan mixed-batch bars!

---

## 3. Honest Tradeoff Check: Where Chunked Prefill Loses

Every systems optimization has a losing regime. In `02_week4_paged_engine_l4.ipynb`, after measuring `mixed` load (where `chunked` wins decisively on short-turn responsiveness and max decode stall), we run an **isolated solo long prompt (`B=1`, no prefix hit)**:
- `continuous` loads the 6.18 GB weights **once** for the whole 1,800-token prefill.
- `chunked` (`budget=256`) slices it into ~8 chunks, loading the 6.18 GB weights **8 times** → isolated long-prompt TTFT is measurably **slower**!

Documenting both the winning regime (`mixed` concurrent assistant traffic) and the losing regime (`B=1` idle long prompt) is the difference between a real systems benchmark and marketing hype.
