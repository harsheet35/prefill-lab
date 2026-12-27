# prefill-lab

A single-GPU LLM serving experiment built from first principles, paired with a live queue and KV-cache visualizer and reproducible head-to-head benchmarks against **vLLM V1**.

## Core Question

> **Can continuous batching, chunked prefill, and paged KV management keep short multilingual assistant turns responsive when long prompts enter the queue, and where does a custom single-GPU engine still lose to vLLM V1?**

## Why This Repo Exists

Most inference demos either wrap an API or run a one-off throughput script. This repository takes a different approach:

1. **Build the serving loop from scratch** so every latency millisecond and VRAM byte is accounted for.
2. **Drive a live browser visualizer from real engine telemetry events** (queue wait, prefill vs. decode steps, KV block allocation, prefix reuse, and evictions).
3. **Defend every optimization with matched benchmarks** holding hardware, model, precision, prompt/output lengths, and arrival traces constant, publishing repeated runs, raw CSVs, and workloads where an optimization hurts.

## Repository Layout

```text
prefill-lab/
├── prefill_lab/       # Serving engine, synthetic multilingual workloads, roofline math
├── benchmarks/        # Reproducible SSE streaming load generator & SLO evaluator
├── lessons/           # First-principles systems notes (what, why, how, tradeoffs)
├── notebooks/         # Turnkey Google Colab notebooks (auto-unassign on finish)
├── tests/             # Deterministic correctness & harness tests (0 GPU credits)
├── results/           # Pinned raw benchmark CSVs, JSON summaries, profiler traces
└── MILESTONES.md      # 8-week execution checklist + Colab credit ledger
```

## Quickstart (Local, 0 GPU Credits)

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Inspect the roofline model & KV-cache math across L4 / A100 / H100 / B200
uv run python -m prefill_lab.roofline --model qwen2.5-7b --gpu a100-80gb

# 2. Run the naive server locally using the physics-based mock backend
uv run uvicorn prefill_lab.server_naive:create_app --factory --port 8000

# 3. In another terminal, replay a deterministic mixed multilingual workload
uv run python benchmarks/bench_serve.py \
  --base-url http://127.0.0.1:8000 \
  --regime mixed \
  --num-requests 24 \
  --qps 3.0 \
  --seed 42

# 4. Run local correctness & head-of-line blocking tests
uv run pytest -q
```

## Benchmarking Principles

Every published result in `results/` follows these rules:

- **Fixed controls:** same GPU, model, precision, arrival trace (`--seed`), and token length distribution across engines.
- **No average-latency cherry-picking:** always report `p50`/`p95` TTFT, `p50`/`p95` inter-token latency (ITL), goodput (req/s meeting *both* TTFT and ITL SLOs), peak VRAM, failure rate, and $/1M tokens.
- **Show where it loses:** document at least one workload regime where each optimization degrades latency or throughput.
- **Zero private data:** all prompts and workloads are synthetic.

## Roadmap & Lessons

- Progress & Colab credit ledger: [`MILESTONES.md`](MILESTONES.md)
- Lesson 1: [`lessons/01-prefill-vs-decode-and-metrics.md`](lessons/01-prefill-vs-decode-and-metrics.md)
- Lesson 2: [`lessons/02-profiling-and-first-gpu-baseline.md`](lessons/02-profiling-and-first-gpu-baseline.md)
- Lesson 3: [`lessons/03-continuous-batching-paged-kv-and-chunked-prefill.md`](lessons/03-continuous-batching-paged-kv-and-chunked-prefill.md)
- Lesson 4: [`lessons/04-parity-telemetry-and-l4-policy-showdown.md`](lessons/04-parity-telemetry-and-l4-policy-showdown.md)
- Live Visualizer: [`visualizer/index.html`](visualizer/index.html) (`uv run uvicorn prefill_lab.server_engine:create_engine_app --factory --port 8000` -> `http://127.0.0.1:8000/`)
