#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

echo "=== 1. Lint & Full Local Test Suite (0 GPU credits) ==="
uv run ruff check .
uv run pytest -v

echo ""
echo "=== 2. Roofline Model (Qwen2.5-7B across L4 -> B200) ==="
uv run python -m prefill_lab.roofline --model qwen2.5-7b --compare-gpus

echo ""
echo "=== 3. Unit Economics (FP8 weights + FP8 KV, 55% eff, 45% duty cycle) ==="
uv run python -m prefill_lab.unit_economics --model qwen2.5-7b --batch-size 32 --weight-bytes 1 --kv-bytes 1

echo ""
echo "=== 4. Regenerate Visualizer Replay Traces (FIFO vs Continuous vs Chunked) ==="
uv run python -m benchmarks.capture_replay_traces
cat visualizer/traces/compare_summary.json

echo ""
echo "Done! Launch live visualizer with:"
echo "  uv run uvicorn prefill_lab.server_engine:create_engine_app --factory --port 8000"
echo "  -> open http://127.0.0.1:8000/"
