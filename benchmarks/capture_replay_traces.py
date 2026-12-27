"""Capture compact FIFO / Continuous / Chunked replay traces for visualizer/traces/.

Works locally in mock mode (0 GPU credits) OR against a running GPU server URL.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

import httpx

from benchmarks.bench_serve import run_benchmark
from prefill_lab.engine import AsyncServingEngine, MockBatchRunner
from prefill_lab.scheduler import SchedulerConfig
from prefill_lab.server_engine import create_engine_app


async def capture_local_mock_traces(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    compare_rows: list[dict[str, Any]] = []

    for policy in ("fifo", "continuous", "chunked"):
        cfg = SchedulerConfig(
            policy=policy,  # type: ignore[arg-type]
            max_num_seqs=16,
            max_num_batched_tokens=256,
            block_size=16,
            num_kv_blocks=256,
            enable_prefix_caching=True,
        )
        runner = MockBatchRunner(
            base_weight_read_ms=28.0,
            prefill_ms_per_tok=0.14,
            kv_read_ms_per_tok=0.0005,
            time_scale=0.06,
        )
        engine = AsyncServingEngine(config=cfg, runner=runner)
        engine.start()
        app = create_engine_app(engine)
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                _, summary = await run_benchmark(
                    base_url="http://test",
                    model="mock-qwen2.5-3b",
                    regime="mixed",
                    num_requests=14,
                    qps=12.0,
                    seed=42,
                    ttft_slo_ms=250.0,
                    tpot_slo_ms=15.0,
                    gpu_usd_per_hr=0.45,
                    timeout_s=30.0,
                    warmup_requests=0,
                    client=client,
                )
                trace = (await client.get("/metrics/trace")).json()
                snap = (await client.get("/metrics/snapshot")).json()
        finally:
            await engine.stop()

        # Scale displayed step_ms back to unscaled L4 milliseconds for intuitive mock replay.
        for f in trace["frames"]:
            f["step_ms"] = round(f["step_ms"] / 0.06, 2)

        (out_dir / f"{policy}_trace.json").write_text(
            json.dumps(trace, separators=(",", ":")) + "\n", encoding="utf-8"
        )
        max_step = max((f["step_ms"] for f in trace["frames"]), default=0.0)
        compare_rows.append(
            {
                "policy": policy,
                "hardware": "L4-calibrated mock",
                "short_ttft_p95_ms": round((summary["by_class"]["short"]["ttft_p95_ms"] or 0) / 0.06, 1),
                "max_step_ms": round(max_step, 1),
                "output_tok_s": round(summary["output_tok_s"] * 0.06, 1),
                "prefix_hits": snap["kv_stats"]["prefix_hits"],
            }
        )

    (out_dir / "compare_summary.json").write_text(
        json.dumps(compare_rows, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote 3 replay traces + compare_summary.json to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate visualizer replay traces.")
    parser.add_argument("--out-dir", type=Path, default=Path("visualizer/traces"))
    args = parser.parse_args()
    asyncio.run(capture_local_mock_traces(args.out_dir))


if __name__ == "__main__":
    main()
