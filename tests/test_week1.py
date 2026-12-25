"""Deterministic local tests (0 GPU credits) for Week 1-2 core mechanics."""

from __future__ import annotations

import httpx
import pytest

from benchmarks.bench_serve import run_benchmark
from prefill_lab.roofline import GPUS, MODELS, analyze
from prefill_lab.server_naive import MockPhysicsBackend, create_app
from prefill_lab.workload import generate_workload, workload_sha256


def test_roofline_decode_is_memory_bound_at_batch_1() -> None:
    report = analyze(
        MODELS["qwen2.5-7b"],
        GPUS["a100-80gb"],
        prompt_len=1024,
        decode_len=256,
        batch_size=1,
    )
    assert report.decode_regime == "memory-bw-bound"
    assert report.decode_arithmetic_intensity < report.gpu_ridge_point
    assert 50.0 < report.kv_kb_per_token < 60.0  # 2 * 28 * 4 * 128 * 2 / 1024 = 56 KB
    assert report.max_batch_vram > 100


def test_workload_is_reproducible_and_hashed() -> None:
    a = generate_workload(regime="mixed", num_requests=15, qps=2.0, seed=123)
    b = generate_workload(regime="mixed", num_requests=15, qps=2.0, seed=123)
    assert a == b
    assert workload_sha256(a) == workload_sha256(b)
    assert any(x.prompt_class == "short" for x in a)
    assert any(x.prompt_class == "long" for x in a)


@pytest.mark.asyncio
async def test_naive_server_head_of_line_blocking_and_queue_separation() -> None:
    """Proves long prompts spike short-turn p95 TTFT via server_queue_wait_ms, not prefill."""
    backend_short = MockPhysicsBackend(
        prefill_ms_per_token=0.10,
        prefill_overhead_ms=4.0,
        decode_itl_ms=2.0,
    )
    app_short = create_app(backend_short)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_short), base_url="http://test"
    ) as client:
        _, summary_short = await run_benchmark(
            base_url="http://test",
            model="mock-qwen2.5-7b",
            regime="short",
            num_requests=10,
            qps=6.0,
            seed=42,
            ttft_slo_ms=500.0,
            tpot_slo_ms=20.0,
            gpu_usd_per_hr=0.45,
            timeout_s=30.0,
            warmup_requests=2,
            client=client,
        )

    backend_mixed = MockPhysicsBackend(
        prefill_ms_per_token=0.10,
        prefill_overhead_ms=4.0,
        decode_itl_ms=2.0,
    )
    app_mixed = create_app(backend_mixed)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_mixed), base_url="http://test"
    ) as client:
        results_mixed, summary_mixed = await run_benchmark(
            base_url="http://test",
            model="mock-qwen2.5-7b",
            regime="mixed",
            num_requests=10,
            qps=6.0,
            seed=42,
            ttft_slo_ms=500.0,
            tpot_slo_ms=20.0,
            gpu_usd_per_hr=0.45,
            timeout_s=30.0,
            warmup_requests=2,
            client=client,
        )

    assert summary_short["failed"] == 0
    assert summary_mixed["failed"] == 0
    assert summary_mixed["meta"]["workload_sha256"]
    assert summary_mixed["tokens_by_language"]
    short_p95_clean = summary_short["by_class"]["short"]["ttft_p95_ms"]
    short_p95_mixed = summary_mixed["by_class"]["short"]["ttft_p95_ms"]
    assert short_p95_clean is not None and short_p95_mixed is not None
    assert short_p95_mixed > short_p95_clean
    # Server telemetry must join onto results and expose true prompt/completion token counts.
    assert all(r.server_queue_wait_ms is not None for r in results_mixed)
    assert all(r.server_prefill_ms is not None for r in results_mixed)
    assert all(r.prompt_tokens is not None and r.completion_tokens is not None for r in results_mixed)
