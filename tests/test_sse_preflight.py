"""CPU fake-SSE preflight tests (0 GPU credits).

Verifies every SSE edge case and failure mode BEFORE spending Colab GPU credits:
- Role-only initial delta & empty content deltas do not stop the TTFT clock.
- Delayed first generated content token sets TTFT accurately.
- Multiple tokens packed in one SSE chunk use server `usage.completion_tokens` for TPOT.
- Single-token output leaves `tpot_ms` as None (undefined below 2 tokens).
- Multi-byte UTF-8 Hindi/Tamil characters split across raw byte chunks decode cleanly.
- Premature disconnect before `[DONE]`, HTTP 429, timeout, and empty output all fail
  closed and stay in the `slo_pass_rate` denominator.
- `POST /metrics/reset` clears stale peak VRAM between runs.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from benchmarks.bench_serve import send_one_request, summarize
from prefill_lab.server_naive import MockPhysicsBackend, create_app
from prefill_lab.workload import WorkloadItem


def _make_item(req_id: str) -> WorkloadItem:
    return WorkloadItem(
        request_id=req_id,
        arrival_offset_s=0.0,
        prompt_class="short",
        language="hi",
        messages=[{"role": "user", "content": "test"}],
        approx_prompt_tokens=4,
        max_tokens=16,
    )


def _build_fake_sse_app() -> FastAPI:
    app = FastAPI()

    @app.post("/v1/chat/completions", response_model=None)
    async def completions(request: Request) -> StreamingResponse | JSONResponse:
        req_id = request.headers.get("X-Request-Id", "normal")

        if req_id == "http_429":
            return JSONResponse({"error": "rate_limited"}, status_code=429)

        if req_id == "timeout_case":
            async def slow_stream() -> AsyncIterator[bytes]:
                await asyncio.sleep(0.5)
                yield b"data: [DONE]\n\n"

            return StreamingResponse(slow_stream(), media_type="text/event-stream")

        if req_id == "empty_output":
            async def empty_stream() -> AsyncIterator[bytes]:
                yield b'data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}\n\n'
                yield b'data: {"choices":[{"index":0,"delta":{"content":""}}]}\n\n'
                yield b"data: [DONE]\n\n"

            return StreamingResponse(empty_stream(), media_type="text/event-stream")

        if req_id == "premature_eof":
            async def truncated_stream() -> AsyncIterator[bytes]:
                yield b'data: {"choices":[{"index":0,"delta":{"content":"partial"}}]}\n\n'
                # Disconnect without [DONE]

            return StreamingResponse(truncated_stream(), media_type="text/event-stream")

        if req_id == "one_token":
            async def one_tok_stream() -> AsyncIterator[bytes]:
                yield b'data: {"choices":[{"index":0,"delta":{"content":"ok"}}]}\n\n'
                yield b'data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":1}}\n\n'
                yield b"data: [DONE]\n\n"

            return StreamingResponse(one_tok_stream(), media_type="text/event-stream")

        # Default "rich_edge_cases": role-only -> empty delta -> 60ms delay -> 2-token chunk ->
        # split UTF-8 Hindi char ("नमस्ते") -> usage (completion_tokens=4) -> [DONE]
        async def rich_stream() -> AsyncIterator[bytes]:
            yield b'data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}\n\n'
            yield b'data: {"choices":[{"index":0,"delta":{"content":""}}]}\n\n'
            await asyncio.sleep(0.06)
            # Two tokens packed into a single SSE chunk
            yield b'data: {"choices":[{"index":0,"delta":{"content":"hello world"}}]}\n\n'
            await asyncio.sleep(0.03)
            # Split multi-byte UTF-8 Hindi character right in the middle of raw bytes
            hindi_line = (
                'data: '
                + json.dumps(
                    {"choices": [{"index": 0, "delta": {"content": " नमस्ते"}}]},
                    ensure_ascii=False,
                )
                + "\n\n"
            ).encode("utf-8")
            mid = hindi_line.index("नमस्ते".encode()) + 2  # splits inside first 3-byte Devanagari char
            yield hindi_line[:mid]
            yield hindi_line[mid:]
            yield (
                b'data: {"choices":[],"usage":{"prompt_tokens":11,"completion_tokens":4}}\n\n'
            )
            yield b"data: [DONE]\n\n"

        return StreamingResponse(rich_stream(), media_type="text/event-stream")

    return app


@pytest.mark.asyncio
async def test_fake_sse_parsing_and_tpot_math() -> None:
    app = _build_fake_sse_app()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        res = await send_one_request(
            client,
            "http://test",
            "fake",
            _make_item("rich_edge_cases"),
            sweep_start_s=time.perf_counter(),
            ttft_slo_ms=500.0,
            tpot_slo_ms=100.0,
            timeout_s=5.0,
        )
        assert res.error == ""
        assert res.saw_done is True
        # TTFT must wait for the 60ms delayed real content token, ignoring role-only & empty delta
        assert res.ttft_ms is not None and res.ttft_ms >= 55.0
        # Two content chunks arrived, but server reported 4 real tokens
        assert res.content_chunks == 2
        assert res.prompt_tokens == 11
        assert res.completion_tokens == 4
        # TPOT divides ~30ms span by (4 - 1) = 3 => ~10ms, whereas ICL is ~30ms
        assert res.tpot_ms is not None and res.mean_icl_ms is not None
        assert res.tpot_ms < res.mean_icl_ms

        # Single-token generation leaves TPOT undefined (None)
        res_one = await send_one_request(
            client,
            "http://test",
            "fake",
            _make_item("one_token"),
            sweep_start_s=time.perf_counter(),
            ttft_slo_ms=500.0,
            tpot_slo_ms=100.0,
            timeout_s=5.0,
        )
        assert res_one.error == ""
        assert res_one.completion_tokens == 1
        assert res_one.tpot_ms is None


@pytest.mark.asyncio
async def test_failures_fail_closed_and_stay_in_slo_denominator() -> None:
    app = _build_fake_sse_app()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        now = time.perf_counter()
        ok_res = await send_one_request(
            client, "http://test", "fake", _make_item("rich_edge_cases"),
            sweep_start_s=now, ttft_slo_ms=500.0, tpot_slo_ms=100.0, timeout_s=5.0,
        )
        eof_res = await send_one_request(
            client, "http://test", "fake", _make_item("premature_eof"),
            sweep_start_s=now, ttft_slo_ms=500.0, tpot_slo_ms=100.0, timeout_s=5.0,
        )
        r429 = await send_one_request(
            client, "http://test", "fake", _make_item("http_429"),
            sweep_start_s=now, ttft_slo_ms=500.0, tpot_slo_ms=100.0, timeout_s=5.0,
        )
        r_empty = await send_one_request(
            client, "http://test", "fake", _make_item("empty_output"),
            sweep_start_s=now, ttft_slo_ms=500.0, tpot_slo_ms=100.0, timeout_s=5.0,
        )
        r_timeout = await send_one_request(
            client, "http://test", "fake", _make_item("timeout_case"),
            sweep_start_s=now, ttft_slo_ms=500.0, tpot_slo_ms=100.0, timeout_s=0.05,
        )

    assert ok_res.met_slo is True
    assert eof_res.error == "premature_eof_before_done" and eof_res.met_slo is False
    assert r429.status_code == 429 and r429.met_slo is False
    assert r_empty.error == "empty_output" and r_empty.met_slo is False
    assert "Timeout" in r_timeout.error and r_timeout.met_slo is False

    # 1 good out of 5 offered => slo_pass_rate MUST be 0.2 (NOT 1.0!)
    summary = summarize(
        [ok_res, eof_res, r429, r_empty, r_timeout],
        wall_s=1.0,
        offered_qps=5.0,
        gpu_usd_per_hr=0.45,
        peak_vram_gb=None,
        peak_concurrency=5,
        meta={"test": True},
    )
    assert summary["succeeded"] == 1
    assert summary["failed"] == 4
    assert summary["overall"]["slo_pass_rate"] == pytest.approx(0.2)


@pytest.mark.asyncio
async def test_metrics_reset_clears_peak_vram_between_runs() -> None:
    backend = MockPhysicsBackend(prefill_ms_per_token=0.01, prefill_overhead_ms=1.0, decode_itl_ms=1.0)
    app = create_app(backend)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        # Simulate a large request bumping peak VRAM
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "mock",
                "messages": [{"role": "user", "content": "word " * 3000}],
                "max_tokens": 8,
                "stream": False,
            },
        )
        assert resp.status_code == 200
        snap_before = (await client.get("/metrics/snapshot")).json()
        assert snap_before["peak_vram_gb"] > 14.2

        # Reset must restore baseline VRAM peak and clear old records
        await client.post("/metrics/reset")
        snap_after = (await client.get("/metrics/snapshot")).json()
        assert snap_after["peak_vram_gb"] == 14.2
        assert snap_after["completed"] == 0
        assert snap_after["request_records"] == {}
