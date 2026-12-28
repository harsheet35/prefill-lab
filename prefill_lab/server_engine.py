"""OpenAI-compatible FastAPI server for the Week 3 continuous/chunked/paged engine.

Speaks the exact same contract as `server_naive.py` (`/v1/chat/completions` with
SSE + `stream_options.include_usage`, `/metrics/env`, `/metrics/reset`,
`/metrics/snapshot`) so `benchmarks/bench_serve.py` compares `fifo`, `continuous`,
`chunked`, and `vLLM V1` under identical conditions.

Also exposes `/metrics/trace` and `WS /ws/telemetry` for the Week 4 live browser
Queue & KV-Cache Visualizer.
"""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, cast

from fastapi import FastAPI, Header, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from prefill_lab.engine import (
    AsyncServingEngine,
    BaseModelRunner,
    HFPagedModelRunner,
    MockBatchRunner,
)
from prefill_lab.scheduler import SchedulerConfig, SchedulingPolicy
from prefill_lab.server_naive import ChatCompletionRequest


def create_engine_app(
    engine: AsyncServingEngine | None = None,
) -> FastAPI:
    if engine is None:
        policy = cast(SchedulingPolicy, os.getenv("PREFILL_LAB_POLICY", "chunked").lower())
        backend_name = os.getenv("PREFILL_LAB_BACKEND", "mock").lower()
        model_id = os.getenv("PREFILL_LAB_MODEL", "Qwen/Qwen2.5-3B-Instruct")
        num_kv_blocks = int(os.getenv("PREFILL_LAB_KV_BLOCKS", "512"))
        block_size = int(os.getenv("PREFILL_LAB_BLOCK_SIZE", "16"))
        config = SchedulerConfig(
            policy=policy,
            max_num_seqs=int(os.getenv("PREFILL_LAB_MAX_SEQS", "16")),
            max_num_batched_tokens=int(os.getenv("PREFILL_LAB_MAX_BATCHED_TOKENS", "256")),
            block_size=block_size,
            num_kv_blocks=num_kv_blocks,
            enable_prefix_caching=os.getenv("PREFILL_LAB_PREFIX_CACHE", "1") != "0",
        )
        runner: BaseModelRunner
        if backend_name == "hf":
            runner = HFPagedModelRunner(
                model_id=model_id,
                num_kv_blocks=num_kv_blocks,
                block_size=block_size,
                dtype=os.getenv("PREFILL_LAB_DTYPE", "bfloat16"),
            )
            runner.capture_decode_graphs(config.max_num_seqs)
        else:
            runner = MockBatchRunner(
                model_id=model_id,
                time_scale=float(os.getenv("MOCK_TIME_SCALE", "1.0")),
            )
        engine = AsyncServingEngine(config=config, runner=runner)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        engine.start()
        try:
            yield
        finally:
            await engine.stop()

    app = FastAPI(title="prefill-lab paged engine", version="0.3.0", lifespan=lifespan)

    viz_dir = Path(__file__).resolve().parent.parent / "visualizer"
    if (viz_dir / "traces").is_dir():
        app.mount("/traces", StaticFiles(directory=str(viz_dir / "traces")), name="traces")

    @app.get("/")
    async def visualizer_home() -> Any:
        index_html = viz_dir / "index.html"
        if index_html.is_file():
            return FileResponse(index_html)
        return {"status": "ok", "docs": "/docs", "ws": "/ws/telemetry"}

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "backend": f"{engine.runner.name}:{engine.config.policy}",
            "model": engine.runner.model_id,
            "policy": engine.config.policy,
            "waiting": len(engine.scheduler.waiting),
            "running": len(engine.scheduler.running),
        }

    @app.get("/metrics/env")
    async def metrics_env() -> dict[str, Any]:
        return {
            **engine.runner.env_info(),
            "policy": engine.config.policy,
            "max_num_seqs": engine.config.max_num_seqs,
            "max_num_batched_tokens": engine.config.max_num_batched_tokens,
            "block_size": engine.config.block_size,
            "num_kv_blocks": engine.config.num_kv_blocks,
            "enable_prefix_caching": engine.config.enable_prefix_caching,
        }

    @app.post("/metrics/reset")
    async def metrics_reset() -> dict[str, Any]:
        engine.reset_metrics()
        return {"status": "reset", "peak_vram_gb": engine.runner.peak_vram_gb()}

    @app.get("/metrics/snapshot")
    async def metrics_snapshot() -> dict[str, Any]:
        return engine.snapshot()

    @app.get("/metrics/trace")
    async def metrics_trace() -> dict[str, Any]:
        return {
            "policy": engine.config.policy,
            "block_size": engine.config.block_size,
            "num_kv_blocks": engine.config.num_kv_blocks,
            "frames": engine.trace_frames(),
        }

    @app.websocket("/ws/telemetry")
    async def ws_telemetry(ws: WebSocket) -> None:
        await ws.accept()
        q = engine.subscribe_telemetry()
        try:
            while True:
                frame = await q.get()
                await ws.send_json(frame)
        except WebSocketDisconnect:
            pass
        finally:
            engine.unsubscribe_telemetry(q)

    @app.post("/v1/chat/completions")
    async def chat_completions(
        req: ChatCompletionRequest,
        x_request_id: str | None = Header(default=None),
    ) -> Any:
        request_id = x_request_id or f"chatcmpl-{uuid.uuid4().hex[:10]}"
        messages = [{"role": m.role, "content": m.content} for m in req.messages]
        include_usage = bool(req.stream_options and req.stream_options.include_usage)

        seq, token_queue = engine.submit_request(
            request_id=request_id,
            messages=messages,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
        )

        if not req.stream:
            texts: list[str] = []
            try:
                while True:
                    item = await token_queue.get()
                    if item is None:
                        break
                    _tok_id, text = item
                    texts.append(text)
            except asyncio.CancelledError:
                engine.cancel_request(request_id)
                raise

            comp_toks = len(seq.generated_token_ids)
            return JSONResponse(
                {
                    "id": request_id,
                    "object": "chat.completion",
                    "model": req.model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "".join(texts)},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": seq.prompt_len,
                        "completion_tokens": comp_toks,
                        "total_tokens": seq.prompt_len + comp_toks,
                    },
                }
            )

        async def event_stream() -> AsyncIterator[str]:
            try:
                while True:
                    item = await token_queue.get()
                    if item is None:
                        break
                    _tok_id, text = item
                    if not text:
                        continue
                    payload = {
                        "id": request_id,
                        "object": "chat.completion.chunk",
                        "model": req.model,
                        "choices": [
                            {"index": 0, "delta": {"content": text}, "finish_reason": None}
                        ],
                    }
                    yield f"data: {json.dumps(payload)}\n\n"

                done_payload = {
                    "id": request_id,
                    "object": "chat.completion.chunk",
                    "model": req.model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(done_payload)}\n\n"

                if include_usage:
                    comp_toks = len(seq.generated_token_ids)
                    usage_payload = {
                        "id": request_id,
                        "object": "chat.completion.chunk",
                        "model": req.model,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": seq.prompt_len,
                            "completion_tokens": comp_toks,
                            "total_tokens": seq.prompt_len + comp_toks,
                        },
                    }
                    yield f"data: {json.dumps(usage_payload)}\n\n"

                yield "data: [DONE]\n\n"
            except asyncio.CancelledError:
                engine.cancel_request(request_id)
                raise

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    return app
