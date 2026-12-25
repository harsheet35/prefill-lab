"""Week 1 naive OpenAI-compatible streaming server baseline.

Intentionally executes ONE request at a time behind a FIFO lock (no continuous
batching, no chunked prefill, no prefix caching). This makes head-of-line
blocking directly observable and measurable before we optimize in Weeks 3-4.

Backends:
- mock: physics-calibrated prefill + decode latency simulator (runs locally, 0 GPU)
- hf:   real HuggingFace Transformers AutoModelForCausalLM + TextIteratorStreamer (Colab GPU)
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass
from typing import Any, Literal

from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "qwen2.5-3b-instruct"
    messages: list[ChatMessage]
    max_tokens: int = Field(default=64, ge=1, le=2048)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    stream: bool = True


@dataclass
class TelemetryEvent:
    ts_s: float
    request_id: str
    event: Literal["enqueued", "prefill_start", "prefill_end", "decode_done", "cancelled"]
    prompt_tokens: int = 0
    output_tokens: int = 0
    queue_depth: int = 0


class BaseBackend:
    name: str = "base"
    model_id: str = "unknown"

    def estimate_prompt_tokens(self, messages: list[ChatMessage]) -> int:
        text = "\n".join(m.content for m in messages)
        return max(1, int(len(text) / 3.2))

    async def stream_tokens(
        self,
        request_id: str,
        req: ChatCompletionRequest,
    ) -> AsyncIterator[tuple[str, bool]]:
        """Yield (token_text, is_first_token)."""
        raise NotImplementedError
        yield ("", True)  # pragma: no cover

    def peak_vram_gb(self) -> float:
        return 0.0


class MockPhysicsBackend(BaseBackend):
    """Simulates compute-bound prefill + memory-bandwidth-bound decode on a single GPU.

    Default timings approximate a ~7B BF16 model on an L4-class GPU scaled down
    slightly so local benchmark sweeps finish in seconds while preserving the
    exact prefill-vs-decode ratio that triggers head-of-line blocking.
    """

    name = "mock"

    def __init__(
        self,
        *,
        model_id: str = "mock-qwen2.5-7b",
        prefill_ms_per_token: float = 0.28,
        prefill_overhead_ms: float = 12.0,
        decode_itl_ms: float = 10.0,
    ) -> None:
        self.model_id = model_id
        self.prefill_ms_per_token = prefill_ms_per_token
        self.prefill_overhead_ms = prefill_overhead_ms
        self.decode_itl_ms = decode_itl_ms
        self._peak_vram_gb = 14.2

    async def stream_tokens(
        self,
        request_id: str,
        req: ChatCompletionRequest,
    ) -> AsyncIterator[tuple[str, bool]]:
        prompt_tokens = self.estimate_prompt_tokens(req.messages)
        prefill_s = (self.prefill_overhead_ms + prompt_tokens * self.prefill_ms_per_token) / 1000.0
        await asyncio.sleep(prefill_s)

        # Track approximate synthetic KV growth (56 KB/tok for Qwen2.5-7B BF16)
        est_vram = 14.2 + ((prompt_tokens + req.max_tokens) * 56.0) / (1024.0**2)
        self._peak_vram_gb = max(self._peak_vram_gb, est_vram)

        words = [
            "Concise", "answer", "for", request_id, "showing", "streaming",
            "token", "generation", "under", "single-request", "FIFO", "serving.",
        ]
        for idx in range(req.max_tokens):
            if idx > 0:
                await asyncio.sleep(self.decode_itl_ms / 1000.0)
            tok = (" " if idx > 0 else "") + words[idx % len(words)]
            yield (tok, idx == 0)

    def peak_vram_gb(self) -> float:
        return round(self._peak_vram_gb, 3)


class HuggingFaceBackend(BaseBackend):
    """Real single-GPU PyTorch/Transformers baseline (install with `.[gpu]`)."""

    name = "hf"

    def __init__(self, model_id: str, dtype: str = "bfloat16") -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self._torch = torch
        torch_dtype = getattr(torch, dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch_dtype,
            device_map="auto",
        )
        self.model.eval()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def estimate_prompt_tokens(self, messages: list[ChatMessage]) -> int:
        prompt = self._format_prompt(messages)
        return len(self.tokenizer.encode(prompt))

    def _format_prompt(self, messages: list[ChatMessage]) -> str:
        payload = [{"role": m.role, "content": m.content} for m in messages]
        if hasattr(self.tokenizer, "apply_chat_template"):
            return self.tokenizer.apply_chat_template(
                payload,
                tokenize=False,
                add_generation_prompt=True,
            )
        return "\n".join(f"{m.role}: {m.content}" for m in messages) + "\nassistant:"

    async def stream_tokens(
        self,
        request_id: str,
        req: ChatCompletionRequest,
    ) -> AsyncIterator[tuple[str, bool]]:
        from transformers import TextIteratorStreamer

        prompt = self._format_prompt(req.messages)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )
        gen_kwargs: dict[str, Any] = {
            **inputs,
            "max_new_tokens": req.max_tokens,
            "streamer": streamer,
            "do_sample": req.temperature > 0.0,
        }
        if req.temperature > 0.0:
            gen_kwargs["temperature"] = req.temperature

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[str | None] = asyncio.Queue()

        def _run_generate() -> None:
            with self._torch.inference_mode():
                self.model.generate(**gen_kwargs)

        def _drain_streamer() -> None:
            for chunk in streamer:
                if chunk:
                    loop.call_soon_threadsafe(queue.put_nowait, chunk)
            loop.call_soon_threadsafe(queue.put_nowait, None)

        gen_thread = threading.Thread(target=_run_generate, daemon=True)
        drain_thread = threading.Thread(target=_drain_streamer, daemon=True)
        gen_thread.start()
        drain_thread.start()

        first = True
        while True:
            chunk = await queue.get()
            if chunk is None:
                break
            yield (chunk, first)
            first = False

        gen_thread.join(timeout=5.0)
        drain_thread.join(timeout=5.0)

    def peak_vram_gb(self) -> float:
        if self._torch.cuda.is_available():
            return round(self._torch.cuda.max_memory_allocated() / (1024**3), 3)
        return 0.0


def create_app(backend: BaseBackend | None = None) -> FastAPI:
    """Create FastAPI app with a single-request FIFO GPU lock (naive baseline)."""
    if backend is None:
        backend_name = os.getenv("PREFILL_LAB_BACKEND", "mock").lower()
        model_id = os.getenv("PREFILL_LAB_MODEL", "Qwen/Qwen2.5-3B-Instruct")
        if backend_name == "hf":
            backend = HuggingFaceBackend(model_id=model_id)
        else:
            backend = MockPhysicsBackend(
                model_id=model_id,
                prefill_ms_per_token=float(os.getenv("MOCK_PREFILL_MS_PER_TOK", "0.28")),
                decode_itl_ms=float(os.getenv("MOCK_DECODE_ITL_MS", "10.0")),
            )

    app = FastAPI(title="prefill-lab naive baseline", version="0.1.0")
    gpu_lock = asyncio.Lock()
    state: dict[str, Any] = {
        "queue_depth": 0,
        "active_request": None,
        "completed": 0,
        "cancelled": 0,
        "events": deque(maxlen=500),
    }

    def record(
        request_id: str,
        event: Literal["enqueued", "prefill_start", "prefill_end", "decode_done", "cancelled"],
        prompt_tokens: int = 0,
        output_tokens: int = 0,
    ) -> None:
        state["events"].append(
            asdict(
                TelemetryEvent(
                    ts_s=round(time.perf_counter(), 6),
                    request_id=request_id,
                    event=event,
                    prompt_tokens=prompt_tokens,
                    output_tokens=output_tokens,
                    queue_depth=state["queue_depth"],
                )
            )
        )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "backend": backend.name,
            "model": backend.model_id,
            "queue_depth": state["queue_depth"],
            "active_request": state["active_request"],
        }

    @app.get("/metrics/snapshot")
    async def metrics_snapshot() -> dict[str, Any]:
        return {
            "backend": backend.name,
            "model": backend.model_id,
            "queue_depth": state["queue_depth"],
            "active_request": state["active_request"],
            "completed": state["completed"],
            "cancelled": state["cancelled"],
            "peak_vram_gb": backend.peak_vram_gb(),
            "recent_events": list(state["events"])[-50:],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest) -> Any:
        request_id = f"chatcmpl-{uuid.uuid4().hex[:10]}"
        prompt_tokens = backend.estimate_prompt_tokens(req.messages)

        if not req.stream:
            state["queue_depth"] += 1
            record(request_id, "enqueued", prompt_tokens=prompt_tokens)
            chunks: list[str] = []
            try:
                async with gpu_lock:
                    state["queue_depth"] -= 1
                    state["active_request"] = request_id
                    record(request_id, "prefill_start", prompt_tokens=prompt_tokens)
                    async for tok, is_first in backend.stream_tokens(request_id, req):
                        if is_first:
                            record(request_id, "prefill_end", prompt_tokens=prompt_tokens)
                        chunks.append(tok)
                    state["completed"] += 1
                    record(
                        request_id,
                        "decode_done",
                        prompt_tokens=prompt_tokens,
                        output_tokens=len(chunks),
                    )
            finally:
                state["active_request"] = None

            return JSONResponse(
                {
                    "id": request_id,
                    "object": "chat.completion",
                    "model": req.model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "".join(chunks)},
                            "finish_reason": "stop",
                        }
                    ],
                }
            )

        async def event_stream() -> AsyncIterator[str]:
            state["queue_depth"] += 1
            queued = True
            record(request_id, "enqueued", prompt_tokens=prompt_tokens)
            out_tokens = 0
            try:
                async with gpu_lock:
                    state["queue_depth"] -= 1
                    queued = False
                    state["active_request"] = request_id
                    record(request_id, "prefill_start", prompt_tokens=prompt_tokens)
                    async for tok, is_first in backend.stream_tokens(request_id, req):
                        if is_first:
                            record(request_id, "prefill_end", prompt_tokens=prompt_tokens)
                        out_tokens += 1
                        payload = {
                            "id": request_id,
                            "object": "chat.completion.chunk",
                            "model": req.model,
                            "choices": [
                                {"index": 0, "delta": {"content": tok}, "finish_reason": None}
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
                    yield "data: [DONE]\n\n"
                    state["completed"] += 1
                    record(
                        request_id,
                        "decode_done",
                        prompt_tokens=prompt_tokens,
                        output_tokens=out_tokens,
                    )
            except asyncio.CancelledError:
                if queued:
                    state["queue_depth"] = max(0, state["queue_depth"] - 1)
                state["cancelled"] += 1
                record(request_id, "cancelled", prompt_tokens=prompt_tokens, output_tokens=out_tokens)
                raise
            finally:
                if state["active_request"] == request_id:
                    state["active_request"] = None

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    return app
