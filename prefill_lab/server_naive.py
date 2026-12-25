"""Week 1-2 naive OpenAI-compatible streaming server baseline.

Intentionally executes ONE request at a time behind a FIFO lock (no continuous
batching, no chunked prefill, no prefix caching). That keeps single-request
GPU traces clean in Lesson 2 while exposing head-of-line blocking under load.

Key telemetry & provenance features:
- Emits OpenAI-compatible `usage` (real prompt_tokens & completion_tokens) when
  `stream_options={"include_usage": True}` is requested.
- Tracks server-side per-request `queue_wait_ms`, `prefill_ms`, `decode_ms`, and
  `queue_depth_at_enqueue` keyed by `X-Request-Id` so benchmarks can separate
  queue delay from true prefill compute.
- Exposes `POST /metrics/reset` to reset CUDA peak memory stats and per-run
  telemetry between benchmark invocations.
- Exposes `GET /metrics/env` with pinned hardware, software, model, and tokenizer
  provenance.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import platform
import threading
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass
from typing import Any, Literal

from fastapi import FastAPI, Header
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: str
    content: str


class StreamOptions(BaseModel):
    include_usage: bool = False


class ChatCompletionRequest(BaseModel):
    model: str = "qwen2.5-3b-instruct"
    messages: list[ChatMessage]
    max_tokens: int = Field(default=64, ge=1, le=2048)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    stream: bool = True
    stream_options: StreamOptions | None = None


@dataclass
class TelemetryEvent:
    ts_s: float
    request_id: str
    event: Literal["enqueued", "prefill_start", "prefill_end", "decode_done", "cancelled"]
    prompt_tokens: int = 0
    output_tokens: int = 0
    queue_depth: int = 0


@dataclass
class ServerRequestRecord:
    request_id: str
    queue_depth_at_enqueue: int
    prompt_tokens: int
    completion_tokens: int
    queue_wait_ms: float
    prefill_ms: float | None
    decode_ms: float | None
    status: Literal["ok", "cancelled"]


@dataclass
class StreamStep:
    text: str
    is_first_token: bool
    prompt_tokens: int
    completion_tokens_so_far: int


class BaseBackend:
    name: str = "base"
    model_id: str = "unknown"

    def count_prompt_tokens(self, messages: list[ChatMessage]) -> int:
        text = "\n".join(m.content for m in messages)
        return max(1, int(len(text) / 3.2))

    async def stream_tokens(
        self,
        request_id: str,
        req: ChatCompletionRequest,
    ) -> AsyncIterator[StreamStep]:
        raise NotImplementedError
        yield StreamStep("", True, 0, 0)  # pragma: no cover

    def peak_vram_gb(self) -> float:
        return 0.0

    def reset_peak_memory(self) -> None:
        return None

    def env_info(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "model_id": self.model_id,
            "python": platform.python_version(),
            "platform": platform.platform(),
        }


class MockPhysicsBackend(BaseBackend):
    """Simulates compute-bound prefill + memory-bandwidth-bound decode on a single GPU."""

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
        self._base_vram_gb = 14.2
        self._peak_vram_gb = self._base_vram_gb

    async def stream_tokens(
        self,
        request_id: str,
        req: ChatCompletionRequest,
    ) -> AsyncIterator[StreamStep]:
        prompt_tokens = self.count_prompt_tokens(req.messages)
        prefill_s = (self.prefill_overhead_ms + prompt_tokens * self.prefill_ms_per_token) / 1000.0
        await asyncio.sleep(prefill_s)

        est_vram = self._base_vram_gb + ((prompt_tokens + req.max_tokens) * 56.0) / (1024.0**2)
        self._peak_vram_gb = max(self._peak_vram_gb, est_vram)

        words = [
            "Concise", "answer", "for", request_id, "showing", "streaming",
            "token", "generation", "under", "single-request", "FIFO", "serving.",
        ]
        for idx in range(req.max_tokens):
            if idx > 0:
                await asyncio.sleep(self.decode_itl_ms / 1000.0)
            tok = (" " if idx > 0 else "") + words[idx % len(words)]
            yield StreamStep(
                text=tok,
                is_first_token=(idx == 0),
                prompt_tokens=prompt_tokens,
                completion_tokens_so_far=idx + 1,
            )

    def peak_vram_gb(self) -> float:
        return round(self._peak_vram_gb, 3)

    def reset_peak_memory(self) -> None:
        self._peak_vram_gb = self._base_vram_gb

    def env_info(self) -> dict[str, Any]:
        return {
            **super().env_info(),
            "dtype": "mock-bf16",
            "attention_backend": "mock",
            "kv_cache": "mock",
            "eos_policy": "max_tokens",
            "prefill_ms_per_token": self.prefill_ms_per_token,
            "decode_itl_ms": self.decode_itl_ms,
        }


class HuggingFaceBackend(BaseBackend):
    """Real single-GPU PyTorch/Transformers baseline (install with `.[gpu]`).

    Uses real tokenizer IDs for both prompt and completion counts so multilingual
    UTF-8 chunking never distorts token metrics. Never synchronizes per token.
    """

    name = "hf"

    def __init__(
        self,
        model_id: str,
        dtype: str = "bfloat16",
        attn_implementation: str = "sdpa",
    ) -> None:
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.dtype_name = dtype
        self.attn_implementation = attn_implementation
        self._torch = torch
        self._transformers_version = transformers.__version__

        torch_dtype = getattr(torch, dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch_dtype,
            attn_implementation=attn_implementation,
            device_map="auto",
        )
        self.model.eval()
        self.reset_peak_memory()

    def _format_prompt(self, messages: list[ChatMessage]) -> str:
        payload = [{"role": m.role, "content": m.content} for m in messages]
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            return self.tokenizer.apply_chat_template(
                payload,
                tokenize=False,
                add_generation_prompt=True,
            )
        return "\n".join(f"{m.role}: {m.content}" for m in messages) + "\nassistant:"

    def count_prompt_tokens(self, messages: list[ChatMessage]) -> int:
        prompt = self._format_prompt(messages)
        return len(self.tokenizer.encode(prompt, add_special_tokens=False))

    async def stream_tokens(
        self,
        request_id: str,
        req: ChatCompletionRequest,
    ) -> AsyncIterator[StreamStep]:
        from transformers import TextIteratorStreamer

        prompt = self._format_prompt(req.messages)
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(
            self.model.device
        )
        prompt_tokens = int(inputs["input_ids"].shape[1])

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
            "return_dict_in_generate": True,
        }
        if req.temperature > 0.0:
            gen_kwargs["temperature"] = req.temperature

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        exact_completion_tokens = [0]

        def _run_generate() -> None:
            with self._torch.inference_mode():
                out = self.model.generate(**gen_kwargs)
                seq = out.sequences[0]
                exact_completion_tokens[0] = max(0, int(seq.shape[0]) - prompt_tokens)

        def _drain_streamer() -> None:
            for chunk in streamer:
                if chunk:
                    loop.call_soon_threadsafe(queue.put_nowait, chunk)
            loop.call_soon_threadsafe(queue.put_nowait, None)

        gen_thread = threading.Thread(target=_run_generate, daemon=True)
        drain_thread = threading.Thread(target=_drain_streamer, daemon=True)
        gen_thread.start()
        drain_thread.start()

        chunks_emitted = 0
        first = True
        pending_text: str | None = None

        while True:
            chunk = await queue.get()
            if chunk is None:
                break
            if pending_text is not None:
                chunks_emitted += 1
                yield StreamStep(
                    text=pending_text,
                    is_first_token=first,
                    prompt_tokens=prompt_tokens,
                    completion_tokens_so_far=chunks_emitted,
                )
                first = False
            pending_text = chunk

        gen_thread.join(timeout=10.0)
        drain_thread.join(timeout=5.0)

        if pending_text is not None:
            final_tokens = exact_completion_tokens[0] or (chunks_emitted + 1)
            yield StreamStep(
                text=pending_text,
                is_first_token=first,
                prompt_tokens=prompt_tokens,
                completion_tokens_so_far=final_tokens,
            )

    def peak_vram_gb(self) -> float:
        if self._torch.cuda.is_available():
            return round(self._torch.cuda.max_memory_allocated() / (1024**3), 3)
        return 0.0

    def reset_peak_memory(self) -> None:
        if self._torch.cuda.is_available():
            self._torch.cuda.synchronize()
            self._torch.cuda.reset_peak_memory_stats()

    def env_info(self) -> dict[str, Any]:
        torch = self._torch
        gpu_name = None
        gpu_vram_gb = None
        cuda_version = getattr(torch.version, "cuda", None)
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            gpu_vram_gb = round(props.total_memory / (1024**3), 2)

        chat_tpl = getattr(self.tokenizer, "chat_template", None) or ""
        chat_tpl_sha = hashlib.sha256(chat_tpl.encode("utf-8")).hexdigest()[:12] if chat_tpl else None
        config = getattr(self.model, "config", None)
        return {
            **super().env_info(),
            "torch_version": torch.__version__,
            "transformers_version": self._transformers_version,
            "cuda_version": cuda_version,
            "gpu_name": gpu_name,
            "gpu_vram_gb": gpu_vram_gb,
            "dtype": self.dtype_name,
            "attention_backend": self.attn_implementation,
            "kv_cache": "hf_dynamic_cache",
            "model_commit_hash": getattr(config, "_commit_hash", None),
            "context_limit": getattr(config, "max_position_embeddings", None),
            "eos_token_id": getattr(self.tokenizer, "eos_token_id", None),
            "chat_template_sha12": chat_tpl_sha,
        }


def create_app(backend: BaseBackend | None = None) -> FastAPI:
    """Create FastAPI app with a single-request FIFO GPU lock (naive baseline)."""
    if backend is None:
        backend_name = os.getenv("PREFILL_LAB_BACKEND", "mock").lower()
        model_id = os.getenv("PREFILL_LAB_MODEL", "Qwen/Qwen2.5-3B-Instruct")
        if backend_name == "hf":
            backend = HuggingFaceBackend(
                model_id=model_id,
                dtype=os.getenv("PREFILL_LAB_DTYPE", "bfloat16"),
                attn_implementation=os.getenv("PREFILL_LAB_ATTN", "sdpa"),
            )
        else:
            backend = MockPhysicsBackend(
                model_id=model_id,
                prefill_ms_per_token=float(os.getenv("MOCK_PREFILL_MS_PER_TOK", "0.28")),
                decode_itl_ms=float(os.getenv("MOCK_DECODE_ITL_MS", "10.0")),
            )

    app = FastAPI(title="prefill-lab naive baseline", version="0.2.0")
    gpu_lock = asyncio.Lock()
    state: dict[str, Any] = {
        "queue_depth": 0,
        "peak_concurrency": 0,
        "in_flight": 0,
        "active_request": None,
        "completed": 0,
        "cancelled": 0,
        "events": deque(maxlen=2000),
        "records": {},
    }

    def record_event(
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

    @app.get("/metrics/env")
    async def metrics_env() -> dict[str, Any]:
        return backend.env_info()

    @app.post("/metrics/reset")
    async def metrics_reset() -> dict[str, Any]:
        backend.reset_peak_memory()
        state["peak_concurrency"] = state["in_flight"]
        state["completed"] = 0
        state["cancelled"] = 0
        state["events"].clear()
        state["records"].clear()
        return {"status": "reset", "peak_vram_gb": backend.peak_vram_gb()}

    @app.get("/metrics/snapshot")
    async def metrics_snapshot() -> dict[str, Any]:
        return {
            "backend": backend.name,
            "model": backend.model_id,
            "queue_depth": state["queue_depth"],
            "peak_concurrency": state["peak_concurrency"],
            "active_request": state["active_request"],
            "completed": state["completed"],
            "cancelled": state["cancelled"],
            "peak_vram_gb": backend.peak_vram_gb(),
            "request_records": state["records"],
            "recent_events": list(state["events"])[-50:],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(
        req: ChatCompletionRequest,
        x_request_id: str | None = Header(default=None),
    ) -> Any:
        request_id = x_request_id or f"chatcmpl-{uuid.uuid4().hex[:10]}"
        prompt_tokens = backend.count_prompt_tokens(req.messages)
        include_usage = bool(req.stream_options and req.stream_options.include_usage)

        if not req.stream:
            t_enq = time.perf_counter()
            q_depth_at_enq = state["queue_depth"]
            state["queue_depth"] += 1
            state["in_flight"] += 1
            state["peak_concurrency"] = max(state["peak_concurrency"], state["in_flight"])
            record_event(request_id, "enqueued", prompt_tokens=prompt_tokens)
            chunks: list[str] = []
            completion_tokens = 0
            t_prefill_start = t_enq
            t_first_tok: float | None = None
            try:
                async with gpu_lock:
                    state["queue_depth"] -= 1
                    state["active_request"] = request_id
                    t_prefill_start = time.perf_counter()
                    record_event(request_id, "prefill_start", prompt_tokens=prompt_tokens)
                    async for step in backend.stream_tokens(request_id, req):
                        if step.is_first_token:
                            t_first_tok = time.perf_counter()
                            record_event(request_id, "prefill_end", prompt_tokens=step.prompt_tokens)
                        chunks.append(step.text)
                        completion_tokens = step.completion_tokens_so_far
                    t_done = time.perf_counter()
                    state["completed"] += 1
                    record_event(
                        request_id,
                        "decode_done",
                        prompt_tokens=prompt_tokens,
                        output_tokens=completion_tokens,
                    )
                    state["records"][request_id] = asdict(
                        ServerRequestRecord(
                            request_id=request_id,
                            queue_depth_at_enqueue=q_depth_at_enq,
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens,
                            queue_wait_ms=round((t_prefill_start - t_enq) * 1000.0, 2),
                            prefill_ms=(
                                round((t_first_tok - t_prefill_start) * 1000.0, 2)
                                if t_first_tok is not None
                                else None
                            ),
                            decode_ms=(
                                round((t_done - t_first_tok) * 1000.0, 2)
                                if t_first_tok is not None
                                else None
                            ),
                            status="ok",
                        )
                    )
            finally:
                state["in_flight"] = max(0, state["in_flight"] - 1)
                if state["active_request"] == request_id:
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
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                    },
                }
            )

        async def event_stream() -> AsyncIterator[str]:
            t_enq = time.perf_counter()
            q_depth_at_enq = state["queue_depth"]
            state["queue_depth"] += 1
            state["in_flight"] += 1
            state["peak_concurrency"] = max(state["peak_concurrency"], state["in_flight"])
            queued = True
            record_event(request_id, "enqueued", prompt_tokens=prompt_tokens)
            completion_tokens = 0
            t_prefill_start = t_enq
            t_first_tok: float | None = None

            try:
                async with gpu_lock:
                    state["queue_depth"] -= 1
                    queued = False
                    state["active_request"] = request_id
                    t_prefill_start = time.perf_counter()
                    record_event(request_id, "prefill_start", prompt_tokens=prompt_tokens)

                    async for step in backend.stream_tokens(request_id, req):
                        if step.is_first_token:
                            t_first_tok = time.perf_counter()
                            record_event(request_id, "prefill_end", prompt_tokens=step.prompt_tokens)
                        completion_tokens = step.completion_tokens_so_far
                        payload = {
                            "id": request_id,
                            "object": "chat.completion.chunk",
                            "model": req.model,
                            "choices": [
                                {"index": 0, "delta": {"content": step.text}, "finish_reason": None}
                            ],
                        }
                        yield f"data: {json.dumps(payload)}\n\n"

                    t_done = time.perf_counter()
                    done_payload: dict[str, Any] = {
                        "id": request_id,
                        "object": "chat.completion.chunk",
                        "model": req.model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }
                    yield f"data: {json.dumps(done_payload)}\n\n"

                    if include_usage:
                        usage_payload = {
                            "id": request_id,
                            "object": "chat.completion.chunk",
                            "model": req.model,
                            "choices": [],
                            "usage": {
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": completion_tokens,
                                "total_tokens": prompt_tokens + completion_tokens,
                            },
                        }
                        yield f"data: {json.dumps(usage_payload)}\n\n"

                    yield "data: [DONE]\n\n"
                    state["completed"] += 1
                    record_event(
                        request_id,
                        "decode_done",
                        prompt_tokens=prompt_tokens,
                        output_tokens=completion_tokens,
                    )
                    state["records"][request_id] = asdict(
                        ServerRequestRecord(
                            request_id=request_id,
                            queue_depth_at_enqueue=q_depth_at_enq,
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens,
                            queue_wait_ms=round((t_prefill_start - t_enq) * 1000.0, 2),
                            prefill_ms=(
                                round((t_first_tok - t_prefill_start) * 1000.0, 2)
                                if t_first_tok is not None
                                else None
                            ),
                            decode_ms=(
                                round((t_done - t_first_tok) * 1000.0, 2)
                                if t_first_tok is not None
                                else None
                            ),
                            status="ok",
                        )
                    )
            except asyncio.CancelledError:
                if queued:
                    state["queue_depth"] = max(0, state["queue_depth"] - 1)
                state["cancelled"] += 1
                record_event(
                    request_id,
                    "cancelled",
                    prompt_tokens=prompt_tokens,
                    output_tokens=completion_tokens,
                )
                state["records"][request_id] = asdict(
                    ServerRequestRecord(
                        request_id=request_id,
                        queue_depth_at_enqueue=q_depth_at_enq,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        queue_wait_ms=round((t_prefill_start - t_enq) * 1000.0, 2),
                        prefill_ms=None,
                        decode_ms=None,
                        status="cancelled",
                    )
                )
                raise
            finally:
                state["in_flight"] = max(0, state["in_flight"] - 1)
                if state["active_request"] == request_id:
                    state["active_request"] = None

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    return app
