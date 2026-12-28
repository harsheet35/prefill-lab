"""Serving engine loop + pluggable ModelRunners (MockBatchRunner & HFPagedModelRunner).

Key design points:
- `AsyncServingEngine` runs an iteration-level loop driven by `InferenceScheduler`.
- `HFPagedModelRunner` packs ALL scheduled tokens (mixed prefill chunks + decode tokens)
  into a single `[1, N, hidden]` tensor so every linear layer (QKV, O, MLP) loads model
  weights from HBM ONCE per step across the whole batch, while storing K/V directly into
  a pre-allocated `TensorPagedKVCache` (zero `aten::cat` allocations).
- Computes `lm_head` only on token positions where `chunk.emits_next_token` is True.
- Builds an exact bottom-right-aligned causal mask for chunked prefill (`start_pos > 0`,
  `q_len > 1`), avoiding the classic PyTorch `is_causal=True` top-left misalignment bug.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import platform
import time
from collections import deque
from dataclasses import asdict, dataclass
from typing import Any

from prefill_lab.kv_cache import PagedKVBlockManager, TensorPagedKVCache
from prefill_lab.scheduler import (
    InferenceScheduler,
    ScheduledTokenChunk,
    SchedulerConfig,
    SchedulerStepPlan,
    SequenceState,
)


@dataclass
class StepTelemetryFrame:
    step_id: int
    ts_s: float
    step_ms: float
    policy: str
    waiting: int
    running: int
    prefill_tokens: int
    decode_tokens: int
    prefix_hit_tokens: int
    admitted: list[str]
    preempted: list[str]
    finished: list[str]
    kv_active_blocks: int
    kv_cached_blocks: int
    kv_free_blocks: int
    kv_utilization: float
    block_map: list[dict[str, int | str | None]]


class BaseModelRunner:
    name: str = "base"
    model_id: str = "unknown"
    eos_token_id: int | None = None

    def encode_messages(self, messages: list[dict[str, str]]) -> list[int]:
        raise NotImplementedError

    def decode_token(self, token_id: int) -> str:
        raise NotImplementedError

    def decode_incremental(self, generated_ids: list[int], prev_text: str) -> tuple[str, str]:
        """Return (new_delta_text, updated_prev_text) safely handling multi-byte UTF-8."""
        delta = self.decode_token(generated_ids[-1])
        return delta, prev_text + delta

    async def execute_step(
        self,
        plan: SchedulerStepPlan,
        kv_manager: PagedKVBlockManager,
    ) -> dict[str, int]:
        """Run one forward pass for `plan` and return `{request_id: next_token_id}`."""
        raise NotImplementedError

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


class MockBatchRunner(BaseModelRunner):
    """Physics-calibrated mock runner matching our real Week 2 L4 measurements.

    Step latency model (scaled by `time_scale` so local tests finish fast while
    preserving exact prefill-vs-decode ratios):
      step_ms = base_weight_read_ms
              + prefill_ms_per_tok * prefill_tokens
              + kv_read_ms_per_tok * total_active_kv_tokens_read
    Because `base_weight_read_ms` is paid ONCE per step regardless of decode batch
    size B, batching 8 decode tokens yields ~6-7x higher throughput than FIFO,
    while an unchunked 1,800-token prefill stalls active decode steps by ~200+ ms!
    """

    name = "mock-engine"
    eos_token_id = None

    def __init__(
        self,
        *,
        model_id: str = "mock-qwen2.5-3b",
        base_weight_read_ms: float = 28.0,
        prefill_ms_per_tok: float = 0.14,
        kv_read_ms_per_tok: float = 0.0005,
        time_scale: float = 1.0,
    ) -> None:
        self.model_id = model_id
        self.base_weight_read_ms = base_weight_read_ms
        self.prefill_ms_per_tok = prefill_ms_per_tok
        self.kv_read_ms_per_tok = kv_read_ms_per_tok
        self.time_scale = time_scale
        self._vocab = [
            "Concise", "multilingual", "paged", "KV", "batched", "chunked",
            "prefill", "decode", "token", "stream", "engine", "response.",
        ]
        self._base_vram_gb = 5.75
        self._peak_vram_gb = self._base_vram_gb

    def encode_messages(self, messages: list[dict[str, str]]) -> list[int]:
        # Deterministic word-level hash IDs preserving shared prefix equality across requests!
        ids: list[int] = []
        for msg in messages:
            role_id = 10 if msg["role"] == "system" else 20
            ids.append(role_id)
            for tok in msg["content"].split():
                h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=2).hexdigest(), 16)
                ids.append(100 + (h % 30000))
        return ids or [100]

    def decode_token(self, token_id: int) -> str:
        word = self._vocab[token_id % len(self._vocab)]
        return f" {word}"

    async def execute_step(
        self,
        plan: SchedulerStepPlan,
        kv_manager: PagedKVBlockManager,
    ) -> dict[str, int]:
        if not plan.scheduled:
            return {}

        kv_tokens_read = sum(c.start_pos + len(c.token_ids) for c in plan.scheduled)
        step_ms = (
            self.base_weight_read_ms
            + self.prefill_ms_per_tok * plan.prefill_tokens
            + self.kv_read_ms_per_tok * kv_tokens_read
        ) * self.time_scale
        await asyncio.sleep(step_ms / 1000.0)

        # Qwen2.5-3B BF16 KV = 2 * 36 * 2 * 128 * 2 = 36 KB/token
        kv_stats = kv_manager.stats()
        active_tokens = kv_stats.active_blocks * kv_stats.block_size
        est_vram = self._base_vram_gb + (active_tokens * 36.0) / (1024.0**2)
        self._peak_vram_gb = max(self._peak_vram_gb, est_vram)

        out: dict[str, int] = {}
        for chunk in plan.scheduled:
            if chunk.emits_next_token:
                step_idx = len(chunk.seq.generated_token_ids)
                out[chunk.seq.request_id] = (chunk.token_ids[-1] + step_idx + 1) % 30000
        return out

    def peak_vram_gb(self) -> float:
        return round(self._peak_vram_gb, 3)

    def reset_peak_memory(self) -> None:
        self._peak_vram_gb = self._base_vram_gb

    def env_info(self) -> dict[str, Any]:
        return {
            **super().env_info(),
            "dtype": "mock-bf16",
            "attention_backend": "mock-paged",
            "kv_cache": "paged_block_pool",
        }


@dataclass
class _DecodeGraph:
    graph: Any
    input_ids: Any
    positions: Any
    table: Any
    indices: Any
    logits: Any


class HFPagedModelRunner(BaseModelRunner):
    """Real single-GPU batched PyTorch runner backed by pre-allocated TensorPagedKVCache.

    Supports Llama / Qwen2 decoder architectures (e.g., Qwen/Qwen2.5-3B-Instruct).
    Packs all scheduled prefill-chunk and decode tokens into one forward pass so
    model weights are read from HBM once per step across the entire active batch.
    """

    name = "hf-paged"

    def __init__(
        self,
        model_id: str,
        *,
        num_kv_blocks: int,
        block_size: int = 16,
        dtype: str = "bfloat16",
        device: str = "cuda:0",
    ) -> None:
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.dtype_name = dtype
        self.device = device if torch.cuda.is_available() else "cpu"
        self._torch = torch
        self._transformers_version = transformers.__version__

        torch_dtype = getattr(torch, dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.eos_token_id = self.tokenizer.eos_token_id
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch_dtype,
            device_map=self.device,
        )
        self.model.eval()

        cfg = self.model.config
        self.num_layers = int(cfg.num_hidden_layers)
        self.num_q_heads = int(cfg.num_attention_heads)
        self.num_kv_heads = int(getattr(cfg, "num_key_value_heads", self.num_q_heads))
        self.head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // self.num_q_heads))
        self.num_kv_groups = self.num_q_heads // self.num_kv_heads

        self.kv_pool = TensorPagedKVCache(
            num_layers=self.num_layers,
            num_blocks=num_kv_blocks,
            num_kv_heads=self.num_kv_heads,
            block_size=block_size,
            head_dim=self.head_dim,
            dtype=torch_dtype,
            device=self.device,
        )
        self._decode_graphs: dict[int, _DecodeGraph] = {}
        self.graph_replays = 0
        self.reset_peak_memory()

    def capture_decode_graphs(self, max_seqs: int) -> None:
        """Capture once before admission. Warmup writes to the unused KV pool."""
        from prefill_lab.triton_kernels import HAS_TRITON

        torch = self._torch
        if not (self.kv_pool.pool.is_cuda and HAS_TRITON and self.head_dim in (64, 128)):
            return
        with torch.cuda.device(self.device), torch.inference_mode():
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            # Exact sizes avoid dummy rows writing into live KV pages.
            for batch in range(1, min(max_seqs, self.kv_pool.num_blocks, 16) + 1):
                try:
                    with torch.cuda.stream(stream):
                        ids = torch.zeros((1, batch), dtype=torch.long, device=self.device)
                        pos = torch.zeros_like(ids)
                        table = torch.zeros(
                            (batch, self.kv_pool.num_blocks), dtype=torch.int32, device=self.device
                        )
                        indices = torch.arange(batch, device=self.device)
                        table[:, 0] = indices
                        self._forward_logits(ids, pos, table, [], indices)
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph, stream=stream):
                            logits = self._forward_logits(ids, pos, table, [], indices)
                        self._decode_graphs[batch] = _DecodeGraph(
                            graph, ids, pos, table, indices, logits
                        )
                except RuntimeError:
                    logging.getLogger(__name__).warning(
                        "CUDA graph capture failed at batch %d; using eager for uncaptured sizes",
                        batch, exc_info=True,
                    )
                    break
            stream.synchronize()

    def _format_prompt(self, messages: list[dict[str, str]]) -> str:
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"

    def encode_messages(self, messages: list[dict[str, str]]) -> list[int]:
        prompt = self._format_prompt(messages)
        return list(self.tokenizer.encode(prompt, add_special_tokens=False))

    def decode_token(self, token_id: int) -> str:
        return self.tokenizer.decode([token_id], skip_special_tokens=True)

    def decode_incremental(self, generated_ids: list[int], prev_text: str) -> tuple[str, str]:
        """Hold incomplete multi-byte UTF-8 Hindi/Tamil sequences until valid."""
        full = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        if full.endswith("\ufffd"):
            return "", prev_text
        if full.startswith(prev_text):
            return full[len(prev_text) :], full
        return full, full

    def _apply_rope(self, x: Any, cos: Any, sin: Any) -> Any:
        torch = self._torch
        half = x.shape[-1] // 2
        x1 = x[..., :half]
        x2 = x[..., half:]
        rotated = torch.cat((-x2, x1), dim=-1)
        return (x * cos) + (rotated * sin)

    def _forward_packed(self, chunks: list[ScheduledTokenChunk]) -> dict[str, int]:
        torch = self._torch
        f_nn = torch.nn.functional

        flat_ids: list[int] = []
        flat_pos: list[int] = []
        chunk_slices: list[tuple[ScheduledTokenChunk, int, int]] = []

        cursor = 0
        for chunk in chunks:
            n = len(chunk.token_ids)
            flat_ids.extend(chunk.token_ids)
            flat_pos.extend(range(chunk.start_pos, chunk.start_pos + n))
            chunk_slices.append((chunk, cursor, cursor + n))
            cursor += n

        input_ids = torch.tensor([flat_ids], dtype=torch.long, device=self.device)
        position_ids = torch.tensor([flat_pos], dtype=torch.long, device=self.device)
        from prefill_lab.triton_kernels import HAS_TRITON

        table = None
        # The scheduler places single-token decodes before any prefill chunks.
        decode_count = 0
        if HAS_TRITON and input_ids.is_cuda and self.head_dim in (64, 128):
            for chunk in chunks:
                if chunk.is_prefill:
                    break
                decode_count += 1
        if decode_count:
            tables = [c.seq.block_table for c in chunks[:decode_count]]
            width = max(map(len, tables))
            table = torch.tensor(
                [t + [0] * (width - len(t)) for t in tables],
                device=self.device, dtype=torch.int32,
            )

        emit_chunks = [c for c in chunks if c.emits_next_token]
        with torch.inference_mode():
            state = self._decode_graphs.get(decode_count)
            if (
                state is not None and table is not None
                and decode_count == len(chunks) and table.size(1) <= state.table.size(1)
            ):
                state.input_ids.copy_(input_ids)
                state.positions.copy_(position_ids)
                # The kernel masks every slot past the current position.
                state.table[:, :table.size(1)].copy_(table)
                state.graph.replay()
                self.graph_replays += 1
                logits = state.logits
            else:
                emit = [end - 1 for c, _, end in chunk_slices if c.emits_next_token]
                indices = torch.tensor(emit, dtype=torch.long, device=self.device) if emit else None
                logits = self._forward_logits(input_ids, position_ids, table, chunk_slices, indices)
                if logits is None:
                    return {}

            if all(c.seq.temperature <= 0.0 for c in emit_chunks):
                ids = logits.argmax(dim=-1).tolist()
                return {c.seq.request_id: tok for c, tok in zip(emit_chunks, ids, strict=True)}

            next_tokens: dict[str, int] = {}
            for row, chunk in enumerate(emit_chunks):
                row_logits = logits[row]
                if chunk.seq.temperature <= 0.0:
                    tok_id = int(torch.argmax(row_logits).item())
                else:
                    probs = f_nn.softmax(row_logits / chunk.seq.temperature, dim=-1)
                    tok_id = int(torch.multinomial(probs, num_samples=1).item())
                next_tokens[chunk.seq.request_id] = tok_id
            return next_tokens

    def _forward_logits(
        self, input_ids: Any, position_ids: Any, table: Any,
        chunk_slices: list[tuple[ScheduledTokenChunk, int, int]], indices: Any,
    ) -> Any:
        from prefill_lab.triton_kernels import paged_decode, paged_kv_write

        torch = self._torch
        f_nn = torch.nn.functional
        total_n = input_ids.size(1)
        decode_count = 0 if table is None else table.size(0)
        if decode_count:
            block_size = self.kv_pool.block_size
            positions = position_ids[0, :decode_count]
            blocks = table.gather(1, (positions // block_size).unsqueeze(1)).squeeze(1)
            slots = positions % block_size

        backbone = self.model.model
        with torch.inference_mode():
            hidden = backbone.embed_tokens(input_ids)  # [1, N, hidden]
            cos, sin = backbone.rotary_emb(hidden, position_ids)
            # Expand cos/sin to [1, 1, N, head_dim] for broadcasting over heads
            cos = cos.unsqueeze(1)
            sin = sin.unsqueeze(1)

            for layer_idx, layer in enumerate(backbone.layers):
                residual = hidden
                normed = layer.input_layernorm(hidden)

                attn = layer.self_attn
                q = attn.q_proj(normed).view(1, total_n, self.num_q_heads, self.head_dim).transpose(1, 2)
                k = attn.k_proj(normed).view(1, total_n, self.num_kv_heads, self.head_dim).transpose(1, 2)
                v = attn.v_proj(normed).view(1, total_n, self.num_kv_heads, self.head_dim).transpose(1, 2)

                q = self._apply_rope(q, cos, sin)
                k = self._apply_rope(k, cos, sin)

                attn_outs: list[Any] = []
                if decode_count:
                    pool = self.kv_pool.pool[layer_idx]
                    paged_kv_write(
                        k[0, :, :decode_count].transpose(0, 1),
                        v[0, :, :decode_count].transpose(0, 1),
                        pool[0], pool[1], blocks, slots,
                    )
                    decoded = paged_decode(
                        q[0, :, :decode_count].transpose(0, 1), pool, table, positions
                    )
                    attn_outs.append(decoded.view(1, decode_count, -1))
                for chunk, start_i, end_i in chunk_slices[decode_count:]:
                    q_c = q[:, :, start_i:end_i, :]  # [1, H_q, q_len, D]
                    k_c = k[0, :, start_i:end_i, :]  # [H_kv, q_len, D]
                    v_c = v[0, :, start_i:end_i, :]

                    self.kv_pool.write_tokens(
                        layer_idx=layer_idx,
                        block_table=chunk.seq.block_table,
                        start_pos=chunk.start_pos,
                        k_new=k_c,
                        v_new=v_c,
                    )

                    q_len = end_i - start_i
                    kv_len = chunk.start_pos + q_len
                    k_full, v_full = self.kv_pool.gather_kv(
                        layer_idx=layer_idx,
                        block_table=chunk.seq.block_table,
                        seq_len=kv_len,
                    )
                    if self.num_kv_groups > 1:
                        k_full = k_full.repeat_interleave(self.num_kv_groups, dim=1)
                        v_full = v_full.repeat_interleave(self.num_kv_groups, dim=1)

                    if q_len == 1:
                        # Single decode token attends to all `kv_len` positions (0 .. kv_len-1).
                        out_c = f_nn.scaled_dot_product_attention(q_c, k_full, v_full, is_causal=False)
                    elif chunk.start_pos == 0:
                        out_c = f_nn.scaled_dot_product_attention(q_c, k_full, v_full, is_causal=True)
                    else:
                        # Chunked prefill: query i (at abs pos start_pos + i) sees keys 0..start_pos + i.
                        q_pos = torch.arange(
                            chunk.start_pos, kv_len, device=self.device
                        ).unsqueeze(1)
                        k_pos = torch.arange(0, kv_len, device=self.device).unsqueeze(0)
                        causal_mask = k_pos <= q_pos  # [q_len, kv_len] bool
                        out_c = f_nn.scaled_dot_product_attention(
                            q_c, k_full, v_full, attn_mask=causal_mask
                        )

                    # [1, H_q, q_len, D] -> [1, q_len, H_q * D]
                    attn_outs.append(out_c.transpose(1, 2).reshape(1, q_len, -1))

                attn_merged = attn_outs[0] if len(attn_outs) == 1 else torch.cat(attn_outs, dim=1)
                hidden = residual + attn.o_proj(attn_merged)

                residual = hidden
                hidden = residual + layer.mlp(layer.post_attention_layernorm(hidden))

            hidden = backbone.norm(hidden)

            # Project lm_head ONLY for last-token positions that actually emit a token.
            if indices is None:
                return None
            return self.model.lm_head(hidden[0, indices, :])

    async def execute_step(
        self,
        plan: SchedulerStepPlan,
        kv_manager: PagedKVBlockManager,
    ) -> dict[str, int]:
        if not plan.scheduled:
            return {}
        return await asyncio.to_thread(self._forward_packed, plan.scheduled)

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
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            gpu_vram_gb = round(props.total_memory / (1024**3), 2)
        chat_tpl = getattr(self.tokenizer, "chat_template", None) or ""
        chat_tpl_sha = hashlib.sha256(chat_tpl.encode("utf-8")).hexdigest()[:12] if chat_tpl else None
        return {
            **super().env_info(),
            "torch_version": torch.__version__,
            "transformers_version": self._transformers_version,
            "cuda_version": getattr(torch.version, "cuda", None),
            "gpu_name": gpu_name,
            "gpu_vram_gb": gpu_vram_gb,
            "dtype": self.dtype_name,
            "attention_backend": "paged_sdpa_packed",
            "decode_graph_batches": sorted(self._decode_graphs),
            "decode_graph_replays": self.graph_replays,
            "kv_cache": "preallocated_paged_pool",
            "eos_token_id": self.eos_token_id,
            "chat_template_sha12": chat_tpl_sha,
        }


class AsyncServingEngine:
    """Background iteration-level serving loop feeding per-request token queues & telemetry."""

    def __init__(self, config: SchedulerConfig, runner: BaseModelRunner) -> None:
        self.config = config
        self.runner = runner
        self.scheduler = InferenceScheduler(config)

        self._wake_event = asyncio.Event()
        self._loop_task: asyncio.Task[None] | None = None
        self._token_queues: dict[str, asyncio.Queue[tuple[int, str] | None]] = {}
        self._decoded_text: dict[str, str] = {}
        self._seq_by_id: dict[str, SequenceState] = {}
        self._records: dict[str, dict[str, Any]] = {}
        self._trace: deque[dict[str, Any]] = deque(maxlen=2000)
        self._ws_subscribers: set[asyncio.Queue[dict[str, Any]]] = set()

        self.in_flight = 0
        self.peak_concurrency = 0
        self.completed = 0
        self.cancelled = 0

    def start(self) -> None:
        if self._loop_task is None or self._loop_task.done():
            self._loop_task = asyncio.create_task(self._step_loop())

    async def stop(self) -> None:
        if self._loop_task is not None and not self._loop_task.done():
            self._loop_task.cancel()
            try:
                await self._loop_task
            except asyncio.CancelledError:
                pass

    def reset_metrics(self) -> None:
        self.runner.reset_peak_memory()
        self.peak_concurrency = self.in_flight
        self.completed = 0
        self.cancelled = 0
        self._records.clear()
        self._trace.clear()
        self.scheduler.kv_manager.peak_used_blocks = self.scheduler.kv_manager.stats().active_blocks

    def subscribe_telemetry(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        self._ws_subscribers.add(q)
        return q

    def unsubscribe_telemetry(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._ws_subscribers.discard(q)

    def submit_request(
        self,
        request_id: str,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float = 0.0,
    ) -> tuple[SequenceState, asyncio.Queue[tuple[int, str] | None]]:
        self.start()
        prompt_ids = self.runner.encode_messages(messages)
        seq = SequenceState(
            request_id=request_id,
            prompt_token_ids=prompt_ids,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        q: asyncio.Queue[tuple[int, str] | None] = asyncio.Queue()
        self._token_queues[request_id] = q
        self._decoded_text[request_id] = ""
        self._seq_by_id[request_id] = seq
        self.in_flight += 1
        self.peak_concurrency = max(self.peak_concurrency, self.in_flight)
        self.scheduler.add_request(seq)
        self._wake_event.set()
        return seq, q

    def cancel_request(self, request_id: str) -> None:
        seq = self.scheduler.cancel_request(request_id)
        if seq is not None:
            self.cancelled += 1
            self.in_flight = max(0, self.in_flight - 1)
            self._save_record(seq, status="cancelled")
        q = self._token_queues.pop(request_id, None)
        if q is not None:
            q.put_nowait(None)
        self._decoded_text.pop(request_id, None)
        self._seq_by_id.pop(request_id, None)

    def _save_record(self, seq: SequenceState, status: str) -> None:
        queue_wait_ms = (
            round((seq.first_scheduled_s - seq.arrival_s) * 1000.0, 2)
            if seq.first_scheduled_s is not None
            else None
        )
        prefill_ms = (
            round((seq.first_token_s - seq.first_scheduled_s) * 1000.0, 2)
            if (seq.first_token_s is not None and seq.first_scheduled_s is not None)
            else None
        )
        decode_ms = (
            round((seq.finished_s - seq.first_token_s) * 1000.0, 2)
            if (seq.finished_s is not None and seq.first_token_s is not None)
            else None
        )
        itls_ms = [
            (seq.token_emit_times_s[i] - seq.token_emit_times_s[i - 1]) * 1000.0
            for i in range(1, len(seq.token_emit_times_s))
        ]
        max_itl_ms = round(max(itls_ms), 2) if itls_ms else None
        sorted_itls = sorted(itls_ms)
        p95_itl_ms = (
            round(sorted_itls[min(len(sorted_itls) - 1, int(0.95 * (len(sorted_itls) - 1)))], 2)
            if sorted_itls
            else None
        )
        self._records[seq.request_id] = {
            "request_id": seq.request_id,
            "queue_depth_at_enqueue": seq.queue_depth_at_enqueue,
            "prompt_tokens": seq.prompt_len,
            "completion_tokens": len(seq.generated_token_ids),
            "cached_prefix_tokens": seq.cached_prefix_tokens,
            "preemptions": seq.preemptions,
            "queue_wait_ms": queue_wait_ms,
            "prefill_ms": prefill_ms,
            "decode_ms": decode_ms,
            "server_p95_itl_ms": p95_itl_ms,
            "server_max_itl_ms": max_itl_ms,
            "status": status,
        }

    def snapshot(self) -> dict[str, Any]:
        kv_stats = self.scheduler.kv_manager.stats()
        return {
            "backend": f"{self.runner.name}:{self.config.policy}",
            "model": self.runner.model_id,
            "policy": self.config.policy,
            "queue_depth": len(self.scheduler.waiting),
            "running": len(self.scheduler.running),
            "peak_concurrency": self.peak_concurrency,
            "completed": self.completed,
            "cancelled": self.cancelled,
            "preemptions": self.scheduler.total_preemptions,
            "peak_vram_gb": self.runner.peak_vram_gb(),
            "kv_stats": asdict(kv_stats),
            "request_records": self._records,
            "recent_frames": list(self._trace)[-20:],
        }

    def trace_frames(self) -> list[dict[str, Any]]:
        return list(self._trace)

    async def _step_loop(self) -> None:
        while True:
            if not self.scheduler.has_unfinished():
                self._wake_event.clear()
                await self._wake_event.wait()
                continue

            plan = self.scheduler.schedule()
            if not plan.scheduled:
                await asyncio.sleep(0.002)
                continue

            t0 = time.perf_counter()
            next_tokens = await self.runner.execute_step(plan, self.scheduler.kv_manager)
            step_ms = (time.perf_counter() - t0) * 1000.0

            finished = self.scheduler.commit_step(
                plan,
                next_tokens,
                eos_token_id=self.runner.eos_token_id,
            )

            # Push newly emitted tokens to streaming HTTP queues immediately.
            for req_id, tok_id in next_tokens.items():
                q = self._token_queues.get(req_id)
                seq = self._seq_by_id.get(req_id)
                if q is not None and seq is not None:
                    prev = self._decoded_text.get(req_id, "")
                    delta, updated = self.runner.decode_incremental(seq.generated_token_ids, prev)
                    self._decoded_text[req_id] = updated
                    q.put_nowait((tok_id, delta))

            finished_ids: list[str] = []
            for seq in finished:
                finished_ids.append(seq.request_id)
                self.completed += 1
                self.in_flight = max(0, self.in_flight - 1)
                self._save_record(seq, status="ok")
                q = self._token_queues.pop(seq.request_id, None)
                if q is not None:
                    q.put_nowait(None)
                self._decoded_text.pop(seq.request_id, None)
                self._seq_by_id.pop(seq.request_id, None)

            kv_stats = self.scheduler.kv_manager.stats()
            frame = asdict(
                StepTelemetryFrame(
                    step_id=plan.step_id,
                    ts_s=round(time.perf_counter(), 6),
                    step_ms=round(step_ms, 2),
                    policy=self.config.policy,
                    waiting=len(self.scheduler.waiting),
                    running=len(self.scheduler.running),
                    prefill_tokens=plan.prefill_tokens,
                    decode_tokens=plan.decode_tokens,
                    prefix_hit_tokens=plan.prefix_hit_tokens,
                    admitted=plan.admitted_ids,
                    preempted=plan.preempted_ids,
                    finished=finished_ids,
                    kv_active_blocks=kv_stats.active_blocks,
                    kv_cached_blocks=kv_stats.cached_evictable_blocks,
                    kv_free_blocks=kv_stats.free_blocks,
                    kv_utilization=kv_stats.utilization,
                    block_map=self.scheduler.kv_manager.block_map_snapshot(),
                )
            )
            self._trace.append(frame)
            for sub_q in list(self._ws_subscribers):
                if sub_q.full():
                    try:
                        sub_q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                sub_q.put_nowait(frame)

            # Yield to event loop so incoming HTTP arrivals & cancellations interleave cleanly.
            await asyncio.sleep(0)
