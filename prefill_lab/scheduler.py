"""Iteration-level scheduler supporting FIFO, Continuous Batching, and Chunked Prefill.

Policies (controlled by `SchedulerConfig.policy`):
- `fifo`:       At most 1 active sequence at a time (reproduces Week 1-2 baseline).
- `continuous`: Iteration-level batching (Orca-style). New prompts run full prefill in
                one step while running decode sequences wait for that prefill step to finish.
- `chunked`:    Continuous batching + Chunked Prefill (Sarathi-Serve / vLLM V1 style).
                Every step obeys a strict `max_num_batched_tokens` budget:
                1) Running decode sequences consume 1 token each first (protecting ITL!).
                2) Remaining token budget slices waiting/in-progress prefills into bounded
                   chunks so long prompts never stall active decode turns.

Memory pressure handling:
- If a running decode sequence needs a new KV block and the pool is full, the scheduler
  preempts the most recently admitted running request (LIFO recompute eviction), frees
  its KV blocks, and re-queues it at the front of `waiting`.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Literal

from prefill_lab.kv_cache import PagedKVBlockManager

SchedulingPolicy = Literal["fifo", "continuous", "chunked"]
SequenceStatus = Literal["waiting", "prefilling", "decoding", "finished", "cancelled"]


@dataclass
class SchedulerConfig:
    policy: SchedulingPolicy = "chunked"
    max_num_seqs: int = 16
    max_num_batched_tokens: int = 256
    block_size: int = 16
    num_kv_blocks: int = 256
    enable_prefix_caching: bool = True


@dataclass
class SequenceState:
    request_id: str
    prompt_token_ids: list[int]
    max_tokens: int
    temperature: float = 0.0
    arrival_s: float = field(default_factory=time.perf_counter)
    queue_depth_at_enqueue: int = 0

    status: SequenceStatus = "waiting"
    block_table: list[int] = field(default_factory=list)
    num_computed_tokens: int = 0  # prompt + generated tokens already in KV cache
    cached_prefix_tokens: int = 0
    generated_token_ids: list[int] = field(default_factory=list)
    token_emit_times_s: list[float] = field(default_factory=list)
    preemptions: int = 0

    first_scheduled_s: float | None = None
    first_token_s: float | None = None
    finished_s: float | None = None

    @property
    def prompt_len(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def total_len(self) -> int:
        return len(self.prompt_token_ids) + len(self.generated_token_ids)

    @property
    def remaining_prefill_tokens(self) -> int:
        return max(0, self.prompt_len - self.num_computed_tokens)

    @property
    def is_prefill_complete(self) -> bool:
        return self.num_computed_tokens >= self.prompt_len


@dataclass
class ScheduledTokenChunk:
    seq: SequenceState
    start_pos: int
    token_ids: list[int]
    is_prefill: bool
    emits_next_token: bool  # True if this chunk reaches the end of prompt (prefill) or is decode


@dataclass
class SchedulerStepPlan:
    step_id: int
    scheduled: list[ScheduledTokenChunk]
    preempted_ids: list[str]
    admitted_ids: list[str]
    prefix_hit_tokens: int
    total_batched_tokens: int
    prefill_tokens: int
    decode_tokens: int
    waiting_count: int
    running_count: int


class InferenceScheduler:
    """Deterministic, inspectable iteration-level scheduler."""

    def __init__(self, config: SchedulerConfig) -> None:
        self.config = config
        self.kv_manager = PagedKVBlockManager(
            num_blocks=config.num_kv_blocks,
            block_size=config.block_size,
            enable_prefix_caching=config.enable_prefix_caching,
        )
        self.waiting: deque[SequenceState] = deque()
        self.running: list[SequenceState] = []
        self.step_id = 0
        self.total_preemptions = 0

    def add_request(self, seq: SequenceState) -> None:
        seq.queue_depth_at_enqueue = len(self.waiting) + len(self.running)
        seq.status = "waiting"
        self.waiting.append(seq)

    def cancel_request(self, request_id: str) -> SequenceState | None:
        """Cancel a waiting or running request and immediately release its KV blocks."""
        for idx, seq in enumerate(self.waiting):
            if seq.request_id == request_id:
                del self.waiting[idx]
                seq.status = "cancelled"
                seq.finished_s = time.perf_counter()
                return seq

        for idx, seq in enumerate(self.running):
            if seq.request_id == request_id:
                self.running.pop(idx)
                self.kv_manager.free_sequence(seq.block_table)
                seq.status = "cancelled"
                seq.finished_s = time.perf_counter()
                return seq
        return None

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)

    def _preempt_victim(self, exclude_id: str) -> SequenceState | None:
        """Recompute-preempt the newest running request (LIFO) to free KV blocks."""
        for idx in range(len(self.running) - 1, -1, -1):
            victim = self.running[idx]
            if victim.request_id == exclude_id:
                continue
            self.running.pop(idx)
            self.kv_manager.free_sequence(victim.block_table)
            victim.num_computed_tokens = 0
            victim.cached_prefix_tokens = 0
            victim.preemptions += 1
            victim.status = "waiting"
            # Preserve already-generated tokens as part of prompt prefix on recompute.
            if victim.generated_token_ids:
                victim.prompt_token_ids = victim.prompt_token_ids + victim.generated_token_ids
                victim.generated_token_ids = []
            self.waiting.appendleft(victim)
            self.total_preemptions += 1
            return victim
        return None

    def schedule(self) -> SchedulerStepPlan:
        """Select the exact token chunks to execute in this forward pass."""
        self.step_id += 1
        now = time.perf_counter()
        scheduled: list[ScheduledTokenChunk] = []
        preempted_ids: list[str] = []
        admitted_ids: list[str] = []
        prefix_hit_tokens = 0

        max_seqs = 1 if self.config.policy == "fifo" else self.config.max_num_seqs
        token_budget = (
            10**9 if self.config.policy in ("fifo", "continuous") else self.config.max_num_batched_tokens
        )

        # ------------------------------------------------------------------
        # Phase 1: Schedule running DECODE sequences first (protects ITL!)
        # ------------------------------------------------------------------
        # Under `continuous`, if a waiting prompt will run a full prefill, standard
        # prefill-prioritizing schedulers pause decode for that step; under `chunked`,
        # decode ALWAYS runs first and remaining token budget goes to prefill chunks.
        running_decodes = [s for s in self.running if s.is_prefill_complete]
        running_prefills = [s for s in self.running if not s.is_prefill_complete]

        run_prefill_exclusively = (
            self.config.policy == "continuous"
            and bool(self.waiting)
            and len(self.running) < max_seqs
        )

        if not run_prefill_exclusively:
            for seq in list(running_decodes):
                if seq not in self.running:
                    continue
                if token_budget < 1:
                    break
                # Reserve a KV slot for the next decode token (preempt LIFO if OOM).
                while not self.kv_manager.can_append_token(seq.num_computed_tokens):
                    victim = self._preempt_victim(exclude_id=seq.request_id)
                    if victim is None:
                        break
                    preempted_ids.append(victim.request_id)
                if not self.kv_manager.can_append_token(seq.num_computed_tokens):
                    break

                self.kv_manager.append_token_slot(seq.block_table, seq.num_computed_tokens)
                last_token = (
                    seq.generated_token_ids[-1]
                    if seq.generated_token_ids
                    else seq.prompt_token_ids[-1]
                )
                scheduled.append(
                    ScheduledTokenChunk(
                        seq=seq,
                        start_pos=seq.num_computed_tokens,
                        token_ids=[last_token],
                        is_prefill=False,
                        emits_next_token=True,
                    )
                )
                token_budget -= 1

        # ------------------------------------------------------------------
        # Phase 2: Continue any in-progress chunked prefills
        # ------------------------------------------------------------------
        for seq in running_prefills:
            if token_budget <= 0:
                break
            rem = seq.remaining_prefill_tokens
            take = min(rem, token_budget)
            start = seq.num_computed_tokens
            end = start + take
            scheduled.append(
                ScheduledTokenChunk(
                    seq=seq,
                    start_pos=start,
                    token_ids=seq.prompt_token_ids[start:end],
                    is_prefill=True,
                    emits_next_token=(end == seq.prompt_len),
                )
            )
            token_budget -= take

        # ------------------------------------------------------------------
        # Phase 3: Admit waiting requests while slot + KV + token budgets allow
        # ------------------------------------------------------------------
        while self.waiting and len(self.running) < max_seqs and token_budget > 0:
            candidate = self.waiting[0]
            if not self.kv_manager.can_allocate_prompt(candidate.prompt_token_ids):
                break

            self.waiting.popleft()
            alloc = self.kv_manager.allocate_prompt(candidate.prompt_token_ids)
            candidate.block_table = alloc.block_table
            candidate.cached_prefix_tokens = alloc.cached_prefix_tokens
            candidate.num_computed_tokens = alloc.cached_prefix_tokens
            candidate.status = "prefilling"
            if candidate.first_scheduled_s is None:
                candidate.first_scheduled_s = now
            self.running.append(candidate)
            admitted_ids.append(candidate.request_id)
            prefix_hit_tokens += alloc.cached_prefix_tokens

            rem = candidate.remaining_prefill_tokens
            take = rem if self.config.policy in ("fifo", "continuous") else min(rem, token_budget)
            start = candidate.num_computed_tokens
            end = start + take
            scheduled.append(
                ScheduledTokenChunk(
                    seq=candidate,
                    start_pos=start,
                    token_ids=candidate.prompt_token_ids[start:end],
                    is_prefill=True,
                    emits_next_token=(end == candidate.prompt_len),
                )
            )
            token_budget -= take

            # Under `continuous`, admit at most 1 prefill per step so decode resumes next step.
            if self.config.policy in ("fifo", "continuous"):
                break

        prefill_toks = sum(len(c.token_ids) for c in scheduled if c.is_prefill)
        decode_toks = sum(len(c.token_ids) for c in scheduled if not c.is_prefill)
        return SchedulerStepPlan(
            step_id=self.step_id,
            scheduled=scheduled,
            preempted_ids=preempted_ids,
            admitted_ids=admitted_ids,
            prefix_hit_tokens=prefix_hit_tokens,
            total_batched_tokens=prefill_toks + decode_toks,
            prefill_tokens=prefill_toks,
            decode_tokens=decode_toks,
            waiting_count=len(self.waiting),
            running_count=len(self.running),
        )

    def commit_step(
        self,
        plan: SchedulerStepPlan,
        next_tokens: dict[str, int],
        eos_token_id: int | None = None,
    ) -> list[SequenceState]:
        """Advance sequence pointers after model execution and free completed sequences."""
        now = time.perf_counter()
        finished: list[SequenceState] = []

        for chunk in plan.scheduled:
            seq = chunk.seq
            if seq.status == "cancelled":
                continue

            seq.num_computed_tokens += len(chunk.token_ids)
            all_tokens = seq.prompt_token_ids + seq.generated_token_ids
            self.kv_manager.mark_tokens_computed(
                seq.block_table,
                all_tokens,
                seq.num_computed_tokens,
            )

            if chunk.emits_next_token and seq.request_id in next_tokens:
                tok_id = next_tokens[seq.request_id]
                if seq.first_token_s is None:
                    seq.first_token_s = now
                seq.generated_token_ids.append(tok_id)
                seq.token_emit_times_s.append(now)
                seq.status = "decoding"

                hit_eos = eos_token_id is not None and tok_id == eos_token_id
                hit_limit = len(seq.generated_token_ids) >= seq.max_tokens
                if hit_eos or hit_limit:
                    seq.status = "finished"
                    seq.finished_s = now
                    if seq in self.running:
                        self.running.remove(seq)
                    self.kv_manager.free_sequence(seq.block_table)
                    finished.append(seq)

        return finished
