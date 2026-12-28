"""Week 3 deterministic CPU tests (0 GPU credits) for Paged KV, Prefix Caching,
Preemption, Cancellation, and FIFO vs. Continuous vs. Chunked Prefill tradeoffs.
"""

from __future__ import annotations

import asyncio

import httpx
import pytest

from benchmarks.bench_serve import run_benchmark
from prefill_lab.engine import AsyncServingEngine, MockBatchRunner
from prefill_lab.kv_cache import PagedKVBlockManager
from prefill_lab.scheduler import InferenceScheduler, SchedulerConfig, SequenceState
from prefill_lab.server_engine import create_engine_app


def test_paged_kv_prefix_cache_refcount_and_lru_eviction() -> None:
    mgr = PagedKVBlockManager(num_blocks=6, block_size=4, enable_prefix_caching=True)

    # Prompt A: 10 tokens -> 3 blocks (2 full blocks of 4 + 1 partial of 2)
    prompt_a = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    alloc_a = mgr.allocate_prompt(prompt_a)
    assert alloc_a.cached_prefix_tokens == 0
    assert len(alloc_a.block_table) == 3

    # CRITICAL INVARIANT: before tokens are computed, a second identical prompt must NOT hit cache!
    matched_before_compute, _ = mgr.match_prefix(prompt_a)
    assert matched_before_compute == []

    # Mark only first 4 tokens computed (chunked prefill partial progress) -> only block 0 publishable!
    mgr.mark_tokens_computed(alloc_a.block_table, prompt_a, num_computed_tokens=4)
    matched_partial, _ = mgr.match_prefix(prompt_a)
    assert len(matched_partial) == 1

    # Mark all 10 tokens computed -> both full blocks (8 tokens) become cache hits!
    mgr.mark_tokens_computed(alloc_a.block_table, prompt_a, num_computed_tokens=10)

    # Prompt B shares first 8 tokens, diverges on last 2
    prompt_b = [1, 2, 3, 4, 5, 6, 7, 8, 99, 100]
    alloc_b = mgr.allocate_prompt(prompt_b)
    assert alloc_b.cached_prefix_tokens == 8
    assert alloc_b.newly_allocated_blocks == 1
    assert alloc_b.block_table[:2] == alloc_a.block_table[:2]
    assert mgr.blocks[alloc_a.block_table[0]].ref_count == 2

    # Free A and B -> full blocks move to evictable LRU; partial blocks return to free pool
    mgr.free_sequence(alloc_a.block_table)
    mgr.free_sequence(alloc_b.block_table)
    st = mgr.stats()
    assert st.active_blocks == 0
    assert st.cached_evictable_blocks == 2
    assert st.free_blocks == 4

    # Allocate a brand-new 24-token prompt (6 blocks) -> must evict both LRU cached blocks cleanly
    prompt_c = list(range(200, 224))
    alloc_c = mgr.allocate_prompt(prompt_c)
    assert alloc_c.evicted_blocks == 2
    assert mgr.stats().evictions == 2
    assert mgr.stats().active_blocks == 6
    mgr.free_sequence(alloc_c.block_table)
    assert mgr.stats().active_blocks == 0
    assert mgr.stats().free_blocks == 6


def test_scheduler_preemption_under_memory_pressure_and_zero_block_leaks() -> None:
    # Tight KV pool: only 4 blocks * 4 tokens = 16 token slots total.
    cfg = SchedulerConfig(
        policy="chunked",
        max_num_seqs=4,
        max_num_batched_tokens=32,
        block_size=4,
        num_kv_blocks=4,
        enable_prefix_caching=False,
    )
    sched = InferenceScheduler(cfg)
    # Two sequences each needing 2 blocks initially (4 blocks total -> pool 100% full!).
    s1 = SequenceState(request_id="r1", prompt_token_ids=[1, 2, 3, 4, 5, 6, 7, 8], max_tokens=2)
    s2 = SequenceState(request_id="r2", prompt_token_ids=[11, 12, 13, 14, 15, 16, 17, 18], max_tokens=2)
    sched.add_request(s1)
    sched.add_request(s2)

    # Step 1: Both prompts prefill (fills all 4 blocks).
    p1 = sched.schedule()
    assert len(p1.admitted_ids) == 2
    sched.commit_step(p1, {"r1": 101, "r2": 201})

    # Step 2: r1 needs a 3rd block (pos=8) -> pool full -> r2 MUST be preempted LIFO!
    p2 = sched.schedule()
    assert "r2" in p2.preempted_ids
    assert sched.total_preemptions == 1
    sched.commit_step(p2, {"r1": 102})
    assert s1.status == "finished"

    # Drain r2 cleanly after r1 frees its blocks
    steps = 0
    while sched.has_unfinished() and steps < 20:
        plan = sched.schedule()
        out = {c.seq.request_id: 300 + steps for c in plan.scheduled if c.emits_next_token}
        sched.commit_step(plan, out)
        steps += 1

    assert not sched.has_unfinished()
    assert s2.status == "finished"
    assert sched.kv_manager.stats().active_blocks == 0
    assert sched.kv_manager.stats().free_blocks == 4


def test_cancellation_releases_kv_blocks_immediately() -> None:
    cfg = SchedulerConfig(policy="chunked", block_size=4, num_kv_blocks=8, enable_prefix_caching=False)
    sched = InferenceScheduler(cfg)
    seq = SequenceState(request_id="cancel-me", prompt_token_ids=list(range(12)), max_tokens=20)
    sched.add_request(seq)
    plan = sched.schedule()
    assert sched.kv_manager.stats().active_blocks == 3
    sched.commit_step(plan, {"cancel-me": 42})

    cancelled = sched.cancel_request("cancel-me")
    assert cancelled is not None and cancelled.status == "cancelled"
    assert sched.kv_manager.stats().active_blocks == 0
    assert sched.kv_manager.stats().free_blocks == 8


@pytest.mark.asyncio
async def test_policy_showdown_chunked_beats_fifo_on_ttft_and_continuous_on_decode_jitter() -> None:
    """Proves our core thesis on identical synthetic multilingual mixed traffic (seed=42):
    1) Continuous & Chunked crush FIFO on throughput and short-turn p95 TTFT.
    2) Chunked crushes unchunked Continuous on p95 inter-chunk decode jitter (`icl_p95_ms`)
       when long prompts enter the queue!
    """

    async def _run_policy(policy: str) -> dict:
        cfg = SchedulerConfig(
            policy=policy,  # type: ignore[arg-type]
            max_num_seqs=16,
            max_num_batched_tokens=64,
            block_size=16,
            num_kv_blocks=512,
            enable_prefix_caching=True,
        )
        # Fast scaled mock preserving real L4 ratio: base 28ms + 0.14ms/prefill_tok
        runner = MockBatchRunner(
            base_weight_read_ms=28.0,
            prefill_ms_per_tok=0.14,
            kv_read_ms_per_tok=0.0005,
            time_scale=0.04,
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
                    qps=20.0,
                    seed=42,
                    ttft_slo_ms=200.0,
                    tpot_slo_ms=15.0,
                    gpu_usd_per_hr=0.45,
                    timeout_s=30.0,
                    warmup_requests=0,
                    client=client,
                )
                snap = (await client.get("/metrics/snapshot")).json()
                trace = (await client.get("/metrics/trace")).json()
                summary["_kv_stats"] = snap["kv_stats"]
                summary["_records"] = snap["request_records"]
                summary["_frames"] = trace["frames"]
                return summary
        finally:
            await engine.stop()
            await asyncio.sleep(0)

    s_fifo = await _run_policy("fifo")
    s_cont = await _run_policy("continuous")
    s_chunk = await _run_policy("chunked")

    assert s_fifo["failed"] == 0 and s_cont["failed"] == 0 and s_chunk["failed"] == 0

    # 1. Batching massively improves throughput & short-turn p95 TTFT over FIFO.
    assert s_chunk["output_tok_s"] > s_fifo["output_tok_s"] * 2.5
    assert s_chunk["by_class"]["short"]["ttft_p95_ms"] < s_fifo["by_class"]["short"]["ttft_p95_ms"] * 0.5

    # 2. Chunked prefill caps per-step prefill tokens and prevents long-prompt stalls during active decode!
    max_prefill_cont = max(f["prefill_tokens"] for f in s_cont["_frames"])
    max_prefill_chunk = max(f["prefill_tokens"] for f in s_chunk["_frames"])
    assert max_prefill_chunk <= 64 < max_prefill_cont

    max_step_cont = max(f["step_ms"] for f in s_cont["_frames"])
    max_step_chunk = max(f["step_ms"] for f in s_chunk["_frames"])
    assert max_step_chunk < max_step_cont

    max_itl_cont = max(
        r["server_max_itl_ms"]
        for r in s_cont["_records"].values()
        if r["server_max_itl_ms"] is not None
    )
    max_itl_chunk = max(
        r["server_max_itl_ms"]
        for r in s_chunk["_records"].values()
        if r["server_max_itl_ms"] is not None
    )
    assert max_itl_chunk < max_itl_cont

    # 3. Prefix caching actually fired across shared system prompts, and zero blocks leaked!
    assert s_chunk["_kv_stats"]["prefix_hits"] > 0
    assert s_chunk["_kv_stats"]["active_blocks"] == 0


@pytest.mark.asyncio
async def test_chunked_prefill_honest_tradeoff_hurts_isolated_long_prompt_ttft() -> None:
    """Documents the tradeoff: on an idle server (B=1) with one long prompt, chunked prefill
    splits prefill across multiple steps (re-reading weights per chunk), so isolated long TTFT
    is slower than unchunked continuous prefill."""

    async def _single_long(policy: str) -> float:
        cfg = SchedulerConfig(
            policy=policy,  # type: ignore[arg-type]
            max_num_seqs=4,
            max_num_batched_tokens=64,
            block_size=16,
            num_kv_blocks=256,
            enable_prefix_caching=False,
        )
        runner = MockBatchRunner(base_weight_read_ms=28.0, prefill_ms_per_tok=0.14, time_scale=0.05)
        engine = AsyncServingEngine(config=cfg, runner=runner)
        engine.start()
        app = create_engine_app(engine)
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "mock",
                        "messages": [{"role": "user", "content": "word " * 400}],
                        "max_tokens": 4,
                        "stream": False,
                    },
                    headers={"X-Request-Id": "solo-long"},
                )
                snap = (await client.get("/metrics/snapshot")).json()
                return float(snap["request_records"]["solo-long"]["prefill_ms"])
        finally:
            await engine.stop()
            await asyncio.sleep(0)

    prefill_cont = await _single_long("continuous")
    prefill_chunk = await _single_long("chunked")
    assert prefill_chunk > prefill_cont
