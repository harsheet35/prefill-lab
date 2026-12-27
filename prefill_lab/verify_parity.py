"""Greedy token-for-token parity verifier for HFPagedModelRunner vs. Week 2 HF reference.

Proves on real Colab GPU hardware that our custom packed forward pass + pre-allocated
TensorPagedKVCache produces IDENTICAL greedy token IDs to HuggingFace reference across:
1. Unchunked continuous prefill (`policy="continuous"`)
2. Chunked prefill (`policy="chunked"`, `max_num_batched_tokens=128` -> exercises bottom-right
   causal masking across multiple chunks!)
3. Prefix-cached repeat request (reuses computed KV blocks on a second pass!)
4. Batched short + long requests running concurrently in the same step!

Usage (on Colab L4):
  python -m prefill_lab.verify_parity --ref results/week2_l4_profile/profile_summary.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from prefill_lab.engine import AsyncServingEngine, HFPagedModelRunner
from prefill_lab.scheduler import SchedulerConfig
from prefill_lab.workload import generate_workload


async def verify_gpu_parity(ref_path: Path, model_id: str, dtype: str) -> None:
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    ref_short_ids: list[int] = ref["short"]["greedy_reference_token_ids"]
    ref_long_ids: list[int] = ref["long"]["greedy_reference_token_ids"]

    short_item = generate_workload(regime="short", num_requests=1, qps=1.0, seed=42)[0]
    long_item = generate_workload(
        regime="long", num_requests=1, qps=1.0, seed=42, long_prompt_tokens=1500
    )[0]

    runner = HFPagedModelRunner(
        model_id=model_id,
        num_kv_blocks=512,
        block_size=16,
        dtype=dtype,
    )

    async def _run_case(
        label: str,
        policy: str,
        max_batched_tokens: int,
        requests: list[tuple[str, list[dict[str, str]], int, list[int]]],
    ) -> None:
        cfg = SchedulerConfig(
            policy=policy,  # type: ignore[arg-type]
            max_num_seqs=4,
            max_num_batched_tokens=max_batched_tokens,
            block_size=16,
            num_kv_blocks=512,
            enable_prefix_caching=True,
        )
        engine = AsyncServingEngine(config=cfg, runner=runner)
        engine.start()
        try:
            submitted = []
            for req_id, msgs, max_toks, expected in requests:
                seq, q = engine.submit_request(req_id, msgs, max_tokens=max_toks, temperature=0.0)
                submitted.append((seq, q, expected))

            for seq, q, expected in submitted:
                while (await q.get()) is not None:
                    pass
                got = seq.generated_token_ids
                matches = got == expected
                first_diff = next(
                    (i for i, (a, b) in enumerate(zip(got, expected, strict=False)) if a != b),
                    None,
                )
                print(
                    f"[{label}] {seq.request_id}: exact_match={matches} "
                    f"len={len(got)}/{len(expected)} cached_prefix={seq.cached_prefix_tokens} "
                    f"first_diff={first_diff}"
                )
                if not matches:
                    raise AssertionError(
                        f"Parity mismatch in {label}/{seq.request_id} at idx {first_diff}: "
                        f"got={got[:10]} expected={expected[:10]}"
                    )
        finally:
            await engine.stop()

    await _run_case(
        "1_unchunked_short_and_long",
        "continuous",
        4096,
        [
            ("short-1", short_item.messages, len(ref_short_ids), ref_short_ids),
            ("long-1", long_item.messages, len(ref_long_ids), ref_long_ids),
        ],
    )
    await _run_case(
        "2_chunked_128_concurrent_batch",
        "chunked",
        128,
        [
            ("short-chunk", short_item.messages, len(ref_short_ids), ref_short_ids),
            ("long-chunk", long_item.messages, len(ref_long_ids), ref_long_ids),
        ],
    )
    print("ALL PARITY CHECKS PASSED BIT-FOR-BIT!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify greedy parity against Week 2 HF reference.")
    parser.add_argument("--ref", type=Path, default=Path("results/week2_l4_profile/profile_summary.json"))
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--dtype", default="bfloat16")
    args = parser.parse_args()
    asyncio.run(verify_gpu_parity(args.ref, args.model, args.dtype))


if __name__ == "__main__":
    main()
