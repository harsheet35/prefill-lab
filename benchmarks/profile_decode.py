"""Profile warmed, fixed-batch greedy decode on one GPU, excluding HTTP and prefill."""

import argparse
import json
import os
import statistics
import time
from collections import Counter
from pathlib import Path

import torch

from prefill_lab.engine import HFPagedModelRunner
from prefill_lab.scheduler import ScheduledTokenChunk, SequenceState


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("output", type=Path)
    parser.add_argument("--vllm", action="store_true")
    args = parser.parse_args()
    if args.vllm:
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        from vllm import LLM, SamplingParams

        engine = LLM(
            model=args.model,
            dtype="bfloat16",
            max_model_len=8192,
            max_num_seqs=16,
            # Admit all 16 prompts together so every measured sequence has the same age.
            max_num_batched_tokens=2048,
            block_size=16,
            num_gpu_blocks_override=1024,
            enable_prefix_caching=True,
            enable_chunked_prefill=True,
            generation_config="vllm",
            async_scheduling=False,
        ).llm_engine
    else:
        runner = HFPagedModelRunner(args.model, num_kv_blocks=1024)
        started = time.perf_counter()
        runner.capture_decode_graphs(16)
        capture_s = time.perf_counter() - started

    report = {}
    if not args.vllm:
        report["capture_s"] = capture_s
        report["graph_batches"] = sorted(runner._decode_graphs)
        report["allocated_mb"] = torch.cuda.memory_allocated() / 2**20
    for batch in (1, 8, 16):
        sequences = [
            SequenceState(
                f"{batch}-{i}",
                [1000 + batch * 16 + i] * 128,
                32,
                block_table=list(range(i * 10, i * 10 + 10)),
            )
            for i in range(batch)
        ]
        if args.vllm:
            for seq in sequences:
                engine.add_request(
                    seq.request_id,
                    {"prompt_token_ids": seq.prompt_token_ids},
                    SamplingParams(temperature=0, max_tokens=32, ignore_eos=True, detokenize=False),
                )
            first = engine.step()
            assert len(first) == batch
        else:
            tokens = {}
            for start in range(0, batch, 2):
                tokens.update(
                    runner._forward_packed(
                        [
                            ScheduledTokenChunk(s, 0, s.prompt_token_ids, True, True)
                            for s in sequences[start : start + 2]
                        ]
                    )
                )

        timings = []
        emitted = []
        for index in range(24):
            profile = index == 23 and batch == 16
            if profile:
                profiler = torch.profiler.profile()
                profiler.start()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            if args.vllm:
                out = engine.step()
                assert len(out) == batch
                tokens = {o.request_id: o.outputs[0].token_ids[-1] for o in out}
            else:
                tokens = runner._forward_packed(
                    [
                        ScheduledTokenChunk(s, 128 + index, [tokens[s.request_id]], False, True)
                        for s in sequences
                    ]
                )
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - t0) * 1000
            emitted.append([tokens[s.request_id] for s in sequences])
            if 5 <= index < 23:
                timings.append(elapsed)
            if profile:
                profiler.stop()
                gpu = Counter()
                calls = Counter()
                for event in profiler.events():
                    if event.device_type == torch.autograd.DeviceType.CUDA:
                        gpu[event.name] += event.device_time_total / 1000
                        calls[event.name] += 1
                report["gpu"] = {
                    "sum_ms": sum(gpu.values()),
                    "count": calls.total(),
                    "kernels": [(k, calls[k], v) for k, v in gpu.most_common()],
                }
                report["cpu"] = [
                    (e.key, e.count, e.self_cpu_time_total / 1000)
                    for e in sorted(profiler.key_averages(), key=lambda e: -e.self_cpu_time_total)[
                        :35
                    ]
                ]
        if args.vllm:
            while engine.has_unfinished_requests():
                engine.step()
        report[batch] = {"median_ms": statistics.median(timings), "ms": timings, "tokens": emitted}
        print("batch", batch, "ms", report[batch]["median_ms"], flush=True)
        if not args.vllm:
            report[batch]["replays"] = runner.graph_replays
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
