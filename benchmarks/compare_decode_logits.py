"""Compare logits using identical token histories.

Run with a model path, the eager Triton checkout and an output JSON path.
Both runners follow the reference predictions, including when greedy IDs differ.
"""

import importlib.util
import json
import sys
from pathlib import Path

from prefill_lab.engine import HFPagedModelRunner
from prefill_lab.scheduler import InferenceScheduler, SchedulerConfig, SequenceState
from prefill_lab.workload import generate_workload


def main():
    model, reference, output = sys.argv[1:]
    spec = importlib.util.spec_from_file_location(
        "original", Path(reference) / "prefill_lab/engine.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["original"] = module
    spec.loader.exec_module(module)
    base = module.HFPagedModelRunner(model, num_kv_blocks=1024)
    new = HFPagedModelRunner(model, num_kv_blocks=1024)
    new.capture_decode_graphs(16)
    predictions = []

    def record(_module, _inputs, logits):
        predictions.append(logits.detach())

    base.model.lm_head.register_forward_hook(record)
    new.model.lm_head.register_forward_hook(record)
    results = {}
    replayed_batches = set()
    for case in ["repeated", "mixed", "shrinking"]:
        scheduler = InferenceScheduler(
            SchedulerConfig(
                policy="chunked",
                max_num_seqs=16,
                max_num_batched_tokens=256 if case == "mixed" else 2048,
                num_kv_blocks=1024,
            )
        )
        if case == "mixed":
            prompts = [
                base.encode_messages(w.messages)
                for w in generate_workload(regime="mixed", num_requests=24, qps=2.0, seed=42)
            ]
            limits = [32] * len(prompts)
        elif case == "shrinking":
            prompts = [[3000 + i] * (15 + i * 7) for i in range(16)]
            limits = list(range(2, 18))
        else:
            prompts = [[1256 + i] * 128 for i in range(16)]
            limits = [25] * len(prompts)
        for i, (prompt, limit) in enumerate(zip(prompts, limits, strict=True)):
            scheduler.add_request(SequenceState(str(i), prompt, limit))
        rows = []
        while scheduler.has_unfinished():
            plan = scheduler.schedule()
            assert plan.scheduled
            predictions.clear()
            expected = base._forward_packed(plan.scheduled)
            before = new.graph_replays
            actual = new._forward_packed(plan.scheduled)
            replayed = new.graph_replays > before
            assert replayed == (plan.prefill_tokens == 0)
            if replayed:
                # CUDA replay bypasses Python forward hooks.
                replayed_batches.add(plan.decode_tokens)
                predictions.append(new._decode_graphs[plan.decode_tokens].logits)
            assert expected.keys() == actual.keys()
            if expected:
                a, b = [x.float() for x in predictions]
                val, ids = a.topk(2, dim=-1)
                delta = (a - b).abs().amax(1)
                for j, key in enumerate(expected):
                    rows.append(
                        [
                            plan.step_id,
                            key,
                            expected[key],
                            actual[key],
                            float(val[j, 0] - val[j, 1]),
                            float(b[j, actual[key]] - b[j, expected[key]]),
                            float(delta[j]),
                            int(ids[j, 1]),
                            plan.decode_tokens,
                            plan.prefill_tokens,
                            replayed,
                        ]
                    )
            scheduler.commit_step(plan, expected)
        results[case] = rows
        mismatches = [r for r in rows if r[2] != r[3]]
        print(case, len(rows), len(mismatches), mismatches[:3], flush=True)
        Path(output).write_text(json.dumps(results))
        assert not mismatches and all(row[6] == 0 for row in rows)
    assert replayed_batches == set(range(1, 17))


if __name__ == "__main__":
    main()
