# Prefill Lab vs vLLM V1 on an NVIDIA L4

At two offered requests per second, vLLM delivered 2.71 times as many output tokens per second. Prefill Lab spent 10.3 times as long per output token after the first. These figures compare the medians of three runs.

| Engine and repeat | Output tokens/s | Short p95 first token (ms) | Long p95 first token (ms) | Median time per output token (ms) | Passed both targets |
|---|---:|---:|---:|---:|---:|
| Prefill Lab 1 | 47.46 | 13,820 | 10,204 | 278.08 | 0/24 |
| Prefill Lab 2 | 48.46 | 13,798 | 9,799 | 274.48 | 0/24 |
| Prefill Lab 3 | 49.17 | 11,962 | 9,342 | 268.13 | 0/24 |
| vLLM 1 | 131.22 | 96 | 444 | 26.57 | 24/24 |
| vLLM 2 | 131.40 | 85 | 87 | 26.50 | 24/24 |
| vLLM 3 | 131.25 | 88 | 89 | 26.54 | 24/24 |

## What delayed short prompts?

In the first repeat, the last short request (`req-0023`) took 14.285 seconds to start streaming on Prefill Lab. It waited 13.998 seconds for the scheduler and spent 0.273 seconds from first scheduling to first token. Queueing accounts for 98% of that wait. The equivalent vLLM request started in under 0.12 seconds.

Even the fastest Prefill Lab request averaged 155.67 ms per output token after the first. All 72 missed the 60 ms target. Of those, 47 passed the separate first-token target of 1,500 ms. Prioritize a decode profile at fixed batch sizes before tuning the prefill budget. This comparison does not isolate individual kernel costs.

## Controls and limits

- Both servers ran sequentially on one Colab L4 with Qwen2.5-3B-Instruct BF16, greedy decoding, 16 sequences, 256 tokens per scheduler step and prefix caching. Both used 1,024 blocks of 16 tokens. See [launch settings](week6_vllm_showdown/config.json) and [live vLLM cache metrics](week6_vllm_showdown/cache.txt).
- Each engine received four warmups followed by three repeats of the same 16 short and eight long synthetic requests. Seed 42. Later repeats could reuse cached prefixes. Treat these as repeated measurements of one trace. The p95 estimates use small samples.
- All 144 measured requests completed. Trace hashes, request IDs, input token counts, arrival schedules and generation limits matched. Prefill Lab generated 73 tokens instead of 96 for Hindi request `req-0002` in repeat 3. The first two repeats matched output lengths. The benchmark did not compare response content.
- Throughput includes idle time and draining the queue. This single offered load cannot establish maximum throughput. Cost estimates in the CSV assume $0.45 per GPU-hour. Prefill Lab had zero qualifying tokens, so its qualifying cost is undefined.
- Source commit `b9a1f4d`. All six summaries report `git_dirty=true`. A separate clean checkout reproduced this flag from the untracked `build/` directory created by package installation. The remote working tree diff was not retained.
- [Request logs and summaries](week6_vllm_showdown/) · [Comparison CSV](week6_vllm_showdown/comparison.csv) · [Reproduction notebook](../notebooks/03_week5_6_triton_and_vllm_v1.ipynb)
