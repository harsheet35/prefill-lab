# CUDA Graph replay on NVIDIA L4

Capturing the model forward pass closed **94% of the remaining batch-16 decode latency gap** to vLLM. The gain was smaller in serving. With 8 requests/s, CUDA Graphs closed **18% of the output throughput gap**. The server still spent substantial time in mixed prefill and decode steps and between calls to the model.

## Fixed-batch decoding

| Active sequences | Eager Triton | Graph replay | vLLM V1 | Gap closed |
|---:|---:|---:|---:|---:|
| 1 | 39.170 ms | 26.975 ms | 26.545 ms | 96.6% |
| 8 | 40.950 ms | 28.227 ms | 27.531 ms | 94.8% |
| 16 | 40.938 ms | 28.877 ms | 28.108 ms | 94.0% |

Gap closed measures the improvement from eager to replay divided by the original difference between eager and vLLM, using the same metric and workload. At batch 16 the gap fell from 12.83 ms to 0.77 ms.

The runner captures one forward pass for each batch size through 16 before serving. The cache pool is unused during capture. Each replay replaces input IDs, positions and the active page table. The kernel reads only positions through the current token. Sampling stays outside the graph. Prompt chunks, mixed steps and uncaptured sizes keep the eager path. The server serializes model execution, so each shape can reuse its buffers.

Capture and warmup took 3.57 seconds. Peak allocated memory reported by the server rose by about 0.047 GiB at both loads. This is allocated tensor memory, not total GPU reservation. The profiled batch-16 step had one graph launch and two regular CUDA runtime kernel launches. Summed GPU event time changed little, from 28.81 to 28.59 ms. That is consistent with reduced host launch overhead.

## HTTP serving

| Requests/s | Engine | Output tokens/s | Median ms per token | Short p95 to first token | Long p95 to first token | Passed |
|---:|---|---:|---:|---:|---:|---:|
| 2 | Eager Triton | 119.75 | 48.80 | 167 ms | 136 ms | 71/72 |
| 2 | Graph replay | 123.95 | 40.15 | 153 ms | 141 ms | 72/72 |
| 2 | vLLM V1 | 131.41 | 26.42 | 88 ms | 85 ms | 72/72 |
| 8 | Eager Triton | 225.98 | 56.36 | 5,724 ms | 3,368 ms | 59/144 |
| 8 | Graph replay | 254.18 | 50.45 | 4,475 ms | 2,643 ms | 89/144 |
| 8 | vLLM V1 | 379.31 | 28.52 | 979 ms | 308 ms | 144/144 |

All 432 measured requests completed. Passing required the first token within 1,500 ms and subsequent tokens averaging at most 60 ms. Each entry except pass counts is a median of three run statistics. The two traces use different seeds and request counts. Compare engines within each load. Output totals differ under natural stopping, so the HTTP runs are not an exact-output test.

Throughput grew 3.5% at 2 requests/s and 12.5% at 8 requests/s. Replay closed 36.0% and 18.4% of the respective throughput gaps. The corresponding fractions for median time per output token were 38.7% and 21.3%. At low load, long-request p95 increased slightly. The first repeat alone had long p95 of 874 ms eager, 862 ms replay and 435 ms vLLM. Later repeats could reuse cached prefixes.

## Separate high-load trace

Fresh servers each handled four warmups followed by the 48-request trace once. These two diagnostic runs are excluded from the table above.

| Timed component | Eager Triton | Graph replay |
|---|---:|---:|
| Decode-only steps | 225 steps, 9.20 s | 224 steps, 7.48 s |
| Mixed steps | 62 steps, 4.73 s | 63 steps, 4.84 s |
| Prompt-only step | 0.06 s | 0.06 s |
| Between measured calls | 2.72 s | 2.69 s |

The graph run spent 39% of measured model time on mixed steps. Median full-batch decode was 34.74 ms on this trace compared with 28.88 ms on the short, fixed-context test. Time between calls is the interval from the start of the first step through the end of the last minus summed model execution. It includes scheduling, emission, telemetry and any idle gaps. The trace does not separate their costs. Profile mixed steps and time these host operations individually before assuming graph replay can remove the rest.

## Correctness and controls

- Replay matched all 600 generated IDs across three fixed batches. The [logit comparison](graphs_l4/parity.json) used identical histories for 400 repeated-token positions, 768 mixed positions and 152 positions in a shrinking batch. All logits matched exactly. Of 1,320 positions, 1,114 used replay and 206 used the eager path. Every size from 1 through 16 replayed. Each parity row records step, request, both IDs, two margins, maximum logit difference, reference runner-up ID, decode tokens, prefill tokens and replay status.
- The comparison baseline is the previous Triton path. Its [earlier numerical differences](decode_l4_report.md) from PyTorch attention remain. These tests do not establish equivalent generated content across different arrival schedules or vLLM.
- Qwen2.5-3B-Instruct BF16, one L4, vLLM 0.36.0. Offline runs used 128-token prompts, five warmups, 18 timed synchronized steps and a separate profiler step. vLLM admitted the 16 prompts together using a 2,048-token prefill limit and synchronous scheduling. Timings exclude prefill.
- HTTP servers ran sequentially in the order eager, graph, vLLM. Each used 16 sequences, 256 tokens per step, 1,024 blocks of 16 tokens and prefix caching. Each server ran four warmups, then three repeats of 24 requests at 2 requests/s (seed 42), then three repeats of 48 at 8 requests/s (seed 73). Arrival schedules, workload hashes, generation limits and prompt token counts matched within each load. Dollar estimates use an illustrative $0.45 per GPU-hour.
- [Source hashes](graphs_l4/source.json), [launch settings](graphs_l4/config.json), [offline profiles](graphs_l4/), [2 requests/s](graphs_l4/comparison.csv), [8 requests/s](graphs_l4/higher_load/comparison.csv), [step traces](graphs_l4/trace/). The Colab checkouts applied local patches to b9a1f4d. The hashes identify the tested graph sources.
