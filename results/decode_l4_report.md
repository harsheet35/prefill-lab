# Batched decoding on one NVIDIA L4

Prefill Lab went from 47.67 to 119.55 output tokens/s at two requests/s. No original request met both targets. With batched Triton attention, 71/72 passed. vLLM passed 72/72. The optimized path can change greedy token choices in BF16.

## Where time went

Each original step at batch 16 issued 16 attention calls per layer across 36 layers. Three small device uploads per sequence per layer supplied the cache write blocks, offsets and gather indices. The Python loop also dispatched KV head expansion and separate attention calls through PyTorch. A single profiled step recorded 1,731 host-to-device copies, 16 device-to-host copies and 1,747 CUDA stream synchronizations.

The new path builds a shared block table once per step, batches the cache writes, reads pages directly in Triton and transfers all greedy token IDs together. It recorded four host-to-device copies, one device-to-host copy and 36 paged attention launches. The original PyTorch path still handles prompt chunks, CPU execution, missing Triton and unsupported head dimensions.

| Implementation | Batch 1 | Batch 8 | Batch 16 | GPU activity sum, batch 16 |
|---|---:|---:|---:|---:|
| Original | 52.04 ms | 159.89 ms | 279.93 ms | 43.22 ms |
| Batched KV with PyTorch attention | 42.31 ms | 57.99 ms | 71.93 ms | 38.82 ms |
| Batched KV with Triton attention | 38.89 ms | 40.91 ms | 40.79 ms | 28.83 ms |
| vLLM V1 | 27.24 ms | 27.90 ms | 28.48 ms | 26.58 ms |

Batching KV work and greedy selection while retaining PyTorch attention cut 208 ms per batch-16 step. The Triton path cut another 31 ms. These are measured differences between variants. Profiling cannot assign an exact share of elapsed time to each operation.

The remaining batch-16 gap is 12.31 ms. The optimized profile shows 1,103 CUDA runtime kernel launches and 253 driver launches. vLLM used one CUDA Graph replay plus a small number of launches outside it. The two largest matrix multiplication categories summed to 25.54 ms on Prefill Lab and 25.26 ms on vLLM. The next experiment should isolate graph replay on repeated batch shapes. The profiler sums GPU event durations separately from wall-clock timing and cannot establish a predicted speedup.

## HTTP serving

| Implementation | Output tokens/s | Median ms per output token | Short first token p95 | Long first token p95 | Both targets |
|---|---:|---:|---:|---:|---:|
| Original | 47.67 | 278.34 | 13,851 ms | 9,975 ms | 0/72 |
| Batched KV with PyTorch attention | 108.06 | 75.75 | 232 ms | 185 ms | 0/72 |
| Batched KV with Triton attention | 119.55 | 51.34 | 134 ms | 148 ms | 71/72 |
| vLLM V1 | 131.26 | 26.62 | 91 ms | 94 ms | 72/72 |

All 288 requests completed. A pass requires first content within 1,500 ms and mean time per subsequent token at most 60 ms. The single Triton miss was the first English request in run 1, with 65.56 ms to first content and 63.65 ms per subsequent token. The first repeat had higher latency before cache reuse. Short first-token p95 in that repeat was 526 ms on Triton and 103 ms on vLLM.

Each cell above except the pass count is the median of three per-run statistics. Each trace contains 16 short and eight long synthetic multilingual requests. All runs shared request IDs, arrival schedules, workload hashes, input token counts and generation limits. Output totals varied from 1,768 to 1,791 tokens. At this offered load, throughput includes idle time and draining the queue. A throughput ratio of 91.1% does not imply the same fraction of peak capacity. vLLM still generated each subsequent token in about half the time.

## Numerical checks

The Triton kernel passed comparison with dense FP32 attention for head dimensions 64 and 128 on fragmented pages, lengths 1 to 2,558, and NaN-filled unused slots. In fixed-batch autoregressive generation, Triton matched the baseline on 24/24, 192/192 and 291/384 decode tokens at batches 1, 8 and 16. vLLM matched 24/24, 158/192 and 143/384. The PyTorch variant matched all 600.

To separate initial disagreements from subsequent history changes, the [diagnostic](../benchmarks/compare_decode_logits.py) fed the original model's tokens to both paths. The Triton path matched 764/768 choices on 24 mixed prompts and 389/400 on repeated-token inputs. All four mixed disagreements involved a top-logit tie on one side. The largest absolute logit difference was 1.4375 on mixed prompts and 9.296875 on repeated inputs. PyTorch matched every logit in both checks. These measurements do not establish response quality or bitwise equivalence for Triton.

## Reproduction and evidence

- [Serving runs](decode_l4/comparison.csv), [launch controls](decode_l4/config.json), [versions](decode_l4/versions.txt) and [raw results](decode_l4/). The original ran on clean b9a1f4d. Modified checkouts include the benchmark scripts and recorded patches. The external server used the pinned vLLM package.
- [Profile script](../benchmarks/profile_decode.py). Each request started with 128 repeated tokens. Each batch ran five warmup steps, 18 synchronized timed steps and a separate final step with profiling at batch 16. The vLLM offline test used synchronous scheduling and a 2,048-token prefill budget to admit the whole batch together. The custom runner prefills two sequences at a time. Only decode steps were timed.
- Serving used Qwen2.5-3B-Instruct BF16 on one L4, vLLM 0.36.0, 256 tokens per step, 16 sequences, prefix caching, 1,024 blocks of 16 tokens, four warmups per server, seed 42 and natural stopping. Servers ran sequentially in the order original, Triton, vLLM, PyTorch. Costs use a hypothetical $0.45/GPU-hour.
- The CSV labels are `original`, `prefill_lab` (Triton), `vllm_v1` and `sdpa` (batched PyTorch). [Triton patch](decode_l4/decode.patch) and [PyTorch alternative](decode_l4/sdpa.patch) apply independently to b9a1f4d. The parity JSON rows contain step, request, original and candidate IDs, original top-two margin, candidate winning margin over the original choice, maximum logit difference, original second ID, decode count and prefill token count.
