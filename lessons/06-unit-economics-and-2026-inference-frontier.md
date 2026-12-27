# Lesson 06: AI Inference Unit Economics & the 2025–2026 Systems Frontier

> **Goal:** Connect single-GPU serving physics directly to $/1M-token unit economics (when to self-host vs. call an API), and map every major 2025–2026 distributed and algorithmic frontier so you stay current beyond single-GPU serving.

---

## 1. Inference Unit Economics (Why Goodput Drives Profitability)

Our real Week 2 NVIDIA L4 baseline (`Qwen/Qwen2.5-3B-Instruct`, `$0.45/hr`) exposed the single biggest trap in AI cost modeling:
- **Naive FIFO raw cost:** `24.9 tok/s` → **`$5.02 / 1M output tokens`**.
- **Naive FIFO SLO-compliant goodput cost:** only `12.5%` met the 1.5s TTFT SLO → **`$39.50–$84.19 / 1M good tokens`**!

Even after batching lifts L4 throughput 10–15x, **two real-world multipliers** determine whether self-hosting beats an API:
1. **Engine efficiency ($\eta \approx 0.45\text{–}0.65$):** Real serving under tight TTFT/TPOT SLOs rarely sustains >55–65% of roofline peak.
2. **Diurnal duty cycle ($d \approx 0.35\text{–}0.55$):** A 24×7 reserved GPU runs near idle at 3 AM. Paying `$1.50/hr` × `730 hr` = `$1,095/mo` only beats a `$0.60/1M` API once your **sustained monthly token volume exceeds ~1.8B tokens/month** (or you use fast-cold-start serverless GPUs like Modal/RunPod/Baseten with memory snapshots).

Run the interactive fleet model across L4, A100, H100, H200, and B200:
```bash
uv run python -m prefill_lab.unit_economics --model qwen2.5-7b --batch-size 32 --weight-bytes 1 --kv-bytes 1
```

---

## 2. The 2025–2026 Inference Frontier (Beyond Single-GPU Serving)

Everything in `prefill-lab`'s core code focuses deeply on **single-GPU mechanics** so the codebase stays sharp and reproducible. Below is how those exact mechanics scale out in 2026 frontier clusters:

### A. Engine Core & Tiered KV Cache
- **vLLM V1:** Decouples HTTP/tokenization from a zero-overhead EngineCore over ZeroMQ, eliminating Python GIL contention at high concurrency, with native bucketed CUDA Graphs and FlashAttention/FlashInfer backends.
- **SGLang RadixAttention & HiCache:** Organizes KV prefixes in a radix tree across multi-turn agentic/RAG branches and tiers cold KV blocks from GPU HBM → host DRAM → NVMe/remote storage.
- **LMCache & Mooncake:** Pool idle host DRAM and NVMe across nodes into a cluster-wide shared KV cache, avoiding recomputation of long system prompts and shared documents across replicas.

### B. Disaggregated Prefill-Decode (PD) & Control Plane
- **Why chunked prefill eventually hits a ceiling at massive scale:** Even with chunking, prefill (compute-bound) and decode (bandwidth-bound) compete for the same GPU's SMs and HBM.
- **PD Disaggregation (`DistServe`, SGLang PD, NVIDIA Dynamo, `llm-d`):** Split GPUs into dedicated **Prefill Pools** and **Decode Pools** scaled independently. Prefill nodes compute prompt KV cache and transfer it directly over RDMA/NVLink via **NIXL (NVIDIA Inference Xfer Library)** to a Decode node.
- **`llm-d` & Kubernetes Gateway API Inference Extension (GAIE):** Standardizes L7 AI routing in Kubernetes via `InferencePool` + an Envoy `ext-proc` **Endpoint Picker (EPP)** that routes incoming prompts to whichever pod *already holds that prompt's KV prefix* or active LoRA adapter — paired with KEDA scaling on KV-cache utilization and queue depth instead of CPU%.

### C. Hardware Precision & Attention Kernels
- **NVFP4 / MXFP4 (Blackwell native 4-bit):** Two-level micro-scaling (16-element blocks with FP8 E4M3 scales + FP32 per-tensor scale) cuts weight HBM traffic **4x vs. BF16** without the catastrophic reasoning degradation of legacy flat INT4/GPTQ.
- **FlashAttention-4 (CuTe-DSL):** Exploits Hopper/Blackwell async MMA, Tensor Memory (TMEM), split-KV decode parallelism, and software-emulated exponentials to run near theoretical BF16 matmul peak.
- **MLA (Multi-head Latent Attention) & FlashMLA:** DeepSeek-V2/V3/R1 compress K and V into a low-rank latent vector and cache only the latent (5–10x smaller KV cache than GQA), paired with Hopper/Blackwell **FlashMLA** decode kernels.
- **DeepEP (MoE Expert Parallelism):** Specialized all-to-all dispatch/combine kernels for massive Mixture-of-Experts models with SM-free hook-based RDMA/NVLink overlap so communication hides behind compute.

### D. Breaking the Sequential 1-Token Decode Wall
- **EAGLE-3 & Multi-Token Prediction (MTP):** Replaces standalone small draft models with lightweight feature-level draft heads (EAGLE-3) or native pretrained multi-token heads (MTP in DeepSeek-V3/V4), delivering **2.5x–5x lossless decode speedup** at low-to-medium concurrency (gains fade at high batch size as decode turns compute-bound).
- **Native Sparse Attention (NSA / MoBA) & Hybrid Mamba-Transformers:** Trainable sparse attention and linear-time State Space Model (SSM) layers interleaved with attention break quadratic $O(N^2)$ attention and KV cache growth for multi-million-token contexts.
- **RL Rollout / Reasoning & Agentic Serving:** Test-time compute (long Chain-of-Thought + tree search + tool loops) creates huge decode-length variance and shared-prefix branching trees, pushing schedulers toward aggressive prefix sharing and dynamic preemption.
- **Diffusion LLMs:** Non-autoregressive block-parallel denoising models emerging for parallel text and code-infilling generation.

---

## 3. Stay Current Without Chasing Daily Hype (30 min/week)

- Read engineering blogs & release notes from **vLLM**, **SGLang**, **`llm-d`**, **NVIDIA Dynamo**, **LMCache**, and **FlashInfer**.
- Track **SemiAnalysis InferenceMAX** for verified H100/H200/B200 $/tok sweeps and systems papers on `arXiv cs.DC` / `cs.LG`.
