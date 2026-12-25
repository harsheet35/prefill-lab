"""First-principles Roofline and KV-cache memory calculator for LLM serving.

Computes:
- Model weight footprint (GB)
- KV-cache footprint per token and per request (GB)
- Decode arithmetic intensity vs. GPU ridge point
- Theoretical minimum prefill time (TTFT floor) and decode step time (ITL floor)
- Maximum concurrent requests bounded by VRAM
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass


@dataclass(frozen=True)
class GPUSpec:
    name: str
    vram_gb: float
    bf16_tflops: float  # Dense BF16/FP16 Tensor Core peak TFLOP/s
    hbm_bw_gb_s: float  # Peak HBM bandwidth in GB/s
    approx_usd_per_hr: float  # Typical on-demand cloud reference rate

    @property
    def ridge_point(self) -> float:
        """FLOPs per Byte required to saturate compute."""
        return (self.bf16_tflops * 1e12) / (self.hbm_bw_gb_s * 1e9)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    params_b: float  # Active parameters in billions
    num_layers: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    hidden_size: int


GPUS: dict[str, GPUSpec] = {
    "l4": GPUSpec("NVIDIA L4 (24GB)", 24.0, 121.0, 300.0, 0.45),
    "a100-40gb": GPUSpec("NVIDIA A100-40GB", 40.0, 312.0, 1555.0, 1.15),
    "a100-80gb": GPUSpec("NVIDIA A100-80GB SXM", 80.0, 312.0, 2039.0, 1.50),
    "h100": GPUSpec("NVIDIA H100 SXM", 80.0, 989.0, 3350.0, 2.75),
    "h200": GPUSpec("NVIDIA H200 SXM", 141.0, 989.0, 4800.0, 3.50),
    "b200": GPUSpec("NVIDIA B200 SXM", 192.0, 2250.0, 8000.0, 5.50),
}

MODELS: dict[str, ModelSpec] = {
    "qwen2.5-3b": ModelSpec("Qwen2.5-3B", 3.09, 36, 16, 2, 128, 2048),
    "qwen2.5-7b": ModelSpec("Qwen2.5-7B", 7.62, 28, 28, 4, 128, 3584),
    "llama-3.1-8b": ModelSpec("Llama-3.1-8B", 8.03, 32, 32, 8, 128, 4096),
}


@dataclass(frozen=True)
class RooflineReport:
    model: str
    gpu: str
    weight_bytes_per_param: float
    kv_bytes_per_elem: float
    weights_gb: float
    kv_kb_per_token: float
    kv_mb_per_req: float
    max_batch_vram: int
    prefill_ttft_floor_ms: float
    decode_itl_floor_ms: float
    decode_regime: str
    decode_arithmetic_intensity: float
    gpu_ridge_point: float
    decode_weights_vs_kv_ratio: float
    theoretical_max_tok_s: float
    theoretical_min_usd_per_1m_out_tokens: float


def analyze(
    model: ModelSpec,
    gpu: GPUSpec,
    *,
    prompt_len: int = 1024,
    decode_len: int = 256,
    batch_size: int = 16,
    weight_bytes: float = 2.0,
    kv_bytes: float = 2.0,
    vram_reserve_fraction: float = 0.15,
) -> RooflineReport:
    """Compute first-principles memory and roofline bounds."""
    total_seq_len = prompt_len + decode_len

    # 1. Weights footprint
    weights_bytes = model.params_b * 1e9 * weight_bytes
    weights_gb = weights_bytes / (1024**3)

    # 2. KV cache footprint: 2 (K and V) * L * n_kv * d_h * bytes_per_elem
    kv_bytes_per_token = 2 * model.num_layers * model.num_kv_heads * model.head_dim * kv_bytes
    kv_kb_per_token = kv_bytes_per_token / 1024.0
    kv_bytes_per_req = kv_bytes_per_token * total_seq_len
    kv_mb_per_req = kv_bytes_per_req / (1024**2)

    usable_vram_bytes = gpu.vram_gb * (1024**3) * (1.0 - vram_reserve_fraction)
    free_for_kv_bytes = max(0.0, usable_vram_bytes - weights_bytes)
    max_batch_vram = int(free_for_kv_bytes // kv_bytes_per_req) if kv_bytes_per_req > 0 else 0

    # 3. Prefill (1 request of prompt_len tokens): ~2 * params * prompt_len FLOPs
    # Plus attention quadratic term: ~4 * L * d_model * prompt_len^2 FLOPs
    prefill_flops = (
        2.0 * (model.params_b * 1e9) * prompt_len
        + 4.0 * model.num_layers * model.hidden_size * (prompt_len**2)
    )
    prefill_compute_s = prefill_flops / (gpu.bf16_tflops * 1e12)
    prefill_mem_s = weights_bytes / (gpu.hbm_bw_gb_s * 1e9)
    prefill_ttft_floor_ms = max(prefill_compute_s, prefill_mem_s) * 1000.0

    # 4. Decode step at batch_size (average sequence length halfway through decode)
    avg_seq_len = prompt_len + decode_len / 2.0
    decode_flops = (
        2.0 * (model.params_b * 1e9) * batch_size
        + 4.0 * model.num_layers * model.hidden_size * avg_seq_len * batch_size
    )
    kv_read_bytes_per_step = kv_bytes_per_token * avg_seq_len * batch_size
    total_decode_bytes_per_step = weights_bytes + kv_read_bytes_per_step

    decode_ai = decode_flops / total_decode_bytes_per_step
    decode_compute_s = decode_flops / (gpu.bf16_tflops * 1e12)
    decode_mem_s = total_decode_bytes_per_step / (gpu.hbm_bw_gb_s * 1e9)
    decode_step_s = max(decode_compute_s, decode_mem_s)
    decode_itl_floor_ms = decode_step_s * 1000.0
    decode_regime = "compute-bound" if decode_compute_s >= decode_mem_s else "memory-bw-bound"

    weights_vs_kv_ratio = (
        weights_bytes / kv_read_bytes_per_step if kv_read_bytes_per_step > 0 else float("inf")
    )

    theoretical_max_tok_s = batch_size / decode_step_s
    usd_per_sec = gpu.approx_usd_per_hr / 3600.0
    usd_per_1m_tokens = (usd_per_sec / theoretical_max_tok_s) * 1e6

    return RooflineReport(
        model=model.name,
        gpu=gpu.name,
        weight_bytes_per_param=weight_bytes,
        kv_bytes_per_elem=kv_bytes,
        weights_gb=weights_gb,
        kv_kb_per_token=kv_kb_per_token,
        kv_mb_per_req=kv_mb_per_req,
        max_batch_vram=max_batch_vram,
        prefill_ttft_floor_ms=prefill_ttft_floor_ms,
        decode_itl_floor_ms=decode_itl_floor_ms,
        decode_regime=decode_regime,
        decode_arithmetic_intensity=decode_ai,
        gpu_ridge_point=gpu.ridge_point,
        decode_weights_vs_kv_ratio=weights_vs_kv_ratio,
        theoretical_max_tok_s=theoretical_max_tok_s,
        theoretical_min_usd_per_1m_out_tokens=usd_per_1m_tokens,
    )


def format_report(r: RooflineReport, prompt_len: int, decode_len: int, batch_size: int) -> str:
    return (
        f"Model: {r.model} | GPU: {r.gpu}\n"
        f"Config: prompt={prompt_len}, decode={decode_len}, batch={batch_size}, "
        f"weight={r.weight_bytes_per_param:g}B/param, kv={r.kv_bytes_per_elem:g}B/elem\n"
        f"  Weights VRAM        : {r.weights_gb:.2f} GB\n"
        f"  KV cache / token    : {r.kv_kb_per_token:.1f} KB\n"
        f"  KV cache / request  : {r.kv_mb_per_req:.1f} MB (at {prompt_len + decode_len} ctx)\n"
        f"  Max batch (VRAM)    : {r.max_batch_vram} concurrent requests (15% headroom)\n"
        f"  Prefill TTFT floor  : {r.prefill_ttft_floor_ms:.2f} ms (single prompt)\n"
        f"  Decode ITL floor    : {r.decode_itl_floor_ms:.2f} ms/tok ({r.decode_regime})\n"
        f"  Decode AI / Ridge   : {r.decode_arithmetic_intensity:.1f} / {r.gpu_ridge_point:.1f} FLOP/Byte\n"
        f"  Weights:KV read     : {r.decode_weights_vs_kv_ratio:.2f}x\n"
        f"  Decode peak tok/s   : {r.theoretical_max_tok_s:,.0f} tok/s (aggregate @ B={batch_size})\n"
        f"  Min $/1M out tokens : ${r.theoretical_min_usd_per_1m_out_tokens:.3f} (theoretical 100% util)\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM inference roofline & KV-cache calculator.")
    parser.add_argument("--model", choices=sorted(MODELS), default="qwen2.5-7b")
    parser.add_argument("--gpu", choices=sorted(GPUS), default="a100-80gb")
    parser.add_argument("--prompt-len", type=int, default=1024)
    parser.add_argument("--decode-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--weight-bytes", type=float, default=2.0, help="2=BF16, 1=FP8, 0.5=FP4/INT4")
    parser.add_argument("--kv-bytes", type=float, default=2.0, help="2=BF16, 1=FP8")
    parser.add_argument("--compare-gpus", action="store_true", help="Print table across all GPUs")
    args = parser.parse_args()

    model = MODELS[args.model]
    if args.compare_gpus:
        header = (
            f"{'GPU':<22} {'Ridge':>7} {'MaxB':>6} {'TTFT(ms)':>9} "
            f"{'ITL(ms)':>8} {'Regime':<16} {'Tok/s':>8} {'$/1M':>7}"
        )
        print(f"Model={model.name} | prompt={args.prompt_len} decode={args.decode_len} B={args.batch_size}")
        print(header)
        print("-" * len(header))
        for gpu in GPUS.values():
            r = analyze(
                model,
                gpu,
                prompt_len=args.prompt_len,
                decode_len=args.decode_len,
                batch_size=args.batch_size,
                weight_bytes=args.weight_bytes,
                kv_bytes=args.kv_bytes,
            )
            print(
                f"{gpu.name:<22} {r.gpu_ridge_point:>7.0f} {r.max_batch_vram:>6d} "
                f"{r.prefill_ttft_floor_ms:>9.1f} {r.decode_itl_floor_ms:>8.2f} "
                f"{r.decode_regime:<16} {r.theoretical_max_tok_s:>8,.0f} "
                f"{r.theoretical_min_usd_per_1m_out_tokens:>7.3f}"
            )
    else:
        r = analyze(
            model,
            GPUS[args.gpu],
            prompt_len=args.prompt_len,
            decode_len=args.decode_len,
            batch_size=args.batch_size,
            weight_bytes=args.weight_bytes,
            kv_bytes=args.kv_bytes,
        )
        print(format_report(r, args.prompt_len, args.decode_len, args.batch_size))


if __name__ == "__main__":
    main()
