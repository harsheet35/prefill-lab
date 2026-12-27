"""LLM serving unit economics & self-host vs. hosted API break-even calculator.

Connects low-level GPU serving throughput (goodput tokens/sec) to real $/1M tokens
and monthly break-even volume across L4, A100, H100, H200, and B200 GPUs.

Default utilization factors separate theoretical roofline peak from real-world
production utilization (duty cycle * SLO-compliant efficiency).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

from prefill_lab.roofline import GPUS, MODELS, GPUSpec, ModelSpec, analyze


@dataclass(frozen=True)
class EconomicsReport:
    gpu: str
    model: str
    gpu_usd_per_hr: float
    monthly_gpu_usd: float
    achieved_good_tok_s: float
    usd_per_1m_good_tokens: float
    api_usd_per_1m_tokens: float
    breakeven_monthly_m_tokens: float
    self_host_cheaper_at_duty_cycle: bool


def compute_economics(
    *,
    gpu_name: str,
    model_name: str,
    gpu_usd_per_hr: float,
    achieved_good_tok_s: float,
    api_usd_per_1m_tokens: float = 0.60,
    duty_cycle: float = 0.45,
    hours_per_month: float = 730.0,
) -> EconomicsReport:
    """Compute real $/1M good output tokens and monthly self-host break-even volume.

    - `achieved_good_tok_s`: sustained SLO-compliant output tok/s at operating point.
    - `duty_cycle`: fraction of 24x7 wall time the GPU actually carries traffic
      (diurnal traffic means 24x7 reserved GPUs rarely average >40-55% load).
    """
    if achieved_good_tok_s <= 0:
        raise ValueError("achieved_good_tok_s must be > 0")
    if not (0.0 < duty_cycle <= 1.0):
        raise ValueError("duty_cycle must be in (0, 1]")

    monthly_gpu_usd = gpu_usd_per_hr * hours_per_month
    effective_tok_s = achieved_good_tok_s * duty_cycle
    monthly_m_tokens = (effective_tok_s * hours_per_month * 3600.0) / 1e6
    usd_per_1m_good = monthly_gpu_usd / monthly_m_tokens

    # Break-even monthly token volume where self-hosting fixed GPU cost == API spend
    breakeven_m_tokens = monthly_gpu_usd / api_usd_per_1m_tokens if api_usd_per_1m_tokens > 0 else 0.0

    return EconomicsReport(
        gpu=gpu_name,
        model=model_name,
        gpu_usd_per_hr=gpu_usd_per_hr,
        monthly_gpu_usd=round(monthly_gpu_usd, 2),
        achieved_good_tok_s=round(achieved_good_tok_s, 1),
        usd_per_1m_good_tokens=round(usd_per_1m_good, 3),
        api_usd_per_1m_tokens=api_usd_per_1m_tokens,
        breakeven_monthly_m_tokens=round(breakeven_m_tokens, 1),
        self_host_cheaper_at_duty_cycle=(usd_per_1m_good < api_usd_per_1m_tokens),
    )


def compare_fleet(
    model: ModelSpec,
    *,
    batch_size: int = 32,
    prompt_len: int = 1024,
    decode_len: int = 256,
    weight_bytes: float = 2.0,
    kv_bytes: float = 2.0,
    engine_efficiency: float = 0.55,
    duty_cycle: float = 0.45,
    api_usd_per_1m_tokens: float = 0.60,
) -> list[EconomicsReport]:
    """Compare real-world $/1M good tokens across L4, A100, H100, H200, and B200."""
    reports: list[EconomicsReport] = []
    for gpu in GPUS.values():
        r = analyze(
            model,
            gpu,
            prompt_len=prompt_len,
            decode_len=decode_len,
            batch_size=min(batch_size, max(1, _safe_batch(model, gpu, prompt_len, decode_len, weight_bytes, kv_bytes))),
            weight_bytes=weight_bytes,
            kv_bytes=kv_bytes,
        )
        achieved = r.theoretical_max_tok_s * engine_efficiency
        reports.append(
            compute_economics(
                gpu_name=gpu.name,
                model_name=model.name,
                gpu_usd_per_hr=gpu.approx_usd_per_hr,
                achieved_good_tok_s=achieved,
                api_usd_per_1m_tokens=api_usd_per_1m_tokens,
                duty_cycle=duty_cycle,
            )
        )
    return reports


def _safe_batch(
    model: ModelSpec,
    gpu: GPUSpec,
    prompt_len: int,
    decode_len: int,
    weight_bytes: float,
    kv_bytes: float,
) -> int:
    r = analyze(
        model,
        gpu,
        prompt_len=prompt_len,
        decode_len=decode_len,
        batch_size=1,
        weight_bytes=weight_bytes,
        kv_bytes=kv_bytes,
    )
    return max(1, r.max_batch_vram)


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM inference unit economics calculator.")
    parser.add_argument("--model", choices=sorted(MODELS), default="qwen2.5-7b")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--weight-bytes", type=float, default=1.0, help="2=BF16, 1=FP8, 0.5=NVFP4")
    parser.add_argument("--kv-bytes", type=float, default=1.0, help="2=BF16, 1=FP8")
    parser.add_argument("--engine-eff", type=float, default=0.55, help="Fraction of roofline achieved")
    parser.add_argument("--duty-cycle", type=float, default=0.45, help="24x7 average traffic load")
    parser.add_argument("--api-price", type=float, default=0.60, help="Hosted API $/1M output tokens")
    args = parser.parse_args()

    model = MODELS[args.model]
    rows = compare_fleet(
        model,
        batch_size=args.batch_size,
        weight_bytes=args.weight_bytes,
        kv_bytes=args.kv_bytes,
        engine_efficiency=args.engine_eff,
        duty_cycle=args.duty_cycle,
        api_usd_per_1m_tokens=args.api_price,
    )
    header = (
        f"{'GPU':<22} {'$/hr':>6} {'$/mo':>8} {'Good tok/s':>11} "
        f"{'$/1M (eff)':>11} {'Break-even':>12} {'vs API':>9}"
    )
    print(
        f"Model={model.name} | B={args.batch_size} | w={args.weight_bytes:g}B kv={args.kv_bytes:g}B | "
        f"eff={args.engine_eff:.0%} duty={args.duty_cycle:.0%} | API=${args.api_price:.2f}/1M"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        verdict = "SELF-HOST" if r.self_host_cheaper_at_duty_cycle else "USE API"
        print(
            f"{r.gpu:<22} ${r.gpu_usd_per_hr:>5.2f} ${r.monthly_gpu_usd:>7,.0f} "
            f"{r.achieved_good_tok_s:>10,.1f} ${r.usd_per_1m_good_tokens:>10.3f} "
            f"{r.breakeven_monthly_m_tokens:>9,.0f}M/mo {verdict:>9}"
        )


if __name__ == "__main__":
    main()
