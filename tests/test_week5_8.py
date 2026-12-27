"""Deterministic CPU tests (0 GPU credits) for Week 5-8 Triton fallback math & unit economics."""

from __future__ import annotations

import math

import pytest

from prefill_lab.roofline import MODELS
from prefill_lab.unit_economics import compare_fleet, compute_economics


def test_unit_economics_breakeven_and_duty_cycle_math() -> None:
    rep = compute_economics(
        gpu_name="NVIDIA L4",
        model_name="Qwen2.5-3B",
        gpu_usd_per_hr=0.45,
        achieved_good_tok_s=250.0,
        api_usd_per_1m_tokens=0.60,
        duty_cycle=0.50,
        hours_per_month=730.0,
    )
    assert rep.monthly_gpu_usd == pytest.approx(328.50)
    # 250 * 0.50 * 730 * 3600 / 1e6 = 328.5M tokens/mo => $1.00 / 1M tokens
    assert rep.usd_per_1m_good_tokens == pytest.approx(1.00, rel=1e-3)
    assert rep.self_host_cheaper_at_duty_cycle is False
    assert rep.breakeven_monthly_m_tokens == pytest.approx(547.5, rel=1e-2)


def test_unit_economics_fleet_covers_all_gpus_and_fp8_beats_bf16() -> None:
    bf16 = compare_fleet(MODELS["qwen2.5-7b"], batch_size=32, weight_bytes=2.0, kv_bytes=2.0)
    fp8 = compare_fleet(MODELS["qwen2.5-7b"], batch_size=32, weight_bytes=1.0, kv_bytes=1.0)
    assert len(bf16) == 6
    assert len(fp8) == 6
    for r_bf16, r_fp8 in zip(bf16, fp8, strict=True):
        assert r_fp8.usd_per_1m_good_tokens < r_bf16.usd_per_1m_good_tokens


def test_triton_kernel_pytorch_fallbacks_when_torch_installed() -> None:
    torch = pytest.importorskip("torch")
    from prefill_lab.triton_kernels import (
        fused_rmsnorm,
        paged_kv_write,
        paged_kv_write_torch,
        rmsnorm_torch,
    )

    x = torch.randn((8, 64), dtype=torch.float32)
    w = torch.randn((64,), dtype=torch.float32)
    y_ref = rmsnorm_torch(x, w, eps=1e-6)
    y_out = fused_rmsnorm(x, w, eps=1e-6, use_triton=False)
    assert torch.allclose(y_ref, y_out, atol=1e-6)
    assert math.isfinite(float(y_out.abs().mean().item()))

    k_src = torch.randn((4, 2, 16), dtype=torch.float32)
    v_src = torch.randn((4, 2, 16), dtype=torch.float32)
    k_pool_a = torch.zeros((4, 2, 4, 16), dtype=torch.float32)
    v_pool_a = torch.zeros_like(k_pool_a)
    k_pool_b = torch.zeros_like(k_pool_a)
    v_pool_b = torch.zeros_like(k_pool_a)
    b_ids = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    s_offs = torch.tensor([0, 1, 2, 3], dtype=torch.long)

    paged_kv_write_torch(k_src, v_src, k_pool_a, v_pool_a, b_ids, s_offs)
    paged_kv_write(k_src, v_src, k_pool_b, v_pool_b, b_ids, s_offs, use_triton=False)
    assert torch.equal(k_pool_a, k_pool_b) and torch.equal(v_pool_a, v_pool_b)
