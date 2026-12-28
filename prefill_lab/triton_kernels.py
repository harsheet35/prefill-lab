"""Week 5 custom Triton GPU kernels + pure-PyTorch reference implementations.

Directly motivated by our Week 2 L4 `torch.profiler` trace:
1. `paged_kv_write`: Fuses writing K and V tokens for an entire mixed prefill+decode
   batch into the pre-allocated `[num_blocks, num_kv_heads, block_size, head_dim]`
   physical KV pool in a SINGLE GPU kernel launch (replacing Python per-chunk loops
   and HuggingFace DynamicCache's 2,320 `aten::cat` calls).
2. `fused_rmsnorm`: Fuses `pow -> mean -> rsqrt -> mul -> weight_mul` into ONE HBM
   pass (directly targeting Week 2's `aten::mul` 5,264 calls / 4x CPU launch-bound
   bottleneck).

Automatically falls back to identical PyTorch math on CPU so unit tests run with
0 GPU credits, and supports a standalone CUDA-Event micro-benchmark on Colab L4/A100:
  python -m prefill_lab.triton_kernels --bench
"""

from __future__ import annotations

import argparse
from typing import Any

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _paged_decode_kernel(
        Q, K, V, TABLE, POS, OUT,
        TABLE_STRIDE, HEADS: tl.constexpr, KV_HEADS: tl.constexpr,
        PAGE: tl.constexpr, D: tl.constexpr, TILE: tl.constexpr,
    ):
        row = tl.program_id(0)
        seq = row // HEADS
        kv_head = (row % HEADS) // (HEADS // KV_HEADS)
        length = tl.load(POS + seq) + 1
        d = tl.arange(0, D)
        q = tl.load(Q + row * D + d).to(tl.float32)
        peak = -float("inf")
        mass = 0.0
        acc = tl.zeros([D], tl.float32)
        # Online softmax keeps only one tile of the logical sequence live.
        for start in range(0, length, TILE):
            t = start + tl.arange(0, TILE)
            valid = t < length
            page = tl.load(TABLE + seq * TABLE_STRIDE + t // PAGE, valid, 0)
            slot = (page * KV_HEADS + kv_head) * PAGE + t % PAGE
            offsets = slot[:, None] * D + d[None, :]
            k = tl.load(K + offsets, valid[:, None], 0.0).to(tl.float32)
            v = tl.load(V + offsets, valid[:, None], 0.0).to(tl.float32)
            score = tl.sum(k * q[None, :], 1) * (D ** -0.5)
            score = tl.where(valid, score, -float("inf"))
            new_peak = tl.maximum(peak, tl.max(score, 0))
            adjust = tl.exp(peak - new_peak)
            weight = tl.exp(score - new_peak)
            acc = acc * adjust + tl.sum(weight[:, None] * v, 0)
            mass = mass * adjust + tl.sum(weight, 0)
            peak = new_peak
        tl.store(OUT + row * D + d, acc / mass)

    @triton.jit
    def _paged_kv_write_kernel(
        k_src_ptr,
        v_src_ptr,
        k_pool_ptr,
        v_pool_ptr,
        block_ids_ptr,
        slot_offsets_ptr,
        num_kv_heads: tl.constexpr,
        block_size: tl.constexpr,
        head_dim: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ) -> None:
        """One program per (token_idx, kv_head_idx) writes one head_dim vector for K and V."""
        pid = tl.program_id(axis=0)
        tok_idx = pid // num_kv_heads
        head_idx = pid % num_kv_heads

        block_id = tl.load(block_ids_ptr + tok_idx)
        slot_offset = tl.load(slot_offsets_ptr + tok_idx)

        d_offs = tl.arange(0, BLOCK_D)
        mask = d_offs < head_dim

        # Source layout: [num_tokens, num_kv_heads, head_dim]
        src_base = (tok_idx * num_kv_heads + head_idx) * head_dim + d_offs
        k_val = tl.load(k_src_ptr + src_base, mask=mask)
        v_val = tl.load(v_src_ptr + src_base, mask=mask)

        # Pool layout: [num_blocks, num_kv_heads, block_size, head_dim]
        dst_base = (
            ((block_id * num_kv_heads + head_idx) * block_size + slot_offset) * head_dim + d_offs
        )
        tl.store(k_pool_ptr + dst_base, k_val, mask=mask)
        tl.store(v_pool_ptr + dst_base, v_val, mask=mask)

    @triton.jit
    def _fused_rmsnorm_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        stride_row,
        n_cols: tl.constexpr,
        eps: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ) -> None:
        """One program per token row: single HBM read of x & weight, single HBM write of y."""
        row_idx = tl.program_id(axis=0)
        col_offs = tl.arange(0, BLOCK_N)
        mask = col_offs < n_cols

        row_ptr = x_ptr + row_idx * stride_row
        x = tl.load(row_ptr + col_offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + col_offs, mask=mask, other=0.0).to(tl.float32)

        mean_sq = tl.sum(x * x, axis=0) / n_cols
        inv_rms = tl.rsqrt(mean_sq + eps)
        y = x * inv_rms * w
        tl.store(y_ptr + row_idx * stride_row + col_offs, y, mask=mask)


def paged_decode(q: Any, pool: Any, table: Any, positions: Any) -> Any:
    """Attend one query per sequence to its paged KV through the current position."""
    import torch

    batch, heads, dim = q.shape
    q = q.contiguous()
    out = torch.empty_like(q)
    _paged_decode_kernel[(batch * heads,)](
        q, pool[0], pool[1], table, positions, out, table.stride(0),
        heads, pool.shape[2], pool.shape[3], dim, 32,
    )
    return out


def paged_kv_write_torch(
    k_src: Any,
    v_src: Any,
    k_pool: Any,
    v_pool: Any,
    block_ids: Any,
    slot_offsets: Any,
) -> None:
    """Reference PyTorch implementation of batched paged KV write.

    Shapes:
      k_src, v_src:  [num_tokens, num_kv_heads, head_dim]
      k_pool, v_pool:[num_blocks, num_kv_heads, block_size, head_dim]
      block_ids:     [num_tokens] (int64)
      slot_offsets:  [num_tokens] (int64)
    """
    k_pool[block_ids, :, slot_offsets, :] = k_src
    v_pool[block_ids, :, slot_offsets, :] = v_src


def paged_kv_write(
    k_src: Any,
    v_src: Any,
    k_pool: Any,
    v_pool: Any,
    block_ids: Any,
    slot_offsets: Any,
    *,
    use_triton: bool = True,
) -> None:
    """Write packed batch K/V directly into physical KV blocks (Triton on CUDA, PyTorch fallback)."""
    if not (use_triton and HAS_TRITON and k_src.is_cuda):
        paged_kv_write_torch(k_src, v_src, k_pool, v_pool, block_ids, slot_offsets)
        return

    k_c = k_src.contiguous()
    v_c = v_src.contiguous()
    num_tokens, num_kv_heads, head_dim = k_c.shape
    block_size = k_pool.shape[2]
    block_d = triton.next_power_of_2(head_dim)
    grid = (num_tokens * num_kv_heads,)
    _paged_kv_write_kernel[grid](
        k_c,
        v_c,
        k_pool,
        v_pool,
        block_ids.contiguous(),
        slot_offsets.contiguous(),
        num_kv_heads=num_kv_heads,
        block_size=block_size,
        head_dim=head_dim,
        BLOCK_D=block_d,
    )


def rmsnorm_torch(x: Any, weight: Any, eps: float = 1e-6) -> Any:
    """Reference PyTorch RMSNorm (matches Qwen2RMSNorm float32 variance accumulation)."""
    orig_dtype = x.dtype
    x_f32 = x.float()
    var = x_f32.pow(2).mean(dim=-1, keepdim=True)
    out = x_f32 * (var + eps).rsqrt()
    return (out * weight.float()).to(orig_dtype)


def fused_rmsnorm(x: Any, weight: Any, eps: float = 1e-6, *, use_triton: bool = True) -> Any:
    """Single-pass Triton RMSNorm on CUDA with exact PyTorch fallback on CPU."""
    if not (use_triton and HAS_TRITON and x.is_cuda):
        return rmsnorm_torch(x, weight, eps=eps)

    import torch

    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
    n_rows, n_cols = x_2d.shape
    y_2d = torch.empty_like(x_2d)
    block_n = triton.next_power_of_2(n_cols)
    _fused_rmsnorm_kernel[(n_rows,)](
        x_2d,
        weight.contiguous(),
        y_2d,
        x_2d.stride(0),
        n_cols=n_cols,
        eps=eps,
        BLOCK_N=block_n,
    )
    return y_2d.reshape(orig_shape)


def run_microbenchmark(num_tokens: int = 256, hidden_size: int = 2048, iters: int = 200) -> None:
    """CUDA-Event micro-benchmark comparing eager PyTorch vs. Triton on GPU."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("--bench requires a CUDA GPU (run on Colab L4/A100).")

    device = "cuda:0"
    dtype = torch.bfloat16

    # 1. Fused RMSNorm parity + speed
    x = torch.randn((num_tokens, hidden_size), device=device, dtype=dtype)
    w = torch.ones((hidden_size,), device=device, dtype=dtype)
    ref_y = rmsnorm_torch(x, w)
    tri_y = fused_rmsnorm(x, w, use_triton=True)
    max_diff = float((ref_y - tri_y).abs().max().item())
    assert torch.allclose(ref_y, tri_y, atol=1e-2, rtol=1e-2), f"RMSNorm mismatch: {max_diff}"

    # 2. Paged KV write parity + speed (Qwen2.5-3B geometry: 2 KV heads, head_dim=128, block_size=16)
    num_blocks, num_kv_heads, block_size, head_dim = 512, 2, 16, 128
    k_src = torch.randn((num_tokens, num_kv_heads, head_dim), device=device, dtype=dtype)
    v_src = torch.randn((num_tokens, num_kv_heads, head_dim), device=device, dtype=dtype)
    k_pool_ref = torch.zeros((num_blocks, num_kv_heads, block_size, head_dim), device=device, dtype=dtype)
    v_pool_ref = torch.zeros_like(k_pool_ref)
    k_pool_tri = torch.zeros_like(k_pool_ref)
    v_pool_tri = torch.zeros_like(k_pool_ref)

    block_ids = torch.randint(0, num_blocks, (num_tokens,), device=device, dtype=torch.long)
    slot_offsets = torch.randint(0, block_size, (num_tokens,), device=device, dtype=torch.long)
    # Ensure unique (block_id, slot_offset) pairs for deterministic parity comparison
    unique_slots = torch.randperm(num_blocks * block_size, device=device)[:num_tokens]
    block_ids = unique_slots // block_size
    slot_offsets = unique_slots % block_size

    paged_kv_write_torch(k_src, v_src, k_pool_ref, v_pool_ref, block_ids, slot_offsets)
    paged_kv_write(k_src, v_src, k_pool_tri, v_pool_tri, block_ids, slot_offsets, use_triton=True)
    assert torch.equal(k_pool_ref, k_pool_tri) and torch.equal(v_pool_ref, v_pool_tri)

    def _time_cuda(fn: Any) -> float:
        for _ in range(25):
            fn()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / iters  # ms per call

    t_rms_torch = _time_cuda(lambda: rmsnorm_torch(x, w))
    t_rms_triton = _time_cuda(lambda: fused_rmsnorm(x, w, use_triton=True))
    rms_bytes = (2 * x.numel() + w.numel()) * x.element_size()
    rms_bw_gb_s = (rms_bytes / (t_rms_triton / 1000.0)) / 1e9

    t_kv_torch = _time_cuda(
        lambda: paged_kv_write_torch(k_src, v_src, k_pool_ref, v_pool_ref, block_ids, slot_offsets)
    )
    t_kv_triton = _time_cuda(
        lambda: paged_kv_write(k_src, v_src, k_pool_tri, v_pool_tri, block_ids, slot_offsets, use_triton=True)
    )
    kv_bytes = 4 * k_src.numel() * k_src.element_size()  # read K,V + write K,V
    kv_bw_gb_s = (kv_bytes / (t_kv_triton / 1000.0)) / 1e9

    print(f"GPU: {torch.cuda.get_device_name(0)} | tokens={num_tokens}, hidden={hidden_size}, HAS_TRITON={HAS_TRITON}")
    print(
        f"RMSNorm        : PyTorch={t_rms_torch*1000:.1f}us | Triton={t_rms_triton*1000:.1f}us | "
        f"speedup={t_rms_torch/t_rms_triton:.2f}x | achieved_BW={rms_bw_gb_s:.1f} GB/s | max_diff={max_diff:.2e}"
    )
    print(
        f"Paged KV Write : PyTorch={t_kv_torch*1000:.1f}us | Triton={t_kv_triton*1000:.1f}us | "
        f"speedup={t_kv_torch/t_kv_triton:.2f}x | achieved_BW={kv_bw_gb_s:.1f} GB/s | bit_exact=True"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Triton fused RMSNorm & Paged KV write kernels.")
    parser.add_argument("--bench", action="store_true", help="Run CUDA-Event micro-benchmark")
    parser.add_argument("--num-tokens", type=int, default=256)
    parser.add_argument("--hidden-size", type=int, default=2048)
    parser.add_argument("--iters", type=int, default=200)
    args = parser.parse_args()
    if args.bench:
        run_microbenchmark(args.num_tokens, args.hidden_size, args.iters)
    else:
        print(f"triton_kernels ready (HAS_TRITON={HAS_TRITON}). Pass --bench on a CUDA GPU.")


if __name__ == "__main__":
    main()
