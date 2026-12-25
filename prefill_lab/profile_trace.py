"""Lesson 2 isolated single-request GPU profiler & greedy reference generator.

Why a separate script from bench_serve.py?
- Profiling adds instrumentation overhead and must NEVER run inside latency sweeps.
- nsys captures all CUDA activity in the process; pointing it at ONE warmed,
  isolated request produces a clean, readable prefill vs. decode timeline.
- Uses CUDA Events + explicit torch.cuda.synchronize() boundaries to separate
  actual GPU kernel time from host CPU/Python eager-loop overhead, then compares
  against roofline.py theoretical floors.

Usage (on Colab L4 / A100):
  python -m prefill_lab.profile_trace --model Qwen/Qwen2.5-3B-Instruct --gpu l4 --out-dir results/week2_profile
  nsys profile -o results/week2_profile/l4_trace --trace=cuda,nvtx,osrt \
      python -m prefill_lab.profile_trace --model Qwen/Qwen2.5-3B-Instruct --gpu l4 --no-torch-profiler
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from prefill_lab.roofline import GPUS, MODELS, analyze
from prefill_lab.workload import generate_workload


def _map_roofline_model(model_id: str) -> str | None:
    low = model_id.lower()
    if "qwen2.5-3b" in low:
        return "qwen2.5-3b"
    if "qwen2.5-7b" in low:
        return "qwen2.5-7b"
    if "llama-3.1-8b" in low:
        return "llama-3.1-8b"
    return None


def run_isolated_profile(
    *,
    model_id: str,
    gpu_key: str,
    dtype_name: str,
    attn_impl: str,
    decode_tokens: int,
    out_dir: Path,
    enable_torch_profiler: bool,
) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("profile_trace.py requires a CUDA GPU (run on Colab L4/A100).")

    out_dir.mkdir(parents=True, exist_ok=True)
    torch_dtype = getattr(torch, dtype_name)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        attn_implementation=attn_impl,
        device_map="cuda:0",
    )
    model.eval()

    def _encode_messages(messages: list[dict[str, str]]) -> Any:
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            prompt = "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"
        return tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda:0")

    short_item = generate_workload(regime="short", num_requests=1, qps=1.0, seed=42)[0]
    long_item = generate_workload(regime="long", num_requests=1, qps=1.0, seed=42, long_prompt_tokens=1500)[0]

    def _run_manual_prefill_decode(
        inputs: dict[str, Any],
        n_decode: int,
        label: str,
    ) -> dict[str, Any]:
        """Manual greedy loop separating exact prefill vs. decode CUDA events & host wall time."""
        input_ids = inputs["input_ids"]
        prompt_len = int(input_ids.shape[1])

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        ev_prefill_start = torch.cuda.Event(enable_timing=True)
        ev_prefill_end = torch.cuda.Event(enable_timing=True)
        ev_decode_start = torch.cuda.Event(enable_timing=True)
        ev_decode_end = torch.cuda.Event(enable_timing=True)

        generated_ids: list[int] = []

        with torch.inference_mode():
            # --- PREFILL ---
            t_prefill_wall_0 = time.perf_counter()
            torch.cuda.nvtx.range_push(f"{label}:prefill")
            with torch.profiler.record_function(f"{label}:prefill"):
                ev_prefill_start.record()
                out = model(input_ids=input_ids, use_cache=True)
                next_token = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
                past_key_values = out.past_key_values
                ev_prefill_end.record()
            torch.cuda.nvtx.range_pop()
            # Explicit sync ONLY at phase boundary so prefill wall time includes GPU completion.
            torch.cuda.synchronize()
            t_prefill_wall_1 = time.perf_counter()

            first_id = int(next_token.item())
            generated_ids.append(first_id)

            # --- DECODE (n_decode - 1 steps; no per-token sync inside loop) ---
            t_decode_wall_0 = time.perf_counter()
            torch.cuda.nvtx.range_push(f"{label}:decode")
            with torch.profiler.record_function(f"{label}:decode"):
                ev_decode_start.record()
                for _step in range(max(0, n_decode - 1)):
                    out = model(
                        input_ids=next_token,
                        past_key_values=past_key_values,
                        use_cache=True,
                    )
                    past_key_values = out.past_key_values
                    next_token = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
                    generated_ids.append(int(next_token.item()))
                ev_decode_end.record()
            torch.cuda.nvtx.range_pop()
            torch.cuda.synchronize()
            t_decode_wall_1 = time.perf_counter()

        prefill_cuda_ms = ev_prefill_start.elapsed_time(ev_prefill_end)
        prefill_wall_ms = (t_prefill_wall_1 - t_prefill_wall_0) * 1000.0
        decode_cuda_ms = ev_decode_start.elapsed_time(ev_decode_end)
        decode_wall_ms = (t_decode_wall_1 - t_decode_wall_0) * 1000.0
        decode_steps = max(1, len(generated_ids) - 1)
        itl_cuda_ms = decode_cuda_ms / decode_steps
        itl_wall_ms = decode_wall_ms / decode_steps
        peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3)

        result: dict[str, Any] = {
            "label": label,
            "prompt_tokens": prompt_len,
            "generated_tokens": len(generated_ids),
            "prefill_cuda_ms": round(prefill_cuda_ms, 2),
            "prefill_wall_ms": round(prefill_wall_ms, 2),
            "decode_total_cuda_ms": round(decode_cuda_ms, 2),
            "decode_total_wall_ms": round(decode_wall_ms, 2),
            "itl_cuda_ms": round(itl_cuda_ms, 2),
            "itl_wall_ms": round(itl_wall_ms, 2),
            "peak_vram_gb": round(peak_vram_gb, 3),
            "greedy_reference_token_ids": generated_ids,
        }

        roofline_key = _map_roofline_model(model_id)
        if roofline_key and gpu_key in GPUS:
            r = analyze(
                MODELS[roofline_key],
                GPUS[gpu_key],
                prompt_len=prompt_len,
                decode_len=len(generated_ids),
                batch_size=1,
            )
            result["roofline_prefill_floor_ms"] = round(r.prefill_ttft_floor_ms, 2)
            result["roofline_itl_floor_ms"] = round(r.decode_itl_floor_ms, 2)
            result["prefill_gap_ratio"] = round(prefill_wall_ms / r.prefill_ttft_floor_ms, 2)
            result["itl_gap_ratio"] = round(itl_wall_ms / r.decode_itl_floor_ms, 2)

        return result

    # 1. Warm BOTH short and long shapes (2 iterations each) to eliminate CUDA init & cuBLAS JIT.
    short_in = _encode_messages(short_item.messages)
    long_in = _encode_messages(long_item.messages)
    for _ in range(2):
        _run_manual_prefill_decode(short_in, n_decode=8, label="warmup_short")
        _run_manual_prefill_decode(long_in, n_decode=8, label="warmup_long")

    # 2. Clean uninstrumented measurements (CUDA events + wall clock only).
    short_clean = _run_manual_prefill_decode(short_in, n_decode=decode_tokens, label="short")
    long_clean = _run_manual_prefill_decode(long_in, n_decode=decode_tokens, label="long")

    profiler_table = ""
    chrome_trace_path = None

    # 3. Separate instrumented torch.profiler capture (never mixed with clean timing numbers).
    if enable_torch_profiler:
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            record_shapes=True,
            profile_memory=True,
        ) as prof:
            _run_manual_prefill_decode(long_in, n_decode=min(16, decode_tokens), label="prof_long")

        profiler_table = prof.key_averages().table(sort_by="cuda_time_total", row_limit=20)
        chrome_trace_path = str(out_dir / "torch_profiler_long_trace.json")
        prof.export_chrome_trace(chrome_trace_path)
        (out_dir / "torch_profiler_table.txt").write_text(profiler_table + "\n", encoding="utf-8")

    summary = {
        "model_id": model_id,
        "gpu_key": gpu_key,
        "gpu_name": torch.cuda.get_device_properties(0).name,
        "dtype": dtype_name,
        "attn_implementation": attn_impl,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "short": short_clean,
        "long": long_clean,
        "chrome_trace_path": chrome_trace_path,
    }
    (out_dir / "profile_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== Isolated GPU Profile vs. Roofline Floors (B=1, warmed) ===")
    for item in (short_clean, long_clean):
        print(
            f"[{item['label']:>5}] prompt={item['prompt_tokens']} tok | "
            f"prefill={item['prefill_wall_ms']}ms (CUDA={item['prefill_cuda_ms']}ms, "
            f"floor={item.get('roofline_prefill_floor_ms')}ms, gap={item.get('prefill_gap_ratio')}x) | "
            f"ITL={item['itl_wall_ms']}ms/tok (CUDA={item['itl_cuda_ms']}ms, "
            f"floor={item.get('roofline_itl_floor_ms')}ms, gap={item.get('itl_gap_ratio')}x) | "
            f"peak_vram={item['peak_vram_gb']}GB"
        )
    if profiler_table:
        print("\n=== Top 20 CUDA Operators (torch.profiler, long prompt) ===")
        print(profiler_table)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Isolated single-request GPU profiler for Lesson 2.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--gpu", choices=sorted(GPUS), default="l4")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--attn", default="sdpa")
    parser.add_argument("--decode-tokens", type=int, default=32)
    parser.add_argument("--out-dir", type=Path, default=Path("results/week2_profile"))
    parser.add_argument("--no-torch-profiler", action="store_true", help="Disable torch.profiler (use under nsys)")
    args = parser.parse_args()

    run_isolated_profile(
        model_id=args.model,
        gpu_key=args.gpu,
        dtype_name=args.dtype,
        attn_impl=args.attn,
        decode_tokens=args.decode_tokens,
        out_dir=args.out_dir,
        enable_torch_profiler=not args.no_torch_profiler,
    )


if __name__ == "__main__":
    main()
