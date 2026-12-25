"""Reproducible OpenAI-compatible SSE streaming benchmark harness.

Measures:
- p50 / p95 TTFT (ms), overall and split by prompt_class (short vs. long)
- p50 / p95 inter-token latency (ITL, ms)
- Throughput (output tokens/sec) and Goodput (req/s meeting BOTH TTFT & ITL SLOs)
- Peak GPU VRAM (from /metrics/snapshot if available) and failure count
- Estimated cost per 1M good output tokens

Writes raw per-request CSV + pinned summary JSON to results/.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from prefill_lab.workload import Regime, WorkloadItem, generate_workload


@dataclass
class RequestResult:
    request_id: str
    prompt_class: str
    language: str
    arrival_offset_s: float
    approx_prompt_tokens: int
    max_tokens: int
    output_chunks: int
    ttft_ms: float | None
    mean_itl_ms: float | None
    p95_itl_ms: float | None
    e2e_ms: float
    status_code: int
    error: str
    met_slo: bool


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "uncommitted"
    except (subprocess.SubprocessError, OSError):
        return "unknown"


async def send_one_request(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    item: WorkloadItem,
    *,
    ttft_slo_ms: float,
    itl_slo_ms: float,
    timeout_s: float,
) -> RequestResult:
    if item.arrival_offset_s > 0:
        await asyncio.sleep(item.arrival_offset_s)

    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    payload = {
        "model": model,
        "messages": item.messages,
        "max_tokens": item.max_tokens,
        "temperature": 0.0,
        "stream": True,
    }

    t_start = time.perf_counter()
    token_times: list[float] = []
    status_code = 0
    error = ""

    try:
        async with client.stream("POST", url, json=payload, timeout=timeout_s) as resp:
            status_code = resp.status_code
            if resp.status_code != 200:
                body = (await resp.aread()).decode("utf-8", errors="replace")[:200]
                error = f"HTTP {resp.status_code}: {body}"
            else:
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[len("data:") :].strip()
                    if data == "[DONE]":
                        break
                    chunk = json.loads(data)
                    delta = chunk.get("choices", [{}])[0].get("delta", {})
                    if delta.get("content"):
                        token_times.append(time.perf_counter())
    except (httpx.HTTPError, json.JSONDecodeError, ValueError) as exc:
        error = f"{type(exc).__name__}: {exc}"

    t_end = time.perf_counter()
    e2e_ms = (t_end - t_start) * 1000.0

    if error or not token_times:
        return RequestResult(
            request_id=item.request_id,
            prompt_class=item.prompt_class,
            language=item.language,
            arrival_offset_s=item.arrival_offset_s,
            approx_prompt_tokens=item.approx_prompt_tokens,
            max_tokens=item.max_tokens,
            output_chunks=len(token_times),
            ttft_ms=None,
            mean_itl_ms=None,
            p95_itl_ms=None,
            e2e_ms=round(e2e_ms, 2),
            status_code=status_code,
            error=error or "no_tokens_received",
            met_slo=False,
        )

    ttft_ms = (token_times[0] - t_start) * 1000.0
    itls = [(token_times[i] - token_times[i - 1]) * 1000.0 for i in range(1, len(token_times))]
    mean_itl_ms = (sum(itls) / len(itls)) if itls else 0.0
    p95_itl = percentile(itls, 95.0) if itls else 0.0
    met_slo = (ttft_ms <= ttft_slo_ms) and ((p95_itl or 0.0) <= itl_slo_ms)

    return RequestResult(
        request_id=item.request_id,
        prompt_class=item.prompt_class,
        language=item.language,
        arrival_offset_s=item.arrival_offset_s,
        approx_prompt_tokens=item.approx_prompt_tokens,
        max_tokens=item.max_tokens,
        output_chunks=len(token_times),
        ttft_ms=round(ttft_ms, 2),
        mean_itl_ms=round(mean_itl_ms, 2),
        p95_itl_ms=round(p95_itl or 0.0, 2),
        e2e_ms=round(e2e_ms, 2),
        status_code=status_code,
        error="",
        met_slo=met_slo,
    )


def summarize(
    results: list[RequestResult],
    *,
    wall_s: float,
    gpu_usd_per_hr: float,
    peak_vram_gb: float | None,
    meta: dict[str, Any],
) -> dict[str, Any]:
    ok = [r for r in results if not r.error]
    failed = [r for r in results if r.error]
    good = [r for r in ok if r.met_slo]

    def _subset_stats(sub: list[RequestResult]) -> dict[str, Any]:
        ttfts = [r.ttft_ms for r in sub if r.ttft_ms is not None]
        itls = [r.p95_itl_ms for r in sub if r.p95_itl_ms is not None]
        return {
            "count": len(sub),
            "ttft_p50_ms": round(percentile(ttfts, 50.0) or 0.0, 2) if ttfts else None,
            "ttft_p95_ms": round(percentile(ttfts, 95.0) or 0.0, 2) if ttfts else None,
            "itl_p50_ms": round(percentile(itls, 50.0) or 0.0, 2) if itls else None,
            "itl_p95_ms": round(percentile(itls, 95.0) or 0.0, 2) if itls else None,
            "slo_pass_rate": round(sum(1 for r in sub if r.met_slo) / len(sub), 4) if sub else 0.0,
        }

    total_out_tokens = sum(r.output_chunks for r in ok)
    good_out_tokens = sum(r.output_chunks for r in good)
    out_tok_s = total_out_tokens / wall_s if wall_s > 0 else 0.0
    good_out_tok_s = good_out_tokens / wall_s if wall_s > 0 else 0.0
    goodput_rps = len(good) / wall_s if wall_s > 0 else 0.0

    usd_per_sec = gpu_usd_per_hr / 3600.0
    usd_per_1m_all = (usd_per_sec / out_tok_s) * 1e6 if out_tok_s > 0 else None
    usd_per_1m_good = (usd_per_sec / good_out_tok_s) * 1e6 if good_out_tok_s > 0 else None

    return {
        "meta": meta,
        "wall_s": round(wall_s, 3),
        "total_requests": len(results),
        "succeeded": len(ok),
        "failed": len(failed),
        "good_requests": len(good),
        "goodput_req_s": round(goodput_rps, 3),
        "output_tok_s": round(out_tok_s, 2),
        "good_output_tok_s": round(good_out_tok_s, 2),
        "peak_vram_gb": peak_vram_gb,
        "usd_per_1m_out_tokens": round(usd_per_1m_all, 3) if usd_per_1m_all is not None else None,
        "usd_per_1m_good_out_tokens": round(usd_per_1m_good, 3) if usd_per_1m_good is not None else None,
        "overall": _subset_stats(ok),
        "by_class": {
            "short": _subset_stats([r for r in ok if r.prompt_class == "short"]),
            "long": _subset_stats([r for r in ok if r.prompt_class == "long"]),
        },
    }


async def run_benchmark(
    *,
    base_url: str,
    model: str,
    regime: Regime,
    num_requests: int,
    qps: float,
    seed: int,
    ttft_slo_ms: float,
    itl_slo_ms: float,
    gpu_usd_per_hr: float,
    timeout_s: float,
    client: httpx.AsyncClient | None = None,
) -> tuple[list[RequestResult], dict[str, Any]]:
    workload = generate_workload(
        regime=regime,
        num_requests=num_requests,
        qps=qps,
        seed=seed,
    )

    owns_client = client is None
    if client is None:
        client = httpx.AsyncClient(limits=httpx.Limits(max_connections=2000, max_keepalive_connections=200))

    try:
        t0 = time.perf_counter()
        tasks = [
            asyncio.create_task(
                send_one_request(
                    client,
                    base_url,
                    model,
                    item,
                    ttft_slo_ms=ttft_slo_ms,
                    itl_slo_ms=itl_slo_ms,
                    timeout_s=timeout_s,
                )
            )
            for item in workload
        ]
        results = await asyncio.gather(*tasks)
        wall_s = time.perf_counter() - t0

        peak_vram_gb: float | None = None
        server_info: dict[str, Any] = {}
        try:
            snap = await client.get(f"{base_url.rstrip('/')}/metrics/snapshot", timeout=5.0)
            if snap.status_code == 200:
                server_info = snap.json()
                peak_vram_gb = server_info.get("peak_vram_gb")
        except (httpx.HTTPError, ValueError):
            peak_vram_gb = None
    finally:
        if owns_client:
            await client.aclose()

    meta = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_sha": _git_sha(),
        "base_url": base_url,
        "model": model,
        "backend": server_info.get("backend", "external"),
        "regime": regime,
        "num_requests": num_requests,
        "qps": qps,
        "seed": seed,
        "ttft_slo_ms": ttft_slo_ms,
        "itl_slo_ms": itl_slo_ms,
        "gpu_usd_per_hr": gpu_usd_per_hr,
    }
    summary = summarize(
        results,
        wall_s=wall_s,
        gpu_usd_per_hr=gpu_usd_per_hr,
        peak_vram_gb=peak_vram_gb,
        meta=meta,
    )
    return results, summary


def save_artifacts(
    results: list[RequestResult],
    summary: dict[str, Any],
    out_dir: Path,
    run_tag: str,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{run_tag}_requests.csv"
    json_path = out_dir / f"{run_tag}_summary.json"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(results[0]).keys()))
        writer.writeheader()
        for r in results:
            writer.writerow(asdict(r))

    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return csv_path, json_path


def print_summary(summary: dict[str, Any]) -> None:
    m = summary["meta"]
    o = summary["overall"]
    s = summary["by_class"]["short"]
    lg = summary["by_class"]["long"]
    print(
        f"\n=== prefill-lab benchmark | backend={m['backend']} regime={m['regime']} "
        f"qps={m['qps']} n={m['num_requests']} seed={m['seed']} ==="
    )
    print(
        f"Wall: {summary['wall_s']}s | Succeeded: {summary['succeeded']}/{summary['total_requests']} "
        f"(failed={summary['failed']}) | Peak VRAM: {summary['peak_vram_gb']} GB"
    )
    print(
        f"Overall : TTFT p50={o['ttft_p50_ms']}ms p95={o['ttft_p95_ms']}ms | "
        f"ITL p50={o['itl_p50_ms']}ms p95={o['itl_p95_ms']}ms | SLO pass={o['slo_pass_rate']*100:.1f}%"
    )
    if s["count"]:
        print(
            f"  Short ({s['count']:>2}): TTFT p50={s['ttft_p50_ms']}ms p95={s['ttft_p95_ms']}ms | "
            f"ITL p95={s['itl_p95_ms']}ms | SLO pass={s['slo_pass_rate']*100:.1f}%"
        )
    if lg["count"]:
        print(
            f"  Long  ({lg['count']:>2}): TTFT p50={lg['ttft_p50_ms']}ms p95={lg['ttft_p95_ms']}ms | "
            f"ITL p95={lg['itl_p95_ms']}ms | SLO pass={lg['slo_pass_rate']*100:.1f}%"
        )
    print(
        f"Throughput: {summary['output_tok_s']} tok/s | Goodput: {summary['goodput_req_s']} req/s "
        f"({summary['good_output_tok_s']} good tok/s) | "
        f"$/1M out={summary['usd_per_1m_out_tokens']} | $/1M good={summary['usd_per_1m_good_out_tokens']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="SSE streaming benchmark harness for prefill-lab.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="qwen2.5-3b-instruct")
    parser.add_argument("--regime", choices=["short", "long", "mixed"], default="mixed")
    parser.add_argument("--num-requests", type=int, default=20)
    parser.add_argument("--qps", type=float, default=2.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ttft-slo-ms", type=float, default=1000.0)
    parser.add_argument("--itl-slo-ms", type=float, default=50.0)
    parser.add_argument("--gpu-usd-per-hr", type=float, default=0.45)
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--out-dir", type=Path, default=Path("results/local_scratch"))
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    results, summary = asyncio.run(
        run_benchmark(
            base_url=args.base_url,
            model=args.model,
            regime=args.regime,
            num_requests=args.num_requests,
            qps=args.qps,
            seed=args.seed,
            ttft_slo_ms=args.ttft_slo_ms,
            itl_slo_ms=args.itl_slo_ms,
            gpu_usd_per_hr=args.gpu_usd_per_hr,
            timeout_s=args.timeout_s,
        )
    )
    print_summary(summary)
    tag = args.tag or f"{summary['meta']['backend']}_{args.regime}_qps{args.qps}_seed{args.seed}"
    csv_path, json_path = save_artifacts(results, summary, args.out_dir, tag)
    print(f"Saved: {csv_path} & {json_path}\n")


if __name__ == "__main__":
    main()
