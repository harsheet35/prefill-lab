"""Reproducible OpenAI-compatible SSE streaming benchmark harness.

Measurement guarantees:
- Warmup requests (both short and long shapes) + `POST /metrics/reset` before
  measured sweeps so CUDA context init and stale peak VRAM never pollute results.
- TTFT starts at actual HTTP dispatch (`dispatched_at`) and ends at the first
  non-empty generated content delta (ignoring role-only and empty deltas).
  `schedule_lag_ms` is recorded separately.
- Never conflates SSE chunks with tokens:
  - Uses `stream_options={"include_usage": True}` to read true `prompt_tokens`
    and `completion_tokens` from the server.
  - Reports true `tpot_ms = (last_content_t - first_content_t) / (completion_tokens - 1)`
    (None when `completion_tokens < 2`).
  - Labels client-side inter-chunk timing honestly as `mean_icl_ms` / `p95_icl_ms`.
- Joins server-side `queue_wait_ms`, `prefill_ms`, and `queue_depth_at_enqueue`
  from `/metrics/snapshot` when available so queue wait is never mistaken for
  compute time.
- Fails closed on premature EOF (disconnect before `[DONE]`), HTTP errors,
  timeouts, or empty output, and keeps ALL failures in the SLO denominator.
- Pins full 40-char Git SHA, dirty flag, workload SHA-256, server environment,
  offered vs. achieved QPS, peak concurrency, and token counts by language.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import subprocess
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from prefill_lab.workload import Regime, WorkloadItem, generate_workload, workload_sha256


@dataclass
class RequestResult:
    request_id: str
    prompt_class: str
    language: str
    arrival_offset_s: float
    schedule_lag_ms: float
    approx_prompt_tokens: int
    prompt_tokens: int | None
    max_tokens: int
    content_chunks: int
    completion_tokens: int | None
    ttft_ms: float | None
    tpot_ms: float | None
    mean_icl_ms: float | None
    p95_icl_ms: float | None
    e2e_ms: float
    server_queue_wait_ms: float | None
    server_prefill_ms: float | None
    queue_depth_at_enqueue: int | None
    status_code: int
    saw_done: bool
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


def _git_provenance() -> dict[str, Any]:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        )
        return {"git_sha": sha, "git_dirty": dirty}
    except (subprocess.SubprocessError, OSError):
        return {"git_sha": "unknown", "git_dirty": None}


async def send_one_request(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    item: WorkloadItem,
    *,
    sweep_start_s: float,
    ttft_slo_ms: float,
    tpot_slo_ms: float,
    timeout_s: float,
) -> RequestResult:
    planned_s = sweep_start_s + item.arrival_offset_s
    delay_s = planned_s - time.perf_counter()
    if delay_s > 0:
        await asyncio.sleep(delay_s)

    t_dispatch = time.perf_counter()
    schedule_lag_ms = max(0.0, (t_dispatch - planned_s) * 1000.0)

    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    payload = {
        "model": model,
        "messages": item.messages,
        "max_tokens": item.max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    headers = {"X-Request-Id": item.request_id}

    chunk_times: list[float] = []
    status_code = 0
    saw_done = False
    usage_prompt_tokens: int | None = None
    usage_completion_tokens: int | None = None
    error = ""

    try:
        async with asyncio.timeout(timeout_s):
            async with client.stream(
                "POST",
                url,
                json=payload,
                headers=headers,
                timeout=timeout_s,
            ) as resp:
                status_code = resp.status_code
                if resp.status_code != 200:
                    body = (await resp.aread()).decode("utf-8", errors="replace")[:200]
                    error = f"HTTP {resp.status_code}: {body}"
                else:
                    # Incremental UTF-8 decode handles multi-byte Indic/CJK characters split across bytes.
                    async for line in resp.aiter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        data = line[len("data:") :].strip()
                        if data == "[DONE]":
                            saw_done = True
                            break
                        chunk = json.loads(data)
                        usage = chunk.get("usage")
                        if isinstance(usage, dict):
                            if usage.get("prompt_tokens") is not None:
                                usage_prompt_tokens = int(usage["prompt_tokens"])
                            if usage.get("completion_tokens") is not None:
                                usage_completion_tokens = int(usage["completion_tokens"])
                        choices = chunk.get("choices") or []
                        if choices:
                            delta = choices[0].get("delta") or {}
                            content = delta.get("content")
                            # Ignore role-only events and empty string deltas.
                            if isinstance(content, str) and len(content) > 0:
                                chunk_times.append(time.perf_counter())
    except TimeoutError:
        error = f"TimeoutError: exceeded {timeout_s}s"
    except (httpx.HTTPError, json.JSONDecodeError, ValueError, UnicodeDecodeError) as exc:
        error = f"{type(exc).__name__}: {exc}"

    t_end = time.perf_counter()
    e2e_ms = (t_end - t_dispatch) * 1000.0

    if not error and not saw_done:
        error = "premature_eof_before_done"
    elif not error and not chunk_times:
        error = "empty_output"

    if error:
        return RequestResult(
            request_id=item.request_id,
            prompt_class=item.prompt_class,
            language=item.language,
            arrival_offset_s=item.arrival_offset_s,
            schedule_lag_ms=round(schedule_lag_ms, 2),
            approx_prompt_tokens=item.approx_prompt_tokens,
            prompt_tokens=usage_prompt_tokens,
            max_tokens=item.max_tokens,
            content_chunks=len(chunk_times),
            completion_tokens=usage_completion_tokens,
            ttft_ms=None,
            tpot_ms=None,
            mean_icl_ms=None,
            p95_icl_ms=None,
            e2e_ms=round(e2e_ms, 2),
            server_queue_wait_ms=None,
            server_prefill_ms=None,
            queue_depth_at_enqueue=None,
            status_code=status_code,
            saw_done=saw_done,
            error=error,
            met_slo=False,
        )

    ttft_ms = (chunk_times[0] - t_dispatch) * 1000.0
    icls = [(chunk_times[i] - chunk_times[i - 1]) * 1000.0 for i in range(1, len(chunk_times))]
    mean_icl_ms = (sum(icls) / len(icls)) if icls else None
    p95_icl_ms = percentile(icls, 95.0) if icls else None

    # True TPOT requires server-reported token count >= 2; undefined below 2 tokens.
    tpot_ms: float | None = None
    if usage_completion_tokens is not None and usage_completion_tokens >= 2:
        tpot_ms = ((chunk_times[-1] - chunk_times[0]) * 1000.0) / (usage_completion_tokens - 1)

    # SLO check: must meet TTFT budget AND (TPOT if defined, else p95 ICL if multi-chunk).
    decode_metric = tpot_ms if tpot_ms is not None else (p95_icl_ms or 0.0)
    met_slo = (ttft_ms <= ttft_slo_ms) and (decode_metric <= tpot_slo_ms)

    return RequestResult(
        request_id=item.request_id,
        prompt_class=item.prompt_class,
        language=item.language,
        arrival_offset_s=item.arrival_offset_s,
        schedule_lag_ms=round(schedule_lag_ms, 2),
        approx_prompt_tokens=item.approx_prompt_tokens,
        prompt_tokens=usage_prompt_tokens,
        max_tokens=item.max_tokens,
        content_chunks=len(chunk_times),
        completion_tokens=usage_completion_tokens,
        ttft_ms=round(ttft_ms, 2),
        tpot_ms=round(tpot_ms, 2) if tpot_ms is not None else None,
        mean_icl_ms=round(mean_icl_ms, 2) if mean_icl_ms is not None else None,
        p95_icl_ms=round(p95_icl_ms, 2) if p95_icl_ms is not None else None,
        e2e_ms=round(e2e_ms, 2),
        server_queue_wait_ms=None,
        server_prefill_ms=None,
        queue_depth_at_enqueue=None,
        status_code=status_code,
        saw_done=saw_done,
        error="",
        met_slo=met_slo,
    )


def summarize(
    results: list[RequestResult],
    *,
    wall_s: float,
    offered_qps: float,
    gpu_usd_per_hr: float,
    peak_vram_gb: float | None,
    peak_concurrency: int | None,
    meta: dict[str, Any],
) -> dict[str, Any]:
    ok = [r for r in results if not r.error]
    failed = [r for r in results if r.error]
    good = [r for r in ok if r.met_slo]

    def _subset_stats(sub_all: list[RequestResult]) -> dict[str, Any]:
        sub_ok = [r for r in sub_all if not r.error]
        ttfts = [r.ttft_ms for r in sub_ok if r.ttft_ms is not None]
        tpots = [r.tpot_ms for r in sub_ok if r.tpot_ms is not None]
        icls = [r.p95_icl_ms for r in sub_ok if r.p95_icl_ms is not None]
        q_waits = [r.server_queue_wait_ms for r in sub_ok if r.server_queue_wait_ms is not None]
        prefills = [r.server_prefill_ms for r in sub_ok if r.server_prefill_ms is not None]
        lags = [r.schedule_lag_ms for r in sub_all]
        # Failures ALWAYS stay in the SLO pass-rate denominator.
        slo_rate = (sum(1 for r in sub_all if r.met_slo) / len(sub_all)) if sub_all else 0.0
        return {
            "offered": len(sub_all),
            "succeeded": len(sub_ok),
            "failed": len(sub_all) - len(sub_ok),
            "ttft_p50_ms": round(percentile(ttfts, 50.0) or 0.0, 2) if ttfts else None,
            "ttft_p95_ms": round(percentile(ttfts, 95.0) or 0.0, 2) if ttfts else None,
            "tpot_p50_ms": round(percentile(tpots, 50.0) or 0.0, 2) if tpots else None,
            "tpot_p95_ms": round(percentile(tpots, 95.0) or 0.0, 2) if tpots else None,
            "icl_p95_ms": round(percentile(icls, 95.0) or 0.0, 2) if icls else None,
            "server_queue_wait_p95_ms": round(percentile(q_waits, 95.0) or 0.0, 2) if q_waits else None,
            "server_prefill_p50_ms": round(percentile(prefills, 50.0) or 0.0, 2) if prefills else None,
            "schedule_lag_p95_ms": round(percentile(lags, 95.0) or 0.0, 2) if lags else None,
            "slo_pass_rate": round(slo_rate, 4),
        }

    # Token accounting by language (prefers true server token count when present).
    tokens_by_lang: dict[str, dict[str, int]] = defaultdict(
        lambda: {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0}
    )
    for r in ok:
        entry = tokens_by_lang[r.language]
        entry["requests"] += 1
        entry["prompt_tokens"] += r.prompt_tokens if r.prompt_tokens is not None else r.approx_prompt_tokens
        entry["completion_tokens"] += r.completion_tokens if r.completion_tokens is not None else r.content_chunks

    def _out_tokens(r: RequestResult) -> int:
        return r.completion_tokens if r.completion_tokens is not None else r.content_chunks

    total_out_tokens = sum(_out_tokens(r) for r in ok)
    good_out_tokens = sum(_out_tokens(r) for r in good)
    out_tok_s = total_out_tokens / wall_s if wall_s > 0 else 0.0
    good_out_tok_s = good_out_tokens / wall_s if wall_s > 0 else 0.0
    achieved_rps = len(ok) / wall_s if wall_s > 0 else 0.0
    goodput_rps = len(good) / wall_s if wall_s > 0 else 0.0

    usd_per_sec = gpu_usd_per_hr / 3600.0
    usd_per_1m_all = (usd_per_sec / out_tok_s) * 1e6 if out_tok_s > 0 else None
    usd_per_1m_good = (usd_per_sec / good_out_tok_s) * 1e6 if good_out_tok_s > 0 else None

    error_breakdown: dict[str, int] = defaultdict(int)
    for r in failed:
        key = r.error.split(":", 1)[0]
        error_breakdown[key] += 1

    return {
        "meta": meta,
        "wall_s": round(wall_s, 3),
        "offered_qps": offered_qps,
        "achieved_req_s": round(achieved_rps, 3),
        "goodput_req_s": round(goodput_rps, 3),
        "total_requests": len(results),
        "succeeded": len(ok),
        "failed": len(failed),
        "error_breakdown": dict(error_breakdown),
        "good_requests": len(good),
        "output_tok_s": round(out_tok_s, 2),
        "good_output_tok_s": round(good_out_tok_s, 2),
        "peak_vram_gb": peak_vram_gb,
        "peak_concurrency": peak_concurrency,
        "usd_per_1m_out_tokens": round(usd_per_1m_all, 3) if usd_per_1m_all is not None else None,
        "usd_per_1m_good_out_tokens": round(usd_per_1m_good, 3) if usd_per_1m_good is not None else None,
        "tokens_by_language": dict(tokens_by_lang),
        "overall": _subset_stats(results),
        "by_class": {
            "short": _subset_stats([r for r in results if r.prompt_class == "short"]),
            "long": _subset_stats([r for r in results if r.prompt_class == "long"]),
        },
    }


async def _warmup_server(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    warmup_requests: int,
    timeout_s: float,
) -> None:
    if warmup_requests <= 0:
        return
    # Warm both short and long prompt shapes sequentially so CUDA kernels/cuBLAS are compiled.
    short_items = generate_workload(
        regime="short",
        num_requests=max(1, warmup_requests // 2),
        qps=100.0,
        seed=9001,
        short_max_tokens=16,
    )
    long_items = generate_workload(
        regime="long",
        num_requests=max(1, warmup_requests - len(short_items)),
        qps=100.0,
        seed=9002,
        long_prompt_tokens=512,
        long_max_tokens=16,
    )
    for idx, item in enumerate(short_items + long_items):
        warm_item = WorkloadItem(
            request_id=f"warmup-{idx}",
            arrival_offset_s=0.0,
            prompt_class=item.prompt_class,
            language=item.language,
            messages=item.messages,
            approx_prompt_tokens=item.approx_prompt_tokens,
            max_tokens=item.max_tokens,
        )
        await send_one_request(
            client,
            base_url,
            model,
            warm_item,
            sweep_start_s=time.perf_counter(),
            ttft_slo_ms=60_000.0,
            tpot_slo_ms=60_000.0,
            timeout_s=timeout_s,
        )


async def run_benchmark(
    *,
    base_url: str,
    model: str,
    regime: Regime,
    num_requests: int,
    qps: float,
    seed: int,
    ttft_slo_ms: float,
    tpot_slo_ms: float,
    gpu_usd_per_hr: float,
    timeout_s: float,
    warmup_requests: int = 0,
    client: httpx.AsyncClient | None = None,
) -> tuple[list[RequestResult], dict[str, Any]]:
    workload = generate_workload(
        regime=regime,
        num_requests=num_requests,
        qps=qps,
        seed=seed,
    )
    w_hash = workload_sha256(workload)

    owns_client = client is None
    if client is None:
        client = httpx.AsyncClient(
            limits=httpx.Limits(max_connections=2000, max_keepalive_connections=200)
        )

    try:
        if warmup_requests > 0:
            await _warmup_server(client, base_url, model, warmup_requests, timeout_s)

        # Reset peak VRAM and telemetry right before measured sweep.
        try:
            await client.post(f"{base_url.rstrip('/')}/metrics/reset", timeout=5.0)
        except httpx.HTTPError:
            pass

        t0 = time.perf_counter()
        tasks = [
            asyncio.create_task(
                send_one_request(
                    client,
                    base_url,
                    model,
                    item,
                    sweep_start_s=t0,
                    ttft_slo_ms=ttft_slo_ms,
                    tpot_slo_ms=tpot_slo_ms,
                    timeout_s=timeout_s,
                )
            )
            for item in workload
        ]
        results = await asyncio.gather(*tasks)
        wall_s = time.perf_counter() - t0

        peak_vram_gb: float | None = None
        peak_concurrency: int | None = None
        server_info: dict[str, Any] = {}
        server_env: dict[str, Any] = {}

        try:
            snap = await client.get(f"{base_url.rstrip('/')}/metrics/snapshot", timeout=5.0)
            if snap.status_code == 200:
                server_info = snap.json()
                peak_vram_gb = server_info.get("peak_vram_gb")
                peak_concurrency = server_info.get("peak_concurrency")
                records = server_info.get("request_records") or {}
                for r in results:
                    rec = records.get(r.request_id)
                    if isinstance(rec, dict):
                        r.server_queue_wait_ms = rec.get("queue_wait_ms")
                        r.server_prefill_ms = rec.get("prefill_ms")
                        r.queue_depth_at_enqueue = rec.get("queue_depth_at_enqueue")
                        if r.prompt_tokens is None and rec.get("prompt_tokens") is not None:
                            r.prompt_tokens = int(rec["prompt_tokens"])
                        if r.completion_tokens is None and rec.get("completion_tokens") is not None:
                            r.completion_tokens = int(rec["completion_tokens"])
        except (httpx.HTTPError, ValueError):
            peak_vram_gb = None

        try:
            env_resp = await client.get(f"{base_url.rstrip('/')}/metrics/env", timeout=5.0)
            if env_resp.status_code == 200:
                server_env = env_resp.json()
        except (httpx.HTTPError, ValueError):
            server_env = {}
    finally:
        if owns_client:
            await client.aclose()

    meta = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        **_git_provenance(),
        "base_url": base_url,
        "model": model,
        "backend": server_info.get("backend", "external"),
        "regime": regime,
        "num_requests": num_requests,
        "qps": qps,
        "seed": seed,
        "warmup_requests": warmup_requests,
        "workload_sha256": w_hash,
        "ttft_slo_ms": ttft_slo_ms,
        "tpot_slo_ms": tpot_slo_ms,
        "gpu_usd_per_hr": gpu_usd_per_hr,
        "server_env": server_env,
    }
    summary = summarize(
        results,
        wall_s=wall_s,
        offered_qps=qps,
        gpu_usd_per_hr=gpu_usd_per_hr,
        peak_vram_gb=peak_vram_gb,
        peak_concurrency=peak_concurrency,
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
        f"offered_qps={summary['offered_qps']} achieved_rps={summary['achieved_req_s']} "
        f"n={m['num_requests']} seed={m['seed']} ==="
    )
    print(
        f"Wall: {summary['wall_s']}s | Succeeded: {summary['succeeded']}/{summary['total_requests']} "
        f"(failed={summary['failed']}) | Peak Conc: {summary['peak_concurrency']} | "
        f"Peak VRAM: {summary['peak_vram_gb']} GB"
    )
    print(
        f"Overall : TTFT p50={o['ttft_p50_ms']}ms p95={o['ttft_p95_ms']}ms "
        f"(srv_q_p95={o['server_queue_wait_p95_ms']}ms, srv_prefill_p50={o['server_prefill_p50_ms']}ms) | "
        f"TPOT p50={o['tpot_p50_ms']}ms p95={o['tpot_p95_ms']}ms | "
        f"SLO pass={o['slo_pass_rate']*100:.1f}%"
    )
    if s["offered"]:
        print(
            f"  Short ({s['succeeded']}/{s['offered']}): TTFT p50={s['ttft_p50_ms']}ms "
            f"p95={s['ttft_p95_ms']}ms (q_p95={s['server_queue_wait_p95_ms']}ms) | "
            f"TPOT p95={s['tpot_p95_ms']}ms | SLO pass={s['slo_pass_rate']*100:.1f}%"
        )
    if lg["offered"]:
        print(
            f"  Long  ({lg['succeeded']}/{lg['offered']}): TTFT p50={lg['ttft_p50_ms']}ms "
            f"p95={lg['ttft_p95_ms']}ms (q_p95={lg['server_queue_wait_p95_ms']}ms) | "
            f"TPOT p95={lg['tpot_p95_ms']}ms | SLO pass={lg['slo_pass_rate']*100:.1f}%"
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
    parser.add_argument("--warmup", type=int, default=4, help="Warmup requests before resetting metrics")
    parser.add_argument("--repeats", type=int, default=1, help="Repeat identical trace N times")
    parser.add_argument("--ttft-slo-ms", type=float, default=1000.0)
    parser.add_argument("--tpot-slo-ms", type=float, default=50.0)
    parser.add_argument("--gpu-usd-per-hr", type=float, default=0.45)
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--out-dir", type=Path, default=Path("results/local_scratch"))
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    for rep in range(1, args.repeats + 1):
        results, summary = asyncio.run(
            run_benchmark(
                base_url=args.base_url,
                model=args.model,
                regime=args.regime,
                num_requests=args.num_requests,
                qps=args.qps,
                seed=args.seed,
                ttft_slo_ms=args.ttft_slo_ms,
                tpot_slo_ms=args.tpot_slo_ms,
                gpu_usd_per_hr=args.gpu_usd_per_hr,
                timeout_s=args.timeout_s,
                warmup_requests=args.warmup if rep == 1 else 0,
            )
        )
        print_summary(summary)
        base_tag = args.tag or f"{summary['meta']['backend']}_{args.regime}_qps{args.qps}_seed{args.seed}"
        tag = f"{base_tag}_r{rep}" if args.repeats > 1 else base_tag
        csv_path, json_path = save_artifacts(results, summary, args.out_dir, tag)
        print(f"Saved: {csv_path} & {json_path}")


if __name__ == "__main__":
    main()
