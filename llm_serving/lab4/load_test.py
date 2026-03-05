from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from dataclasses import dataclass, field

import aiohttp

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

SERVER_URL = "http://localhost:8000"
MODEL_NAME = "llama3-8b"
MAX_TOKENS = 100

_PROMPTS = [
    "What is machine learning?",
    "Explain black holes in the universe.",
    "Write hello world in Python.",
    "What is the capital of Japan?",
    "Describe the water cycle briefly.",
]

CONCURRENCY_LEVELS = [1, 4, 8, 16, 32]
REQUESTS_PER_LEVEL = 50


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass
class RunResult:
    concurrency: int
    n_success: int
    n_total: int
    throughput_tps: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float

    @property
    def success_rate(self) -> float:
        return self.n_success / self.n_total * 100


# ---------------------------------------------------------------------------
# Core
# ---------------------------------------------------------------------------


async def _single_request(
    session: aiohttp.ClientSession,
    server_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
) -> dict:
    start = time.perf_counter()
    ttft: float | None = None
    n_tokens = 0

    try:
        async with session.post(
            f"{server_url}/v1/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": True,
                "max_tokens": max_tokens,
            },
            timeout=aiohttp.ClientTimeout(total=30),
        ) as resp:
            async for raw in resp.content:
                line = raw.decode().strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                data = json.loads(line[6:])
                content = (data.get("choices") or [{}])[0].get("delta", {}).get("content")
                if content:
                    if ttft is None:
                        ttft = (time.perf_counter() - start) * 1000
                    n_tokens += 1

        return {
            "ttft_ms": ttft or 9999.0,
            "e2e_ms": (time.perf_counter() - start) * 1000,
            "n_tokens": n_tokens,
            "ok": True,
        }
    except Exception:
        return {"ttft_ms": 9999.0, "e2e_ms": 9999.0, "n_tokens": 0, "ok": False}


async def run_level(
    server_url: str,
    model: str,
    concurrency: int,
    n_requests: int,
) -> RunResult:
    semaphore = asyncio.Semaphore(concurrency)

    async def bounded(i: int) -> dict:
        prompt = _PROMPTS[i % len(_PROMPTS)]
        async with semaphore:
            return await _single_request(session, server_url, model, prompt, MAX_TOKENS)

    connector = aiohttp.TCPConnector(limit=concurrency + 5)
    async with aiohttp.ClientSession(connector=connector) as session:
        wall_start = time.perf_counter()
        raw = await asyncio.gather(*[bounded(i) for i in range(n_requests)])
        wall_time = time.perf_counter() - wall_start

    success = [r for r in raw if r["ok"]]
    ttfts = sorted(r["ttft_ms"] for r in success)
    n = len(ttfts)
    total_tokens = sum(r["n_tokens"] for r in success)

    def pct(p: float) -> float:
        return ttfts[min(int(n * p / 100), n - 1)]

    return RunResult(
        concurrency=concurrency,
        n_success=n,
        n_total=n_requests,
        throughput_tps=total_tokens / wall_time,
        ttft_p50_ms=statistics.median(ttfts) if ttfts else 9999,
        ttft_p95_ms=pct(95) if n > 20 else ttfts[-1] if ttfts else 9999,
        ttft_p99_ms=pct(99) if n > 100 else ttfts[-1] if ttfts else 9999,
    )


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def print_results(results: list[RunResult]) -> None:
    W = 76
    print(f"\n{'=' * W}")
    print("  LOAD TEST RESULTS")
    print(f"{'=' * W}")

    baseline = results[0].throughput_tps
    header = (
        f"  {'Concur':>6}  {'Throughput':>14}  {'Gain':>6}  "
        f"{'TTFT P50':>9}  {'TTFT P95':>9}  {'Success':>7}"
    )
    print(f"\n{header}")
    print(f"  {'-' * (W - 2)}")

    for r in results:
        gain = r.throughput_tps / baseline
        ttft_flag = "OK" if r.ttft_p95_ms < 500 else "SLOW"
        print(
            f"  {r.concurrency:>6}"
            f"  {r.throughput_tps:>9.1f} tok/s"
            f"  {gain:>5.1f}x"
            f"  {r.ttft_p50_ms:>7.0f}ms"
            f"  {r.ttft_p95_ms:>7.0f}ms [{ttft_flag}]"
            f"  {r.success_rate:>6.1f}%"
        )

    print(f"\n{'=' * W}")
    peak = max(results, key=lambda r: r.throughput_tps)
    safe = [r for r in results if r.ttft_p95_ms < 500]
    print(f"  Peak throughput : c={peak.concurrency}  {peak.throughput_tps:.1f} tok/s")
    if safe:
        print(f"  P95 < 500ms up to : c={safe[-1].concurrency}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


async def run(server_url: str, model: str, levels: list[int], n_requests: int) -> None:
    print("=" * 76)
    print(f"  LOAD TEST  —  {model}  @  {server_url}")
    print("=" * 76)
    print()

    results: list[RunResult] = []
    for c in levels:
        print(f"  concurrency={c:3d}  ({n_requests} requests)...", end=" ", flush=True)
        r = await run_level(server_url, model, c, n_requests)
        results.append(r)
        print(f"{r.throughput_tps:.0f} tok/s  TTFT-P95={r.ttft_p95_ms:.0f}ms  success={r.success_rate:.0f}%")

    print_results(results)


def main() -> None:
    parser = argparse.ArgumentParser(description="Load test a vLLM-compatible server")
    parser.add_argument("--url", default=SERVER_URL)
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--concurrency", nargs="+", type=int, default=CONCURRENCY_LEVELS, metavar="N")
    parser.add_argument("--requests", type=int, default=REQUESTS_PER_LEVEL)
    args = parser.parse_args()

    asyncio.run(run(args.url, args.model, args.concurrency, args.requests))


if __name__ == "__main__":
    main()
