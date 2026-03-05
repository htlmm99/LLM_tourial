from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from dataclasses import dataclass

import aiohttp

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

SERVER_URL = "http://localhost:8000/v1"
MODEL_NAME = "llama3-8b"

# Mix of short/medium/long prompts to simulate real traffic
_BASE_PROMPTS: list[tuple[str, int]] = [
    ("What is the capital of Vietnam?",                              20),
    ("Explain gradient descent in 2 sentences.",                    80),
    ("Write a Python function to compute Fibonacci with memoization.", 200),
]
PROMPTS = _BASE_PROMPTS * 40  # 120 total

CONCURRENCY_LEVELS = [1, 4, 8, 16, 32, 64]
REQUESTS_PER_LEVEL = 60


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class LevelResult:
    concurrency: int
    throughput_tps: float
    rps: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    success_rate: float


# ---------------------------------------------------------------------------
# Core
# ---------------------------------------------------------------------------

async def _streaming_request(
    session: aiohttp.ClientSession,
    server_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
) -> dict:
    start = time.perf_counter()
    ttft: float | None = None
    n_tokens = 0

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "max_tokens": max_tokens,
    }

    try:
        async with session.post(
            f"{server_url}/chat/completions",
            json=payload,
            timeout=aiohttp.ClientTimeout(total=60),
        ) as resp:
            async for raw_line in resp.content:
                line = raw_line.decode().strip()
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
) -> LevelResult:
    print(f"  concurrency={concurrency:3d}  ({n_requests} requests)...", end=" ", flush=True)

    semaphore = asyncio.Semaphore(concurrency)

    async def bounded(prompt: str, max_tokens: int) -> dict:
        async with semaphore:
            return await _streaming_request(session, server_url, model, prompt, max_tokens)

    connector = aiohttp.TCPConnector(limit=concurrency + 10)
    async with aiohttp.ClientSession(connector=connector) as session:
        wall_start = time.perf_counter()
        tasks = [bounded(p, t) for p, t in PROMPTS[:n_requests]]
        raw = await asyncio.gather(*tasks)
        wall_time = time.perf_counter() - wall_start

    success = [r for r in raw if r["ok"]]
    ttfts = sorted(r["ttft_ms"] for r in success)
    n = len(ttfts)
    total_tokens = sum(r["n_tokens"] for r in success)

    def pct(lst: list[float], p: float) -> float:
        idx = min(int(len(lst) * p / 100), len(lst) - 1)
        return lst[idx]

    result = LevelResult(
        concurrency=concurrency,
        throughput_tps=total_tokens / wall_time,
        rps=len(success) / wall_time,
        ttft_p50_ms=statistics.median(ttfts) if ttfts else 9999,
        ttft_p95_ms=pct(ttfts, 95) if n > 20 else ttfts[-1],
        ttft_p99_ms=pct(ttfts, 99) if n > 100 else ttfts[-1],
        success_rate=len(success) / n_requests * 100,
    )
    print(f"{result.throughput_tps:.0f} tok/s  TTFT-P95={result.ttft_p95_ms:.0f}ms")
    return result


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_results(results: list[LevelResult]) -> None:
    W = 80
    print(f"\n{'=' * W}")
    print("  BATCHING BENCHMARK — RESULTS")
    print(f"{'=' * W}")

    baseline = results[0].throughput_tps
    header = (
        f"  {'Concur':>6}  {'Throughput':>14}  {'Gain':>6}  "
        f"{'RPS':>5}  {'TTFT P50':>9}  {'TTFT P95':>9}  {'Success':>7}"
    )
    print(f"\n{header}")
    print(f"  {'-' * (W - 2)}")

    for r in results:
        gain = r.throughput_tps / baseline
        ttft_flag = "OK" if r.ttft_p95_ms < 500 else "SLOW"
        print(
            f"  {r.concurrency:>6}"
            f"  {r.throughput_tps:>9.0f} tok/s"
            f"  {gain:>5.1f}x"
            f"  {r.rps:>5.1f}"
            f"  {r.ttft_p50_ms:>7.0f}ms"
            f"  {r.ttft_p95_ms:>7.0f}ms [{ttft_flag}]"
            f"  {r.success_rate:>6.1f}%"
        )

    peak = max(results, key=lambda r: r.throughput_tps)
    sweet = next(
        (r for r in results if r.ttft_p95_ms < 500 and r.throughput_tps == peak.throughput_tps),
        peak,
    )

    print(f"\n{'=' * W}")
    print(f"  Peak throughput   : concurrency={peak.concurrency}  →  {peak.throughput_tps:.0f} tok/s  ({peak.throughput_tps / baseline:.1f}x vs c=1)")
    print(f"  P95 TTFT < 500ms  : up to concurrency={sweet.concurrency}")
    print()
    print("  Takeaway: vLLM continuous batching amortizes prefill cost across")
    print("  concurrent requests. Throughput scales near-linearly until GPU is")
    print("  saturated; TTFT degrades only when the queue is full.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

async def run(server_url: str, model: str, levels: list[int], n_requests: int) -> None:
    print("=" * 80)
    print(f"  BATCHING BENCHMARK  —  {model}  @  {server_url}")
    print("=" * 80)
    print()

    results: list[LevelResult] = []
    for c in levels:
        r = await run_level(server_url, model, c, n_requests)
        results.append(r)

    print_results(results)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark vLLM at different concurrency levels")
    parser.add_argument("--url", default=SERVER_URL)
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--concurrency", nargs="+", type=int, default=CONCURRENCY_LEVELS,
                        metavar="N", help="Concurrency levels to test")
    parser.add_argument("--requests", type=int, default=REQUESTS_PER_LEVEL,
                        help="Requests per concurrency level")
    args = parser.parse_args()

    asyncio.run(run(args.url, args.model, args.concurrency, args.requests))


if __name__ == "__main__":
    main()
