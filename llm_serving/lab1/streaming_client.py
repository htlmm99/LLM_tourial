from __future__ import annotations

import argparse
import asyncio
import time
from dataclasses import dataclass

from openai import AsyncOpenAI

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

# GPU defaults
SERVER_URL = "http://localhost:8000/v1"
MODEL_NAME = "llama3-8b"
MAX_TOKENS = 200

# TTFT target varies by hardware: GPU < 500ms, CPU expect 2000–5000ms
TTFT_TARGET_MS = 500

TEST_PROMPTS = [
    "Hello! What's your name?",
    "Explain gradient descent in 3 sentences.",
    "Write a Python function that computes Fibonacci numbers using memoization.",
]


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass
class RequestMetrics:
    ttft_ms: float = 0.0
    total_tokens: int = 0
    e2e_ms: float = 0.0

    @property
    def throughput_tps(self) -> float:
        if self.e2e_ms == 0:
            return 0.0
        return self.total_tokens / (self.e2e_ms / 1000)

    @property
    def ttft_ok(self) -> bool:
        return self.ttft_ms < TTFT_TARGET_MS


# ---------------------------------------------------------------------------
# Core
# ---------------------------------------------------------------------------


async def stream_request(
    client: AsyncOpenAI,
    model: str,
    prompt: str,
    max_tokens: int = MAX_TOKENS,
) -> tuple[RequestMetrics, str]:
    """Stream a single chat completion and collect latency metrics."""
    metrics = RequestMetrics()
    chunks: list[str] = []
    ttft_recorded = False
    start = time.perf_counter()

    stream = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        stream=True,
        max_tokens=max_tokens,
        stream_options={"include_usage": True},
    )

    async for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices else None

        if delta:
            if not ttft_recorded:
                metrics.ttft_ms = (time.perf_counter() - start) * 1000
                ttft_recorded = True
            chunks.append(delta)
            print(delta, end="", flush=True)

        # Last chunk carries token usage
        if chunk.usage:
            metrics.total_tokens = chunk.usage.completion_tokens

    metrics.e2e_ms = (time.perf_counter() - start) * 1000
    return metrics, "".join(chunks)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def print_metrics(metrics: RequestMetrics) -> None:
    status = "OK" if metrics.ttft_ok else f"SLOW (target < {TTFT_TARGET_MS}ms)"
    print(f"\n\n  TTFT:       {metrics.ttft_ms:7.1f} ms  [{status}]")
    print(f"  Tokens:     {metrics.total_tokens:7d}")
    print(f"  E2E:        {metrics.e2e_ms:7.0f} ms")
    print(f"  Throughput: {metrics.throughput_tps:7.1f} tok/s")


def print_summary(all_metrics: list[RequestMetrics]) -> None:
    ttfts = [m.ttft_ms for m in all_metrics]
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  Requests : {len(all_metrics)}")
    print(f"  TTFT avg : {sum(ttfts) / len(ttfts):.1f} ms")
    print(f"  TTFT min : {min(ttfts):.1f} ms")
    print(f"  TTFT max : {max(ttfts):.1f} ms")
    failures = sum(1 for m in all_metrics if not m.ttft_ok)
    if failures:
        print(f"  Failures : {failures}/{len(all_metrics)} exceeded {TTFT_TARGET_MS}ms target")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


async def run_benchmark(server_url: str, model: str) -> None:
    client = AsyncOpenAI(base_url=server_url, api_key="none")

    print("=" * 60)
    print(f"LLM STREAMING BENCHMARK  —  {model}")
    print(f"Server: {server_url}")
    print("=" * 60)

    all_metrics: list[RequestMetrics] = []

    for i, prompt in enumerate(TEST_PROMPTS, start=1):
        print(f"\n[{i}/{len(TEST_PROMPTS)}] {prompt[:60]}")
        print("-" * 60)

        metrics, _ = await stream_request(client, model, prompt)
        all_metrics.append(metrics)
        print_metrics(metrics)

        if i < len(TEST_PROMPTS):
            await asyncio.sleep(0.5)

    print_summary(all_metrics)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=SERVER_URL, help="vLLM server base URL")
    parser.add_argument("--model", default=MODEL_NAME, help="Model name as served")
    parser.add_argument("--ttft-target", type=int, default=TTFT_TARGET_MS, metavar="MS",
                        help="TTFT target in milliseconds (default: 500)")
    args = parser.parse_args()

    global TTFT_TARGET_MS
    TTFT_TARGET_MS = args.ttft_target

    asyncio.run(run_benchmark(args.url, args.model))


if __name__ == "__main__":
    main()
