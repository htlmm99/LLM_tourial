from __future__ import annotations

import argparse
import gc
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from vllm import LLM, SamplingParams

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

MODELS: dict[str, tuple[str, str | None]] = {
    # name -> (repo_id, quantization)
    "fp16": ("meta-llama/Meta-Llama-3-8B-Instruct",                     None),
    "awq":  ("hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4",      "awq"),
    "gptq": ("TechxGenus/Meta-Llama-3-8B-Instruct-GPTQ",                "gptq"),
}

# Mix of short/medium/long prompts to simulate real workload
_BASE_PROMPTS = [
    "What is machine learning?",
    "Explain the difference between supervised and unsupervised learning in detail.",
    "Write a Python function to implement binary search with detailed comments.",
    "What is the capital of France?",
    "Describe the history of artificial intelligence from 1950 to present.",
]
PROMPTS = _BASE_PROMPTS * 20  # 100 prompts total

WARMUP_PROMPTS = _BASE_PROMPTS
TTFT_RUNS = 20


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class BenchmarkResult:
    name: str
    throughput_tps: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    gpu_mem_gb: float
    total_tokens: int
    total_time_s: float


# ---------------------------------------------------------------------------
# Core
# ---------------------------------------------------------------------------

def _build_llm(repo_id: str, quantization: str | None) -> LLM:
    kwargs: dict = {
        "max_num_seqs": 32,
        "gpu_memory_utilization": 0.90,
        "max_model_len": 2048,
    }
    if quantization:
        kwargs["quantization"] = quantization
    return LLM(model=repo_id, **kwargs)


def _release(llm: LLM) -> None:
    del llm
    gc.collect()
    torch.cuda.empty_cache()


def benchmark_model(name: str, repo_id: str, quantization: str | None) -> BenchmarkResult:
    print(f"\n{'=' * 60}")
    print(f"  {name}  ({repo_id})")
    print(f"{'=' * 60}")

    sampling = SamplingParams(temperature=0, max_tokens=128)
    ttft_sampling = SamplingParams(temperature=0, max_tokens=1)

    llm = _build_llm(repo_id, quantization)

    # Warmup — skip first run to avoid cold-start bias
    print("  Warming up...")
    llm.generate(WARMUP_PROMPTS, sampling)

    # Throughput: batch all prompts
    print(f"  Throughput ({len(PROMPTS)} prompts)...")
    t0 = time.perf_counter()
    outputs = llm.generate(PROMPTS, sampling)
    elapsed = time.perf_counter() - t0

    total_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
    throughput = total_tokens / elapsed

    # TTFT: single-request latency, repeated
    print(f"  TTFT ({TTFT_RUNS} single requests)...")
    ttfts: list[float] = []
    for _ in range(TTFT_RUNS):
        t0 = time.perf_counter()
        llm.generate([PROMPTS[0]], ttft_sampling)
        ttfts.append((time.perf_counter() - t0) * 1000)

    gpu_mem_gb = torch.cuda.memory_allocated() / 1e9

    _release(llm)

    return BenchmarkResult(
        name=name,
        throughput_tps=throughput,
        ttft_p50_ms=float(np.percentile(ttfts, 50)),
        ttft_p95_ms=float(np.percentile(ttfts, 95)),
        ttft_p99_ms=float(np.percentile(ttfts, 99)),
        gpu_mem_gb=gpu_mem_gb,
        total_tokens=total_tokens,
        total_time_s=elapsed,
    )


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_results(results: list[BenchmarkResult]) -> None:
    W = 78
    print(f"\n{'=' * W}")
    print("  QUANTIZATION BENCHMARK — RESULTS")
    print(f"{'=' * W}")

    baseline = results[0].throughput_tps
    header = f"  {'Method':<8} {'Throughput':>14} {'Speedup':>8} {'TTFT P50':>10} {'TTFT P99':>10} {'GPU Mem':>8}"
    print(f"\n{header}")
    print(f"  {'-' * (W - 2)}")

    for r in results:
        speedup = r.throughput_tps / baseline
        ttft_flag = "OK" if r.ttft_p99_ms < 500 else "SLOW"
        print(
            f"  {r.name:<8}"
            f"  {r.throughput_tps:>9.1f} tok/s"
            f"  {speedup:>6.2f}x"
            f"  {r.ttft_p50_ms:>8.1f}ms"
            f"  {r.ttft_p99_ms:>7.1f}ms [{ttft_flag}]"
            f"  {r.gpu_mem_gb:>6.2f}GB"
        )

    print(f"\n{'=' * W}")
    best_tps = max(results, key=lambda r: r.throughput_tps)
    best_ttft = min(results, key=lambda r: r.ttft_p99_ms)
    least_mem = min(results, key=lambda r: r.gpu_mem_gb)
    print(f"  Best throughput : {best_tps.name}  ({best_tps.throughput_tps:.1f} tok/s)")
    print(f"  Best TTFT P99   : {best_ttft.name}  ({best_ttft.ttft_p99_ms:.1f}ms)")
    print(f"  Least GPU mem   : {least_mem.name}  ({least_mem.gpu_mem_gb:.2f}GB)")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark AWQ vs GPTQ vs FP16 with vLLM")
    parser.add_argument(
        "--methods", nargs="+", choices=list(MODELS), default=list(MODELS),
        help="Which quantization methods to benchmark (default: all)",
    )
    args = parser.parse_args()

    results: list[BenchmarkResult] = []
    for name in args.methods:
        repo_id, quant = MODELS[name]
        results.append(benchmark_model(name, repo_id, quant))

    print_results(results)


if __name__ == "__main__":
    main()
