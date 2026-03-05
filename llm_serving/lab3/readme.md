# Lab 3 — Dynamic Batching: Concurrency vs Throughput vs Latency

**Goal:** Prove with real numbers why continuous batching matters. Show how throughput
scales with concurrency while TTFT remains acceptable — and where it breaks down.

## Prerequisites

- Lab 1 completed — vLLM server must be running
- No additional model downloads needed

```bash
uv sync  # aiohttp is in core deps
```

## Steps

### 1. Start the vLLM server (Lab 1)

```bash
cd llm_serving/lab1 && ./start_server.sh
```

### 2. Run benchmark

```bash
cd llm_serving/lab3

# Default: concurrency 1, 4, 8, 16, 32, 64  (60 requests each)
python batching_benchmark.py

# Custom levels
python batching_benchmark.py --concurrency 1 8 16 32

# Custom server / model
python batching_benchmark.py --url http://localhost:8000/v1 --model llama3-8b

# Fewer requests (faster run)
python batching_benchmark.py --requests 20
```

## Expected output

```
================================================================================
  BATCHING BENCHMARK  —  llama3-8b  @  http://localhost:8000/v1
================================================================================

  concurrency=  1  (60 requests)...  412 tok/s  TTFT-P95=188ms
  concurrency=  4  (60 requests)...  1380 tok/s  TTFT-P95=201ms
  concurrency=  8  (60 requests)...  2510 tok/s  TTFT-P95=248ms
  concurrency= 16  (60 requests)...  3890 tok/s  TTFT-P95=341ms
  concurrency= 32  (60 requests)...  4620 tok/s  TTFT-P95=487ms
  concurrency= 64  (60 requests)...  4680 tok/s  TTFT-P95=912ms

================================================================================
  BATCHING BENCHMARK — RESULTS
================================================================================

  Concur    Throughput    Gain    RPS   TTFT P50   TTFT P95  Success
  ----------------------------------------------------------------------
       1    412 tok/s    1.0x   14.2   158ms    188ms [OK]   100.0%
       4   1380 tok/s    3.3x   21.8   172ms    201ms [OK]   100.0%
       8   2510 tok/s    6.1x   28.4   189ms    248ms [OK]   100.0%
      16   3890 tok/s    9.4x   31.6   224ms    341ms [OK]   100.0%
      32   4620 tok/s   11.2x   33.1   318ms    487ms [OK]   100.0%
      64   4680 tok/s   11.4x   30.8   541ms    912ms [SLOW]  98.3%

================================================================================
  Peak throughput   : concurrency=64  →  4680 tok/s  (11.4x vs c=1)
  P95 TTFT < 500ms  : up to concurrency=32

  Takeaway: vLLM continuous batching amortizes prefill cost across
  concurrent requests. Throughput scales near-linearly until GPU is
  saturated; TTFT degrades only when the queue is full.
```

## Key concepts

### Continuous batching vs static batching

| | Static batching | Continuous batching (vLLM) |
|---|---|---|
| How | Wait for full batch, process together | New requests join mid-flight |
| GPU utilization | Low (waits for slowest request) | High (always full) |
| TTFT under load | High (queued) | Low (joined immediately) |
| Throughput | ~1–2x single request | 10–15x single request |

### Reading the results

- **Throughput gain** plateaus when GPU is fully utilized (memory bandwidth saturated)
- **TTFT P95 > 500ms** signals the queue is backing up — reduce concurrency or scale horizontally
- **Success rate < 100%** means some requests are timing out — server overloaded

### Tuning for your workload

```
High concurrency, TTFT matters    → --max-num-seqs 32, --enable-chunked-prefill
High concurrency, throughput only → --max-num-seqs 128, large --max-num-batched-tokens
Mixed long/short prompts          → --enable-chunked-prefill (prevents long prefill blocking short requests)
```
