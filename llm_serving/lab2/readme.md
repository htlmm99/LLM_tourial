# Lab 2 — AWQ vs GPTQ vs FP16 Quantization Benchmark

**Goal:** Measure throughput, latency (TTFT P50/P95/P99), and GPU memory for three
quantization methods on the same model family. Understand the real cost/benefit trade-off.

## Prerequisites

- GPU >= 16GB VRAM (24GB+ recommended to fit all three methods)
- Lab 1 completed — server not needed here (uses vLLM Python API directly)

```bash
uv sync --extra serving
```

## Steps

### 1. Download models

Each model must be downloaded separately. Run from the repo root:

```bash
# FP16 — requires HuggingFace login (gated model)
huggingface-cli login
python -c "
from huggingface_hub import snapshot_download
snapshot_download('meta-llama/Meta-Llama-3-8B-Instruct', local_dir='./models/llama3-8b-fp16', ignore_patterns=['*.bin'])
"

# AWQ — already done in Lab 1
python llm_serving/lab1/download_model.py

# GPTQ
python -c "
from huggingface_hub import snapshot_download
snapshot_download('TechxGenus/Meta-Llama-3-8B-Instruct-GPTQ', local_dir='./models/llama3-8b-gptq', ignore_patterns=['*.bin'])
"
```

### 2. Run benchmark

```bash
cd llm_serving/lab2

# All three methods (default)
python benchmark_quantization.py

# Only specific methods
python benchmark_quantization.py --methods awq gptq
python benchmark_quantization.py --methods fp16 awq
```

Each method loads, warms up, runs 100 prompts for throughput, then 20 single-token
requests for TTFT measurement. GPU memory is released between runs.

## Expected output

```
============================================================
  fp16  (meta-llama/Meta-Llama-3-8B-Instruct)
============================================================
  Warming up...
  Throughput (100 prompts)...
  TTFT (20 single requests)...

============================================================
  awq  (hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4)
============================================================
  ...

==============================================================================
  QUANTIZATION BENCHMARK — RESULTS
==============================================================================

  Method   Throughput    Speedup    TTFT P50    TTFT P99   GPU Mem
  --------------------------------------------------------------------------
  fp16     1840.3 tok/s    1.00x    182.1ms    241.3ms [OK]   14.82GB
  awq      2610.7 tok/s    1.42x    148.3ms    198.7ms [OK]    5.21GB
  gptq     2290.1 tok/s    1.24x    161.8ms    219.4ms [OK]    5.89GB

==============================================================================
  Best throughput : awq  (2610.7 tok/s)
  Best TTFT P99   : awq  (198.7ms)
  Least GPU mem   : awq  (5.21GB)
```

## Key concepts

| | FP16 | AWQ | GPTQ |
|---|---|---|---|
| Quantization | None | Weight-only, activation-aware | Weight-only, post-training |
| Precision | 16-bit | 4-bit | 4-bit |
| VRAM reduction | baseline | ~65% less | ~60% less |
| Throughput | baseline | +30–50% | +15–30% |
| Quality loss | none | minimal | minimal–moderate |
| When to use | max quality, large GPU | production default | when AWQ unavailable |
