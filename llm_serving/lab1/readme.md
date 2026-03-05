# Lab 1 — Deploy Llama-3-8B AWQ with vLLM Streaming

**Goal:** Deploy a quantized model, measure TTFT in real conditions, verify < 500ms.

## Prerequisites

Run the hardware check from the repo root to verify your setup and pick a suitable model:

```bash
python llm_serving/check_hardware.py
```

Example output:

```
================================================================
HARDWARE REPORT
================================================================

  Python       : 3.11.9
  CPU cores    : 16
  RAM          : 64.0 GB
  Disk (free)  : 210.3 GB

  GPUs detected: 1
    [0] NVIDIA GeForce RTX 4090
        VRAM       : 24.0 GB
        CUDA       : 12.4

================================================================
COMPATIBLE MODELS (single GPU)
================================================================

  Model                          VRAM   Quant     Context
  --------------------------------------------------------
  Qwen2.5-0.5B (fp16)            2GB  none        32768k
  Llama-3.2-3B AWQ               4GB  awq          8192k
  Llama-3.1-8B AWQ               8GB  awq          8192k  <-- Lab 1
  Mistral-7B AWQ                 8GB  awq         32768k
  Llama-3.1-8B (fp16)           16GB  none         8192k
  Mixtral-8x7B AWQ              24GB  awq         32768k

  Recommended  : Mixtral-8x7B AWQ
  repo_id      : TheBloke/Mixtral-8x7B-Instruct-v0.1-AWQ
```

**Minimum for this lab:** GPU with 8 GB VRAM, CUDA 12+, Python 3.10+

Install dependencies:

```bash
uv sync --extra serving   # from repo root
```

## Steps

### 1. Download model

```bash
python download_model.py
# optional: specify a custom directory
python download_model.py --dir /data/models/llama3-8b-awq
```

### 2. Start vLLM server

```bash
chmod +x start_server.sh
./start_server.sh                          # uses ./models/llama3-8b-awq by default
./start_server.sh /data/models/llama3-8b-awq   # custom path
PORT=9000 ./start_server.sh               # custom port
```

The script blocks until the server is healthy, then exits (server runs in background).

### 3. Run benchmark

```bash
python streaming_client.py
```

## Expected output

```
============================================================
LLM STREAMING BENCHMARK  —  llama3-8b
============================================================

[1/3] Hello! What's your name?
------------------------------------------------------------
I'm a large language model assistant...

  TTFT:         213.4 ms  [OK]
  Tokens:            28
  E2E:            1840 ms
  Throughput:     15.2 tok/s
...

============================================================
SUMMARY
============================================================
  Requests : 3
  TTFT avg : 241.0 ms
  TTFT min : 213.4 ms
  TTFT max : 278.1 ms
```
