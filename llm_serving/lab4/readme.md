# Lab 4 — Production Stack: vLLM + FastAPI + Prometheus + Docker

**Goal:** Build a production-grade serving stack with observability. Learn the difference
between the raw vLLM OpenAI server (Labs 1–3) and a custom FastAPI wrapper with metrics.

## File structure

```
lab4/
├── production_server.py          FastAPI + AsyncLLMEngine + Prometheus
├── load_test.py                  Concurrent load tester (end-to-end)
├── docker-compose.yml            vLLM + Prometheus + Grafana
└── monitoring/
    ├── prometheus.yml            Scrape config + metric reference
    └── grafana/provisioning/
        └── datasources/
            └── prometheus.yml   Auto-wire Grafana → Prometheus
```

## Prerequisites

```bash
uv sync --extra serving
```

For Docker path: Docker Engine with NVIDIA Container Toolkit installed.

## Option A — Python (no Docker)

### 1. Start the production server

```bash
cd llm_serving/lab4
python production_server.py
```

Server listens on `http://localhost:8000`. Endpoints:

| Endpoint | Description |
|---|---|
| `GET  /health` | Health check |
| `GET  /metrics` | Prometheus scrape target |
| `POST /v1/chat/completions` | OpenAI-compatible chat |

### 2. Run load test

```bash
# Default: concurrency 1, 4, 8, 16, 32 — 50 requests each
python load_test.py

# Custom
python load_test.py --url http://localhost:8000 --concurrency 1 8 32 --requests 30
```

## Option B — Docker Compose

### 1. Configure

```bash
cp .env.example .env
# edit .env: set HF_TOKEN
```

`.env.example`:
```
HF_TOKEN=hf_...
GRAFANA_PASSWORD=admin
```

### 2. Start stack

```bash
docker compose up -d
```

Services:

| Service | URL | Description |
|---|---|---|
| vLLM | http://localhost:8000 | LLM inference server |
| Prometheus | http://localhost:9090 | Metrics storage |
| Grafana | http://localhost:3000 | Dashboards (admin / $GRAFANA_PASSWORD) |

### 3. Load test against Docker stack

```bash
python load_test.py --url http://localhost:8000 --model llama3-8b
```

### 4. View metrics in Prometheus

Navigate to http://localhost:9090 and query:

```promql
# TTFT P99 (rolling 5m)
histogram_quantile(0.99, rate(vllm:time_to_first_token_seconds_bucket[5m]))

# Throughput (tokens/s)
rate(llm_tokens_total[1m])

# Active requests
llm_active_requests

# KV cache pressure
vllm:gpu_cache_usage_perc
```

## Expected load test output

```
============================================================================
  LOAD TEST  —  llama3-8b  @  http://localhost:8000
============================================================================

  concurrency=  1  (50 requests)... 398 tok/s  TTFT-P95=192ms  success=100%
  concurrency=  4  (50 requests)... 1310 tok/s  TTFT-P95=208ms  success=100%
  concurrency=  8  (50 requests)... 2480 tok/s  TTFT-P95=251ms  success=100%
  concurrency= 16  (50 requests)... 3750 tok/s  TTFT-P95=349ms  success=100%
  concurrency= 32  (50 requests)... 4490 tok/s  TTFT-P95=481ms  success=100%

============================================================================
  LOAD TEST RESULTS
============================================================================

  Concur    Throughput    Gain   TTFT P50   TTFT P95  Success
  -----------------------------------------------------------------------
       1    398.1 tok/s    1.0x   161ms    192ms [OK]   100.0%
       4   1310.4 tok/s    3.3x   177ms    208ms [OK]   100.0%
       8   2480.2 tok/s    6.2x   193ms    251ms [OK]   100.0%
      16   3750.8 tok/s    9.4x   228ms    349ms [OK]   100.0%
      32   4490.1 tok/s   11.3x   321ms    481ms [OK]   100.0%

============================================================================
  Peak throughput : c=32  4490.1 tok/s
  P95 < 500ms up to : c=32
```

## What production_server.py adds over raw vLLM

| Feature | Raw vLLM (`vllm serve`) | production_server.py |
|---|---|---|
| OpenAI-compatible API | Yes | Yes |
| Custom business logic | No | Yes (auth, rate limiting, etc.) |
| Prometheus metrics | Built-in (basic) | Custom metrics per endpoint |
| Request tracing | No | `X-Request-ID` header |
| Graceful shutdown | Partial | `lifespan` context manager |
| Chat template | Auto | Manual (customizable) |
| Nginx buffering header | No | `X-Accel-Buffering: no` |

## Alerts to set up in production

```yaml
# Suggested Prometheus alert rules
- alert: HighTTFT
  expr: histogram_quantile(0.99, rate(vllm:time_to_first_token_seconds_bucket[5m])) > 0.5
  for: 2m

- alert: KVCachePressure
  expr: vllm:gpu_cache_usage_perc > 0.95
  for: 1m

- alert: QueueBacklog
  expr: vllm:num_requests_waiting > 50
  for: 30s
```
