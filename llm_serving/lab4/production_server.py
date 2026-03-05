from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("llm-server")

# ---------------------------------------------------------------------------
# Prometheus metrics
# ---------------------------------------------------------------------------

requests_total = Counter(
    "llm_requests_total", "Total requests", ["status"]
)
tokens_total = Counter(
    "llm_tokens_total", "Tokens generated"
)
request_latency = Histogram(
    "llm_request_latency_seconds", "End-to-end request latency",
    buckets=[0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30],
)
ttft_histogram = Histogram(
    "llm_ttft_seconds", "Time to first token",
    buckets=[0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0],
)
active_requests = Gauge("llm_active_requests", "Currently active requests")

# ---------------------------------------------------------------------------
# Engine lifecycle
# ---------------------------------------------------------------------------

engine: AsyncLLMEngine | None = None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    global engine

    log.info("Starting vLLM engine...")
    engine = AsyncLLMEngine.from_engine_args(
        AsyncEngineArgs(
            model="hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4",
            quantization="awq",
            max_model_len=4096,
            gpu_memory_utilization=0.90,
            max_num_seqs=256,
            enable_prefix_caching=True,
            enable_chunked_prefill=True,
        )
    )
    log.info("Engine ready.")

    yield

    log.info("Shutting down engine.")


app = FastAPI(title="LLM Production Server", lifespan=lifespan)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_prompt(messages: list[dict]) -> str:
    # Simplified prompt builder. In production, use tokenizer.apply_chat_template().
    parts = [f"{m['role']}: {m['content']}" for m in messages]
    return "\n".join(parts) + "\nassistant:"


def _sse_chunk(request_id: str, content: str) -> str:
    payload = {
        "id": request_id,
        "object": "chat.completion.chunk",
        "choices": [{"delta": {"content": content}, "finish_reason": None, "index": 0}],
    }
    return f"data: {json.dumps(payload)}\n\n"


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.get("/metrics")
async def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> StreamingResponse | dict:
    body = await request.json()
    messages = body.get("messages", [])
    stream = body.get("stream", False)
    max_tokens = body.get("max_tokens", 512)
    temperature = body.get("temperature", 0.7)
    request_id = str(uuid.uuid4())

    prompt = _build_prompt(messages)
    sampling = SamplingParams(
        temperature=temperature,
        max_tokens=max_tokens,
        stop=["user:", "human:", "</s>"],
    )

    active_requests.inc()
    t_start = time.perf_counter()

    if stream:
        return StreamingResponse(
            _stream_response(request_id, prompt, sampling, t_start),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",  # disable nginx buffering
                "X-Request-ID": request_id,
            },
        )

    return await _non_stream_response(request_id, prompt, sampling, t_start)


async def _stream_response(
    request_id: str,
    prompt: str,
    sampling: SamplingParams,
    t_start: float,
) -> AsyncIterator[str]:
    first_token = True
    n_tokens = 0
    try:
        assert engine is not None
        async for output in engine.generate(prompt, sampling, request_id):
            if not output.outputs:
                continue
            n_tokens += 1
            if first_token:
                ttft_histogram.observe(time.perf_counter() - t_start)
                first_token = False
            yield _sse_chunk(request_id, output.outputs[0].text)

        yield "data: [DONE]\n\n"
        tokens_total.inc(n_tokens)
        requests_total.labels(status="success").inc()

    except asyncio.CancelledError:
        requests_total.labels(status="cancelled").inc()
        raise
    except Exception as exc:
        log.error("Request %s failed: %s", request_id, exc)
        requests_total.labels(status="error").inc()
    finally:
        active_requests.dec()
        request_latency.observe(time.perf_counter() - t_start)


async def _non_stream_response(
    request_id: str,
    prompt: str,
    sampling: SamplingParams,
    t_start: float,
) -> dict:
    try:
        assert engine is not None
        output = None
        async for out in engine.generate(prompt, sampling, request_id):
            output = out

        assert output is not None
        text = output.outputs[0].text
        n_tokens = len(output.outputs[0].token_ids)

        tokens_total.inc(n_tokens)
        requests_total.labels(status="success").inc()

        return {
            "id": request_id,
            "object": "chat.completion",
            "choices": [
                {"message": {"role": "assistant", "content": text}, "finish_reason": "stop", "index": 0}
            ],
            "usage": {"completion_tokens": n_tokens},
        }
    except Exception as exc:
        requests_total.labels(status="error").inc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        active_requests.dec()
        request_latency.observe(time.perf_counter() - t_start)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000, workers=1)
