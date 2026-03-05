#!/bin/bash
set -euo pipefail

# Usage:
#   ./start_server.sh              # GPU mode (default)
#   ./start_server.sh --cpu        # CPU mode (no CUDA required)

CPU_MODE=false
if [[ "${1:-}" == "--cpu" ]]; then
  CPU_MODE=true
fi

PORT="${PORT:-8000}"

if $CPU_MODE; then
  MODEL_DIR="${2:-./models/qwen2.5-1.5b}"
  SERVED_NAME="qwen2.5-1.5b"

  vllm serve "$MODEL_DIR" \
    --device cpu \
    --max-model-len 4096 \
    --max-num-seqs 4 \
    --served-model-name "$SERVED_NAME" \
    --host 0.0.0.0 \
    --port "$PORT" &
else
  MODEL_DIR="${2:-./models/llama3-8b-awq}"
  SERVED_NAME="llama3-8b"

  vllm serve "$MODEL_DIR" \
    --quantization awq \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.90 \
    --max-num-seqs 64 \
    --enable-prefix-caching \
    --enable-chunked-prefill \
    --served-model-name "$SERVED_NAME" \
    --host 0.0.0.0 \
    --port "$PORT" &
fi

echo "Waiting for server on port $PORT..."
until curl -sf "http://localhost:${PORT}/health" > /dev/null; do
  sleep 2
done
echo "Server ready at http://localhost:${PORT}  (model: ${SERVED_NAME})"
