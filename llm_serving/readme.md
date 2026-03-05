# LLM Serving

Hands-on labs for deploying and benchmarking LLMs with vLLM.

## Labs

| Lab | Topic |
|-----|-------|
| [lab1/](lab1/) | Deploy Llama-3-8B AWQ, measure TTFT, verify < 500ms |

---

## vLLM Serving — Parameter Reference

### Memory & Model Loading

| Parameter | Default | Ý nghĩa |
|-----------|---------|---------|
| `--gpu-memory-utilization` | `0.90` | Fraction of GPU VRAM dành cho model + KV cache. Tăng lên `0.95` nếu muốn context dài hơn; giảm nếu OOM. |
| `--max-model-len` | auto | Độ dài context tối đa (tokens). Giới hạn bằng VRAM còn lại sau khi load weights. Giảm để giải phóng VRAM cho KV cache. |
| `--quantization` | `None` | Scheme: `awq`, `gptq`, `fp8`, `bitsandbytes`. AWQ/GPTQ giảm ~50–75% VRAM so với fp16. |
| `--dtype` | `auto` | `auto`, `float16`, `bfloat16`. A100/H100 dùng `bfloat16`; older GPU dùng `float16`. |
| `--enforce-eager` | `False` | Tắt CUDA graph, giảm VRAM ~1–2GB nhưng throughput thấp hơn ~10–20%. Dùng khi OOM. |

### Throughput & Batching

| Parameter | Default | Ý nghĩa |
|-----------|---------|---------|
| `--max-num-seqs` | `256` | Số request tối đa xử lý song song. Tăng throughput nhưng tăng VRAM. Với GPU nhỏ, để `32–64`. |
| `--max-num-batched-tokens` | auto | Số tokens tối đa trong 1 batch (prefill + decode). Tăng throughput khi có nhiều request dài. |
| `--enable-chunked-prefill` | `False` | Chia prefill thành chunks nhỏ, giúp giảm TTFT khi có request prefill dài chen vào. Nên bật. |
| `--max-num-partial-prefills` | `1` | Số chunked prefill chạy đồng thời. Tăng nếu mix nhiều prompt dài + ngắn. |

### Latency

| Parameter | Default | Ý nghĩa |
|-----------|---------|---------|
| `--enable-prefix-caching` | `False` | Cache KV của prefix lặp lại (system prompt, few-shot). Giảm TTFT đáng kể cho chatbot. |
| `--scheduler-delay-factor` | `0.0` | Thêm delay (giây) trước khi schedule batch mới, giúp gom request. Tăng throughput, tăng latency. |
| `--num-scheduler-steps` | `1` | Số decode steps mỗi lần scheduler chạy. Tăng throughput nhưng tăng jitter. |

### Multi-GPU (Tensor Parallelism)

| Parameter | Default | Ý nghĩa |
|-----------|---------|---------|
| `--tensor-parallel-size` | `1` | Số GPU chia model theo chiều tensor. Dùng khi model không vừa 1 GPU. |
| `--pipeline-parallel-size` | `1` | Số GPU chia model theo layers (pipeline). Thường kém hiệu quả hơn tensor parallel. |

### Network

| Parameter | Default | Ý nghĩa |
|-----------|---------|---------|
| `--host` | `localhost` | Bind address. Dùng `0.0.0.0` để expose ra ngoài. |
| `--port` | `8000` | Port. |
| `--served-model-name` | model path | Tên model trong API response. Đặt ngắn gọn để dùng trong client. |
| `--api-key` | `None` | Bearer token cho authentication. Bỏ trống = không cần auth (dev only). |

---

## Recommended Configs

### Dev / CPU (no GPU)
```bash
vllm serve ./models/qwen2.5-1.5b \
  --device cpu \
  --max-model-len 2048 \
  --max-num-seqs 4 \
  --served-model-name qwen2.5-1.5b
```

### Single GPU ≤ 16GB (RTX 3080/4080, T4)
```bash
vllm serve ./models/llama3-8b-awq \
  --quantization awq \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 32 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --served-model-name llama3-8b
```

### Single GPU 24GB+ (RTX 3090/4090, A10G)
```bash
vllm serve ./models/llama3-8b-awq \
  --quantization awq \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.92 \
  --max-num-seqs 64 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --served-model-name llama3-8b
```

### Multi-GPU 70B (2x A100 80GB)
```bash
vllm serve ./models/llama3-70b \
  --tensor-parallel-size 2 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 128 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --served-model-name llama3-70b
```

---

## Tuning Cheatsheet

```
Muốn giảm TTFT       → --enable-prefix-caching, --enable-chunked-prefill
Muốn tăng throughput → tăng --max-num-seqs, tăng --max-num-batched-tokens
Bị OOM               → giảm --gpu-memory-utilization, giảm --max-model-len, --enforce-eager
Context dài (RAG)    → tăng --max-model-len, giảm --max-num-seqs
Multi-GPU            → --tensor-parallel-size N  (N = số GPU)
```
