"""
Check local hardware and recommend compatible LLM models.

Supports both GPU (vLLM) and CPU-only (ollama/llama.cpp) setups.
Checks: GPU VRAM + CUDA, CPU cores, system RAM, available disk space.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from enum import Enum


# ---------------------------------------------------------------------------
# Model catalog
# ---------------------------------------------------------------------------

class Backend(str, Enum):
    VLLM = "vLLM"
    OLLAMA = "ollama"


@dataclass
class ModelConfig:
    name: str
    model_id: str          # HuggingFace repo or ollama model tag
    backend: Backend
    min_vram_gb: float     # 0 for CPU-only models
    min_ram_gb: float      # system RAM needed when loaded
    disk_gb: float         # approximate download size
    quantization: str
    context_len: int
    throughput_hint: str   # expected tok/s range on typical hardware
    notes: str = ""


# GPU models (vLLM) — ordered by min_vram_gb
GPU_MODELS: list[ModelConfig] = [
    ModelConfig(
        name="Llama-3.2-3B AWQ",
        model_id="hugging-quants/Meta-Llama-3.2-3B-Instruct-AWQ-INT4",
        backend=Backend.VLLM,
        min_vram_gb=4, min_ram_gb=8, disk_gb=2.0,
        quantization="awq", context_len=8192,
        throughput_hint="80–120 tok/s",
    ),
    ModelConfig(
        name="Llama-3.1-8B AWQ",
        model_id="hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4",
        backend=Backend.VLLM,
        min_vram_gb=8, min_ram_gb=12, disk_gb=4.7,
        quantization="awq", context_len=8192,
        throughput_hint="60–90 tok/s",
        notes="Lab 1 default",
    ),
    ModelConfig(
        name="Mistral-7B AWQ",
        model_id="TheBloke/Mistral-7B-Instruct-v0.2-AWQ",
        backend=Backend.VLLM,
        min_vram_gb=8, min_ram_gb=12, disk_gb=4.1,
        quantization="awq", context_len=32768,
        throughput_hint="60–90 tok/s",
    ),
    ModelConfig(
        name="Llama-3.1-8B (fp16)",
        model_id="meta-llama/Meta-Llama-3.1-8B-Instruct",
        backend=Backend.VLLM,
        min_vram_gb=16, min_ram_gb=20, disk_gb=16.0,
        quantization="none", context_len=8192,
        throughput_hint="40–70 tok/s",
        notes="Full precision, best 8B quality",
    ),
    ModelConfig(
        name="Mixtral-8x7B AWQ",
        model_id="TheBloke/Mixtral-8x7B-Instruct-v0.1-AWQ",
        backend=Backend.VLLM,
        min_vram_gb=24, min_ram_gb=32, disk_gb=24.0,
        quantization="awq", context_len=32768,
        throughput_hint="30–50 tok/s",
        notes="MoE, strong reasoning",
    ),
    ModelConfig(
        name="Llama-3.1-70B AWQ",
        model_id="hugging-quants/Meta-Llama-3.1-70B-Instruct-AWQ-INT4",
        backend=Backend.VLLM,
        min_vram_gb=40, min_ram_gb=48, disk_gb=40.0,
        quantization="awq", context_len=8192,
        throughput_hint="15–30 tok/s",
        notes="Flagship open-source quality",
    ),
    ModelConfig(
        name="Llama-3.1-70B (fp16)",
        model_id="meta-llama/Meta-Llama-3.1-70B-Instruct",
        backend=Backend.VLLM,
        min_vram_gb=140, min_ram_gb=160, disk_gb=140.0,
        quantization="none", context_len=8192,
        throughput_hint="8–15 tok/s",
        notes="Requires 2x A100 80GB",
    ),
]

# CPU models (ollama) — gated by RAM and disk, not VRAM
CPU_MODELS: list[ModelConfig] = [
    ModelConfig(
        name="qwen2.5:1.5b",
        model_id="qwen2.5:1.5b",
        backend=Backend.OLLAMA,
        min_vram_gb=0, min_ram_gb=4, disk_gb=1.0,
        quantization="Q4_K_M", context_len=32768,
        throughput_hint="25–50 tok/s (CPU)",
        notes="Fastest, minimal RAM",
    ),
    ModelConfig(
        name="llama3.2:3b",
        model_id="llama3.2:3b",
        backend=Backend.OLLAMA,
        min_vram_gb=0, min_ram_gb=6, disk_gb=2.0,
        quantization="Q4_K_M", context_len=8192,
        throughput_hint="15–30 tok/s (CPU)",
    ),
    ModelConfig(
        name="mistral:7b-instruct-q4_K_M",
        model_id="mistral:7b-instruct-q4_K_M",
        backend=Backend.OLLAMA,
        min_vram_gb=0, min_ram_gb=10, disk_gb=4.1,
        quantization="Q4_K_M", context_len=32768,
        throughput_hint="8–15 tok/s (CPU)",
    ),
    ModelConfig(
        name="llama3.1:8b-instruct-q4_K_M",
        model_id="llama3.1:8b-instruct-q4_K_M",
        backend=Backend.OLLAMA,
        min_vram_gb=0, min_ram_gb=12, disk_gb=4.7,
        quantization="Q4_K_M", context_len=8192,
        throughput_hint="6–12 tok/s (CPU)",
        notes="Same family as Lab 1 GPU model",
    ),
    ModelConfig(
        name="qwen2.5:14b-instruct-q4_K_M",
        model_id="qwen2.5:14b-instruct-q4_K_M",
        backend=Backend.OLLAMA,
        min_vram_gb=0, min_ram_gb=20, disk_gb=8.5,
        quantization="Q4_K_M", context_len=32768,
        throughput_hint="4–8 tok/s (CPU)",
        notes="Best quality for CPU-only setups",
    ),
]


# ---------------------------------------------------------------------------
# Hardware detection
# ---------------------------------------------------------------------------

@dataclass
class GPUInfo:
    index: int
    name: str
    vram_gb: float
    cuda_version: str


@dataclass
class HardwareInfo:
    gpus: list[GPUInfo] = field(default_factory=list)
    cpu_cores: int = 0
    ram_gb: float = 0.0
    disk_free_gb: float = 0.0
    python_version: str = ""

    @property
    def has_gpu(self) -> bool:
        return len(self.gpus) > 0

    @property
    def max_single_gpu_vram_gb(self) -> float:
        return max((g.vram_gb for g in self.gpus), default=0.0)


def _detect_gpus() -> list[GPUInfo]:
    gpus: list[GPUInfo] = []
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode != 0:
            return gpus

        cuda_version = "unknown"
        nvcc = subprocess.run(["nvcc", "--version"], capture_output=True, text=True)
        if nvcc.returncode == 0:
            for line in nvcc.stdout.splitlines():
                if "release" in line:
                    cuda_version = line.split("release")[-1].split(",")[0].strip()
                    break
        else:
            smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
            for line in smi.stdout.splitlines():
                if "CUDA Version" in line:
                    cuda_version = line.split("CUDA Version:")[-1].strip().split()[0]
                    break

        for line in result.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3:
                continue
            gpus.append(GPUInfo(
                index=int(parts[0]),
                name=parts[1],
                vram_gb=round(float(parts[2]) / 1024, 1),
                cuda_version=cuda_version,
            ))
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return gpus


def _detect_system() -> tuple[int, float, float]:
    import os
    cpu_cores = os.cpu_count() or 0

    ram_gb = 0.0
    try:
        import psutil
        ram_gb = round(psutil.virtual_memory().total / (1024 ** 3), 1)
    except ImportError:
        try:
            if sys.platform == "darwin":
                out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True)
                ram_gb = round(int(out.stdout.strip()) / (1024 ** 3), 1)
            else:
                with open("/proc/meminfo") as f:
                    for line in f:
                        if line.startswith("MemTotal"):
                            ram_gb = round(int(line.split()[1]) / (1024 ** 2), 1)
                            break
        except Exception:
            pass

    disk_free_gb = round(shutil.disk_usage(".").free / (1024 ** 3), 1)
    return cpu_cores, ram_gb, disk_free_gb


def detect() -> HardwareInfo:
    cpu_cores, ram_gb, disk_free_gb = _detect_system()
    return HardwareInfo(
        gpus=_detect_gpus(),
        cpu_cores=cpu_cores,
        ram_gb=ram_gb,
        disk_free_gb=disk_free_gb,
        python_version=f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
    )


# ---------------------------------------------------------------------------
# Recommendation logic
# ---------------------------------------------------------------------------

def recommend_gpu(hw: HardwareInfo) -> list[ModelConfig]:
    vram = hw.max_single_gpu_vram_gb
    return [m for m in GPU_MODELS if m.min_vram_gb <= vram]


def recommend_cpu(hw: HardwareInfo) -> list[ModelConfig]:
    return [
        m for m in CPU_MODELS
        if m.min_ram_gb <= hw.ram_gb and m.disk_gb + 2 <= hw.disk_free_gb
    ]


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

W = 68


def _section(title: str) -> None:
    print(f"\n{'=' * W}")
    print(f"  {title}")
    print(f"{'=' * W}")


def print_report(hw: HardwareInfo) -> None:
    print("=" * W)
    print("  HARDWARE REPORT")
    print("=" * W)
    print(f"\n  Python       : {hw.python_version}")
    print(f"  CPU cores    : {hw.cpu_cores}")
    print(f"  RAM          : {hw.ram_gb} GB")
    print(f"  Disk (free)  : {hw.disk_free_gb} GB")
    print(f"\n  GPUs         : {len(hw.gpus)}")
    if hw.gpus:
        for g in hw.gpus:
            print(f"    [{g.index}] {g.name}  —  {g.vram_gb} GB VRAM  (CUDA {g.cuda_version})")
        _print_gpu_section(hw)
    else:
        print("    No NVIDIA GPU found")
        _print_cpu_section(hw)


def _model_table(models: list[ModelConfig], highlight_note: str = "") -> None:
    header = f"  {'Model':<38} {'RAM':>5}  {'Disk':>5}  {'Context':>8}  Throughput"
    print(f"\n{header}")
    print(f"  {'-' * (len(header) - 2)}")
    for m in models:
        flag = "  <--" if highlight_note and highlight_note in m.notes else ""
        print(
            f"  {m.name:<38} {m.min_ram_gb:>4}GB {m.disk_gb:>5.1f}GB"
            f"  {m.context_len // 1024:>6}k  {m.throughput_hint}{flag}"
        )
        if m.notes and highlight_note not in m.notes:
            print(f"  {'':38}  note: {m.notes}")


def _print_gpu_section(hw: HardwareInfo) -> None:
    compatible = recommend_gpu(hw)
    _section("COMPATIBLE MODELS — GPU / vLLM")

    if not compatible:
        print(f"\n  No GPU models fit {hw.max_single_gpu_vram_gb} GB VRAM.")
        print("  Falling back to CPU recommendations below.")
        _print_cpu_section(hw)
        return

    _model_table(compatible, highlight_note="Lab 1")

    best = compatible[-1]
    print(f"\n  Recommended  : {best.name}")
    print(f"  model_id     : {best.model_id}")
    print(f"\n  Deploy command:")
    print(f"    python llm_serving/lab1/download_model.py")
    print(f"    ./llm_serving/lab1/start_server.sh")

    _warn_disk(hw.disk_free_gb, best)


def _print_cpu_section(hw: HardwareInfo) -> None:
    compatible = recommend_cpu(hw)
    _section("COMPATIBLE MODELS — CPU / ollama")

    if not compatible:
        print(f"\n  Not enough RAM ({hw.ram_gb} GB) or disk ({hw.disk_free_gb} GB).")
        print("  Minimum: 4 GB RAM + 2 GB disk free.")
        return

    _model_table(compatible)

    best = compatible[-1]
    print(f"\n  Recommended  : {best.name}")
    print(f"  model_id     : {best.model_id}")
    print(f"\n  Deploy commands:")
    print(f"    curl -fsSL https://ollama.com/install.sh | sh")
    print(f"    ollama serve &")
    print(f"    ollama pull {best.model_id}")
    print(f"\n  streaming_client.py uses OpenAI-compatible API — update SERVER_URL:")
    print(f"    SERVER_URL = \"http://localhost:11434/v1\"")
    print(f"    MODEL_NAME = \"{best.model_id}\"")

    _warn_disk(hw.disk_free_gb, best)


def _warn_disk(disk_free_gb: float, model: ModelConfig) -> None:
    needed = model.disk_gb + 2  # 2 GB buffer
    print()
    if disk_free_gb < needed:
        print(f"  WARNING: {disk_free_gb} GB free, need ~{needed:.0f} GB for {model.name}.")
        print("  Free up disk space or choose a smaller model above.")
    else:
        print(f"  Disk space   : OK  ({disk_free_gb} GB free, model needs ~{model.disk_gb:.1f} GB)")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    hw = detect()
    print_report(hw)
