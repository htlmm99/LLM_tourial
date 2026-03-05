import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

# GPU path: AWQ quantization, needs CUDA
GPU_REPO_ID = "hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4"
GPU_DEFAULT_DIR = "./models/llama3-8b-awq"

# CPU path: fp16, no CUDA required — smaller model to keep inference tolerable
CPU_REPO_ID = "Qwen/Qwen2.5-1.5B-Instruct"
CPU_DEFAULT_DIR = "./models/qwen2.5-1.5b"


def download(repo_id: str, local_dir: str, cpu_mode: bool) -> None:
    dest = Path(local_dir)
    if dest.exists() and any(dest.iterdir()):
        print(f"Model already exists at {dest}, skipping download.")
        return

    print(f"Downloading {repo_id} -> {dest}")
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(dest),
        ignore_patterns=["*.bin"] if not cpu_mode else [],  # safetensors only on GPU
    )
    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", action="store_true", help="Download CPU-compatible model (fp16, no AWQ)")
    parser.add_argument("--dir", default=None, help="Override local directory")
    args = parser.parse_args()

    if args.cpu:
        repo_id = CPU_REPO_ID
        local_dir = args.dir or CPU_DEFAULT_DIR
    else:
        repo_id = GPU_REPO_ID
        local_dir = args.dir or GPU_DEFAULT_DIR

    download(repo_id, local_dir, cpu_mode=args.cpu)
