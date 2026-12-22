#!/usr/bin/env python3
"""Download the local CPU open-weights LLM (GGUF) into ~/.cache/binding_layer/models."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download


def main() -> None:
    parser = argparse.ArgumentParser(description="Download quantized open-weights LLM for local CPU inference.")
    parser.add_argument("--repo", default="Qwen/Qwen2.5-1.5B-Instruct-GGUF", help="Hugging Face repo ID.")
    parser.add_argument(
        "--filename",
        default="qwen2.5-1.5b-instruct-q4_k_m.gguf",
        help="GGUF filename inside the repo.",
    )
    parser.add_argument(
        "--cache-dir",
        default="~/.cache/binding_layer/models",
        help="Local cache directory (outside git repo).",
    )
    args = parser.parse_args()

    out_dir = Path(args.cache_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = hf_hub_download(
        repo_id=args.repo,
        filename=args.filename,
        local_dir=str(out_dir),
    )
    print(f"Downloaded model to: {path}")


if __name__ == "__main__":
    main()
