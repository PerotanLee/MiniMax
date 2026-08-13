"""Download MiniMax H3 weights or the CPU studio models."""

from __future__ import annotations

import argparse
import sys

from huggingface_hub import snapshot_download

from app import config


def download_cpu_studio() -> str:
    config.ensure_dirs()
    path = snapshot_download(
        repo_id=config.CPU_IMAGE_MODEL,
        cache_dir=str(config.HF_CACHE),
    )
    return path


def download_h3(family: str = "fl2va") -> str:
    """Download MiniMax H3. family: fl2va | ref2va | both | diffusers."""
    config.ensure_dirs()
    config.H3_LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    if family == "diffusers":
        allow = [
            "modular_model_index.json",
            "model_index.json",
            "transformer/*",
            "text_encoder/*",
            "tokenizer/*",
            "processor/*",
            "vae/*",
            "audio_vae/*",
            "scheduler/*",
            "audio_scheduler/*",
        ]
    elif family == "ref2va":
        allow = ["model_index.json", "modular_model_index.json", "Ref2VA/*"]
    elif family == "both":
        allow = ["model_index.json", "modular_model_index.json", "FL2VA/*", "Ref2VA/*"]
    else:
        allow = ["model_index.json", "modular_model_index.json", "FL2VA/*"]

    path = snapshot_download(
        repo_id=config.H3_REPO,
        local_dir=str(config.H3_LOCAL_DIR),
        allow_patterns=allow,
        cache_dir=str(config.HF_CACHE),
    )
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download MiniMax H3 or CPU studio models")
    parser.add_argument(
        "--variant",
        default="cpu-studio",
        choices=["cpu-studio", "h3-fl2va", "h3-ref2va", "h3-both", "h3-diffusers"],
    )
    args = parser.parse_args(argv)
    if args.variant == "cpu-studio":
        print(download_cpu_studio())
    elif args.variant == "h3-fl2va":
        print(download_h3("fl2va"))
    elif args.variant == "h3-ref2va":
        print(download_h3("ref2va"))
    elif args.variant == "h3-both":
        print(download_h3("both"))
    else:
        print(download_h3("diffusers"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
