"""Shared paths and generation defaults for MiniMax H3 Studio."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("MINIMAX_H3_ROOT", Path(__file__).resolve().parent.parent))
DATA_DIR = ROOT / "data"
OUTPUT_DIR = DATA_DIR / "outputs"
UPLOAD_DIR = DATA_DIR / "uploads"
HF_CACHE = Path(os.environ.get("HF_HOME", DATA_DIR / "hf-cache"))
MODEL_DIR = DATA_DIR / "models"
LOG_DIR = ROOT / "logs"

H3_REPO = "MiniMaxAI/MiniMax-H3"
H3_LOCAL_DIR = MODEL_DIR / "MiniMax-H3"

CPU_IMAGE_MODEL = os.environ.get("CPU_IMAGE_MODEL", "stabilityai/sd-turbo")
CPU_VIDEO_MODEL = os.environ.get("CPU_VIDEO_MODEL", "ali-vilab/text-to-video-ms-1.7b")

HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "7860"))

ASPECT_SIZES = {
    "16:9": (768, 432),
    "21:9": (896, 384),
    "4:3": (640, 480),
    "1:1": (512, 512),
    "3:4": (480, 640),
    "9:16": (432, 768),
}

H3_ASPECT_SIZES = {
    "16:9": (1344, 768),
    "21:9": (1632, 704),
    "4:3": (1024, 768),
    "1:1": (768, 768),
    "3:4": (768, 1024),
    "9:16": (768, 1344),
}

CPU_ASPECT_SIZES = {
    "16:9": (512, 288),
    "21:9": (512, 224),
    "4:3": (512, 384),
    "1:1": (512, 512),
    "3:4": (384, 512),
    "9:16": (288, 512),
}


def ensure_dirs() -> None:
    for path in (OUTPUT_DIR, UPLOAD_DIR, HF_CACHE, MODEL_DIR, LOG_DIR):
        path.mkdir(parents=True, exist_ok=True)
