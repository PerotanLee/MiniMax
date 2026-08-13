"""Hardware probe used to pick MiniMax H3 vs the CPU studio engine."""

from __future__ import annotations

import os
import shutil
from dataclasses import asdict, dataclass

import psutil


@dataclass
class HardwareInfo:
    cpu_count: int
    ram_gb: float
    ram_available_gb: float
    cuda_available: bool
    cuda_device_count: int
    cuda_name: str | None
    vram_gb: float | None
    disk_free_gb: float
    recommended_engine: str
    h3_ready: bool
    h3_blockers: list[str]
    notes: list[str]


def _try_torch():
    try:
        import torch

        return torch
    except Exception:
        return None


def probe(h3_weights_present: bool = False) -> HardwareInfo:
    torch = _try_torch()
    vm = psutil.virtual_memory()
    ram_gb = vm.total / (1024**3)
    ram_avail = vm.available / (1024**3)
    disk_free = shutil.disk_usage("/").free / (1024**3)

    cuda_available = bool(torch and torch.cuda.is_available())
    cuda_count = int(torch.cuda.device_count()) if cuda_available else 0
    cuda_name = None
    vram_gb = None
    if cuda_available:
        cuda_name = torch.cuda.get_device_name(0)
        try:
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        except Exception:
            vram_gb = None

    blockers: list[str] = []
    notes: list[str] = []
    target_vram = float(os.environ.get("MINIMAX_TARGET_VRAM_GB", "24"))
    target_ram = float(os.environ.get("MINIMAX_TARGET_RAM_GB", "64"))

    if not cuda_available:
        blockers.append(
            f"NVIDIA GPU が検出されませんでした（想定: {target_vram:.0f}GB）。"
            " nvidia-smi と CUDA 版 PyTorch が必要です。"
        )
    elif vram_gb is not None and vram_gb < 12:
        blockers.append(f"VRAM が不足しています ({vram_gb:.1f} GB)。H3 は最低でも約 12 GB（量子化+オフロード）必要です")
    if ram_gb < 48 and not cuda_available:
        blockers.append(
            f"ホスト RAM が不足しています ({ram_gb:.1f} GB)。24GB GPU 向け INT8 オフロードでは約 {target_ram:.0f}–75 GB が必要です"
        )
    elif cuda_available and ram_gb < 48:
        notes.append("RAM が少なめです。960×544 キャンバスと VAE オフロードで実行します。")

    if not h3_weights_present:
        blockers.append("MiniMax-H3 の重みがまだダウンロードされていません")

    h3_ready = False
    if cuda_available and h3_weights_present:
        if (vram_gb or 0) >= 40:
            h3_ready = True
        elif (vram_gb or 0) >= 12 and ram_gb >= 48:
            h3_ready = True
            notes.append("24GB クラス GPU 向け INT8 + CPU オフロードレシピで H3-Base をロードします（960×544）。")

    engine = "minimax_h3" if h3_ready else "cpu_studio"
    if engine == "cpu_studio":
        notes.append(
            "このマシンでは MiniMax H3 本体は実行できないため、CPU スタジオエンジンで画像・短い動画を生成します。"
            " GPU と十分な RAM が揃えば、同じ UI から H3（768p・音声付き）に切り替わります。"
        )

    return HardwareInfo(
        cpu_count=os.cpu_count() or 1,
        ram_gb=round(ram_gb, 2),
        ram_available_gb=round(ram_avail, 2),
        cuda_available=cuda_available,
        cuda_device_count=cuda_count,
        cuda_name=cuda_name,
        vram_gb=None if vram_gb is None else round(vram_gb, 2),
        disk_free_gb=round(disk_free, 2),
        recommended_engine=engine,
        h3_ready=h3_ready,
        h3_blockers=blockers,
        notes=notes,
    )


def as_dict(h3_weights_present: bool = False) -> dict:
    return asdict(probe(h3_weights_present=h3_weights_present))


if __name__ == "__main__":
    import json

    present = False
    try:
        from app.h3_manager import h3_weights_complete

        present = h3_weights_complete()
    except Exception:
        pass
    print(json.dumps(as_dict(present), ensure_ascii=False, indent=2))
