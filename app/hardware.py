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
    if not cuda_available:
        blockers.append("NVIDIA GPU が検出されませんでした")
    elif vram_gb is not None and vram_gb < 12:
        blockers.append(f"VRAM が不足しています ({vram_gb:.1f} GB)。H3 は最低でも約 12 GB（量子化+オフロード）必要です")
    if ram_gb < 48 and not cuda_available:
        blockers.append(f"ホスト RAM が不足しています ({ram_gb:.1f} GB)。H3 の int8 オフロードでも約 75 GB 必要です")
    elif ram_gb < 64 and cuda_available and (vram_gb or 0) < 40:
        notes.append("コンシューマ GPU 向けにはホスト RAM 約 75 GB（int8 + CPU オフロード）が推奨されます")

    if not h3_weights_present:
        blockers.append("MiniMax-H3 の重みがまだダウンロードされていません")

    h3_ready = cuda_available and h3_weights_present and ram_gb >= 48 and (vram_gb is None or vram_gb >= 12)
    # Official recipe: 12–16 GB GPU works with int8 + ~75 GB host RAM.
    if cuda_available and h3_weights_present and (vram_gb or 0) >= 12 and ram_gb >= 64:
        h3_ready = True
    if cuda_available and h3_weights_present and (vram_gb or 0) >= 40:
        h3_ready = True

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
