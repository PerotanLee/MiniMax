"""Background job queue — one generation at a time to stay within RAM."""

from __future__ import annotations

import threading
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image

from app import config, hardware
from app.engines.base import GenerateRequest, GenerateResult
from app.engines.cpu_studio import CpuStudioEngine
from app.engines.minimax_h3 import MiniMaxH3Engine
from app.h3_manager import h3_weights_complete, h3_weights_present, is_loaded

_lock = threading.Lock()
_jobs: dict[str, "Job"] = {}
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="h3-gen")
_cpu_engine: CpuStudioEngine | None = None
_h3_engine: MiniMaxH3Engine | None = None


@dataclass
class Job:
    id: str
    status: str = "queued"  # queued | running | succeeded | failed
    progress: float = 0.0
    message: str = ""
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    result: dict[str, Any] | None = None
    error: str | None = None
    request_meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "status": self.status,
            "progress": self.progress,
            "message": self.message,
            "created_at": self.created_at,
            "result": self.result,
            "error": self.error,
            "request": self.request_meta,
        }


def _engine():
    global _cpu_engine, _h3_engine
    if is_loaded() or h3_weights_complete():
        info = hardware.probe(h3_weights_present=True)
        if info.recommended_engine == "minimax_h3" or is_loaded():
            if _h3_engine is None:
                _h3_engine = MiniMaxH3Engine()
            return _h3_engine
    info = hardware.probe(h3_weights_present=h3_weights_present())
    if info.recommended_engine == "minimax_h3":
        if _h3_engine is None:
            _h3_engine = MiniMaxH3Engine()
        return _h3_engine
    if _cpu_engine is None:
        _cpu_engine = CpuStudioEngine()
    return _cpu_engine


def submit(req: GenerateRequest, meta: dict[str, Any]) -> Job:
    job = Job(id=uuid.uuid4().hex[:12], request_meta=meta)
    with _lock:
        _jobs[job.id] = job

    def _run() -> None:
        job.status = "running"
        job.message = "開始しています…"

        def progress(frac: float, msg: str) -> None:
            job.progress = max(0.0, min(1.0, float(frac)))
            job.message = msg

        try:
            engine = _engine()
            result: GenerateResult = engine.generate(req, progress)
            job.result = {
                "engine": result.engine,
                "kind": result.kind,
                "url": f"/outputs/{result.output_path.name}",
                "preview_url": f"/outputs/{result.preview_path.name}" if result.preview_path else None,
                "filename": result.output_path.name,
                "width": result.width,
                "height": result.height,
                "duration": result.duration,
                "seed": result.seed,
                "note": result.note,
                "extras": result.extras,
            }
            job.status = "succeeded"
            job.progress = 1.0
            job.message = "完了"
        except Exception as exc:
            job.status = "failed"
            job.error = f"{exc}\n{traceback.format_exc()}"
            job.message = str(exc)

    _executor.submit(_run)
    return job


def get(job_id: str) -> Job | None:
    return _jobs.get(job_id)


def list_jobs(limit: int = 40) -> list[Job]:
    items = sorted(_jobs.values(), key=lambda j: j.created_at, reverse=True)
    return items[:limit]


def open_image(path: Path | None) -> Image.Image | None:
    if path is None:
        return None
    return Image.open(path).convert("RGB")


def list_outputs() -> list[dict[str, Any]]:
    config.ensure_dirs()
    items = []
    for path in sorted(config.OUTPUT_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp", ".mp4", ".wav"}:
            continue
        items.append(
            {
                "filename": path.name,
                "url": f"/outputs/{path.name}",
                "kind": "video" if path.suffix.lower() == ".mp4" else "image",
                "size": path.stat().st_size,
                "mtime": datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds"),
            }
        )
    return items
