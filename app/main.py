from __future__ import annotations

import shutil
from pathlib import Path
from typing import Annotated, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from app import config, hardware, jobs
from app.engines.base import GenerateRequest
from app.h3_manager import (
    downloaded_bytes,
    h3_weights_complete,
    h3_weights_present,
    is_loaded,
    load_h3,
    read_status,
    start_download_background,
)

config.ensure_dirs()

app = FastAPI(title="MiniMax H3 Studio", version="1.0.0")
STATIC_DIR = Path(__file__).resolve().parent / "static"


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "service": "minimax-h3-studio"}


@app.get("/api/system")
def system() -> dict:
    info = hardware.as_dict(h3_weights_present=h3_weights_present())
    info["h3_repo"] = config.H3_REPO
    info["h3_local_dir"] = str(config.H3_LOCAL_DIR)
    info["cpu_image_model"] = config.CPU_IMAGE_MODEL
    info["cpu_video_model"] = config.CPU_VIDEO_MODEL
    info["h3_weights_present"] = h3_weights_present()
    info["h3_weights_complete"] = h3_weights_complete()
    info["h3_loaded"] = is_loaded()
    info["h3_status"] = read_status()
    info["target_vram_gb"] = config.TARGET_VRAM_GB
    info["target_ram_gb"] = config.TARGET_RAM_GB
    return info


@app.get("/api/h3/status")
def h3_status() -> dict:
    status = read_status()
    status["complete"] = h3_weights_complete()
    status["loaded"] = is_loaded()
    status["bytes"] = downloaded_bytes()
    return status


@app.post("/api/h3/download")
def h3_download() -> dict:
    return start_download_background()


@app.post("/api/h3/load")
def h3_load() -> dict:
    try:
        load_h3()
        return {"ok": True, **read_status(), "loaded": True}
    except Exception as exc:
        raise HTTPException(500, str(exc)) from exc


@app.get("/api/jobs")
def list_jobs() -> dict:
    return {"jobs": [j.to_dict() for j in jobs.list_jobs()]}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    return job.to_dict()


@app.get("/api/gallery")
def gallery() -> dict:
    return {"items": jobs.list_outputs()}


def _save_upload(upload: UploadFile | None, prefix: str) -> Path | None:
    if upload is None or not upload.filename:
        return None
    suffix = Path(upload.filename).suffix or ".bin"
    dest = config.UPLOAD_DIR / f"{prefix}-{upload.filename}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as fh:
        shutil.copyfileobj(upload.file, fh)
    return dest


@app.post("/api/generate")
async def generate(
    prompt: Annotated[str, Form()],
    mode: Annotated[str, Form()] = "t2v",
    aspect_ratio: Annotated[str, Form()] = "16:9",
    duration: Annotated[float, Form()] = 5.0,
    seed: Annotated[Optional[int], Form()] = None,
    steps: Annotated[Optional[int], Form()] = None,
    image: UploadFile | None = File(default=None),
    last_image: UploadFile | None = File(default=None),
    reference: UploadFile | None = File(default=None),
) -> dict:
    if not prompt.strip():
        raise HTTPException(400, "prompt is required")
    if mode not in {"t2v", "i2v", "fl2v", "ref2v", "t2i"}:
        raise HTTPException(400, f"unknown mode: {mode}")

    image_path = _save_upload(image, "first")
    last_path = _save_upload(last_image, "last")
    ref_path = _save_upload(reference, "ref")
    refs = [ref_path] if ref_path else []

    first_im = Image.open(image_path).convert("RGB") if image_path else None
    last_im = Image.open(last_path).convert("RGB") if last_path else None
    if mode in {"i2v", "fl2v"} and first_im is None and last_im is None:
        raise HTTPException(400, "このモードでは画像が必要です")
    if mode == "ref2v" and first_im is None and not refs:
        raise HTTPException(400, "参照生成には画像または参照ファイルが必要です")

    req = GenerateRequest(
        mode=mode,
        prompt=prompt.strip(),
        duration=float(duration),
        aspect_ratio=aspect_ratio,
        seed=seed,
        steps=steps,
        image=first_im,
        last_image=last_im,
        references=refs,
    )
    meta = {
        "mode": mode,
        "prompt": prompt.strip(),
        "aspect_ratio": aspect_ratio,
        "duration": duration,
        "seed": seed,
        "steps": steps,
    }
    job = jobs.submit(req, meta)
    return job.to_dict()


@app.get("/outputs/{name}")
def outputs(name: str):
    path = (config.OUTPUT_DIR / name).resolve()
    if not str(path).startswith(str(config.OUTPUT_DIR.resolve())) or not path.is_file():
        raise HTTPException(404, "not found")
    media = "video/mp4" if path.suffix.lower() == ".mp4" else None
    return FileResponse(path, media_type=media)


if STATIC_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
