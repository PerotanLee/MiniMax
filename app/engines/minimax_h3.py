"""Official MiniMax H3 engine via Hugging Face diffusers ModularPipeline."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from app import config
from app.engines.base import Engine, GenerateRequest, GenerateResult, ProgressFn
from app.media import encode_video, extract_first_frame


def h3_weights_present() -> bool:
    local = config.H3_LOCAL_DIR
    if (local / "modular_model_index.json").is_file() or (local / "transformer").is_dir():
        return True
    if (local / "FL2VA").is_dir():
        return True
    hub = config.HF_CACHE / "hub"
    if hub.is_dir():
        for child in hub.glob("models--MiniMaxAI--MiniMax-H3"):
            if child.exists():
                return True
    return False


def _snap_num_frames(duration_s: float) -> int:
    # 24 fps, snapped up to 17n+5, duration 5–15 s
    raw = int(round(max(5.0, min(15.0, duration_s)) * 24))
    # 17n+5
    n = max(0, (raw - 5 + 16) // 17)
    frames = 17 * n + 5
    while frames / 24.0 < 5.0:
        n += 1
        frames = 17 * n + 5
    while frames / 24.0 > 15.0 and n > 0:
        n -= 1
        frames = 17 * n + 5
    return frames


class MiniMaxH3Engine(Engine):
    name = "minimax_h3"

    def __init__(self) -> None:
        self._pipe = None
        self._loaded_workflow: str | None = None

    def _model_id(self) -> str:
        if (config.H3_LOCAL_DIR / "modular_model_index.json").is_file():
            return str(config.H3_LOCAL_DIR)
        if (config.H3_LOCAL_DIR / "FL2VA" / "model_index.json").is_file():
            return str(config.H3_LOCAL_DIR)
        return config.H3_REPO

    def _load(self, workflow: str, progress: ProgressFn):
        import torch
        from diffusers import ComponentsManager, ModularPipeline

        if self._pipe is not None and self._loaded_workflow in {workflow, "all"}:
            return self._pipe

        progress(0.02, "MiniMax H3 を読み込んでいます…")
        manager = ComponentsManager()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda":
            manager.enable_auto_cpu_offload(device="cuda", memory_reserve_margin="8GB")

        pipe = ModularPipeline.from_pretrained(
            self._model_id(),
            workflow=workflow,
            components_manager=manager,
        )
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        pipe.load_components(workflow=workflow, dtype=dtype)
        if device != "cuda":
            # Official path is GPU. CPU will almost certainly OOM; still attempt.
            pass
        self._pipe = pipe
        self._loaded_workflow = workflow
        return pipe

    def generate(self, req: GenerateRequest, progress: ProgressFn) -> GenerateResult:
        import torch
        from diffusers.utils.export_utils import encode_video as df_encode_video

        workflow = {
            "t2v": "t2va",
            "t2i": "t2va",
            "i2v": "fl2va",
            "fl2v": "fl2va",
            "ref2v": "ref2va",
        }.get(req.mode, "t2va")

        pipe = self._load("fl2va" if workflow != "ref2va" else "ref2va", progress)
        sizes = config.H3_ASPECT_SIZES.get(req.aspect_ratio, config.H3_ASPECT_SIZES["16:9"])
        width, height = sizes
        num_frames = 29 if req.mode == "t2i" else _snap_num_frames(req.duration)
        seed = req.seed if req.seed is not None else int.from_bytes(os_urandom(4), "little")
        generator = torch.Generator().manual_seed(seed)

        kwargs: dict = {
            "prompt": req.prompt,
            "num_frames": num_frames,
            "height": height,
            "width": width,
            "generator": generator,
            "output": ["videos", "audio", "sampling_rate"],
        }
        if req.steps:
            kwargs["num_inference_steps"] = req.steps
        if req.image is not None and workflow == "fl2va":
            kwargs["image"] = req.image.convert("RGB")
        if req.last_image is not None and workflow == "fl2va":
            kwargs["last_image"] = req.last_image.convert("RGB")
        if workflow == "ref2va":
            kwargs["references"] = self._build_references(req)

        progress(0.1, "H3-Base で生成中（768p・ステレオ音声）…")
        results = pipe(**kwargs)
        videos = results["videos"]
        audio = results["audio"]
        sr = int(results["sampling_rate"])

        from datetime import datetime

        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        video_path = config.OUTPUT_DIR / f"h3-{req.mode}-{stamp}.mp4"
        preview_path = config.OUTPUT_DIR / f"h3-{req.mode}-{stamp}.png"

        try:
            df_encode_video(
                videos[0],
                fps=24,
                output_path=str(video_path),
                audio=audio[0] if audio is not None else None,
                audio_sample_rate=sr,
            )
        except Exception:
            import numpy as np

            frames = videos[0]
            audio_np = None
            if audio is not None:
                audio_np = np.asarray(audio[0].detach().cpu() if hasattr(audio[0], "detach") else audio[0])
            encode_video(list(frames), video_path, fps=24, audio=audio_np, sample_rate=sr)

        extract_first_frame(video_path, preview_path)
        progress(1.0, "完了")

        kind = "image" if req.mode == "t2i" else "video"
        if req.mode == "t2i":
            # Keep the still as the primary artifact; video is extra.
            Image.open(preview_path).save(preview_path)
            return GenerateResult(
                engine=self.name,
                kind="image",
                output_path=preview_path,
                preview_path=preview_path,
                width=width,
                height=height,
                duration=None,
                seed=seed,
                note="MiniMax H3 の先頭フレームを画像として保存しました。",
                extras={"video_path": str(video_path)},
            )

        return GenerateResult(
            engine=self.name,
            kind=kind,
            output_path=video_path,
            preview_path=preview_path,
            width=width,
            height=height,
            duration=num_frames / 24.0,
            seed=seed,
            note="MiniMax H3-Base（768p、ネイティブステレオ音声）",
        )

    def _build_references(self, req: GenerateRequest):
        from diffusers.modular_pipelines.minimax_h3 import (
            MiniMaxH3AudioReference,
            MiniMaxH3ImageReference,
            MiniMaxH3VideoReference,
        )

        refs = []
        if req.image is not None:
            refs.append(MiniMaxH3ImageReference(image=req.image.convert("RGB")))
        for path in req.references:
            suffix = path.suffix.lower()
            if suffix in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
                refs.append(MiniMaxH3ImageReference.from_file(str(path)))
            elif suffix in {".mp4", ".mov", ".webm", ".mkv"}:
                refs.append(MiniMaxH3VideoReference.from_file(str(path)))
            elif suffix in {".wav", ".mp3", ".flac", ".ogg", ".m4a"}:
                refs.append(MiniMaxH3AudioReference.from_file(str(path)))
        return refs


def os_urandom(n: int) -> bytes:
    import os

    return os.urandom(n)
