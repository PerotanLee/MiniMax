"""Official MiniMax H3 engine via Hugging Face diffusers ModularPipeline."""

from __future__ import annotations

import os
from datetime import datetime

from PIL import Image

from app import config
from app.engines.base import Engine, GenerateRequest, GenerateResult, ProgressFn
from app.h3_manager import get_pipe, h3_weights_present, load_h3
from app.media import encode_video, extract_first_frame


def _snap_num_frames(duration_s: float) -> int:
    raw = int(round(max(5.0, min(15.0, duration_s)) * 24))
    n = max(0, (raw - 5 + 16) // 17)
    frames = 17 * n + 5
    while frames / 24.0 < 5.0:
        n += 1
        frames = 17 * n + 5
    while frames / 24.0 > 15.0 and n > 0:
        n -= 1
        frames = 17 * n + 5
    return frames


def _canvas(aspect: str) -> tuple[int, int]:
    import torch

    sizes = config.H3_ASPECT_SIZES
    if torch.cuda.is_available():
        vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if vram < 40:
            sizes = config.H3_CONSUMER_ASPECT_SIZES
    return sizes.get(aspect, sizes["16:9"])


class MiniMaxH3Engine(Engine):
    name = "minimax_h3"

    def generate(self, req: GenerateRequest, progress: ProgressFn) -> GenerateResult:
        import torch

        pipe = get_pipe() or load_h3(progress)
        workflow = {
            "t2v": "t2va",
            "t2i": "t2va",
            "i2v": "fl2va",
            "fl2v": "fl2va",
            "ref2v": "ref2va",
        }.get(req.mode, "t2va")
        if workflow == "ref2va":
            raise RuntimeError("Ref2VA 重みはこの 24GB 向けロードでは未取得です。FL2VA（テキスト/画像→動画）を使ってください。")

        width, height = _canvas(req.aspect_ratio)
        num_frames = 29 if req.mode == "t2i" else _snap_num_frames(req.duration)
        seed = req.seed if req.seed is not None else int.from_bytes(os.urandom(4), "little")
        generator = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(seed)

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
        if req.image is not None:
            kwargs["image"] = req.image.convert("RGB")
        if req.last_image is not None:
            kwargs["last_image"] = req.last_image.convert("RGB")

        progress(0.12, f"H3-Base 生成中（{width}×{height}・{num_frames}f）…")
        results = pipe(**kwargs)
        videos = results["videos"]
        audio = results["audio"]
        sr = int(results["sampling_rate"])

        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        video_path = config.OUTPUT_DIR / f"h3-{req.mode}-{stamp}.mp4"
        preview_path = config.OUTPUT_DIR / f"h3-{req.mode}-{stamp}.png"

        try:
            from diffusers.utils.export_utils import encode_video as df_encode_video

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

        if req.mode == "t2i":
            return GenerateResult(
                engine=self.name,
                kind="image",
                output_path=preview_path,
                preview_path=preview_path,
                width=width,
                height=height,
                seed=seed,
                note="MiniMax H3 の先頭フレームを画像として保存しました。",
                extras={"video_path": str(video_path)},
            )
        return GenerateResult(
            engine=self.name,
            kind="video",
            output_path=video_path,
            preview_path=preview_path,
            width=width,
            height=height,
            duration=num_frames / 24.0,
            seed=seed,
            note="MiniMax H3-Base（24GB INT8 オフロード、ネイティブステレオ音声）",
        )
