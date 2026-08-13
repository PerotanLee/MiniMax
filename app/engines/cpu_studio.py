"""CPU studio engine: real local image/video generation when H3 cannot run.

MiniMax H3 needs a GPU and tens of GB of host RAM. This engine keeps the same
UI modes working on CPU-only machines by using compact diffusion models.
"""

from __future__ import annotations

import gc
import os
from datetime import datetime

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter

from app import config
from app.engines.base import Engine, GenerateRequest, GenerateResult, ProgressFn
from app.media import encode_video, extract_first_frame, synth_stereo_bed


def _even(n: int) -> int:
    return n if n % 2 == 0 else n + 1


def _size_for(req: GenerateRequest, image: bool) -> tuple[int, int]:
    w, h = config.CPU_ASPECT_SIZES.get(req.aspect_ratio, config.CPU_ASPECT_SIZES["16:9"])
    if image:
        # sd-turbo is happiest near 512
        scale = 512 / max(w, h)
        w, h = int(w * scale), int(h * scale)
    w, h = _even(max(256, w)), _even(max(256, h))
    return w, h


class CpuStudioEngine(Engine):
    name = "cpu_studio"

    def __init__(self) -> None:
        self._image_pipe = None
        self._video_pipe = None
        self._video_load_failed = False

    def _release_video(self) -> None:
        if self._video_pipe is not None:
            del self._video_pipe
            self._video_pipe = None
            gc.collect()

    def _release_image(self) -> None:
        if self._image_pipe is not None:
            del self._image_pipe
            self._image_pipe = None
            gc.collect()

    def _image_pipeline(self, progress: ProgressFn):
        if self._image_pipe is not None:
            return self._image_pipe
        self._release_video()
        progress(0.04, f"画像モデルを読み込み中（{config.CPU_IMAGE_MODEL}）…")
        from diffusers import AutoPipelineForImage2Image, AutoPipelineForText2Image

        dtype = torch.float32
        t2i = AutoPipelineForText2Image.from_pretrained(
            config.CPU_IMAGE_MODEL,
            torch_dtype=dtype,
            safety_checker=None,
        )
        t2i.to("cpu")
        try:
            t2i.enable_attention_slicing()
        except Exception:
            pass
        try:
            i2i = AutoPipelineForImage2Image.from_pipe(t2i)
        except Exception:
            i2i = AutoPipelineForImage2Image.from_pretrained(
                config.CPU_IMAGE_MODEL,
                torch_dtype=dtype,
                safety_checker=None,
            )
            i2i.to("cpu")
        self._image_pipe = {"t2i": t2i, "i2i": i2i}
        return self._image_pipe

    def _video_pipeline(self, progress: ProgressFn):
        if self._video_pipe is not None:
            return self._video_pipe
        if self._video_load_failed:
            return None
        self._release_image()
        progress(0.04, f"動画モデルを読み込み中（{config.CPU_VIDEO_MODEL}）…")
        try:
            from diffusers import DiffusionPipeline, DPMSolverMultistepScheduler

            pipe = DiffusionPipeline.from_pretrained(
                config.CPU_VIDEO_MODEL,
                torch_dtype=torch.float32,
            )
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
            pipe.to("cpu")
            try:
                pipe.enable_attention_slicing()
                pipe.enable_vae_slicing()
            except Exception:
                pass
            self._video_pipe = pipe
            return pipe
        except Exception as exc:
            self._video_load_failed = True
            progress(0.05, f"動画モデルを読み込めなかったため、キーフレーム合成に切り替えます（{exc}）")
            return None

    def generate(self, req: GenerateRequest, progress: ProgressFn) -> GenerateResult:
        seed = req.seed if req.seed is not None else int.from_bytes(os.urandom(4), "little")
        if req.mode == "t2i":
            return self._generate_image(req, seed, progress)
        return self._generate_video(req, seed, progress)

    def _generate_image(self, req: GenerateRequest, seed: int, progress: ProgressFn) -> GenerateResult:
        pipes = self._image_pipeline(progress)
        width, height = _size_for(req, image=True)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        steps = req.steps or 4
        progress(0.15, "画像を生成しています…")
        if req.image is not None:
            init = req.image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
            out = pipes["i2i"](
                prompt=req.prompt,
                image=init,
                num_inference_steps=max(steps, 2),
                strength=0.55,
                guidance_scale=0.0,
                generator=generator,
            ).images[0]
        else:
            out = pipes["t2i"](
                prompt=req.prompt,
                num_inference_steps=steps,
                guidance_scale=0.0,
                width=width,
                height=height,
                generator=generator,
            ).images[0]
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        path = config.OUTPUT_DIR / f"img-{stamp}.png"
        out.save(path)
        progress(1.0, "完了")
        return GenerateResult(
            engine=self.name,
            kind="image",
            output_path=path,
            preview_path=path,
            width=out.width,
            height=out.height,
            seed=seed,
            note="CPU スタジオ（SD-Turbo）。GPU 導入後は MiniMax H3 に切り替わります。",
        )

    def _generate_video(self, req: GenerateRequest, seed: int, progress: ProgressFn) -> GenerateResult:
        duration = min(max(req.duration, 2.0), 6.0)
        width, height = _size_for(req, image=False)
        # Prefer native T2V when there is no conditioning image.
        # Native 1.7B T2V needs ~12GB+ headroom in fp32; skip on this class of VM.
        try:
            import psutil

            ram_gb = psutil.virtual_memory().total / (1024**3)
        except Exception:
            ram_gb = 16.0
        use_native = (
            req.mode == "t2v"
            and req.image is None
            and req.last_image is None
            and ram_gb >= 24
        )
        frames: list[Image.Image] = []
        if use_native:
            pipe = self._video_pipeline(progress)
            if pipe is not None:
                frames = self._native_t2v(pipe, req, seed, width, height, duration, progress)
        if not frames:
            frames = self._keyframe_video(req, seed, width, height, duration, progress)

        fps = 12
        audio = synth_stereo_bed(req.prompt, len(frames) / fps)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        video_path = config.OUTPUT_DIR / f"vid-{stamp}.mp4"
        preview_path = config.OUTPUT_DIR / f"vid-{stamp}.png"
        progress(0.92, "MP4 に書き出しています…")
        encode_video(frames, video_path, fps=fps, audio=audio, sample_rate=32000)
        frames[0].save(preview_path)
        progress(1.0, "完了")
        return GenerateResult(
            engine=self.name,
            kind="video",
            output_path=video_path,
            preview_path=preview_path,
            width=frames[0].width,
            height=frames[0].height,
            duration=len(frames) / fps,
            seed=seed,
            note="CPU スタジオで生成した短いクリップです。MiniMax H3 本体は GPU と大容量 RAM が必要です。",
        )

    def _native_t2v(self, pipe, req, seed, width, height, duration, progress: ProgressFn) -> list[Image.Image]:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        num_frames = min(16, max(8, int(duration * 8)))
        steps = req.steps or 12
        progress(0.12, f"テキストから動画を生成中（{num_frames} フレーム）…")

        def cb(step, timestep, latents):
            frac = 0.12 + 0.75 * (step / max(steps - 1, 1))
            progress(frac, f"デノイズ {step + 1}/{steps}")

        try:
            result = pipe(
                req.prompt,
                num_inference_steps=steps,
                num_frames=num_frames,
                height=min(height, 256),
                width=min(width, 256) if min(width, height) == width else min(width, 448),
                generator=generator,
                callback=cb,
                callback_steps=1,
            )
        except TypeError:
            result = pipe(
                req.prompt,
                num_inference_steps=steps,
                num_frames=num_frames,
                generator=generator,
            )
        raw = result.frames
        seq = raw[0] if raw and isinstance(raw[0], (list, tuple, np.ndarray)) else raw
        images: list[Image.Image] = []
        for frame in seq:
            if isinstance(frame, Image.Image):
                images.append(frame.convert("RGB"))
            else:
                arr = np.asarray(frame)
                if arr.dtype != np.uint8:
                    arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8) if arr.max() <= 1.5 else arr.astype(np.uint8)
                images.append(Image.fromarray(arr[..., :3]))
        target = _size_for(req, image=False)
        return [im.resize(target, Image.Resampling.LANCZOS) for im in images]

    def _keyframe_video(
        self,
        req: GenerateRequest,
        seed: int,
        width: int,
        height: int,
        duration: float,
        progress: ProgressFn,
    ) -> list[Image.Image]:
        pipes = self._image_pipeline(progress)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        steps = req.steps or 4
        n_keys = 2 if duration <= 2.5 else (4 if req.last_image is None else 5)
        progress(0.12, "キーフレームを生成しています…")

        start = req.image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS) if req.image else None
        end = req.last_image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS) if req.last_image else None
        if start is None and req.references:
            for path in req.references:
                if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
                    start = Image.open(path).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
                    break

        keys: list[Image.Image] = []
        for i in range(n_keys):
            g = torch.Generator(device="cpu").manual_seed(seed + i * 17)
            t = i / max(n_keys - 1, 1)
            if start is not None and end is not None:
                blend = Image.blend(start, end, t)
                img = pipes["i2i"](
                    prompt=req.prompt,
                    image=blend,
                    num_inference_steps=max(steps, 2),
                    strength=0.35 + 0.2 * abs(0.5 - t),
                    guidance_scale=0.0,
                    generator=g,
                ).images[0]
            elif start is not None:
                img = pipes["i2i"](
                    prompt=req.prompt,
                    image=start,
                    num_inference_steps=max(steps, 2),
                    strength=0.28 + 0.12 * t,
                    guidance_scale=0.0,
                    generator=g,
                ).images[0]
            else:
                img = pipes["t2i"](
                    prompt=req.prompt,
                    num_inference_steps=steps,
                    guidance_scale=0.0,
                    width=width,
                    height=height,
                    generator=g,
                ).images[0]
            keys.append(img.convert("RGB").resize((width, height), Image.Resampling.LANCZOS))
            progress(0.12 + 0.6 * ((i + 1) / n_keys), f"キーフレーム {i + 1}/{n_keys}")

        fps = 12
        total = max(int(duration * fps), n_keys)
        return _interpolate_keys(keys, total)


def _interpolate_keys(keys: list[Image.Image], total: int) -> list[Image.Image]:
    if total <= len(keys):
        return keys[:total]
    frames: list[Image.Image] = []
    segs = len(keys) - 1
    for i in range(total):
        pos = i * segs / max(total - 1, 1)
        idx = min(int(pos), segs - 1)
        t = pos - idx
        a, b = keys[idx], keys[idx + 1]
        blended = Image.blend(a, b, t)
        # Gentle Ken-Burns so the clip does not look like a slideshow.
        zoom = 1.0 + 0.04 * np.sin(i / total * np.pi)
        w, h = blended.size
        nw, nh = int(w * zoom), int(h * zoom)
        grown = blended.resize((nw, nh), Image.Resampling.BICUBIC)
        left = (nw - w) // 2
        top = (nh - h) // 2
        crop = grown.crop((left, top, left + w, top + h))
        if i % 7 == 0:
            crop = ImageEnhance.Contrast(crop).enhance(1.02)
        frames.append(crop.filter(ImageFilter.SMOOTH))
    return frames
