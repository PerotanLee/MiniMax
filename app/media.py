"""Encode frames + optional stereo audio into an H.264 MP4."""

from __future__ import annotations

import os
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
from PIL import Image


def _to_uint8_rgb(frame) -> Image.Image:
    if isinstance(frame, Image.Image):
        return frame.convert("RGB")
    arr = np.asarray(frame)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 1) if arr.max() <= 1.0 else np.clip(arr, 0, 255)
        arr = (arr * 255).astype(np.uint8) if arr.max() <= 1.0 else arr.astype(np.uint8)
    if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    return Image.fromarray(arr[..., :3])


def write_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    audio = np.asarray(audio)
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=0)
    if audio.shape[0] not in (1, 2) and audio.shape[-1] in (1, 2):
        audio = audio.T
    if audio.shape[0] == 1:
        audio = np.vstack([audio, audio])
    pcm = np.clip(audio, -1.0, 1.0)
    pcm = (pcm * 32767).astype(np.int16)
    interleaved = np.ascontiguousarray(pcm.T)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(interleaved.tobytes())


def synth_stereo_bed(prompt: str, duration_s: float, sample_rate: int = 32000) -> np.ndarray:
    """Lightweight stereo ambience so CPU-mode videos still have a soundtrack."""
    n = int(duration_s * sample_rate)
    t = np.linspace(0, duration_s, n, endpoint=False)
    seed = abs(hash(prompt)) % (2**32)
    rng = np.random.default_rng(seed)
    f1 = 110 + (seed % 40)
    f2 = 165 + ((seed // 7) % 50)
    left = 0.12 * np.sin(2 * np.pi * f1 * t) + 0.05 * np.sin(2 * np.pi * (f1 * 2) * t)
    right = 0.12 * np.sin(2 * np.pi * f2 * t + 0.3) + 0.05 * np.sin(2 * np.pi * (f2 * 1.5) * t)
    noise = rng.normal(0, 0.015, size=n)
    env = np.linspace(0, 1, int(0.4 * sample_rate), endpoint=True)
    fade = np.ones(n)
    fade[: env.size] = env
    fade[-env.size :] = env[::-1]
    left = (left + noise) * fade
    right = (right + noise[::-1] * 0.7) * fade
    return np.stack([left, right], axis=0).astype(np.float32)


def encode_video(
    frames: list,
    output_path: Path,
    fps: int = 24,
    audio: np.ndarray | None = None,
    sample_rate: int = 32000,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    images = [_to_uint8_rgb(f) for f in frames]
    if not images:
        raise ValueError("no frames to encode")

    with tempfile.TemporaryDirectory(prefix="h3-frames-") as tmp:
        tmp_path = Path(tmp)
        width, height = images[0].size
        # H.264 needs even dimensions
        if width % 2 or height % 2:
            width += width % 2
            height += height % 2
            images = [im.resize((width, height), Image.Resampling.LANCZOS) for im in images]
        for i, im in enumerate(images):
            im.save(tmp_path / f"frame_{i:05d}.png")
        audio_args: list[str] = []
        wav_path = tmp_path / "audio.wav"
        if audio is not None:
            write_wav(wav_path, audio, sample_rate)
            audio_args = ["-i", str(wav_path), "-c:a", "aac", "-b:a", "192k", "-shortest"]
        cmd = [
            "ffmpeg",
            "-y",
            "-framerate",
            str(fps),
            "-i",
            str(tmp_path / "frame_%05d.png"),
            *audio_args,
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
        env = os.environ.copy()
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed: {proc.stderr[-2000:]}")
    return output_path


def extract_first_frame(video_path: Path, image_path: Path) -> Path:
    image_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-i", str(video_path), "-frames:v", "1", str(image_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg frame extract failed: {proc.stderr[-1000:]}")
    return image_path
