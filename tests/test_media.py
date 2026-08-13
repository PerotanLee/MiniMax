from pathlib import Path

import numpy as np
from PIL import Image

from app.media import encode_video, synth_stereo_bed, write_wav


def test_encode_short_clip(tmp_path: Path):
    frames = []
    for i in range(8):
        arr = np.zeros((64, 96, 3), dtype=np.uint8)
        arr[:, :, 0] = 40 + i * 20
        arr[:, :, 2] = 180
        frames.append(Image.fromarray(arr))
    audio = synth_stereo_bed("test lighthouse", 8 / 12, sample_rate=8000)
    out = tmp_path / "clip.mp4"
    encode_video(frames, out, fps=12, audio=audio, sample_rate=8000)
    assert out.is_file()
    assert out.stat().st_size > 500


def test_write_wav(tmp_path: Path):
    path = tmp_path / "bed.wav"
    audio = synth_stereo_bed("prompt", 0.5, sample_rate=8000)
    write_wav(path, audio, 8000)
    assert path.stat().st_size > 100
