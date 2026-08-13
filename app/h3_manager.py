"""Download and load MiniMax H3 for a 24GB GPU / 64GB RAM machine."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

from app import config

STATUS_PATH = config.MODEL_DIR / "h3-status.json"
_lock = threading.Lock()
_thread: threading.Thread | None = None
_pipe = None
_load_error: str | None = None

REQUIRED_SHARDS = (
    [f"transformer/diffusion_pytorch_model-{i:05d}-of-00014.safetensors" for i in range(1, 15)]
    + [f"text_encoder/model-{i:05d}-of-00014.safetensors" for i in range(1, 15)]
    + [
        "vae/diffusion_pytorch_model-00001-of-00003.safetensors",
        "vae/diffusion_pytorch_model-00002-of-00003.safetensors",
        "vae/diffusion_pytorch_model-00003-of-00003.safetensors",
        "audio_vae/diffusion_pytorch_model.safetensors",
        "modular_model_index.json",
    ]
)


def _write_status(**fields) -> None:
    config.ensure_dirs()
    current = read_status()
    current.update(fields)
    current["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    STATUS_PATH.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")


def read_status() -> dict:
    if STATUS_PATH.is_file():
        try:
            return json.loads(STATUS_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "download": "idle",
        "load": "idle",
        "bytes": 0,
        "message": "",
        "loaded": False,
        "error": None,
    }


def downloaded_bytes() -> int:
    root = config.H3_LOCAL_DIR
    if not root.is_dir():
        return 0
    total = 0
    for path in root.rglob("*"):
        if path.is_file() and ".cache" not in path.parts:
            total += path.stat().st_size
    return total


def h3_weights_complete() -> bool:
    root = config.H3_LOCAL_DIR
    for rel in REQUIRED_SHARDS:
        path = root / rel
        if not path.is_file():
            return False
        if path.suffix == ".safetensors" and path.stat().st_size < 10_000_000:
            return False
    return True


def h3_weights_present() -> bool:
    if h3_weights_complete():
        return True
    hub = config.HF_CACHE / "hub"
    if hub.is_dir():
        for child in hub.glob("models--MiniMaxAI--MiniMax-H3"):
            snaps = list(child.glob("snapshots/*"))
            if snaps:
                return True
    return False


def is_loaded() -> bool:
    return _pipe is not None


def get_pipe():
    return _pipe


def download_h3(progress_cb=None) -> str:
    from huggingface_hub import snapshot_download

    config.ensure_dirs()
    config.H3_LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    _write_status(download="running", message="MiniMax H3（FL2VA / ~134GB）をダウンロード中…", error=None)

    def _tick():
        while True:
            status = read_status()
            if status.get("download") not in {"running"}:
                break
            size = downloaded_bytes()
            gb = size / 1024**3
            _write_status(bytes=size, message=f"ダウンロード中 {gb:.1f} GB / 約 134 GB")
            if progress_cb:
                progress_cb(min(gb / 134.0, 0.99), f"ダウンロード中 {gb:.1f} GB")
            time.sleep(5)

    ticker = threading.Thread(target=_tick, daemon=True)
    ticker.start()
    try:
        path = snapshot_download(
            repo_id=config.H3_REPO,
            local_dir=str(config.H3_LOCAL_DIR),
            allow_patterns=config.H3_DIFFUSERS_PATTERNS,
            max_workers=8,
        )
        _write_status(
            download="succeeded",
            bytes=downloaded_bytes(),
            message="H3 重みのダウンロードが完了しました",
            complete=h3_weights_complete(),
        )
        return path
    except Exception as exc:
        _write_status(download="failed", error=str(exc), message=f"ダウンロード失敗: {exc}")
        raise


def start_download_background() -> dict:
    global _thread
    with _lock:
        status = read_status()
        if status.get("download") == "running" and _thread and _thread.is_alive():
            return status
        if h3_weights_complete():
            _write_status(download="succeeded", complete=True, message="H3 重みは既に揃っています", bytes=downloaded_bytes())
            return read_status()

        def _run():
            try:
                download_h3()
            except Exception:
                pass

        _thread = threading.Thread(target=_run, name="h3-download", daemon=True)
        _thread.start()
        return read_status()


def load_h3(progress_cb=None):
    """Load MiniMax H3 with the official 24GB consumer recipe (int8 + group offload)."""
    global _pipe, _load_error
    import torch

    if _pipe is not None:
        return _pipe
    if not h3_weights_complete() and not h3_weights_present():
        raise RuntimeError("MiniMax H3 の重みがまだありません。先にダウンロードしてください。")
    if not torch.cuda.is_available():
        _load_error = "CUDA GPU がありません。24GB クラスの NVIDIA GPU が必要です。"
        _write_status(load="failed", loaded=False, error=_load_error, message=_load_error)
        raise RuntimeError(_load_error)

    from diffusers import MiniMaxH3Transformer3DModel, ModularPipeline, TorchAoConfig
    from diffusers.hooks import apply_group_offloading
    from torchao.quantization import Int8WeightOnlyConfig
    from transformers import Qwen3VLForConditionalGeneration
    from transformers import TorchAoConfig as TransformersTorchAoConfig

    model_id = str(config.H3_LOCAL_DIR) if (config.H3_LOCAL_DIR / "modular_model_index.json").is_file() else config.H3_REPO
    if progress_cb:
        progress_cb(0.05, "H3 Transformer を INT8 で読み込み中…")
    _write_status(load="running", message="H3 Transformer を INT8 で読み込み中…", error=None)

    pipe = ModularPipeline.from_pretrained(model_id)
    transformer = MiniMaxH3Transformer3DModel.from_pretrained(
        model_id,
        subfolder="transformer",
        dtype=torch.bfloat16,
        quantization_config=TorchAoConfig(
            Int8WeightOnlyConfig(version=2),
            modules_to_not_convert=[
                "proj_in",
                "audio_proj_in",
                "context_embedder",
                "time_embedder",
                "time_proj",
                "token_refiner",
                "norm_out",
                "proj_out",
                "audio_proj_out",
            ],
        ),
        low_cpu_mem_usage=False,
    )
    if progress_cb:
        progress_cb(0.45, "Qwen3-VL テキストエンコーダを INT8 で読み込み中…")
    _write_status(message="Qwen3-VL テキストエンコーダを INT8 で読み込み中…")
    text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
        model_id,
        subfolder="text_encoder",
        dtype=torch.bfloat16,
        quantization_config=TransformersTorchAoConfig(
            Int8WeightOnlyConfig(version=2),
            modules_to_not_convert=[
                "model.visual",
                "model.language_model.embed_tokens",
                "model.language_model.norm",
                "lm_head",
            ],
        ),
    )
    pipe.update_components(transformer=transformer, text_encoder=text_encoder)
    if progress_cb:
        progress_cb(0.75, "VAE とスケジューラを読み込み中…")
    pipe.load_components(workflow="t2va", dtype=torch.bfloat16)
    pipe.transformer.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)

    vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    offload = dict(onload_device=torch.device("cuda"), offload_device=torch.device("cpu"), use_stream=True)
    pipe.transformer.enable_group_offload(offload_type="block_level", num_blocks_per_group=1, **offload)
    apply_group_offloading(pipe.text_encoder.model, offload_type="leaf_level", **offload)
    if vram < 32:
        # 24GB class: keep VAEs offloaded too so host RAM stays within ~64GB.
        apply_group_offloading(pipe.vae, offload_type="leaf_level", onload_device=torch.device("cuda"), offload_device=torch.device("cpu"))
        apply_group_offloading(
            pipe.audio_vae, offload_type="leaf_level", onload_device=torch.device("cuda"), offload_device=torch.device("cpu")
        )
    else:
        pipe.vae.to("cuda")
        pipe.audio_vae.to("cuda")

    _pipe = pipe
    _load_error = None
    _write_status(load="succeeded", loaded=True, message="MiniMax H3-Base をロードしました（INT8 / 24GB レシピ）")
    if progress_cb:
        progress_cb(1.0, "H3 ロード完了")
    return pipe
