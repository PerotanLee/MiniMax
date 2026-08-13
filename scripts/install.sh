#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export MINIMAX_H3_ROOT="$ROOT"
export MINIMAX_TARGET_VRAM_GB="${MINIMAX_TARGET_VRAM_GB:-24}"
export MINIMAX_TARGET_RAM_GB="${MINIMAX_TARGET_RAM_GB:-64}"
export HF_HOME="${HF_HOME:-$ROOT/data/hf-cache}"

has_nvidia() {
  command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1
}

if ! python3 -c "import ensurepip" 2>/dev/null; then
  if command -v apt-get >/dev/null 2>&1; then
    sudo apt-get update -qq
    sudo apt-get install -y python3-venv python3-dev build-essential ffmpeg libsndfile1
  fi
fi

python3 -m venv "$ROOT/.venv"
# shellcheck disable=SC1091
source "$ROOT/.venv/bin/activate"

python -m pip install --upgrade pip wheel setuptools

cuda_tag() {
  local ver
  ver="$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -1 || true)"
  python - "$ver" <<'PY'
import sys
raw = sys.argv[1] or "12.4"
parts = raw.split(".")
major, minor = int(parts[0]), int(parts[1] if len(parts) > 1 else 0)
if (major, minor) >= (12, 8):
    print("cu128")
elif (major, minor) >= (12, 6):
    print("cu126")
else:
    print("cu124")
PY
}

if python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  echo "PyTorch with CUDA already present"
elif has_nvidia; then
  tag="$(cuda_tag)"
  echo "NVIDIA GPU detected. Installing PyTorch ${tag}…"
  if ! python -m pip install --upgrade torch torchvision --index-url "https://download.pytorch.org/whl/${tag}"; then
    echo "Falling back to cu124 wheels…"
    python -m pip install --upgrade torch torchvision --index-url "https://download.pytorch.org/whl/cu124"
  fi
else
  echo "No NVIDIA GPU detected. Installing CPU PyTorch."
  python -m pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cpu
fi

python -m pip install -r "$ROOT/requirements.txt"

python - <<'PY' || python -m pip install --upgrade "git+https://github.com/huggingface/diffusers.git"
from importlib.metadata import version
print("diffusers", version("diffusers"))
ok = False
try:
    from diffusers.modular_pipelines import minimax_h3  # noqa: F401
    ok = True
except Exception:
    pass
if not ok:
    try:
        from diffusers import MiniMaxH3Transformer3DModel  # noqa: F401
        ok = True
    except Exception:
        pass
if not ok:
    raise SystemExit("MiniMax H3 blocks missing from installed diffusers")
print("MiniMax H3 diffusers integration: OK")
PY

mkdir -p "$ROOT/data/outputs" "$ROOT/data/uploads" "$ROOT/data/hf-cache" "$ROOT/data/models" "$ROOT/logs"

if [[ "${SKIP_CPU_WARM:-}" != "1" ]] && ! has_nvidia; then
  python -m app.download_models --variant cpu-studio
fi

echo "Install complete"
python -m app.hardware
