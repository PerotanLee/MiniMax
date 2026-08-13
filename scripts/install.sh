#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if ! python3 -c "import ensurepip" 2>/dev/null; then
  sudo apt-get update -qq
  sudo apt-get install -y python3.12-venv python3-dev build-essential ffmpeg libsndfile1
fi

python3 -m venv "$ROOT/.venv"
# shellcheck disable=SC1091
source "$ROOT/.venv/bin/activate"

python -m pip install --upgrade pip wheel setuptools

if python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  echo "PyTorch with CUDA already present"
else
  python -m pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cpu
fi

python -m pip install -r "$ROOT/requirements.txt"

# MiniMax-H3 landed on diffusers main in Aug 2026. Prefer a build that includes it.
python - <<'PY' || python -m pip install --upgrade "git+https://github.com/huggingface/diffusers.git"
from importlib.metadata import version
import diffusers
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

# Warm the CPU studio image model so first generation does not block on a Hub fetch.
python -m app.download_models --variant cpu-studio

echo "Install complete"
