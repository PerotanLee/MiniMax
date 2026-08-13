#!/usr/bin/env bash
set -euo pipefail

# One-shot local launcher for a GPU PC (24GB VRAM / 64GB RAM class).
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export MINIMAX_H3_ROOT="$ROOT"
export MINIMAX_TARGET_VRAM_GB="${MINIMAX_TARGET_VRAM_GB:-24}"
export MINIMAX_TARGET_RAM_GB="${MINIMAX_TARGET_RAM_GB:-64}"
export HF_HOME="${HF_HOME:-$ROOT/data/hf-cache}"
export PORT="${PORT:-7860}"
export SKIP_CPU_WARM="${SKIP_CPU_WARM:-1}"

echo "=== このマシンの実測 ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi -L || true
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
else
  echo "nvidia-smi が見つかりません。CUDA ドライバを入れてから再実行してください。"
fi
free -h 2>/dev/null || true
df -h . | tail -1

bash "$ROOT/scripts/install.sh"
# shellcheck disable=SC1091
source "$ROOT/.venv/bin/activate"
python -m app.hardware

bash "$ROOT/scripts/start.sh"
python "$ROOT/scripts/load_h3.py"

url="http://127.0.0.1:${PORT}"
echo
echo "MiniMax H3 Studio: ${url}"
if command -v xdg-open >/dev/null 2>&1; then
  xdg-open "$url" >/dev/null 2>&1 || true
elif command -v open >/dev/null 2>&1; then
  open "$url" >/dev/null 2>&1 || true
fi
