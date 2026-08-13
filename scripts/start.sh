#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# shellcheck disable=SC1091
source "$ROOT/.venv/bin/activate"

export HF_HOME="${HF_HOME:-$ROOT/data/hf-cache}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export PYTHONUNBUFFERED=1
export MINIMAX_H3_ROOT="$ROOT"
export MINIMAX_TARGET_VRAM_GB="${MINIMAX_TARGET_VRAM_GB:-24}"
export MINIMAX_TARGET_RAM_GB="${MINIMAX_TARGET_RAM_GB:-64}"

mkdir -p "$ROOT/data/outputs" "$ROOT/data/uploads" "$ROOT/logs"

PORT="${PORT:-7860}"
HOST="${HOST:-0.0.0.0}"
PID_FILE="$ROOT/logs/studio.pid"
LOG_FILE="$ROOT/logs/studio.log"

is_up() {
  curl -fsS "http://127.0.0.1:${PORT}/api/health" >/dev/null 2>&1
}

if is_up; then
  echo "MiniMax H3 Studio already running on :${PORT}"
  exit 0
fi

if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "Waiting for existing process..."
else
  nohup python -m uvicorn app.main:app --host "$HOST" --port "$PORT" >>"$LOG_FILE" 2>&1 &
  echo $! >"$PID_FILE"
fi

for _ in $(seq 1 60); do
  if is_up; then
    echo "MiniMax H3 Studio ready at http://${HOST}:${PORT}"
    exit 0
  fi
  sleep 1
done

echo "Studio failed to become ready. Last log lines:" >&2
tail -n 80 "$LOG_FILE" >&2 || true
exit 1
