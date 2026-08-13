#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck disable=SC1091
source "$ROOT/.venv/bin/activate"

export HF_HOME="${HF_HOME:-$ROOT/data/hf-cache}"
VARIANT="${1:-cpu-studio}"

python -m app.download_models --variant "$VARIANT"
