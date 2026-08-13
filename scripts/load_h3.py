#!/usr/bin/env python3
"""Download MiniMax H3 FL2VA weights and load them with the 24GB GPU recipe."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.h3_manager import download_h3, h3_weights_complete, load_h3, read_status


def main() -> int:
    if not h3_weights_complete():
        print("Downloading MiniMax H3 FL2VA (~134GB)…", flush=True)
        download_h3()
    print("weights:", read_status(), flush=True)
    print("Loading MiniMax H3 (INT8 / 24GB offload)…", flush=True)
    load_h3(lambda frac, msg: print(f"{frac:.0%} {msg}", flush=True))
    print("loaded:", read_status(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
