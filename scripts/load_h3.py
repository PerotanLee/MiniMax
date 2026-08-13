#!/usr/bin/env python3
"""Download MiniMax H3 weights and load them inside the running Studio process."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import httpx

BASE = os.environ.get("STUDIO_URL", f"http://127.0.0.1:{os.environ.get('PORT', '7860')}")


def studio_up() -> bool:
    try:
        return httpx.get(f"{BASE}/api/health", timeout=2.0).json().get("ok") is True
    except Exception:
        return False


def ensure_studio() -> None:
    if studio_up():
        return
    print("Studio を起動しています…", flush=True)
    subprocess.check_call(["bash", str(ROOT / "scripts" / "start.sh")], cwd=str(ROOT))
    for _ in range(60):
        if studio_up():
            return
        time.sleep(1)
    raise SystemExit("Studio が起動しませんでした")


def status() -> dict:
    return httpx.get(f"{BASE}/api/h3/status", timeout=30.0).json()


def main() -> int:
    ensure_studio()
    print(f"Studio: {BASE}", flush=True)
    httpx.post(f"{BASE}/api/h3/download", timeout=30.0)
    while True:
        st = status()
        print(f"  [{st.get('download')}/{st.get('load')}] {st.get('message')}", flush=True)
        if st.get("loaded"):
            print("MiniMax H3 本体をロードしました。", flush=True)
            return 0
        if st.get("download") == "failed":
            print(st.get("error") or st.get("message"), file=sys.stderr)
            return 1
        if st.get("complete") and st.get("download") in {"succeeded", "idle"}:
            print("GPU 上で H3 をロードしています（数分かかることがあります）…", flush=True)
            res = httpx.post(f"{BASE}/api/h3/load", timeout=None)
            if res.status_code >= 400:
                body = res.json() if "json" in res.headers.get("content-type", "") else {"detail": res.text}
                print(body.get("detail") or body, file=sys.stderr)
                return 1
            st = status()
            if st.get("loaded"):
                print("MiniMax H3 本体をロードしました。", flush=True)
                return 0
            print(st.get("error") or "ロードに失敗しました", file=sys.stderr)
            return 1
        time.sleep(3)


if __name__ == "__main__":
    raise SystemExit(main())
