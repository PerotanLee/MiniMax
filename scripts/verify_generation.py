#!/usr/bin/env python3
"""Generate a real image and video through the running Studio API."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:7860"


def wait_job(client: httpx.Client, job_id: str, timeout: float = 900) -> dict:
    start = time.time()
    while time.time() - start < timeout:
        job = client.get(f"/api/jobs/{job_id}").json()
        print(f"  [{job['status']}] {job.get('progress', 0):.0%} {job.get('message')}", flush=True)
        if job["status"] == "succeeded":
            return job
        if job["status"] == "failed":
            raise SystemExit(f"generation failed: {job.get('error')}")
        time.sleep(2)
    raise SystemExit(f"timeout waiting for job {job_id}")


def main() -> int:
    client = httpx.Client(base_url=BASE, timeout=60.0)
    health = client.get("/api/health")
    health.raise_for_status()
    print("health:", health.json())
    system = client.get("/api/system").json()
    print("system:", json.dumps(system, ensure_ascii=False, indent=2))

    print("\n=== 画像生成 ===")
    img_job = client.post(
        "/api/generate",
        data={
            "prompt": "a small red lighthouse at dusk, cinematic lighting, 35mm film",
            "mode": "t2i",
            "aspect_ratio": "1:1",
            "steps": "2",
            "seed": "42",
        },
    )
    img_job.raise_for_status()
    img = wait_job(client, img_job.json()["id"])
    print("image result:", img["result"])

    print("\n=== 動画生成 ===")
    vid_job = client.post(
        "/api/generate",
        data={
            "prompt": "waves below a red lighthouse, gentle camera drift, dusk",
            "mode": "t2v",
            "aspect_ratio": "16:9",
            "duration": "2",
            "steps": "2",
            "seed": "7",
        },
    )
    vid_job.raise_for_status()
    vid = wait_job(client, vid_job.json()["id"])
    print("video result:", vid["result"])

    root = Path(__file__).resolve().parent.parent
    img_path = root / "data" / "outputs" / img["result"]["filename"]
    vid_path = root / "data" / "outputs" / vid["result"]["filename"]
    if not img_path.is_file() or img_path.stat().st_size < 1000:
        raise SystemExit(f"image missing or too small: {img_path}")
    if not vid_path.is_file() or vid_path.stat().st_size < 1000:
        raise SystemExit(f"video missing or too small: {vid_path}")
    print(f"\nOK image={img_path} ({img_path.stat().st_size} bytes)")
    print(f"OK video={vid_path} ({vid_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
