"""Contract-shaped stub backend for the iOS client.

Implements the polling job API so the phone app can be finished and tested
before the real GPU host is chosen. Renders procedural clips: the seed
changes the output, which is what makes it usable for wiring verification.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse

DIM_MULTIPLE = 32
FRAME_MULTIPLE = 4
MIN_FRAMES = 5
FPS = 24

JOB_SECONDS = float(os.environ.get("STUB_JOB_SECONDS", "20"))
MAX_STUB_FRAMES = int(os.environ.get("STUB_MAX_FRAMES", "48"))
VIDEO_DIR = Path(os.environ.get("STUB_VIDEO_DIR", Path.home() / ".cache" / "wan-stub"))
QUEUE_DEPTH = int(os.environ.get("STUB_QUEUE_DEPTH", "1"))

app = FastAPI(title="Wan stub backend", version="1")


def snap_dim(value: int) -> int:
    return max(DIM_MULTIPLE, (int(value) // DIM_MULTIPLE) * DIM_MULTIPLE)


def snap_frames(value: int) -> int:
    clamped = min(max(int(value), MIN_FRAMES), 121)
    k = (clamped - 1) // FRAME_MULTIPLE
    return max(MIN_FRAMES, k * FRAME_MULTIPLE + 1)


@dataclass
class Job:
    id: str
    params: dict[str, Any]
    created: float = field(default_factory=time.monotonic)
    error: str | None = None
    video_path: Path | None = None
    rendered: bool = False


_STORE: dict[str, Job] = {}


def reset_store() -> None:
    _STORE.clear()


def _stage(job: Job, now: float) -> tuple[str, float | None, int | None]:
    if job.error:
        return "failed", None, None
    elapsed = now - job.created
    queue_end = JOB_SECONDS * 0.15
    if elapsed < queue_end:
        ahead = min(max(len(_STORE) - 1, 0), QUEUE_DEPTH)
        return "queued", 0.0, ahead
    if elapsed < JOB_SECONDS:
        progress = (elapsed - queue_end) / max(JOB_SECONDS - queue_end, 1e-6)
        return "generating", min(max(progress, 0.0), 1.0), None
    return "succeeded", 1.0, None


def render_clip(path: Path, height: int, width: int, frames: int, seed: int) -> None:
    import imageio.v2 as imageio

    rng = np.random.default_rng(abs(int(seed)) or 1)
    base = rng.uniform(0.1, 0.9, size=3)
    drift = rng.uniform(-0.4, 0.4, size=3)
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float64)
    ys /= max(height - 1, 1)
    xs /= max(width - 1, 1)

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        path, fps=FPS, codec="libx264", quality=6, macro_block_size=16
    )
    try:
        for i in range(frames):
            t = i / max(frames - 1, 1)
            phase = 2 * np.pi * (xs * 0.5 + ys * 0.5 + t)
            frame = np.stack(
                [
                    np.clip(base[c] + drift[c] * np.sin(phase + c), 0, 1)
                    for c in range(3)
                ],
                axis=-1,
            )
            writer.append_data((frame * 255).astype(np.uint8))
    finally:
        writer.close()


@app.get("/health")
def health() -> dict[str, Any]:
    return {"ok": True, "backend": "stub", "job_seconds": JOB_SECONDS}


@app.post("/jobs", status_code=202)
async def create_job(image: UploadFile | None = File(None), params: str = Form("")) -> dict[str, str]:
    if image is None:
        raise HTTPException(status_code=400, detail="an image file is required")
    blob = await image.read()
    if not blob:
        raise HTTPException(status_code=400, detail="uploaded image was empty")

    try:
        parsed = json.loads(params) if params.strip() else {}
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"params is not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise HTTPException(status_code=400, detail="params must be a JSON object")

    job_id = uuid.uuid4().hex[:12]
    resolved = {
        "height": snap_dim(parsed.get("height", 480)),
        "width": snap_dim(parsed.get("width", 832)),
        "frames": snap_frames(parsed.get("frames", 81)),
    }
    parsed = {**parsed, **resolved, "image_bytes": len(blob)}
    _STORE[job_id] = Job(id=job_id, params=parsed)
    return {"job_id": job_id}


@app.get("/jobs/{job_id}")
def job_status(job_id: str) -> dict[str, Any]:
    job = _STORE.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="no such job")

    stage, progress, position = _stage(job, time.monotonic())
    payload: dict[str, Any] = {
        "job_id": job.id,
        "stage": stage,
        "position": position,
        "eta_seconds": None,
        "progress": progress,
        "video_url": None,
        "error": job.error,
        "resolved": job.params,
    }
    if stage == "failed":
        return payload

    if stage == "succeeded" and not job.rendered:
        frames = min(int(job.params["frames"]), MAX_STUB_FRAMES)
        target = VIDEO_DIR / f"{job.id}.mp4"
        try:
            render_clip(
                target,
                height=int(job.params["height"]),
                width=int(job.params["width"]),
                frames=frames,
                seed=int(job.params.get("seed", 0) or 0),
            )
            job.video_path = target
        except Exception as exc:  # noqa: BLE001 - surface renderer failure to the client
            job.error = f"stub render failed: {exc}"
            job.rendered = True
            payload["stage"] = "failed"
            payload["error"] = job.error
            return payload
        job.rendered = True

    if job.rendered and job.video_path is not None:
        payload["video_url"] = f"/jobs/{job.id}/video"
    return payload


@app.get("/jobs/{job_id}/video")
def job_video(job_id: str) -> Response:
    job = _STORE.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="no such job")
    if job.video_path is None or not job.video_path.exists():
        raise HTTPException(status_code=409, detail="video is not ready")
    return FileResponse(job.video_path, media_type="video/mp4", filename=f"{job.id}.mp4")
