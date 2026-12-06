"""The polling job API from CONTRACT.md, backed by the real pipeline.

Same wire contract as ../stub_server.py, so the iOS client switches from the
stub to this by changing the base URL in Settings. The Gradio UI is mounted
at /ui on the same port.

    uvicorn server:app --host 0.0.0.0 --port 8177        (from backend/)
"""
from __future__ import annotations

import hmac
import io
import json
import os
import queue
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError

import generate as gen
import loras
import runtime

MAX_QUEUE = int(os.environ.get("WAN_MAX_QUEUE", "8"))
MAX_IMAGE_BYTES = 25 * 1024 * 1024
KEEP_FINISHED = 50


@dataclass
class Job:
    id: str
    image: Image.Image | None
    params: dict[str, Any]
    stage: str = "queued"
    progress: float = 0.0
    error: str | None = None
    video_path: Path | None = None
    notes: list[str] | None = None


_jobs: dict[str, Job] = {}
_order: list[str] = []
_pending: "queue.Queue[str]" = queue.Queue()
_lock = threading.Lock()
_worker: threading.Thread | None = None


def reset_store() -> None:
    with _lock:
        _jobs.clear()
        _order.clear()
    while not _pending.empty():
        _pending.get_nowait()


def _run(job: Job) -> None:
    p = job.params

    def on_progress(done: int, total: int) -> None:
        job.progress = min(done / max(total, 1), 0.99)

    lora = loras.LoraRef(repo=str(p.get("lora_repo") or ""), file=str(p.get("lora_file") or ""))
    try:
        assert job.image is not None
        result = gen.generate(
            image=job.image,
            prompt=str(p.get("prompt") or ""),
            negative_prompt=str(p.get("negative_prompt") or ""),
            height=int(p["height"]),
            width=int(p["width"]),
            frames=int(p["frames"]),
            steps=int(p.get("steps") or 30),
            guidance_scale=float(p.get("guidance_scale") or 5.0),
            seed=int(p.get("seed") or 0),
            lora=None if lora.empty else lora,
            lora_strength=float(p.get("lora_strength", 1.0)),
            progress=on_progress,
        )
    except Exception as exc:  # noqa: BLE001 - every failure must reach the client as a message
        job.error = str(exc) or type(exc).__name__
        job.stage = "failed"
        if not isinstance(exc, (gen.GenerationError, loras.LoraError, runtime.GpuError)):
            import traceback

            traceback.print_exc()
    else:
        job.params = {**p, "height": result.height, "width": result.width,
                      "frames": result.frames, "seed": result.seed}
        job.notes = result.notes
        job.video_path = result.path
        job.progress = 1.0
        job.stage = "succeeded"
    finally:
        job.image = None


def _work() -> None:
    while True:
        job_id = _pending.get()
        job = _jobs.get(job_id)
        if job is None:
            continue
        job.stage = "generating"
        _run(job)
        _evict()


def _evict() -> None:
    with _lock:
        finished = [i for i in _order if _jobs[i].stage in {"succeeded", "failed"}]
        for old in finished[:-KEEP_FINISHED]:
            job = _jobs.pop(old)
            _order.remove(old)
            if job.video_path is not None:
                job.video_path.unlink(missing_ok=True)


def _ensure_worker() -> None:
    global _worker
    with _lock:
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(target=_work, name="wan-worker", daemon=True)
            _worker.start()


def _auth(authorization: str = Header("")) -> None:
    expected = os.environ.get("WAN_API_TOKEN", "")
    if expected and not hmac.compare_digest(authorization, f"Bearer {expected}"):
        raise HTTPException(status_code=401, detail="missing or wrong bearer token")


app = FastAPI(title="Wan 2.2 5B backend", version="1")


@app.get("/health")
def health() -> dict[str, Any]:
    try:
        plan = runtime.require_gpu()
    except runtime.GpuError as exc:
        return {"ok": False, "backend": "wan22-5b", "error": str(exc)}
    return {
        "ok": True,
        "backend": "wan22-5b-stub-pipeline" if plan.stub else "wan22-5b",
        "gpu": plan.name,
        "queued": _pending.qsize(),
    }


@app.post("/jobs", status_code=202, dependencies=[Depends(_auth)])
async def create_job(image: UploadFile | None = File(None), params: str = Form("")) -> dict[str, str]:
    if image is None:
        raise HTTPException(status_code=400, detail="an image file is required")
    blob = await image.read()
    if not blob:
        raise HTTPException(status_code=400, detail="uploaded image was empty")
    if len(blob) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="image is larger than 25 MB")
    try:
        picture = Image.open(io.BytesIO(blob))
        picture.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail=f"image could not be decoded: {exc}") from exc

    try:
        parsed = json.loads(params) if params.strip() else {}
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"params is not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise HTTPException(status_code=400, detail="params must be a JSON object")
    try:
        parsed = {
            **parsed,
            "height": gen.snap_dim(parsed.get("height", 480)),
            "width": gen.snap_dim(parsed.get("width", 832)),
            "frames": gen.snap_frames(parsed.get("frames", 81)),
            "steps": int(parsed.get("steps", 30)),
            "guidance_scale": float(parsed.get("guidance_scale", 5.0)),
            "lora_strength": float(parsed.get("lora_strength", 1.0)),
            "seed": int(parsed.get("seed", 0) or 0),
            "image_bytes": len(blob),
        }
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"params has a non-numeric value: {exc}") from exc

    if _pending.qsize() >= MAX_QUEUE:
        raise HTTPException(status_code=429, detail="the queue is full, try again shortly")
    job = Job(id=uuid.uuid4().hex[:12], image=picture, params=parsed)
    with _lock:
        _jobs[job.id] = job
        _order.append(job.id)
    _pending.put(job.id)
    _ensure_worker()
    return {"job_id": job.id}


@app.get("/jobs/{job_id}", dependencies=[Depends(_auth)])
def job_status(job_id: str) -> dict[str, Any]:
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="no such job")
    position = None
    if job.stage == "queued":
        with _lock:
            position = sum(1 for i in _order[: _order.index(job.id)] if _jobs[i].stage == "queued")
    return {
        "job_id": job.id,
        "stage": job.stage,
        "position": position,
        "eta_seconds": None,
        "progress": job.progress if job.stage != "failed" else None,
        "video_url": f"/jobs/{job.id}/video" if job.stage == "succeeded" else None,
        "error": job.error,
        "resolved": job.params,
        "notes": job.notes or [],
    }


@app.get("/jobs/{job_id}/video", dependencies=[Depends(_auth)])
def job_video(job_id: str) -> Response:
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="no such job")
    if job.video_path is None or not job.video_path.exists():
        raise HTTPException(status_code=409, detail="video is not ready")
    return FileResponse(job.video_path, media_type="video/mp4", filename=f"{job.id}.mp4")


@app.get("/loras", dependencies=[Depends(_auth)])
def lora_files(repo: str, refresh: bool = False) -> dict[str, Any]:
    try:
        return {"repo": repo.strip(), "files": loras.list_files(repo, refresh=refresh)}
    except loras.LoraError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


if os.environ.get("WAN_MOUNT_UI", "1") == "1":
    import gradio as gr

    import app as ui

    app = gr.mount_gradio_app(app, ui.build_demo().queue(max_size=8), path="/ui")
