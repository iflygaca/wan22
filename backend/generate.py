"""Geometry snapping, LoRA attach/detach, denoise, mp4.

Must not import `app` or `server`; they import this.
"""
from __future__ import annotations

import os
import secrets
import time
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageOps

import loras
import pipeline
import runtime

DIM_MULTIPLE = 32  # 16x VAE * transformer patch 2
FRAME_MULTIPLE = 4  # 4x temporal VAE: (frames - 1) % 4 == 0
MIN_FRAMES = 5
MAX_FRAMES = 121
MAX_DIM = 1280
FPS = 24
ADAPTER = "user"

OUTPUT_DIR = Path(os.environ.get("WAN_OUTPUT_DIR", Path.home() / ".cache" / "wan22" / "outputs"))

ProgressFn = Callable[[int, int], None]


class GenerationError(RuntimeError):
    pass


@dataclass(frozen=True)
class Snapped:
    height: int
    width: int
    frames: int
    seed: int


@dataclass
class Result:
    path: Path
    fps: int
    frames: int
    height: int
    width: int
    wall_seconds: float
    peak_vram_gb: float | None
    seed: int
    notes: list[str] = field(default_factory=list)


def snap_dim(value: int) -> int:
    return min(MAX_DIM, max(DIM_MULTIPLE, (int(value) // DIM_MULTIPLE) * DIM_MULTIPLE))


def snap_frames(value: int) -> int:
    clamped = min(max(int(value), MIN_FRAMES), MAX_FRAMES)
    return max(MIN_FRAMES, ((clamped - 1) // FRAME_MULTIPLE) * FRAME_MULTIPLE + 1)


def snapped_params(height: int, width: int, frames: int, seed: int = 0) -> Snapped:
    """Seed 0 (or negative) means 'pick one'; the chosen value is reported back."""
    seed = int(seed)
    if seed <= 0:
        seed = secrets.randbelow(2**31 - 1) + 1
    return Snapped(snap_dim(height), snap_dim(width), snap_frames(frames), seed)


def next_rung(s: Snapped) -> tuple[Snapped, str] | None:
    """The next smaller setting after an OOM. Every rung is itself /32 and 4k+1."""
    if s.frames > 81:
        return replace(s, frames=81), f"frames {s.frames} -> 81"
    if s.width >= s.height and s.width > 640:
        return replace(s, width=640), f"width {s.width} -> 640"
    if s.height > s.width and s.height > 640:
        return replace(s, height=640), f"height {s.height} -> 640"
    return None


def _is_oom(exc: BaseException) -> bool:
    # Matched by name so stub mode never has to import torch.
    return type(exc).__name__ == "OutOfMemoryError" or "CUDA out of memory" in str(exc)


def _fit(image: Image.Image, height: int, width: int) -> Image.Image:
    # Resize + centre-crop; stretching would distort the subject.
    return ImageOps.fit(
        ImageOps.exif_transpose(image).convert("RGB"), (width, height), Image.Resampling.LANCZOS
    )


def _to_uint8(frames: Any) -> np.ndarray:
    arr = np.asarray(frames)
    if arr.ndim == 5:  # (batch, frames, h, w, c)
        arr = arr[0]
    if arr.ndim != 4 or arr.shape[0] == 0:
        raise GenerationError(f"The pipeline returned no video (shape {arr.shape}).")
    if arr.dtype != np.uint8:
        if not np.isfinite(arr).all():
            raise GenerationError("The pipeline returned NaN frames; nothing was saved.")
        arr = (np.clip(arr, 0.0, 1.0) * 255).round().astype(np.uint8)
    if int(arr.max()) == int(arr.min()):
        raise GenerationError("The pipeline returned a blank video; nothing was saved.")
    return arr


def _write_mp4(frames: np.ndarray, path: Path) -> None:
    import imageio.v2 as imageio

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(path, fps=FPS, codec="libx264", quality=8, macro_block_size=16)
    try:
        for frame in frames:
            writer.append_data(frame)
    finally:
        writer.close()


class _Seed:
    """What the stub receives instead of a torch.Generator."""

    def __init__(self, seed: int):
        self.seed = seed


def _cuda_cleanup() -> None:
    import gc

    import torch

    gc.collect()
    torch.cuda.empty_cache()


def _denoise(
    pipe: Any,
    plan: runtime.GpuPlan,
    image: Image.Image,
    s: Snapped,
    prompt: str,
    negative_prompt: str,
    steps: int,
    guidance_scale: float,
    progress: ProgressFn | None,
) -> np.ndarray:
    if plan.stub:
        generator: Any = _Seed(s.seed)
    else:
        import torch

        generator = torch.Generator(device="cpu").manual_seed(s.seed)

    def on_step(_pipe: Any, step: int, _timestep: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
        if progress is not None:
            progress(step + 1, steps)
        return kwargs

    out = pipe(
        image=_fit(image, s.height, s.width),
        prompt=prompt,
        negative_prompt=negative_prompt or None,
        height=s.height,
        width=s.width,
        num_frames=s.frames,
        num_inference_steps=steps,
        guidance_scale=guidance_scale,
        generator=generator,
        output_type="np",
        callback_on_step_end=on_step,
    )
    return _to_uint8(out.frames)


def generate(
    image: Image.Image,
    prompt: str,
    negative_prompt: str = "",
    height: int = 480,
    width: int = 832,
    frames: int = 81,
    steps: int = 30,
    guidance_scale: float = 5.0,
    seed: int = 0,
    lora: loras.LoraRef | None = None,
    lora_strength: float = 1.0,
    out_dir: Path | None = None,
    progress: ProgressFn | None = None,
) -> Result:
    if image is None:
        raise GenerationError("An input image is required.")
    steps = min(max(int(steps), 1), 100)
    plan = runtime.require_gpu()
    s = snapped_params(height, width, frames, seed)
    notes = list(plan.notes)
    if (s.height, s.width, s.frames) != (int(height), int(width), int(frames)):
        notes.append(f"Snapped to {s.width}x{s.height}, {s.frames} frames (multiples of 32, 4k+1).")

    lora_path = None if lora is None or lora.empty else loras.resolve(lora)
    pipe = pipeline.get_pipe(plan)

    if not plan.stub:
        import torch

        torch.cuda.reset_peak_memory_stats()

    started = time.monotonic()
    try:
        if lora_path is not None:
            try:
                pipe.load_lora_weights(str(lora_path), adapter_name=ADAPTER)
                pipe.set_adapters([ADAPTER], adapter_weights=[float(lora_strength)])
            except Exception as exc:  # noqa: BLE001 - diffusers raises several types here
                raise GenerationError(
                    f"LoRA '{lora_path.name}' could not be applied: {exc} "
                    "- this LoRA may target Wan 2.2 14B, not 5B."
                ) from exc
        oom = False
        try:
            video = _denoise(pipe, plan, image, s, prompt, negative_prompt, steps, guidance_scale, progress)
        except Exception as exc:  # noqa: BLE001 - re-raised unless it is an OOM
            if not _is_oom(exc):
                raise
            oom = True
        if oom:
            # Retried outside the except block so the failed run's traceback (and the
            # tensors its frames hold) is released before memory is needed again.
            if not plan.stub:
                _cuda_cleanup()
            rung = next_rung(s)
            if rung is None:
                raise GenerationError(
                    f"Out of GPU memory at {s.width}x{s.height}, {s.frames} frames, "
                    f"and there is no smaller setting to retry.{_peak_text(plan)}"
                )
            s, what = rung
            notes.append(f"Reduced after out-of-memory: {what}.")
            try:
                video = _denoise(
                    pipe, plan, image, s, prompt, negative_prompt, steps, guidance_scale, progress
                )
            except Exception as exc:  # noqa: BLE001
                if not _is_oom(exc):
                    raise
                raise GenerationError(
                    f"Out of GPU memory again after reducing ({what}).{_peak_text(plan)} "
                    "Lower the resolution or frame count."
                ) from exc
    finally:
        # Unconditional: a broken adapter must not poison the next request.
        if lora_path is not None:
            pipe.unload_lora_weights()

    path = (out_dir or OUTPUT_DIR) / f"{uuid.uuid4().hex[:12]}.mp4"
    _write_mp4(video, path)
    return Result(
        path=path,
        fps=FPS,
        frames=int(video.shape[0]),
        height=int(video.shape[1]),
        width=int(video.shape[2]),
        wall_seconds=round(time.monotonic() - started, 2),
        peak_vram_gb=_peak(plan),
        seed=s.seed,
        notes=notes,
    )


def _peak(plan: runtime.GpuPlan) -> float | None:
    if plan.stub:
        return None
    import torch

    return round(torch.cuda.max_memory_allocated() / 1024**3, 2)


def _peak_text(plan: runtime.GpuPlan) -> str:
    peak = _peak(plan)
    return "" if peak is None else f" Peak allocation was {peak} GB of {plan.vram_gb} GB."
