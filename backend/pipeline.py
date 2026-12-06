"""Build and memoize the pipeline singleton.

The real pipeline is `WanImageToVideoPipeline`, named explicitly: the
checkpoint's `model_index.json` says `WanPipeline`, whose `__call__` accepts
no `image` (re-checked against diffusers 0.43.0 by `check_pipeline_class`).
"""
from __future__ import annotations

import inspect
import json
import os
import shutil
import struct
import threading
from pathlib import Path
from typing import Any

import numpy as np

from runtime import GpuPlan

REPO = os.environ.get("WAN_REPO", "Wan-AI/Wan2.2-TI2V-5B-Diffusers")
DOWNLOAD_GB = 34.2

_lock = threading.Lock()
_pipe: Any = None


class PipelineError(RuntimeError):
    pass


def reset() -> None:
    global _pipe
    with _lock:
        _pipe = None


def get_pipe(plan: GpuPlan) -> Any:
    global _pipe
    with _lock:
        if _pipe is None:
            _pipe = StubPipe() if plan.stub else _build(plan)
        return _pipe


# --- real pipeline -----------------------------------------------------------


def check_pipeline_class() -> None:
    """Fail at load time, not at the first request, if diffusers moved the API."""
    from diffusers import WanImageToVideoPipeline

    params = inspect.signature(WanImageToVideoPipeline.__call__).parameters
    missing = [p for p in ("image", "prompt", "num_frames", "callback_on_step_end") if p not in params]
    if missing:
        import diffusers

        raise PipelineError(
            f"diffusers {diffusers.__version__}: WanImageToVideoPipeline.__call__ lacks {missing}; "
            "install the version pinned in backend/requirements.txt."
        )


def _require_disk() -> None:
    from huggingface_hub import constants, try_to_load_from_cache

    if isinstance(try_to_load_from_cache(REPO, "model_index.json"), str):
        return  # a previous session started the download; resuming needs less, never delete it
    cache = Path(constants.HF_HUB_CACHE)
    probe = cache
    while not probe.exists():
        probe = probe.parent
    free_gb = shutil.disk_usage(probe).free / 1024**3
    if free_gb < DOWNLOAD_GB:
        raise PipelineError(
            f"{REPO} needs about {DOWNLOAD_GB:.0f} GB but {cache} has {free_gb:.1f} GB free. "
            "Point HF_HOME at a larger disk (on Kaggle: /kaggle/working/hf)."
        )


def _build(plan: GpuPlan) -> Any:
    import torch
    from diffusers import BitsAndBytesConfig as DiffusersBnb
    from diffusers import WanImageToVideoPipeline
    from diffusers.quantizers import PipelineQuantizationConfig
    from transformers import BitsAndBytesConfig as TransformersBnb

    check_pipeline_class()
    _require_disk()
    dtype = getattr(torch, plan.dtype)
    quant = PipelineQuantizationConfig(
        quant_mapping={
            "transformer": DiffusersBnb(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype,
            ),
            "text_encoder": TransformersBnb(load_in_8bit=True),
        }
    )
    try:
        pipe = WanImageToVideoPipeline.from_pretrained(
            REPO, quantization_config=quant, torch_dtype=dtype
        )
    except OSError as exc:
        from huggingface_hub import constants

        free_gb = shutil.disk_usage(Path(constants.HF_HUB_CACHE).parent).free / 1024**3
        raise PipelineError(
            f"Loading {REPO} failed ({exc}). Cache: {constants.HF_HUB_CACHE}, {free_gb:.1f} GB free. "
            "The partial download was kept; re-run to resume."
        ) from exc
    pipe.vae.enable_tiling()
    # Whole-component offload; must be installed before anything is moved to cuda.
    pipe.enable_model_cpu_offload()
    return pipe


# --- stub pipeline -----------------------------------------------------------


def read_safetensors_header(path: Path) -> dict[str, Any]:
    """Parse just the JSON header; raises ValueError on anything malformed."""
    with open(path, "rb") as fh:
        raw = fh.read(8)
        if len(raw) != 8:
            raise ValueError(f"{path.name}: too short to be a safetensors file")
        (size,) = struct.unpack("<Q", raw)
        if size <= 0 or size > 100_000_000:
            raise ValueError(f"{path.name}: implausible safetensors header length {size}")
        blob = fh.read(size)
    if len(blob) != size:
        raise ValueError(f"{path.name}: truncated safetensors header")
    try:
        header = json.loads(blob)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path.name}: safetensors header is not JSON") from exc
    if not isinstance(header, dict):
        raise ValueError(f"{path.name}: safetensors header is not an object")
    return header


class _StubOutput:
    def __init__(self, frames: list[np.ndarray]):
        self.frames = [frames]


class StubPipe:
    """Stands in for the diffusers pipeline: same call surface, no torch.

    Frames are a moving gradient derived from the seed, tinted by the input
    image's mean colour and shifted by the LoRA strength, so that the seed,
    the image and the adapter each visibly change the output.
    """

    def __init__(self) -> None:
        self.adapters: dict[str, Path] = {}
        self.active: dict[str, float] = {}

    def load_lora_weights(self, path: str | os.PathLike[str], adapter_name: str = "default") -> None:
        p = Path(path)
        header = read_safetensors_header(p)
        if not any(k != "__metadata__" for k in header):
            raise ValueError(f"{p.name}: no tensors in file")
        self.adapters[adapter_name] = p

    def set_adapters(self, names: list[str], adapter_weights: list[float] | None = None) -> None:
        weights = adapter_weights or [1.0] * len(names)
        for name in names:
            if name not in self.adapters:
                raise ValueError(f"adapter {name!r} is not loaded")
        self.active = dict(zip(names, weights))

    def unload_lora_weights(self) -> None:
        self.adapters.clear()
        self.active.clear()

    def __call__(
        self,
        image: Any,
        prompt: str = "",
        negative_prompt: str = "",
        height: int = 480,
        width: int = 832,
        num_frames: int = 81,
        num_inference_steps: int = 30,
        guidance_scale: float = 5.0,
        generator: Any = None,
        output_type: str = "np",
        callback_on_step_end: Any = None,
        **_: Any,
    ) -> _StubOutput:
        seed = int(getattr(generator, "seed", generator) or 1)
        rng = np.random.default_rng(abs(seed))
        base = rng.uniform(0.15, 0.85, size=3)
        drift = rng.uniform(-0.35, 0.35, size=3)
        tint = np.asarray(image, dtype=np.float64).reshape(-1, 3).mean(axis=0) / 255.0
        lora = sum(self.active.values())

        for step in range(int(num_inference_steps)):
            if callback_on_step_end is not None:
                callback_on_step_end(self, step, None, {})

        ys, xs = np.mgrid[0:height, 0:width].astype(np.float64)
        ys /= max(height - 1, 1)
        xs /= max(width - 1, 1)
        frames: list[np.ndarray] = []
        for i in range(int(num_frames)):
            t = i / max(num_frames - 1, 1)
            phase = 2 * np.pi * (xs * (0.5 + 0.25 * lora) + ys * 0.5 + t)
            frame = np.stack(
                [
                    np.clip(0.6 * base[c] + 0.4 * tint[c] + drift[c] * np.sin(phase + c), 0, 1)
                    for c in range(3)
                ],
                axis=-1,
            )
            frames.append(frame.astype(np.float32))
        return _StubOutput(frames)
