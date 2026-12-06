"""Probe the GPU and publish the memory plan before anything is downloaded.

`require_gpu()` is the only entry point. It fails with a message that says
what to click, because the alternative is a native bitsandbytes crash after a
34 GB download.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

MIN_CAPABILITY = (7, 5)  # bitsandbytes int4/int8 matmul floor (Turing / T4)
BF16_CAPABILITY = (8, 0)  # bf16 needs Ampere or newer


class GpuError(RuntimeError):
    """The session cannot run this app; the message says how to fix it."""


@dataclass(frozen=True)
class GpuPlan:
    stub: bool
    device: str
    name: str
    capability: tuple[int, int]
    vram_gb: float
    dtype: str  # "float16" | "bfloat16", resolved to a torch dtype in pipeline.py
    notes: tuple[str, ...] = ()


def stub_enabled() -> bool:
    return os.environ.get("WAN_STUB", "") == "1"


def plan_for(name: str, capability: tuple[int, int], vram_gb: float) -> GpuPlan:
    """Pure decision logic, so every card can be tested without owning it."""
    cap = (int(capability[0]), int(capability[1]))
    if cap < MIN_CAPABILITY:
        hint = ""
        if "P100" in name.upper():
            hint = " On Kaggle switch the accelerator to T4."
        raise GpuError(
            f"bitsandbytes needs sm{MIN_CAPABILITY[0]}{MIN_CAPABILITY[1]}+; "
            f"this is sm{cap[0]}{cap[1]} ({name}).{hint}"
        )
    notes: list[str] = []
    dtype = "bfloat16" if cap >= BF16_CAPABILITY else "float16"
    if dtype == "float16":
        notes.append(f"{name} is sm{cap[0]}{cap[1]}: no bf16, computing in fp16.")
    if vram_gb < 14.5:
        notes.append(
            f"{name} reports {vram_gb:.1f} GB; the memory plan was sized for 16 GB, expect OOM retries."
        )
    return GpuPlan(
        stub=False,
        device="cuda",
        name=name,
        capability=cap,
        vram_gb=round(vram_gb, 2),
        dtype=dtype,
        notes=tuple(notes),
    )


def require_gpu() -> GpuPlan:
    if stub_enabled():
        return GpuPlan(
            stub=True,
            device="cpu",
            name="stub",
            capability=(0, 0),
            vram_gb=0.0,
            dtype="float32",
            notes=("WAN_STUB=1: procedural frames, no model is loaded.",),
        )
    try:
        import torch
    except ImportError as exc:
        raise GpuError(
            "torch is not installed. Install backend/requirements.txt on a CUDA host, "
            "or set WAN_STUB=1 to run the UI without a model."
        ) from exc
    if not torch.cuda.is_available():
        raise GpuError(
            "No CUDA device is visible. On Kaggle/Colab enable the T4 accelerator and restart "
            "the session, or set WAN_STUB=1 to run the UI without a model."
        )
    props = torch.cuda.get_device_properties(0)
    return plan_for(
        name=props.name,
        capability=torch.cuda.get_device_capability(0),
        vram_gb=props.total_memory / 1024**3,
    )
