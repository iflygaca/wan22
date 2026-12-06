"""Gradio UI. The only place UI state lives; imports everything, imported by nothing
except server.py (which mounts it)."""
from __future__ import annotations

import os

import gradio as gr

import generate as gen
import loras
import runtime

LORA_HINT = (
    "Files are filtered by **name** to hide adapters that look like Wan 2.2 14B / VACE / S2V. "
    "It is a heuristic: a file that passes can still fail to load on the 5B."
)


def _refresh(repo: str):
    try:
        files = loras.list_files(repo, refresh=True)
    except loras.LoraError as exc:
        raise gr.Error(str(exc)) from exc
    if not repo.strip():
        return gr.update(choices=[], value=None), "Type a repo id, e.g. `user/my-wan22-5b-loras`."
    hidden = len(loras.list_files(repo, include_incompatible=True)) - len(files)
    msg = f"{len(files)} compatible-looking file(s) in `{repo.strip()}`"
    if hidden:
        msg += f", {hidden} hidden by the name filter"
    return gr.update(choices=files, value=files[0] if files else None), msg + "."


def _run(
    image, prompt, negative, repo, file, upload, strength, width, height, frames, steps, guidance, seed,
    progress=gr.Progress(),
):
    if image is None:
        raise gr.Error("Upload a start image first.")
    if upload:
        ref = loras.LoraRef(upload=str(upload))
    elif (repo or "").strip() and file:
        ref = loras.LoraRef(repo=repo, file=file)
    else:
        ref = None
    try:
        result = gen.generate(
            image=image,
            prompt=prompt or "",
            negative_prompt=negative or "",
            height=int(height),
            width=int(width),
            frames=int(frames),
            steps=int(steps),
            guidance_scale=float(guidance),
            seed=int(seed or 0),
            lora=ref,
            lora_strength=float(strength),
            progress=lambda done, total: progress((done, total), desc="Denoising"),
        )
    except (gen.GenerationError, loras.LoraError, runtime.GpuError) as exc:
        raise gr.Error(str(exc)) from exc
    lines = [
        f"**{result.width}x{result.height}**, {result.frames} frames @ {result.fps} fps, "
        f"seed `{result.seed}`, {result.wall_seconds:.1f} s"
        + (f", peak VRAM {result.peak_vram_gb} GB" if result.peak_vram_gb is not None else "")
    ]
    lines += [f"- {note}" for note in result.notes]
    return str(result.path), "\n".join(lines)


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Wan 2.2 5B + custom LoRA") as demo:
        gr.Markdown("# Wan 2.2 TI2V-5B — image to video with a custom LoRA")
        if runtime.stub_enabled():
            gr.Markdown("> **Stub mode** (`WAN_STUB=1`): clips are procedural, no model is loaded.")
        with gr.Row():
            with gr.Column():
                image = gr.Image(label="Start image", type="pil")
                prompt = gr.Textbox(label="Prompt", lines=3)
                negative = gr.Textbox(label="Negative prompt", lines=2)
                with gr.Tabs():
                    with gr.Tab("LoRA from a Hugging Face repo"):
                        with gr.Row():
                            repo = gr.Textbox(label="Repo id", placeholder="owner/name", scale=4)
                            refresh = gr.Button("List files", scale=1)
                        file = gr.Dropdown(label="LoRA file", choices=[], allow_custom_value=True)
                        lora_status = gr.Markdown(LORA_HINT)
                    with gr.Tab("Upload a LoRA"):
                        upload = gr.File(label=".safetensors", file_types=[".safetensors"], type="filepath")
                        gr.Markdown("An uploaded file takes precedence over the repo selection.")
                strength = gr.Slider(0.0, 2.0, value=1.0, step=0.05, label="LoRA strength")
                with gr.Accordion("Settings", open=False):
                    with gr.Row():
                        width = gr.Slider(256, gen.MAX_DIM, value=832, step=gen.DIM_MULTIPLE, label="Width")
                        height = gr.Slider(256, gen.MAX_DIM, value=480, step=gen.DIM_MULTIPLE, label="Height")
                    frames = gr.Slider(
                        gen.MIN_FRAMES, gen.MAX_FRAMES, value=81, step=gen.FRAME_MULTIPLE,
                        label=f"Frames ({gen.FPS} fps)",
                    )
                    steps = gr.Slider(4, 50, value=30, step=1, label="Steps")
                    guidance = gr.Slider(1.0, 10.0, value=5.0, step=0.1, label="Guidance scale")
                    seed = gr.Number(value=0, precision=0, label="Seed (0 = random)")
                go = gr.Button("Generate", variant="primary")
            with gr.Column():
                video = gr.Video(label="Result")
                info = gr.Markdown()

        refresh.click(_refresh, inputs=[repo], outputs=[file, lora_status])
        repo.submit(_refresh, inputs=[repo], outputs=[file, lora_status])
        go.click(
            _run,
            inputs=[image, prompt, negative, repo, file, upload, strength,
                    width, height, frames, steps, guidance, seed],
            outputs=[video, info],
            concurrency_limit=1,
            api_name="generate",
        )
    return demo


if __name__ == "__main__":
    plan = runtime.require_gpu()  # wrong card fails here, before any download
    print(f"GPU plan: {plan}")
    build_demo().queue(max_size=8).launch(
        share=os.environ.get("WAN_SHARE", "1") == "1",
        server_name=os.environ.get("WAN_HOST", "0.0.0.0"),
        server_port=int(os.environ.get("WAN_PORT", "7860")),
    )
