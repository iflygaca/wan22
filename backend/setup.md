# Running on a free-tier T4

Nothing here has been run on a GPU yet. The stub-mode tests prove the UI, validation, LoRA
plumbing, job API and mp4 export; the three things only a T4 can prove are listed at the bottom
and should be recorded there after the first real session.

## Kaggle (preferred: 60 GB disk, ~30 GPU-hours/week)

Notebook settings: **Accelerator = GPU T4 x2**, **Internet = On**. A P100 session cannot run this
(bitsandbytes needs sm75+); the app says so and stops before downloading anything.

```python
# cell 1 — code + dependencies
!git clone https://github.com/iflygaca/wan22.git /kaggle/working/wan22
%cd /kaggle/working/wan22/backend
!pip install -q -r requirements.txt
```

```python
# cell 2 — keep the 34 GB model cache on the persistent disk, use one card
import os
os.environ["HF_HOME"] = "/kaggle/working/hf"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"   # bnb + model offload assume a single device
# os.environ["HF_TOKEN"] = "hf_..."        # only for gated/private LoRA repos
```

```python
# cell 3a — Gradio UI with a public gradio.live link (dies with the session)
!python app.py
```

```python
# cell 3b — or: job API for the iOS app, UI at /ui on the same port
os.environ["WAN_API_TOKEN"] = "choose-a-secret"   # the app's Settings > Token
!uvicorn server:app --host 0.0.0.0 --port 8177
```

For 3b the phone needs a public URL to port 8177; Kaggle does not provide one. Run a tunnel in
another cell (for example `cloudflared tunnel --url http://localhost:8177`) and paste the URL it
prints, **with a trailing slash**, into the app's Server tab.

## Colab (fallback: smaller disk)

Runtime > Change runtime type > **T4 GPU**. Same cells, with `/content` in place of
`/kaggle/working`. Check `!df -h /content` first: the model needs ~34 GB free.

## Environment variables

| variable | default | meaning |
|---|---|---|
| `WAN_STUB` | unset | `1` = procedural clips, no model, no torch needed |
| `HF_HOME` | `~/.cache/huggingface` | where the 34 GB download goes |
| `HF_TOKEN` | unset | for gated/private LoRA repos |
| `WAN_SHARE` | `1` | `app.py`: open a gradio.live tunnel |
| `WAN_PORT` | `7860` | `app.py` port |
| `WAN_API_TOKEN` | unset | `server.py`: require `Authorization: Bearer <token>` on `/jobs` and `/loras` |
| `WAN_MAX_QUEUE` | `8` | `server.py`: waiting jobs before `429` |
| `WAN_OUTPUT_DIR` | `~/.cache/wan22/outputs` | where mp4s are written |
| `WAN_MOUNT_UI` | `1` | `server.py`: mount the Gradio UI at `/ui` |

## To record after the first real T4 run

- [ ] peak VRAM reported under the video for 832x480, 81 frames, 30 steps (plan: under 16 GB)
- [ ] wall time for that clip (if it is over ~10 minutes, see "Open risks" in the design spec)
- [ ] a 5B LoRA visibly changes the output, and strength 0.5 vs 1.5 differ
- [ ] if bnb int4 + model offload misbehaves on Wan: switch the transformer to int8 in
      `pipeline._build` (design spec, open risk 2)
