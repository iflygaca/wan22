# Wan 2.2 client + backend

An iOS app for Wan 2.2 image-to-video, the real backend (Wan 2.2 TI2V-5B + a custom LoRA on a
free-tier T4), and a stub backend for working on the app without a GPU.

Design: [docs/superpowers/specs/2026-12-06-wan22-5b-lora-space-design.md](docs/superpowers/specs/2026-12-06-wan22-5b-lora-space-design.md)

## Layout

| path | what it is |
|---|---|
| `ios/` | SwiftUI app. `project.yml` is the source of truth; `WanClient.xcodeproj` is generated. |
| `stub_server.py` | FastAPI server implementing the job API with procedurally rendered clips. |
| `tests/` | pytest suite for the stub. |
| `backend/` | Gradio UI + the same job API over diffusers. Needs a CUDA card (sm75+) to run for real; `WAN_STUB=1` runs everything but the model. |
| `CONTRACT.md` | The job API both servers implement and the app consumes. |

## Backend

```bash
cd backend
pip install -r requirements.txt          # on the GPU host; see setup.md for Kaggle/Colab cells
python app.py                            # Gradio UI + gradio.live link
uvicorn server:app --host 0.0.0.0 --port 8177   # job API for the iOS app, UI at /ui
```

| module | job |
|---|---|
| `runtime.py` | probe CUDA, refuse cards below sm75 (P100) with what to click, pick fp16/bf16 |
| `pipeline.py` | `WanImageToVideoPipeline`, int4 transformer + int8 T5, VAE tiling, model offload; or the stub |
| `loras.py` | list a repo's `.safetensors`, filter 14B-looking names, download, accept uploads |
| `generate.py` | snap geometry, attach LoRA, denoise, one OOM retry at a smaller rung, mp4, always detach |
| `app.py` / `server.py` | the two front ends; nothing else imports them |

Without a GPU, from the repo root:

```bash
.venv/bin/pip install -r backend/requirements-dev.txt
NO_PROXY= .venv/bin/python -m pytest backend/tests -q
cd backend && WAN_STUB=1 ../.venv/bin/python -m uvicorn server:app --port 8177
```

Stub mode imports neither torch nor diffusers. **The real model path has not been run on a GPU
yet** — `backend/setup.md` ends with the checklist to fill in after the first T4 session.

One deliberate difference from the design spec: the spec's example snaps 500×700 to 480×704,
which is floor for one side and round for the other. The backend floors both (→ 480×672), the
same rule the stub and the iOS `Geometry` type already use.

## Stub backend

```bash
/opt/homebrew/bin/python3.12 -m venv .venv
.venv/bin/pip install -r requirements-stub.txt
STUB_JOB_SECONDS=3 .venv/bin/python -m uvicorn stub_server:app --port 8177
```

Python 3.12, not 3.15: 3.15 has no prebuilt `pydantic-core` wheel, so pip falls back to a
source tarball that needs a Rust toolchain. `imageio-ffmpeg` bundles its own ffmpeg binary, so
the system does not need one.

Endpoints: `POST /jobs` (multipart `image` + `params`) → `202 {job_id}`, then poll
`GET /jobs/{id}`, then `GET /jobs/{id}/video`, and `GET /health`.

Tuning via env: `STUB_JOB_SECONDS` (how long a job pretends to take), `STUB_MAX_FRAMES`
(cap on rendered frames), `STUB_VIDEO_DIR`, `STUB_QUEUE_DEPTH`.

Note that `resolved.frames` in the status payload is the *snapped target*, while the delivered
clip is shorter when `STUB_MAX_FRAMES` caps it. The real backend will honour the target.

## iOS app

```bash
cd ios && xcodegen generate
xcodebuild -project WanClient.xcodeproj -scheme WanClient \
  -destination 'id=<simulator-udid>' -derivedDataPath ./dd build
```

In the simulator, open the **Server** tab and set `http://localhost:8177/`. A trailing slash
matters: paths are resolved relative to it. The app rewrites `localhost` to `127.0.0.1` before
connecting — uvicorn binds IPv4 only, and darwin resolves `localhost` to `::1` first, which dies
with `Connection refused`.

`params` in the `POST /jobs` body must be a plain multipart field, not a file part. With a
`filename=` on it, FastAPI binds it as an upload and answers 422.

## Verification on this Mac

This Xcode install has no `Simulator.app`, so there is no window to tap in. The device still
boots and renders, so verification runs through `xcodebuild test` plus
`xcrun simctl io <udid> screenshot`.

```bash
cd ios && xcodebuild test -project WanClient.xcodeproj -scheme WanClient \
  -destination 'id=<simulator-udid>' -derivedDataPath ./dd
```

`HTTPBackendIntegrationTests` skips when nothing is on port 8177; with the stub running it drives
the real `AppModel -> HTTPBackend -> poll -> download` path and checks the mp4 magic bytes.
Note that a *failing or skipped* Swift test can hang xcodebuild in CoreSymbolication while it
builds the failure's call stack — passing runs finish in about two minutes.

## Tests

```bash
NO_PROXY= .venv/bin/python -m pytest tests -q
```

`NO_PROXY=` is required. Stale proxy variables in the shell make httpx, and therefore
`fastapi.testclient`, fail to reach localhost.
