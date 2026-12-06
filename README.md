# Wan 2.2 client + stub backend

An iOS app for Wan 2.2 image-to-video, plus the stub backend it talks to while the
real GPU host is undecided.

Design: [docs/superpowers/specs/2026-12-06-wan22-5b-lora-space-design.md](docs/superpowers/specs/2026-12-06-wan22-5b-lora-space-design.md)

## Layout

| path | what it is |
|---|---|
| `ios/` | SwiftUI app. `project.yml` is the source of truth; `WanClient.xcodeproj` is generated. |
| `stub_server.py` | FastAPI server implementing the job API with procedurally rendered clips. |
| `tests/` | pytest suite for the stub. |
| `backend/` | not built yet — the Gradio + diffusers app that needs a CUDA card. |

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
matters: paths are resolved relative to it.

## Tests

```bash
NO_PROXY= .venv/bin/python -m pytest tests -q
```

`NO_PROXY=` is required. Stale proxy variables in the shell make httpx, and therefore
`fastapi.testclient`, fail to reach localhost.
