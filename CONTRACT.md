# Job API contract

Implemented by `stub_server.py` (procedural clips) and `backend/server.py` (real pipeline).
Consumed by `ios/Sources/Backend/HTTPBackend.swift`. All paths are relative to the base URL the
user sets in the app, which must end in `/`.

Auth: when the server has `WAN_API_TOKEN` set, every `/jobs*` and `/loras` request needs
`Authorization: Bearer <token>`. `/health` is always open. The stub ignores the header.

## `GET health` → 200

```json
{ "ok": true, "backend": "stub" }
```

`backend` is `stub`, `wan22-5b`, or `wan22-5b-stub-pipeline` (real server with `WAN_STUB=1`).
The real server answers `"ok": false` plus `"error"` when the GPU cannot run the model.

## `POST jobs` → 202

`multipart/form-data` with two parts:

- `image` — a file part (JPEG/PNG), at most 25 MB.
- `params` — a **plain field, no `filename=`**, holding a JSON object. With a filename FastAPI
  binds it as an upload and answers 422.

| key | type | default | notes |
|---|---|---|---|
| `prompt`, `negative_prompt` | string | `""` | |
| `height`, `width` | int | 480, 832 | floored to a multiple of 32, minimum 32 |
| `frames` | int | 81 | clamped to 5…121, floored to 4k+1; output is 24 fps |
| `steps` | int | 30 | |
| `guidance_scale` | number | 5.0 | |
| `seed` | int | 0 | 0 = server picks; the chosen seed is in `resolved.seed` once finished |
| `lora_repo`, `lora_file` | string | `""` | both or neither; `.safetensors` only |
| `lora_strength` | number | 1.0 | 0…2 |

Unknown keys are ignored. Response: `{ "job_id": "<12 hex chars>" }`.

Errors: `400` (missing/empty/undecodable image, params not a JSON object, non-numeric value),
`401`, `413`, `422` (params sent as a file part), `429` (queue full). Body is `{ "detail": "…" }`.

## `GET jobs/{id}` → 200

```json
{
  "job_id": "f1f63d8c2e28",
  "stage": "queued | generating | succeeded | failed",
  "position": 0,
  "eta_seconds": null,
  "progress": 0.4,
  "video_url": "/jobs/f1f63d8c2e28/video",
  "error": null,
  "resolved": { "height": 480, "width": 832, "frames": 81, "seed": 123 },
  "notes": []
}
```

- `position` — jobs ahead in the queue; only while `queued`, else `null`.
- `progress` — 0…1, denoising steps completed; `1.0` only when `succeeded`.
- `video_url` — non-null only when `succeeded`.
- `error` — a message meant to be shown to the user; non-null only when `failed`.
- `resolved` — the parameters actually used. After an out-of-memory retry these are the
  *reduced* values, and `notes` says what was reduced. (`notes` is real-server only.)
- `404` for an unknown id. The real server forgets all but the 50 most recent finished jobs,
  and everything on restart.

Poll every ~2 s until `stage` is `succeeded` or `failed`.

## `GET jobs/{id}/video` → 200 `video/mp4`

`409` until the job has succeeded, `404` for an unknown id.

## `GET loras?repo=<owner/name>[&refresh=true]` → 200 (real server only)

```json
{ "repo": "owner/name", "files": ["a.safetensors"] }
```

Files in the repo whose names do not look like 14B/VACE/S2V adapters. `404` with a readable
`detail` when the repo is missing, private or gated. The iOS app does not call this yet; it
takes the file name as free text.
