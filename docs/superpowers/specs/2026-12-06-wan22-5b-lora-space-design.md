# Wan 2.2 5B + Custom LoRA — Gradio app on a free-tier GPU

Status: approved design, awaiting spec review
Date: 2026-12-06
Reference: https://huggingface.co/spaces/traderharikrishna/Wan_2.2_I2V_14B_Custom_Lora

## Goal

An image-to-video Gradio app for Wan 2.2 that applies a custom LoRA chosen from any
Hugging Face repo, runnable on a free-tier GPU with no hardware owned by the user.

## Non-goals

Not a clone of the reference. Explicitly dropped, each for a stated reason:

| Reference feature | Why dropped |
|---|---|
| AOTI-compiled transformer blocks (`aoti.py`) | Needs `spaces.zero.torch.aoti` (HF ZeroGPU only) and precompiled `package.pt2` for sm120. Useless on a T4 (sm75). |
| `torchao` Float8 activation+weight quant | Float8 needs sm89+. T4 is sm75. |
| RIFE frame interpolation | Extra 2GB+ of weights and a second model load to buy fps we cannot afford on 16GB anyway. |
| 8 speed / Lightning-distill presets | Those LoRAs target the 14B I2V pair; the 5B has no equivalent published in that repo set. |
| Hardcoded ~40-pair NSFW LoRA catalog | It is someone else's curated adult list. Replaced by a scanner over a repo the operator names. |
| Settings profiles, ZeroGPU cost estimator | ZeroGPU-specific or pure UI sugar. |
| 14B dual-transformer base | ~54GB at bf16. Cannot load on any free tier. |

## Constraints established during brainstorming

- Dev machine is a MacBook Air M2, 8GB unified memory, no CUDA, torch not installed.
  Nothing in this project can be *inference-tested* locally.
- No reachable GPU of the user's own; the only SSH host is a placeholder address that times out.
- Target hardware is a free-tier **NVIDIA T4 (16GB, sm75)**, reached via Kaggle or Colab.

## Verified model facts

All from the HF API and repo configs on 2026-12-06, not from memory.

`Wan-AI/Wan2.2-TI2V-5B-Diffusers` (~222k downloads):

| component | class | on-disk size |
|---|---|---|
| transformer | `WanTransformer3DModel` | **20.0 GB, fp32** (5 shards) |
| text encoder | `UMT5EncoderModel` | 11.36 GB bf16 (3 shards) |
| vae | `AutoencoderKLWan` | 2.82 GB |
| scheduler | `UniPCMultistepScheduler`, `flow_shift=5.0`, `use_flow_sigmas=true` | — |

≈ **34.2 GB of downloads**, so the HF cache directory must have that much free space.

Transformer config: `patch_size=[1,2,2]`, `num_attention_heads=24`, `attention_head_dim=128`,
`in_channels=out_channels=48`, `num_layers=30`, `text_dim=4096`, `image_dim=null`.
VAE config: `z_dim=48`, `patch_size=2`, `temperal_downsample=[False, True, True]`.

Derived geometry, which the app must enforce:

- VAE compresses **16× spatially and 4× temporally**. Combined with the transformer's
  spatial patch of 2, output `height` and `width` must each be a **multiple of 32**.
  (The reference's `MULTIPLE_OF = 16` is the 14B's 8×-VAE rule; copying it would be wrong here.)
- Frame count must satisfy `(num_frames - 1) % 4 == 0` → 81, 121, 161…
- `480×832` and `832×480` are valid; 480/32=15, 832/32=26.
- Token count at 480×832×81f = `((81-1)/4+1) × (30/2) × (52/2)` = 21×15×26 = **8190 tokens**.
- The repo runs at **24 fps** (5B), not the reference's fixed 16 fps.

### The pipeline-class trap

`model_index.json` declares `_class_name: "WanPipeline"` and `expand_timesteps: true`.

But `WanPipeline.__call__` in diffusers `main` **accepts no `image` argument** — verified by
reading `src/diffusers/pipelines/wan/pipeline_wan.py`. Trusting `_class_name` would produce
`TypeError: __call__() got an unexpected keyword argument 'image'` at the first real run.

Resolution: load `WanImageToVideoPipeline.from_pretrained(REPO)` explicitly. Its `__call__`
takes `image` as the first positional argument, and diffusers' own
`tests/pipelines/wan/test_wan_22_image_to_video.py` confirms the 5B runs through it with
`transformer_2=None`, `boundary_ratio=None`, `expand_timesteps=True`. An explicit class
overrides the checkpoint's `_class_name`, so this is the supported way.

Caveat to close during implementation: that signature was read from `main`, while we pin
`0.43.0`. Step 1 of the plan re-checks `inspect.signature(WanPipeline.__call__)` against the
installed version before any other work, so this finding is verified against what actually runs.

### The quantization gate

bitsandbytes supports int4/int8 matmul only on **compute capability ≥ 7.5** (upstream issue #118).

- T4 = sm75 → int4 works. **bf16 is sm80+**, so `bnb_4bit_compute_dtype` must be `torch.float16`.
- Kaggle P100 = sm70 → bitsandbytes is unavailable; a P100 session cannot run this design at all.
- Free tiers reported as of late 2026: Kaggle ~30 GPU-hours/week (P100 or 2×T4, 12h session cap);
  Colab free T4 16GB.

`runtime.py` therefore asserts compute capability ≥ 7.5 and fails with an actionable message
rather than a native crash.

## Architecture

Five modules, one job each, in `/Users/ad/Documents/Qoder/2026-12-06/wan22-5b-lora-space/`:

| file | responsibility | public interface |
|---|---|---|
| `runtime.py` | probe CUDA, enforce cc≥7.5, choose dtype, publish the memory plan | `require_gpu() -> GpuPlan` |
| `pipeline.py` | build and memoize the pipeline singleton | `get_pipe(plan) -> WanImageToVideoPipeline` |
| `loras.py` | enumerate `.safetensors` in an HF repo, resolve/download, accept an upload | `list_files(repo) -> list[str]`, `resolve(ref) -> Path` |
| `generate.py` | geometry snapping, LoRA attach/detach, denoise, mp4 | `generate(**params) -> Result` |
| `app.py` | Gradio layout, wiring, only place UI state lives | — |

Supporting: `requirements.txt`, `setup.md` (the Kaggle/Colab cells), `README.md`, `tests/`.

`Result` is a small dataclass, the single contract between `generate.py` and the UI:
`path: Path`, `fps: int`, `frames: int`, `height: int`, `width: int`,
`wall_seconds: float`, `peak_vram_gb: float | None`, `notes: list[str]`. `notes` carries the
"reduced after OOM" message so it reaches the user instead of a log file.

`generate.py` must not import `app.py`; the UI is the only importer of everything. That
inversion is what makes stub testing possible.

### Data flow

```
UI submit
  -> generate.snapped_params()      # /32 dims, 4k+1 frames, seed
  -> loras.resolve(repo, file)      # hf_hub_download, or the uploaded temp file
  -> pipe.load_lora_weights(path, adapter_name="user")
  -> pipe.set_adapters(["user"], adapter_weights=[strength])
  -> pipe(image=..., prompt=..., negative_prompt=..., num_frames=...,
          num_inference_steps=..., guidance_scale=..., generator=seed)
  -> export_to_video(frames, mp4, fps=24)
  -> finally: pipe.unload_lora_weights()   # unconditional
```

Unloading in `finally` is load-bearing: a malformed or 14B-shaped LoRA must not leave a dead
adapter that breaks every subsequent request in the same session.

### Memory plan (estimates, to be confirmed on real hardware)

| stage | VRAM |
|---|---|
| transformer, 5B params @ int4 nf4 + fp16 residuals | ~3.2 GB |
| T5 @ int8, resident only during `encode_prompt` (model offload) | ~5.4 GB peak |
| VAE fp16 with `enable_tiling()` | ~1.4 GB + tiled decode |
| activations at 8190 tokens with SDPA | the real variable |

Budget target is under 16GB with room for activation spikes. `enable_model_cpu_offload()`
(moves whole components, not layers) is preferred over `enable_sequential_cpu_offload()`,
which the docs call "extremely slow". Note the docs caveat that offload hooks must not be
installed after `.to("cuda")`.

Because these are estimates, `generate.py` reports `torch.cuda.max_memory_allocated()` after
each run so the real number is visible on the free tier rather than assumed.

## LoRA subsystem

- Input is an **HF repo id typed by the operator/user** plus a dropdown of that repo's
  `.safetensors` files, found with `list_repo_files`.
- Filtering: keep `*.safetensors`; drop anything whose name suggests it is not a Wan 5B
  transformer adapter (e.g. `_FLF2V`, `14b`, `14B`, `vace`, `animate`, `s2v`, `T2V`-only
  14B pairs). Filter on the *filename*, and say in the UI that it is a heuristic.
- Results cached in-process per repo; refresh button re-lists.
- A `gr.File` upload path is kept as the second tab so an unlisted local LoRA still works.
- `strength` slider, default 1.0, range 0–2.
- Optional second dropdown: `transformer` vs both, which for the 5B collapses to one
  component — the 5B has no `transformer_2`, so there is no high/low-noise pair. The UI
  should not pretend otherwise, unlike the reference's 5-slot high/low design.
- Gated repos surface `RepositoryNotFoundError`/401 with a prompt to set `HF_TOKEN`.

## Error handling

Only the cases that can genuinely occur:

- **Wrong card** → `require_gpu()` raises before any download: "bitsandbytes needs sm75+;
  this is sm70 (P100). On Kaggle switch the accelerator to T4."
- **Disk/egress** → 34GB download failure is the most likely real-world error. Report the
  cache path and free bytes, and never delete a partially populated cache.
- **CUDA OOM** → catch `torch.cuda.OutOfMemoryError`, `empty_cache()`, return one automatic
  retry at the next smaller settings rung (121f→81f, then width 832→640) with a visible
  notice naming what it reduced. If the retry also OOMs, fail with the measured peak.
  Every rung must itself be a multiple of 32 — 624 is not, and would re-crash at the geometry check.
- **LoRA shape/key mismatch** → catch around `load_lora_weights`, unload, return the diffusers
  message verbatim plus "this LoRA may target Wan 2.2 14B, not 5B".
- **Empty video / all-zero latents** → treat as failure, not success.

No speculative retries elsewhere, and no try/except that swallows a traceback without showing it.

## Testing strategy

The honest constraint: no CUDA here. So the design separates what is provable locally from
what is only provable on a T4.

Provable on the Mac, in `tests/`, no GPU needed:

- `snapped_params`: 500×700 → 480×704; 100 frames → 97; already-valid input unchanged.
- dimension/length snapping is idempotent.
- `loras._looks_compatible` filename classifier against a fixture list of real 5B and 14B names.
- Gradio graph builds under `WAN_STUB=1` (`demo.load()` without `launch()`).
- `generate()` end-to-end in stub mode writes a real, playable mp4 at 24fps.

Only provable on a T4 (must be recorded, not claimed):

- that int4 load + offload stays under 16GB;
- actual per-clip wall time;
- that the chosen LoRA visibly changes output.

`WAN_STUB=1` makes `pipeline.get_pipe()` return a fake object whose `__call__` yields a short
procedurally-generated frame stack (e.g. a moving gradient derived from the seed), so the UI,
validation, LoRA plumbing, and mp4 export are all exercised without torch CUDA. This flag is
the only reason the app is testable here at all, and it is a product requirement, not a
convenience.

## Deployment

`setup.md` gives copy-paste cells for both tiers rather than a custom launcher:

- Kaggle notebook, accelerator **T4** ("Large GPU" switch), persistent `/kaggle/working`
  for the HF cache; the 60GB disk comfortably holds the 34GB cache. Kaggle offers 2×T4, but
  this design uses **one** card: bitsandbytes quantization plus diffusers model-offload assume
  a single device, so the second T4 stays idle rather than being wrongly sharded across.
- Colab T4 as the fallback; smaller local disk and no bf16 either.
- `demo.launch(share=True)` for the public gradio.live tunnel, with its stated caveat: the URL
  dies with the session. This is a personal playground, not a hosted product; a durable public
  URL is exactly what HF Spaces ZeroGPU provides and free tiers do not.

## Dependencies (pinned to current PyPI, 2026-12-06)

```
diffusers==0.43.0
transformers==5.26.0
huggingface-hub==2.6.0
gradio==6.33.0
torch==2.15.0
accelerate==1.16.0
bitsandbytes==0.50.2
safetensors==0.8.0
peft==0.22.0
imageio
imageio-ffmpeg
numpy
```

`peft` is required transitively by diffusers' LoRA loading; `imageio-ffmpeg` supplies the
encoder for `export_to_video`. Versions are pinned because a free-tier notebook silently
upgrades torch to a build without matching bnb wheels.

## Open risks (carried, not hidden)

1. **Per-clip latency on a T4 is unknown and may be unacceptable.** 8190 tokens × 30 steps on
   a 16GB Turing card is the slow end of this model's range. If it exceeds roughly 10 minutes
   per clip, the free-tier session cap makes the app impractical and a ~$0.30/hr rental becomes
   the better answer — a change of `setup.md` and `runtime.py`, not of architecture.
2. **bnb int4 + diffusers model-offload** is a documented combination for Hunyuan, not for
   Wan. If the two interact badly, the fallback is int8 on the transformer with the T5
   quantized instead, keeping every interface identical.
3. **5B LoRA availability is thin** compared with the 14B ecosystem. If the repos the user
   actually cares about only publish 14B adapters, this project's premise fails and the
   answer is a 24GB+ card, not more cleverness here.

## iOS client (scope addition, 2026-12-06)

### What was ruled out

Running Wan on the handset is impossible, not merely slow: the pipeline needs a 5B transformer
plus UMT5-XXL (~5.3B params, 11.36GB bf16 on disk) plus a 2.82GB VAE, with ~8190-token attention.
Every local-Wan result found is Mac/MLX and describes a **64GB Mac** for the 14B. No CoreML or
MLX port of Wan exists. So iOS is a **client**, inference stays remote.

### Toolchain, verified on this machine

| item | value |
|---|---|
| macOS | 27.3 |
| Xcode | 27.2 (27B52) |
| iphoneos SDK | 27.2 |
| simulator runtimes | iOS 27.2 (incl. an iPhone 19,4 variant) |
| free disk | 74GB |
| iPhone on USB | **none connected** — simulator-only until one is plugged in |

### Contract-first, host-later

The user chose to build against a stub and pick real hosting later. Two consequences are
requirements, not preferences:

1. **The base URL and token are runtime settings**, not compile-time constants. Otherwise the
   stub→production switch forces a rebuild and a reinstall on the device.
2. **The contract is polling-shaped, not stream-shaped.** A background `URLSession` download
   task survives app suspension; a long-lived SSE stream does not reliably. So:

```
POST /jobs              multipart image + params  -> { "job_id": "..." }
GET  /jobs/{id}                                  -> { stage, position?, eta?, progress?, video_url?, error? }
GET  /jobs/{id}/video                            -> mp4
```

The Swift side is one protocol so the transport question is isolated:

```swift
protocol WanBackend {
    func upload(image: Data, params: GenParams) async throws -> JobID
    func observe(_ id: JobID) -> AsyncThrowingStream<JobStatus, Error>
    func download(_ id: JobID) async throws -> URL
}
```

`GradioBackend` implements this over `/gradio_api/upload` → `POST /call/<api>` → `GET /call/<api>/<event_id>`,
mapping Gradio's `status` payload (`stage: pending|generating|complete|error`, `position`, `eta`,
`progress_data`) onto `JobStatus`. `stub` is a local FastAPI server on this Mac serving canned mp4s
with simulated progress, so the app exercises real HTTP rather than fakes inside the UI.

**Unverified and load-bearing:** whether a Gradio `event_id` result is still retrievable after the
client disconnects, and for how long. Decides whether `GradioBackend` can be polling-based or needs
a thin async wrapper of our own. Must be tested against a live server, not assumed.

### Screens

- **Compose** — `PhotosPicker`, prompt, negative prompt, LoRA repo id + file dropdown, steps,
  guidance, LoRA strength, frames/duration, seed.
- **Job** — stage, queue position, eta, cancel, readable errors.
- **Result** — `AVPlayer`, save to Photos, local history list.
- **Settings** — base URL, token.

No accounts, no push notifications, no on-device editing.

### Files

`ios/` Xcode project (SwiftUI), `stub_server.py`, `CONTRACT.md`. **`generate.py` and the Python
modules above are unchanged** — the earlier module split is what allows a third surface at all.

### Open items

1. iPhone model / iOS version unknown → deployment target is assumed **iOS 18.0** pending
   confirmation; one line to change.
2. Free personal-team signing reportedly expires roughly weekly, needing reinstall, versus a
   $99/yr account. Confirm the current rule before relying on a device build.
3. Building an Xcode project without the GUI requires a hand-written `project.pbxproj`; use
   `PBXFileSystemSynchronizedRootGroup` (Xcode 16+) so the file stays small and the sources
   folder syncs automatically. Validate with `xcodebuild -list` before writing any UI code.

## Success criteria

1. On a T4, one run produces a playable 480×832 mp4 from an uploaded image and a prompt.
2. Selecting a LoRA from a named repo changes the output, and `strength` changes it further.
3. All local tests pass on the Mac without CUDA.
4. A P100 session fails with a message that says what to click, not a stack trace.
5. No dead adapter after a deliberately broken LoRA.
6. `xcodebuild` builds the iOS app for the simulator on this Mac, and the app completes a full
   compose → job → result loop against `stub_server.py` over real HTTP.
7. Pointing the app at a different base URL in Settings, with no rebuild, changes where it
   sends requests.
