import json
import struct
import time

import numpy as np
import pytest
from PIL import Image

import generate as gen
import loras
import pipeline
import runtime


@pytest.fixture(autouse=True)
def fresh_pipe():
    pipeline.reset()
    yield
    pipeline.reset()


def picture(color=(200, 40, 40)):
    return Image.new("RGB", (300, 200), color)


def write_lora(path, tensors=True):
    header = {"__metadata__": {"format": "pt"}}
    if tensors:
        header["lora.down.weight"] = {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}
    blob = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + b"\0\0\0\0")
    return path


def decode(path):
    import imageio.v2 as imageio

    reader = imageio.get_reader(path)
    try:
        return reader.get_meta_data(), np.stack([f for f in reader])
    finally:
        reader.close()


# --- geometry ----------------------------------------------------------------


def test_snapping_matches_the_wire_contract():
    # Floor to /32, same as stub_server.py and the iOS Geometry type.
    s = gen.snapped_params(500, 700, 100, seed=7)
    assert (s.height, s.width, s.frames, s.seed) == (480, 672, 97, 7)


def test_valid_input_is_unchanged_and_snapping_is_idempotent():
    s = gen.snapped_params(480, 832, 81, seed=1)
    assert (s.height, s.width, s.frames) == (480, 832, 81)
    for h, w, f in [(1, 1, 1), (333, 777, 50), (5000, 5000, 999)]:
        once = gen.snapped_params(h, w, f, seed=1)
        assert gen.snapped_params(once.height, once.width, once.frames, seed=1) == once
        assert once.height % 32 == 0 and once.width % 32 == 0 and (once.frames - 1) % 4 == 0


def test_seed_zero_picks_a_positive_seed():
    assert gen.snapped_params(480, 832, 81, seed=0).seed > 0


def test_every_oom_rung_is_valid_geometry():
    s = gen.Snapped(480, 832, 121, 1)
    seen = []
    while (rung := gen.next_rung(s)) is not None:
        s, what = rung
        seen.append(what)
        assert s.height % 32 == 0 and s.width % 32 == 0 and (s.frames - 1) % 4 == 0
    assert seen == ["frames 121 -> 81", "width 832 -> 640"]
    portrait = gen.next_rung(gen.Snapped(832, 480, 81, 1))
    assert portrait is not None and portrait[0].height == 640


# --- runtime -----------------------------------------------------------------


def test_p100_is_rejected_with_what_to_click():
    with pytest.raises(runtime.GpuError) as err:
        runtime.plan_for("Tesla P100-PCIE-16GB", (6, 0), 15.9)
    assert "sm60" in str(err.value) and "switch the accelerator to T4" in str(err.value)


def test_t4_gets_fp16_and_ampere_gets_bf16():
    assert runtime.plan_for("Tesla T4", (7, 5), 14.7).dtype == "float16"
    assert runtime.plan_for("NVIDIA A10G", (8, 6), 22.0).dtype == "bfloat16"


def test_stub_plan():
    assert runtime.require_gpu().stub is True


# --- loras -------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,ok",
    [
        ("Wan2_2_5B_FastWanFullAttn_lora_rank_128_bf16.safetensors", True),
        ("loras/my_style_ti2v_5b.safetensors", True),
        ("wan22-5b-turbo.safetensors", True),
        ("wan2.2_i2v_A14b_high_noise_lora_rank64_lightx2v_4step.safetensors", False),
        ("Wan2.2-T2V-A14B-4steps-lora-low_noise.safetensors", False),
        ("Wan21_FLF2V_14B_lora.safetensors", False),
        ("Wan2.2-VACE-Fun-lora.safetensors", False),
        ("wan2.2_animate_relight.safetensors", False),
        ("Wan2.2-S2V-lora.safetensors", False),
        ("style_HIGH_NOISE.safetensors", False),
        ("README.md", False),
        ("model.ckpt", False),
    ],
)
def test_filename_classifier(name, ok):
    assert loras._looks_compatible(name) is ok


def test_list_files_filters_caches_and_refreshes(monkeypatch):
    import huggingface_hub

    calls = []

    def fake(repo, token=None):
        calls.append(repo)
        return ["a_5b.safetensors", "b_14B.safetensors", "readme.md"]

    monkeypatch.setattr(huggingface_hub, "list_repo_files", fake)
    loras._cache.clear()
    assert loras.list_files("o/r") == ["a_5b.safetensors"]
    assert loras.list_files(" o/r ", include_incompatible=True) == ["a_5b.safetensors", "b_14B.safetensors"]
    assert calls == ["o/r"]
    loras.list_files("o/r", refresh=True)
    assert calls == ["o/r", "o/r"]
    assert loras.list_files("  ") == []


def test_gated_repo_asks_for_a_token(monkeypatch):
    import huggingface_hub

    class RepositoryNotFoundError(Exception):
        pass

    def boom(repo, token=None):
        raise RepositoryNotFoundError("401 Client Error")

    monkeypatch.setattr(huggingface_hub, "list_repo_files", boom)
    loras._cache.clear()
    with pytest.raises(loras.LoraError, match="HF_TOKEN"):
        loras.list_files("private/repo")


def test_resolve_upload_and_validation(tmp_path):
    good = write_lora(tmp_path / "x.safetensors")
    assert loras.resolve(loras.LoraRef(upload=str(good))) == good
    with pytest.raises(loras.LoraError):
        loras.resolve(loras.LoraRef(upload=str(tmp_path / "missing.safetensors")))
    with pytest.raises(loras.LoraError):
        loras.resolve(loras.LoraRef(repo="o/r", file="x.ckpt"))
    assert loras.LoraRef(repo="o/r").empty and not loras.LoraRef(repo="o/r", file="f").empty


# --- generate ----------------------------------------------------------------


def test_generate_writes_a_playable_24fps_mp4(tmp_path):
    steps_seen = []
    result = gen.generate(
        picture(), "a prompt", height=70, width=100, frames=10, steps=3, seed=5,
        out_dir=tmp_path, progress=lambda d, t: steps_seen.append((d, t)),
    )
    assert result.path.read_bytes()[4:8] == b"ftyp"
    meta, frames = decode(result.path)
    assert meta["fps"] == 24
    assert frames.shape == (9, 64, 96, 3)
    assert (result.frames, result.height, result.width, result.fps, result.seed) == (9, 64, 96, 24, 5)
    assert result.peak_vram_gb is None
    assert any("Snapped" in n for n in result.notes)
    assert steps_seen == [(1, 3), (2, 3), (3, 3)]


def test_seed_image_and_lora_each_change_the_output(tmp_path):
    lora = loras.LoraRef(upload=str(write_lora(tmp_path / "l.safetensors")))

    def clip(**kw):
        args = dict(image=picture(), prompt="p", height=64, width=64, frames=5, steps=1, seed=3, out_dir=tmp_path)
        args.update(kw)
        return decode(gen.generate(**args).path)[1].astype(int)

    base = clip()
    assert np.abs(base - clip()).max() == 0
    assert np.abs(base - clip(seed=4)).mean() > 1
    assert np.abs(base - clip(image=picture((20, 40, 220)))).mean() > 1
    weak = clip(lora=lora, lora_strength=0.5)
    strong = clip(lora=lora, lora_strength=1.5)
    assert np.abs(base - weak).mean() > 1 and np.abs(weak - strong).mean() > 1


def test_broken_lora_fails_readably_and_leaves_no_adapter(tmp_path):
    bad = tmp_path / "bad.safetensors"
    bad.write_bytes(b"this is not a safetensors file at all")
    with pytest.raises(gen.GenerationError, match="14B, not 5B"):
        gen.generate(picture(), "p", height=64, width=64, frames=5, steps=1,
                     lora=loras.LoraRef(upload=str(bad)), out_dir=tmp_path)
    pipe = pipeline.get_pipe(runtime.require_gpu())
    assert pipe.adapters == {} and pipe.active == {}
    # and the same session still serves the next request
    assert gen.generate(picture(), "p", height=64, width=64, frames=5, steps=1, out_dir=tmp_path).path.exists()


def test_adapter_is_unloaded_after_success(tmp_path):
    lora = loras.LoraRef(upload=str(write_lora(tmp_path / "l.safetensors")))
    gen.generate(picture(), "p", height=64, width=64, frames=5, steps=1, lora=lora, out_dir=tmp_path)
    assert pipeline.get_pipe(runtime.require_gpu()).adapters == {}


class OutOfMemoryError(RuntimeError):
    pass


def oom_pipe(monkeypatch, limit):
    real = pipeline.StubPipe()
    calls = []

    class Pipe:
        def __call__(self, **kw):
            calls.append((kw["width"], kw["height"], kw["num_frames"]))
            if kw["width"] * kw["height"] * kw["num_frames"] > limit:
                raise OutOfMemoryError("CUDA out of memory")
            return real(**kw)

    monkeypatch.setattr(pipeline, "get_pipe", lambda plan: Pipe())
    return calls


def test_oom_retries_once_at_the_next_rung_and_says_so(tmp_path, monkeypatch):
    calls = oom_pipe(monkeypatch, limit=64 * 64 * 81)
    result = gen.generate(picture(), "p", height=64, width=64, frames=121, steps=1, out_dir=tmp_path)
    assert calls == [(64, 64, 121), (64, 64, 81)]
    assert result.frames == 81
    assert "Reduced after out-of-memory: frames 121 -> 81." in result.notes


def test_second_oom_fails_instead_of_looping(tmp_path, monkeypatch):
    calls = oom_pipe(monkeypatch, limit=0)
    with pytest.raises(gen.GenerationError, match="again after reducing"):
        gen.generate(picture(), "p", height=64, width=64, frames=121, steps=1, out_dir=tmp_path)
    assert len(calls) == 2


def test_oom_with_no_rung_left_fails(tmp_path, monkeypatch):
    oom_pipe(monkeypatch, limit=0)
    with pytest.raises(gen.GenerationError, match="no smaller setting"):
        gen.generate(picture(), "p", height=64, width=64, frames=5, steps=1, out_dir=tmp_path)


@pytest.mark.parametrize("frames,msg", [
    (np.zeros((5, 64, 64, 3), np.float32), "blank"),
    (np.full((5, 64, 64, 3), np.nan, np.float32), "NaN"),
    (np.zeros((0, 64, 64, 3), np.float32), "no video"),
])
def test_empty_video_is_a_failure(tmp_path, monkeypatch, frames, msg):
    class Out:
        pass

    class Pipe:
        def __call__(self, **kw):
            out = Out()
            out.frames = frames[None]
            return out

    monkeypatch.setattr(pipeline, "get_pipe", lambda plan: Pipe())
    with pytest.raises(gen.GenerationError, match=msg):
        gen.generate(picture(), "p", height=64, width=64, frames=5, steps=1, out_dir=tmp_path)
    assert list(tmp_path.glob("*.mp4")) == []


# --- UI ----------------------------------------------------------------------


def test_gradio_graph_builds_in_stub_mode():
    import app

    demo = app.build_demo()
    assert "/generate" in demo.get_api_info()["named_endpoints"]


def test_ui_handler_end_to_end(tmp_path, monkeypatch):
    import app

    monkeypatch.setattr(gen, "OUTPUT_DIR", tmp_path)
    path, info = app._run(picture(), "p", "", "", None, None, 1.0, 96, 64, 9, 2, 5.0, 11,
                          progress=lambda *a, **k: None)
    assert path.endswith(".mp4") and "seed `11`" in info and "96x64" in info


# --- job API -----------------------------------------------------------------


@pytest.fixture()
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    import server

    monkeypatch.setattr(gen, "OUTPUT_DIR", tmp_path)
    monkeypatch.delenv("WAN_API_TOKEN", raising=False)
    server.reset_store()
    return TestClient(server.app)


def jpeg():
    import io

    buf = io.BytesIO()
    picture().save(buf, "JPEG")
    return buf.getvalue()


def submit(client, params, image=None, headers=None):
    return client.post(
        "/jobs",
        files={"image": ("in.jpg", image if image is not None else jpeg(), "image/jpeg")},
        data={"params": json.dumps(params)},
        headers=headers or {},
    )


def wait(client, job_id, headers=None):
    deadline = time.time() + 20
    while time.time() < deadline:
        payload = client.get(f"/jobs/{job_id}", headers=headers or {}).json()
        if payload["stage"] in {"succeeded", "failed"}:
            return payload
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_job_api_full_loop(client):
    res = submit(client, {"prompt": "p", "height": 70, "width": 100, "frames": 10, "steps": 2, "seed": 9})
    assert res.status_code == 202
    job_id = res.json()["job_id"]
    payload = wait(client, job_id)
    assert payload["stage"] == "succeeded", payload["error"]
    assert payload["progress"] == 1.0 and payload["video_url"] == f"/jobs/{job_id}/video"
    assert {k: payload["resolved"][k] for k in ("height", "width", "frames", "seed")} == {
        "height": 64, "width": 96, "frames": 9, "seed": 9}
    video = client.get(payload["video_url"])
    assert video.status_code == 200 and video.content[4:8] == b"ftyp"
    assert client.get("/health").json()["backend"] == "wan22-5b-stub-pipeline"


def test_job_api_rejects_bad_input(client):
    assert client.post("/jobs", data={"params": "{}"}).status_code == 400
    assert submit(client, {}, image=b"").status_code == 400
    assert submit(client, {}, image=b"not an image").status_code == 400
    assert submit(client, {"steps": "many"}).status_code == 400
    assert submit(client, [1, 2]).status_code == 400
    assert client.get("/jobs/nope").status_code == 404
    res = client.post("/jobs", files={
        "params": ("p.json", b"{}", "application/json"),
        "image": ("in.jpg", jpeg(), "image/jpeg")})
    assert res.status_code == 422


def test_job_failure_reaches_the_client_as_a_message(client, monkeypatch):
    def boom(ref):
        raise loras.LoraError("Cannot read 'o/r': set HF_TOKEN")

    monkeypatch.setattr(loras, "resolve", boom)
    job_id = submit(client, {"height": 64, "width": 64, "frames": 5, "steps": 1,
                             "lora_repo": "o/r", "lora_file": "x.safetensors"}).json()["job_id"]
    payload = wait(client, job_id)
    assert payload["stage"] == "failed" and "HF_TOKEN" in payload["error"]
    assert payload["video_url"] is None
    assert client.get(f"/jobs/{job_id}/video").status_code == 409


def test_bearer_token_is_enforced_when_configured(client, monkeypatch):
    monkeypatch.setenv("WAN_API_TOKEN", "s3cret")
    assert submit(client, {}).status_code == 401
    assert client.get("/jobs/x", headers={"Authorization": "Bearer wrong"}).status_code == 401
    ok = {"Authorization": "Bearer s3cret"}
    res = submit(client, {"height": 64, "width": 64, "frames": 5, "steps": 1}, headers=ok)
    assert res.status_code == 202
    assert wait(client, res.json()["job_id"], headers=ok)["stage"] == "succeeded"
    assert client.get("/health").status_code == 200
