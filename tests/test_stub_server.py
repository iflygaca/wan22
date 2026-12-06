import json
import time

import pytest
from fastapi.testclient import TestClient

import stub_server


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(stub_server, "JOB_SECONDS", 0.1)
    monkeypatch.setattr(stub_server, "MAX_STUB_FRAMES", 5)
    monkeypatch.setattr(stub_server, "VIDEO_DIR", tmp_path)
    stub_server.reset_store()
    return TestClient(stub_server.app)


def submit(client, params=None, image=b"fake-jpeg-bytes"):
    body = json.dumps(params if params is not None else {"height": 64, "width": 96, "frames": 9, "seed": 3})
    return client.post(
        "/jobs",
        files={"image": ("in.jpg", image, "image/jpeg")},
        data={"params": body},
    )


def test_health_names_the_stub_backend(client):
    assert client.get("/health").json()["backend"] == "stub"


def test_submit_returns_202_and_job_id(client):
    res = submit(client)
    assert res.status_code == 202
    assert len(res.json()["job_id"]) == 12


def test_params_must_be_a_plain_field_not_a_file_part(client):
    # The iOS client hand-rolls its multipart body. Adding a filename to the
    # params part makes FastAPI bind it as an upload and reject the whole call.
    res = client.post(
        "/jobs",
        files={
            "params": ("params.json", b'{"frames": 9}', "application/json"),
            "image": ("in.jpg", b"fake-jpeg-bytes", "image/jpeg"),
        },
    )
    assert res.status_code == 422


def test_missing_image_is_rejected(client):
    res = client.post("/jobs", data={"params": "{}"})
    assert res.status_code == 400


def test_empty_image_is_rejected(client):
    assert submit(client, image=b"").status_code == 400


def test_malformed_params_is_rejected(client):
    res = client.post(
        "/jobs",
        files={"image": ("in.jpg", b"x", "image/jpeg")},
        data={"params": "{not json"},
    )
    assert res.status_code == 400
    assert "valid JSON" in res.json()["detail"]


def test_non_object_params_is_rejected(client):
    res = client.post(
        "/jobs",
        files={"image": ("in.jpg", b"x", "image/jpeg")},
        data={"params": "[1,2,3]"},
    )
    assert res.status_code == 400


def test_unknown_job_is_404(client):
    assert client.get("/jobs/doesnotexist").status_code == 404


def test_geometry_is_snapped_not_trusted(client):
    job_id = submit(client, {"height": 500, "width": 700, "frames": 100}).json()["job_id"]
    resolved = client.get(f"/jobs/{job_id}").json()["resolved"]
    assert resolved["height"] == 480
    assert resolved["width"] == 672
    assert resolved["frames"] == 97


def test_snap_helpers():
    assert stub_server.snap_dim(500) == 480
    assert stub_server.snap_dim(1) == 32
    assert stub_server.snap_frames(100) == 97
    assert stub_server.snap_frames(1) == 5
    assert stub_server.snap_frames(999) == 121


def test_video_not_ready_before_job_completes(client):
    job_id = submit(client).json()["job_id"]
    assert client.get(f"/jobs/{job_id}/video").status_code == 409


def test_job_completes_and_serves_mp4(client):
    job_id = submit(client).json()["job_id"]
    assert client.get(f"/jobs/{job_id}").json()["stage"] == "queued"
    deadline = time.time() + 5
    payload = {}
    while time.time() < deadline:
        payload = client.get(f"/jobs/{job_id}").json()
        if payload["stage"] in {"succeeded", "failed"}:
            break
        time.sleep(0.05)
    assert payload["stage"] == "succeeded", payload.get("error")
    assert payload["video_url"] == f"/jobs/{job_id}/video"

    video = client.get(f"/jobs/{job_id}/video")
    assert video.status_code == 200
    assert video.headers["content-type"].startswith("video/mp4")
    assert video.content[4:8] == b"ftyp"


def test_seed_changes_rendered_bytes(client):
    ids = [submit(client, {"height": 32, "width": 32, "frames": 5, "seed": s}).json()["job_id"] for s in (11, 12)]
    blobs = {}
    for job_id in ids:
        deadline = time.time() + 5
        while time.time() < deadline:
            if client.get(f"/jobs/{job_id}").json()["stage"] == "succeeded":
                break
            time.sleep(0.05)
        blobs[job_id] = client.get(f"/jobs/{job_id}/video").content
    assert blobs[ids[0]] != blobs[ids[1]]
