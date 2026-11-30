"""Tests for the SAM endpoint. A fake segmenter stands in for SAM, so no model is loaded."""
from io import BytesIO

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import db
from app.main import app, get_segmenter


class FakeSam:
    """Answers every prompt with a fixed rectangle, or nothing when told to."""
    name = "fake-sam"
    device = "cpu"
    loaded = True

    def __init__(self):
        self.calls, self.empty, self.prepared = [], False, []

    def prepare(self, image, key):
        self.prepared.append((key, image.size))

    def segment(self, image, key, points=(), box=None):
        self.calls.append({"key": key, "points": [tuple(p) for p in points], "box": box, "size": image.size})
        mask = np.zeros((image.height, image.width), bool)
        if not self.empty:
            mask[10:30, 20:60] = True
        return mask, 0.93


@pytest.fixture
def fake():
    return FakeSam()


@pytest.fixture
def client(tmp_path, monkeypatch, fake):
    monkeypatch.setattr(db, "DATA_DIR", tmp_path)
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test.db")
    app.dependency_overrides[get_segmenter] = lambda: fake
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def image_id(client) -> int:
    project_id = client.post("/api/projects", json={"name": "P", "classes": ["cell"]}).json()["id"]
    buffer = BytesIO()
    Image.new("RGB", (100, 50)).save(buffer, format="PNG")
    return client.post(f"/api/projects/{project_id}/images",
                       files=[("files", ("a.png", buffer.getvalue(), "image/png"))]).json()["uploaded"][0]["id"]


def test_click_gives_polygon_and_box(client, fake):
    iid = image_id(client)

    body = client.post(f"/api/images/{iid}/segment", json={"points": [[30, 20, 1], [55, 25, 0]]}).json()

    assert body["box"] == [20, 10, 40, 20]
    assert sorted(map(tuple, body["polygon"])) == [(20.5, 10.5), (20.5, 29.5), (59.5, 10.5), (59.5, 29.5)]
    assert body["score"] == 0.93 and body["model"] == "fake-sam"
    assert fake.calls[0] == {"key": iid, "points": [(30, 20, 1), (55, 25, 0)], "box": None, "size": (100, 50)}


def test_box_prompt(client, fake):
    iid = image_id(client)
    assert client.post(f"/api/images/{iid}/segment", json={"box": [15, 5, 50, 30]}).status_code == 200
    assert fake.calls[0]["box"] == (15, 5, 50, 30)


@pytest.mark.parametrize("body, message", [
    ({}, "Click on an object"),
    ({"points": [[1, 1, 2]]}, "label must be 1"),
])
def test_bad_prompts_are_refused(client, body, message):
    response = client.post(f"/api/images/{image_id(client)}/segment", json=body)
    assert response.status_code == 422 and message in str(response.json()["detail"])


def test_nothing_found(client, fake):
    fake.empty = True
    response = client.post(f"/api/images/{image_id(client)}/segment", json={"points": [[1, 1, 1]]})
    assert response.status_code == 422 and "no object" in response.json()["detail"]


def test_sam_box_with_polygon_is_saved_and_exported(client):
    iid = image_id(client)
    seg = client.post(f"/api/images/{iid}/segment", json={"points": [[30, 20, 1]]}).json()
    x, y, w, h = seg["box"]
    box = {"class_name": "cell", "x": x, "y": y, "w": w, "h": h, "polygon": seg["polygon"], "origin": "sam"}

    saved = client.put(f"/api/images/{iid}/annotations", json={"annotations": [box], "status": "done"}).json()

    assert saved[0]["origin"] == "sam" and saved[0]["polygon"] == seg["polygon"]
    project_id = client.get(f"/api/images/{iid}").json()["project_id"]
    import io, json, zipfile
    coco = json.loads(zipfile.ZipFile(io.BytesIO(client.get(f"/api/projects/{project_id}/export").content))
                      .read("annotations.json"))
    assert len(coco["annotations"][0]["segmentation"][0]) == 2 * len(seg["polygon"])   # flat x, y list


def test_status(client):
    assert client.get("/api/sam/status").json() == {"name": "fake-sam", "loaded": True, "device": "cpu"}


def test_model_that_cannot_load_gives_a_clear_message(client, fake):
    def broken(*args, **kwargs):
        raise OSError("[WinError 1455] The paging file is too small for this operation to complete.")
    fake.segment = broken
    response = client.post(f"/api/images/{image_id(client)}/segment", json={"points": [[1, 1, 1]]})
    assert response.status_code == 503 and "Not enough memory" in response.json()["detail"]


def test_prepare_runs_the_encoder_in_the_background(client, fake):
    iid = image_id(client)
    assert client.post(f"/api/images/{iid}/sam/prepare").status_code == 202
    import time
    for _ in range(50):
        if fake.prepared:
            break
        time.sleep(0.05)
    assert fake.prepared == [(iid, (100, 50))]
    assert client.post("/api/images/999/sam/prepare").status_code == 404
