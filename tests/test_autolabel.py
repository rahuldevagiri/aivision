"""Tests for auto-label: the model labels many images, then a person reviews them.

A fake detector stands in for OWLv2. The job runs in a background thread,
so the tests wait for it to finish before checking the results.
"""
import threading
import time
from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import db
from app.main import app, get_detector
from app.models.owlv2 import Detection


class FakeDetector:
    name = "fake-detector"
    device = "cpu"
    loaded = True

    def __init__(self):
        self.seen = []
        self.gate = threading.Event()   # tests can hold the job until they release it
        self.gate.set()

    def detect(self, image, prompts, threshold=0.2, nms_iou=0.5):
        self.gate.wait(timeout=5)
        self.seen.append(image.size)
        if image.size == (13, 13):
            raise ValueError("broken image")
        return [Detection("helmet", 0.56, 10, 10, 20, 20), Detection("person", 0.15, 5, 5, 50, 50)]


@pytest.fixture
def fake():
    return FakeDetector()


@pytest.fixture
def client(tmp_path, monkeypatch, fake):
    monkeypatch.setattr(db, "DATA_DIR", tmp_path)
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test.db")
    app.dependency_overrides[get_detector] = lambda: fake
    with TestClient(app) as test_client:
        yield test_client
        wait_for_job(test_client)   # never leave a job running into the next test
    app.dependency_overrides.clear()


def png(size=(100, 80)) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", size, "gray").save(buffer, format="PNG")
    return buffer.getvalue()


def project_with_images(client, sizes) -> tuple[int, list[int]]:
    project_id = client.post("/api/projects", json={"name": "PPE", "classes": ["person", "helmet"]}).json()["id"]
    if not sizes:
        return project_id, []
    files = [("files", (f"img{i}.png", png(size), "image/png")) for i, size in enumerate(sizes)]
    uploaded = client.post(f"/api/projects/{project_id}/images", files=files).json()["uploaded"]
    return project_id, [u["id"] for u in uploaded]


def wait_for_job(client, timeout=10) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        status = client.get("/api/auto-label").json()
        if not status["running"]:
            return status
        time.sleep(0.05)
    raise AssertionError("auto-label job did not finish")


def test_auto_label_stores_proposals_and_marks_images_for_review(client, fake):
    project_id, image_ids = project_with_images(client, [(100, 80), (120, 90)])

    started = client.post(f"/api/projects/{project_id}/auto-label", json={})
    assert started.status_code == 202
    assert started.json()["total"] == 2
    status = wait_for_job(client)

    assert (status["done"], status["failed"], status["proposals"]) == (2, 0, 4)
    for image_id in image_ids:
        assert client.get(f"/api/images/{image_id}").json()["status"] == "review"
        proposals = client.get(f"/api/images/{image_id}/proposals").json()
        assert [(p["class_name"], p["decision"]) for p in proposals] == [("helmet", "pending"), ("person", "pending")]
        # Nothing is an annotation yet: a person must review first.
        assert client.get(f"/api/images/{image_id}/annotations").json() == []


def test_auto_label_skips_images_that_already_have_labels(client, fake):
    project_id, (labelled, new) = project_with_images(client, [(100, 80), (120, 90)])
    box = {"class_name": "person", "x": 1, "y": 1, "w": 10, "h": 10}
    client.put(f"/api/images/{labelled}/annotations", json={"annotations": [box], "status": "done"})

    client.post(f"/api/projects/{project_id}/auto-label", json={})
    wait_for_job(client)

    assert fake.seen == [(120, 90)]
    assert client.get(f"/api/images/{labelled}").json()["status"] == "done"


def test_one_broken_image_does_not_stop_the_job(client):
    project_id, image_ids = project_with_images(client, [(13, 13), (100, 80)])

    client.post(f"/api/projects/{project_id}/auto-label", json={})
    status = wait_for_job(client)

    assert (status["done"], status["failed"]) == (2, 1)
    assert "broken image" in status["error"]
    assert client.get(f"/api/images/{image_ids[1]}").json()["status"] == "review"


def test_only_one_job_at_a_time(client, fake):
    project_id, _ = project_with_images(client, [(100, 80)])
    fake.gate.clear()   # hold the first job inside the model call

    assert client.post(f"/api/projects/{project_id}/auto-label", json={}).status_code == 202
    second = client.post(f"/api/projects/{project_id}/auto-label", json={})
    fake.gate.set()

    assert second.status_code == 409


def test_nothing_to_auto_label(client):
    project_id, _ = project_with_images(client, [])
    response = client.post(f"/api/projects/{project_id}/auto-label", json={})
    assert response.status_code == 422


def test_review_approve_and_reject(client):
    """The review step: one suggestion approved as it is, one rejected."""
    project_id, (image_id,) = project_with_images(client, [(100, 80)])
    client.post(f"/api/projects/{project_id}/auto-label", json={})
    wait_for_job(client)
    helmet, person = client.get(f"/api/images/{image_id}/proposals").json()

    approved = {"class_name": "helmet", "x": helmet["x"], "y": helmet["y"], "w": helmet["w"], "h": helmet["h"],
                "origin": "model", "proposal_id": helmet["id"]}
    client.put(f"/api/images/{image_id}/annotations",
               json={"annotations": [approved], "status": "done", "rejected_proposal_ids": [person["id"]]})

    decisions = {p["class_name"]: p["decision"] for p in client.get(f"/api/images/{image_id}/proposals").json()}
    assert decisions == {"helmet": "accepted", "person": "rejected"}
    assert client.get(f"/api/images/{image_id}").json()["status"] == "done"


def test_auto_label_all_unfinished_includes_started_images_and_skips_done_and_waiting(client, fake):
    project_id, (new, started, done, waiting) = project_with_images(client, [(100, 80), (101, 80), (102, 80), (103, 80)])
    # "started": one helmet box drawn by hand, at the same place the model will suggest a helmet.
    helmet = {"class_name": "helmet", "x": 10, "y": 10, "w": 20, "h": 20}
    client.put(f"/api/images/{started}/annotations", json={"annotations": [helmet], "status": "in_progress"})
    client.put(f"/api/images/{done}/annotations", json={"annotations": [], "status": "done"})
    client.post(f"/api/images/{waiting}/proposals", json={})   # already has suggestions to review
    fake.seen.clear()

    started_job = client.post(f"/api/projects/{project_id}/auto-label", json={"scope": "unfinished"})
    assert started_job.status_code == 202 and started_job.json()["total"] == 2
    wait_for_job(client)

    assert sorted(fake.seen) == [(100, 80), (101, 80)]
    # The hand-drawn helmet stays; the helmet suggestion repeating it is left out, the person is new.
    assert [p["class_name"] for p in client.get(f"/api/images/{started}/proposals").json()] == ["person"]
    assert len(client.get(f"/api/images/{started}/annotations").json()) == 1
    assert client.get(f"/api/images/{started}").json()["status"] == "review"
    assert client.get(f"/api/images/{done}").json()["status"] == "done"


def test_auto_label_all_with_nothing_left(client):
    project_id, (image,) = project_with_images(client, [(100, 80)])
    client.put(f"/api/images/{image}/annotations", json={"annotations": [], "status": "done"})
    response = client.post(f"/api/projects/{project_id}/auto-label", json={"scope": "unfinished"})
    assert response.status_code == 422 and "finished" in response.json()["detail"]
