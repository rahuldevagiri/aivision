"""Trained models in the app: listing, choosing per project, label matching, per-model thresholds."""
import json
from io import BytesIO

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from app import db
from app.main import app, get_detector
from app.models import rtdetr
from app.models.owlv2 import Detection


class FakeOwl:
    name = "owlv2-base"
    device = "cpu"
    loaded = True

    def detect(self, image, prompts, threshold=0.2, nms_iou=0.5):
        return [Detection("RBC", 0.15, 1, 1, 5, 5)]


class FakeTrained:
    """Stands in for a TrainedDetector, to test the app without loading a network."""
    name = "cells_r18"
    device = "cpu"
    loaded = True

    def __init__(self):
        self.calls = []

    def detect(self, image, prompts, threshold=0.2, nms_iou=0.5):
        self.calls.append(set(prompts.values()))
        return [Detection("RBC", 0.9, 2, 2, 10, 10)]


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DATA_DIR", tmp_path)
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test.db")
    monkeypatch.setattr(rtdetr, "_cache", {})
    model_dir = tmp_path / "models" / "cells_r18"   # what you get by copying runs/<name>/best
    model_dir.mkdir(parents=True)
    (model_dir / "classes.json").write_text(json.dumps(["RBC", "WBC", "Platelets"]))
    (model_dir / "thresholds.json").write_text(json.dumps({"RBC": 0.61, "WBC": 0.74}))
    app.dependency_overrides[get_detector] = lambda: FakeOwl()
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def project_with_image(client, labels=("rbc", "WBC", "nucleus")) -> tuple[int, int]:
    project_id = client.post("/api/projects", json={"name": "Blood", "classes": list(labels)}).json()["id"]
    buffer = BytesIO()
    Image.new("RGB", (64, 48)).save(buffer, format="PNG")
    image_id = client.post(f"/api/projects/{project_id}/images",
                           files=[("files", ("a.png", buffer.getvalue(), "image/png"))]).json()["uploaded"][0]["id"]
    return project_id, image_id


def test_models_are_listed(client):
    models = client.get("/api/models").json()
    assert [(m["name"], m["kind"]) for m in models] == [("owlv2-base", "zero-shot"), ("cells_r18", "trained")]
    assert models[1]["classes"] == ["RBC", "WBC", "Platelets"]


def test_unknown_model_is_refused(client):
    project_id, _ = project_with_image(client)
    assert client.patch(f"/api/projects/{project_id}", json={"model": "nope"}).status_code == 422
    assert client.patch(f"/api/projects/{project_id}", json={"model": "../cells_r18"}).status_code == 422


def test_choosing_a_trained_model(client):
    project_id, _ = project_with_image(client)

    project = client.patch(f"/api/projects/{project_id}", json={"model": "cells_r18"}).json()
    config = client.get(f"/api/projects/{project_id}/ai-config").json()

    assert project["model"] == "cells_r18"
    assert (config["model"], config["kind"]) == ("cells_r18", "trained")
    assert config["labels_without_model"] == ["nucleus"]          # the model was not trained on it
    # rbc/WBC match the model's RBC/WBC; nucleus gets the general default of 0.5
    assert config["class_thresholds"] == {"rbc": 0.61, "WBC": 0.74, "nucleus": 0.5}

    back = client.patch(f"/api/projects/{project_id}", json={"model": "owlv2-base"}).json()
    assert back["model"] is None
    assert client.get(f"/api/projects/{project_id}/ai-config").json()["class_thresholds"]["rbc"] == 0.2


def test_thresholds_are_kept_per_model(client):
    project_id, _ = project_with_image(client)
    rbc = client.get(f"/api/projects/{project_id}/labels").json()[0]

    client.patch(f"/api/labels/{rbc['id']}", json={"threshold": 0.05})                 # for OWLv2
    client.patch(f"/api/projects/{project_id}", json={"model": "cells_r18"})
    client.patch(f"/api/labels/{rbc['id']}", json={"threshold": 0.7})                  # for the trained model

    assert client.get(f"/api/projects/{project_id}/ai-config").json()["class_thresholds"]["rbc"] == 0.7
    client.patch(f"/api/projects/{project_id}", json={"model": "owlv2-base"})
    assert client.get(f"/api/projects/{project_id}/ai-config").json()["class_thresholds"]["rbc"] == 0.05


def test_suggestions_come_from_the_projects_model(client, monkeypatch):
    fake = FakeTrained()
    monkeypatch.setattr(rtdetr, "trained_detector", lambda name: fake)
    project_id, image_id = project_with_image(client)

    assert client.post(f"/api/images/{image_id}/proposals", json={}).json()["model"] == "owlv2-base"
    client.patch(f"/api/projects/{project_id}", json={"model": "cells_r18"})
    body = client.post(f"/api/images/{image_id}/proposals", json={}).json()

    assert body["model"] == "cells_r18" and body["proposals"][0]["score"] == 0.9
    assert fake.calls == [{"rbc", "WBC", "nucleus"}]


# ---------- the trained detector itself ----------

def test_trained_detector_matches_labels_by_name(tmp_path):
    from test_training import tiny_rtdetr
    tiny_rtdetr(tmp_path / "tiny")
    (tmp_path / "tiny" / "classes.json").write_text(json.dumps(["dog", "cat"]))
    detector = rtdetr.TrainedDetector(tmp_path / "tiny", device="cpu")
    image = Image.new("RGB", (200, 100), "white")

    found = detector.detect(image, {"x": "Cat", "y": "horse", "z": None}, threshold=0.0)

    assert found and {d.class_name for d in found} == {"Cat"}      # the project's spelling; no dogs or horses
    assert all(0 <= d.x and d.x + d.w <= 200 + 1e-3 and d.y + d.h <= 100 + 1e-3 for d in found)
    assert detector.detect(image, {"y": "horse"}) == []           # nothing it knows: no work at all


def test_app_and_training_prepare_and_decode_identically():
    # The app repeats training/data.py and training/predict.py so it does not depend on
    # the training folder. This test makes sure the copies never drift apart.
    from data import to_model_input
    from predict import decode as training_decode
    image = Image.new("RGB", (123, 77), (10, 200, 30))
    assert torch.equal(rtdetr.to_input(image), to_model_input(image))
    logits, boxes = torch.randn(300, 3), torch.rand(300, 4)
    assert rtdetr.decode(logits, boxes, (640, 480), 0.2) == training_decode(logits, boxes, (640, 480), 0.2)
