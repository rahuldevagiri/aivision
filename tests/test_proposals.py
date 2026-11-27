"""Tests for AI proposals. A fake detector stands in for OWLv2, so no model is loaded."""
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
        self.calls = []   # remembers what it was asked, so tests can check it

    def detect(self, image, prompts, threshold=0.2, nms_iou=0.5):
        self.calls.append({"prompts": prompts, "threshold": threshold, "size": image.size})
        return [
            Detection("helmet", 0.56, 100, 50, 40, 30),
            Detection("person", 0.29, 80, 40, 120, 300),
        ]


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
    app.dependency_overrides.clear()


def make_image(client, classes=("person", "helmet")) -> int:
    project = client.post("/api/projects", json={"name": "PPE", "classes": list(classes)}).json()
    buffer = BytesIO()
    Image.new("RGB", (640, 480), "gray").save(buffer, format="PNG")
    files = [("files", ("site.png", buffer.getvalue(), "image/png"))]
    body = client.post(f"/api/projects/{project['id']}/images", files=files).json()
    return body["uploaded"][0]["id"]


def propose(client, image_id, **body):
    response = client.post(f"/api/images/{image_id}/proposals", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def test_proposals_are_stored_as_pending(client):
    image_id = make_image(client)

    body = propose(client, image_id)

    assert body["model"] == "fake-detector"
    assert [(p["class_name"], p["decision"]) for p in body["proposals"]] == [
        ("helmet", "pending"), ("person", "pending")]
    assert len(client.get(f"/api/images/{image_id}/proposals").json()) == 2


def test_default_prompts_only_cover_the_projects_classes(client, fake):
    image_id = make_image(client, classes=("person", "helmet"))

    propose(client, image_id, threshold=0.3)

    call = fake.calls[0]
    assert call["threshold"] == 0.3
    assert call["size"] == (640, 480)
    assert set(call["prompts"].values()) <= {"person", "helmet", None}   # None = distractors
    assert "a human head" not in call["prompts"]                          # head is not a project class


def test_asking_twice_replaces_pending_proposals(client):
    image_id = make_image(client)

    propose(client, image_id)
    propose(client, image_id)

    assert len(client.get(f"/api/images/{image_id}/proposals").json()) == 2


def test_saving_decides_accepted_edited_and_rejected(client):
    image_id = make_image(client)
    helmet, person = propose(client, image_id)["proposals"]
    # The boxes the canvas would send: each kept proposal carries its proposal_id.
    boxes = [
        {"class_name": "helmet", "x": helmet["x"], "y": helmet["y"], "w": helmet["w"], "h": helmet["h"],
         "origin": "model", "proposal_id": helmet["id"]},                         # kept as is
        {"class_name": "person", "x": person["x"] + 10, "y": person["y"], "w": person["w"], "h": person["h"],
         "origin": "model", "proposal_id": person["id"]},                         # moved 10 px
    ]
    client.put(f"/api/images/{image_id}/annotations", json={"annotations": boxes})
    decisions = {p["id"]: p["decision"] for p in client.get(f"/api/images/{image_id}/proposals").json()}
    assert decisions == {helmet["id"]: "accepted", person["id"]: "edited"}

    # Now delete the helmet box: its proposal becomes rejected.
    client.put(f"/api/images/{image_id}/annotations", json={"annotations": boxes[1:]})
    decisions = {p["id"]: p["decision"] for p in client.get(f"/api/images/{image_id}/proposals").json()}
    assert decisions[helmet["id"]] == "rejected"


def test_changing_the_class_counts_as_edited(client):
    image_id = make_image(client)
    helmet = propose(client, image_id)["proposals"][0]
    box = {"class_name": "person", "x": helmet["x"], "y": helmet["y"], "w": helmet["w"], "h": helmet["h"],
           "origin": "model", "proposal_id": helmet["id"]}

    client.put(f"/api/images/{image_id}/annotations", json={"annotations": [box]})

    decisions = {p["id"]: p["decision"] for p in client.get(f"/api/images/{image_id}/proposals").json()}
    assert decisions[helmet["id"]] == "edited"


def test_proposal_of_another_image_is_rejected(client):
    first = make_image(client)
    helmet = propose(client, first)["proposals"][0]
    project_id = client.get(f"/api/images/{first}").json()["project_id"]
    buffer = BytesIO()
    Image.new("RGB", (640, 480)).save(buffer, format="PNG")
    second = client.post(f"/api/projects/{project_id}/images",
                         files=[("files", ("b.png", buffer.getvalue(), "image/png"))]).json()["uploaded"][0]["id"]
    box = {"class_name": "helmet", "x": 1, "y": 1, "w": 5, "h": 5, "origin": "model", "proposal_id": helmet["id"]}

    response = client.put(f"/api/images/{second}/annotations", json={"annotations": [box]})

    assert response.status_code == 422


def test_custom_prompts_must_use_project_classes(client):
    image_id = make_image(client)

    response = client.post(f"/api/images/{image_id}/proposals",
                           json={"prompts": {"a forklift": "forklift"}})

    assert response.status_code == 422


def test_any_class_name_gets_a_prompt(client, fake):
    # OWLv2 is open-vocabulary: a class without a tuned prompt is asked for by its name.
    image_id = make_image(client, classes=("forklift",))

    assert client.post(f"/api/images/{image_id}/proposals", json={}).status_code == 200
    assert fake.calls[0]["prompts"]["forklift"] == "forklift"


def test_a_labels_own_prompt_is_used(client, fake):
    image_id = make_image(client, classes=("helmet", "vest"))
    project_id = client.get(f"/api/images/{image_id}").json()["project_id"]
    vest = next(l for l in client.get(f"/api/projects/{project_id}/labels").json() if l["name"] == "vest")
    client.patch(f"/api/labels/{vest['id']}", json={"prompts": ["a high visibility safety vest"]})
    client.patch(f"/api/projects/{project_id}", json={"ignore_prompts": ["a red shirt"]})

    propose(client, image_id)

    prompts = fake.calls[0]["prompts"]
    assert prompts == {"a red shirt": None, "helmet": "helmet", "a high visibility safety vest": "vest"}


def test_ai_config_shows_prompts_and_thresholds(client):
    project_id = client.post("/api/projects", json={"name": "P", "classes": ["vest", "forklift"]}).json()["id"]
    vest = client.get(f"/api/projects/{project_id}/labels").json()[0]
    client.patch(f"/api/labels/{vest['id']}", json={"threshold": 0.36})

    config = client.get(f"/api/projects/{project_id}/ai-config").json()

    assert config["prompts"] == {"vest": ["vest"], "forklift": ["forklift"]}
    assert config["class_thresholds"] == {"vest": 0.36, "forklift": 0.2}
    assert config["distractors"] == []


def test_project_without_labels_cannot_ask_the_model(client):
    project_id = client.post("/api/projects", json={"name": "Empty", "classes": []}).json()["id"]
    buffer = BytesIO()
    Image.new("RGB", (64, 64)).save(buffer, format="PNG")
    image_id = client.post(f"/api/projects/{project_id}/images",
                           files=[("files", ("a.png", buffer.getvalue(), "image/png"))]).json()["uploaded"][0]["id"]
    response = client.post(f"/api/images/{image_id}/proposals", json={})
    assert response.status_code == 422
    assert "no labels" in response.json()["detail"]


def test_custom_prompts_need_a_real_class(client):
    image_id = make_image(client)
    response = client.post(f"/api/images/{image_id}/proposals", json={"prompts": {"a cap": None}})
    assert response.status_code == 422


def test_unfinished_image_keeps_untouched_proposals_pending(client):
    # Leaving an image half-reviewed (switching to another one) must not reject its suggestions.
    image_id = make_image(client)
    helmet, person = propose(client, image_id)["proposals"]

    client.put(f"/api/images/{image_id}/annotations",
               json={"annotations": [], "status": "in_progress", "rejected_proposal_ids": [helmet["id"]]})

    decisions = {p["id"]: p["decision"] for p in client.get(f"/api/images/{image_id}/proposals").json()}
    assert decisions == {helmet["id"]: "rejected", person["id"]: "pending"}

    # Finishing the image decides everything: the untouched one becomes rejected.
    client.put(f"/api/images/{image_id}/annotations", json={"annotations": [], "status": "done"})
    decisions = {p["id"]: p["decision"] for p in client.get(f"/api/images/{image_id}/proposals").json()}
    assert decisions[person["id"]] == "rejected"


def test_rejected_ids_must_belong_to_the_image(client):
    first, second = make_image(client), None
    helmet = propose(client, first)["proposals"][0]
    project_id = client.get(f"/api/images/{first}").json()["project_id"]
    buffer = BytesIO()
    Image.new("RGB", (64, 64)).save(buffer, format="PNG")
    second = client.post(f"/api/projects/{project_id}/images",
                         files=[("files", ("b.png", buffer.getvalue(), "image/png"))]).json()["uploaded"][0]["id"]

    response = client.put(f"/api/images/{second}/annotations",
                          json={"annotations": [], "rejected_proposal_ids": [helmet["id"]]})

    assert response.status_code == 422


def test_model_status(client):
    assert client.get("/api/models/status").json() == {"name": "fake-detector", "loaded": True, "device": "cpu"}
