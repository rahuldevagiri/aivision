"""Tests for thresholds learned from a project's own review history."""
import pytest
from fastapi.testclient import TestClient

from app import calibrate, db
from app.main import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DATA_DIR", tmp_path)
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test.db")
    with TestClient(app) as test_client:
        yield test_client


def reviewed_image(project_id, suggestions, final_boxes, status="done", model="owlv2-base"):
    """One image as it looks after review: the model's suggestions and the boxes the user saved.
    suggestions: [(x, score)], final_boxes: [x]. All boxes are 20x20 at (x, 10), label "cell"."""
    image_id = db.add_image(project_id, f"img{len(db.list_images(project_id))}.png", 200, 100)
    db.replace_pending_proposals(image_id, model, [
        {"class_name": "cell", "score": score, "x": x, "y": 10, "w": 20, "h": 20} for x, score in suggestions])
    boxes = [{"class_name": "cell", "x": x, "y": 10, "w": 20, "h": 20} for x in final_boxes]
    db.replace_annotations(image_id, boxes, status)
    return image_id


def suggestion_for(project_id, model="owlv2-base"):
    project = db.get_project(project_id)
    return calibrate.suggest_thresholds(project, {l["name"]: 0.2 for l in project["labels"]}, model)[0]


def test_learns_a_threshold_between_right_and_wrong_scores(client):
    project_id = db.create_project("Cells", ["cell"])
    for _ in range(10):
        # Right suggestions score 0.6, wrong ones 0.3: anything in between separates them.
        reviewed_image(project_id, suggestions=[(10, 0.6), (100, 0.3)], final_boxes=[10])

    result = suggestion_for(project_id)

    assert result["enough_history"] and (result["images"], result["boxes"], result["suggestions"]) == (10, 10, 20)
    assert 0.3 < result["suggested"] <= 0.6
    assert result["then"] == {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    assert result["now"]["precision"] == 0.5   # the default 0.2 also shows the wrong ones


def test_a_rejected_suggestion_drawn_by_hand_counts_as_right(client):
    # The user rejected the model's box, then drew the same box manually:
    # the model was right, and the learned threshold must not punish it.
    project_id = db.create_project("Cells", ["cell"])
    for _ in range(10):
        reviewed_image(project_id, suggestions=[(10, 0.25), (100, 0.15)], final_boxes=[10])
    result = suggestion_for(project_id)
    assert 0.15 < result["suggested"] <= 0.25


def test_low_threshold_when_the_model_is_shy_but_right(client):
    project_id = db.create_project("Cells", ["cell"])
    for _ in range(10):
        reviewed_image(project_id, suggestions=[(10, 0.08), (60, 0.07)], final_boxes=[10, 60])
    assert suggestion_for(project_id)["suggested"] <= 0.07


def test_unfinished_images_are_not_used(client):
    project_id = db.create_project("Cells", ["cell"])
    for _ in range(10):
        reviewed_image(project_id, suggestions=[(10, 0.6)], final_boxes=[10], status="in_progress")
    result = suggestion_for(project_id)
    assert result["images"] == 0 and not result["enough_history"] and result["suggested"] is None


def test_too_little_history_suggests_nothing(client):
    project_id = db.create_project("Cells", ["cell"])
    for _ in range(3):
        reviewed_image(project_id, suggestions=[(10, 0.6)], final_boxes=[10])
    result = suggestion_for(project_id)
    assert not result["enough_history"] and result["suggested"] is None


def test_endpoint_lists_every_label(client):
    project_id = client.post("/api/projects", json={"name": "P", "classes": ["cell", "nucleus"]}).json()["id"]
    body = client.get(f"/api/projects/{project_id}/threshold-suggestions").json()
    assert [(r["label"], r["current"], r["enough_history"]) for r in body] == [
        ("cell", 0.2, False), ("nucleus", 0.2, False)]


def test_only_the_chosen_models_suggestions_count(client):
    # A trained model scores far higher than OWLv2: mixing them would give a meaningless threshold.
    project_id = db.create_project("Cells", ["cell"])
    for _ in range(10):
        reviewed_image(project_id, suggestions=[(10, 0.9), (100, 0.6)], final_boxes=[10], model="cells_r18")
    assert not suggestion_for(project_id, model="owlv2-base")["enough_history"]
    trained = suggestion_for(project_id, model="cells_r18")
    assert trained["model"] == "cells_r18" and 0.6 < trained["suggested"] <= 0.9
