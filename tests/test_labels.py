"""Tests for user-managed labels: each project owns its label set, nothing is hard-coded."""
import json
import sqlite3
from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import db
from app.main import app
from app.prompts import build_prompts

TEMPLATE = Path(__file__).resolve().parents[1] / "templates" / "ppe.json"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DATA_DIR", tmp_path)
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test.db")
    with TestClient(app) as test_client:
        yield test_client


def new_project(client, classes=("cat", "dog")) -> int:
    return client.post("/api/projects", json={"name": "Pets", "classes": list(classes)}).json()["id"]


def labels(client, project_id) -> list[dict]:
    return client.get(f"/api/projects/{project_id}/labels").json()


def image_with_box(client, project_id, class_name) -> int:
    buffer = BytesIO()
    Image.new("RGB", (100, 100)).save(buffer, format="PNG")
    image_id = client.post(f"/api/projects/{project_id}/images",
                           files=[("files", ("a.png", buffer.getvalue(), "image/png"))]).json()["uploaded"][0]["id"]
    box = {"class_name": class_name, "x": 1, "y": 1, "w": 10, "h": 10}
    client.put(f"/api/images/{image_id}/annotations", json={"annotations": [box]})
    return image_id


# ---------- creating and listing ----------

def test_project_starts_with_the_users_labels(client):
    project_id = new_project(client)

    project = next(p for p in client.get("/api/projects").json() if p["id"] == project_id)

    assert project["classes"] == ["cat", "dog"]
    assert [(l["name"], l["prompts"], l["threshold"]) for l in project["labels"]] == [
        ("cat", [], 0.2), ("dog", [], 0.2)]
    assert project["labels"][0]["color"] != project["labels"][1]["color"]


def test_project_can_start_without_labels(client):
    response = client.post("/api/projects", json={"name": "Later"})
    assert response.status_code == 201
    assert response.json()["labels"] == []


def test_add_label(client):
    project_id = new_project(client)

    response = client.post(f"/api/projects/{project_id}/labels",
                           json={"name": " bird ", "color": "#123456", "prompts": ["a small bird"], "threshold": 0.3})

    assert response.status_code == 201
    assert [l["name"] for l in labels(client, project_id)] == ["cat", "dog", "bird"]
    assert response.json()["prompts"] == ["a small bird"]


def test_label_names_are_unique_ignoring_case(client):
    project_id = new_project(client)
    response = client.post(f"/api/projects/{project_id}/labels", json={"name": "CAT"})
    assert response.status_code == 409
    assert response.json()["detail"] == "The project already has a label called 'cat'"


def test_two_labels_cannot_share_a_prompt(client):
    # Otherwise the model could only ever report one of them.
    project_id = new_project(client)
    response = client.post(f"/api/projects/{project_id}/labels", json={"name": "kitten", "prompts": ["Cat"]})
    assert response.status_code == 422
    assert "already used by label 'cat'" in response.json()["detail"]


def test_bad_colour_and_threshold_are_rejected(client):
    project_id = new_project(client)
    assert client.post(f"/api/projects/{project_id}/labels", json={"name": "x", "color": "red"}).status_code == 422
    assert client.post(f"/api/projects/{project_id}/labels", json={"name": "x", "threshold": 1.5}).status_code == 422


# ---------- editing ----------

def test_rename_updates_existing_boxes(client):
    project_id = new_project(client)
    image_id = image_with_box(client, project_id, "cat")
    cat = labels(client, project_id)[0]

    client.patch(f"/api/labels/{cat['id']}", json={"name": "kitten"})

    assert client.get(f"/api/images/{image_id}/annotations").json()[0]["class_name"] == "kitten"
    assert [l["name"] for l in labels(client, project_id)] == ["kitten", "dog"]


def test_rename_to_an_existing_name_is_refused(client):
    project_id = new_project(client)
    cat = labels(client, project_id)[0]
    assert client.patch(f"/api/labels/{cat['id']}", json={"name": "DOG"}).status_code == 409


def test_edit_colour_prompts_and_threshold(client):
    project_id = new_project(client)
    cat = labels(client, project_id)[0]

    edited = client.patch(f"/api/labels/{cat['id']}",
                          json={"color": "#00ff00", "prompts": ["a cat", " a kitten ", ""], "threshold": 0.35}).json()

    assert (edited["color"], edited["prompts"], edited["threshold"]) == ("#00ff00", ["a cat", "a kitten"], 0.35)


def test_reorder_labels(client):
    project_id = new_project(client, ("a", "b", "c"))
    a, b, c = (l["id"] for l in labels(client, project_id))

    client.put(f"/api/projects/{project_id}/labels/order", json={"label_ids": [c, a, b]})

    assert [l["name"] for l in labels(client, project_id)] == ["c", "a", "b"]
    assert client.put(f"/api/projects/{project_id}/labels/order", json={"label_ids": [a, b]}).status_code == 422


# ---------- deleting ----------

def test_unused_label_is_deleted_directly(client):
    project_id = new_project(client)
    dog = labels(client, project_id)[1]
    assert client.delete(f"/api/labels/{dog['id']}").json() == {"deleted_boxes": 0}
    assert [l["name"] for l in labels(client, project_id)] == ["cat"]


def test_deleting_a_used_label_needs_force(client):
    project_id = new_project(client)
    image_id = image_with_box(client, project_id, "cat")
    cat = labels(client, project_id)[0]

    refused = client.delete(f"/api/labels/{cat['id']}")
    assert refused.status_code == 409 and "1 box(es)" in refused.json()["detail"]

    assert client.delete(f"/api/labels/{cat['id']}", params={"force": "true"}).json() == {"deleted_boxes": 1}
    assert client.get(f"/api/images/{image_id}/annotations").json() == []


def test_boxes_must_use_a_label_of_the_project(client):
    project_id = new_project(client)
    image_id = image_with_box(client, project_id, "cat")
    box = {"class_name": "horse", "x": 1, "y": 1, "w": 10, "h": 10}
    assert client.put(f"/api/images/{image_id}/annotations", json={"annotations": [box]}).status_code == 422


# ---------- label sets as files ----------

def test_export_then_import_into_another_project(client):
    source = new_project(client)
    cat = labels(client, source)[0]
    client.patch(f"/api/labels/{cat['id']}", json={"prompts": ["a house cat"], "threshold": 0.3})
    client.patch(f"/api/projects/{source}", json={"ignore_prompts": ["a toy cat"]})
    label_set = client.get(f"/api/projects/{source}/label-set").json()

    target = new_project(client, ("cat",))
    project = client.post(f"/api/projects/{target}/label-set", json=label_set).json()

    assert project["classes"] == ["cat", "dog"]                       # cat updated, dog added
    assert project["labels"][0]["prompts"] == ["a house cat"]
    assert project["ignore_prompts"] == ["a toy cat"]


def test_example_template_imports(client):
    project_id = client.post("/api/projects", json={"name": "Site"}).json()["id"]

    project = client.post(f"/api/projects/{project_id}/label-set", json=json.loads(TEMPLATE.read_text())).json()

    assert "helmet" in project["classes"]
    helmet = next(l for l in project["labels"] if l["name"] == "helmet")
    assert helmet["threshold"] == 0.29 and helmet["prompts"] == []   # plain name, learned threshold


# ---------- prompts ----------

def test_prompts_come_from_labels_and_ignore_list():
    labels_ = [{"name": "Red Cell", "prompts": []}, {"name": "cap", "prompts": ["a baseball cap"]}]
    assert build_prompts(labels_, ["a cap", "a baseball cap"]) == {
        "a cap": None,                       # ignore prompt
        "a baseball cap": "cap",             # a label's prompt wins over the same ignore prompt
        "red cell": "Red Cell",              # no prompt: the label's name is used
    }


# ---------- upgrading an old database ----------

def test_old_database_is_upgraded(tmp_path, monkeypatch):
    """Projects from before labels had a table keep their classes, now as labels."""
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE projects (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, "
                     "classes TEXT NOT NULL DEFAULT '[]', created_at TEXT NOT NULL)")
        conn.execute("INSERT INTO projects (name, classes, created_at) VALUES ('PPE', '[\"helmet\", \"vest\"]', 'x')")
    monkeypatch.setattr(db, "DATA_DIR", tmp_path)
    monkeypatch.setattr(db, "DB_PATH", path)

    db.init_db()
    db.init_db()   # running twice must not add the labels twice

    project = db.get_project(1)
    assert project["classes"] == ["helmet", "vest"]
    assert project["ignore_prompts"] == []
