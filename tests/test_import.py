"""Tests for importing a COCO dataset zip as a new project."""
import io
import json
import zipfile

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import db
from app.main import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DATA_DIR", tmp_path)
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test.db")
    with TestClient(app) as test_client:
        yield test_client


def jpeg(width=200, height=100) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), "teal").save(buffer, format="JPEG")
    return buffer.getvalue()


def make_zip(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buffer.getvalue()


def import_zip(client, data: bytes, filename="data.zip", **form):
    return client.post("/api/projects/import", files={"file": (filename, data, "application/zip")}, data=form)


def test_export_then_import_gives_the_same_boxes(client):
    project_id = client.post("/api/projects", json={"name": "Original", "classes": ["cat", "dog"]}).json()["id"]
    image_id = client.post(f"/api/projects/{project_id}/images",
                           files=[("files", ("a.jpg", jpeg(), "image/jpeg"))]).json()["uploaded"][0]["id"]
    boxes = [{"class_name": "cat", "x": 10, "y": 5, "w": 40, "h": 30},
             {"class_name": "dog", "x": 100, "y": 20, "w": 50, "h": 60}]
    client.put(f"/api/images/{image_id}/annotations", json={"annotations": boxes, "status": "done"})
    exported = client.get(f"/api/projects/{project_id}/export", params={"format": "coco"}).content

    body = import_zip(client, exported, filename="Original_coco.zip").json()

    assert (body["project"]["name"], body["images"], body["boxes"]) == ("Original_coco", 1, 2)
    assert body["project"]["classes"] == ["cat", "dog"]
    new_image = client.get(f"/api/projects/{body['project']['id']}/images").json()[0]
    assert new_image["status"] == "done"
    back = client.get(f"/api/images/{new_image['id']}/annotations").json()
    assert [(b["class_name"], b["x"], b["y"], b["w"], b["h"]) for b in back] == [
        ("cat", 10, 5, 40, 30), ("dog", 100, 20, 50, 60)]


def test_roboflow_style_layout(client):
    # Another tool's export: annotation file in a subfolder with another name, an unused
    # parent category with id 0, and the image in the same subfolder.
    coco = {"images": [{"id": 7, "file_name": "pic.jpg", "width": 200, "height": 100}],
            "annotations": [{"id": 1, "image_id": 7, "category_id": 1, "bbox": [1, 2, 30, 40],
                             "segmentation": [[1, 2, 31, 2, 31, 42]]}],
            "categories": [{"id": 0, "name": "objects", "supercategory": "none"},
                           {"id": 1, "name": "Helmet", "supercategory": "objects"}]}
    data = make_zip({"train/_annotations.coco.json": json.dumps(coco), "train/pic.jpg": jpeg()})

    body = import_zip(client, data, filename="ppe.zip").json()

    assert body["project"]["classes"] == ["Helmet"]          # the unused parent category is left out
    image = client.get(f"/api/projects/{body['project']['id']}/images").json()[0]
    box = client.get(f"/api/images/{image['id']}/annotations").json()[0]
    assert box["class_name"] == "Helmet" and box["polygon"] == [[1, 2], [31, 2], [31, 42]]


def test_project_name_can_be_given(client):
    coco = {"images": [{"id": 1, "file_name": "a.jpg", "width": 200, "height": 100}], "annotations": [],
            "categories": [{"id": 1, "name": "car"}]}
    body = import_zip(client, make_zip({"annotations.json": json.dumps(coco), "images/a.jpg": jpeg()}),
                      filename="x.zip", name="Street scenes").json()
    assert body["project"]["name"] == "Street scenes"
    # No boxes at all: an unlabelled dataset, so the images wait to be labelled.
    assert client.get(f"/api/projects/{body['project']['id']}/images").json()[0]["status"] == "new"


def test_missing_images_are_reported_not_fatal(client):
    coco = {"images": [{"id": 1, "file_name": "a.jpg"}, {"id": 2, "file_name": "gone.jpg"}],
            "annotations": [], "categories": [{"id": 1, "name": "car"}]}
    body = import_zip(client, make_zip({"annotations.json": json.dumps(coco), "a.jpg": jpeg()})).json()
    assert body["images"] == 1
    assert body["skipped"] == [{"file_name": "gone.jpg", "reason": "image file missing from the zip"}]


@pytest.mark.parametrize("data, message", [
    (b"not a zip", "Not a valid zip file"),
    (make_zip({"readme.txt": b"hello"}), "No COCO annotation file"),
    (make_zip({"annotations.json": json.dumps({"images": [{"id": 1, "file_name": "a.jpg"}],
                                               "categories": [{"id": 1, "name": "x"}]})}),
     "None of the images could be imported"),
])
def test_unusable_zips_are_refused_with_a_reason(client, data, message):
    response = import_zip(client, data)
    assert response.status_code == 422 and message in response.json()["detail"]
    assert client.get("/api/projects").json() == []          # no half-made project is left behind


def test_box_scaled_when_a_huge_image_is_shrunk(client):
    big = io.BytesIO()
    Image.new("L", (12_000, 100)).save(big, format="PNG")
    coco = {"images": [{"id": 1, "file_name": "pano.png", "width": 12_000, "height": 100}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [6000, 0, 1200, 50]}],
            "categories": [{"id": 1, "name": "house"}]}
    body = import_zip(client, make_zip({"annotations.json": json.dumps(coco), "pano.png": big.getvalue()})).json()
    image = client.get(f"/api/projects/{body['project']['id']}/images").json()[0]
    box = client.get(f"/api/images/{image['id']}/annotations").json()[0]
    assert image["width"] == 10_000
    assert (round(box["x"]), round(box["w"])) == (5000, 1000)   # scaled with the image


def test_labels_without_boxes_are_kept(client):
    # A project's label set must survive export and import, also labels no box uses yet.
    project_id = client.post("/api/projects", json={"name": "P", "classes": ["cat", "dog", "bird"]}).json()["id"]
    image_id = client.post(f"/api/projects/{project_id}/images",
                           files=[("files", ("a.jpg", jpeg(), "image/jpeg"))]).json()["uploaded"][0]["id"]
    client.put(f"/api/images/{image_id}/annotations",
               json={"annotations": [{"class_name": "cat", "x": 1, "y": 1, "w": 9, "h": 9}], "status": "done"})
    exported = client.get(f"/api/projects/{project_id}/export", params={"format": "coco"}).content

    assert import_zip(client, exported).json()["project"]["classes"] == ["cat", "dog", "bird"]
