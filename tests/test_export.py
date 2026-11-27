"""Tests for the COCO, YOLO and Pascal VOC exports.

The key check: each format is converted back to pixels and must give the boxes we saved.
"""
import json
import xml.etree.ElementTree as ET
import zipfile
from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import db
from app.export import build_coco, unique_names, voc_xml, yolo_lines
from app.main import app

CLASSES = ["helmet", "vest", "person"]
IMAGE = {"id": 7, "file_name": "site.jpg", "width": 640, "height": 480}
BOXES = [
    {"class_name": "helmet", "x": 100.5, "y": 50.25, "w": 40, "h": 30, "polygon": None},
    {"class_name": "person", "x": 80, "y": 40, "w": 120, "h": 300, "polygon": None},
]


# ---------- the format functions ----------

def test_coco_boxes_and_category_ids():
    project = {"name": "PPE", "classes": CLASSES}

    coco = build_coco(project, [IMAGE], {7: BOXES}, {7: "site.jpg"})

    assert [c["id"] for c in coco["categories"]] == [1, 2, 3]   # COCO counts classes from 1
    assert coco["images"] == [{"id": 7, "file_name": "site.jpg", "width": 640, "height": 480}]
    helmet, person = coco["annotations"]
    assert helmet["bbox"] == [100.5, 50.25, 40, 30]
    assert helmet["category_id"] == 1 and person["category_id"] == 3
    assert helmet["area"] == 1200
    assert [a["id"] for a in coco["annotations"]] == [1, 2]


def test_coco_writes_polygons_as_flat_lists():
    box = {**BOXES[0], "polygon": [[100, 50], [140, 50], [120, 80]]}
    coco = build_coco({"name": "P", "classes": CLASSES}, [IMAGE], {7: [box]}, {7: "site.jpg"})
    assert coco["annotations"][0]["segmentation"] == [[100, 50, 140, 50, 120, 80]]


def test_yolo_round_trip_gives_the_same_pixels():
    lines = yolo_lines(IMAGE, BOXES, CLASSES).splitlines()

    assert lines[0].split()[0] == "0" and lines[1].split()[0] == "2"   # YOLO counts classes from 0
    for line, box in zip(lines, BOXES):
        _, cx, cy, w, h = map(float, line.split())
        assert 0 <= min(cx, cy, w, h) and max(cx, cy, w, h) <= 1
        # Back to pixels: undo the division by image size and the centre shift.
        assert (cx - w / 2) * 640 == pytest.approx(box["x"], abs=1e-3)
        assert (cy - h / 2) * 480 == pytest.approx(box["y"], abs=1e-3)
        assert w * 640 == pytest.approx(box["w"], abs=1e-3)
        assert h * 480 == pytest.approx(box["h"], abs=1e-3)


def test_yolo_file_is_empty_for_an_image_without_boxes():
    # An empty label file is how YOLO says "nothing here", which is useful training data.
    assert yolo_lines(IMAGE, [], CLASSES) == ""


def test_voc_corners_count_pixels_from_one():
    root = ET.fromstring(voc_xml(IMAGE, "site.jpg", [BOXES[1]]))

    assert root.findtext("filename") == "site.jpg"
    assert root.findtext("size/width") == "640"
    obj = root.find("object")
    assert obj.findtext("name") == "person"
    box = {tag: int(obj.findtext(f"bndbox/{tag}")) for tag in ("xmin", "ymin", "xmax", "ymax")}
    assert box == {"xmin": 81, "ymin": 41, "xmax": 200, "ymax": 340}
    assert box["xmax"] - box["xmin"] + 1 == 120   # both end pixels count


def test_boxes_slightly_outside_the_image_are_clamped():
    # The API accepts 1 px of slack; exported files must stay inside the image.
    box = {"class_name": "helmet", "x": 630, "y": 470, "w": 10.8, "h": 10.6, "polygon": None}
    _, cx, cy, w, h = map(float, yolo_lines(IMAGE, [box], CLASSES).split())
    assert cx + w / 2 == pytest.approx(1.0) and cy + h / 2 == pytest.approx(1.0)


def test_unique_names_when_two_images_share_a_stem():
    images = [{"id": 1, "file_name": "a.jpg"}, {"id": 2, "file_name": "a.png"}, {"id": 3, "file_name": "b.jpg"}]
    assert unique_names(images) == {1: "a.jpg", 2: "2_a.png", 3: "b.jpg"}


# ---------- the API ----------

@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DATA_DIR", tmp_path)
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test.db")
    with TestClient(app) as test_client:
        yield test_client


def png(width=640, height=480) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (width, height), "gray").save(buffer, format="PNG")
    return buffer.getvalue()


def project_with_two_images(client) -> int:
    """One image saved as done with two boxes, one still in progress."""
    project_id = client.post("/api/projects", json={"name": "My PPE!", "classes": CLASSES}).json()["id"]
    files = [("files", ("done.png", png(), "image/png")), ("files", ("todo.png", png(), "image/png"))]
    done, todo = client.post(f"/api/projects/{project_id}/images", files=files).json()["uploaded"]
    boxes = [{k: b[k] for k in ("class_name", "x", "y", "w", "h")} for b in BOXES]
    client.put(f"/api/images/{done['id']}/annotations", json={"annotations": boxes, "status": "done"})
    client.put(f"/api/images/{todo['id']}/annotations", json={"annotations": boxes[:1], "status": "in_progress"})
    return project_id


def download(client, project_id, fmt, **params) -> zipfile.ZipFile:
    response = client.get(f"/api/projects/{project_id}/export", params={"format": fmt, **params})
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "application/zip"
    assert f"My_PPE_{fmt}.zip" in response.headers["content-disposition"]
    return zipfile.ZipFile(BytesIO(response.content))


def test_coco_export_contains_only_finished_images(client):
    project_id = project_with_two_images(client)

    z = download(client, project_id, "coco")

    assert sorted(z.namelist()) == ["README.txt", "annotations.json", "images/done.png"]
    coco = json.loads(z.read("annotations.json"))
    assert len(coco["images"]) == 1 and len(coco["annotations"]) == 2
    Image.open(BytesIO(z.read("images/done.png"))).verify()   # the image survived the zip


def test_export_everything_when_asked(client):
    project_id = project_with_two_images(client)
    z = download(client, project_id, "coco", only_done="false")
    assert len(json.loads(z.read("annotations.json"))["images"]) == 2


def test_yolo_export_layout(client):
    project_id = project_with_two_images(client)

    z = download(client, project_id, "yolo")

    assert sorted(z.namelist()) == ["README.txt", "classes.txt", "data.yaml", "images/done.png", "labels/done.txt"]
    assert z.read("classes.txt").decode().split() == CLASSES
    assert "nc: 3" in z.read("data.yaml").decode()
    assert len(z.read("labels/done.txt").decode().splitlines()) == 2


def test_voc_export_layout(client):
    project_id = project_with_two_images(client)

    z = download(client, project_id, "voc")

    assert sorted(z.namelist()) == ["Annotations/done.xml", "ImageSets/Main/default.txt",
                                    "JPEGImages/done.png", "README.txt", "labels.txt"]
    root = ET.fromstring(z.read("Annotations/done.xml"))
    assert [o.findtext("name") for o in root.iter("object")] == ["helmet", "person"]


def test_export_without_finished_images_is_refused(client):
    project_id = client.post("/api/projects", json={"name": "Empty", "classes": ["a"]}).json()["id"]
    response = client.get(f"/api/projects/{project_id}/export")
    assert response.status_code == 422
    assert "No finished images" in response.json()["detail"]


def test_unknown_format_is_refused(client):
    project_id = project_with_two_images(client)
    assert client.get(f"/api/projects/{project_id}/export", params={"format": "csv"}).status_code == 422
