from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import db
from app.main import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    """A test browser talking to the API, backed by a throwaway data folder."""
    monkeypatch.setattr(db, "DATA_DIR", tmp_path)
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test.db")
    with TestClient(app) as test_client:
        yield test_client


def make_png(width: int, height: int) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (width, height), "orange").save(buffer, format="PNG")
    return buffer.getvalue()


def create_project(client) -> int:
    response = client.post("/api/projects", json={"name": "PPE", "classes": ["helmet", "vest"]})
    assert response.status_code == 201
    return response.json()["id"]


def upload_one(client, project_id: int, name="site.png", width=640, height=480) -> int:
    files = [("files", (name, make_png(width, height), "image/png"))]
    response = client.post(f"/api/projects/{project_id}/images", files=files)
    assert response.status_code == 201
    return response.json()["uploaded"][0]["id"]


def test_health(client):
    assert client.get("/api/health").json() == {"status": "ok"}


def test_create_and_list_projects(client):
    create_project(client)
    projects = client.get("/api/projects").json()
    assert [p["name"] for p in projects] == ["PPE"]


def test_duplicate_class_names_are_rejected(client):
    response = client.post("/api/projects", json={"name": "X", "classes": ["a", "a"]})
    assert response.status_code == 422


def test_upload_stores_size_and_serves_file(client):
    project_id = create_project(client)
    image_id = upload_one(client, project_id, width=640, height=480)

    image = client.get(f"/api/images/{image_id}").json()
    assert (image["width"], image["height"], image["status"]) == (640, 480, "new")

    file_response = client.get(f"/api/images/{image_id}/file")
    assert file_response.status_code == 200
    assert Image.open(BytesIO(file_response.content)).size == (640, 480)


def test_upload_skips_bad_and_duplicate_files(client):
    project_id = create_project(client)
    files = [
        ("files", ("a.png", make_png(10, 10), "image/png")),
        ("files", ("a.png", make_png(10, 10), "image/png")),
        ("files", ("notes.txt", b"hello", "text/plain")),
        ("files", ("fake.jpg", b"not really a jpeg", "image/jpeg")),
    ]
    body = client.post(f"/api/projects/{project_id}/images", files=files).json()

    assert [u["file_name"] for u in body["uploaded"]] == ["a.png"]
    assert [s["reason"] for s in body["skipped"]] == [
        "duplicate file name", "unsupported file type", "not a valid image",
    ]


def test_save_and_load_annotations(client):
    project_id = create_project(client)
    image_id = upload_one(client, project_id)
    boxes = [{"class_name": "helmet", "x": 10, "y": 20, "w": 30, "h": 40}]

    response = client.put(f"/api/images/{image_id}/annotations", json={"annotations": boxes})
    assert response.status_code == 200

    saved = client.get(f"/api/images/{image_id}/annotations").json()
    assert len(saved) == 1
    assert saved[0]["class_name"] == "helmet"
    assert client.get(f"/api/images/{image_id}").json()["status"] == "done"

    listing = client.get(f"/api/projects/{project_id}/images").json()
    assert listing[0]["annotation_count"] == 1


def test_saving_replaces_previous_boxes(client):
    project_id = create_project(client)
    image_id = upload_one(client, project_id)
    url = f"/api/images/{image_id}/annotations"
    helmet = {"class_name": "helmet", "x": 1, "y": 1, "w": 5, "h": 5}
    vest = {"class_name": "vest", "x": 1, "y": 1, "w": 5, "h": 5}

    client.put(url, json={"annotations": [helmet, helmet, helmet]})
    client.put(url, json={"annotations": [vest]})

    saved = client.get(url).json()
    assert [a["class_name"] for a in saved] == ["vest"]


@pytest.mark.parametrize("box", [
    {"class_name": "cone", "x": 0, "y": 0, "w": 10, "h": 10},       # class not in project
    {"class_name": "helmet", "x": 600, "y": 0, "w": 100, "h": 10},  # runs off the right edge
    {"class_name": "helmet", "x": 0, "y": 0, "w": 0, "h": 10},      # zero width
])
def test_invalid_boxes_are_rejected(client, box):
    project_id = create_project(client)
    image_id = upload_one(client, project_id, width=640, height=480)
    response = client.put(f"/api/images/{image_id}/annotations", json={"annotations": [box]})
    assert response.status_code == 422


def test_log_event(client):
    project_id = create_project(client)
    image_id = upload_one(client, project_id)
    event = {"image_id": image_id, "mode": "manual", "event_type": "image_opened"}

    response = client.post("/api/events", json=event)

    assert response.status_code == 201
    with db.get_conn() as conn:
        row = conn.execute("SELECT mode, event_type FROM events").fetchone()
    assert tuple(row) == ("manual", "image_opened")


def test_missing_project_returns_404(client):
    assert client.get("/api/projects/999/images").status_code == 404


def test_sideways_phone_photo_is_rotated_upright(client):
    """EXIF orientation 6 means: the camera stored it sideways, rotate 90 degrees to view."""
    image = Image.new("RGB", (640, 480), "blue")
    exif = image.getexif()
    exif[0x0112] = 6
    buffer = BytesIO()
    image.save(buffer, format="JPEG", exif=exif)
    project_id = create_project(client)
    files = [("files", ("phone.jpg", buffer.getvalue(), "image/jpeg"))]

    uploaded = client.post(f"/api/projects/{project_id}/images", files=files).json()["uploaded"][0]

    assert (uploaded["width"], uploaded["height"]) == (480, 640)


def test_web_page_is_served(client):
    page = client.get("/")
    assert page.status_code == 200
    assert "AnnotateAI" in page.text
    assert client.get("/canvas.js").status_code == 200
    assert client.get("/api/health").json() == {"status": "ok"}   # API still wins over static files


def test_page_files_are_rechecked_by_the_browser(client):
    # Otherwise a browser may keep running an old app.js after an update.
    for path in ("/", "/app.js", "/labels.js"):
        assert client.get(path).headers["cache-control"] == "no-cache"
