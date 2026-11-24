import pytest

from app import db


@pytest.fixture
def temp_db(tmp_path, monkeypatch):
    """Point the database at a throwaway folder so tests never touch real data."""
    monkeypatch.setattr(db, "DATA_DIR", tmp_path)
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test.db")
    db.init_db()


def test_create_and_list_projects(temp_db):
    project_id = db.create_project("PPE", ["helmet", "vest", "person"])

    projects = db.list_projects()

    assert len(projects) == 1
    assert projects[0]["id"] == project_id
    assert projects[0]["classes"] == ["helmet", "vest", "person"]


def test_deleting_image_removes_its_annotations(temp_db):
    project_id = db.create_project("PPE", ["helmet"])
    with db.get_conn() as conn:
        image_id = conn.execute(
            "INSERT INTO images (project_id, file_name, width, height, uploaded_at) "
            "VALUES (?, 'a.jpg', 640, 480, ?)",
            (project_id, db.now()),
        ).lastrowid
        conn.execute(
            "INSERT INTO annotations (image_id, class_name, x, y, w, h, created_at, updated_at) "
            "VALUES (?, 'helmet', 10, 20, 30, 40, ?, ?)",
            (image_id, db.now(), db.now()),
        )

    with db.get_conn() as conn:
        conn.execute("DELETE FROM images WHERE id = ?", (image_id,))
        remaining = conn.execute("SELECT COUNT(*) FROM annotations").fetchone()[0]

    assert remaining == 0