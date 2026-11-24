"""Database layer: one SQLite file holding projects, images, proposals, annotations and events."""
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("DATA_DIR", PROJECT_ROOT / "data"))
DB_PATH = DATA_DIR / "annotateai.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL,
    classes     TEXT NOT NULL DEFAULT '[]',
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS images (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id  INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    file_name   TEXT NOT NULL,
    width       INTEGER NOT NULL,
    height      INTEGER NOT NULL,
    status      TEXT NOT NULL DEFAULT 'new',
    uploaded_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS proposals (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id    INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    model_name  TEXT NOT NULL,
    class_name  TEXT NOT NULL,
    x REAL NOT NULL, y REAL NOT NULL, w REAL NOT NULL, h REAL NOT NULL,
    score       REAL NOT NULL,
    decision    TEXT NOT NULL DEFAULT 'pending',
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS annotations (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id    INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    class_name  TEXT NOT NULL,
    x REAL NOT NULL, y REAL NOT NULL, w REAL NOT NULL, h REAL NOT NULL,
    polygon     TEXT,
    origin      TEXT NOT NULL DEFAULT 'manual',
    proposal_id INTEGER REFERENCES proposals(id) ON DELETE SET NULL,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id    INTEGER REFERENCES images(id) ON DELETE CASCADE,
    mode        TEXT NOT NULL,
    event_type  TEXT NOT NULL,
    payload     TEXT NOT NULL DEFAULT '{}',
    ts          TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_images_project     ON images(project_id);
CREATE INDEX IF NOT EXISTS idx_annotations_image  ON annotations(image_id);
CREATE INDEX IF NOT EXISTS idx_proposals_image    ON proposals(image_id);
CREATE INDEX IF NOT EXISTS idx_events_image       ON events(image_id);
"""


def now() -> str:
    """Current UTC time as text, with milliseconds for precise timing."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@contextmanager
def get_conn():
    """Open a connection, commit if the block succeeds, roll back if it fails."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Create all tables. Safe to run many times."""
    with get_conn() as conn:
        conn.executescript(SCHEMA)


def create_project(name: str, classes: list[str]) -> int:
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO projects (name, classes, created_at) VALUES (?, ?, ?)",
            (name, json.dumps(classes), now()),
        )
        return cur.lastrowid


def list_projects() -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM projects ORDER BY id").fetchall()
    return [_project_to_dict(row) for row in rows]


def _project_to_dict(row: sqlite3.Row) -> dict:
    project = dict(row)
    project["classes"] = json.loads(project["classes"])
    return project