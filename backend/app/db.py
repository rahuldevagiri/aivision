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

def get_project(project_id: int) -> dict | None:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
    return _project_to_dict(row) if row else None


# ---------- images ----------

def add_image(project_id: int, file_name: str, width: int, height: int) -> int:
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO images (project_id, file_name, width, height, uploaded_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (project_id, file_name, width, height, now()),
        )
        return cur.lastrowid


def delete_image(image_id: int) -> None:
    with get_conn() as conn:
        conn.execute("DELETE FROM images WHERE id = ?", (image_id,))


def get_image(image_id: int) -> dict | None:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM images WHERE id = ?", (image_id,)).fetchone()
    return dict(row) if row else None


def list_images(project_id: int) -> list[dict]:
    """All images of a project, each with the number of boxes it has."""
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT images.*, "
            "  (SELECT COUNT(*) FROM annotations WHERE annotations.image_id = images.id) "
            "  AS annotation_count "
            "FROM images WHERE project_id = ? ORDER BY id",
            (project_id,),
        ).fetchall()
    return [dict(row) for row in rows]


# ---------- annotations ----------

def list_annotations(image_id: int) -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM annotations WHERE image_id = ? ORDER BY id", (image_id,)
        ).fetchall()
    annotations = []
    for row in rows:
        annotation = dict(row)
        if annotation["polygon"] is not None:
            annotation["polygon"] = json.loads(annotation["polygon"])
        annotations.append(annotation)
    return annotations


def set_image_status(image_id: int, status: str) -> None:
    with get_conn() as conn:
        conn.execute("UPDATE images SET status = ? WHERE id = ?", (status, image_id))


def replace_annotations(image_id: int, annotations: list[dict], status: str,
                        rejected_proposal_ids: list[int] = ()) -> None:
    """Swap all boxes of one image for a new set, in a single transaction."""
    timestamp = now()
    with get_conn() as conn:
        conn.execute("DELETE FROM annotations WHERE image_id = ?", (image_id,))
        for a in annotations:
            polygon = json.dumps(a["polygon"]) if a.get("polygon") else None
            conn.execute(
                "INSERT INTO annotations (image_id, class_name, x, y, w, h, polygon, "
                "origin, proposal_id, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (image_id, a["class_name"], a["x"], a["y"], a["w"], a["h"], polygon,
                 a.get("origin", "manual"), a.get("proposal_id"), timestamp, timestamp),
            )
        conn.execute("UPDATE images SET status = ? WHERE id = ?", (status, image_id))
        resolve_proposal_decisions(conn, image_id, status, set(rejected_proposal_ids))


# ---------- proposals ----------

# A kept proposal counts as "accepted" if its box moved less than this (image pixels).
UNCHANGED_TOLERANCE_PX = 0.5


def replace_pending_proposals(image_id: int, model_name: str, detections: list[dict]) -> list[dict]:
    """Store new AI proposals for an image. Older proposals still pending are dropped first,
    so asking the AI twice does not pile up duplicates. Decided proposals are kept as history."""
    timestamp = now()
    with get_conn() as conn:
        conn.execute("DELETE FROM proposals WHERE image_id = ? AND decision = 'pending'", (image_id,))
        for d in detections:
            conn.execute(
                "INSERT INTO proposals (image_id, model_name, class_name, x, y, w, h, score, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (image_id, model_name, d["class_name"], round(d["x"], 2), round(d["y"], 2),
                 round(d["w"], 2), round(d["h"], 2), round(d["score"], 4), timestamp),
            )
        rows = conn.execute(
            "SELECT * FROM proposals WHERE image_id = ? AND decision = 'pending' ORDER BY score DESC",
            (image_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def list_proposals(image_id: int) -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM proposals WHERE image_id = ? ORDER BY id", (image_id,)
        ).fetchall()
    return [dict(row) for row in rows]


def resolve_proposal_decisions(conn: sqlite3.Connection, image_id: int, status: str = "done",
                               rejected_ids: set[int] = frozenset()) -> None:
    """After a save, decide what happened to each proposal of this image:
       accepted - an annotation uses it with the same class and box
       edited   - an annotation uses it, but the class or box was changed
       rejected - the user rejected it, or the image is done and nothing uses it
       pending  - the image is still in progress and the user has not decided yet
    Runs inside the caller's transaction, so boxes and decisions are saved together."""
    proposals = conn.execute("SELECT * FROM proposals WHERE image_id = ?", (image_id,)).fetchall()
    used = {row["proposal_id"]: row for row in conn.execute(
        "SELECT * FROM annotations WHERE image_id = ? AND proposal_id IS NOT NULL", (image_id,))}
    for p in proposals:
        a = used.get(p["id"])
        if a is None:
            # Leaving an image half-reviewed must not throw its suggestions away.
            decision = "rejected" if p["id"] in rejected_ids or status == "done" else "pending"
        elif a["class_name"] == p["class_name"] and all(
                abs(a[k] - p[k]) <= UNCHANGED_TOLERANCE_PX for k in ("x", "y", "w", "h")):
            decision = "accepted"
        else:
            decision = "edited"
        conn.execute("UPDATE proposals SET decision = ? WHERE id = ?", (decision, p["id"]))


# ---------- events ----------

def log_event(image_id: int | None, mode: str, event_type: str, payload: dict) -> int:
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO events (image_id, mode, event_type, payload, ts) VALUES (?, ?, ?, ?, ?)",
            (image_id, mode, event_type, json.dumps(payload), now()),
        )
        return cur.lastrowid
