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
    classes     TEXT NOT NULL DEFAULT '[]',   -- old versions only; labels now live in their own table
    ignore_prompts TEXT NOT NULL DEFAULT '[]', -- look-alikes the model should NOT report, e.g. "a cap"
    model       TEXT,                         -- trained model used for suggestions; NULL = OWLv2 (zero-shot)
    created_at  TEXT NOT NULL
);

-- The user's own label set for a project. Nothing about labels lives in the code.
CREATE TABLE IF NOT EXISTS labels (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id  INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    name        TEXT NOT NULL,
    color       TEXT NOT NULL,
    prompts     TEXT NOT NULL DEFAULT '[]',   -- text the model is asked for; empty = "a <name>"
    threshold   REAL NOT NULL DEFAULT 0.2,    -- suggestions below this score are hidden (OWLv2)
    model_thresholds TEXT NOT NULL DEFAULT '{}', -- the same per trained model: {"model name": 0.55}
    position    INTEGER NOT NULL DEFAULT 0,   -- order in the list, and the number key 1-9
    UNIQUE (project_id, name)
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

CREATE INDEX IF NOT EXISTS idx_labels_project     ON labels(project_id);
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


# Default label colours, picked in order. Users can change any of them.
PALETTE = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4",
           "#f032e6", "#9a6324", "#808000", "#469990", "#000075", "#ffe119"]


def init_db() -> None:
    """Create all tables. Safe to run many times. Also upgrades databases from older versions."""
    with get_conn() as conn:
        conn.executescript(SCHEMA)
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(projects)")}
        if "ignore_prompts" not in columns:
            conn.execute("ALTER TABLE projects ADD COLUMN ignore_prompts TEXT NOT NULL DEFAULT '[]'")
        if "model" not in columns:
            conn.execute("ALTER TABLE projects ADD COLUMN model TEXT")
        if "model_thresholds" not in {row["name"] for row in conn.execute("PRAGMA table_info(labels)")}:
            conn.execute("ALTER TABLE labels ADD COLUMN model_thresholds TEXT NOT NULL DEFAULT '{}'")
        # Older versions kept a project's classes as a JSON list in projects.classes.
        # Turn them into label rows once; the column itself is no longer used.
        for project in conn.execute(
                "SELECT * FROM projects WHERE id NOT IN (SELECT project_id FROM labels)").fetchall():
            for name in json.loads(project["classes"] or "[]"):
                _insert_label(conn, project["id"], name)


def create_project(name: str, label_names: list[str]) -> int:
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO projects (name, classes, created_at) VALUES (?, '[]', ?)", (name, now()))
        for label_name in label_names:
            _insert_label(conn, cur.lastrowid, label_name)
        return cur.lastrowid


def list_projects() -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM projects ORDER BY id").fetchall()
        return [_project_to_dict(conn, row) for row in rows]


def _project_to_dict(conn: sqlite3.Connection, row: sqlite3.Row) -> dict:
    project = dict(row)
    project.pop("classes")   # old column, replaced by the labels table
    project["ignore_prompts"] = json.loads(project["ignore_prompts"])
    project["labels"] = _labels(conn, project["id"])
    # Label names in order: what annotations, exports and validation use.
    project["classes"] = [label["name"] for label in project["labels"]]
    return project


def delete_project(project_id: int) -> None:
    """Remove a project with its labels, images, boxes and suggestions (ON DELETE CASCADE)."""
    with get_conn() as conn:
        conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))


def get_project(project_id: int) -> dict | None:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        return _project_to_dict(conn, row) if row else None


# Marks "leave unchanged", because None is a real value for the model (None = OWLv2).
UNCHANGED = object()


def update_project(project_id: int, name: str | None = None, ignore_prompts: list[str] | None = None,
                   model=UNCHANGED) -> None:
    with get_conn() as conn:
        if model is not UNCHANGED:
            conn.execute("UPDATE projects SET model = ? WHERE id = ?", (model, project_id))
        if name is not None:
            conn.execute("UPDATE projects SET name = ? WHERE id = ?", (name, project_id))
        if ignore_prompts is not None:
            conn.execute("UPDATE projects SET ignore_prompts = ? WHERE id = ?",
                         (json.dumps(ignore_prompts), project_id))


# ---------- labels ----------

def _labels(conn: sqlite3.Connection, project_id: int) -> list[dict]:
    rows = conn.execute("SELECT * FROM labels WHERE project_id = ? ORDER BY position, id", (project_id,))
    labels = []
    for row in rows:
        labels.append(_label_to_dict(row))
    return labels


def _label_to_dict(row: sqlite3.Row) -> dict:
    label = dict(row)
    label["prompts"] = json.loads(label["prompts"])
    label["model_thresholds"] = json.loads(label["model_thresholds"])
    return label


def _insert_label(conn: sqlite3.Connection, project_id: int, name: str, color: str | None = None,
                  prompts: list[str] = (), threshold: float = 0.2) -> int:
    count = conn.execute("SELECT COUNT(*) FROM labels WHERE project_id = ?", (project_id,)).fetchone()[0]
    position = conn.execute("SELECT COALESCE(MAX(position) + 1, 0) FROM labels WHERE project_id = ?",
                            (project_id,)).fetchone()[0]
    cur = conn.execute(
        "INSERT INTO labels (project_id, name, color, prompts, threshold, position) VALUES (?, ?, ?, ?, ?, ?)",
        (project_id, name, color or PALETTE[count % len(PALETTE)], json.dumps(list(prompts)), threshold, position))
    return cur.lastrowid


def list_labels(project_id: int) -> list[dict]:
    with get_conn() as conn:
        return _labels(conn, project_id)


def get_label(label_id: int) -> dict | None:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM labels WHERE id = ?", (label_id,)).fetchone()
    return _label_to_dict(row) if row else None


def add_label(project_id: int, name: str, color: str | None = None,
              prompts: list[str] = (), threshold: float = 0.2) -> int:
    with get_conn() as conn:
        return _insert_label(conn, project_id, name, color, prompts, threshold)


def update_label(label_id: int, model: str | None = None, **changes) -> None:
    """Change any of name, color, prompts, threshold.

    The threshold belongs to a model: model=None sets OWLv2's, a model name sets that
    trained model's (their scores differ too much to share one threshold).

    Boxes and suggestions store the label's name, so a rename updates them too,
    in the same transaction: no box is ever left pointing to a name that no longer exists.
    """
    with get_conn() as conn:
        old = conn.execute("SELECT * FROM labels WHERE id = ?", (label_id,)).fetchone()
        for column in ("name", "color"):
            if changes.get(column) is not None:
                conn.execute(f"UPDATE labels SET {column} = ? WHERE id = ?", (changes[column], label_id))
        if changes.get("threshold") is not None:
            if model is None:
                conn.execute("UPDATE labels SET threshold = ? WHERE id = ?", (changes["threshold"], label_id))
            else:
                per_model = json.loads(old["model_thresholds"]) | {model: changes["threshold"]}
                conn.execute("UPDATE labels SET model_thresholds = ? WHERE id = ?", (json.dumps(per_model), label_id))
        if changes.get("prompts") is not None:
            conn.execute("UPDATE labels SET prompts = ? WHERE id = ?", (json.dumps(changes["prompts"]), label_id))
        new_name = changes.get("name")
        if new_name is not None and new_name != old["name"]:
            for table in ("annotations", "proposals"):
                conn.execute(
                    f"UPDATE {table} SET class_name = ? WHERE class_name = ? AND image_id IN "
                    "(SELECT id FROM images WHERE project_id = ?)", (new_name, old["name"], old["project_id"]))


def count_label_usage(label: dict) -> int:
    """How many boxes use this label."""
    with get_conn() as conn:
        return conn.execute(
            "SELECT COUNT(*) FROM annotations WHERE class_name = ? AND image_id IN "
            "(SELECT id FROM images WHERE project_id = ?)", (label["name"], label["project_id"])).fetchone()[0]


def delete_label(label: dict) -> int:
    """Delete a label together with its boxes and suggestions. Returns the number of boxes removed."""
    with get_conn() as conn:
        removed = 0
        for table in ("annotations", "proposals"):
            cur = conn.execute(
                f"DELETE FROM {table} WHERE class_name = ? AND image_id IN "
                "(SELECT id FROM images WHERE project_id = ?)", (label["name"], label["project_id"]))
            if table == "annotations":
                removed = cur.rowcount
        conn.execute("DELETE FROM labels WHERE id = ?", (label["id"],))
        return removed


def reorder_labels(project_id: int, label_ids: list[int]) -> None:
    with get_conn() as conn:
        for position, label_id in enumerate(label_ids):
            conn.execute("UPDATE labels SET position = ? WHERE id = ? AND project_id = ?",
                         (position, label_id, project_id))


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
    """All images of a project, each with its number of boxes and of suggestions waiting for review."""
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT images.*, "
            "  (SELECT COUNT(*) FROM annotations WHERE annotations.image_id = images.id) "
            "  AS annotation_count, "
            "  (SELECT COUNT(*) FROM proposals WHERE proposals.image_id = images.id "
            "   AND proposals.decision = 'pending') AS pending_count "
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
