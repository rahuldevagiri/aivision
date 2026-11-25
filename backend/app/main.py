"""HTTP API. Each decorated function below is one URL the browser can call."""
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app import db, storage
from app.schemas import AnnotationsSave, EventIn, ProjectCreate

BOX_TOLERANCE_PX = 1.0
STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    yield


app = FastAPI(title="AnnotateAI", lifespan=lifespan)


def require_project(project_id: int) -> dict:
    project = db.get_project(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found")
    return project


def require_image(image_id: int) -> dict:
    image = db.get_image(image_id)
    if image is None:
        raise HTTPException(status_code=404, detail="Image not found")
    return image


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


# ---------- projects ----------

@app.post("/api/projects", status_code=201)
def create_project(body: ProjectCreate) -> dict:
    project_id = db.create_project(body.name, body.classes)
    return db.get_project(project_id)


@app.get("/api/projects")
def list_projects() -> list[dict]:
    return db.list_projects()


# ---------- images ----------

@app.post("/api/projects/{project_id}/images", status_code=201)
async def upload_images(project_id: int, files: list[UploadFile] = File(...)) -> dict:
    require_project(project_id)
    existing_names = {image["file_name"] for image in db.list_images(project_id)}
    uploaded, skipped = [], []

    for upload in files:
        # Path(...).name drops any folders in the name, so "../../x.jpg" becomes "x.jpg".
        file_name = Path(upload.filename or "").name
        if Path(file_name).suffix.lower() not in storage.ALLOWED_SUFFIXES:
            skipped.append({"file_name": file_name, "reason": "unsupported file type"})
            continue
        if file_name in existing_names:
            skipped.append({"file_name": file_name, "reason": "duplicate file name"})
            continue
        try:
            data, width, height = storage.prepare_image(await upload.read())
        except ValueError:
            skipped.append({"file_name": file_name, "reason": "not a valid image"})
            continue

        image_id = db.add_image(project_id, file_name, width, height)
        try:
            storage.image_path(image_id, file_name).write_bytes(data)
        except OSError:
            db.delete_image(image_id)
            raise
        existing_names.add(file_name)
        uploaded.append(db.get_image(image_id))

    return {"uploaded": uploaded, "skipped": skipped}


@app.get("/api/projects/{project_id}/images")
def list_images(project_id: int) -> list[dict]:
    require_project(project_id)
    return db.list_images(project_id)


@app.get("/api/images/{image_id}")
def get_image(image_id: int) -> dict:
    return require_image(image_id)


@app.get("/api/images/{image_id}/file")
def get_image_file(image_id: int) -> FileResponse:
    image = require_image(image_id)
    return FileResponse(storage.image_path(image_id, image["file_name"]))


# ---------- annotations ----------

@app.get("/api/images/{image_id}/annotations")
def get_annotations(image_id: int) -> list[dict]:
    require_image(image_id)
    return db.list_annotations(image_id)


@app.put("/api/images/{image_id}/annotations")
def save_annotations(image_id: int, body: AnnotationsSave) -> list[dict]:
    image = require_image(image_id)
    project = require_project(image["project_id"])

    for a in body.annotations:
        if a.class_name not in project["classes"]:
            raise HTTPException(422, f"Unknown class '{a.class_name}'")
        if (a.x + a.w > image["width"] + BOX_TOLERANCE_PX
                or a.y + a.h > image["height"] + BOX_TOLERANCE_PX):
            raise HTTPException(422, "Box lies outside the image")

    try:
        db.replace_annotations(image_id, [a.model_dump() for a in body.annotations], body.status)
    except sqlite3.IntegrityError:
        raise HTTPException(422, "proposal_id does not match an existing proposal")
    return db.list_annotations(image_id)


# ---------- events ----------

@app.post("/api/events", status_code=201)
def log_event(body: EventIn) -> dict:
    if body.image_id is not None:
        require_image(body.image_id)
    event_id = db.log_event(body.image_id, body.mode, body.event_type, body.payload)
    return {"id": event_id}


# ---------- web page ----------

# Mounted last on purpose: any URL not matched by an /api route above
# falls through to the files in static/ (index.html, app.js, canvas.js, styles.css).
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
