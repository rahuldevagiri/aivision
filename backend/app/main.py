"""HTTP API. Each decorated function below is one URL the browser can call."""
import os
import re
import sqlite3
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from starlette.background import BackgroundTask

from app import db, export, storage
from app.autolabel import AutoLabelJob
from app.models.owlv2 import Owlv2Detector, prompts_for_classes
from app.schemas import AnnotationsSave, AutoLabelRequest, EventIn, ProjectCreate, ProposalRequest

BOX_TOLERANCE_PX = 1.0
STATIC_DIR = Path(__file__).parent / "static"


# One detector for the whole server: the model is loaded once and shared.
detector = Owlv2Detector()


def get_detector() -> Owlv2Detector:
    """FastAPI dependency. Tests replace it with a fake detector, so they never load the model."""
    return detector


auto_label_job = AutoLabelJob()


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    if os.environ.get("PRELOAD_MODELS") == "1":
        # Load the model in the background so the first "AI suggest" click is fast,
        # without making the server wait before it accepts requests.
        threading.Thread(target=detector.load, daemon=True).start()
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

    own_proposals = {p["id"] for p in db.list_proposals(image_id)}
    if not set(body.rejected_proposal_ids) <= own_proposals:
        raise HTTPException(422, "rejected_proposal_ids must be proposals of this image")
    for a in body.annotations:
        if a.class_name not in project["classes"]:
            raise HTTPException(422, f"Unknown class '{a.class_name}'")
        if a.proposal_id is not None and a.proposal_id not in own_proposals:
            raise HTTPException(422, "proposal_id belongs to no proposal of this image")
        if (a.x + a.w > image["width"] + BOX_TOLERANCE_PX
                or a.y + a.h > image["height"] + BOX_TOLERANCE_PX):
            raise HTTPException(422, "Box lies outside the image")

    try:
        db.replace_annotations(image_id, [a.model_dump() for a in body.annotations], body.status,
                               body.rejected_proposal_ids)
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


# ---------- AI proposals ----------

def prompts_for_project(classes: list[str], custom: dict[str, str | None] | None) -> dict[str, str | None]:
    """Pick the prompts to send to the model for a project's classes."""
    if custom is None:
        return prompts_for_classes(classes)[0]
    unknown = {c for c in custom.values() if c is not None and c not in classes}
    if unknown:
        raise HTTPException(422, f"Prompts point to classes not in this project: {sorted(unknown)}")
    if not any(c is not None for c in custom.values()):
        raise HTTPException(422, "Custom prompts need at least one prompt for a project class")
    return custom


@app.get("/api/projects/{project_id}/ai-config")
def ai_config(project_id: int) -> dict:
    """The prompt and score threshold used for each class, so the page can show them."""
    project = require_project(project_id)
    prompts, thresholds = prompts_for_classes(project["classes"])
    return {
        "class_thresholds": thresholds,
        "prompts": {c: [text for text, target in prompts.items() if target == c] for c in project["classes"]},
        "distractors": [text for text, target in prompts.items() if target is None],
    }


@app.post("/api/images/{image_id}/proposals")
def create_proposals(image_id: int, body: ProposalRequest,
                     model: Owlv2Detector = Depends(get_detector)) -> dict:
    image_row = require_image(image_id)
    project = require_project(image_row["project_id"])
    prompts = prompts_for_project(project["classes"], body.prompts)

    with Image.open(storage.image_path(image_id, image_row["file_name"])) as image:
        started = time.perf_counter()
        detections = model.detect(image, prompts, threshold=body.threshold)
        seconds = time.perf_counter() - started

    proposals = db.replace_pending_proposals(image_id, model.name, [asdict(d) for d in detections])
    return {"model": model.name, "seconds": round(seconds, 3), "proposals": proposals}


@app.get("/api/images/{image_id}/proposals")
def get_proposals(image_id: int) -> list[dict]:
    require_image(image_id)
    return db.list_proposals(image_id)


@app.get("/api/models/status")
def model_status(model: Owlv2Detector = Depends(get_detector)) -> dict:
    return {"name": model.name, "loaded": model.loaded, "device": model.device,
            "class_thresholds": getattr(model, "class_thresholds", {})}


@app.post("/api/projects/{project_id}/auto-label", status_code=202)
def start_auto_label(project_id: int, body: AutoLabelRequest,
                     model: Owlv2Detector = Depends(get_detector)) -> dict:
    """Start labelling every new, unlabelled image of the project in the background."""
    project = require_project(project_id)
    prompts = prompts_for_project(project["classes"], None)
    image_ids = [i["id"] for i in db.list_images(project_id)
                 if i["status"] == "new" and i["annotation_count"] == 0]
    if not image_ids:
        raise HTTPException(422, "No new, unlabelled images to auto-label")
    try:
        return auto_label_job.start(project_id, image_ids, model, prompts, body.threshold)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))


@app.get("/api/auto-label")
def auto_label_status() -> dict:
    """Progress of the current or last auto-label job."""
    return auto_label_job.status()


# ---------- export ----------

@app.get("/api/projects/{project_id}/export")
def export_project(project_id: int,
                   fmt: Literal["coco", "yolo", "voc"] = Query("coco", alias="format"),
                   only_done: bool = True) -> FileResponse:
    """Download the project's labels and images as one zip file."""
    project = require_project(project_id)
    images = [i for i in db.list_images(project_id) if not only_done or i["status"] == "done"]
    if not images:
        raise HTTPException(422, "No finished images to export. Save at least one image as done.")
    annotations = {i["id"]: db.list_annotations(i["id"]) for i in images}

    # Build the zip in a temporary file, not in memory: hundreds of photos can be large.
    handle, temp_path = tempfile.mkstemp(suffix=".zip")
    os.close(handle)
    try:
        export.write_zip(Path(temp_path), project, images, annotations, fmt,
                         lambda image: storage.image_path(image["id"], image["file_name"]))
    except Exception:
        os.unlink(temp_path)
        raise

    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", project["name"]).strip("_") or "project"
    return FileResponse(temp_path, media_type="application/zip", filename=f"{safe_name}_{fmt}.zip",
                        background=BackgroundTask(os.unlink, temp_path))   # deleted after sending


# ---------- web page ----------

# Mounted last on purpose: any URL not matched by an /api route above
# falls through to the files in static/ (index.html, app.js, canvas.js, styles.css).
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
