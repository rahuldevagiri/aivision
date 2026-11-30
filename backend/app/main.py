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

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

from app import calibrate, db, export, geometry, importer, storage
from app.autolabel import AutoLabelJob
from app.models import rtdetr
from app.models.owlv2 import Owlv2Detector
from app.models.sam import SamSegmenter
from app.prompts import build_prompts, default_prompt, effective_prompts
from app.prompts import thresholds as label_thresholds
from app.schemas import (AnnotationsSave, AutoLabelRequest, EventIn, LabelIn, LabelOrder, LabelSet,
                         LabelUpdate, ProjectCreate, ProjectUpdate, ProposalRequest, SegmentRequest)

BOX_TOLERANCE_PX = 1.0
STATIC_DIR = Path(__file__).parent / "static"


# One detector for the whole server: the model is loaded once and shared.
detector = Owlv2Detector()


def get_detector() -> Owlv2Detector:
    """FastAPI dependency. Tests replace it with a fake detector, so they never load the model."""
    return detector


auto_label_job = AutoLabelJob()

# The second model: SAM outlines the object you click or box. Loaded on first use.
segmenter = SamSegmenter()


def get_segmenter() -> SamSegmenter:
    """FastAPI dependency. Tests replace it with a fake, so they never load SAM."""
    return segmenter

# A project with no model chosen uses OWLv2: zero-shot, it works for any label name.
OWLV2_NAME = Owlv2Detector.name


def model_failed(model_name: str, exc: Exception) -> HTTPException:
    """A model that cannot load or run: a sentence the page can show, not "Internal Server Error".
    The usual cause on a laptop is memory (Windows: "paging file is too small", or CUDA out of memory)."""
    text = str(exc)
    if "paging file" in text or "out of memory" in text.lower() or isinstance(exc, MemoryError):
        return HTTPException(503, f"Not enough memory to run {model_name}. Close other programs "
                                  "(or stop the Docker container) and restart the app.")
    return HTTPException(503, f"{model_name} failed: {text[:300]}")


def detector_for(project: dict, owlv2):
    """The detector a project uses: OWLv2, or the trained model the project chose."""
    if not project.get("model"):
        return owlv2
    try:
        return rtdetr.trained_detector(project["model"])
    except KeyError:
        raise HTTPException(422, f"The project's model '{project['model']}' is not in the models folder")


def trained_info(name: str | None) -> dict | None:
    return next((m for m in rtdetr.list_trained() if m["name"] == name), None)


def thresholds_for(project: dict) -> dict[str, float]:
    """Each label's score threshold for the project's model. A trained model's scores are
    much higher than OWLv2's, so each model keeps its own: the user's own setting first,
    else the model's best threshold measured on its validation images, else 0.5."""
    model = project.get("model")
    if not model:
        return label_thresholds(project["labels"])
    defaults = {c.lower(): t for c, t in ((trained_info(model) or {}).get("thresholds") or {}).items()}
    return {label["name"]: label["model_thresholds"].get(
                model, defaults.get(label["name"].lower(), rtdetr.DEFAULT_THRESHOLD))
            for label in project["labels"]}


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    if os.environ.get("PRELOAD_MODELS") == "1":
        # Load OWLv2 in the background so the first "AI suggest" click is fast, without making
        # the server wait before it accepts requests. SAM is only downloaded, not loaded: it costs
        # memory only once someone uses Smart select.
        def preload():
            detector.load()
            segmenter.fetch()
        threading.Thread(target=preload, daemon=True).start()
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


@app.post("/api/projects/import", status_code=201)
async def import_project(file: UploadFile = File(...), name: str | None = Form(None)) -> dict:
    """Create a project from a COCO dataset zip: images, labels and boxes in one step."""
    project_name = (name or Path(file.filename or "").stem or "Imported dataset").strip()[:100]
    handle, temp_path = tempfile.mkstemp(suffix=".zip")
    try:
        with os.fdopen(handle, "wb") as out:   # stream to disk: a dataset can be large
            while chunk := await file.read(1024 * 1024):
                out.write(chunk)
        return await run_in_threadpool(importer.import_coco_zip, Path(temp_path), project_name)
    except importer.ImportError_ as exc:
        raise HTTPException(422, str(exc))
    finally:
        os.unlink(temp_path)


@app.patch("/api/projects/{project_id}")
def update_project(project_id: int, body: ProjectUpdate) -> dict:
    require_project(project_id)
    model = db.UNCHANGED
    if body.model is not None:   # choose the model for suggestions
        if body.model != OWLV2_NAME and trained_info(body.model) is None:
            raise HTTPException(422, f"No model called '{body.model}'")
        model = None if body.model == OWLV2_NAME else body.model
    db.update_project(project_id, body.name, body.ignore_prompts, model)
    return db.get_project(project_id)


# ---------- labels: each project's own, managed by the user ----------

def require_label(label_id: int) -> dict:
    label = db.get_label(label_id)
    if label is None:
        raise HTTPException(404, "Label not found")
    return label


def check_label(project: dict, name: str, prompts: list[str], label_id: int | None = None) -> None:
    """A label's name must be unique in its project, and so must its prompts:
    if two labels shared a prompt, the model could only ever report one of them."""
    others = [label for label in project["labels"] if label["id"] != label_id]
    same = [label["name"] for label in others if label["name"].lower() == name.lower()]
    if same:
        raise HTTPException(409, f"The project already has a label called '{same[0]}'")
    taken = {text.lower(): label["name"] for label in others for text in effective_prompts(label)}
    for text in prompts or [default_prompt(name)]:
        if text.lower() in taken:
            raise HTTPException(422, f"The prompt '{text}' is already used by label '{taken[text.lower()]}'")


@app.get("/api/projects/{project_id}/labels")
def list_labels(project_id: int) -> list[dict]:
    require_project(project_id)
    return db.list_labels(project_id)


@app.post("/api/projects/{project_id}/labels", status_code=201)
def add_label(project_id: int, body: LabelIn) -> dict:
    project = require_project(project_id)
    check_label(project, body.name, body.prompts)
    label_id = db.add_label(project_id, body.name, body.color, body.prompts, body.threshold)
    return db.get_label(label_id)


@app.patch("/api/labels/{label_id}")
def update_label(label_id: int, body: LabelUpdate) -> dict:
    label = require_label(label_id)
    project = require_project(label["project_id"])
    name = body.name if body.name is not None else label["name"]
    prompts = body.prompts if body.prompts is not None else label["prompts"]
    check_label(project, name, prompts, label_id)
    db.update_label(label_id, model=project.get("model"), **body.model_dump())   # threshold of the active model
    return db.get_label(label_id)


@app.delete("/api/labels/{label_id}")
def delete_label(label_id: int, force: bool = False) -> dict:
    """Deleting a label that boxes use needs force=true, because the boxes go with it."""
    label = require_label(label_id)
    used = db.count_label_usage(label)
    if used and not force:
        raise HTTPException(409, f"{used} box(es) use the label '{label['name']}'. "
                                 "Deleting the label deletes them too (force=true).")
    return {"deleted_boxes": db.delete_label(label)}


@app.put("/api/projects/{project_id}/labels/order")
def reorder_labels(project_id: int, body: LabelOrder) -> list[dict]:
    project = require_project(project_id)
    if sorted(body.label_ids) != sorted(label["id"] for label in project["labels"]):
        raise HTTPException(422, "label_ids must list every label of the project exactly once")
    db.reorder_labels(project_id, body.label_ids)
    return db.list_labels(project_id)


@app.get("/api/projects/{project_id}/threshold-suggestions")
def threshold_suggestions(project_id: int) -> list[dict]:
    """Per label: the threshold that would have worked best on the images reviewed so far."""
    project = require_project(project_id)
    return calibrate.suggest_thresholds(project, thresholds_for(project), project.get("model") or OWLV2_NAME)


@app.get("/api/projects/{project_id}/label-set")
def export_label_set(project_id: int) -> dict:
    """The label set as a file another project can import."""
    project = require_project(project_id)
    return {
        "labels": [{k: label[k] for k in ("name", "color", "prompts", "threshold")} for label in project["labels"]],
        "ignore_prompts": project["ignore_prompts"],
    }


@app.post("/api/projects/{project_id}/label-set")
def import_label_set(project_id: int, body: LabelSet) -> dict:
    """Merge a label set into the project: labels with the same name are updated, new ones added."""
    project = require_project(project_id)
    existing = {label["name"].lower(): label for label in project["labels"]}
    for new in body.labels:
        old = existing.get(new.name.lower())
        if old:
            db.update_label(old["id"], color=new.color, prompts=new.prompts, threshold=new.threshold)
        else:
            db.add_label(project_id, new.name, new.color, new.prompts, new.threshold)
    ignore = project["ignore_prompts"] + [t for t in body.ignore_prompts if t not in project["ignore_prompts"]]
    db.update_project(project_id, ignore_prompts=ignore)
    return db.get_project(project_id)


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
        try:
            # Converting a large scan takes a moment: do it off the server's main loop.
            prepared = await run_in_threadpool(storage.prepare_image, await upload.read(), file_name)
        except ValueError as exc:
            skipped.append({"file_name": file_name, "reason": str(exc)})
            continue
        # A converted file gets the suffix of what is stored: "scan.tif" becomes "scan.png".
        original_name, file_name = file_name, storage.stored_name(file_name, prepared)
        if file_name in existing_names:
            reason = "duplicate file name" if file_name == original_name else f"would be stored as {file_name}, which exists"
            skipped.append({"file_name": original_name, "reason": reason})
            continue

        image_id = db.add_image(project_id, file_name, prepared.width, prepared.height)
        try:
            storage.image_path(image_id, file_name).write_bytes(prepared.data)
        except OSError:
            db.delete_image(image_id)
            raise
        existing_names.add(file_name)
        uploaded.append({**db.get_image(image_id), "original_name": original_name,
                         "notes": prepared.notes})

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

def prompts_for_project(project: dict, custom: dict[str, str | None] | None) -> dict[str, str | None]:
    """Pick the prompts to send to the model: the project's labels and ignore prompts,
    or custom prompts sent with the request."""
    if custom is None:
        prompts = build_prompts(project["labels"], project["ignore_prompts"])
        if not any(target is not None for target in prompts.values()):
            raise HTTPException(422, "This project has no labels yet. Add a label first.")
        return prompts
    classes = project["classes"]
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
    prompts = build_prompts(project["labels"], project["ignore_prompts"])
    info = trained_info(project.get("model"))
    known = {c.lower() for c in info["classes"]} if info else None
    return {
        "model": project.get("model") or OWLV2_NAME,
        "kind": "trained" if info else "zero-shot",
        # A trained model only knows its own labels; the page warns about the others.
        "labels_without_model": [c for c in project["classes"] if known is not None and c.lower() not in known],
        "class_thresholds": thresholds_for(project),
        "prompts": {c: [text for text, target in prompts.items() if target == c] for c in project["classes"]},
        "distractors": [text for text, target in prompts.items() if target is None],
    }


@app.post("/api/images/{image_id}/proposals")
def create_proposals(image_id: int, body: ProposalRequest,
                     model: Owlv2Detector = Depends(get_detector)) -> dict:
    image_row = require_image(image_id)
    project = require_project(image_row["project_id"])
    prompts = prompts_for_project(project, body.prompts)
    model = detector_for(project, model)

    with Image.open(storage.image_path(image_id, image_row["file_name"])) as image:
        started = time.perf_counter()
        try:
            detections = model.detect(image, prompts, threshold=body.threshold)
        except Exception as exc:
            raise model_failed(model.name, exc) from exc
        seconds = time.perf_counter() - started

    proposals = db.replace_pending_proposals(image_id, model.name, [asdict(d) for d in detections])
    return {"model": model.name, "seconds": round(seconds, 3), "proposals": proposals}


@app.get("/api/images/{image_id}/proposals")
def get_proposals(image_id: int) -> list[dict]:
    require_image(image_id)
    return db.list_proposals(image_id)


@app.post("/api/images/{image_id}/segment")
def segment(image_id: int, body: SegmentRequest, sam: SamSegmenter = Depends(get_segmenter)) -> dict:
    """SAM: the outline of the object at the clicked points, or inside the box, as a polygon."""
    image_row = require_image(image_id)
    if not body.points and body.box is None:
        raise HTTPException(422, "Click on an object or draw a box around it")
    with Image.open(storage.image_path(image_id, image_row["file_name"])) as image:
        started = time.perf_counter()
        try:
            mask, score = sam.segment(image, image_id, body.points, body.box)
        except Exception as exc:
            raise model_failed("SAM", exc) from exc
        seconds = time.perf_counter() - started
    # A box says "everything in here is the object": keep every piece of it (a person cut in
    # two by a table). A click points at one thing: keep only the piece that was clicked.
    result = geometry.mask_to_polygon(mask, all_pieces=body.box is not None,
                                      at=[(x, y) for x, y, label in body.points if label == 1])
    if result is None:
        raise HTTPException(422, "SAM found no object there. Click inside the object.")
    polygon, box = result
    return {"polygon": polygon, "box": box, "score": round(score, 3), "seconds": round(seconds, 3),
            "model": sam.name}


@app.get("/api/sam/status")
def sam_status(sam: SamSegmenter = Depends(get_segmenter)) -> dict:
    return {"name": sam.name, "loaded": sam.loaded, "device": sam.device}


# Images waiting for SAM's encoder. Only the newest request counts: flipping through ten images
# must not queue ten slow encodings on a CPU.
sam_prepare = {"busy": False, "next": None}
sam_prepare_lock = threading.Lock()


def _prepare_worker(sam) -> None:
    while True:
        with sam_prepare_lock:
            image_id = sam_prepare["next"]
            sam_prepare["next"] = None
            if image_id is None:
                sam_prepare["busy"] = False
                return
        image_row = db.get_image(image_id)
        if image_row is None:
            continue
        try:
            with Image.open(storage.image_path(image_id, image_row["file_name"])) as image:
                sam.prepare(image, image_id)
        except Exception as exc:   # e.g. not enough memory: the click will report it
            print(f"SAM could not prepare image {image_id}: {exc}")


@app.post("/api/images/{image_id}/sam/prepare", status_code=202)
def sam_prepare_image(image_id: int, sam: SamSegmenter = Depends(get_segmenter)) -> dict:
    """Start SAM's image encoder in the background for this image (the page calls this when an
    image is open with Smart select on), so the user's first click does not wait for it."""
    require_image(image_id)
    with sam_prepare_lock:
        sam_prepare["next"] = image_id
        start = not sam_prepare["busy"]
        sam_prepare["busy"] = True
    if start:
        threading.Thread(target=_prepare_worker, args=(sam,), daemon=True).start()
    return {"image_id": image_id}


@app.post("/api/sam/load", status_code=202)
def sam_load(sam: SamSegmenter = Depends(get_segmenter)) -> dict:
    """Load SAM in the background (the page calls this when the user picks the SAM tool)."""
    if not sam.loaded:
        threading.Thread(target=sam.load, daemon=True).start()
    return {"name": sam.name, "loaded": sam.loaded}


@app.get("/api/models/status")
def model_status(model: Owlv2Detector = Depends(get_detector)) -> dict:
    return {"name": model.name, "loaded": model.loaded, "device": model.device}


@app.get("/api/models")
def list_models() -> list[dict]:
    """Models a project can use: OWLv2 for any label, plus every trained model in the models folder."""
    return [{"name": OWLV2_NAME, "kind": "zero-shot", "classes": None, "thresholds": {}}] + rtdetr.list_trained()


@app.post("/api/projects/{project_id}/auto-label", status_code=202)
def start_auto_label(project_id: int, body: AutoLabelRequest,
                     model: Owlv2Detector = Depends(get_detector)) -> dict:
    """Label images of the project in the background: the new, untouched ones (scope "new"),
    or every image not finished yet that has no suggestions waiting (scope "unfinished")."""
    project = require_project(project_id)
    prompts = prompts_for_project(project, None)
    model = detector_for(project, model)
    images = db.list_images(project_id)
    if body.scope == "new":
        image_ids = [i["id"] for i in images if i["status"] == "new" and i["annotation_count"] == 0]
    else:
        image_ids = [i["id"] for i in images if i["status"] != "done" and i["pending_count"] == 0]
    if not image_ids:
        raise HTTPException(422, "No new, unlabelled images to auto-label" if body.scope == "new"
                            else "Every image is finished or already has suggestions to review")
    try:
        return auto_label_job.start(project_id, image_ids, model, prompts, body.threshold, body.scope)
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
class NoCacheStaticFiles(StaticFiles):
    """Static files the browser must re-check on every load. Without this, a browser
    can keep running an old app.js after an update. Unchanged files still cost only
    a short "304 Not Modified" reply, thanks to the ETag header StaticFiles sends."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


app.mount("/", NoCacheStaticFiles(directory=STATIC_DIR, html=True), name="static")
