"""Auto-label: run the model over many images in the background.

Each image gets pending proposals and the status "review". Nothing becomes a real
annotation until a person reviews the image and approves, fixes or rejects each box.
That review step is the "human in the loop".

Only one job runs at a time, because there is one GPU. The web page asks for the
progress every second; the job itself runs in its own thread so the server stays responsive.
"""
import threading
import time

from PIL import Image

from app import db, storage
from app.calibrate import iou_matrix

DUPLICATE_IOU = 0.5   # a suggestion this close to a box of the same label is already labelled


def wants_labels(image: dict | None, scope: str) -> bool:
    """Does this image (still) need suggestions? Checked again just before the model runs,
    because the user keeps working while the job runs."""
    if image is None:
        return False
    if scope == "new":
        return image["status"] == "new" and not db.list_annotations(image["id"])
    return image["status"] != "done" and not any(p["decision"] == "pending" for p in db.list_proposals(image["id"]))


def drop_already_labelled(detections, annotations):
    """Leave out suggestions for objects the image already has a box for (same label, IoU >= 0.5)."""
    kept = []
    for d in detections:
        same = [[a["x"], a["y"], a["w"], a["h"]] for a in annotations if a["class_name"] == d.class_name]
        if not same or iou_matrix([[d.x, d.y, d.w, d.h]], same).max() < DUPLICATE_IOU:
            kept.append(d)
    return kept


class AutoLabelJob:
    def __init__(self):
        self._lock = threading.Lock()
        self.state: dict = {"running": False}

    def start(self, project_id: int, image_ids: list[int], detector, prompts: dict, threshold: float,
              scope: str = "new") -> dict:
        with self._lock:
            if self.state.get("running"):
                raise RuntimeError("An auto-label job is already running")
            self.state = {
                "running": True, "project_id": project_id, "total": len(image_ids),
                "done": 0, "failed": 0, "proposals": 0, "seconds": 0.0, "error": None,
            }
            snapshot = dict(self.state)
        thread = threading.Thread(target=self._run, args=(image_ids, detector, prompts, threshold, scope),
                                  daemon=True)
        thread.start()
        return snapshot

    def status(self) -> dict:
        with self._lock:
            return dict(self.state)

    def _run(self, image_ids, detector, prompts, threshold, scope="new") -> None:
        started = time.perf_counter()
        for image_id in image_ids:
            try:
                image = db.get_image(image_id)
                # Skip images that were deleted, finished or labelled since the job started.
                if wants_labels(image, scope):
                    with Image.open(storage.image_path(image_id, image["file_name"])) as pil_image:
                        detections = detector.detect(pil_image, prompts, threshold=threshold)
                    detections = drop_already_labelled(detections, db.list_annotations(image_id))
                    proposals = db.replace_pending_proposals(
                        image_id, detector.name,
                        [{"class_name": d.class_name, "score": d.score, "x": d.x, "y": d.y, "w": d.w, "h": d.h}
                         for d in detections])
                    db.set_image_status(image_id, "review")
                    with self._lock:
                        self.state["proposals"] += len(proposals)
            except Exception as exc:   # one broken image must not stop the whole job
                with self._lock:
                    self.state["failed"] += 1
                    self.state["error"] = f"image {image_id}: {exc}"
            with self._lock:
                self.state["done"] += 1
                self.state["seconds"] = round(time.perf_counter() - started, 1)
        with self._lock:
            self.state["running"] = False
        db.log_event(None, "assisted", "auto_label_finished",
                     {k: self.state[k] for k in ("project_id", "total", "failed", "proposals", "seconds")})
