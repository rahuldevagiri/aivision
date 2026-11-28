"""Do learned thresholds find the right values? Auto-label 60 SH17 images, "review" them by
saving SH17's true boxes, then ask the app for learned thresholds.

Needs a running server on an EMPTY data folder, for example (PowerShell):
    $env:DATA_DIR = "data/calibration_check"; $env:PRELOAD_MODELS = "1"
    python -m uvicorn app.main:app --app-dir backend --port 8772
then: python evaluation/experiments/calibration_check.py
"""
import json
import time
from pathlib import Path

import httpx

BASE = "http://127.0.0.1:8772"
ROOT = Path(__file__).resolve().parents[2]   # the project folder
SUBSET = ROOT / "data/datasets/sh17_subset"
c = httpx.Client(base_url=BASE, timeout=120)
for _ in range(120):
    try:
        if c.get("/api/models/status").json()["loaded"]:
            break
    except httpx.HTTPError:
        pass
    time.sleep(2)

coco = json.loads((SUBSET / "annotations.json").read_text())
names = {cat["id"]: cat["name"] for cat in coco["categories"]}
template = json.loads((ROOT / "templates/ppe.json").read_text())
for label in template["labels"]:
    label["threshold"] = 0.2           # start every label at the default, as a new user would
project = c.post("/api/projects", json={"name": "SH17 calibration"}).json()
c.post(f"/api/projects/{project['id']}/label-set", json=template)

images = coco["images"][200:260]
for i in range(0, len(images), 10):
    files = [("files", (im["file_name"], (SUBSET / "images" / im["file_name"]).read_bytes(), "image/jpeg"))
             for im in images[i:i + 10]]
    c.post(f"/api/projects/{project['id']}/images", files=files)

started = time.time()
c.post(f"/api/projects/{project['id']}/auto-label", json={})
while c.get("/api/auto-label").json()["running"]:
    time.sleep(1)
print("auto-label:", c.get("/api/auto-label").json(), f"{time.time() - started:.0f} s")

# The 'review': the final boxes are SH17's own labels.
by_name = {im["file_name"]: im["id"] for im in images}
gt = {}
for a in coco["annotations"]:
    gt.setdefault(a["image_id"], []).append(a)
for image in c.get(f"/api/projects/{project['id']}/images").json():
    boxes = [{"class_name": names[a["category_id"]], "x": a["bbox"][0], "y": a["bbox"][1],
              "w": a["bbox"][2], "h": a["bbox"][3]} for a in gt.get(by_name[image["file_name"]], [])]
    r = c.put(f"/api/images/{image['id']}/annotations", json={"annotations": boxes, "status": "done"})
    assert r.status_code == 200, r.text

evaluation = {"person": 0.14, "head": 0.06, "helmet": 0.30, "safety-vest": 0.36, "gloves": 0.20, "glasses": 0.18}
print(f"{'label':12s} {'boxes':>5s} {'learned':>8s} {'500-image eval':>15s}   now P/R -> learned P/R")
for s in c.get(f"/api/projects/{project['id']}/threshold-suggestions").json():
    then = s["then"] or {}
    print(f"{s['label']:12s} {s['boxes']:5d} {str(s['suggested']):>8s} {evaluation[s['label']]:15.2f}   "
          f"{s['now']['precision']:.2f}/{s['now']['recall']:.2f} -> {then.get('precision', 0):.2f}/{then.get('recall', 0):.2f}")
print("project id", project["id"])
