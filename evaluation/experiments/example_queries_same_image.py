"""Draw one box, find the rest IN THE SAME IMAGE: does an example beat text there?

For every SH17 subset image with at least 3 boxes of a class: the largest box is the
example; the other boxes of that class are the targets. Compare rankings of the
other patches by (a) the text prompt score, (b) the example's class-head score,
(c) plain cosine similarity to the example. Also record cosine values of hits and
misses, to choose a similarity threshold the user can understand.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.ops import box_iou

ROOT = Path(__file__).resolve().parents[2]   # the project folder
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "evaluation"))
from app.models.owlv2 import Owlv2Detector, decode  # noqa: E402
from metrics import average_precision, match_predictions  # noqa: E402

SUBSET = ROOT / "data/datasets/sh17_subset"
coco = json.loads((SUBSET / "annotations.json").read_text())
names = {c["id"]: c["name"] for c in coco["categories"]}
TEXT = {"person": "a person", "head": "a human head", "helmet": "a hard hat",
        "safety-vest": "a high visibility safety vest", "gloves": "work gloves", "glasses": "safety glasses"}
torch.set_grad_enabled(False)
det = Owlv2Detector()
det.load()
model, processor = det._model, det._processor
text_q = {n: det._text_queries([t])[0] for n, t in TEXT.items()}

by_image = {}
for a in coco["annotations"]:
    by_image.setdefault(a["image_id"], []).append(a)

rows = {n: {"gts": [], "text": [], "example": [], "cosine": []} for n in names.values()}
cos_hit, cos_miss = {n: [] for n in names.values()}, {n: [] for n in names.values()}
for img in coco["images"]:
    anns = by_image.get(img["id"], [])
    classes = {a["category_id"] for a in anns if sum(b["category_id"] == a["category_id"] for b in anns) >= 3}
    if not classes:
        continue
    image = Image.open(SUBSET / "images" / img["file_name"]).convert("RGB")
    side = max(image.size)
    feats, boxes = det._image_features(image)
    _, embeds = model.class_predictor(feats)
    embeds_n = torch.nn.functional.normalize(embeds[0], dim=-1)
    cx, cy, bw, bh = boxes[0].unbind(-1)
    corners = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], -1)
    for cat_id in classes:
        name = names[cat_id]
        same = sorted([a for a in anns if a["category_id"] == cat_id], key=lambda a: -a["area"])
        example, targets = same[0], same[1:]
        x, y, w, h = example["bbox"]
        best = int(box_iou(torch.tensor([[x / side, y / side, (x + w) / side, (y + h) / side]], device=det.device), corners)[0].argmax())
        q_ex = embeds[0, best]
        key = (img["id"], cat_id)
        rows[name]["gts"] += [{"image_id": key, "bbox": t["bbox"]} for t in targets]
        for kind, q in (("text", text_q[name]), ("example", q_ex)):
            logits = model.class_predictor(feats, q[None, None], torch.ones(1, 1, dtype=torch.bool, device=det.device))[0][0]
            dets = decode(logits.float().cpu(), boxes[0].float().cpu(), [name], image.size, 0.0001, 0.5)
            ex_box = torch.tensor([[x, y, x + w, y + h]], dtype=torch.float32)
            for d in dets:   # the example itself is not a "find": drop detections on it
                if box_iou(ex_box, torch.tensor([[d.x, d.y, d.x + d.w, d.y + d.h]]))[0, 0] >= 0.5:
                    continue
                rows[name][kind].append({"image_id": key, "bbox": [d.x, d.y, d.w, d.h], "score": d.score})
        # cosine similarity as the score, same boxes and NMS
        cos = (embeds_n @ torch.nn.functional.normalize(q_ex, dim=0)).float().cpu()
        dets = decode(torch.logit(cos.clamp(1e-4, 1 - 1e-4))[:, None], boxes[0].float().cpu(), [name], image.size, 0.0001, 0.5)
        ex_box = torch.tensor([[x, y, x + w, y + h]], dtype=torch.float32)
        tboxes = torch.tensor([[t["bbox"][0], t["bbox"][1], t["bbox"][0] + t["bbox"][2], t["bbox"][1] + t["bbox"][3]] for t in targets])
        for d in dets:
            db = torch.tensor([[d.x, d.y, d.x + d.w, d.y + d.h]])
            if box_iou(ex_box, db)[0, 0] >= 0.5:
                continue
            rows[name]["cosine"].append({"image_id": key, "bbox": [d.x, d.y, d.w, d.h], "score": d.score})
            (cos_hit if box_iou(tboxes, db).max() >= 0.5 else cos_miss)[name].append(d.score)

summary = {}
for name, r in rows.items():
    if not r["gts"]:
        continue
    out = {"images": len({g["image_id"] for g in r["gts"]}), "targets": len(r["gts"])}
    for kind in ("text", "example", "cosine"):
        _, tp, _, n = match_predictions(r["gts"], r[kind], 0.5)
        out[kind] = round(average_precision(tp, n), 3)
    hits, misses = np.array(cos_hit[name]), np.array(cos_miss[name])
    out["cosine hits p10/p50"] = [round(float(np.percentile(hits, q)), 2) for q in (10, 50)] if len(hits) else None
    out["cosine misses p90/p99"] = [round(float(np.percentile(misses, q)), 2) for q in (90, 99)] if len(misses) else None
    summary[name] = out
    print(name, out, flush=True)
(ROOT / "results/example_queries" / "same_image.json").write_text(json.dumps(summary, indent=2))
