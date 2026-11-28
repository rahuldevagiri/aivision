"""Does one example box find more objects of its class than the text prompt?

For each SH17 class: take example boxes from a few images, embed them with OWLv2,
then detect on 100 OTHER images with (a) the text prompt only, (b) one example only,
(c) the mean of 3 examples, (d) text + 3 examples. Score with our own AP@0.5.
"""
import json
import sys
from pathlib import Path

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

det = Owlv2Detector()
det.load()
model, processor = det._model, det._processor


@torch.inference_mode()
def features(image):
    pv = processor(images=image.convert("RGB"), return_tensors="pt")["pixel_values"].to(det.device)
    fmap = model.image_embedder(pixel_values=pv)[0]
    b, h, w, d = fmap.shape
    feats = fmap.reshape(b, h * w, d)
    boxes = model.box_predictor(feats, fmap)[0]                 # (n, 4) cxcywh in padded square
    _, class_embeds = model.class_predictor(feats)              # (1, n, 512)
    return feats, boxes, class_embeds[0]


def embed_box(image, bbox):
    feats, boxes, class_embeds = features(image)
    side = max(image.size)
    x, y, w, h = bbox
    target = torch.tensor([[x / side, y / side, (x + w) / side, (y + h) / side]], device=det.device)
    cx, cy, bw, bh = boxes.unbind(-1)
    corners = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], -1)
    ious = box_iou(target, corners)[0]
    best = int(ious.argmax())
    return class_embeds[best], float(ious[best])


@torch.inference_mode()
def text_embeds(texts):
    t = processor(text=[texts], return_tensors="pt").to(det.device)
    return model.owlv2.get_text_features(input_ids=t["input_ids"], attention_mask=t["attention_mask"]).pooler_output


by_image = {}
for a in coco["annotations"]:
    by_image.setdefault(a["image_id"], []).append(a)
images = coco["images"]
example_pool, test_images = images[:60], images[100:200]

results = {}
torch.set_grad_enabled(False)
for cat_id, name in names.items():
    examples = []
    for img in example_pool:   # first 3 images holding this class: one (the largest) box each
        boxes = [a for a in by_image.get(img["id"], []) if a["category_id"] == cat_id]
        if boxes and len(examples) < 3:
            box = max(boxes, key=lambda a: a["area"])["bbox"]
            emb, iou = embed_box(Image.open(SUBSET / "images" / img["file_name"]), box)
            examples.append((emb, iou))
    if not examples:
        continue
    t = text_embeds([TEXT[name]])[0]
    ex1 = examples[0][0]
    ex3 = torch.stack([e for e, _ in examples]).mean(0)
    queries = {"text": [t], "1 example": [ex1], "3 examples (mean)": [ex3], "text + 3 examples": [t, ex3]}

    preds = {k: [] for k in queries}
    gts = []
    max_scores = {k: [] for k in queries}
    for img in test_images:
        gts += [{"image_id": img["id"], "bbox": a["bbox"]} for a in by_image.get(img["id"], []) if a["category_id"] == cat_id]
        image = Image.open(SUBSET / "images" / img["file_name"])
        feats, fmap_boxes, _ = features(image)
        for k, q in queries.items():
            qs = torch.stack(q)[None]
            with torch.inference_mode():
                logits = model.class_predictor(feats, qs, torch.ones(qs.shape[:2], dtype=torch.bool, device=det.device))[0][0]
            dets = decode(logits.float().cpu(), fmap_boxes.float().cpu(), [name] * len(q), image.size, 0.01, 0.5)
            preds[k] += [{"image_id": img["id"], "bbox": [d.x, d.y, d.w, d.h], "score": d.score} for d in dets]
            max_scores[k].append(max([d.score for d in dets], default=0))
    row = {}
    for k in queries:
        _, is_tp, _, n_gt = match_predictions(gts, preds[k], 0.5)
        row[k] = round(average_precision(is_tp, n_gt), 3)
    row["example box IoU with model box"] = [round(i, 2) for _, i in examples]
    row["test GT boxes"] = len(gts)
    results[name] = row
    print(name, row, flush=True)

(ROOT / "results/example_queries" / "other_images.json").write_text(json.dumps(results, indent=2))
