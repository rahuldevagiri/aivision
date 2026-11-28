"""Text prompt vs one example box, per class, on any COCO-format dataset.

For every image with at least --min-boxes boxes of a class, the largest box is the
example and the other boxes of that class are the targets (found in the same image).
Each class is scored on its own, so classes do not compete for patches:
  text           the label's text prompt alone
  example        the example box as a query (OWLv2 class-head score)
  example cosine the example box, ranked by plain cosine similarity
Detections on the example itself are dropped: finding the box you drew is not a find.

Usage (from the project root):
    python evaluation/experiments/text_vs_example.py --dataset data/datasets/bccd_test \
        --labels templates/blood_cells.json --out results/text_vs_example/bccd.json
"""
import argparse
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
from app.prompts import effective_prompts  # noqa: E402
from metrics import average_precision, match_predictions  # noqa: E402


def xyxy(b):
    return torch.tensor([[b[0], b[1], b[0] + b[2], b[1] + b[3]]], dtype=torch.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--labels", type=Path, default=None, help="label set file; default: category names")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-boxes", type=int, default=3)
    args = parser.parse_args()

    coco = json.loads((args.dataset / "annotations.json").read_text())
    names = {c["id"]: c["name"] for c in coco["categories"]}
    labels = {n: [] for n in names.values()}
    if args.labels:
        for label in json.loads(args.labels.read_text())["labels"]:
            labels[label["name"]] = label.get("prompts", [])
    prompt = {n: effective_prompts({"name": n, "prompts": p})[0] for n, p in labels.items()}

    torch.set_grad_enabled(False)
    det = Owlv2Detector()
    det.load()
    model = det._model
    text_q = {n: det._text_queries([prompt[n]])[0] for n in names.values()}
    one = torch.ones(1, 1, dtype=torch.bool, device=det.device)

    by_image = {}
    for a in coco["annotations"]:
        by_image.setdefault(a["image_id"], []).append(a)
    runs = {n: {"gts": [], "text": [], "example": [], "example cosine": []} for n in names.values()}
    for img in coco["images"]:
        anns = by_image.get(img["id"], [])
        image = Image.open(args.dataset / "images" / img["file_name"]).convert("RGB")
        side = max(image.size)
        features, boxes = det._image_features(image)
        _, embeds = model.class_predictor(features)
        normed = torch.nn.functional.normalize(embeds[0], dim=-1)
        cx, cy, bw, bh = boxes[0].unbind(-1)
        corners = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], -1)
        for cat_id, name in names.items():
            same = sorted([a for a in anns if a["category_id"] == cat_id], key=lambda a: -a["area"])
            if len(same) < args.min_boxes:
                continue
            example, targets = same[0], same[1:]
            key = (img["id"], cat_id)
            runs[name]["gts"] += [{"image_id": key, "bbox": t["bbox"]} for t in targets]
            x, y, w, h = example["bbox"]
            target = torch.tensor([[x / side, y / side, (x + w) / side, (y + h) / side]], device=det.device)
            q_ex = embeds[0, int(box_iou(target, corners)[0].argmax())]
            scorings = {
                "text": model.class_predictor(features, text_q[name][None, None], one)[0][0],
                "example": model.class_predictor(features, q_ex[None, None], one)[0][0],
                "example cosine": torch.logit((normed @ torch.nn.functional.normalize(q_ex, dim=0)).clamp(1e-4, 1 - 1e-4))[:, None],
            }
            for kind, logits in scorings.items():
                for d in decode(logits.float().cpu(), boxes[0].float().cpu(), [name], image.size, 0.0001, 0.5):
                    if box_iou(xyxy(example["bbox"]), xyxy([d.x, d.y, d.w, d.h]))[0, 0] < 0.5:
                        runs[name][kind].append({"image_id": key, "bbox": [d.x, d.y, d.w, d.h], "score": d.score})

    summary = {}
    for name, run in runs.items():
        if not run["gts"]:
            continue
        row = {"prompt": prompt[name], "images": len({g["image_id"] for g in run["gts"]}), "targets": len(run["gts"])}
        for kind in ("text", "example", "example cosine"):
            _, is_tp, _, n_gt = match_predictions(run["gts"], run[kind], 0.5)
            row[kind] = round(average_precision(is_tp, n_gt), 3)
        summary[name] = row
        print(name, row, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
