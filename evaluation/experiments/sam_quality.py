"""How good are SAM's outlines? Measured on labelled boxes, without mask labels.

Our test sets have boxes, not masks, so SAM is scored by how well the box around its
outline matches the labelled box (box IoU). Two prompts per labelled object:

  box   - the labelled box is the prompt (what "Outline" (O) does on an AI suggestion).
          Easy by design: SAM is told where the object is. It shows whether the outline
          fills the object tightly or spills over / leaks out.
  click - one click at the centre of the labelled box (what a user does in Smart select).
          Harder and more honest: one point can mean a part (a shirt) or the whole (a person),
          and the centre of a box is not always on the object (a ring, a bicycle frame).

The outline goes through the app's own mask-to-polygon code (app/geometry.py), so the
numbers are for what the user actually gets.

Run (the app must be stopped: one SAM at a time fits in 4 GB of GPU memory):
    python evaluation/experiments/sam_quality.py
    python evaluation/experiments/sam_quality.py --limit 20    # quick try
Writes results/sam_quality/: summary.md, metrics.json, objects.csv, examples.jpg
"""
import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from app.calibrate import iou_matrix          # noqa: E402  (after the path change)
from app.geometry import mask_to_polygon      # noqa: E402
from app.models.sam import SamSegmenter       # noqa: E402

DATASETS = {   # name -> (folder, images to use: None = all)
    "COCO (everyday photos)": ("data/datasets/coco_val300", None),
    "SH17 (workplace PPE)": ("data/datasets/sh17_subset", 100),
    "BCCD (blood cells, microscope)": ("data/datasets/bccd_test", None),
}
OUT = ROOT / "results/sam_quality"
MIN_SIDE = 4   # labelled boxes smaller than this (pixels) are skipped: too small to outline


def size_class(w: float, h: float) -> str:
    """COCO's size classes, here by box area."""
    area = w * h
    return "small" if area < 32 ** 2 else "medium" if area < 96 ** 2 else "large"


def outline_box(mask: np.ndarray, all_pieces: bool = False, at=()):
    """Box [x, y, w, h] of the outline the app would store, polygon point count; None if empty."""
    result = mask_to_polygon(mask, all_pieces=all_pieces, at=at)
    if result is None:
        return None, 0
    polygon, box = result
    return box, len(polygon)


def run_dataset(sam: SamSegmenter, name: str, folder: str, limit: int | None, rows: list, timings: dict):
    coco = json.loads((ROOT / folder / "annotations.json").read_text())
    names = {c["id"]: c["name"] for c in coco["categories"]}
    by_image = defaultdict(list)
    for a in coco["annotations"]:
        if not a.get("iscrowd") and a["bbox"][2] >= MIN_SIDE and a["bbox"][3] >= MIN_SIDE:
            by_image[a["image_id"]].append(a)
    images = [im for im in coco["images"] if by_image[im["id"]]][:limit]
    for n, im in enumerate(images, 1):
        with Image.open(ROOT / folder / "images" / im["file_name"]) as image:
            image = image.convert("RGB")
            key = f"{name}/{im['id']}"
            for k, a in enumerate(by_image[im["id"]]):
                x, y, w, h = a["bbox"]
                row = {"dataset": name, "image": im["file_name"], "label": names[a["category_id"]],
                       "size": size_class(w, h), "x": x, "y": y, "w": w, "h": h}
                for prompt in ("box", "click"):
                    started = time.perf_counter()
                    if prompt == "box":
                        mask, score = sam.segment(image, key, box=(x, y, w, h))
                    else:
                        cx = min(max(x + w / 2, 0), image.width - 1)
                        cy = min(max(y + h / 2, 0), image.height - 1)
                        mask, score = sam.segment(image, key, points=[(cx, cy, 1)])
                    seconds = time.perf_counter() - started
                    # The first prompt on an image also runs SAM's image encoder.
                    timings["first" if (k == 0 and prompt == "box") else "next"].append(seconds)
                    # As the app does: a box prompt keeps every piece, a click only the clicked one.
                    box, points = outline_box(mask, all_pieces=prompt == "box",
                                              at=[(cx, cy)] if prompt == "click" else ())
                    largest, _ = outline_box(mask)   # the old rule: largest piece only, for comparison
                    row[f"{prompt}_largest_iou"] = round(float(iou_matrix([largest], [[x, y, w, h]])[0, 0]), 4) \
                        if largest else 0.0
                    iou = float(iou_matrix([box], [[x, y, w, h]])[0, 0]) if box else 0.0
                    row[f"{prompt}_iou"] = round(iou, 4)
                    # The same score for SAM's raw mask, all its pieces: separates SAM from our
                    # polygon step, which keeps only the largest piece (one click = one object).
                    ys, xs = np.nonzero(mask)
                    raw = [xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1] if len(xs) else None
                    row[f"{prompt}_raw_iou"] = round(float(iou_matrix([raw], [[x, y, w, h]])[0, 0]), 4) if raw else 0.0
                    row[f"{prompt}_sam_score"] = round(score, 4)
                    row[f"{prompt}_points"] = points
                rows.append(row)
        if n % 25 == 0 or n == len(images):
            print(f"  {name}: {n}/{len(images)} images", flush=True)


def summarise(rows: list[dict]) -> dict:
    def stats(subset):
        out = {"objects": len(subset)}
        for prompt in ("box", "click"):
            ious = np.array([r[f"{prompt}_iou"] for r in subset])
            raw = np.array([r[f"{prompt}_raw_iou"] for r in subset])
            largest = np.array([r[f"{prompt}_largest_iou"] for r in subset])
            out[prompt] = {"mean_iou": round(float(ious.mean()), 3) if len(ious) else None,
                           "raw_mask_mean_iou": round(float(raw.mean()), 3) if len(raw) else None,
                           "largest_piece_mean_iou": round(float(largest.mean()), 3) if len(largest) else None,
                           "iou_ge_0.5": round(float((ious >= 0.5).mean()), 3) if len(ious) else None,
                           "iou_ge_0.75": round(float((ious >= 0.75).mean()), 3) if len(ious) else None}
        out["mean_polygon_points"] = round(float(np.mean([r["box_points"] for r in subset])), 1)
        return out

    result = {}
    for dataset in dict.fromkeys(r["dataset"] for r in rows):
        rs = [r for r in rows if r["dataset"] == dataset]
        result[dataset] = {
            "all": stats(rs),
            "by_size": {s: stats([r for r in rs if r["size"] == s]) for s in ("small", "medium", "large")
                        if any(r["size"] == s for r in rs)},
            "by_label": {lab: stats([r for r in rs if r["label"] == lab])
                         for lab in sorted({r["label"] for r in rs})},
        }
    return result


def write_summary(metrics: dict, timings: dict, device: str) -> str:
    lines = ["# SAM outline quality (box IoU against labelled boxes)", "",
             "Prompt **box**: the labelled box (as the app's Outline, O). Prompt **click**: one click at the "
             "box centre (as Smart select). Score: IoU between the box around SAM's outline (after our "
             "mask-to-polygon code) and the labelled box. `>=0.5` / `>=0.75`: share of objects reaching it.", "",
             "| Dataset | Objects | Box prompt: mean IoU | >=0.5 | >=0.75 | Click: mean IoU | >=0.5 | >=0.75 | Points per outline |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for dataset, m in metrics.items():
        a = m["all"]
        lines.append(f"| {dataset} | {a['objects']} | {a['box']['mean_iou']:.3f} | {a['box']['iou_ge_0.5']:.0%} | "
                     f"{a['box']['iou_ge_0.75']:.0%} | {a['click']['mean_iou']:.3f} | {a['click']['iou_ge_0.5']:.0%} | "
                     f"{a['click']['iou_ge_0.75']:.0%} | {a['mean_polygon_points']} |")
    lines += ["", "## SAM's raw mask vs the app's outline (mean IoU)", "",
              "Raw mask: every pixel SAM returned. Largest piece: the first version of the app kept only the "
              "biggest connected piece. App now: a box prompt keeps every piece of at least 5 % of the largest "
              "(joined into one outline), a click keeps the piece under the click (app/geometry.py).", "",
              "| Dataset | Box: raw mask | Box: largest piece (before) | Box: all pieces (app now) | "
              "Click: raw mask | Click: largest piece (before) | Click: clicked piece (app now) |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for dataset, m in metrics.items():
        a = m["all"]
        lines.append(f"| {dataset} | {a['box']['raw_mask_mean_iou']:.3f} | {a['box']['largest_piece_mean_iou']:.3f} | "
                     f"{a['box']['mean_iou']:.3f} | {a['click']['raw_mask_mean_iou']:.3f} | "
                     f"{a['click']['largest_piece_mean_iou']:.3f} | {a['click']['mean_iou']:.3f} |")
    lines += ["", "## By object size (COCO size classes, by box area)", "",
              "| Dataset | Size | Objects | Box mean IoU | Click mean IoU | Click >=0.5 |", "|---|---|---:|---:|---:|---:|"]
    for dataset, m in metrics.items():
        for size, s in m["by_size"].items():
            lines.append(f"| {dataset} | {size} | {s['objects']} | {s['box']['mean_iou']:.3f} | "
                         f"{s['click']['mean_iou']:.3f} | {s['click']['iou_ge_0.5']:.0%} |")
    lines += ["", "## By label (labels with at least 10 objects)", "",
              "| Dataset | Label | Objects | Box mean IoU | Click mean IoU | Click >=0.5 |", "|---|---|---:|---:|---:|---:|"]
    for dataset, m in metrics.items():
        labels = sorted(((lab, s) for lab, s in m["by_label"].items() if s["objects"] >= 10),
                        key=lambda t: -t[1]["click"]["mean_iou"])
        for lab, s in labels:
            lines.append(f"| {dataset} | {lab} | {s['objects']} | {s['box']['mean_iou']:.3f} | "
                         f"{s['click']['mean_iou']:.3f} | {s['click']['iou_ge_0.5']:.0%} |")
    first, nxt = np.array(timings["first"]), np.array(timings["next"])
    lines += ["", f"## Speed ({device})", "",
              f"- First prompt on an image (includes the image encoder): median {np.median(first):.2f} s",
              f"- Every further prompt on the same image: median {np.median(nxt) * 1000:.0f} ms", ""]
    return "\n".join(lines)


def draw_examples(rows: list[dict], path: Path, sam: SamSegmenter):
    """The 4 best and 4 worst click results on COCO: labelled box green, SAM's box red."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    coco_rows = sorted((r for r in rows if r["dataset"].startswith("COCO") and r["size"] != "small"),
                       key=lambda r: r["click_iou"])
    picks = coco_rows[-4:][::-1] + coco_rows[:4]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, r in zip(axes.flat, picks):
        with Image.open(ROOT / DATASETS["COCO (everyday photos)"][0] / "images" / r["image"]) as image:
            image = image.convert("RGB")
            cx, cy = r["x"] + r["w"] / 2, r["y"] + r["h"] / 2
            mask, _ = sam.segment(image, r["image"], points=[(cx, cy, 1)])
            ax.imshow(image)
        ax.imshow(np.ma.masked_where(~mask, mask), alpha=0.45, cmap="autumn")
        ax.add_patch(Rectangle((r["x"], r["y"]), r["w"], r["h"], fill=False, color="lime", lw=2))
        box, _ = outline_box(mask, at=[(cx, cy)])
        if box:
            ax.add_patch(Rectangle(box[:2], box[2], box[3], fill=False, color="red", lw=2, ls="--"))
        ax.plot(cx, cy, "o", color="cyan", markeredgecolor="black")
        ax.set_title(f"{r['label']}: click IoU {r['click_iou']:.2f}", fontsize=11)
        ax.axis("off")
    fig.suptitle("SAM, one click at the box centre (cyan). Green: labelled box. Red dashed: box of SAM's outline.\n"
                 "Top: best 4. Bottom: worst 4 (COCO, medium and large objects)")
    fig.tight_layout()
    fig.savefig(path, dpi=80)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="images per dataset (quick try)")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    sam = SamSegmenter()
    print(f"Loading SAM on {sam.device}...", flush=True)
    sam.load()
    rows, timings = [], {"first": [], "next": []}
    for name, (folder, limit) in DATASETS.items():
        run_dataset(sam, name, folder, args.limit or limit, rows, timings)
    metrics = summarise(rows)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    with open(OUT / "objects.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = write_summary(metrics, timings, sam.device)
    (OUT / "summary.md").write_text(summary, encoding="utf-8")

    draw_examples(rows, OUT / "examples.jpg", sam)
    print(summary)


if __name__ == "__main__":
    main()
