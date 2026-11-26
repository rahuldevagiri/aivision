"""Build a COCO-format subset of SH17 for annotation and evaluation.

SH17 ships YOLO labels (one .txt per image, normalised centre x/y, width, height).
This script:
  1. keeps only the classes our tool works with,
  2. picks a subset of images, preferring the rare classes (helmet, safety-vest),
  3. shrinks large photos so the longest side is at most --max-side pixels,
  4. writes the images plus one COCO annotations.json.

Usage (from the project root):
    python scripts/sh17_to_coco.py --split val --n 500
"""
import argparse
import json
import random
from pathlib import Path

from PIL import Image

# Class order of the YOLO label ids, index = id.
# Verified by matching every YOLO box to its named box in voc_labels/*.xml.
# NOTE: this differs from the class list in the SH17 README.
SH17_CLASSES = [
    "person", "ear", "ear-mufs", "face", "face-guard", "face-mask-medical", "foot",
    "tools", "glasses", "gloves", "helmet", "hands", "head", "medical-suit", "shoes",
    "safety-suit", "safety-vest",
]

# Classes our tool annotates. The order here sets the COCO category ids (1, 2, 3, ...).
KEEP = ["person", "head", "helmet", "safety-vest", "gloves", "glasses"]
RARE = {"helmet", "safety-vest"}


def read_yolo(label_path: Path, width: int, height: int) -> list[dict]:
    """Read one YOLO label file and return boxes in image pixels (top-left x, y, w, h)."""
    boxes = []
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        name = SH17_CLASSES[int(parts[0])]
        if name not in KEEP:
            continue
        cx, cy, w, h = (float(v) for v in parts[1:])
        x1 = max((cx - w / 2) * width, 0.0)
        y1 = max((cy - h / 2) * height, 0.0)
        x2 = min((cx + w / 2) * width, float(width))
        y2 = min((cy + h / 2) * height, float(height))
        if x2 - x1 >= 1 and y2 - y1 >= 1:
            boxes.append({"class_name": name, "x": x1, "y": y1, "w": x2 - x1, "h": y2 - y1})
    return boxes


def choose_images(candidates: list[dict], n: int, seed: int) -> list[dict]:
    """Pick n images: all images with a rare class first, then random others."""
    rng = random.Random(seed)   # fixed seed: the same subset every run, so results are reproducible
    rare = [c for c in candidates if any(b["class_name"] in RARE for b in c["boxes"])]
    common = [c for c in candidates if c not in rare]
    rng.shuffle(rare)
    rng.shuffle(common)
    chosen = (rare + common)[:n]
    return sorted(chosen, key=lambda c: c["file_name"])


def resize_and_save(src: Path, dst: Path, max_side: int) -> tuple[float, int, int]:
    """Save a shrunken RGB JPEG copy. Returns (scale, new_width, new_height).

    The copy has no EXIF data, so no viewer can rotate it away from the labels.
    """
    with Image.open(src) as image:
        image = image.convert("RGB")
        scale = min(1.0, max_side / max(image.size))
        size = (round(image.width * scale), round(image.height * scale))
        if scale < 1.0:
            image = image.resize(size, Image.LANCZOS)
        dst.parent.mkdir(parents=True, exist_ok=True)
        image.save(dst, format="JPEG", quality=92)
    return scale, size[0], size[1]


def build_coco(records: list[dict]) -> dict:
    """records: [{file_name, width, height, boxes}] with boxes already scaled."""
    categories = [{"id": i + 1, "name": name} for i, name in enumerate(KEEP)]
    category_id = {c["name"]: c["id"] for c in categories}
    images, annotations = [], []
    for image_id, record in enumerate(records, start=1):
        images.append({"id": image_id, "file_name": record["file_name"],
                       "width": record["width"], "height": record["height"]})
        for b in record["boxes"]:
            annotations.append({
                "id": len(annotations) + 1,
                "image_id": image_id,
                "category_id": category_id[b["class_name"]],
                "bbox": [round(b["x"], 2), round(b["y"], 2), round(b["w"], 2), round(b["h"], 2)],
                "area": round(b["w"] * b["h"], 2),
                "iscrowd": 0,
            })
    return {"images": images, "annotations": annotations, "categories": categories}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, default=Path("data/datasets/sh17"))
    parser.add_argument("--out", type=Path, default=Path("data/datasets/sh17_subset"))
    parser.add_argument("--split", choices=["train", "val"], default="val")
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--max-side", type=int, default=1920)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    names = (args.src / f"{args.split}_files.txt").read_text().split()
    candidates = []
    for name in names:
        with Image.open(args.src / "images" / name) as image:   # reads the header only, fast
            width, height = image.size
        boxes = read_yolo(args.src / "labels" / f"{Path(name).stem}.txt", width, height)
        if boxes:
            candidates.append({"file_name": name, "width": width, "height": height, "boxes": boxes})

    chosen = choose_images(candidates, args.n, args.seed)
    records = []
    for i, c in enumerate(chosen, start=1):
        out_name = f"{Path(c['file_name']).stem}.jpg"
        scale, width, height = resize_and_save(
            args.src / "images" / c["file_name"], args.out / "images" / out_name, args.max_side)
        boxes = [{**b, "x": b["x"] * scale, "y": b["y"] * scale, "w": b["w"] * scale, "h": b["h"] * scale}
                 for b in c["boxes"]]
        records.append({"file_name": out_name, "width": width, "height": height, "boxes": boxes})
        if i % 50 == 0:
            print(f"  {i}/{len(chosen)} images written")

    coco = build_coco(records)
    (args.out / "annotations.json").write_text(json.dumps(coco, indent=1))

    print(f"\n{args.split} split: {len(names)} images, {len(candidates)} with kept classes, "
          f"{len(records)} chosen -> {args.out}")
    print(f"{'class':<12} {'boxes':>6} {'images':>7}")
    for category in coco["categories"]:
        anns = [a for a in coco["annotations"] if a["category_id"] == category["id"]]
        print(f"{category['name']:<12} {len(anns):>6} {len({a['image_id'] for a in anns}):>7}")


if __name__ == "__main__":
    main()
