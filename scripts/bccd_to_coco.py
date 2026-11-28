"""Convert the BCCD blood-cell dataset (Pascal VOC XML) into a COCO subset for evaluation.

BCCD: Shenggan/BCCD_Dataset on GitHub, MIT licence. 364 microscope images of blood
smears with boxes for red blood cells (RBC), white blood cells (WBC) and platelets.
Only the official test split is used, so a later fine-tuning run can train on the rest.

Usage (from the project root, after unzipping master.zip in data/datasets/bccd_raw):
    python scripts/bccd_to_coco.py
Writes data/datasets/bccd_test/annotations.json and data/datasets/bccd_test/images/.
"""
import argparse
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["RBC", "WBC", "Platelets"]


def read_voc(xml_text: str) -> tuple[int, int, list[tuple[str, list[float]]]]:
    """(width, height, [(class, [x, y, w, h])]) from one VOC file. VOC counts pixels from 1."""
    root = ET.fromstring(xml_text)
    width = int(root.findtext("size/width"))
    height = int(root.findtext("size/height"))
    boxes = []
    for obj in root.iter("object"):
        name = obj.findtext("name").strip()
        b = obj.find("bndbox")
        xmin, ymin, xmax, ymax = (float(b.findtext(t)) for t in ("xmin", "ymin", "xmax", "ymax"))
        # BCCD has a few broken boxes: corners swapped, or sticking out of the image.
        # Put the corners in order first, then clip; a box fully outside ends up empty and is skipped.
        # VOC counts pixels from 1 and includes the last one, so xmin=1, xmax=10 is 10 pixels wide.
        lo_x, hi_x = sorted((xmin, xmax))
        lo_y, hi_y = sorted((ymin, ymax))
        x1, x2 = max(lo_x - 1, 0), min(hi_x, width)
        y1, y2 = max(lo_y - 1, 0), min(hi_y, height)
        if name in CLASSES and x2 - x1 >= 1 and y2 - y1 >= 1:
            boxes.append((name, [x1, y1, x2 - x1, y2 - y1]))
    return width, height, boxes


def build_coco(entries: list[tuple[str, int, int, list]]) -> dict:
    coco = {"images": [], "annotations": [],
            "categories": [{"id": i + 1, "name": c} for i, c in enumerate(CLASSES)]}
    for image_id, (file_name, width, height, boxes) in enumerate(entries, start=1):
        coco["images"].append({"id": image_id, "file_name": file_name, "width": width, "height": height})
        for name, bbox in boxes:
            coco["annotations"].append({
                "id": len(coco["annotations"]) + 1, "image_id": image_id,
                "category_id": CLASSES.index(name) + 1, "bbox": [round(v, 2) for v in bbox],
                "area": round(bbox[2] * bbox[3], 2), "iscrowd": 0})
    return coco


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=ROOT / "data/datasets/bccd_raw/BCCD_Dataset-master/BCCD")
    parser.add_argument("--out", type=Path, default=ROOT / "data/datasets/bccd_test")
    parser.add_argument("--split", default="test")
    args = parser.parse_args()

    names = (args.source / "ImageSets/Main" / f"{args.split}.txt").read_text().split()
    (args.out / "images").mkdir(parents=True, exist_ok=True)
    entries = []
    for name in names:
        width, height, boxes = read_voc((args.source / "Annotations" / f"{name}.xml").read_text())
        shutil.copy(args.source / "JPEGImages" / f"{name}.jpg", args.out / "images" / f"{name}.jpg")
        entries.append((f"{name}.jpg", width, height, boxes))
    coco = build_coco(entries)
    (args.out / "annotations.json").write_text(json.dumps(coco))
    counts = {c["name"]: sum(a["category_id"] == c["id"] for a in coco["annotations"]) for c in coco["categories"]}
    print(f"{len(coco['images'])} images, boxes per class: {counts}")


if __name__ == "__main__":
    main()
