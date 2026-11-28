"""Make a small, random COCO val2017 subset for evaluation: street and everyday scenes, 80 classes.

COCO annotations: CC BY 4.0. Images: from Flickr, under the COCO terms of use.
The images are fetched one by one from the official COCO server, so the 1 GB image
zip is not needed. A fixed seed makes the subset the same on every computer.

Crowd boxes ("iscrowd": a group of people marked as one region) are left out:
our metrics, like most simple ones, do not handle them. Official COCO numbers ignore
detections on crowd regions instead, so results are comparable but not identical.

Usage (from the project root, with annotations_trainval2017.zip in data/datasets/coco_raw):
    python scripts/coco_subset.py
Writes data/datasets/coco_val300/annotations.json and data/datasets/coco_val300/images/.
"""
import argparse
import json
import random
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MEMBER = "annotations/instances_val2017.json"


def choose_images(coco: dict, count: int, seed: int) -> list[dict]:
    """Random images that have at least one non-crowd box."""
    with_boxes = {a["image_id"] for a in coco["annotations"] if not a["iscrowd"]}
    candidates = sorted((img for img in coco["images"] if img["id"] in with_boxes), key=lambda img: img["id"])
    return random.Random(seed).sample(candidates, count)


def build_subset(coco: dict, images: list[dict]) -> dict:
    ids = {img["id"] for img in images}
    return {
        "images": [{k: img[k] for k in ("id", "file_name", "width", "height")} for img in images],
        "annotations": [{k: a[k] for k in ("id", "image_id", "category_id", "bbox", "area")} | {"iscrowd": 0}
                        for a in coco["annotations"] if a["image_id"] in ids and not a["iscrowd"]],
        "categories": [{"id": c["id"], "name": c["name"]} for c in coco["categories"]],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zip", type=Path, default=ROOT / "data/datasets/coco_raw/annotations_trainval2017.zip")
    parser.add_argument("--out", type=Path, default=ROOT / "data/datasets/coco_val300")
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    with zipfile.ZipFile(args.zip) as z:
        coco = json.loads(z.read(MEMBER))
    images = choose_images(coco, args.count, args.seed)
    by_id = {img["id"]: img for img in coco["images"]}

    (args.out / "images").mkdir(parents=True, exist_ok=True)
    for i, img in enumerate(images, start=1):
        target = args.out / "images" / img["file_name"]
        if not target.exists():
            urllib.request.urlretrieve(by_id[img["id"]]["coco_url"], target)
            time.sleep(0.05)   # be gentle with the server
        if i % 50 == 0:
            print(f"{i}/{len(images)} images")
    subset = build_subset(coco, images)
    (args.out / "annotations.json").write_text(json.dumps(subset))
    print(f"{len(subset['images'])} images, {len(subset['annotations'])} boxes, "
          f"{len({a['category_id'] for a in subset['annotations']})} of 80 classes present")


if __name__ == "__main__":
    main()
