"""Run OWLv2 zero-shot on the SH17 subset and save its predictions.

Usage (from the project root):
    python evaluation/predict_owlv2.py
    python evaluation/predict_owlv2.py --limit 20          # quick try on 20 images

Writes results/owlv2_zero_shot/predictions.json in the COCO results format
([{"image_id", "category_id", "bbox", "score"}, ...]) and run_info.json with timing.
Scoring is a separate step (evaluate.py), so the slow model run happens only once.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))   # so "app.models.owlv2" can be imported

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from tqdm import tqdm  # noqa: E402

from app.models.owlv2 import DEFAULT_PROMPTS, Owlv2Detector  # noqa: E402

# Low on purpose: AP needs the whole precision-recall curve, including weak predictions.
# The app's own threshold (0.2) is applied later, in evaluate.py.
PREDICT_THRESHOLD = 0.05


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--subset", type=Path, default=ROOT / "data/datasets/sh17_subset")
    parser.add_argument("--out", type=Path, default=ROOT / "results/owlv2_zero_shot")
    parser.add_argument("--limit", type=int, default=None, help="only the first N images")
    args = parser.parse_args()

    coco = json.loads((args.subset / "annotations.json").read_text())
    category_id = {c["name"]: c["id"] for c in coco["categories"]}
    images = coco["images"][: args.limit]
    # Same prompts as the app, limited to the dataset's classes, distractors included.
    prompts = {text: c for text, c in DEFAULT_PROMPTS.items() if c is None or c in category_id}

    detector = Owlv2Detector()
    started = time.perf_counter()
    detector.load()
    load_seconds = time.perf_counter() - started

    predictions, seconds = [], []
    for image_info in tqdm(images, desc="OWLv2"):
        with Image.open(args.subset / "images" / image_info["file_name"]) as image:
            t0 = time.perf_counter()
            detections = detector.detect(image, prompts, threshold=PREDICT_THRESHOLD)
            seconds.append(time.perf_counter() - t0)
        for d in detections:
            predictions.append({
                "image_id": image_info["id"],
                "category_id": category_id[d.class_name],
                "bbox": [round(d.x, 2), round(d.y, 2), round(d.w, 2), round(d.h, 2)],
                "score": round(d.score, 5),
            })

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "predictions.json").write_text(json.dumps(predictions))
    run_info = {
        "model": detector.model_id,
        "device": detector.device,
        "gpu": torch.cuda.get_device_name(0) if detector.device == "cuda" else None,
        "prompts": prompts,
        "predict_threshold": PREDICT_THRESHOLD,
        "images": len(images),
        "predictions": len(predictions),
        "load_seconds": round(load_seconds, 1),
        "mean_seconds_per_image": round(sum(seconds) / len(seconds), 3),
        "median_seconds_per_image": round(sorted(seconds)[len(seconds) // 2], 3),
    }
    (args.out / "run_info.json").write_text(json.dumps(run_info, indent=2))
    print(json.dumps(run_info, indent=2))


if __name__ == "__main__":
    main()
