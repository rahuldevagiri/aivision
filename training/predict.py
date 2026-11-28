"""Run a fine-tuned RT-DETR and save its predictions in the COCO results format.

RT-DETR outputs, per image, 300 candidate boxes ("queries"), each with one score per
label. decode() turns that into detections: our own code, like the OWLv2 decoding.

Usage (from the project root):
    python training/predict.py --model runs/bccd/best --dataset data/datasets/bccd_test --out results/finetuned/bccd
    python evaluation/evaluate.py --gt data/datasets/bccd_test/annotations.json --pred results/finetuned/bccd/predictions.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import INPUT_SIZE, to_model_input  # noqa: E402

MAX_DETECTIONS = 100   # per image, as in COCO evaluation


def decode(logits: torch.Tensor, boxes: torch.Tensor, image_size: tuple[int, int],
           threshold: float = 0.01, max_detections: int = MAX_DETECTIONS) -> list[tuple[int, float, list[float]]]:
    """One image: logits (queries, labels), boxes (queries, 4) as (cx, cy, w, h) in 0..1.

    Each (query, label) pair is a candidate, scored with a sigmoid, as RT-DETR was trained
    (one query may say "cat 0.6, dog 0.3"). The best max_detections pairs are kept; RT-DETR
    learns to avoid duplicates itself, so no NMS is needed.
    Returns [(label index, score, [x, y, w, h] in pixels)].
    """
    width, height = image_size
    scores = logits.sigmoid().flatten()
    top = scores.topk(min(max_detections, len(scores)))
    n_labels = logits.shape[1]
    found = []
    for score, flat in zip(top.values.tolist(), top.indices.tolist()):
        if score < threshold:
            break
        query, label = divmod(flat, n_labels)
        cx, cy, w, h = boxes[query].tolist()
        x1, y1 = max((cx - w / 2) * width, 0), max((cy - h / 2) * height, 0)
        x2, y2 = min((cx + w / 2) * width, width), min((cy + h / 2) * height, height)
        if x2 - x1 >= 1 and y2 - y1 >= 1:
            found.append((label, score, [x1, y1, x2 - x1, y2 - y1]))
    return found


@torch.inference_mode()
def predict_batch(model, pixels: torch.Tensor, sizes: list[tuple[int, int]], threshold: float = 0.01):
    out = model(pixel_values=pixels)
    return [decode(out.logits[i].float().cpu(), out.pred_boxes[i].float().cpu(), sizes[i], threshold)
            for i in range(len(sizes))]


def load_model(folder: Path, device: str):
    from transformers import RTDetrForObjectDetection   # imported here: tests of decode() need no model
    model = RTDetrForObjectDetection.from_pretrained(folder).to(device).eval()
    classes = json.loads((Path(folder) / "classes.json").read_text())
    return model, classes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="folder saved by train.py")
    parser.add_argument("--dataset", type=Path, required=True, help="COCO folder: annotations.json + images/")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.01)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, classes = load_model(args.model, device)
    coco = json.loads((args.dataset / "annotations.json").read_text())
    category_id = {c["name"]: c["id"] for c in coco["categories"]}

    predictions, seconds = [], []
    for info in coco["images"]:
        image = Image.open(args.dataset / "images" / info["file_name"]).convert("RGB")
        started = time.perf_counter()
        found = predict_batch(model, to_model_input(image)[None].to(device), [image.size], args.threshold)[0]
        seconds.append(time.perf_counter() - started)
        predictions += [{"image_id": info["id"], "category_id": category_id[classes[label]],
                         "bbox": [round(v, 2) for v in box], "score": round(score, 5)}
                        for label, score, box in found if classes[label] in category_id]

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "predictions.json").write_text(json.dumps(predictions))
    info = {"model": str(args.model), "dataset": str(args.dataset), "device": device, "images": len(coco["images"]),
            "predictions": len(predictions), "input_size": INPUT_SIZE,
            "mean_seconds_per_image": round(sum(seconds) / len(seconds), 3)}
    (args.out / "run_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
