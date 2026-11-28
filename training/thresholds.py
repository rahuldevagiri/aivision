"""Measure a trained model's best score threshold per label and save it as thresholds.json.

The app uses these as the starting thresholds when a project switches to the model
(fine-tuned models are much more confident than OWLv2, so 0.2 would show too much).
train.py runs this by itself after training; this script does it for an existing model.

Use validation images, not the test images, so the test score stays untouched.

Usage (from the project root):
    python training/thresholds.py --model data/models/bccd_r18 --dataset data/datasets/bccd_val
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import CocoDetection, collate  # noqa: E402
from train import validate  # noqa: E402


def best_thresholds(result: dict) -> dict[str, float]:
    """Best-F1 threshold per label from an evaluate() result, rounded down to 2 decimals
    so the best-scoring box itself still passes."""
    return {name: max(int(c["best_f1"]["threshold"] * 100) / 100, 0.01)
            for name, c in result["per_class"].items() if c["n_gt"] > 0}


def measure(model, dataset: Path, classes: list[str], device: str, batch: int = 8) -> tuple[dict, dict]:
    loader = DataLoader(CocoDetection(dataset, classes=classes), batch_size=batch, collate_fn=collate)
    result = validate(model, loader, classes, device)
    return best_thresholds(result), result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True, help="validation images (COCO folder)")
    args = parser.parse_args()

    from transformers import RTDetrForObjectDetection
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = RTDetrForObjectDetection.from_pretrained(args.model).to(device).eval()
    classes = json.loads((args.model / "classes.json").read_text())
    thresholds, result = measure(model, args.dataset, classes, device)
    (args.model / "thresholds.json").write_text(json.dumps(thresholds, indent=2))
    print(f"validation mAP@0.5 {result['map50']:.3f}, thresholds {thresholds}")


if __name__ == "__main__":
    main()
