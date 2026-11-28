"""Score saved predictions against ground truth, with our own metrics (metrics.py).

Usage (from the project root):
    python evaluation/evaluate.py
    python evaluation/evaluate.py --pred results/other_model/predictions.json --out results/other_model

Writes into the output folder:
    metrics.json    every number, per class and overall
    metrics.md      a table for the report
    pr_curves.png   precision-recall curve per class at IoU 0.5
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # draw to files only, no window
import matplotlib.pyplot as plt  # noqa: E402

from metrics import evaluate  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def fmt(value: float) -> str:
    return "-" if math.isnan(value) else f"{value:.3f}"


def markdown_table(result: dict, title: str) -> str:
    t = result["app_threshold"]
    lines = [
        f"# {title}",
        "",
        f"mAP@0.5 **{fmt(result['map50'])}**, mAP@0.75 {fmt(result['map75'])}, "
        f"mAP@[.5:.95] {fmt(result['map'])}, mean IoU of correct boxes {fmt(result['mean_iou_tp'])}",
        "",
        f"| Class | GT boxes | AP@0.5 | AP@[.5:.95] | Mean IoU | P @ {t} | R @ {t} | Best-F1 threshold | P | R | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, c in result["per_class"].items():
        a, b = c["at_app_threshold"], c["best_f1"]
        lines.append(
            f"| {name} | {c['n_gt']} | {fmt(c['ap50'])} | {fmt(c['ap'])} | {fmt(c['mean_iou_tp'])} "
            f"| {fmt(a['precision'])} | {fmt(a['recall'])} "
            f"| {b['threshold']:.2f} | {fmt(b['precision'])} | {fmt(b['recall'])} | {fmt(b['f1'])} |"
        )
    lines += [
        "",
        f"P/R @ {t}: precision and recall with the app's default score threshold. "
        "Best-F1 threshold: the score threshold with the best balance of precision and recall for that class.",
        "",
    ]
    return "\n".join(lines)


def plot_pr_curves(result: dict, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 5.5))
    classes = list(result["per_class"].items())
    if len(classes) > 12:   # 80 COCO curves are unreadable: show the 6 best and 6 worst classes
        ranked = sorted((c for c in classes if not math.isnan(c[1]["ap50"])), key=lambda c: -c[1]["ap50"])
        classes = ranked[:6] + ranked[-6:]
        title += " (6 best, 6 worst classes)"
    for name, c in classes:
        curve = c["pr_curve"]
        if curve["recall"]:
            ax.plot(curve["recall"], curve["precision"], label=f"{name} (AP50 {fmt(c['ap50'])})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title(f"{title}: precision-recall at IoU 0.5")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gt", type=Path, default=ROOT / "data/datasets/sh17_subset/annotations.json")
    parser.add_argument("--pred", type=Path, default=ROOT / "results/owlv2_zero_shot/predictions.json")
    parser.add_argument("--out", type=Path, default=None, help="default: the predictions' folder")
    parser.add_argument("--title", default="OWLv2 zero-shot on SH17 (500 images)")
    parser.add_argument("--app-threshold", type=float, default=0.2)
    args = parser.parse_args()
    out = args.out or args.pred.parent

    coco = json.loads(args.gt.read_text())
    preds = json.loads(args.pred.read_text())
    # Score only the images the model was run on, so a --limit run is scored fairly.
    # (Images where the model found nothing still count: their boxes are all misses.)
    images = coco["images"]
    run_info = args.pred.parent / "run_info.json"
    if run_info.exists():
        images = images[: json.loads(run_info.read_text())["images"]]
    image_ids = {img["id"] for img in images}
    gts = [a for a in coco["annotations"] if a["image_id"] in image_ids]

    result = evaluate(gts, preds, coco["categories"], app_threshold=args.app_threshold)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    table = markdown_table(result, args.title)
    (out / "metrics.md").write_text(table, encoding="utf-8")
    plot_pr_curves(result, out / "pr_curves.png", args.title)
    print(table)


if __name__ == "__main__":
    main()
