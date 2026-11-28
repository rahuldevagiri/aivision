"""Does the AI assistance generalise? The same code on three image domains, no tuning.

Runs predict_owlv2.py and evaluate.py for every setting below, with the app's own
settings (every label scores every patch, cut-off 0.01, at most 100 boxes per label),
then writes results/cross_domain/summary.md.

  names only   each label is asked for by its plain name, exactly what a new user gets
  plain words  the labels keep their names, the prompt only says what they are in words
  names + ignore list   names only, plus the PPE ignore list (an ablation)
  hand-tuned   the first PPE label set, wording chosen by hand on single images (an ablation)

Needs the datasets made by scripts/sh17_to_coco.py, scripts/coco_subset.py and
scripts/bccd_to_coco.py. Takes about 30 minutes on a GTX 1650.

Usage (from the project root):
    python evaluation/cross_domain.py
    python evaluation/cross_domain.py --only bccd     # runs whose name contains "bccd"
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/cross_domain"
DATA = ROOT / "data/datasets"

RUNS = [
    # (name, domain, dataset folder, label set file or None, prompt style)
    ("sh17_names", "Construction sites (SH17, 500 images)", "sh17_subset", None, "names only"),
    ("sh17_names_ignore", "Construction sites (SH17, 500 images)", "sh17_subset",
     "evaluation/experiments/labelsets/ppe_names_with_ignore.json", "names + ignore list"),
    ("sh17_tuned", "Construction sites (SH17, 500 images)", "sh17_subset",
     "evaluation/experiments/labelsets/ppe_hand_tuned.json", "hand-tuned wording + ignore list"),
    ("coco_names", "Street and everyday scenes (COCO, 300 images, 80 classes)", "coco_val300", None, "names only"),
    ("bccd_names", "Blood smear microscopy (BCCD, 72 images)", "bccd_test", None, "names only"),
    ("bccd_plain", "Blood smear microscopy (BCCD, 72 images)", "bccd_test", "templates/blood_cells.json", "plain words"),
]


def run(name: str, dataset: str, labels: str | None) -> dict:
    out = OUT / name
    command = [sys.executable, "evaluation/predict_owlv2.py", "--dataset", str(DATA / dataset), "--out", str(out)]
    if labels:
        command += ["--labels", labels]
    subprocess.run(command, cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    subprocess.run([sys.executable, "evaluation/evaluate.py", "--gt", str(DATA / dataset / "annotations.json"),
                    "--pred", str(out / "predictions.json"), "--title", name],
                   cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    return json.loads((out / "metrics.json").read_text()) | {"run_info": json.loads((out / "run_info.json").read_text())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", default="", help="run only settings whose name contains this text")
    args = parser.parse_args()

    for name, _, dataset, labels, _ in RUNS:
        if args.only in name:
            print(f"running {name} ...", flush=True)
            run(name, dataset, labels)

    lines = ["# OWLv2 zero-shot on three image domains", "",
             "Same code and settings as the app: every label scores every patch, cut-off 0.01,",
             "at most 100 boxes per label and image. Metrics: our own code (evaluation/metrics.py).", "",
             "| Domain | Prompts | mAP@0.5 | mAP@[.5:.95] | Mean IoU of correct boxes | Seconds per image |",
             "|---|---|---:|---:|---:|---:|"]
    per_class = []
    for name, domain, _, _, style in RUNS:
        path = OUT / name / "metrics.json"
        if not path.exists():
            continue
        m = json.loads(path.read_text())
        info = json.loads((OUT / name / "run_info.json").read_text())
        lines.append(f"| {domain} | {style} | **{m['map50']:.3f}** | {m['map']:.3f} | "
                     f"{m['mean_iou_tp']:.3f} | {info['mean_seconds_per_image']:.2f} |")
        if len(m["per_class"]) <= 6:
            for label, c in m["per_class"].items():
                b = c["best_f1"]
                per_class.append(f"| {name} | {label} | {c['n_gt']} | {c['ap50']:.3f} | {b['threshold']:.2f} "
                                 f"| {b['precision']:.2f} | {b['recall']:.2f} |")
    lines += ["", "Per label (domains with few labels):", "",
              "| Run | Label | GT boxes | AP@0.5 | Best-F1 threshold | Precision | Recall |",
              "|---|---|---:|---:|---:|---:|---:|", *per_class, ""]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
