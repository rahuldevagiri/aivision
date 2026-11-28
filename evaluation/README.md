# Evaluation

Our own detection metrics, and the scripts that measure the AI assistance on
three different image domains.

| File | What it does |
|---|---|
| `metrics.py` | IoU, precision, recall, AP and mAP (COCO rules), written with NumPy |
| `predict_owlv2.py` | Runs OWLv2 zero-shot on any COCO-format dataset and saves its predictions |
| `evaluate.py` | Scores saved predictions: `metrics.json`, `metrics.md`, `pr_curves.png` |
| `cross_domain.py` | Runs both of the above on every domain and writes `results/cross_domain/summary.md` |
| `experiments/` | One-off experiments behind design decisions (see below) |

`tests/test_metrics.py` checks `metrics.py` against hand-made cases and against
pycocotools, the official COCO evaluation code (they agree to 6 decimal places).

## The datasets

Each is turned into a COCO subset in `data/datasets/` (not in git) by a script in `scripts/`:

| Domain | Dataset | Script |
|---|---|---|
| Construction sites | SH17, 500 validation images | `scripts/sh17_to_coco.py` |
| Street and everyday scenes | COCO val2017, 300 random images, 80 classes | `scripts/coco_subset.py` |
| Blood smear microscopy | BCCD test split, 72 images | `scripts/bccd_to_coco.py` |

Sources and licences: `REFERENCES.md`.

## Running

From the project root:

```
python evaluation/cross_domain.py                 # every domain, about 30 minutes on a GTX 1650
python evaluation/cross_domain.py --only bccd     # one domain
```

Or one run by hand:

```
python evaluation/predict_owlv2.py --dataset data/datasets/bccd_test --labels templates/blood_cells.json --out results/my_run
python evaluation/evaluate.py --gt data/datasets/bccd_test/annotations.json --pred results/my_run/predictions.json
```

Without `--labels`, each category is asked for by its plain name, exactly as the app
does for a new label: the fair test for a new domain, with no tuning. `--exclusive`
switches back to the old decoding (one label per patch) for comparison.

Scoring is separate from predicting, so the slow model run happens once, and any
other model's predictions in the COCO results format can be scored the same way.

## Experiments

| Script | Question | Result in |
|---|---|---|
| `experiments/example_queries_other_images.py` | Can one example box replace a text prompt, in other images? | `results/example_queries/other_images.json` |
| `experiments/example_queries_same_image.py` | ...or find the other objects in the same image? | `results/example_queries/same_image.json` |
| `experiments/text_vs_example.py` | The same question on any dataset, each label scored alone | `results/text_vs_example/` |
| `experiments/calibration_check.py` | Do thresholds learned from reviews find the right values? | printed; see `notes/failure_cases.md` |

The findings, with tables, are in `notes/failure_cases.md`.
