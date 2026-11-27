# Evaluation

Our own detection metrics and the scripts that measure the models on the SH17 subset.

| File | What it does |
|---|---|
| `metrics.py` | IoU, precision, recall, AP and mAP (COCO rules), written with NumPy |
| `predict_owlv2.py` | Runs OWLv2 zero-shot on any COCO-format dataset and saves its predictions |
| `evaluate.py` | Scores saved predictions: `metrics.json`, `metrics.md`, `pr_curves.png` |

Run from the project root (the subset must exist, see `scripts/sh17_to_coco.py`):

```
python evaluation/predict_owlv2.py --labels templates/ppe.json   # about 9 minutes on a GTX 1650
python evaluation/evaluate.py
```

Scoring is separate from predicting, so the slow model run happens once and any
other model's predictions (same COCO results format) can be scored the same way:

```
python evaluation/evaluate.py --pred results/<model>/predictions.json --title "<model> on SH17"
```

`tests/test_metrics.py` checks `metrics.py` against hand-made cases and against
pycocotools, the official COCO evaluation code (they agree to 6 decimal places).

Without `--labels`, each category is asked for by its plain name ("a <name>"), exactly
as the app does for a new label. That is the fair test for a new domain: no tuning.
The SH17 results in `results/owlv2_zero_shot/` used the tuned example label set
`templates/ppe.json`.
