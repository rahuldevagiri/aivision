# Evaluation

Our own detection metrics and the scripts that measure the models on the SH17 subset.

| File | What it does |
|---|---|
| `metrics.py` | IoU, precision, recall, AP and mAP (COCO rules), written with NumPy |
| `predict_owlv2.py` | Runs OWLv2 zero-shot on the subset and saves its predictions |
| `evaluate.py` | Scores saved predictions: `metrics.json`, `metrics.md`, `pr_curves.png` |

Run from the project root (the subset must exist, see `scripts/sh17_to_coco.py`):

```
python evaluation/predict_owlv2.py      # about 9 minutes on a GTX 1650
python evaluation/evaluate.py
```

Scoring is separate from predicting, so the slow model run happens once and any
other model's predictions (same COCO results format) can be scored the same way:

```
python evaluation/evaluate.py --pred results/<model>/predictions.json --title "<model> on SH17"
```

`tests/test_metrics.py` checks `metrics.py` against hand-made cases and against
pycocotools, the official COCO evaluation code (they agree to 6 decimal places).
