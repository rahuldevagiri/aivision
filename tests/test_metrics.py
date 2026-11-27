"""Tests for our own IoU and mAP code.

Small hand-made cases check the rules one by one. The last test compares the
results on random data with pycocotools, the official COCO evaluation code.
"""
import contextlib
import io
import math
import random

import numpy as np
import pytest

from metrics import average_precision, best_f1_threshold, evaluate, iou_matrix, match_predictions

CATS = [{"id": 1, "name": "helmet"}, {"id": 2, "name": "vest"}]


def gt(image_id, bbox, cat=1):
    return {"image_id": image_id, "category_id": cat, "bbox": bbox}


def pred(image_id, bbox, score, cat=1):
    return {"image_id": image_id, "category_id": cat, "bbox": bbox, "score": score}


# ---------- IoU ----------

def test_iou_of_identical_boxes_is_one():
    assert iou_matrix([[10, 10, 20, 20]], [[10, 10, 20, 20]])[0, 0] == pytest.approx(1)


def test_iou_of_separate_boxes_is_zero():
    assert iou_matrix([[0, 0, 10, 10]], [[20, 20, 10, 10]])[0, 0] == 0


def test_iou_of_half_shifted_boxes():
    # Overlap 5x10 = 50, union 100 + 100 - 50 = 150.
    assert iou_matrix([[0, 0, 10, 10]], [[5, 0, 10, 10]])[0, 0] == pytest.approx(50 / 150)


def test_iou_matrix_shape():
    assert iou_matrix(np.zeros((3, 4)) + 1, np.ones((5, 4))).shape == (3, 5)
    assert iou_matrix([], [[0, 0, 1, 1]]).shape == (0, 1)


# ---------- matching and AP ----------

def test_perfect_predictions_give_ap_one():
    gts = [gt(1, [0, 0, 10, 10]), gt(2, [5, 5, 20, 20])]
    preds = [pred(1, [0, 0, 10, 10], 0.9), pred(2, [5, 5, 20, 20], 0.8)]
    _, is_tp, _, n_gt = match_predictions(gts, preds, 0.5)
    assert average_precision(is_tp, n_gt) == pytest.approx(1)


def test_duplicate_box_is_a_false_positive():
    gts = [gt(1, [0, 0, 10, 10])]
    preds = [pred(1, [0, 0, 10, 10], 0.9), pred(1, [1, 0, 10, 10], 0.8)]
    _, is_tp, _, _ = match_predictions(gts, preds, 0.5)
    assert is_tp.tolist() == [True, False]


def test_confident_false_positive_halves_ap():
    # Ranked: wrong box (0.9), then the right one (0.8). Full recall is only
    # reached at precision 1/2, so every recall point scores 0.5.
    gts = [gt(1, [0, 0, 10, 10])]
    preds = [pred(1, [50, 50, 10, 10], 0.9), pred(1, [0, 0, 10, 10], 0.8)]
    _, is_tp, _, n_gt = match_predictions(gts, preds, 0.5)
    assert average_precision(is_tp, n_gt) == pytest.approx(0.5)


def test_missed_box_caps_ap_at_found_share():
    # One of two boxes found, with precision 1: recall points 0..0.5 score 1, the rest 0.
    gts = [gt(1, [0, 0, 10, 10]), gt(1, [50, 50, 10, 10])]
    _, is_tp, _, n_gt = match_predictions(gts, [pred(1, [0, 0, 10, 10], 0.9)], 0.5)
    assert average_precision(is_tp, n_gt) == pytest.approx(51 / 101)


def test_low_overlap_is_a_miss_at_strict_iou():
    gts = [gt(1, [0, 0, 10, 10])]
    preds = [pred(1, [3, 0, 10, 10], 0.9)]   # IoU = 70 / 130 = 0.54
    assert match_predictions(gts, preds, 0.5)[1].tolist() == [True]
    assert match_predictions(gts, preds, 0.75)[1].tolist() == [False]


def test_class_without_predictions_scores_zero_and_class_without_gt_is_skipped():
    gts = [gt(1, [0, 0, 10, 10])]
    result = evaluate(gts, [], CATS)
    assert result["per_class"]["helmet"]["ap50"] == 0
    assert math.isnan(result["per_class"]["vest"]["ap50"])   # no vest in the data at all
    assert result["map50"] == 0                               # vest is left out, not counted as 0


def test_best_f1_threshold_drops_the_weak_false_positive():
    gts = [gt(1, [0, 0, 10, 10]), gt(2, [0, 0, 10, 10])]
    preds = [pred(1, [0, 0, 10, 10], 0.9), pred(2, [0, 0, 10, 10], 0.7), pred(3, [0, 0, 10, 10], 0.3)]
    scores, is_tp, _, n_gt = match_predictions(gts, preds, 0.5)
    best = best_f1_threshold(scores, is_tp, n_gt)
    assert best["threshold"] == pytest.approx(0.7)
    assert (best["precision"], best["recall"], best["f1"]) == (1, 1, 1)


def test_evaluate_reports_precision_and_recall_at_the_app_threshold():
    gts = [gt(1, [0, 0, 10, 10]), gt(2, [0, 0, 10, 10])]
    preds = [pred(1, [0, 0, 10, 10], 0.5), pred(2, [0, 0, 10, 10], 0.1)]
    at = evaluate(gts, preds, CATS, app_threshold=0.2)["per_class"]["helmet"]["at_app_threshold"]
    assert (at["tp"], at["fp"], at["fn"]) == (1, 0, 1)
    assert at["precision"] == 1 and at["recall"] == 0.5


# ---------- agreement with the official COCO code ----------

def random_dataset(seed=0, images=40):
    """Ground truth plus noisy predictions: shifted boxes, duplicates, misses and false alarms."""
    rng = random.Random(seed)
    gts, preds = [], []
    for image_id in range(1, images + 1):
        for _ in range(rng.randint(0, 6)):
            cat = rng.choice([1, 2])
            x, y, w, h = rng.uniform(0, 500), rng.uniform(0, 500), rng.uniform(10, 150), rng.uniform(10, 150)
            gts.append(gt(image_id, [x, y, w, h], cat))
            if rng.random() < 0.8:   # found, with some position error
                j = lambda v: v + rng.gauss(0, 0.12 * min(w, h))
                preds.append(pred(image_id, [j(x), j(y), max(1, j(w)), max(1, j(h))], rng.random(), cat))
            if rng.random() < 0.2:   # duplicate
                preds.append(pred(image_id, [x + 4, y + 4, w, h], rng.random(), cat))
        for _ in range(rng.randint(0, 3)):   # false alarms
            preds.append(pred(image_id, [rng.uniform(0, 500), rng.uniform(0, 500), 40, 40],
                              rng.random(), rng.choice([1, 2])))
    return gts, preds


def coco_eval(gts, preds):
    COCO = pytest.importorskip("pycocotools.coco").COCO
    COCOeval = pytest.importorskip("pycocotools.cocoeval").COCOeval
    data = {
        "images": [{"id": i} for i in sorted({g["image_id"] for g in gts} | {p["image_id"] for p in preds})],
        "annotations": [{**g, "id": k + 1, "area": g["bbox"][2] * g["bbox"][3], "iscrowd": 0}
                        for k, g in enumerate(gts)],
        "categories": CATS,
    }
    with contextlib.redirect_stdout(io.StringIO()):   # pycocotools prints a lot
        coco_gt = COCO()
        coco_gt.dataset = data
        coco_gt.createIndex()
        coco_eval = COCOeval(coco_gt, coco_gt.loadRes(preds), "bbox")
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
    return coco_eval


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_pycocotools(seed):
    gts, preds = random_dataset(seed)
    official = coco_eval(gts, preds)
    ours = evaluate(gts, preds, CATS)

    assert ours["map"] == pytest.approx(official.stats[0], abs=1e-6)    # mAP@[.5:.95]
    assert ours["map50"] == pytest.approx(official.stats[1], abs=1e-6)
    assert ours["map75"] == pytest.approx(official.stats[2], abs=1e-6)
    for k, cat in enumerate(CATS):   # per class, IoU 0.5
        p = official.eval["precision"][0, :, k, 0, 2]
        assert ours["per_class"][cat["name"]]["ap50"] == pytest.approx(p[p > -1].mean(), abs=1e-6)
