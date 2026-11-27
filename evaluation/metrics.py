"""Detection metrics written from scratch with numpy: IoU, precision/recall, AP and mAP.

They follow the COCO rules, so the numbers can be compared with published results:
  * A prediction is correct (true positive) if it has the right class and overlaps a
    not-yet-matched ground-truth box with IoU >= threshold. Predictions are matched
    in order of score, highest first, so a duplicate box counts as a false positive.
  * AP is the area under the precision-recall curve, sampled at 101 recall points
    (0, 0.01, ..., 1) after making precision non-increasing.
  * mAP@0.5 uses IoU 0.5; mAP@[.5:.95] averages AP over IoU 0.50, 0.55, ..., 0.95.
tests/test_metrics.py checks the results against the official pycocotools code.

Boxes are COCO style everywhere: [x, y, width, height] in pixels.
Ground truth: {"image_id", "category_id", "bbox"}. Predictions add "score".
"""
from collections import defaultdict

import numpy as np

COCO_IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)
RECALL_POINTS = np.linspace(0, 1, 101)
MAX_DETECTIONS = 100   # per image and class, as in COCO


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of every box in a (N, 4) with every box in b (M, 4). Returns (N, M)."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    ax1, ay1, ax2, ay2 = a[:, 0], a[:, 1], a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx1, by1, bx2, by2 = b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    # Overlap rectangle of each pair; negative width or height means no overlap.
    inter_w = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(ax1[:, None], bx1[None]), 0, None)
    inter_h = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(ay1[:, None], by1[None]), 0, None)
    inter = inter_w * inter_h
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


def match_predictions(gts: list[dict], preds: list[dict], iou_threshold: float):
    """Match the predictions of ONE class to its ground truth.

    Returns (scores, is_tp, ious, n_gt), with predictions sorted by score, highest first:
      is_tp[i]  True if prediction i found a ground-truth box
      ious[i]   IoU with that box (0 for false positives)
    """
    gt_by_image = defaultdict(list)
    for g in gts:
        gt_by_image[g["image_id"]].append(g["bbox"])
    pred_by_image = defaultdict(list)
    for p in preds:
        pred_by_image[p["image_id"]].append(p)

    scores, is_tp, ious = [], [], []
    for image_id, image_preds in pred_by_image.items():
        # Highest score first, at most MAX_DETECTIONS per image. A stable sort keeps ties in input order.
        image_preds = sorted(image_preds, key=lambda p: -p["score"])[:MAX_DETECTIONS]
        gt_boxes = gt_by_image.get(image_id, [])
        overlaps = iou_matrix([p["bbox"] for p in image_preds], gt_boxes)
        taken = np.zeros(len(gt_boxes), dtype=bool)
        for i, p in enumerate(image_preds):
            best, best_iou = -1, min(iou_threshold, 1 - 1e-10)
            for j in range(len(gt_boxes)):
                if not taken[j] and overlaps[i, j] >= best_iou:
                    best, best_iou = j, overlaps[i, j]
            if best >= 0:
                taken[best] = True
            scores.append(p["score"])
            is_tp.append(best >= 0)
            ious.append(overlaps[i, best] if best >= 0 else 0.0)

    order = np.argsort(-np.asarray(scores, dtype=float), kind="mergesort")
    return (np.asarray(scores, dtype=float)[order], np.asarray(is_tp, dtype=bool)[order],
            np.asarray(ious, dtype=float)[order], len(gts))


def precision_recall(is_tp: np.ndarray, n_gt: int) -> tuple[np.ndarray, np.ndarray]:
    """Precision and recall after keeping the top 1, 2, 3, ... predictions."""
    tp = np.cumsum(is_tp)
    fp = np.cumsum(~is_tp)
    recall = tp / n_gt if n_gt else np.zeros(len(tp))
    precision = tp / np.maximum(tp + fp, np.finfo(float).eps)
    return precision, recall


def average_precision(is_tp: np.ndarray, n_gt: int) -> float:
    """COCO 101-point AP. NaN if the class has no ground truth (it is then left out of mAP)."""
    if n_gt == 0:
        return float("nan")
    if len(is_tp) == 0:
        return 0.0
    precision, recall = precision_recall(is_tp, n_gt)
    # Make precision non-increasing from right to left: the best precision
    # reachable at this recall or any higher recall.
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    # For each recall point, the first prediction reaching it. Points never reached score 0.
    idx = np.searchsorted(recall, RECALL_POINTS, side="left")
    sampled = np.where(idx < len(precision), precision[np.minimum(idx, len(precision) - 1)], 0.0)
    return float(sampled.mean())


def operating_point(scores: np.ndarray, is_tp: np.ndarray, n_gt: int, threshold: float) -> dict:
    """Precision, recall and F1 when only predictions with score >= threshold are kept."""
    keep = scores >= threshold
    tp, fp = int(is_tp[keep].sum()), int((~is_tp[keep]).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / n_gt if n_gt else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"threshold": float(threshold), "tp": tp, "fp": fp, "fn": n_gt - tp,
            "precision": precision, "recall": recall, "f1": f1}


def best_f1_threshold(scores: np.ndarray, is_tp: np.ndarray, n_gt: int) -> dict:
    """The score threshold that gives the highest F1: a sensible per-class default for the app."""
    if len(scores) == 0 or n_gt == 0:
        return operating_point(scores, is_tp, n_gt, 1.0)
    precision, recall = precision_recall(is_tp, n_gt)
    f1 = 2 * precision * recall / np.maximum(precision + recall, np.finfo(float).eps)
    return operating_point(scores, is_tp, n_gt, scores[int(np.argmax(f1))])


def evaluate(gts: list[dict], preds: list[dict], categories: list[dict],
             app_threshold: float = 0.2) -> dict:
    """All metrics, per class and overall.

    categories: [{"id": 1, "name": "person"}, ...] as in a COCO file.
    app_threshold: the score threshold the app uses, to report precision and recall there.
    """
    per_class = {}
    for cat in categories:
        cat_gts = [g for g in gts if g["category_id"] == cat["id"]]
        cat_preds = [p for p in preds if p["category_id"] == cat["id"]]

        ap_by_iou = {}
        for t in COCO_IOU_THRESHOLDS:
            _, is_tp, _, n_gt = match_predictions(cat_gts, cat_preds, t)
            ap_by_iou[round(float(t), 2)] = average_precision(is_tp, n_gt)

        scores, is_tp, ious, n_gt = match_predictions(cat_gts, cat_preds, 0.5)
        precision, recall = precision_recall(is_tp, n_gt)
        per_class[cat["name"]] = {
            "n_gt": n_gt,
            "n_pred": len(cat_preds),
            "ap50": ap_by_iou[0.5],
            "ap75": ap_by_iou[0.75],
            "ap": float(np.mean(list(ap_by_iou.values()))) if n_gt else float("nan"),
            "mean_iou_tp": float(ious[is_tp].mean()) if is_tp.any() else float("nan"),
            "at_app_threshold": operating_point(scores, is_tp, n_gt, app_threshold),
            "best_f1": best_f1_threshold(scores, is_tp, n_gt),
            # The curve at IoU 0.5, thinned to at most 200 points for plotting.
            "pr_curve": thin_curve(recall, precision),
        }

    def mean_of(key):
        values = [c[key] for c in per_class.values() if not np.isnan(c[key])]
        return float(np.mean(values)) if values else float("nan")

    return {"map50": mean_of("ap50"), "map75": mean_of("ap75"), "map": mean_of("ap"),
            "mean_iou_tp": mean_of("mean_iou_tp"), "app_threshold": app_threshold,
            "per_class": per_class}


def thin_curve(recall: np.ndarray, precision: np.ndarray, points: int = 200) -> dict:
    if len(recall) > points:
        idx = np.linspace(0, len(recall) - 1, points).round().astype(int)
        recall, precision = recall[idx], precision[idx]
    return {"recall": [round(float(r), 4) for r in recall],
            "precision": [round(float(p), 4) for p in precision]}
