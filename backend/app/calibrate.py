"""Learn each label's score threshold from the project's own review history.

On every finished image the user has kept, fixed, rejected or drawn boxes. Those
final boxes are taken as the truth, and the model's suggestions on the same images
are matched to them with the same rules as evaluation/metrics.py: same label,
IoU >= 0.5, highest score first, each box used once. That gives a precision-recall
curve per label; the threshold with the best F1 is suggested to the user.

A suggestion the user rejected but then drew by hand anyway still counts as correct,
because its box matches a final box. So the history measures the model, not the
reviewer's clicks. Nothing here knows about any dataset.
"""
import numpy as np

from app import db

IOU_MATCH = 0.5
MIN_BOXES = 8          # fewer final boxes than this: not enough history to trust a suggestion
MIN_SUGGESTIONS = 8


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of boxes given as rows of [x, y, w, h]."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    w = np.clip(np.minimum(a[:, None, 0] + a[:, None, 2], b[None, :, 0] + b[None, :, 2])
                - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    h = np.clip(np.minimum(a[:, None, 1] + a[:, None, 3], b[None, :, 1] + b[None, :, 3])
                - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = w * h
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def review_history(project_id: int, label_name: str, model_name: str) -> tuple[dict, dict]:
    """Suggestions of one model and final boxes of one label, on finished images where the model ran.
    Only that model's suggestions count: each model has its own score scale."""
    with db.get_conn() as conn:
        rows = conn.execute(
            "SELECT p.image_id, p.x, p.y, p.w, p.h, p.score FROM proposals p JOIN images i ON i.id = p.image_id "
            "WHERE i.project_id = ? AND i.status = 'done' AND p.class_name = ? AND p.decision != 'pending' "
            "AND p.model_name = ?", (project_id, label_name, model_name)).fetchall()
        suggestions = {}
        for r in rows:
            suggestions.setdefault(r["image_id"], []).append(([r["x"], r["y"], r["w"], r["h"]], r["score"]))
        boxes = {}
        for image_id in suggestions:
            boxes[image_id] = [[r["x"], r["y"], r["w"], r["h"]] for r in conn.execute(
                "SELECT x, y, w, h FROM annotations WHERE image_id = ? AND class_name = ?", (image_id, label_name))]
    # Images where the model ran but suggested nothing for this label also count:
    # their boxes of this label were all missed. They are rare and not tracked yet.
    return suggestions, boxes


def match(suggestions: dict, boxes: dict) -> tuple[np.ndarray, np.ndarray, int]:
    """Scores (highest first), whether each suggestion was right, and the number of final boxes."""
    scores, correct = [], []
    for image_id, items in suggestions.items():
        items = sorted(items, key=lambda item: -item[1])
        truth = boxes.get(image_id, [])
        overlaps = iou_matrix([box for box, _ in items], truth)
        taken = np.zeros(len(truth), bool)
        for i, (_, score) in enumerate(items):
            candidates = np.where(~taken & (overlaps[i] >= IOU_MATCH))[0] if len(truth) else []
            hit = len(candidates) > 0
            if hit:
                taken[candidates[np.argmax(overlaps[i][candidates])]] = True
            scores.append(score)
            correct.append(hit)
    order = np.argsort(-np.asarray(scores, float), kind="mergesort")
    return np.asarray(scores, float)[order], np.asarray(correct, bool)[order], sum(len(b) for b in boxes.values())


def at_threshold(scores: np.ndarray, correct: np.ndarray, n_boxes: int, threshold: float) -> dict:
    keep = scores >= threshold
    tp = int(correct[keep].sum())
    shown = int(keep.sum())
    precision = tp / shown if shown else 0.0
    recall = tp / n_boxes if n_boxes else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3)}


def suggest_threshold(project_id: int, label: dict, current: float, model_name: str) -> dict:
    suggestions, boxes = review_history(project_id, label["name"], model_name)
    scores, correct, n_boxes = match(suggestions, boxes)
    result = {
        "label_id": label["id"], "label": label["name"], "model": model_name, "current": current,
        "images": len(suggestions), "boxes": n_boxes, "suggestions": len(scores),
        "now": at_threshold(scores, correct, n_boxes, current),
        "enough_history": n_boxes >= MIN_BOXES and len(scores) >= MIN_SUGGESTIONS,
        "suggested": None, "then": None,
    }
    if result["enough_history"] and correct.any():
        # Best F1 over every possible cut-off: keep the top 1, 2, 3, ... suggestions.
        tp = np.cumsum(correct)
        precision = tp / np.arange(1, len(correct) + 1)
        recall = tp / n_boxes
        f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
        best = scores[int(np.argmax(f1))]
        # Thresholds must stay inside (0, 1); round so the label manager shows a tidy number.
        result["suggested"] = float(min(max(round(best - 0.005, 2), 0.01), 0.99))
        result["then"] = at_threshold(scores, correct, n_boxes, result["suggested"])
    return result


def suggest_thresholds(project: dict, thresholds: dict[str, float], model_name: str) -> list[dict]:
    """thresholds: each label's current threshold for this model."""
    return [suggest_threshold(project["id"], label, thresholds[label["name"]], model_name)
            for label in project["labels"]]
