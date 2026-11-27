"""Tests for our own OWLv2 post-processing. They use fake model outputs, so no model download is needed."""
import math

import pytest
import torch

from app.models.owlv2 import decode


def logit(p: float) -> float:
    """Inverse of sigmoid: the raw score that becomes probability p."""
    return math.log(p / (1 - p))


def fake_outputs(rows):
    """rows: list of (scores per prompt, (cx, cy, w, h))."""
    logits = torch.tensor([[logit(s) for s in scores] for scores, _ in rows])
    boxes = torch.tensor([box for _, box in rows])
    return logits, boxes


CLASSES = ["person", "helmet", None]   # third prompt is a distractor


def test_threshold_and_pixel_conversion():
    logits, boxes = fake_outputs([
        ((0.9, 0.01, 0.01), (0.5, 0.5, 0.2, 0.4)),    # confident person in the middle
        ((0.1, 0.01, 0.01), (0.2, 0.2, 0.1, 0.1)),    # below threshold
    ])

    dets = decode(logits, boxes, CLASSES, image_size=(1000, 1000), threshold=0.2, nms_iou=0.5)

    assert len(dets) == 1
    d = dets[0]
    assert d.class_name == "person"
    assert d.score == pytest.approx(0.9)
    assert (d.x, d.y, d.w, d.h) == pytest.approx((400, 300, 200, 400))


def test_coordinates_use_padded_square_for_wide_images():
    # Image 1000 x 500 is padded to 1000 x 1000. A box at cy = 0.25 is at y = 250 px.
    logits, boxes = fake_outputs([((0.9, 0.01, 0.01), (0.5, 0.25, 0.2, 0.2))])

    d = decode(logits, boxes, CLASSES, image_size=(1000, 500), threshold=0.2, nms_iou=0.5)[0]

    assert (d.x, d.y, d.w, d.h) == pytest.approx((400, 150, 200, 200))


def test_distractor_wins_and_box_is_dropped():
    logits, boxes = fake_outputs([((0.01, 0.3, 0.5), (0.5, 0.5, 0.1, 0.1))])   # "sun hat" beats "hard hat"

    assert decode(logits, boxes, CLASSES, (1000, 1000), 0.2, 0.5) == []


def test_nms_removes_duplicate_and_keeps_the_better_box():
    logits, boxes = fake_outputs([
        ((0.01, 0.6, 0.01), (0.5, 0.5, 0.2, 0.2)),
        ((0.01, 0.4, 0.01), (0.51, 0.5, 0.2, 0.2)),   # almost the same box, lower score
        ((0.01, 0.5, 0.01), (0.1, 0.1, 0.1, 0.1)),    # different place, kept
    ])

    dets = decode(logits, boxes, CLASSES, (1000, 1000), 0.2, 0.5)

    assert [round(d.score, 2) for d in dets] == [0.6, 0.5]


def test_boxes_are_clamped_to_the_image():
    logits, boxes = fake_outputs([((0.9, 0.01, 0.01), (0.05, 0.5, 0.2, 0.2))])   # sticks out on the left

    d = decode(logits, boxes, CLASSES, (1000, 1000), 0.2, 0.5)[0]

    assert d.x == 0
    assert d.w == pytest.approx(150)


def test_two_prompts_for_one_class_are_merged():
    classes = ["helmet", "helmet"]   # e.g. "a hard hat" and "a safety helmet"
    logits, boxes = fake_outputs([
        ((0.6, 0.01), (0.5, 0.5, 0.2, 0.2)),
        ((0.01, 0.5), (0.5, 0.5, 0.2, 0.2)),    # same object found by the second prompt
    ])

    dets = decode(logits, boxes, classes, (1000, 1000), 0.2, 0.5)

    assert len(dets) == 1


# ---------- prompts for a project's class names ----------

from app.models.owlv2 import prompts_for_classes  # noqa: E402


def test_known_classes_and_aliases_get_tuned_prompts_and_thresholds():
    prompts, thresholds = prompts_for_classes(["Hard Hat", "vest", "person"])
    assert prompts["a hard hat"] == "Hard Hat"
    assert prompts["a high visibility safety vest"] == "vest"
    assert thresholds == {"Hard Hat": 0.30, "vest": 0.36, "person": 0.14}


def test_unknown_class_gets_a_prompt_from_its_name():
    prompts, thresholds = prompts_for_classes(["ladder"])
    assert prompts["a ladder"] == "ladder"
    assert thresholds["ladder"] == 0.2
    assert prompts["a sun hat"] is None   # distractors are still sent


def test_a_class_that_matches_a_distractor_is_not_thrown_away():
    prompts, _ = prompts_for_classes(["cap"])
    assert prompts["a cap"] == "cap"
