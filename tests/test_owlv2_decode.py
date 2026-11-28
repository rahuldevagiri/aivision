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



def test_independent_labels_keep_a_close_second():
    # Patch 0 matches "white cell" a little better than "red cell". Exclusive decoding
    # throws the red-cell answer away; independent decoding keeps both.
    logits = torch.tensor([[logit(0.30), logit(0.35)]])
    boxes = torch.tensor([[0.5, 0.5, 0.2, 0.2]])
    exclusive = decode(logits, boxes, ["red", "white"], (100, 100), 0.1, 0.5)
    independent = decode(logits, boxes, ["red", "white"], (100, 100), 0.1, 0.5, exclusive=False)
    assert [d.class_name for d in exclusive] == ["white"]
    assert sorted(d.class_name for d in independent) == ["red", "white"]


def test_independent_labels_still_obey_ignore_prompts():
    # The ignore prompt beats "helmet" on this patch, so no helmet; "head" beats it, so a head.
    logits = torch.tensor([[logit(0.30), logit(0.50), logit(0.40)]])
    boxes = torch.tensor([[0.5, 0.5, 0.2, 0.2]])
    found = decode(logits, boxes, ["helmet", "head", None], (100, 100), 0.1, 0.5, exclusive=False)
    assert [d.class_name for d in found] == ["head"]


def test_at_most_100_boxes_per_label():
    # 150 separate patches all matching: a crowded image must not flood the user.
    n = 150
    logits = torch.full((n, 1), logit(0.5))
    centres = torch.linspace(0.01, 0.99, n)
    boxes = torch.stack([centres, torch.full((n,), 0.5), torch.full((n,), 0.004), torch.full((n,), 0.1)], dim=1)
    found = decode(logits, boxes, ["cell"], (5000, 5000), 0.1, 0.5)
    assert len(found) == 100
