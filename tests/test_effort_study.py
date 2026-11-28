"""Tests for the effort study: image choice, set balance, time and action counting, quality."""
import pytest

from effort_study import (active_seconds, bootstrap_ratio, choose_study_images, count_actions, quality,
                          split_balanced)


def candidate(name, n_boxes):
    return {"file_name": f"{name}.jpg", "width": 100, "height": 100,
            "boxes": [{"class_name": "person", "x": i, "y": 0, "w": 5, "h": 5} for i in range(n_boxes)]}


def test_study_images_skip_tuning_images_and_extreme_box_counts():
    candidates = [candidate(f"img{i}", i % 15) for i in range(200)]
    excluded = {"img2", "img3"}

    chosen = choose_study_images(candidates, excluded, 40, seed=1)

    assert len(chosen) == 40
    assert not {c["file_name"] for c in chosen} & {"img2.jpg", "img3.jpg"}
    assert all(2 <= len(c["boxes"]) <= 12 for c in chosen)
    assert chosen == choose_study_images(candidates, excluded, 40, seed=1)   # repeatable


def test_sets_get_the_same_mix_of_easy_and_busy_images():
    images = [candidate(f"img{i}", 2 + i % 11) for i in range(40)]

    sets = split_balanced(images, seed=1)

    assert len(sets["A"]) == len(sets["B"]) == 20
    boxes_a = sum(len(c["boxes"]) for c in sets["A"])
    boxes_b = sum(len(c["boxes"]) for c in sets["B"])
    assert abs(boxes_a - boxes_b) <= 3


def test_active_time_counts_gaps_and_caps_pauses():
    events = [
        {"image_id": 1, "ts": 0, "event_type": "image_opened"},
        {"image_id": 1, "ts": 10, "event_type": "box_drawn"},
        {"image_id": 1, "ts": 15, "event_type": "image_saved"},
        {"image_id": 2, "ts": 16, "event_type": "image_opened"},      # 1 s of navigation counts for image 1
        {"image_id": 2, "ts": 316, "event_type": "box_drawn"},        # a 5-minute break: only 60 s count
        {"image_id": None, "ts": 320, "event_type": "exported"},
    ]
    assert active_seconds(events) == {1: 16, 2: 64}


def test_actions_count_only_edits():
    events = [{"image_id": 1, "ts": 0, "event_type": t} for t in
              ("image_opened", "box_drawn", "box_moved", "proposal_ticked", "image_saved")]
    assert count_actions(events) == {1: 3}


def test_quality_against_true_boxes():
    truth = [{"image_id": 1, "class_name": "person", "bbox": [0, 0, 10, 10]},
             {"image_id": 1, "class_name": "helmet", "bbox": [50, 50, 10, 10]}]
    final = [{"image_id": 1, "class_name": "person", "bbox": [1, 0, 10, 10]},   # IoU 0.82: right
             {"image_id": 1, "class_name": "head", "bbox": [50, 50, 10, 10]}]   # wrong label

    q = quality(final, truth)

    assert (q["correct"], q["precision"], q["recall"]) == (1, 0.5, 0.5)
    assert q["mean_iou"] == pytest.approx(0.818, abs=1e-3)


def test_bootstrap_interval_contains_the_true_ratio():
    manual = [60.0, 70, 80, 65, 75] * 4
    assisted = [30.0, 35, 40, 32, 38] * 4
    low, high = bootstrap_ratio(manual, assisted)
    assert low < 175 / 350 < high and high - low < 0.2
