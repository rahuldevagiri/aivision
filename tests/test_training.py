"""Tests for the fine-tuning pipeline: data, augmentation, decoding and the schedule.
No model is downloaded: the network itself is tested by the smoke run in training/README.md."""
import json
import math
import random

import numpy as np
import pytest
import torch
from PIL import Image

from data import CocoDetection, augment, collate, random_crop, to_model_input, to_target
from predict import decode
from train import lr_factor, split


@pytest.fixture
def dataset_folder(tmp_path):
    """A tiny COCO folder as the app exports it: two images, one without boxes."""
    (tmp_path / "images").mkdir()
    Image.new("RGB", (200, 100), "white").save(tmp_path / "images" / "a.jpg")
    Image.new("RGB", (50, 50), "gray").save(tmp_path / "images" / "b.jpg")
    coco = {
        "images": [{"id": 1, "file_name": "a.jpg", "width": 200, "height": 100},
                   {"id": 2, "file_name": "b.jpg", "width": 50, "height": 50}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 7, "bbox": [20, 10, 40, 20]},
                        {"id": 2, "image_id": 1, "category_id": 3, "bbox": [100, 50, 50, 50]}],
        "categories": [{"id": 3, "name": "dog"}, {"id": 7, "name": "cat"}],
    }
    (tmp_path / "annotations.json").write_text(json.dumps(coco))
    return tmp_path


def test_dataset_items(dataset_folder):
    ds = CocoDetection(dataset_folder)
    assert ds.classes == ["dog", "cat"]                 # ordered by category id
    pixels, target, info = ds[0]
    assert pixels.shape == (3, 640, 640) and 0 <= pixels.min() and pixels.max() <= 1
    assert target["class_labels"].tolist() == [1, 0]
    # cat box [20, 10, 40, 20] in a 200x100 image -> centre (40, 20) -> (0.2, 0.2), size (0.2, 0.2)
    assert target["boxes"][0].tolist() == pytest.approx([0.2, 0.2, 0.2, 0.2])
    assert info == {"image_id": 1, "width": 200, "height": 100}
    assert len(ds[1][1]["class_labels"]) == 0           # an image without boxes is kept


def test_validation_set_uses_the_training_label_order(dataset_folder):
    ds = CocoDetection(dataset_folder, classes=["cat", "dog"])
    assert ds[0][1]["class_labels"].tolist() == [0, 1]


def test_collate(dataset_folder):
    pixels, targets, infos = collate([CocoDetection(dataset_folder)[i] for i in range(2)])
    assert pixels.shape == (2, 3, 640, 640) and len(targets) == len(infos) == 2


def test_horizontal_flip_moves_the_box():
    image = Image.new("RGB", (100, 50))
    boxes, labels = np.array([[10, 5, 20, 10]], np.float32), np.array([0])

    class AlwaysFlipNothingElse:       # random() < 0.5 only for the first call (the flip)
        calls = 0

        def random(self):
            self.calls += 1
            return 0.0 if self.calls == 1 else 0.9

        def uniform(self, a, b):
            return 1.0

    _, flipped, _ = augment(image, boxes, labels, AlwaysFlipNothingElse())
    assert flipped.tolist() == [[70, 5, 20, 10]]        # 100 - 10 - 20 = 70


def test_random_crop_keeps_boxes_inside_and_drops_lost_objects():
    rng = random.Random(1)
    image = Image.new("RGB", (400, 300))
    boxes = np.array([[0, 0, 40, 40], [180, 130, 40, 40], [360, 260, 40, 40]], np.float32)
    for _ in range(50):
        cropped, b, labels = random_crop(image, boxes, np.array([0, 1, 2]), rng)
        w, h = cropped.size
        assert (b[:, 0] >= 0).all() and (b[:, 1] >= 0).all()
        assert (b[:, 0] + b[:, 2] <= w + 1e-4).all() and (b[:, 1] + b[:, 3] <= h + 1e-4).all()
        assert len(b) == len(labels)


def test_to_target_and_model_input():
    target = to_target(np.array([[0, 0, 100, 50]], np.float32), np.array([2]), (200, 100))
    assert target["boxes"].tolist() == [[0.25, 0.25, 0.5, 0.5]]
    assert to_model_input(Image.new("RGB", (30, 20), (255, 0, 0)), size=8)[0].min() == 1.0


def test_decode_picks_the_best_query_label_pairs():
    logits = torch.full((300, 2), -10.0)
    logits[5, 1] = 2.0     # query 5 is a confident "label 1"
    logits[9, 0] = 0.0     # query 9 a 50/50 "label 0"
    boxes = torch.zeros(300, 4)
    boxes[5] = torch.tensor([0.5, 0.5, 0.2, 0.4])
    boxes[9] = torch.tensor([0.05, 0.1, 0.2, 0.2])   # left edge at -10 px

    found = decode(logits, boxes, (200, 100), threshold=0.1)

    assert [(label, round(score, 3)) for label, score, _ in found] == [(1, 0.881), (0, 0.5)]
    assert found[0][2] == pytest.approx([80, 30, 40, 40])
    assert found[1][2] == pytest.approx([0, 0, 30, 20])    # clipped at the image edge: -10..30 -> 0..30


def test_learning_rate_schedule():
    assert lr_factor(0, warmup=10, total=100) == pytest.approx(0.1)
    assert lr_factor(9, warmup=10, total=100) == pytest.approx(1.0)
    assert lr_factor(10, warmup=10, total=100) == pytest.approx(1.0)
    assert lr_factor(100, warmup=10, total=100) == pytest.approx(0.01)
    assert lr_factor(55, warmup=10, total=100) == pytest.approx(0.01 + 0.99 * 0.5, abs=1e-6)


def test_split_is_repeatable_and_complete(dataset_folder):
    ds = CocoDetection(dataset_folder)
    train, val = split(ds, 0.5, seed=3)
    assert split(ds, 0.5, seed=3) == (train, val)
    assert sorted(train + val) == [0, 1] and len(val) == 1


# ---------- the whole pipeline, with a tiny random RT-DETR (no download) ----------

def tiny_rtdetr(folder):
    """A very small RT-DETR with random weights. It cannot learn anything useful, but it runs
    every line of train.py and predict.py: loss, backward pass, validation, saving, loading."""
    from transformers import RTDetrConfig, RTDetrForObjectDetection, RTDetrResNetConfig
    config = RTDetrConfig(
        backbone_config=RTDetrResNetConfig(hidden_sizes=[16, 32, 64, 128], depths=[1, 1, 1, 1], embedding_size=16,
                                           out_features=["stage2", "stage3", "stage4"]),
        encoder_in_channels=[32, 64, 128], d_model=32, encoder_hidden_dim=32, encoder_ffn_dim=64,
        decoder_ffn_dim=64, decoder_in_channels=[32, 32, 32], decoder_layers=1, num_queries=20, num_labels=2)
    RTDetrForObjectDetection(config).save_pretrained(folder)


def test_train_then_predict_end_to_end(dataset_folder, tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    import os

    root = Path(__file__).resolve().parents[1]
    # On the CPU: the test must not depend on free GPU memory (a running app may hold most of it).
    cpu_only = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}   # "-1", not "": Windows ignores an empty value
    tiny_rtdetr(tmp_path / "tiny")
    run = tmp_path / "run"
    result = subprocess.run([sys.executable, str(root / "training/train.py"), "--train", str(dataset_folder),
                             "--val", str(dataset_folder), "--out", str(run), "--model", str(tmp_path / "tiny"),
                             "--epochs", "2", "--batch", "2", "--workers", "0", "--warmup-steps", "1"],
                            capture_output=True, text=True, env=cpu_only)
    assert result.returncode == 0, result.stderr[-3000:]   # show the script's own error, not just "exit 1"

    history = json.loads((run / "history.json").read_text())
    assert [h["epoch"] for h in history] == [1, 2]
    assert all(h["train_loss"] > 0 and not math.isnan(h["train_loss"]) for h in history)
    assert (run / "history.png").exists()
    assert json.loads((run / "best" / "classes.json").read_text()) == ["dog", "cat"]
    thresholds = json.loads((run / "best" / "thresholds.json").read_text())
    assert set(thresholds) <= {"dog", "cat"} and all(0 < t < 1 for t in thresholds.values())

    out = tmp_path / "pred"
    result = subprocess.run([sys.executable, str(root / "training/predict.py"), "--model", str(run / "best"),
                             "--dataset", str(dataset_folder), "--out", str(out)],
                            capture_output=True, text=True, env=cpu_only)
    assert result.returncode == 0, result.stderr[-3000:]
    predictions = json.loads((out / "predictions.json").read_text())
    assert {p["category_id"] for p in predictions} <= {3, 7}       # the dataset's own category ids
    assert all(0 <= p["score"] <= 1 and p["bbox"][2] >= 1 for p in predictions)
