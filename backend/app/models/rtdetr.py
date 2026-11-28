"""Trained models: RT-DETR fine-tuned on a project's reviewed boxes (training/train.py).

A trained model lives in its own folder under data/models/<name>/, exactly as
train.py saves it (runs/<name>/best/):
    config.json, model.safetensors   the network
    classes.json                     the labels it was trained on, in order
    thresholds.json                  optional: best score threshold per label on validation images

It only knows its own labels. It answers for a project's label with the same name
(upper/lower case ignored) and stays silent for any other label.

The input preparation and decoding repeat training/data.py and training/predict.py
on purpose: the app must not depend on the training folder. tests/test_trained_models.py
checks that both give identical results.
"""
import json
import os
import threading
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from app import db
from app.models.owlv2 import Detection

INPUT_SIZE = 640
MAX_DETECTIONS = 100
DEFAULT_THRESHOLD = 0.5   # fine-tuned models are far more confident than OWLv2


def models_dir() -> Path:
    return Path(os.environ.get("MODELS_DIR", db.DATA_DIR / "models"))


def list_trained() -> list[dict]:
    """Every trained model in the models folder: name, labels and default thresholds."""
    found = []
    folder = models_dir()
    if folder.exists():
        for classes_file in sorted(folder.glob("*/classes.json")):
            model_dir = classes_file.parent
            thresholds_file = model_dir / "thresholds.json"
            found.append({
                "name": model_dir.name,
                "kind": "trained",
                "classes": json.loads(classes_file.read_text()),
                "thresholds": json.loads(thresholds_file.read_text()) if thresholds_file.exists() else {},
            })
    return found


def to_input(image: Image.Image) -> torch.Tensor:
    """(3, 640, 640) floats in 0..1, squashed to a square: as training/data.py to_model_input()."""
    pixels = np.asarray(image.convert("RGB").resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BILINEAR),
                        dtype=np.float32)
    return torch.from_numpy(pixels / 255.0).permute(2, 0, 1)


def decode(logits: torch.Tensor, boxes: torch.Tensor, image_size: tuple[int, int],
           threshold: float = 0.01) -> list[tuple[int, float, list[float]]]:
    """One image -> [(label index, score, [x, y, w, h] in pixels)]: as training/predict.py decode().
    Every (query, label) pair is a candidate; RT-DETR avoids duplicates itself, so no NMS."""
    width, height = image_size
    scores = logits.sigmoid().flatten()
    top = scores.topk(min(MAX_DETECTIONS, len(scores)))
    n_labels = logits.shape[1]
    found = []
    for score, flat in zip(top.values.tolist(), top.indices.tolist()):
        if score < threshold:
            break
        query, label = divmod(flat, n_labels)
        cx, cy, w, h = boxes[query].tolist()
        x1, y1 = max((cx - w / 2) * width, 0), max((cy - h / 2) * height, 0)
        x2, y2 = min((cx + w / 2) * width, width), min((cy + h / 2) * height, height)
        if x2 - x1 >= 1 and y2 - y1 >= 1:
            found.append((label, score, [x1, y1, x2 - x1, y2 - y1]))
    return found


class TrainedDetector:
    """Same interface as Owlv2Detector, so suggestions and auto-label work with either."""

    def __init__(self, folder: Path, device: str | None = None):
        self.folder = Path(folder)
        self.name = self.folder.name
        self.classes = json.loads((self.folder / "classes.json").read_text())
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model = None
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        with self._lock:
            if self._model is None:
                from transformers import RTDetrForObjectDetection
                self._model = RTDetrForObjectDetection.from_pretrained(self.folder).to(self.device).eval()

    def detect(self, image: Image.Image, prompts: dict[str, str | None], threshold: float = 0.01,
               nms_iou: float = 0.5, examples=(), exclusive: bool = False) -> list[Detection]:
        """prompts: as for OWLv2 (text -> project label). Only the label names are used:
        the model has learned its labels and needs no text. nms_iou, examples and
        exclusive exist for the shared interface and are not needed here."""
        wanted = {name.lower(): name for name in prompts.values() if name}
        own_to_project = {i: wanted[c.lower()] for i, c in enumerate(self.classes) if c.lower() in wanted}
        if not own_to_project:
            return []
        self.load()
        image = image.convert("RGB")
        with self._lock, torch.inference_mode():
            out = self._model(pixel_values=to_input(image)[None].to(self.device))
        return [Detection(own_to_project[label], score, *box)
                for label, score, box in decode(out.logits[0].float().cpu(), out.pred_boxes[0].float().cpu(),
                                                image.size, threshold)
                if label in own_to_project]


_cache: dict[str, TrainedDetector] = {}
_cache_lock = threading.Lock()


def trained_detector(name: str) -> TrainedDetector:
    """The detector for a trained model, loaded once and kept. KeyError if there is no such model."""
    folder = models_dir() / name
    if Path(name).name != name or not (folder / "classes.json").exists():
        raise KeyError(name)
    with _cache_lock:
        if name not in _cache:
            _cache[name] = TrainedDetector(folder)
        return _cache[name]
