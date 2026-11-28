"""Load a COCO-format dataset for training: an export from the app, or a converted public dataset.

The folder holds annotations.json and images/, exactly what the app's COCO export
writes, so "train a model on my reviewed labels" is: export, then train.

Everything an image goes through is our own code:
  augment()        random flips, crop-and-zoom and colour changes, moving the boxes along
  to_model_input() resize to the model's square input and scale pixels to 0..1
  to_target()      boxes as the model wants them: (cx, cy, w, h) divided by the image size
"""
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance

INPUT_SIZE = 640   # RT-DETR's pretrained input size


class CocoDetection(torch.utils.data.Dataset):
    """One item: (pixels, target, info). Labels are numbered 0..n-1 in the order of `classes`."""

    def __init__(self, folder: Path, classes: list[str] | None = None, augment: bool = False,
                 vertical_flip: bool = False, size: int = INPUT_SIZE, seed: int = 0):
        self.folder = Path(folder)
        coco = json.loads((self.folder / "annotations.json").read_text())
        name_of = {c["id"]: c["name"] for c in coco["categories"]}
        # Training and validation must number the labels the same way, so the
        # validation set takes its class list from the training set.
        self.classes = classes or [c["name"] for c in sorted(coco["categories"], key=lambda c: c["id"])]
        index = {name: i for i, name in enumerate(self.classes)}
        boxes = {}
        for a in coco["annotations"]:
            if name_of[a["category_id"]] in index and a["bbox"][2] >= 1 and a["bbox"][3] >= 1:
                boxes.setdefault(a["image_id"], []).append((index[name_of[a["category_id"]]], a["bbox"]))
        # Images without boxes stay in: they teach the model what "nothing here" looks like.
        self.items = [(img, boxes.get(img["id"], [])) for img in coco["images"]]
        self.augment = augment
        self.vertical_flip = vertical_flip
        self.size = size
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        info, annotations = self.items[i]
        image = Image.open(self.folder / "images" / info["file_name"]).convert("RGB")
        labels = np.array([c for c, _ in annotations], dtype=np.int64)
        boxes = np.array([b for _, b in annotations], dtype=np.float32).reshape(-1, 4)
        if self.augment:
            image, boxes, labels = augment(image, boxes, labels, self.rng, self.vertical_flip)
        return to_model_input(image, self.size), to_target(boxes, labels, image.size), {
            "image_id": info["id"], "width": info["width"], "height": info["height"]}


def to_model_input(image: Image.Image, size: int = INPUT_SIZE) -> torch.Tensor:
    """(3, size, size) floats in 0..1. Squashed to a square, like RT-DETR's own preprocessing:
    box coordinates divided by the image size stay correct after squashing."""
    pixels = np.asarray(image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32)
    return torch.from_numpy(pixels / 255.0).permute(2, 0, 1)


def to_target(boxes: np.ndarray, labels: np.ndarray, image_size: tuple[int, int]) -> dict:
    """Boxes [x, y, w, h] in pixels -> (cx, cy, w, h) divided by the image size, as the model wants."""
    width, height = image_size
    b = boxes.reshape(-1, 4)
    centred = np.stack([(b[:, 0] + b[:, 2] / 2) / width, (b[:, 1] + b[:, 3] / 2) / height,
                        b[:, 2] / width, b[:, 3] / height], axis=1)
    return {"class_labels": torch.as_tensor(labels, dtype=torch.long),
            "boxes": torch.as_tensor(np.clip(centred, 0, 1), dtype=torch.float32)}


def augment(image: Image.Image, boxes: np.ndarray, labels: np.ndarray, rng: random.Random,
            vertical_flip: bool = False):
    """Random changes that keep the labels true. Boxes are [x, y, w, h] in pixels."""
    boxes = boxes.copy()
    width, height = image.size
    if rng.random() < 0.5:                       # mirror left-right
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        boxes[:, 0] = width - boxes[:, 0] - boxes[:, 2]
    if vertical_flip and rng.random() < 0.5:     # only where up/down has no meaning (microscopy, aerial)
        image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        boxes[:, 1] = height - boxes[:, 1] - boxes[:, 3]
    if rng.random() < 0.5:                       # crop and zoom: objects appear larger, some leave the frame
        image, boxes, labels = random_crop(image, boxes, labels, rng)
    for enhancer in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
        image = enhancer(image).enhance(rng.uniform(0.8, 1.2))
    return image, boxes, labels


def random_crop(image: Image.Image, boxes: np.ndarray, labels: np.ndarray, rng: random.Random,
                min_scale: float = 0.6, min_visible: float = 0.5):
    """Cut out a random part (60-100% of each side). Boxes are clipped to it; a box
    that keeps less than half of its area is dropped, since the object is mostly gone."""
    width, height = image.size
    cw, ch = int(width * rng.uniform(min_scale, 1)), int(height * rng.uniform(min_scale, 1))
    x0, y0 = rng.randint(0, width - cw), rng.randint(0, height - ch)
    x1 = np.clip(boxes[:, 0] - x0, 0, cw)
    y1 = np.clip(boxes[:, 1] - y0, 0, ch)
    x2 = np.clip(boxes[:, 0] + boxes[:, 2] - x0, 0, cw)
    y2 = np.clip(boxes[:, 1] + boxes[:, 3] - y0, 0, ch)
    clipped = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1)
    area = boxes[:, 2] * boxes[:, 3]
    keep = (clipped[:, 2] >= 1) & (clipped[:, 3] >= 1) & (clipped[:, 2] * clipped[:, 3] >= min_visible * area)
    return image.crop((x0, y0, x0 + cw, y0 + ch)), clipped[keep], labels[keep]


def seed_worker(worker_id: int) -> None:
    """DataLoader workers each get a COPY of the dataset, random generator included, so
    without this all workers would make the same "random" changes. PyTorch gives every
    worker a different seed in every epoch; use it."""
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = random.Random(torch.initial_seed())


def collate(batch):
    pixels, targets, infos = zip(*batch)
    return torch.stack(pixels), list(targets), list(infos)
