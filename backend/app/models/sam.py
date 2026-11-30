"""SAM (Segment Anything, Meta 2023): click on an object, or give a box, and get its exact outline.

SAM does not know what objects are: it never suggests anything by itself. It complements
OWLv2, which finds and names objects; SAM turns a click or a box into a precise mask, and
app/geometry.py turns the mask into a polygon.

SAM works in two steps, and that shapes this class:
  1. The image encoder (the slow part, ~0.5 s on a GPU) turns the image into an embedding.
  2. The prompt decoder (milliseconds) turns embedding + clicks/box into masks.
The embedding of the last few images is kept, so every further click on the same image is instant.
"""
import os
import threading
from collections import OrderedDict

import numpy as np
import torch
from PIL import Image

MODEL_ID = os.environ.get("SAM_MODEL", "facebook/sam-vit-base")
CACHE_IMAGES = 4   # embeddings kept: about 4 MB each on the GPU


class SamSegmenter:
    name = "sam-vit-base"

    def __init__(self, model_id: str = MODEL_ID, device: str | None = None):
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._processor = None
        self._model = None
        self._lock = threading.Lock()
        self._embeddings: OrderedDict = OrderedDict()   # image key -> embedding

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def fetch(self) -> None:
        """Download the weights into the Hugging Face cache without loading them (no memory used),
        so the first Smart select does not wait for a 375 MB download. Offline: SAM loads later."""
        from huggingface_hub import snapshot_download
        try:
            snapshot_download(self.model_id)
        except Exception as exc:   # no internet now: load() will try again on first use
            print(f"SAM weights not downloaded yet: {exc}")

    def load(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            from transformers import SamModel, SamProcessor   # only needed once SAM is used
            processor = SamProcessor.from_pretrained(self.model_id)
            model = SamModel.from_pretrained(self.model_id).to(self.device).eval()
            # One run on a dummy image: the first GPU run is slow, so do it before the user clicks.
            # Not on a CPU: there it is a full encoder pass (~45 s) and gains nothing.
            if self.device != "cpu":
                with torch.inference_mode():
                    dummy = processor(images=Image.new("RGB", (64, 64)), input_points=[[[[32, 32]]]],
                                      return_tensors="pt").to(self.device)
                    model(**dummy, multimask_output=True)
            self._processor, self._model = processor, model

    def prepare(self, image: Image.Image, key) -> None:
        """Run the slow image encoder now, so the first click on this image is instant.
        Matters on a CPU, where the encoder takes 40-60 s per image (Docker, no GPU)."""
        self.load()
        if key in self._embeddings:
            return
        with self._lock, torch.inference_mode():
            self._embedding(image.convert("RGB"), key)

    def _embedding(self, image: Image.Image, key):
        if key in self._embeddings:
            self._embeddings.move_to_end(key)
            return self._embeddings[key]
        pixels = self._processor(images=image, return_tensors="pt")["pixel_values"].to(self.device)
        embedding = self._model.get_image_embeddings(pixels)
        self._embeddings[key] = embedding
        while len(self._embeddings) > CACHE_IMAGES:
            self._embeddings.popitem(last=False)
        return embedding

    def segment(self, image: Image.Image, key, points: list[tuple[float, float, int]] = (),
                box: tuple[float, float, float, float] | None = None) -> tuple[np.ndarray, float]:
        """points: (x, y, 1 = object / 0 = not object) in image pixels; box: (x, y, w, h).
        Returns (mask as a bool array of the image's size, SAM's own quality estimate 0..1)."""
        self.load()
        image = image.convert("RGB")
        prompt = {}
        if points:
            prompt["input_points"] = [[[[float(x), float(y)] for x, y, _ in points]]]
            prompt["input_labels"] = [[[int(label) for _, _, label in points]]]
        if box is not None:
            x, y, w, h = box
            prompt["input_boxes"] = [[[float(x), float(y), float(x + w), float(y + h)]]]
        with self._lock, torch.inference_mode():
            embedding = self._embedding(image, key)
            inputs = self._processor(images=image, return_tensors="pt", **prompt).to(self.device)
            # One click is ambiguous (a shirt, or the whole person?): ask for 3 candidates and keep
            # the one SAM rates best. More clicks or a box are clear enough for a single answer.
            several = box is None and len(points) == 1
            out = self._model(image_embeddings=embedding, multimask_output=several,
                              **{k: v for k, v in inputs.items() if k in ("input_points", "input_labels", "input_boxes")})
            masks = self._processor.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"].cpu(),
                                                       inputs["reshaped_input_sizes"].cpu())[0][0]   # (candidates, H, W)
            scores = out.iou_scores[0, 0].float().cpu()
        best = int(scores.argmax())
        return masks[best].numpy().astype(bool), float(scores[best])
