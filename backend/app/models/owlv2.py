"""OWLv2 open-vocabulary detector: text prompts in, boxes out.

The pretrained model comes from Hugging Face and runs locally. It knows nothing
about any dataset: the prompts come from each project's own labels (app/prompts.py).
Everything after the model's raw output (scoring, distractors, box conversion,
non-maximum suppression) is our own code in decode(), so it can be tested
without loading the model.
"""
import threading
from dataclasses import dataclass

import torch
from PIL import Image
from torchvision.ops import box_iou, nms

MODEL_ID = "google/owlv2-base-patch16-ensemble"

# Most boxes kept per label and image.
MAX_PER_LABEL = 100

# Any short phrases do for the warm-up run; they only make CUDA set itself up.
WARM_UP_PROMPTS = ["an object", "a thing"]

@dataclass
class Detection:
    class_name: str
    score: float
    x: float   # top-left corner and size, in image pixels
    y: float
    w: float
    h: float


def decode(logits: torch.Tensor, pred_boxes: torch.Tensor, prompt_classes: list[str | None],
           image_size: tuple[int, int], threshold: float, nms_iou: float,
           exclusive: bool = True) -> list[Detection]:
    """Turn raw OWLv2 outputs for one image into detections.

    logits:         (patches, prompts) raw match scores
    pred_boxes:     (patches, 4) boxes as (cx, cy, w, h) from 0 to 1
    prompt_classes: class name for each prompt column, None for distractors
    image_size:     (width, height) of the original image
    exclusive:      True  - each patch keeps only its best prompt (labels compete)
                    False - each label scores every patch on its own, so one place can
                            hold two labels (a helmet on a head); a distractor still
                            removes a label where it scores higher than that label
    """
    width, height = image_size
    probs = torch.sigmoid(logits)
    if exclusive:
        scores, prompt_idx = probs.max(dim=1)   # best prompt per patch
        patch_idx = torch.arange(len(scores))
    else:
        is_ignore = torch.tensor([c is None for c in prompt_classes])
        best_ignore = (probs[:, is_ignore].max(dim=1).values if is_ignore.any()
                       else torch.zeros(len(probs)))
        # one candidate per (patch, real prompt) pair
        real = (~is_ignore).nonzero().flatten()
        patch_idx = torch.arange(len(probs)).repeat_interleave(len(real))
        prompt_idx = real.repeat(len(probs))
        scores = probs[patch_idx, prompt_idx]
        scores = torch.where(scores > best_ignore[patch_idx], scores, torch.zeros_like(scores))
    keep = scores > threshold
    scores, prompt_idx, boxes = scores[keep], prompt_idx[keep], pred_boxes[patch_idx[keep]]

    # OWLv2 pads the image to a square (right and bottom) before resizing,
    # so 0..1 coordinates are relative to the padded square side.
    side = max(width, height)
    cx, cy, w, h = boxes.unbind(-1)
    xyxy = torch.stack([(cx - w / 2) * side, (cy - h / 2) * side,
                        (cx + w / 2) * side, (cy + h / 2) * side], dim=-1)
    xyxy[:, 0::2] = xyxy[:, 0::2].clamp(0, width)
    xyxy[:, 1::2] = xyxy[:, 1::2].clamp(0, height)

    detections = []
    for p in prompt_idx.unique().tolist():
        class_name = prompt_classes[p]
        if class_name is None:   # best match was a distractor
            continue
        idx = (prompt_idx == p).nonzero().flatten()
        for i in idx[nms(xyxy[idx], scores[idx], nms_iou)].tolist():
            x1, y1, x2, y2 = xyxy[i].tolist()
            if x2 - x1 >= 1 and y2 - y1 >= 1:   # skip boxes squashed to nothing by clamping
                detections.append(Detection(class_name, scores[i].item(), x1, y1, x2 - x1, y2 - y1))

    # Several prompts may map to one class; NMS again across them.
    detections = sorted(merge_same_class(detections, nms_iou), key=lambda d: d.score, reverse=True)
    # At most MAX_PER_LABEL per label (as COCO evaluation does): a low threshold on a
    # crowded image must not flood the user, or the database, with weak boxes.
    kept, count = [], {}
    for d in detections:
        count[d.class_name] = count.get(d.class_name, 0) + 1
        if count[d.class_name] <= MAX_PER_LABEL:
            kept.append(d)
    return kept


def merge_same_class(detections: list[Detection], nms_iou: float) -> list[Detection]:
    merged = []
    for class_name in {d.class_name for d in detections}:
        group = [d for d in detections if d.class_name == class_name]
        boxes = torch.tensor([[d.x, d.y, d.x + d.w, d.y + d.h] for d in group])
        scores = torch.tensor([d.score for d in group])
        merged.extend(group[i] for i in nms(boxes, scores, nms_iou).tolist())
    return merged


class Owlv2Detector:
    """Loads the model once, on first use, and keeps it in memory."""

    name = "owlv2-base"

    def __init__(self, model_id: str = MODEL_ID, device: str | None = None):
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._processor = None
        self._model = None
        # The web server handles requests in parallel threads; one GPU model
        # must only run one image at a time.
        self._lock = threading.Lock()

    def load(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            # Imported here so the rest of the app starts quickly without transformers.
            from transformers import Owlv2ForObjectDetection, Owlv2Processor
            processor = Owlv2Processor.from_pretrained(self.model_id)
            model = Owlv2ForObjectDetection.from_pretrained(self.model_id).to(self.device).eval()
            # The first run is slow (about 8 s on a GPU) while CUDA and the image
            # preprocessing set themselves up. Do it now on a dummy image with the
            # real prompts, so the user's first request is fast.
            dummy = Image.new("RGB", (960, 960))
            inputs = processor(text=[WARM_UP_PROMPTS], images=dummy, return_tensors="pt").to(self.device)
            with torch.inference_mode():
                model(**inputs)
            # Only now report "loaded", so the status endpoint means "ready to use".
            self._processor, self._model = processor, model

    @property
    def loaded(self) -> bool:
        return self._model is not None

    # ---------- the steps of one detection ----------
    # OWLv2 compares every image patch with every query. A query is usually the
    # embedding of a text prompt, but it can also be the embedding of a box the user
    # marked: then the model looks for things that LOOK like that box. This is what
    # lets a label work even when it is hard to describe in words (a cell type, a
    # part number, a form field). Callers must hold self._lock, in inference mode.

    def _image_features(self, image: Image.Image):
        pixels = self._processor(images=image, return_tensors="pt")["pixel_values"].to(self.device)
        feature_map = self._model.image_embedder(pixel_values=pixels)[0]       # (1, 60, 60, 768)
        b, h, w, d = feature_map.shape
        features = feature_map.reshape(b, h * w, d)                            # one row per patch
        boxes = self._model.box_predictor(features, feature_map)               # (1, 3600, 4)
        return features, boxes

    def _text_queries(self, texts: list[str]) -> torch.Tensor:
        tokens = self._processor(text=[texts], return_tensors="pt").to(self.device)
        out = self._model.owlv2.get_text_features(input_ids=tokens["input_ids"],
                                                  attention_mask=tokens["attention_mask"])
        return getattr(out, "pooler_output", out)                              # (texts, 512)

    def detect(self, image: Image.Image, prompts: dict[str, str | None],
               threshold: float = 0.2, nms_iou: float = 0.5,
               examples: list[tuple[list[float], str]] = (), exclusive: bool = False) -> list[Detection]:
        """prompts:   prompt text -> label name, or None for an "ignore" prompt.
        examples:  (embedding, label name) pairs from boxes the user marked (see embed_box).
        exclusive: one label per patch. Off by default: on three image domains, letting
                   every label score every patch was as good or better (notes/failure_cases.md),
                   and much better when labels look alike (red vs white blood cells)."""
        texts = list(prompts)
        query_labels = [prompts[t] for t in texts] + [label for _, label in examples]
        if not query_labels:
            return []
        self.load()
        image = image.convert("RGB")
        with self._lock, torch.inference_mode():
            features, boxes = self._image_features(image)
            queries = []
            if texts:
                queries.append(self._text_queries(texts))
            if examples:
                queries.append(torch.tensor([e for e, _ in examples], dtype=features.dtype, device=self.device))
            queries = torch.cat(queries)[None]                                   # (1, queries, 512)
            mask = torch.ones(queries.shape[:2], dtype=torch.bool, device=self.device)
            logits = self._model.class_predictor(features, queries, mask)[0]     # (1, 3600, queries)
        return decode(logits[0].float().cpu(), boxes[0].float().cpu(), query_labels, image.size,
                      threshold, nms_iou, exclusive)

    def embed_box(self, image: Image.Image, box: tuple[float, float, float, float]) -> tuple[list[float], float]:
        """The query embedding of a box the user marked: (embedding, how well the model's own box fits).

        OWLv2 predicts one box per patch. We take the patch whose box overlaps the
        user's box best and use that patch's embedding, as in the OWL-ViT paper's
        image-conditioned detection. The overlap (IoU) tells how well that worked.
        """
        self.load()
        image = image.convert("RGB")
        x, y, w, h = box
        side = max(image.size)   # boxes are relative to the padded square, as in decode()
        with self._lock, torch.inference_mode():
            features, boxes = self._image_features(image)
            _, embeddings = self._model.class_predictor(features)              # (1, 3600, 512)
            cx, cy, bw, bh = boxes[0].unbind(-1)
            corners = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], dim=-1)
            target = torch.tensor([[x / side, y / side, (x + w) / side, (y + h) / side]], device=self.device)
            ious = box_iou(target, corners)[0]
            best = int(ious.argmax())
            return embeddings[0, best].float().cpu().tolist(), float(ious[best])
