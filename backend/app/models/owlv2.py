"""OWLv2 open-vocabulary detector: text prompts in, boxes out.

The pretrained model comes from Hugging Face and runs locally.
Everything after the model's raw output (scoring, distractors, box conversion,
non-maximum suppression) is our own code in decode(), so it can be tested
without loading the model.
"""
import threading
from dataclasses import dataclass

import torch
from PIL import Image
from torchvision.ops import nms

MODEL_ID = "google/owlv2-base-patch16-ensemble"

# Prompt text -> our class name. None marks a distractor: a patch that matches it
# best is thrown away. Chosen from the experiments in notes/failure_cases.md.
DEFAULT_PROMPTS: dict[str, str | None] = {
    "a person": "person",
    "a human head": "head",
    "a hard hat": "helmet",
    "a high visibility safety vest": "safety-vest",
    "work gloves": "gloves",
    "safety glasses": "glasses",
    "a sun hat": None,
    "a cap": None,
    "a red shirt": None,
}


# Score threshold per class: the one with the best F1 (balance of precision and recall)
# in the zero-shot evaluation on 500 SH17 images, see results/owlv2_zero_shot/metrics.md.
# Classes not listed use 0.2.
CLASS_THRESHOLDS: dict[str, float] = {
    "person": 0.14,
    "head": 0.06,
    "helmet": 0.30,
    "safety-vest": 0.36,
    "gloves": 0.20,
    "glasses": 0.18,
}


DEFAULT_THRESHOLD = 0.2

# Other names people give the classes above. A project class called "vest" gets the
# tuned prompt and threshold of "safety-vest". Matching ignores upper/lower case.
CLASS_ALIASES: dict[str, str] = {
    "vest": "safety-vest", "safety vest": "safety-vest", "hi-vis vest": "safety-vest",
    "high-vis vest": "safety-vest", "hi-vis": "safety-vest", "reflective vest": "safety-vest",
    "hard hat": "helmet", "hardhat": "helmet", "safety helmet": "helmet",
    "glove": "gloves", "work gloves": "gloves",
    "goggles": "glasses", "safety glasses": "glasses", "eyewear": "glasses",
    "human": "person", "worker": "person", "people": "person",
}


def prompts_for_classes(classes: list[str]) -> tuple[dict[str, str | None], dict[str, float]]:
    """Prompts and score thresholds for a project's own class names.

    Known classes (or their aliases) get the prompts tuned in notes/failure_cases.md.
    Any other class gets a prompt made from its name: OWLv2 is open-vocabulary,
    so "forklift" becomes "a forklift" and still works, just without tuning.
    Returns (prompt text -> project class or None for a distractor, class -> threshold).
    """
    known = {c for c in DEFAULT_PROMPTS.values() if c is not None}
    # Distractors first, so a project class with the same prompt text replaces one
    # (a project that labels caps must not have "a cap" thrown away).
    prompts = {text: None for text, c in DEFAULT_PROMPTS.items() if c is None}
    thresholds = {}
    for name in classes:
        key = name.strip().lower()
        canonical = key if key in known else CLASS_ALIASES.get(key)
        if canonical:
            for text, c in DEFAULT_PROMPTS.items():
                if c == canonical:
                    prompts[text] = name
            thresholds[name] = CLASS_THRESHOLDS.get(canonical, DEFAULT_THRESHOLD)
        else:
            prompts[f"a {key}"] = name
            thresholds[name] = DEFAULT_THRESHOLD
    return prompts, thresholds


@dataclass
class Detection:
    class_name: str
    score: float
    x: float   # top-left corner and size, in image pixels
    y: float
    w: float
    h: float


def decode(logits: torch.Tensor, pred_boxes: torch.Tensor, prompt_classes: list[str | None],
           image_size: tuple[int, int], threshold: float, nms_iou: float) -> list[Detection]:
    """Turn raw OWLv2 outputs for one image into detections.

    logits:         (patches, prompts) raw match scores
    pred_boxes:     (patches, 4) boxes as (cx, cy, w, h) from 0 to 1
    prompt_classes: class name for each prompt column, None for distractors
    image_size:     (width, height) of the original image
    """
    width, height = image_size
    scores, prompt_idx = torch.sigmoid(logits).max(dim=1)   # best prompt per patch
    keep = scores > threshold
    scores, prompt_idx, boxes = scores[keep], prompt_idx[keep], pred_boxes[keep]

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
    detections = merge_same_class(detections, nms_iou)
    return sorted(detections, key=lambda d: d.score, reverse=True)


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
    class_thresholds = CLASS_THRESHOLDS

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
            inputs = processor(text=[list(DEFAULT_PROMPTS)], images=dummy, return_tensors="pt").to(self.device)
            with torch.inference_mode():
                model(**inputs)
            # Only now report "loaded", so the status endpoint means "ready to use".
            self._processor, self._model = processor, model

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def detect(self, image: Image.Image, prompts: dict[str, str | None] | None = None,
               threshold: float = 0.2, nms_iou: float = 0.5) -> list[Detection]:
        prompts = prompts or DEFAULT_PROMPTS
        texts = list(prompts)
        self.load()
        image = image.convert("RGB")
        with self._lock:
            inputs = self._processor(text=[texts], images=image, return_tensors="pt").to(self.device)
            with torch.inference_mode():
                outputs = self._model(**inputs)
        return decode(outputs.logits[0].float().cpu(), outputs.pred_boxes[0].float().cpu(),
                      [prompts[t] for t in texts], image.size, threshold, nms_iou)
