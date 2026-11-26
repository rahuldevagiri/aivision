"""First contact with OWLv2: run it on one image and draw what it finds.

Usage (from the project root):
    python scripts/try_owlv2.py data/datasets/sh17_subset/images/pexels-photo-10383595.jpg
"""
import sys
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torchvision.ops import nms
from transformers import Owlv2ForObjectDetection, Owlv2Processor

MODEL_ID = "google/owlv2-base-patch16-ensemble"
PROMPTS = {                      # what we type  ->  our class name (None = distractor, discarded)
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
SCORE_THRESHOLD = 0.2
NMS_IOU = 0.5
COLORS = {"person": "blue", "head": "yellow", "helmet": "red",
          "safety-vest": "lime", "gloves": "magenta", "glasses": "cyan"}


def main(image_path: Path) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    t0 = time.perf_counter()
    processor = Owlv2Processor.from_pretrained(MODEL_ID)
    model = Owlv2ForObjectDetection.from_pretrained(MODEL_ID).to(device).eval()
    print(f"model loaded in {time.perf_counter() - t0:.1f}s")

    image = Image.open(image_path).convert("RGB")
    prompts = list(PROMPTS)
    inputs = processor(text=[prompts], images=image, return_tensors="pt").to(device)

    t0 = time.perf_counter()
    with torch.no_grad():
        outputs = model(**inputs)
    if device == "cuda":
        torch.cuda.synchronize()
    print(f"inference: {time.perf_counter() - t0:.2f}s")

    # ---- our own decoding of the raw outputs (first image of the batch) ----
    # logits:     (patches, prompts)  how well each image patch matches each prompt
    # pred_boxes: (patches, 4)        one box per patch, (cx, cy, w, h) from 0 to 1
    logits = outputs.logits[0]
    boxes = outputs.pred_boxes[0]
    print(f"logits {tuple(logits.shape)}, pred_boxes {tuple(boxes.shape)}")

    scores, prompt_idx = torch.sigmoid(logits).max(dim=1)   # best prompt per patch
    keep = scores > SCORE_THRESHOLD
    scores, prompt_idx, boxes = scores[keep], prompt_idx[keep], boxes[keep]

    # OWLv2 pads the image to a square (right and bottom) before resizing,
    # so the 0..1 coordinates are relative to the padded square, not the original.
    side = max(image.size)
    cx, cy, w, h = boxes.unbind(-1)
    xyxy = torch.stack([(cx - w / 2) * side, (cy - h / 2) * side,
                        (cx + w / 2) * side, (cy + h / 2) * side], dim=-1)
    xyxy[:, 0::2] = xyxy[:, 0::2].clamp(0, image.width)
    xyxy[:, 1::2] = xyxy[:, 1::2].clamp(0, image.height)

    # Non-maximum suppression per class: drop boxes that mostly overlap a better one.
    final = []
    for p in prompt_idx.unique():
        if PROMPTS[prompts[p]] is None:      # best match was a distractor: discard
            continue
        idx = (prompt_idx == p).nonzero().flatten()
        for i in idx[nms(xyxy[idx], scores[idx], NMS_IOU)]:
            final.append((PROMPTS[prompts[p]], scores[i].item(), xyxy[i].tolist()))

    draw = ImageDraw.Draw(image)
    for name, score, (x1, y1, x2, y2) in sorted(final, key=lambda f: -f[1]):
        print(f"  {name:<12} {score:.2f}  ({x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f})")
                # debug: how strongly did this box's patch match every prompt?
        j = (xyxy == torch.tensor([x1, y1, x2, y2], device=xyxy.device)).all(dim=1).nonzero()[0, 0]
        patch_scores = torch.sigmoid(logits[keep][j])
        print("      " + ", ".join(f"{t}={s:.2f}" for t, s in zip(prompts, patch_scores.tolist())))
        draw.rectangle([x1, y1, x2, y2], outline=COLORS[name], width=4)
        draw.text((x1 + 4, y1 + 4), f"{name} {score:.2f}", fill=COLORS[name])

    out = Path("data") / f"owlv2_{image_path.stem}.jpg"
    image.save(out)
    print(f"{len(final)} boxes drawn -> {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))