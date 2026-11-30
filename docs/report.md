# Report material: AnnotateAI

A living collection of everything the report needs, in the order of the brief's sections.
Each claim names the file it comes from, so numbers can be checked and figures copied.
Write the report from this; keep adding to it as the project changes.

Brief sections: problem and users · features · architecture · models and fine-tuning ·
evaluation with failure cases · limitations · references.

---

## 1. Problem and users

**Problem.** Object detection needs labelled boxes, and drawing them by hand is slow:
in our own study, 54 seconds per image and 15 seconds per box. Ready-made AI can propose
boxes, but it is wrong in ways that depend on the domain, so a person must stay in charge.

**Users.** Anyone who needs bounding-box labels for their own images and labels:
researchers and students building datasets (e.g. PPE on construction sites, cells in
microscopy, vehicles in aerial photos), and small teams without a labelling budget.

**Scope set by the course.** General-purpose (any image domain, user-defined labels, no
hard-coded dataset), at least one model assisting inside the app, standard export,
evaluation of model quality and of effort saved, own code (no wrapped annotation tool,
no cloud AI API; pretrained models downloaded and run locally).

**Goal in one sentence.** Label faster without losing quality, on any domain, with the
AI as an assistant whose every box a person reviews.

---

## 2. Features (with why each matters)

| Feature | What it does | Why |
|---|---|---|
| Any domain | Uploads JPEG, PNG, WebP, BMP, GIF, TIFF, 16-bit/float, DICOM; converted once to viewable 8-bit (contrast-stretched), EXIF rotation fixed, huge images scaled | Microscopy, medical, aerial and scanned images are not 8-bit JPEGs |
| User-defined labels | Per project: add, rename (boxes follow), recolour, reorder, delete; label sets import/export as JSON | Professor's scope change: no labels in code |
| Zero-shot AI (OWLv2) | Suggests boxes for any label name, no training; optional prompt per label and ignore list for look-alikes | Helps from the first image of a new domain |
| Auto-label + review | Labels all new images in the background, or with "Auto-label all unfinished" every image not marked done that has no suggestions yet (hand-drawn boxes kept; suggestions repeating them, same label and IoU >= 0.5, dropped; done images never touched); each image waits for a person: tick, untick, reject, relabel, accept | Human in the loop: nothing becomes a label unchecked |
| Smart select (SAM) | Second model. Click an object (Shift+click: "not this part") or drag a box: SAM outlines it; a label picker floats just above the outline (follows zoom/pan), and one click on a label (or key 1-9) keeps it as a box of that label with a polygon. **O** outlines an existing box or AI suggestion | Exact outlines (segmentation) in one click instead of drawing polygons point by point; works on any image because SAM does not need class names |
| One-click relabel | Label dropdown on every suggestion and box | A wrong AI label is fixed without redrawing; counted as "edited" |
| Learned thresholds | Per label and per model, the best-F1 threshold from the user's own reviewed images, offered with one click | Replaces hand-tuning; adapts to each domain and model |
| Own trained model | Fine-tune RT-DETR on an export (own training loop), choose it per project | Fixes domains where zero-shot fails |
| Import / export | Import COCO zips (this app, Roboflow, CVAT); export COCO, YOLO, Pascal VOC with images | Standard formats in and out |
| Telemetry | Every action logged with time and mode | Makes the effort study possible |
| One-command run | `docker compose up` (CPU), GPU variant | Reproducible grading |

Design (style B): light, colourful workspace; thumbnails with status pills; AI panel;
keyboard shortcuts for everything (S suggest, A accept, X reject, Enter accept and next,
M smart select, O outline). Box/Smart select switch in the toolbar.

Screenshots to take for the report: annotation screen with AI suggestions; label manager
with the Learned column; auto-label review (purple "To review" pills); model choice.

---

## 3. Architecture

```
Browser: HTML, CSS, JavaScript (canvas drawing, no framework)
   │  JSON over HTTP
FastAPI backend ── SQLite (projects, labels, images, boxes, AI suggestions + review decisions, events)
   ├── OWLv2 detector (zero-shot)         ┐ same interface: detect(image, prompts)
   ├── RT-DETR detector (fine-tuned)      ┘
   └── SAM segmenter: clicks/box → mask → our geometry.py → polygon
Offline: training/ (own loop, Kaggle T4) · evaluation/ (own metrics) · scripts/ (datasets, effort study)
```

Choices and reasons:
- **FastAPI + plain JS, no UI framework**: small, fast, every line our own (course rule).
- **SQLite**: one file, transactions keep boxes and AI decisions consistent; no server to run.
- **Suggestions stored separately from labels**, each with a decision (pending, accepted,
  edited, rejected): makes acceptance rates and learned thresholds measurable.
- **Image conversion at upload**: browser, model and stored boxes always see the same pixels.
- **Docker**: CPU by default (any grader machine), optional GPU file; data in `./data`.

Tests: 185 automated tests (`python -m pytest -q`), incl. metric agreement with pycocotools,
export → import round trip, a tiny random RT-DETR running the full training pipeline.

---

## 4. Models and fine-tuning

| | OWLv2 | RT-DETR-R18 | SAM ViT-B |
|---|---|---|---|
| Checkpoint | `google/owlv2-base-patch16-ensemble` | `PekingU/rtdetr_r18vd` | `facebook/sam-vit-base` |
| Paper | Minderer et al., NeurIPS 2023 | Zhao et al., CVPR 2024 | Kirillov et al., ICCV 2023 |
| Size | 620 MB, ~155 M parameters | 81 MB, ~20 M parameters | 375 MB, ~94 M parameters |
| Pretrained on | Web image-text data + detection data | COCO 2017 (80 classes) | SA-1B (11 M images, 1.1 B masks) |
| Role | Zero-shot suggestions for any label | Fine-tuned project model | Outline of what the user clicks/boxes |
| Speed (GTX 1650 / CPU in Docker) | ~1 s / ~13 s per image | 0.075 s / 0.7-0.8 s per image | GPU: first prompt on an image 0.82 s (median, includes the encoder), each further prompt 40 ms. CPU in Docker: model load 2 s, encoder 40-60 s per image (started in the background when an image opens), each further prompt 0.2-1 s |

**Our own code around OWLv2**: prompts from labels; decoding (sigmoid scores, boxes from the
padded square, every label scores every patch, ignore prompts, NMS, max 100 per label).

**Fine-tuning (our own loop, `training/train.py`)**: augmentation (flips, crop-and-zoom,
colour), AdamW with lower backbone LR, warm-up + cosine schedule, mixed precision (off on
GTX 16xx, which computes wrong values in fp16: mAP 0.000 vs 0.924 in fp32), gradient
clipping 0.1, validation mAP every epoch with our metrics, early stopping, best-F1
thresholds saved with the model. From the library only: the network and its matching loss.
Trained on Kaggle (T4): BCCD 10 min (best epoch 29 of 49), SH17 68 min (30 epochs).

**Why OWLv2 as the base model (and not SAM).** The brief asks for a model that actively
helps label, with labels the user defines. That needs open-vocabulary *detection*: understand
a label name and find the matching objects alone. SAM (Meta, 2023) is just as recent but does
*segmentation*: given a click or box from the user, it outlines that one object, without
knowing what it is, so it cannot suggest labelled boxes by itself. Different tasks, not
"more or less advanced". SAM complements a detector (detector finds and names, SAM outlines),
so it was added as the **second model** (smart select, below).

**SAM in the app (our own code around it, `backend/app/models/sam.py`, `backend/app/geometry.py`).**
- SAM runs in two steps: the image encoder (slow, once per image) and the prompt decoder
  (milliseconds per click). We cache the embedding of the last 4 images, so only the first click
  on an image pays for the encoder. Measured on the GTX 1650: model load 26 s on first use,
  then 0.095 s per click on the same image.
- One click is ambiguous (shirt or whole person?): SAM returns 3 candidates, we keep the one with
  the highest predicted IoU. With several clicks or a box we ask for a single mask.
- Mask → polygon is our own code (no OpenCV): split the mask into 8-connected pieces and fill
  holes (SciPy labelling); a **box** prompt keeps every piece of at least 5 % of the largest
  (a person cut in two by a table stays one person), a **click** keeps the piece under the click;
  trace each outer boundary with Moore-neighbour tracing (Jacob's stopping criterion), simplify
  with Douglas-Peucker (epsilon 1.5 px), and join several pieces into one outline with zero-width
  bridges (keyhole trick), so the export stays one polygon per object. A bicycle mask became a
  93-point polygon. 10 unit tests (square, L-shape, disc area within 8 %, one-pixel lines, holes,
  several pieces, clicked piece). Both piece rules came from the evaluation in 5.8.
- Boxes from SAM are stored with `origin = "sam"` and the polygon, and exported as COCO
  `segmentation`. Moving/resizing a box moves/scales its outline. **O** gives an existing box or
  AI suggestion an outline (OWLv2 finds and names, SAM outlines: the two models combined).
- Live check (vehicle image, GTX 1650): one click on the bicycle frame outlined only a sticker
  (failure case: ambiguous click on a thin part); a dragged box around the bicycle gave the whole
  bicycle (SAM quality 95 %). Lesson for users: drag a box for thin or complex objects, or add clicks.

**Why OWLv2 among open-vocabulary detectors.** YOLO-World ships with Ultralytics (complete
framework, course rule; AGPL). OWL-ViT v1 is the weaker predecessor. Grounding DINO is a real
alternative we did not benchmark (future work: it would plug in as a third detector behind the
same `detect()` interface and could be scored with the same scripts; postponed so the report and
demo come first, and because an 8 GB laptop holds only one detector in memory at a time). OWLv2: Apache 2.0, native in Transformers,
1 s per image on a 4 GB GPU, strong on rare classes through web-scale self-training.

Not used, and why: YOLO/Ultralytics (complete framework = course rule; AGPL); OWLv2
example-box queries (measured worse than text, see 5.5); SAM 2 / HQ-SAM (newer, but the
original SAM is enough for single images and is the best documented; possible upgrade).

---

## 5. Evaluation

All metrics by our own code (`evaluation/metrics.py`); matches pycocotools to 6 decimals
(`tests/test_metrics.py`). mAP@0.5 unless stated.

### 5.1 Zero-shot on three domains, no tuning (`results/cross_domain/summary.md`)

| Domain | Images | Labels | Prompts | mAP@0.5 | mAP@[.5:.95] |
|---|---:|---:|---|---:|---:|
| Construction sites (SH17) | 500 | 6 | plain names | **0.736** | 0.445 |
| Street and everyday (COCO val2017) | 300 | 80 | plain names | **0.659** | 0.464 |
| Blood smear microscopy (BCCD) | 72 | 3 | plain names ("RBC") | 0.099 | 0.041 |
| Blood smear microscopy (BCCD) | 72 | 3 | plain words ("a red blood cell") | 0.220 | 0.106 |

Per label (SH17, plain names): person 0.795, head 0.620, helmet 0.830, vest 0.698,
gloves 0.706, glasses 0.770. BCCD (plain words): RBC 0.450, WBC 0.208, platelets 0.001.

### 5.2 Fine-tuning on reviewed labels (`results/finetuned/`)

| Test set | Zero-shot | Fine-tuned RT-DETR-R18 |
|---|---:|---:|
| BCCD, 72 images (205 training images) | 0.220 | **0.924** (rerun 0.927) |
| — RBC / WBC / platelets | 0.450 / 0.208 / 0.001 | 0.874 / 0.986 / 0.912 |
| SH17, 500 images (3000 training images) | **0.736** | 0.679 |
| — person / head | 0.795 / 0.620 | **0.873 / 0.870** |
| — helmet / vest / gloves / glasses | **0.830 / 0.698 / 0.706 / 0.770** | 0.758 / 0.564 / 0.448 / 0.562 |

Reading: fine-tuning pays off where zero-shot fails (BCCD +0.70); where zero-shot already
works, 3000 images help frequent labels and hurt rare, small ones. Reproducible (0.924 vs 0.927).
Figures: `runs/*/history.png` (not in git; from the Kaggle zip), `results/finetuned/*/pr_curves.png`.

### 5.3 Effort study (`results/effort_study/summary.md`, protocol `docs/effort_study.md`)

One annotator, 40 SH17 images not used for tuning, two sets with equal difficulty (71 vs 72 boxes).

| | Manual | AI-assisted |
|---|---:|---:|
| Seconds per image (mean / median) | 54.3 / 41.9 | **22.9 / 12.6** |
| Seconds per true box | 15.3 | **6.4** |
| Actions per image | 7.5 | **2.1** |
| Final boxes from the AI | 0% | 79.5% |
| F1 vs SH17 labels | 0.74 | **0.84** |
| Mean IoU of correct boxes | 0.806 | 0.829 |

AI-assisted took **42% of the manual time** (95% bootstrap 22%-74%). Order effect checked:
no practice effect in the manual set (54.5 → 54.0 s), same result against its practised half.
Outlier B01 (132 s) = one-time auto-label wait; without it 17.1 s per image.
Figure: `results/effort_study/time_per_image.png`.

### 5.4 Learned thresholds (`notes/failure_cases.md`, `evaluation/experiments/calibration_check.py`)

After 60 reviewed SH17 images: person 0.11 (full evaluation 0.14), head 0.06 (0.06),
gloves 0.25 (0.20); recall person 46% → 92%, head 20% → 78%. Rare labels (<8 boxes):
correctly "not enough history".

### 5.5 Design experiments that changed the app (`notes/failure_cases.md`)

| Experiment | Result | Decision |
|---|---|---|
| Hand-written prompts vs plain names (SH17) | 0.607 vs **0.736**; "a human head" 0.40 vs "head" 0.62 | Plain names by default; old template kept as ablation |
| Ignore list ablation | costs only 0.009 | Optional per project |
| One label per patch vs every label scores every patch | SH17 0.599/0.598, COCO 0.651/0.657, BCCD 0.067/**0.122** (RBC 0.000 → 0.164) | Independent labels by default |
| Cut-off 0.05 vs 0.01 (BCCD) | RBC 0.164 → **0.486** (right boxes score ~0.01) | App asks down to 0.01, max 100 per label |
| Example box instead of text (SH17, other images) | person 0.43 vs text **0.85** | No "find similar" button |
| Example box, same image / BCCD | 0.13 vs **0.76**; RBC 0.23 vs **0.48** | Same |

### 5.6 Failure cases (with pictures for the report)

| Case | Evidence | Cause |
|---|---|---|
| Cap and head wrap taken for hard hats (0.67, 0.62) | `results/owlv2_zero_shot/failure_cap_as_helmet.jpg` | Shape resembles a helmet |
| Small distant heads missed | head recall by width: <2% 0.15, >10% 0.72 | Below the 16 px patch size |
| Red blood cells labelled "white blood cell" | BCCD analysis, `notes/failure_cases.md` | Web-trained concepts; labels compete |
| Platelets never found zero-shot | BCCD 0.001 | Nothing like them in web photos |
| Trees from above not found (best 0.18) | `results/geospatial_demo/owlv2_aerial_overlays.jpg` | Overhead shape unlike "tree" in photos |
| Roads as large boxes | same image | Long thin objects suit masks, not boxes |
| Bright shirts as vests, nested glove boxes, bare hands as gloves | first experiments, `notes/failure_cases.md` | Colour bias; NMS limits |
| GTX 1650 wrong in fp16 | mAP 0.000 vs 0.924 | Hardware; fp16 switched off there |

### 5.8 SAM outline quality (`results/sam_quality/`, `evaluation/experiments/sam_quality.py`)

No mask labels in our test sets, so SAM is scored by **box IoU**: the box around the outline the
app stores (after our polygon code) against the labelled box. 3,967 objects, 3 domains, two prompts
per object: the labelled box (as **O**) and one click at the box centre (as Smart select).

| Domain | Objects | Box prompt: mean IoU | IoU >= 0.5 | IoU >= 0.75 | One click: mean IoU | IoU >= 0.5 |
|---|---:|---:|---:|---:|---:|---:|
| COCO everyday | 2335 | **0.851** | 98 % | 84 % | 0.540 | 55 % |
| SH17 workplace | 687 | **0.808** | 96 % | 72 % | 0.453 | 45 % |
| BCCD microscope | 945 | **0.705** | 95 % | 36 % | 0.535 | 64 % |

Speed (GTX 1650): first prompt on an image 0.82 s (median, includes the encoder), every further
prompt 40 ms.

**The evaluation changed the app.** The first version kept only the largest piece of SAM's mask:

| Mean IoU | Box: SAM raw mask | Box: largest piece (before) | Box: all pieces (now) | Click: largest (before) | Click: clicked piece (now) |
|---|---:|---:|---:|---:|---:|
| COCO | 0.865 | 0.803 | **0.851** | 0.539 | 0.540 |
| SH17 | 0.826 | 0.766 | **0.808** | 0.450 | 0.453 |
| BCCD | 0.708 | 0.704 | 0.705 | 0.535 | 0.535 |

A box often holds an object split into pieces (occlusion), and dropping pieces cost up to 0.05.
For clicks the mean barely moves, but the example figure showed outlines far from the click
(the largest piece was a different object, 73 of 3,967 objects lost > 0.2 IoU); now the clicked
piece is kept.

Reading: with a box SAM outlines tightly in every domain, even microscope images it never saw
(95 % of cells at IoU >= 0.5). One click is ambiguous: SAM picks a part or a neighbour
(laptop 0.24: screen only; skis 0.14; couch, bench, train under 0.3; small SH17 objects 0.24),
while compact objects work (elephant, apple, phone, ball, helmet: 0.70-0.79). Weakest box
result: platelets (0.49), tiny and low-contrast. Advice built into the app's help: drag a box
for thin, large or composite objects, add clicks (Shift+click to exclude). Figure with the best
and worst single clicks: `results/sam_quality/examples.jpg` (failures: the click lands on the
ground around a tiny person, on the logo of a truck, on dark clothing, on a hand over a laptop).
Limits of the measure: box IoU shows extent, not boundary detail; the click at the box centre
is a pessimistic stand-in for a user, who clicks on the object and adds clicks.

### 5.7 Geospatial check, visual only (`results/geospatial_demo/`)

OpenAerialMap, 8 views, CC BY 4.0: cars found on city streets (21, best 0.50), buildings
found; trees not found with any prompt; roads as large boxes.

---

## 6. Limitations and future work

- Zero-shot fails far from web photos (microscopy, overhead trees): review and fine-tuning must carry it.
- Effort study: one annotator, 20 images per set, one domain (wide interval 22-74%).
- One model per project, although the best model differs per label (SH17: RT-DETR for person/head, OWLv2 for the rest).
- Outlines come only from SAM (no manual polygon editing of single points); SAM is measured with
  box IoU (5.8), not mask IoU: our test sets have no mask labels (COCO's masks would need the full
  COCO annotation download).
- SAM on a CPU (Docker, no GPU): the image encoder takes 40-60 s per image (profiled: memory-bound
  copies and additions in the Docker VM, not the matrix products). Hidden as far as possible: the
  page asks the server to encode the open image in the background as soon as Smart select is on
  (`POST /api/images/{id}/sam/prepare`, only the newest image is queued), and the GPU-only warm-up
  run was dropped on CPU (load 45 s -> 2 s). Measured: first click 75 s after opening an image
  1.2 s, further prompts 0.2 s. A GPU (or a smaller SAM variant such as MobileSAM/EfficientSAM)
  would remove the wait; future work.
- No user accounts yet; public deployment (Hugging Face Spaces) planned.
- SH17 labels are themselves incomplete; quality numbers measure agreement with SH17.
- CPU-only Docker is slow for OWLv2 (~13 s per image).

---

## 7. References (full list in `REFERENCES.md`)

Models: OWLv2 (Minderer et al. 2023), RT-DETR (Zhao et al. 2024), SAM (Kirillov et al. 2023).
Datasets: SH17 (Ahmad & Rahimi 2024, CC BY-NC-SA 4.0), COCO (Lin et al. 2014), BCCD (MIT),
OpenAerialMap (CC BY 4.0). Libraries: PyTorch, Transformers, FastAPI, Pillow, pydicom,
NumPy, SciPy, Matplotlib, pycocotools (test only), Tabler Icons.
Exported dataset in `dataset/`: CC BY-NC-SA 4.0 (from SH17).

---

## 8. Deliverables checklist

- [x] App: upload, label, AI assistance, export (COCO/YOLO/VOC)
- [x] Evaluation: mAP/IoU on 3 domains, fine-tuning, failure cases
- [x] Effort study: manual vs assisted
- [x] Repo: README, `docker compose up`, evaluation scripts, tests
- [x] Exported dataset with images (`dataset/`)
- [x] Trained models shared on Google Drive (public links in the README); repo to be made public
- [ ] Report (from this file)
- [ ] Demo video: upload → AI-assisted labelling → correction (relabel, reject) → export
