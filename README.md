# AnnotateAI

A general-purpose image annotation tool with an AI assistant that works on **any
image domain and any labels you define**, and keeps a person in charge of every box.

Draw bounding boxes by hand, or let the AI propose them and review: keep, fix or
reject each suggestion. The AI starts with zero setup (name a label, it looks for it),
learns from your reviews, and can be replaced by a model fine-tuned on your own
labels. Everything runs locally; no image leaves the computer.

**Measured:** labelling with the AI took **42% of the manual time** (58% saved) and gave
*better* labels (F1 0.84 vs 0.74 against the reference labels). Fine-tuning on 205
reviewed images lifted a domain where the general model failed from mAP@0.5 **0.22 to 0.92**.

## Start

```
docker compose up
```

Open **http://localhost:8000**. The first start downloads OWLv2 (620 MB) and SAM (375 MB)
into a Docker volume: the app is up in about 30 seconds, AI suggestions after about 2.5 minutes
(the status line in the AI panel says when), and SAM a few minutes later. Later starts take
under a minute. The container needs about 1.5 GB of memory, up to 2.5 GB while SAM reads an image.

Speed on a CPU (measured in Docker on a 12-thread laptop CPU, 3.7 GB for Docker):
- OWLv2 suggestions: about 13 seconds per image; a fine-tuned model: under 1 second.
- SAM (Smart select): reading an image takes 40-60 seconds. The app starts it in the background as
  soon as an image is open with Smart select on, so by the time you click it is usually done;
  every click after that takes 0.2-1 second.

With an NVIDIA GPU (OWLv2 about 1 second per image, SAM under 1 second per image on a GTX 1650):

```
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

Projects, images and trained models are stored in `./data`, the same folder the app uses
when run without Docker. After pulling new code, rebuild once: `docker compose up --build`.

## Trained models (optional download)

OWLv2 and SAM download by themselves on first start. The two RT-DETR models fine-tuned in this
project (80 MB each) are kept out of git and shared on Google Drive:

| Model | Labels | Trained on | Download |
|---|---|---|---|
| `bccd_r18` | RBC, WBC, Platelets | BCCD blood smears, 205 images (mAP@0.5 0.924) | [bccd_r18.zip](https://drive.google.com/file/d/1zN-fe08z9uZvwT--yoy6TFJdVnsSTBF1/view?usp=sharing) |
| `sh17_r18` | person, head, helmet, safety-vest, gloves, glasses | SH17 construction sites, 3000 images (mAP@0.5 0.679) | [sh17_r18.zip](https://drive.google.com/file/d/1x_O9XyUN1pLKOqRZmAMzx5iTxtI77pTp/view?usp=sharing) |

Unzip each so that the files end up like `data/models/bccd_r18/model.safetensors`
(next to `classes.json` and `config.json`), then restart the app (or the container: `./data` is
shared with Docker). A project uses a trained model once you choose it under
**AI assistant → Model**; it suggests only its own labels, so give the project the same label names.

## Try it in 5 minutes (for graders)

1. `docker compose up`, open http://localhost:8000.
2. **Import dataset** (top bar) → choose `dataset/Effort_study_B_AI-assisted_coco.zip` from this
   repository: a project with 20 construction-site photos and their reviewed labels appears.
3. Look through the images (← →); every box can be moved, resized, relabelled (the label
   dropdown in the **Boxes** list) or deleted.
4. **New project** with your own labels (for example `car, person, bicycle`), drop a few of
   your own photos on the page, set **Mode: AI-assisted** and press **S**: the AI suggests boxes
   for labels it has never been trained on. Untick or relabel wrong ones, **Enter** accepts.
5. Optional, the trained models (see [Trained models](#trained-models-optional-download) below):
   download both zips, unzip them into `data/models/`, restart, and choose them under
   **AI assistant → Model**. `bccd_r18` needs labels `RBC, WBC, Platelets` and blood smear images
   (`scripts/bccd_to_coco.py` prepares the public BCCD test set).
6. **Export** (top bar) as COCO, YOLO or Pascal VOC.

<details>
<summary>Without Docker (Python 3.11)</summary>

```
python -m venv .venv
.venv\Scripts\Activate.ps1                       # Windows; on Linux/macOS: source .venv/bin/activate
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126   # or .../whl/cpu
pip install -r backend/requirements.txt
python -m uvicorn app.main:app --app-dir backend
```
Set `PRELOAD_MODELS=1` to load the model at start instead of on the first suggestion.
</details>

## What it does

| Feature | Why it matters |
|---|---|
| **Any labels, any domain** | Labels are per project and managed in the app (add, rename, recolour, delete, reorder). Uploads accept JPEG, PNG, WebP, BMP, GIF, TIFF, 16-bit and float images, and DICOM medical scans; drag and drop works. |
| **Zero-shot AI suggestions** | OWLv2 finds any label by its name, with no training. Each label can get its own prompt ("a red blood cell") and an ignore list for look-alikes. |
| **Auto-label, then review** | One click labels every new image in the background, or every unfinished image (**Auto-label all unfinished**: keeps boxes you drew, skips images marked Done). Each image waits for a person: untick or reject wrong boxes, fix others, Enter accepts the rest. Nothing becomes a label unchecked. |
| **Thresholds that learn** | From your reviewed images the app measures, per label and per model, which score threshold works best, and offers it with one click. |
| **Your own trained model** | Fine-tune RT-DETR on an export of your reviewed labels (our own training loop, on Kaggle's free GPU), drop it into `data/models/`, and choose it per project. |
| **Smart select with SAM** | Second model: click an object (or drag a box) and SAM outlines it exactly; Enter keeps it as a box with a polygon. **O** adds an outline to any box or AI suggestion. Outlines are exported as COCO segmentation. |
| **Fix any label in one click** | Every AI suggestion and every box has a label dropdown: a wrong label is corrected without redrawing (and counted as an edit in the statistics). |
| **Standard import and export** | Import a COCO dataset zip (from this app, Roboflow, CVAT and others) as a ready project; export COCO, YOLO and Pascal VOC, each as a zip with the images. |
| **Measured, not assumed** | Every action is logged with time and mode (manual or AI-assisted); the effort study reads that log. |

### Using it

1. **New project**: name it, add labels now or later (**Labels → Manage**). Example label sets: `templates/`.
   Or **Import dataset** to start from an existing COCO zip.
2. **Upload images**, or drop them on the page.
3. Label by hand: pick a label (**1–9**), drag a box; **Enter** saves and opens the next image.
4. Or with the AI: set **Mode: AI-assisted**, then **S** for suggestions on this image or
   **Auto-label new images** / **Auto-label all unfinished** for the whole project. Review: untick or **X** wrong ones, pick the right label in a
   suggestion's dropdown, **Enter** accepts the ticked ones.
5. Exact outlines: press **M** (Smart select), click the object (Shift+click: not this part) or
   drag a box around it, then click its label in the picker above the outline (or press **1–9**). SAM (375 MB) downloads on first use.
6. **Export** in the top bar.

All keyboard shortcuts are listed in the app's **Shortcuts** panel.

## Results

All metrics are computed by our own code (`evaluation/metrics.py`), which matches the official
COCO evaluation (pycocotools) to 6 decimal places.

**Zero-shot on three domains** (same code, no tuning; `results/cross_domain/summary.md`):

| Domain | Labels | mAP@0.5 |
|---|---|---:|
| Construction sites (SH17, 500 images) | 6 | **0.736** |
| Street and everyday scenes (COCO, 300 images) | 80 | **0.659** |
| Blood smear microscopy (BCCD, 72 images) | 3 | 0.220 |

**Fine-tuned on reviewed labels** (RT-DETR-R18, same test images; `results/finetuned/`):

| Domain | Zero-shot | Fine-tuned |
|---|---:|---:|
| Blood smear microscopy (205 training images) | 0.220 | **0.924** (rerun: 0.927) |
| Construction sites (3000 training images) | **0.736** | 0.679 |

Fine-tuning pays off where the general model fails; where it already works, the rare labels
need more examples than this subset had (person and head improve, gloves and glasses drop).

**Effort study** (one annotator, 2 × 20 images; `results/effort_study/summary.md`):

| | Manual | AI-assisted |
|---|---:|---:|
| Seconds per image | 54.3 | **22.9** |
| Actions per image | 7.5 | **2.1** |
| F1 against the reference labels | 0.74 | **0.84** |

**SAM outlines** (box IoU of the stored outline against the labelled box, 3,967 objects;
`results/sam_quality/summary.md`):

| Domain | Box prompt (O, drag) | One click |
|---|---:|---:|
| Everyday (COCO) | **0.851** | 0.540 |
| Workplace (SH17) | **0.808** | 0.453 |
| Microscope (BCCD) | **0.705** | 0.535 |

A box gives a tight outline in every domain; one click is ambiguous (a part or a neighbour), so
drag a box or add clicks. 0.82 s for the first prompt on an image, 40 ms for each further one.

Failure cases, design decisions and every experiment behind them, including the ones that
did not work: [`notes/failure_cases.md`](notes/failure_cases.md).

## Reproduce the evaluation

```
python scripts/sh17_to_coco.py --split val --n 500      # SH17 from Kaggle, unzipped in data/datasets/sh17
python scripts/coco_subset.py                           # COCO val2017 subset
python scripts/bccd_to_coco.py --split test             # BCCD from GitHub, unzipped in data/datasets/bccd_raw
python evaluation/cross_domain.py                       # zero-shot on all three domains (about 30 min on a GTX 1650)
python scripts/effort_study.py setup / analyse          # effort study, see docs/effort_study.md
python evaluation/experiments/sam_quality.py            # SAM outline quality (about 25 min on a GTX 1650)
```

Fine-tuning: `training/README.md` and the Kaggle notebook `training/kaggle_finetune.ipynb`.
Evaluation details: `evaluation/README.md`. Tests (185): `python -m pytest -q`.

## How it is built

```
browser (HTML, CSS, JavaScript; canvas drawing, no framework)
   │  JSON over HTTP
FastAPI backend ─── SQLite: projects, labels, images, boxes, AI suggestions and their review decisions, events
   │
   ├── OWLv2 (zero-shot, text prompts)        ┐ same interface; decoding, thresholds,
   ├── RT-DETR (fine-tuned, per project)      ┘ matching and metrics are our own code
   └── SAM (outlines on click; mask → polygon is our own code)
```

| Folder | Content |
|---|---|
| `backend/app/` | API (`main.py`), database, upload conversion, export, auto-label job, threshold learning |
| `backend/app/models/` | OWLv2 and trained RT-DETR detectors, SAM segmenter |
| `backend/app/static/` | The web page |
| `training/` | Fine-tuning: data and augmentation, training loop, prediction, Kaggle notebook |
| `evaluation/` | Metrics, prediction and scoring scripts, experiments |
| `scripts/` | Dataset converters, effort study |
| `results/` | Every reported number, with plots |
| `dataset/` | The exported annotated dataset (COCO, with images) |
| `templates/` | Example label sets to import |
| `notes/`, `docs/` | Findings and failure cases; effort study protocol |
| `tests/` | 185 automated tests |

## Limitations

- Zero-shot fails on domains far from web photos (microscopy: platelets are not found at all);
  there, review and fine-tuning must do the work.
- The effort study has one annotator and 20 images per set: the saving is clear, its size uncertain
  (95% interval 22% to 74% of the manual time).
- A project uses one model for all labels, although the best model can differ per label.
- Outlines come from SAM only; single polygon points cannot be edited by hand.

## References and licences

Models, datasets and libraries with their licences: [`REFERENCES.md`](REFERENCES.md).
The exported dataset in `dataset/` is CC BY-NC-SA 4.0, like SH17, its source.
