# Effort study: how to run it

Goal: measure how much time and work the AI assistance saves, without losing quality.
You label 40 construction-site photos: 20 by hand (set A), 20 with the AI (set B).
The two sets have the same mix of easy and busy images (71 and 72 boxes).
Plan about 1 to 1.5 hours; pauses between images do not count against you.

## 1. Start

1. Start the app as usual (PowerShell, in the project folder):
   ```
   .venv\Scripts\Activate.ps1
   $env:PRELOAD_MODELS = "1"; python -m uvicorn app.main:app --app-dir backend
   ```
2. In a **second** PowerShell window (also in the project folder, with `.venv` activated):
   ```
   python scripts/effort_study.py setup
   ```
   It creates two projects: **Effort study A (manual)** and **Effort study B (AI-assisted)**,
   each with 20 images named `A01_...` to `A20_...` and `B01_...` to `B20_...`.
3. In the browser, press **Ctrl+F5**.

## 2. What to label (the same in both sets)

Every visible **person, head, helmet, safety-vest, gloves, glasses**:
- **person**: the whole visible body
- **head**: the head, including a helmet if one is worn
- **helmet**, **safety-vest**, **gloves** (each glove its own box), **glasses**
Tight boxes, no box for things you cannot recognise. Work at your normal speed: not
rushed, not extra careful. Being equally careful in both sets is what matters.

## 3. Order: alternate between the sets

Working in four blocks evens out the warm-up effect (you get faster as you go):

| Block | Project | Images | Mode (top bar) |
|---|---|---|---|
| 1 | Effort study A (manual) | A01 to A10 | **Manual** |
| 2 | Effort study B (AI-assisted) | B01 to B10 | **AI-assisted** |
| 3 | Effort study A (manual) | A11 to A20 | **Manual** |
| 4 | Effort study B (AI-assisted) | B11 to B20 | **AI-assisted** |

**Before each block, check the Mode in the top bar.** The analysis warns if events were
logged in the wrong mode, but it cannot undo them.

### Set A (manual)
For each image: pick the label (keys 1 to 6), drag the boxes, fix them, then **Enter**
(saves as finished and opens the next image). No AI: the AI buttons stay greyed out in Manual mode.

### Set B (AI-assisted)
1. At the start of block 2, click **Auto-label new images (20)** once. The model labels all
   20 images in the background (about 20 seconds); start with B01 when it is done.
2. For each image: untick or reject (X) wrong suggestions, fix boxes that are slightly off,
   draw anything missing, then **Enter** (accepts the ticked suggestions and saves).
Keep **Model: OWLv2** and the per-label thresholds as they are.

### Both sets
- Finish every image with **Enter** (its dot turns green).
- Do not go back to change finished images; it would mix up the times.
- A break is fine at any time: pauses longer than 60 seconds count as 60 seconds.

## 4. Results

After the last image (the app may keep running):
```
python scripts/effort_study.py analyse
```
It writes `results/effort_study/`:
- `summary.md`: time and actions per image, share of boxes from the AI, quality against
  SH17's own labels (precision, recall, F1, IoU), and the time saving with a 95% interval
- `per_image.csv`: every image's numbers
- `time_per_image.png`: the time per image of both sets as a box plot

## 5. The exported dataset for the submission

Both study projects are finished, human-checked datasets. Export each as COCO (and YOLO
or VOC if wanted): open the project, pick the format in the top bar, click **Export**.
