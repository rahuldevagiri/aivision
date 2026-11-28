# Failure cases and observations

Raw notes for the report's evaluation section. Each entry records what was tried and what happened.

## Setup

- **Model:** OWLv2 base, `google/owlv2-base-patch16-ensemble`, zero-shot (no fine-tuning)
- **Hardware:** NVIDIA GTX 1650 (4 GB). About 1 s per image after a 7 s first-call warm-up. 0.8 GB GPU memory.
- **Test image:** `pexels-photo-10383595.jpg` from the SH17 validation subset (5 workers at a building site)
- **Post-processing (own code):** sigmoid scores, best prompt per patch, score threshold, per-class NMS at IoU 0.5, distractor prompts

## Experiment 1: score threshold 0.2 vs 0.1

| Threshold | Boxes | New boxes correct |
|---|---|---|
| 0.2 | 10 | n/a (baseline) |
| 0.1 | 15 | 1 of 5 (one head). The other 4 were wrong or duplicates |

**Finding:** lowering the threshold raises recall slightly but costs much more in precision.
One threshold does not suit all classes. Correct helmets score up to 0.56, correct people about 0.28, correct heads only about 0.12.
**Next:** choose per-class thresholds from precision-recall curves on the full subset.

## Experiment 2: prompt wording

| Change | Before | After |
|---|---|---|
| "a hard hat" to "a yellow construction helmet" (right pith helmet) | 0.56 | 0.64 (worse) |
| same change (left pith helmet) | 0.54 | 0.47 (slightly better, still wrong) |
| "a human head" to "a person's face" | no heads at 0.2 | no heads at 0.2 |

**Finding:** wording changes give small, unpredictable effects. A single image cannot show whether a prompt is better.
**Next:** compare prompts by mAP over the whole subset.

## Experiment 3: distractor prompts

Distractors are prompts for objects we do not want ("a sun hat", "a cap", "a red shirt").
If a patch matches a distractor best, our code discards it.

| Case | Class | Distractor | Best real-class score | Distractor score | Result |
|---|---|---|---|---|---|
| Vest on red polo shirt | safety-vest | "a red shirt" | 0.16 | higher | Removed |
| Vest on khaki shirt | safety-vest | "a red shirt" | 0.12 | 0.08 | Not removed. Distractor does not describe a khaki shirt |
| Right pith helmet | helmet | "a sun hat", "a cap" | 0.56 | 0.22 / 0.23 | Not removed |
| Left pith helmet | helmet | "a sun hat", "a cap" | 0.54 | 0.34 / 0.34 | Not removed |

**Finding:** distractors fix weak, uncertain mistakes but not confident ones.
When OWLv2 is sure (a margin of 0.20 to 0.33), no prompt can override it.
Correct boxes score near 0 for every other prompt, so the model is only confused on genuinely ambiguous objects.

## Failure-case table

| # | Case | Class | Cause | Fix tried | Status |
|---|---|---|---|---|---|
| 1 | Pith helmets detected as hard hats (0.54 to 0.56) | helmet | Shape resembles a helmet. SH17 labels these as "head" (label ambiguity) | Prompt wording, distractors | Open: needs human correction and fine-tuning |
| 2 | Bright shirts detected as vests (0.12 to 0.16) | safety-vest | Colour bias: "safety vest" linked to bright workwear | Distractor "a red shirt" | Partly fixed (red shirt removed, khaki remains) |
| 3 | Heads missed at threshold 0.2 (score about 0.12) | head | Weak prompt, low scores for this class | Prompt "a person's face" | Open: per-class threshold |
| 4 | Nested duplicate glove boxes | gloves | NMS at IoU 0.5 cannot merge a small box lying inside a large one | none yet | Open: try lower NMS IoU or containment check |
| 5 | Bare hand detected as gloves (0.15) | gloves | Hands with tools resemble gloved hands | none yet | Open |

## Conclusions so far

1. OWLv2 finds people reliably zero-shot (5 of 5 on the test image).
2. Its confidence is not comparable across classes, so per-class thresholds are needed.
3. Its errors on ambiguous PPE are confident errors that prompt engineering cannot fix.
   This motivates two features: human correction in the app, and fine-tuning on corrected labels.
## Zero-shot evaluation on 500 SH17 images (step 7)

Run: `python evaluation/predict_owlv2.py`, then `python evaluation/evaluate.py`.
Full table: `results/owlv2_zero_shot/metrics.md`. Curves: `results/owlv2_zero_shot/pr_curves.png`.
Metrics are our own code (`evaluation/metrics.py`), checked against pycocotools in `tests/test_metrics.py`.

Overall: mAP@0.5 = 0.599, mAP@[.5:.95] = 0.375, mean IoU of correct boxes = 0.81.
Speed on a GTX 1650: 1.05 s per image, 29 s to load the model.

| Class | GT boxes | AP@0.5 | Precision @ 0.2 | Recall @ 0.2 | Best-F1 threshold |
|---|---:|---:|---:|---:|---:|
| person | 937 | 0.789 | 0.86 | 0.49 | 0.14 |
| head | 841 | 0.369 | 0.70 | 0.06 | 0.06 |
| helmet | 154 | 0.693 | 0.55 | 0.89 | 0.30 |
| safety-vest | 97 | 0.689 | 0.48 | 0.86 | 0.36 |
| gloves | 261 | 0.692 | 0.79 | 0.64 | 0.20 |
| glasses | 135 | 0.360 | 0.34 | 0.42 | 0.18 |

What the numbers show:

1. **One threshold cannot fit all classes** (confirms conclusion 2 above on 500 images).
   At 0.2 the app finds only 6% of heads, while helmets and vests come with about one
   false box per correct one. The best thresholds range from 0.06 (head) to 0.36 (vest).
2. **Small objects are missed.** Head recall by head width relative to image width:
   under 2%: 0.15, 2-5%: 0.45, 5-10%: 0.58, over 10%: 0.72. OWLv2 sees the image at
   960 x 960 in 16 px patches, so a head 2% wide is about one patch.
3. **Helmets do not "steal" heads.** Head recall is 0.54 for heads under a helmet and
   0.56 for bare heads, so the one-label-per-patch decoding is not the cause of case 3.
4. **Confident look-alike errors remain** (case 1 again, now on new images): a cap and a
   head wrap were the two highest-scoring helmet errors (0.67, 0.62), see
   `results/owlv2_zero_shot/failure_cap_as_helmet.jpg` (red = prediction, green = SH17 labels).
5. **Box placement is good when the class is right:** mean IoU 0.81 for correct boxes,
   and AP drops from 0.60 to 0.41 between IoU 0.5 and 0.75.

| # | Case | Class | Cause | Fix | Status |
|---|---|---|---|---|---|
| 6 | Small, distant heads missed | head | Below the model's patch resolution | Tiling the image, or fine-tuning | Open |
| 7 | Cap and head wrap detected as hard hats (0.67, 0.62) | helmet | Shape and position look like a helmet | Distractor "a cap" was not enough | Open: fine-tuning |
| 8 | Glasses: precision 0.34 | glasses | Small, often confused with eyes and face | none yet | Open: fine-tuning |

## Example boxes instead of text (step 3 experiment)

Idea: let a label be defined by a box the user marks ("find more like this"), for
domains where text fails. Method from the OWL-ViT paper: embed the whole image, take
the patch whose predicted box best overlaps the marked box, and use that patch's
embedding as a query, exactly like a text prompt (`Owlv2Detector.embed_box`,
`detect(..., examples=...)`). Scripts: `evaluation/experiments/`, numbers: `results/example_queries/`.

AP@0.5 on SH17, finding the class in 100 OTHER images:

| Class | Text prompt | 1 example | Mean of 3 examples | Text + 3 examples |
|---|---:|---:|---:|---:|
| person | **0.85** | 0.43 | 0.53 | 0.53 |
| head | **0.46** | 0.21 | 0.15 | 0.15 |
| helmet | **0.67** | 0.24 | 0.39 | 0.39 |
| safety-vest | **0.74** | 0.49 | 0.57 | 0.57 |
| gloves | **0.63** | 0.10 | 0.04 | 0.04 |
| glasses | 0.36 | **0.38** | 0.20 | 0.20 |

AP@0.5 finding the OTHER instances in the SAME image (largest box = example):

| Class | Text prompt | Example, model score | Example, cosine similarity |
|---|---:|---:|---:|
| person | **0.76** | 0.13 | 0.19 |
| head | **0.30** | 0.07 | 0.10 |
| helmet | **0.62** | 0.16 | 0.22 |
| safety-vest | **0.77** | 0.13 | 0.12 |
| gloves | **0.65** | 0.17 | 0.36 |
| glasses | **0.69** | 0.12 | 0.40 |

What it shows:

1. For objects that are easy to name, the text prompt wins by far, in other images and
   even inside the same image.
2. Example scores are not calibrated like text scores: patches near the example score
   about 0.99. Mixing them with text queries ("text + examples") therefore gives the
   result of the examples alone and throws away the better text result.
3. The strongest wrong matches are fragments of the example object itself (the torso
   of the same person, a corner of the same vest). Cosine similarity of correct matches
   has a median of 0.82, but 1% of wrong patches score above 0.85, so no threshold
   separates them.

Decision: no "find similar" button in the app; it would make labelling worse. The
detector keeps the capability so the step 4 evaluation can re-test it on domains
with many near-identical objects (cells, shop shelves), where it may behave differently.

## Thresholds learned from the user's own reviews (step 3)

`backend/app/calibrate.py` treats the boxes a user saved on finished images as the
truth, matches the model's suggestions on those images to them (same rules as our
mAP code) and suggests, per label, the threshold with the best F1. The label manager
shows it with a "Use" button. Nothing in it is specific to a dataset.

Check (`evaluation/experiments/calibration_check.py`): 60 SH17 images auto-labelled
with every label at the default 0.2, then "reviewed" by saving SH17's true boxes.

| Label | Boxes reviewed | Learned | Best on 500-image evaluation | Precision / recall at 0.2 -> learned |
|---|---:|---:|---:|---|
| person | 76 | 0.11 | 0.14 | 0.92 / 0.46 -> 0.76 / 0.92 |
| head | 55 | 0.06 | 0.06 | 0.79 / 0.20 -> 0.55 / 0.78 |
| gloves | 23 | 0.25 | 0.20 | 0.69 / 0.87 -> 0.83 / 0.83 |
| glasses | 9 | 0.34 | 0.18 | 0.32 / 0.67 -> 0.67 / 0.44 |
| helmet | 6 | not enough history | 0.30 | |
| safety-vest | 0 | not enough history | 0.36 | |

After 60 images the learned values are close to those of the full evaluation for
the frequent labels, and the app refuses to guess for rare ones (fewer than 8 boxes).
The glasses value rests on 9 boxes and is still noisy.

## Does the AI assistance generalise? Three image domains (step 4)

Same code and settings as the app, no tuning: every label scores every patch,
cut-off 0.01, at most 100 boxes per label and image. Run: `python evaluation/cross_domain.py`.
Full tables: `results/cross_domain/summary.md`.

| Domain | Prompts | mAP@0.5 | mAP@[.5:.95] |
|---|---|---:|---:|
| Construction sites (SH17, 500 images, 6 labels) | plain names | **0.736** | 0.445 |
| Construction sites (SH17) | plain names + ignore list | 0.727 | 0.440 |
| Construction sites (SH17) | hand-tuned wording + ignore list | 0.607 | 0.375 |
| Street and everyday scenes (COCO val2017, 300 images, 80 labels) | plain names | **0.659** | 0.464 |
| Blood smear microscopy (BCCD test, 72 images, 3 labels) | plain names ("RBC") | 0.099 | 0.041 |
| Blood smear microscopy (BCCD) | plain words ("a red blood cell") | **0.220** | 0.106 |

### 1. On natural photos, plain label names work best

On SH17 the label names alone ("head", "glasses") beat the wording chosen by hand
in step 5b ("a human head", "safety glasses") by 0.13 mAP. The ablation shows the
ignore list costs only 0.009; the wording is what hurt: head 0.60 -> 0.40, glasses
0.77 -> 0.35, helmet ("a hard hat") 0.79 -> 0.70. The wording was chosen by looking
at single images and did not generalise. This corrects conclusion 3 of the first
experiments above, and supports the app's design: plain names by default, and
thresholds learned from many reviewed images instead of tuned by hand.
`templates/ppe.json` now uses plain names; the old set is kept in
`evaluation/experiments/labelsets/ppe_hand_tuned.json`.

### 2. Microscopy is where zero-shot breaks

| BCCD label | plain name | plain words | Best threshold (plain words) |
|---|---:|---:|---:|
| RBC (805 boxes) | 0.287 | **0.450** | 0.01 |
| WBC (71) | 0.010 | **0.208** | 0.18 |
| Platelets (69) | 0.001 | 0.001 | - |

- Abbreviations mean nothing to the model; a label called "WBC" finds 3% of white cells.
  Telling it what the label is in plain words more than doubles mAP. The label
  manager's prompt field exists for exactly this.
- Red cells are found, but with scores around 0.01 to 0.05. With the old cut-off of
  0.05 the app never even saw them, so the app now asks the model down to 0.01 and
  lets per-label (and learned) thresholds decide what to show.
- Platelets are not found at all: tiny purple dots that look like nothing in web photos.
- So zero-shot alone is not enough for this domain. This is where the app's other
  parts must carry the work: human review, learned thresholds, and fine-tuning on
  the reviewed boxes (step 5).

### 3. Labels that look alike: let every label score every patch

The first decoder gave each image patch only its best-matching label. On BCCD,
"a white blood cell" beat "a red blood cell" by a small margin on almost every red
cell, so red cells disappeared completely (AP 0.000), although "a red blood cell"
asked alone reaches 0.48. Letting every label score every patch on its own (ignore
prompts still apply) was tested on all three domains at cut-off 0.05:

| Domain | One label per patch | Every label scores every patch |
|---|---:|---:|
| SH17 | 0.599 | 0.598 |
| COCO | 0.651 | 0.657 |
| BCCD | 0.067 | 0.122 (RBC 0.000 -> 0.164) |

Never worse, much better when labels look alike, and it also fits real overlaps
(a helmet on a head). It is now the app's default (`decode(..., exclusive=False)`).

### 4. Example boxes, re-tested on near-identical objects

Step 3 left one open question: maybe one example box works where objects are
repeated and identical, like cells. Per label alone, same image
(`evaluation/experiments/text_vs_example.py`, `results/text_vs_example/bccd.json`):

| BCCD label | text ("a red blood cell") | 1 example, model score | 1 example, cosine |
|---|---:|---:|---:|
| RBC (736 targets on 69 images) | **0.477** | 0.225 | 0.378 |
| WBC (3 targets) | 0.305 | 0.161 | 0.644 |
| Platelets (30 targets) | 0.005 | 0.063 | 0.033 |

Even for near-identical red cells the plain-word prompt wins. The WBC cosine value
rests on only 3 targets. The decision from step 3 stands: no "find similar" button.

## Fine-tuning closes the gap where zero-shot failed (step 5)

RT-DETR-R18 (`PekingU/rtdetr_r18vd`, pretrained on COCO + Objects365) fine-tuned with
our own loop (`training/train.py`) on Kaggle (Tesla T4): BCCD train split (205 images),
best epoch chosen on the val split (87), scored on the same 72 test images as the
zero-shot runs. Early stopping ended training at epoch 49 of 80 (best: epoch 29), 10 minutes.
Training curve: `runs/bccd_r18/history.png` (not in git); metrics: `results/finetuned/bccd_r18/`.

| BCCD test (72 images) | Zero-shot OWLv2, plain words | Fine-tuned RT-DETR-R18 |
|---|---:|---:|
| mAP@0.5 | 0.220 | **0.924** |
| mAP@[.5:.95] | 0.106 | **0.648** |
| RBC AP@0.5 | 0.450 | **0.874** |
| WBC AP@0.5 | 0.208 | **0.986** |
| Platelets AP@0.5 | 0.001 | **0.912** |
| Seconds per image | 0.86 (GTX 1650) | 0.057 (Tesla T4) |

- 205 labelled images turn a domain the general model cannot see (platelets 0.001)
  into one it handles well (0.912). This is the argument for review plus fine-tuning:
  zero-shot gives a start where it works, labelled boxes fix where it does not.
- Test mAP@0.5 (0.924) is slightly above validation (0.911): no overfitting to the
  images used for choosing the epoch.
- The fine-tuned model is far more confident: best-F1 thresholds are 0.50-0.61
  against 0.01-0.18 for OWLv2 on the same images. Each model needs its own thresholds.
- The speed numbers come from different GPUs and are not a fair comparison yet.

### Second Kaggle run: reproducibility and SH17

**BCCD, trained again from scratch** (`results/finetuned/bccd_r18_run2`): test mAP@0.5
0.927 against 0.924 in the first run (best epoch 32 vs 29). Two independent trainings
differ by 0.003, so the pipeline is reproducible.

**SH17**: RT-DETR-R18 fine-tuned on 3000 images of SH17's train split (15% of them
held back for choosing the epoch), 30 epochs, 68 minutes on a T4. Scored on the same
500 val images as zero-shot (`results/finetuned/sh17_r18`, `results/cross_domain`).

| SH17 test (500 images) | Zero-shot OWLv2, plain names | Fine-tuned RT-DETR-R18 |
|---|---:|---:|
| person (937 boxes) | 0.795 | **0.873** |
| head (841) | 0.620 | **0.870** |
| helmet (154) | **0.830** | 0.758 |
| safety-vest (97) | **0.698** | 0.564 |
| gloves (261) | **0.706** | 0.448 |
| glasses (135) | **0.770** | 0.562 |
| mAP@0.5 | **0.736** | 0.679 |
| mAP@[.5:.95] | 0.445 | **0.469** |

- On natural photos, where zero-shot is already strong, 3000 training images help only
  the frequent labels (person, head: +0.08, +0.25) and hurt the rare and small ones
  (gloves -0.26, glasses -0.21, vest -0.13). Fine-tuning pays off most where the
  general model fails (BCCD: 0.220 -> 0.924); where it already works, it needs more
  examples of the rare labels than this subset had.
- Not undertrained: validation mAP@[.5:.95] rose only 0.004 over the last 9 epochs.
  More images of the rare labels, not more epochs, is the next lever.
- Boxes are tighter after fine-tuning (mAP@[.5:.95] 0.469 vs 0.445) even where AP@0.5 drops.
- Consequence for the app: the best model can differ per label (RT-DETR for person and
  head, OWLv2 for gloves and glasses). The app chooses one model per project today;
  combining them per label is future work.
- This model has no thresholds.json (trained before it existed); measuring it on the
  test images would leak them into the app, so it starts at the default 0.5, close to
  its best-F1 values (0.48 to 0.56), and the learned thresholds tune it from reviews.

## Effort study: manual vs AI-assisted labelling

Protocol: `docs/effort_study.md`. Tools: `scripts/effort_study.py`. Results: `results/effort_study/`.
One annotator, 40 SH17 validation images not used for any tuning, split into two sets with
the same mix of easy and busy images (71 and 72 true boxes). Set A labelled by hand, set B
with auto-label (OWLv2, plain-name label set) followed by review. Time = gaps between logged
actions on an image, each capped at 60 s.

| | Manual (A) | AI-assisted (B) |
|---|---:|---:|
| Seconds per image, mean | 54.3 | **22.9** |
| Seconds per image, median | 41.9 | 12.6 |
| Seconds per true box | 15.3 | **6.4** |
| Actions per image | 7.5 | **2.1** |
| Final boxes that came from the AI | 0% | 79.5% |
| Precision / recall vs SH17 labels | 0.69 / 0.80 | 0.81 / 0.88 |
| F1 vs SH17 labels | 0.74 | **0.84** |
| Mean IoU of correct boxes | 0.806 | 0.829 |

- **AI-assisted labelling took 42% of the manual time** (95% bootstrap interval 22% to 74%),
  with 72% fewer actions per image, and quality went up rather than down (F1 0.84 vs 0.74).
- **Order effect checked:** the protocol asked for alternating blocks, but set A was labelled
  completely before set B. The practice effect within set A was nil (54.5 s per image for
  images 01-10, 54.0 s for 11-20), and against only the practised second half of A the
  saving is the same (42%, interval 21% to 83%). Within set B the time fell from 28.2 to
  17.5 s per image: learning the review workflow.
- The manual set has lower precision partly because the annotator drew more boxes (83)
  than SH17 has (71); some of those may be objects SH17 itself left out, so the quality
  numbers measure agreement with SH17 rather than absolute correctness.
- 60 suggestions were accepted and 2 edited; most of the 1772 "rejected" ones were never
  shown (below the label's threshold; the app stores everything above 0.01).
- 4 events in set B were logged in Manual mode: image openings only, while switching
  project before switching mode. No edits; the times are unaffected.
- Limits: one annotator, 20 images per set, one domain. The interval is wide because of
  that; the direction is clear.
- The one slow image in set B (B01, 132.7 s, the outlier in `time_per_image.png`) carries
  the one-time cost of the workflow: waiting for the auto-label run (about 35 s) and
  getting started; it needed no edits. It stays in the result, since that wait is real;
  without it set B averages 17.1 s per image, so 22.9 s is the conservative figure.
