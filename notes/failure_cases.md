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