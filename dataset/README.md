# Annotated dataset (exported from AnnotateAI)

Two sets of 20 construction-site photos, labelled in this app during the effort study
(`docs/effort_study.md`) and exported with its **Export → COCO** button. Each zip holds
the images and their labels, ready for any COCO-based training tool.

| File | Images | Boxes | How it was labelled |
|---|---:|---:|---|
| `Effort_study_A_manual_coco.zip` | 20 | 83 | By hand, in Manual mode (no AI) |
| `Effort_study_B_AI-assisted_coco.zip` | 20 | 78 | Auto-label with OWLv2, then every box reviewed by a person |

Labels: person, head, helmet, safety-vest, gloves, glasses.

Inside each zip:
- `images/`: the 20 photos
- `annotations.json`: COCO format: boxes as `[x, y, width, height]` in pixels, label ids from 1
- `README.txt`: image count and boxes per label

Every box was checked by a person. Compared with the SH17 dataset's own labels for the same
images, set A reaches F1 0.74 and set B F1 0.84 (same label and IoU of at least 0.5;
`results/effort_study/summary.md`). The differences are partly objects SH17 itself did not label.

## Source and licence

The photos come from the SH17 dataset:

> Ahmad, H. M., & Rahimi, A. (2024). SH17: A dataset for human safety and personal
> protective equipment detection in manufacturing industry. *Journal of Safety Science
> and Resilience*. https://doi.org/10.1016/j.jnlssr.2024.09.002

SH17 is licensed **CC BY-NC-SA 4.0** (https://creativecommons.org/licenses/by-nc-sa/4.0/),
and so is this derived dataset: you may share and adapt it with attribution, for
non-commercial purposes only, and under the same licence. The original photos are from Pexels.
