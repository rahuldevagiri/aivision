# Effort study: manual vs AI-assisted labelling

| | Set A: manual | Set B: AI-assisted |
|---|---:|---:|
| Images finished | 20/20 | 20/20 |
| Seconds per image (mean) | 54.3 | 22.9 |
| Seconds per image (median) | 41.9 | 12.6 |
| Seconds per true box | 15.29 | 6.35 |
| Actions per image (mean) | 7.5 | 2.1 |
| Share of final boxes from the AI | 0.0 | 0.795 |
| Precision vs SH17 labels | 0.687 | 0.808 |
| Recall vs SH17 labels | 0.803 | 0.875 |
| F1 vs SH17 labels | 0.74 | 0.84 |
| Mean IoU of correct boxes | 0.806 | 0.829 |

AI-assisted labelling took **42%** of the manual time per image (95% bootstrap interval 22% to 74%).

Practice effect (mean seconds per image, images 01-10 vs 11-20): set A 54.5 -> 54.0, set B 28.2 -> 17.5.

Against the already practised second half of set A only, AI-assisted labelling took **42%** of the manual time (95% interval 21% to 83%).

AI suggestions in set B by decision: {'accepted': 60, 'edited': 2, 'rejected': 1772}.
Active time: gaps between logged actions on an image, each capped at 60 s so pauses do not count. Quality: same label and IoU >= 0.5 with SH17's own boxes.

Warning: set B has 4 events logged in the wrong mode.
