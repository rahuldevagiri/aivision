# RT-DETR-R18 fine-tuned on BCCD (72 test images)

mAP@0.5 **0.924**, mAP@0.75 0.737, mAP@[.5:.95] 0.648, mean IoU of correct boxes 0.842

| Class | GT boxes | AP@0.5 | AP@[.5:.95] | Mean IoU | P @ 0.2 | R @ 0.2 | Best-F1 threshold | P | R | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RBC | 805 | 0.874 | 0.636 | 0.850 | 0.412 | 0.985 | 0.61 | 0.770 | 0.825 | 0.797 |
| WBC | 71 | 0.986 | 0.806 | 0.892 | 0.947 | 1.000 | 0.50 | 0.947 | 1.000 | 0.973 |
| Platelets | 69 | 0.912 | 0.503 | 0.785 | 0.453 | 0.986 | 0.59 | 0.884 | 0.884 | 0.884 |

P/R @ 0.2: precision and recall with the app's default score threshold. Best-F1 threshold: the score threshold with the best balance of precision and recall for that class.
