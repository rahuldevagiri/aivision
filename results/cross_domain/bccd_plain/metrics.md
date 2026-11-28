# bccd_plain

mAP@0.5 **0.220**, mAP@0.75 0.086, mAP@[.5:.95] 0.106, mean IoU of correct boxes 0.722

| Class | GT boxes | AP@0.5 | AP@[.5:.95] | Mean IoU | P @ 0.2 | R @ 0.2 | Best-F1 threshold | P | R | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RBC | 805 | 0.450 | 0.205 | 0.747 | 0.500 | 0.001 | 0.01 | 0.482 | 0.712 | 0.575 |
| WBC | 71 | 0.208 | 0.113 | 0.790 | 0.202 | 0.268 | 0.18 | 0.225 | 0.408 | 0.290 |
| Platelets | 69 | 0.001 | 0.000 | 0.630 | 0.000 | 0.000 | 0.01 | 0.006 | 0.101 | 0.011 |

P/R @ 0.2: precision and recall with the app's default score threshold. Best-F1 threshold: the score threshold with the best balance of precision and recall for that class.
