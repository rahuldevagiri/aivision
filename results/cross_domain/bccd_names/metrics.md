# bccd_names

mAP@0.5 **0.099**, mAP@0.75 0.027, mAP@[.5:.95] 0.041, mean IoU of correct boxes 0.649

| Class | GT boxes | AP@0.5 | AP@[.5:.95] | Mean IoU | P @ 0.2 | R @ 0.2 | Best-F1 threshold | P | R | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RBC | 805 | 0.287 | 0.122 | 0.740 | 0.000 | 0.000 | 0.01 | 0.359 | 0.646 | 0.462 |
| WBC | 71 | 0.010 | 0.002 | 0.595 | 0.000 | 0.000 | 0.01 | 0.333 | 0.028 | 0.052 |
| Platelets | 69 | 0.001 | 0.000 | 0.613 | 0.000 | 0.000 | 0.01 | 0.007 | 0.174 | 0.014 |

P/R @ 0.2: precision and recall with the app's default score threshold. Best-F1 threshold: the score threshold with the best balance of precision and recall for that class.
