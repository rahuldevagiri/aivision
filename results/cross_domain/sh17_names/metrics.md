# sh17_names

mAP@0.5 **0.736**, mAP@0.75 0.464, mAP@[.5:.95] 0.445, mean IoU of correct boxes 0.800

| Class | GT boxes | AP@0.5 | AP@[.5:.95] | Mean IoU | P @ 0.2 | R @ 0.2 | Best-F1 threshold | P | R | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| person | 937 | 0.795 | 0.523 | 0.841 | 0.819 | 0.732 | 0.16 | 0.773 | 0.826 | 0.799 |
| head | 841 | 0.620 | 0.286 | 0.733 | 0.851 | 0.284 | 0.13 | 0.616 | 0.622 | 0.619 |
| helmet | 154 | 0.830 | 0.553 | 0.843 | 0.696 | 0.864 | 0.29 | 0.808 | 0.818 | 0.813 |
| safety-vest | 97 | 0.698 | 0.455 | 0.810 | 0.293 | 0.897 | 0.51 | 0.759 | 0.649 | 0.700 |
| gloves | 261 | 0.706 | 0.419 | 0.786 | 0.745 | 0.659 | 0.22 | 0.788 | 0.640 | 0.706 |
| glasses | 135 | 0.770 | 0.432 | 0.791 | 0.656 | 0.793 | 0.38 | 0.907 | 0.726 | 0.807 |

P/R @ 0.2: precision and recall with the app's default score threshold. Best-F1 threshold: the score threshold with the best balance of precision and recall for that class.
