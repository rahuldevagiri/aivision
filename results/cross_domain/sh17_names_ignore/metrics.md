# sh17_names_ignore

mAP@0.5 **0.727**, mAP@0.75 0.459, mAP@[.5:.95] 0.440, mean IoU of correct boxes 0.803

| Class | GT boxes | AP@0.5 | AP@[.5:.95] | Mean IoU | P @ 0.2 | R @ 0.2 | Best-F1 threshold | P | R | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| person | 937 | 0.791 | 0.522 | 0.843 | 0.818 | 0.731 | 0.16 | 0.773 | 0.825 | 0.798 |
| head | 841 | 0.605 | 0.286 | 0.739 | 0.858 | 0.279 | 0.11 | 0.565 | 0.685 | 0.619 |
| helmet | 154 | 0.787 | 0.525 | 0.845 | 0.701 | 0.838 | 0.31 | 0.816 | 0.805 | 0.810 |
| safety-vest | 97 | 0.700 | 0.455 | 0.810 | 0.302 | 0.897 | 0.51 | 0.759 | 0.649 | 0.700 |
| gloves | 261 | 0.707 | 0.419 | 0.786 | 0.745 | 0.659 | 0.22 | 0.788 | 0.640 | 0.706 |
| glasses | 135 | 0.770 | 0.432 | 0.793 | 0.656 | 0.793 | 0.38 | 0.907 | 0.726 | 0.807 |

P/R @ 0.2: precision and recall with the app's default score threshold. Best-F1 threshold: the score threshold with the best balance of precision and recall for that class.
