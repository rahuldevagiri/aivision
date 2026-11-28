# RT-DETR-R18 fine-tuned on SH17 (500 val images)

mAP@0.5 **0.679**, mAP@0.75 0.520, mAP@[.5:.95] 0.469, mean IoU of correct boxes 0.810

| Class | GT boxes | AP@0.5 | AP@[.5:.95] | Mean IoU | P @ 0.2 | R @ 0.2 | Best-F1 threshold | P | R | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| person | 937 | 0.873 | 0.697 | 0.873 | 0.522 | 0.896 | 0.56 | 0.900 | 0.844 | 0.871 |
| head | 841 | 0.870 | 0.626 | 0.843 | 0.601 | 0.882 | 0.56 | 0.913 | 0.819 | 0.863 |
| helmet | 154 | 0.758 | 0.541 | 0.839 | 0.387 | 0.831 | 0.48 | 0.770 | 0.740 | 0.755 |
| safety-vest | 97 | 0.564 | 0.359 | 0.795 | 0.252 | 0.784 | 0.56 | 0.684 | 0.536 | 0.601 |
| gloves | 261 | 0.448 | 0.289 | 0.776 | 0.199 | 0.617 | 0.49 | 0.584 | 0.441 | 0.502 |
| glasses | 135 | 0.562 | 0.298 | 0.736 | 0.205 | 0.667 | 0.51 | 0.758 | 0.533 | 0.626 |

P/R @ 0.2: precision and recall with the app's default score threshold. Best-F1 threshold: the score threshold with the best balance of precision and recall for that class.
