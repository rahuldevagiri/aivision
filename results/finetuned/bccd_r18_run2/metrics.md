# RT-DETR-R18 fine-tuned on BCCD (72 test images)

mAP@0.5 **0.927**, mAP@0.75 0.763, mAP@[.5:.95] 0.656, mean IoU of correct boxes 0.845

| Class | GT boxes | AP@0.5 | AP@[.5:.95] | Mean IoU | P @ 0.2 | R @ 0.2 | Best-F1 threshold | P | R | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RBC | 805 | 0.876 | 0.637 | 0.852 | 0.399 | 0.989 | 0.56 | 0.750 | 0.846 | 0.795 |
| WBC | 71 | 0.989 | 0.815 | 0.895 | 0.922 | 1.000 | 0.67 | 0.947 | 1.000 | 0.973 |
| Platelets | 69 | 0.917 | 0.517 | 0.788 | 0.415 | 0.986 | 0.62 | 0.838 | 0.899 | 0.867 |

P/R @ 0.2: precision and recall with the app's default score threshold. Best-F1 threshold: the score threshold with the best balance of precision and recall for that class.
