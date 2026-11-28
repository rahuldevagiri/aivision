# sh17_tuned

mAP@0.5 **0.607**, mAP@0.75 0.404, mAP@[.5:.95] 0.375, mean IoU of correct boxes 0.803

| Class | GT boxes | AP@0.5 | AP@[.5:.95] | Mean IoU | P @ 0.2 | R @ 0.2 | Best-F1 threshold | P | R | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| person | 937 | 0.799 | 0.536 | 0.843 | 0.864 | 0.494 | 0.14 | 0.785 | 0.826 | 0.805 |
| head | 841 | 0.402 | 0.180 | 0.736 | 0.707 | 0.069 | 0.07 | 0.466 | 0.507 | 0.485 |
| helmet | 154 | 0.698 | 0.470 | 0.843 | 0.544 | 0.890 | 0.30 | 0.700 | 0.864 | 0.773 |
| safety-vest | 97 | 0.687 | 0.450 | 0.818 | 0.480 | 0.856 | 0.36 | 0.707 | 0.670 | 0.688 |
| gloves | 261 | 0.705 | 0.416 | 0.786 | 0.785 | 0.644 | 0.20 | 0.789 | 0.644 | 0.709 |
| glasses | 135 | 0.348 | 0.199 | 0.791 | 0.320 | 0.422 | 0.19 | 0.332 | 0.519 | 0.405 |

P/R @ 0.2: precision and recall with the app's default score threshold. Best-F1 threshold: the score threshold with the best balance of precision and recall for that class.
