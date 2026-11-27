# OWLv2 zero-shot on SH17 (500 images)

mAP@0.5 **0.599**, mAP@0.75 0.406, mAP@[.5:.95] 0.375, mean IoU of correct boxes 0.812

| Class | GT boxes | AP@0.5 | AP@[.5:.95] | Mean IoU | P @ 0.2 | R @ 0.2 | Best-F1 threshold | P | R | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| person | 937 | 0.789 | 0.532 | 0.848 | 0.864 | 0.493 | 0.14 | 0.793 | 0.821 | 0.807 |
| head | 841 | 0.369 | 0.185 | 0.771 | 0.701 | 0.064 | 0.06 | 0.527 | 0.515 | 0.521 |
| helmet | 154 | 0.693 | 0.467 | 0.846 | 0.550 | 0.890 | 0.30 | 0.704 | 0.864 | 0.776 |
| safety-vest | 97 | 0.689 | 0.450 | 0.818 | 0.483 | 0.856 | 0.36 | 0.707 | 0.670 | 0.688 |
| gloves | 261 | 0.692 | 0.409 | 0.793 | 0.789 | 0.644 | 0.20 | 0.792 | 0.644 | 0.710 |
| glasses | 135 | 0.360 | 0.206 | 0.797 | 0.335 | 0.422 | 0.18 | 0.333 | 0.556 | 0.417 |

P/R @ 0.2: precision and recall with the app's default score threshold. Best-F1 threshold: the score threshold with the best balance of precision and recall for that class.
