# SAM outline quality (box IoU against labelled boxes)

Prompt **box**: the labelled box (as the app's Outline, O). Prompt **click**: one click at the box centre (as Smart select). Score: IoU between the box around SAM's outline (after our mask-to-polygon code) and the labelled box. `>=0.5` / `>=0.75`: share of objects reaching it.

| Dataset | Objects | Box prompt: mean IoU | >=0.5 | >=0.75 | Click: mean IoU | >=0.5 | >=0.75 | Points per outline |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| COCO (everyday photos) | 2335 | 0.851 | 98% | 84% | 0.540 | 55% | 34% | 30.7 |
| SH17 (workplace PPE) | 687 | 0.808 | 96% | 72% | 0.453 | 45% | 23% | 52.1 |
| BCCD (blood cells, microscope) | 945 | 0.705 | 95% | 36% | 0.535 | 64% | 16% | 19.4 |

## SAM's raw mask vs the app's outline (mean IoU)

Raw mask: every pixel SAM returned. Largest piece: the first version of the app kept only the biggest connected piece. App now: a box prompt keeps every piece of at least 5 % of the largest (joined into one outline), a click keeps the piece under the click (app/geometry.py).

| Dataset | Box: raw mask | Box: largest piece (before) | Box: all pieces (app now) | Click: raw mask | Click: largest piece (before) | Click: clicked piece (app now) |
|---|---:|---:|---:|---:|---:|---:|
| COCO (everyday photos) | 0.865 | 0.803 | 0.851 | 0.547 | 0.539 | 0.540 |
| SH17 (workplace PPE) | 0.826 | 0.766 | 0.808 | 0.459 | 0.450 | 0.453 |
| BCCD (blood cells, microscope) | 0.708 | 0.704 | 0.705 | 0.531 | 0.535 | 0.535 |

## By object size (COCO size classes, by box area)

| Dataset | Size | Objects | Box mean IoU | Click mean IoU | Click >=0.5 |
|---|---|---:|---:|---:|---:|
| COCO (everyday photos) | small | 751 | 0.812 | 0.590 | 66% |
| COCO (everyday photos) | medium | 839 | 0.858 | 0.574 | 57% |
| COCO (everyday photos) | large | 745 | 0.883 | 0.452 | 41% |
| SH17 (workplace PPE) | small | 129 | 0.733 | 0.235 | 22% |
| SH17 (workplace PPE) | medium | 191 | 0.810 | 0.569 | 64% |
| SH17 (workplace PPE) | large | 367 | 0.832 | 0.470 | 43% |
| BCCD (blood cells, microscope) | small | 5 | 0.497 | 0.434 | 20% |
| BCCD (blood cells, microscope) | medium | 277 | 0.676 | 0.493 | 50% |
| BCCD (blood cells, microscope) | large | 663 | 0.719 | 0.554 | 71% |

## By label (labels with at least 10 objects)

| Dataset | Label | Objects | Box mean IoU | Click mean IoU | Click >=0.5 |
|---|---|---:|---:|---:|---:|
| COCO (everyday photos) | elephant | 13 | 0.881 | 0.791 | 85% |
| COCO (everyday photos) | apple | 20 | 0.877 | 0.780 | 90% |
| COCO (everyday photos) | cell phone | 12 | 0.887 | 0.772 | 92% |
| COCO (everyday photos) | sports ball | 21 | 0.855 | 0.770 | 90% |
| COCO (everyday photos) | mouse | 12 | 0.849 | 0.759 | 92% |
| COCO (everyday photos) | pizza | 15 | 0.919 | 0.750 | 80% |
| COCO (everyday photos) | baseball glove | 12 | 0.834 | 0.734 | 92% |
| COCO (everyday photos) | donut | 26 | 0.878 | 0.726 | 77% |
| COCO (everyday photos) | cat | 12 | 0.838 | 0.717 | 83% |
| COCO (everyday photos) | cow | 23 | 0.845 | 0.703 | 78% |
| COCO (everyday photos) | clock | 15 | 0.881 | 0.700 | 73% |
| COCO (everyday photos) | suitcase | 26 | 0.855 | 0.694 | 88% |
| COCO (everyday photos) | sheep | 11 | 0.809 | 0.683 | 91% |
| COCO (everyday photos) | giraffe | 13 | 0.881 | 0.681 | 85% |
| COCO (everyday photos) | orange | 14 | 0.885 | 0.681 | 79% |
| COCO (everyday photos) | cup | 54 | 0.882 | 0.664 | 67% |
| COCO (everyday photos) | zebra | 25 | 0.882 | 0.663 | 76% |
| COCO (everyday photos) | dog | 14 | 0.930 | 0.661 | 71% |
| COCO (everyday photos) | cake | 31 | 0.849 | 0.659 | 64% |
| COCO (everyday photos) | spoon | 16 | 0.896 | 0.658 | 56% |
| COCO (everyday photos) | backpack | 24 | 0.854 | 0.653 | 79% |
| COCO (everyday photos) | car | 134 | 0.857 | 0.651 | 72% |
| COCO (everyday photos) | bottle | 76 | 0.869 | 0.633 | 67% |
| COCO (everyday photos) | umbrella | 15 | 0.872 | 0.633 | 60% |
| COCO (everyday photos) | handbag | 31 | 0.826 | 0.632 | 71% |
| COCO (everyday photos) | carrot | 13 | 0.845 | 0.620 | 62% |
| COCO (everyday photos) | remote | 15 | 0.873 | 0.611 | 60% |
| COCO (everyday photos) | bird | 36 | 0.816 | 0.598 | 58% |
| COCO (everyday photos) | tennis racket | 14 | 0.866 | 0.583 | 71% |
| COCO (everyday photos) | banana | 51 | 0.861 | 0.578 | 55% |
| COCO (everyday photos) | bowl | 43 | 0.896 | 0.570 | 56% |
| COCO (everyday photos) | refrigerator | 12 | 0.867 | 0.564 | 67% |
| COCO (everyday photos) | horse | 37 | 0.849 | 0.562 | 60% |
| COCO (everyday photos) | surfboard | 16 | 0.790 | 0.549 | 50% |
| COCO (everyday photos) | potted plant | 17 | 0.799 | 0.547 | 53% |
| COCO (everyday photos) | wine glass | 26 | 0.814 | 0.545 | 54% |
| COCO (everyday photos) | traffic light | 45 | 0.845 | 0.543 | 56% |
| COCO (everyday photos) | chair | 150 | 0.854 | 0.519 | 53% |
| COCO (everyday photos) | keyboard | 11 | 0.793 | 0.490 | 55% |
| COCO (everyday photos) | vase | 13 | 0.835 | 0.485 | 46% |
| COCO (everyday photos) | book | 83 | 0.824 | 0.480 | 45% |
| COCO (everyday photos) | person | 623 | 0.842 | 0.476 | 44% |
| COCO (everyday photos) | truck | 40 | 0.872 | 0.466 | 50% |
| COCO (everyday photos) | boat | 16 | 0.772 | 0.461 | 56% |
| COCO (everyday photos) | knife | 23 | 0.822 | 0.448 | 48% |
| COCO (everyday photos) | tv | 15 | 0.928 | 0.445 | 53% |
| COCO (everyday photos) | sink | 14 | 0.899 | 0.411 | 36% |
| COCO (everyday photos) | tie | 22 | 0.785 | 0.411 | 41% |
| COCO (everyday photos) | bicycle | 18 | 0.833 | 0.388 | 33% |
| COCO (everyday photos) | bus | 23 | 0.929 | 0.386 | 30% |
| COCO (everyday photos) | motorcycle | 37 | 0.794 | 0.364 | 40% |
| COCO (everyday photos) | dining table | 43 | 0.843 | 0.361 | 35% |
| COCO (everyday photos) | oven | 10 | 0.842 | 0.338 | 30% |
| COCO (everyday photos) | bench | 27 | 0.859 | 0.312 | 22% |
| COCO (everyday photos) | couch | 22 | 0.926 | 0.295 | 23% |
| COCO (everyday photos) | train | 11 | 0.871 | 0.264 | 27% |
| COCO (everyday photos) | laptop | 10 | 0.915 | 0.238 | 0% |
| COCO (everyday photos) | skis | 12 | 0.811 | 0.135 | 0% |
| SH17 (workplace PPE) | helmet | 61 | 0.853 | 0.698 | 79% |
| SH17 (workplace PPE) | gloves | 72 | 0.809 | 0.536 | 57% |
| SH17 (workplace PPE) | safety-vest | 50 | 0.801 | 0.481 | 42% |
| SH17 (workplace PPE) | person | 268 | 0.862 | 0.444 | 38% |
| SH17 (workplace PPE) | glasses | 13 | 0.781 | 0.416 | 38% |
| SH17 (workplace PPE) | head | 223 | 0.732 | 0.368 | 41% |
| BCCD (blood cells, microscope) | WBC | 71 | 0.723 | 0.556 | 66% |
| BCCD (blood cells, microscope) | RBC | 805 | 0.722 | 0.543 | 68% |
| BCCD (blood cells, microscope) | Platelets | 69 | 0.485 | 0.417 | 22% |

## Speed (cuda)

- First prompt on an image (includes the image encoder): median 0.82 s
- Every further prompt on the same image: median 40 ms
