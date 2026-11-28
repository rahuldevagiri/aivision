# OWLv2 zero-shot on three image domains

Same code and settings as the app: every label scores every patch, cut-off 0.01,
at most 100 boxes per label and image. Metrics: our own code (evaluation/metrics.py).

| Domain | Prompts | mAP@0.5 | mAP@[.5:.95] | Mean IoU of correct boxes | Seconds per image |
|---|---|---:|---:|---:|---:|
| Construction sites (SH17, 500 images) | names only | **0.736** | 0.445 | 0.800 | 1.03 |
| Construction sites (SH17, 500 images) | names + ignore list | **0.727** | 0.440 | 0.803 | 1.02 |
| Construction sites (SH17, 500 images) | hand-tuned wording + ignore list | **0.607** | 0.375 | 0.803 | 1.02 |
| Street and everyday scenes (COCO, 300 images, 80 classes) | names only | **0.659** | 0.464 | 0.824 | 0.96 |
| Blood smear microscopy (BCCD, 72 images) | names only | **0.099** | 0.041 | 0.649 | 0.86 |
| Blood smear microscopy (BCCD, 72 images) | plain words | **0.220** | 0.106 | 0.722 | 0.86 |

Per label (domains with few labels):

| Run | Label | GT boxes | AP@0.5 | Best-F1 threshold | Precision | Recall |
|---|---|---:|---:|---:|---:|---:|
| sh17_names | person | 937 | 0.795 | 0.16 | 0.77 | 0.83 |
| sh17_names | head | 841 | 0.620 | 0.13 | 0.62 | 0.62 |
| sh17_names | helmet | 154 | 0.830 | 0.29 | 0.81 | 0.82 |
| sh17_names | safety-vest | 97 | 0.698 | 0.51 | 0.76 | 0.65 |
| sh17_names | gloves | 261 | 0.706 | 0.22 | 0.79 | 0.64 |
| sh17_names | glasses | 135 | 0.770 | 0.38 | 0.91 | 0.73 |
| sh17_names_ignore | person | 937 | 0.791 | 0.16 | 0.77 | 0.82 |
| sh17_names_ignore | head | 841 | 0.605 | 0.11 | 0.57 | 0.68 |
| sh17_names_ignore | helmet | 154 | 0.787 | 0.31 | 0.82 | 0.81 |
| sh17_names_ignore | safety-vest | 97 | 0.700 | 0.51 | 0.76 | 0.65 |
| sh17_names_ignore | gloves | 261 | 0.707 | 0.22 | 0.79 | 0.64 |
| sh17_names_ignore | glasses | 135 | 0.770 | 0.38 | 0.91 | 0.73 |
| sh17_tuned | person | 937 | 0.799 | 0.14 | 0.78 | 0.83 |
| sh17_tuned | head | 841 | 0.402 | 0.07 | 0.47 | 0.51 |
| sh17_tuned | helmet | 154 | 0.698 | 0.30 | 0.70 | 0.86 |
| sh17_tuned | safety-vest | 97 | 0.687 | 0.36 | 0.71 | 0.67 |
| sh17_tuned | gloves | 261 | 0.705 | 0.20 | 0.79 | 0.64 |
| sh17_tuned | glasses | 135 | 0.348 | 0.19 | 0.33 | 0.52 |
| bccd_names | RBC | 805 | 0.287 | 0.01 | 0.36 | 0.65 |
| bccd_names | WBC | 71 | 0.010 | 0.01 | 0.33 | 0.03 |
| bccd_names | Platelets | 69 | 0.001 | 0.01 | 0.01 | 0.17 |
| bccd_plain | RBC | 805 | 0.450 | 0.01 | 0.48 | 0.71 |
| bccd_plain | WBC | 71 | 0.208 | 0.18 | 0.22 | 0.41 |
| bccd_plain | Platelets | 69 | 0.001 | 0.01 | 0.01 | 0.10 |
