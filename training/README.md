# Fine-tuning

Train a detector on reviewed boxes: the "human in the loop" closes here. The model
learns from boxes people approved, fixed or drew in the app, then helps with the
next images better than the zero-shot model could.

| File | What it does |
|---|---|
| `data.py` | Reads a COCO folder (`annotations.json` + `images/`), our own augmentation |
| `train.py` | Our own training loop: warm-up + cosine learning rate, mixed precision, gradient clipping, validation mAP every epoch, early stopping |
| `predict.py` | Runs a trained model on a COCO folder, our own decoding, writes `predictions.json` |
| `kaggle_finetune.ipynb` | The notebook for Kaggle's free GPU: BCCD and SH17, start to finish |

Model: RT-DETR-R18 (`PekingU/rtdetr_r18vd` on Hugging Face, Apache 2.0, 81 MB),
pretrained on COCO 2017 (80 everyday classes). Its label layer is replaced to fit the project's
labels. The network and its matching loss come from Hugging Face Transformers;
everything around them is ours.

## Train on your own labels from the app

1. In the app: choose **COCO**, click **Export**, unzip the file, e.g. to `data/exports/my_project/`.
2. Train (20% of the images are held back to pick the best epoch):
   ```
   python training/train.py --train data/exports/my_project --out runs/my_project
   ```
3. Score it on images it has not seen, with the same mAP code as the zero-shot runs:
   ```
   python training/predict.py --model runs/my_project/best --dataset <test folder> --out results/finetuned/my_project
   python evaluation/evaluate.py --gt <test folder>/annotations.json --pred results/finetuned/my_project/predictions.json
   ```

On a GTX 1650 (4 GB) use `--batch 4`; for anything larger than a few hundred images,
use Kaggle (`kaggle_finetune.ipynb`, instructions in its first cells).

## Use a trained model in the app

1. Copy the model folder into the app's models folder, under a name of your choice:
   ```
   runs/bccd_r18/best   ->   data/models/bccd_r18
   ```
2. Restart the server. In the app, **AI suggestions → Model** now lists it next to OWLv2.
   Choosing it is per project; the model answers for project labels with the same name
   as its own (upper/lower case ignored) and the page names any label it does not know.
3. Each label keeps one threshold per model. A trained model starts with its own best
   thresholds (`thresholds.json`, measured on the validation images); the label
   manager's **Learned** column then tunes them from your reviews of that model.

If a model has no `thresholds.json` (trained before it existed), measure it:
```
python training/thresholds.py --model data/models/bccd_r18 --dataset data/datasets/bccd_val
```

On GTX 16xx cards 16-bit maths gives wrong results (mAP 0.000 instead of 0.924 with
the same model), so `train.py` switches it off there by itself.

## What `train.py` writes

- `best/`: the model with the best validation mAP@[.5:.95], with `classes.json` and `thresholds.json`
- `history.json` and `history.png`: training loss and validation mAP per epoch

## Checked without a GPU or a download

`tests/test_training.py` builds a tiny RT-DETR with random weights and runs the real
`train.py` and `predict.py` on it: data, augmentation, loss, backward pass, validation,
saving and loading. It cannot show that the model learns well; the Kaggle runs do that.
