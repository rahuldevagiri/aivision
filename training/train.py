"""Fine-tune RT-DETR on any COCO-format dataset, with our own training loop.

The pretrained RT-DETR (Hugging Face, Apache 2.0) brings what it learned on COCO 2017
(80 everyday classes). Its classification layer is replaced to fit the project's labels,
then the whole network is trained further on the reviewed boxes.

Ours: data loading and augmentation (data.py), this loop (learning-rate schedule,
mixed precision, gradient clipping, early stopping), decoding (predict.py) and the
validation mAP after every epoch (evaluation/metrics.py). From the library: the
network and its matching loss (Hungarian matching plus box and class losses).

Usage (from the project root):
    python training/train.py --train data/datasets/bccd_train --val data/datasets/bccd_val --out runs/bccd
    python training/train.py --train <export folder> --val-fraction 0.2 --out runs/my_project

Writes into --out:
    best/          the model with the best validation mAP@[.5:.95], plus classes.json
    history.json   loss, learning rate and validation mAP per epoch
    history.png    the same as a plot
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "evaluation"))
from data import CocoDetection, collate, seed_worker  # noqa: E402
from metrics import evaluate  # noqa: E402
from predict import predict_batch  # noqa: E402

DEFAULT_MODEL = "PekingU/rtdetr_r18vd"


def lr_factor(step: int, warmup: int, total: int) -> float:
    """Linear warm-up (the new classification layer starts random; big early steps
    would wreck the pretrained weights), then a cosine curve down to 1% of the peak."""
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(total - warmup, 1)
    return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))


def split(dataset: CocoDetection, fraction: float, seed: int) -> tuple[list[int], list[int]]:
    """Random train/validation split of one folder, for app exports without a separate val set."""
    indices = list(range(len(dataset)))
    random.Random(seed).shuffle(indices)
    n_val = max(1, round(len(indices) * fraction))
    return indices[n_val:], indices[:n_val]


def fp16_works(device: str) -> bool:
    """16-bit maths is fast on most GPUs, but GTX 16xx cards (like a GTX 1650) return
    wrong values with it: the same model scored mAP 0.000 in 16-bit and 0.924 in 32-bit."""
    return device == "cuda" and "GTX 16" not in torch.cuda.get_device_name(0)


@torch.no_grad()
def validate(model, loader, classes: list[str], device: str, amp: bool = False) -> dict:
    """Predict on the validation images and score them with our own mAP code.
    amp=True uses 16-bit maths (faster); only where fp16_works()."""
    model.eval()
    gts, preds = [], []
    for pixels, targets, infos in loader:
        sizes = [(info["width"], info["height"]) for info in infos]
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            found = predict_batch(model, pixels.to(device), sizes)
        for info, target, size, dets in zip(infos, targets, sizes, found):
            w, h = size
            for label, (cx, cy, bw, bh) in zip(target["class_labels"].tolist(), target["boxes"].tolist()):
                gts.append({"image_id": info["image_id"], "category_id": label,
                            "bbox": [(cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h]})
            preds += [{"image_id": info["image_id"], "category_id": label, "bbox": box, "score": score}
                      for label, score, box in dets]
    model.train()
    return evaluate(gts, preds, [{"id": i, "name": n} for i, n in enumerate(classes)])


def plot_history(history: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    epochs = [h["epoch"] for h in history]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    left.plot(epochs, [h["train_loss"] for h in history])
    left.set(title="Training loss", xlabel="Epoch")
    right.plot(epochs, [h["val_map50"] for h in history], label="mAP@0.5")
    right.plot(epochs, [h["val_map"] for h in history], label="mAP@[.5:.95]")
    right.set(title="Validation", xlabel="Epoch", ylim=(0, 1))
    right.legend()
    for ax in (left, right):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", type=Path, required=True, help="COCO folder: annotations.json + images/")
    parser.add_argument("--val", type=Path, default=None, help="separate validation folder")
    parser.add_argument("--val-fraction", type=float, default=0.2, help="used when --val is not given")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="pretrained RT-DETR on Hugging Face")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4, help="peak learning rate of the detection head")
    parser.add_argument("--backbone-lr", type=float, default=1e-5, help="smaller: the backbone is already good")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--patience", type=int, default=15, help="stop after this many epochs without a better mAP")
    parser.add_argument("--vertical-flip", action="store_true", help="also flip up/down (microscopy, aerial)")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--no-amp", action="store_true", help="train in full float32")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=None, help="stop early: for quick checks only")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = fp16_works(device) and not args.no_amp
    if device == "cuda" and not amp:
        print("Training in 32-bit: 16-bit is switched off or gives wrong results on this GPU.", flush=True)

    train_set = CocoDetection(args.train, augment=True, vertical_flip=args.vertical_flip, seed=args.seed)
    classes = train_set.classes
    if args.val:
        val_set = CocoDetection(args.val, classes=classes)
    else:   # one folder, e.g. an app export: split it, and do not augment the validation part
        plain = CocoDetection(args.train, classes=classes)
        train_idx, val_idx = split(plain, args.val_fraction, args.seed)
        train_set, val_set = Subset(train_set, train_idx), Subset(plain, val_idx)
    print(f"{len(train_set)} training images, {len(val_set)} validation images, labels: {classes}", flush=True)

    train_loader = DataLoader(train_set, batch_size=args.batch, shuffle=True, collate_fn=collate,
                              num_workers=args.workers, worker_init_fn=seed_worker, drop_last=len(train_set) > args.batch)
    val_loader = DataLoader(val_set, batch_size=args.batch, collate_fn=collate, num_workers=args.workers)

    from transformers import RTDetrForObjectDetection
    model = RTDetrForObjectDetection.from_pretrained(
        args.model, num_labels=len(classes), ignore_mismatched_sizes=True,   # new classification layer
        id2label=dict(enumerate(classes)), label2id={c: i for i, c in enumerate(classes)}).to(device)

    backbone = [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad]
    rest = [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]
    optimizer = torch.optim.AdamW([{"params": backbone, "lr": args.backbone_lr},
                                   {"params": rest, "lr": args.lr}], weight_decay=args.weight_decay)
    peaks = [args.backbone_lr, args.lr]
    total_steps = args.epochs * len(train_loader)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    args.out.mkdir(parents=True, exist_ok=True)
    history, best, epochs_without_gain, step = [], -1.0, 0, 0
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for pixels, targets, _ in train_loader:
            for group, peak in zip(optimizer.param_groups, peaks):
                group["lr"] = peak * lr_factor(step, args.warmup_steps, total_steps)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                loss = model(pixel_values=pixels.to(device), labels=targets).loss
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)   # as in the RT-DETR paper
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.item())
            step += 1
            if args.max_steps and step >= args.max_steps:
                break

        result = validate(model, val_loader, classes, device, amp)
        history.append({"epoch": epoch, "train_loss": round(float(np.mean(losses)), 4),
                        "lr": round(optimizer.param_groups[1]["lr"], 7),
                        "val_map50": round(result["map50"], 4), "val_map": round(result["map"], 4),
                        "val_ap50_per_label": {n: round(c["ap50"], 4) for n, c in result["per_class"].items()},
                        "minutes": round((time.time() - started) / 60, 1)})
        print(json.dumps({k: v for k, v in history[-1].items() if k != "val_ap50_per_label"}), flush=True)
        (args.out / "history.json").write_text(json.dumps(history, indent=2))
        plot_history(history, args.out / "history.png")

        score = result["map"] if not math.isnan(result["map"]) else 0.0
        if score > best:
            best, epochs_without_gain = score, 0
            model.save_pretrained(args.out / "best")
            (args.out / "best" / "classes.json").write_text(json.dumps(classes))
        else:
            epochs_without_gain += 1
        if epochs_without_gain >= args.patience or (args.max_steps and step >= args.max_steps):
            break
    # Starting thresholds for the app: each label's best-F1 threshold on the validation images.
    from thresholds import best_thresholds
    model = RTDetrForObjectDetection.from_pretrained(args.out / "best").to(device).eval()
    thresholds = best_thresholds(validate(model, val_loader, classes, device))
    (args.out / "best" / "thresholds.json").write_text(json.dumps(thresholds, indent=2))
    print(f"best validation mAP@[.5:.95] {best:.3f}, thresholds {thresholds}, model in {args.out / 'best'}",
          flush=True)


if __name__ == "__main__":
    main()
