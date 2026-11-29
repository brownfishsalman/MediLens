"""Train a specialist: skin lesion type, chest X-ray pneumonia, or brain MRI tumour type.

Same network and phone-capture augmentation as the router (MobileNetV3-Large,
fine-tuned from ImageNet weights). Each epoch draws a fixed number of training
images with replacement so that every class is seen equally often; otherwise
rare classes such as melanoma or dermatofibroma would be swamped by moles.
Within a class, source datasets are mixed in proportion to the square root of
their size, which gives the few PAD-UFES-20 phone photos a bigger share than
their raw count without repeating them endlessly.

The epoch with the best validation balanced accuracy (the average of the
per-class sensitivities) is kept, because a missed tumour or melanoma matters
more than overall accuracy on the common classes.

Outputs in models/<task>/:
  best.pt        weights of the best epoch, with the class list
  history.json   training loss and validation scores per epoch

Usage (from the project folder):
  .venv\\Scripts\\python.exe scripts\\train_specialist.py skin|chest_xray|brain_mri [--epochs N]
"""

import argparse
import json

import numpy as np
import pandas as pd
import timm
import torch
from torch.utils.data import WeightedRandomSampler

from common import (MODELS, ManifestDataset, cosine_with_warmup, eval_transform, make_loader,
                    predict, summarize, train_one_epoch, train_transform)
from tasks import TASKS, task_frame

# Training length per task: (epochs, images drawn per epoch).
DEFAULTS = {"skin": (25, 16000), "chest_xray": (15, 8000), "brain_mri": (20, 8000)}


def class_balanced_weights(df: pd.DataFrame, classes: list) -> np.ndarray:
    """Sampling weight per image: each class gets 1/K of the draws; inside a
    class, dataset d gets a share proportional to sqrt(its image count)."""
    n = df.groupby(["target", "dataset"]).size()
    w = np.empty(len(df))
    for i, (c, d) in enumerate(zip(df.target, df.dataset)):
        share = np.sqrt(n[(c, d)]) / np.sqrt(n[c]).sum()
        w[i] = share / (len(classes) * n[(c, d)])
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=list(DEFAULTS))
    ap.add_argument("--model", default="mobilenetv3_large_100.ra_in1k")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--samples-per-epoch", type=int)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=6,
                    help="training loader workers (about 1 GB of memory each)")
    args = ap.parse_args()
    epochs, samples = DEFAULTS[args.task]
    args.epochs = args.epochs or epochs
    args.samples_per_epoch = args.samples_per_epoch or samples

    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    classes = TASKS[args.task]["classes"]
    out = MODELS / args.task
    out.mkdir(parents=True, exist_ok=True)

    train_df, val_df = task_frame(args.task, "train"), task_frame(args.task, "val")
    print(f"task {args.task}: classes {classes}")
    print(pd.crosstab(train_df.target, train_df.dataset, margins=True).to_string(), "\n")

    sampler = WeightedRandomSampler(torch.as_tensor(class_balanced_weights(train_df, classes)),
                                    num_samples=args.samples_per_epoch, replacement=True)
    vflip = args.task == "skin"  # lesions have no up/down; X-rays and MRIs do
    train_dl = make_loader(ManifestDataset(train_df, "target", classes,
                                           train_transform(vertical_flip=vflip)),
                           args.batch, train=True, sampler=sampler, workers=args.workers)
    val_dl = make_loader(ManifestDataset(val_df, "target", classes, eval_transform()), args.batch)

    model = timm.create_model(args.model, pretrained=True, num_classes=len(classes),
                              drop_rate=0.2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    sched = cosine_with_warmup(opt, args.epochs * len(train_dl), warmup_steps=len(train_dl))
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.1)

    history, best = [], -1.0
    for epoch in range(1, args.epochs + 1):
        loss, ips = train_one_epoch(model, train_dl, opt, sched, loss_fn, device)
        probs, targets = predict(model, val_dl, device)
        val = summarize(probs, targets)
        recall = [float((probs.argmax(1)[targets == k] == k).mean()) for k in range(len(classes))]
        history.append({"epoch": epoch, "train_loss": loss, **val,
                        "val_sensitivity": dict(zip(classes, recall))})
        mark = ""
        if val["balanced_accuracy"] > best:
            best = val["balanced_accuracy"]
            torch.save({"model": args.model, "task": args.task, "classes": classes,
                        "epoch": epoch, "state_dict": model.state_dict()}, out / "best.pt")
            mark = "  * saved"
        sens = " ".join(f"{c} {r:.2f}" for c, r in zip(classes, recall))
        print(f"epoch {epoch:2d}/{args.epochs}  loss {loss:.4f}  {ips:,.0f} img/s  "
              f"val acc {val['accuracy']:.4f}  bal acc {val['balanced_accuracy']:.4f}  "
              f"[{sens}]{mark}", flush=True)

    (out / "history.json").write_text(json.dumps({"args": vars(args), "history": history,
                                                  "best_balanced_accuracy": best}, indent=2))
    print(f"best val balanced accuracy {best:.4f}; saved to {out / 'best.pt'}")


if __name__ == "__main__":
    main()
