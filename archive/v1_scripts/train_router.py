"""Train the router: which kind of image is this? skin / chest_xray / brain_mri / other.

Every epoch draws a fixed number of training images with replacement so that
each class is seen equally often, and within a class each source dataset is
seen equally often (so the few phone photos in PAD-UFES-20 are not drowned
out by DermNet and HAM10000).

Outputs in models/router/:
  best.pt                 PyTorch weights with the best validation macro-F1
  router.onnx/.json       model for the phone, with labels and preprocessing
  metrics.json            validation history and test results
  confusion_matrix.png    test-set confusion matrix
  test_errors.csv         every misclassified test image, for inspection

Usage (from the project folder):
  .venv\\Scripts\\python.exe scripts\\train_router.py [--epochs 6]
"""

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from torch.utils.data import WeightedRandomSampler

from common import (MODELS, ManifestDataset, cosine_with_warmup, eval_transform,
                    export_onnx, load_manifest, make_loader, predict, summarize,
                    train_one_epoch, train_transform)

CLASSES = ["skin", "chest_xray", "brain_mri", "other"]


def balanced_weights(df: pd.DataFrame) -> np.ndarray:
    per_ds = df.groupby(["domain", "dataset"]).size()
    ds_per_domain = df.groupby("domain").dataset.nunique()
    return np.array([1.0 / (len(CLASSES) * ds_per_domain[d] * per_ds[(d, s)])
                     for d, s in zip(df.domain, df.dataset)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mobilenetv3_large_100.ra_in1k")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--samples-per-epoch", type=int, default=24000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=6,
                    help="training loader workers (about 1 GB of memory each)")
    args = ap.parse_args()

    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    out = MODELS / "router"
    out.mkdir(parents=True, exist_ok=True)

    df = load_manifest()
    train_df, val_df, test_df = (df[df.split == s].reset_index(drop=True)
                                 for s in ("train", "val", "test"))
    print(pd.crosstab(df.domain, df.split).to_string(), "\n")

    sampler = WeightedRandomSampler(torch.as_tensor(balanced_weights(train_df)),
                                    num_samples=args.samples_per_epoch, replacement=True)
    train_dl = make_loader(ManifestDataset(train_df, "domain", CLASSES, train_transform()),
                           args.batch, train=True, sampler=sampler, workers=args.workers)
    val_dl = make_loader(ManifestDataset(val_df, "domain", CLASSES, eval_transform()), args.batch)

    model = timm.create_model(args.model, pretrained=True, num_classes=len(CLASSES)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    steps = args.epochs * len(train_dl)
    sched = cosine_with_warmup(opt, steps, warmup_steps=len(train_dl) // 2)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.1)

    history, best = [], -1.0
    for epoch in range(1, args.epochs + 1):
        loss, ips = train_one_epoch(model, train_dl, opt, sched, loss_fn, device)
        val = summarize(*predict(model, val_dl, device))
        history.append({"epoch": epoch, "train_loss": loss, **val})
        mark = ""
        if val["macro_f1"] > best:
            best = val["macro_f1"]
            torch.save({"model": args.model, "classes": CLASSES,
                        "state_dict": model.state_dict()}, out / "best.pt")
            mark = "  * saved"
        print(f"epoch {epoch}/{args.epochs}  loss {loss:.4f}  {ips:,.0f} img/s  "
              f"val acc {val['accuracy']:.4f}  bal acc {val['balanced_accuracy']:.4f}  "
              f"macro-F1 {val['macro_f1']:.4f}{mark}")

    # ---- test the best checkpoint
    del train_dl, val_dl  # shut down their worker processes before starting the test loader's
    model.load_state_dict(torch.load(out / "best.pt", weights_only=True)["state_dict"])
    test_dl = make_loader(ManifestDataset(test_df, "domain", CLASSES, eval_transform()), args.batch)
    probs, targets = predict(model, test_dl, device)
    pred = probs.argmax(1)
    test = summarize(probs, targets)
    report = classification_report(targets, pred, target_names=CLASSES, digits=4)
    print("\nTEST\n" + report)

    test_df["pred"] = [CLASSES[i] for i in pred]
    test_df["confidence"] = probs.max(1)
    per_dataset = (test_df.assign(correct=test_df.pred == test_df.domain)
                   .groupby("dataset").correct.agg(["mean", "size"]))
    print("accuracy per source dataset:\n" + per_dataset.to_string())
    errors = test_df[test_df.pred != test_df.domain]
    errors[["path", "dataset", "domain", "pred", "confidence"]].to_csv(out / "test_errors.csv",
                                                                       index=False)

    cm = confusion_matrix(targets, pred, labels=range(len(CLASSES)))
    ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(cmap="Blues", values_format="d")
    plt.title("Router - test set")
    plt.tight_layout()
    plt.savefig(out / "confusion_matrix.png", dpi=150)

    size_mb, diff = export_onnx(model, out / "router.onnx", CLASSES,
                                {"model": args.model, "test": test})
    print(f"\nONNX: {size_mb:.1f} MB, max difference vs PyTorch {diff:.2e}")

    (out / "metrics.json").write_text(json.dumps({
        "args": vars(args), "history": history, "test": test,
        "test_per_dataset": per_dataset["mean"].to_dict(),
        "test_confusion_matrix": cm.tolist(), "classes": CLASSES}, indent=2))
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
