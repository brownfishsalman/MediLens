"""Train one of the four v2 models: router, skin, chest_xray or brain_mri.

Version 2 (quality-first rebuild, 2026-11-26; v1 used train_router.py and
train_specialist.py with MobileNetV3 at 224 px, see archive/v1_scripts):
  * a larger ImageNet-22k pretrained backbone at 384 x 384 px
    (default ConvNeXt-Tiny; --model picks another timm model)
  * layer-wise learning-rate decay: the pretrained early layers change less
    than the new classifier head
  * stochastic depth (drop path) for regularisation
  * an exponential moving average (EMA) of the weights, which is usually a
    little more accurate than the raw weights at any one step; both are
    scored on validation every epoch and the better one is kept
  * the same phone-capture augmentation as v1 (tilt, blur, colour shifts,
    JPEG artefacts), because people photograph screens and films

Sampling: each epoch draws a fixed number of training images with replacement
so every class is seen equally often. Within a class, source datasets are
mixed in proportion to the square root of their size (specialists) or equally
(router: each dataset is one kind of picture the router must recognise).

The epoch (and raw/EMA weights) with the best validation balanced accuracy -
the average of the per-class sensitivities - is kept, because a missed tumour
or melanoma matters more than overall accuracy on the common classes. The
test set is never looked at here.

Outputs in models/v2/<task>/:
  <name>.pt             weights of the best epoch, with the class list
  <name>_history.json   training loss and validation scores per epoch

Usage (from the project folder):
  .venv\\Scripts\\python.exe scripts\\train.py skin [--model tf_efficientnetv2_s.in21k_ft_in1k --name effv2s]
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import timm
import torch
from timm.optim import create_optimizer_v2
from timm.utils import ModelEmaV3
from torch.utils.data import WeightedRandomSampler

from common import (IMG_SIZE, MODELS, ManifestDataset, cosine_with_warmup, eval_transform,
                    make_loader, summarize, to_input, train_transform)
from tasks import TASKS, task_frame

# Training length per task: (epochs, images drawn per epoch).
DEFAULTS = {"router": (8, 24000), "skin": (30, 16000), "chest_xray": (20, 12000),
            "brain_mri": (20, 8000)}
DEFAULT_MODEL = "convnext_tiny.fb_in22k_ft_in1k_384"


def sampling_weights(df: pd.DataFrame, n_classes: int, equal_datasets: bool) -> np.ndarray:
    """Each class gets 1/K of the draws; inside a class, dataset d gets a share
    proportional to sqrt(its image count), or an equal share."""
    n = df.groupby(["target", "dataset"]).size()
    w = np.empty(len(df))
    for i, (c, d) in enumerate(zip(df.target, df.dataset)):
        share = (1.0 / len(n[c])) if equal_datasets else np.sqrt(n[(c, d)]) / np.sqrt(n[c]).sum()
        w[i] = share / (n_classes * n[(c, d)])
    return w


@torch.no_grad()
def predict(models: list, loader, device):
    """Softmax probabilities of each model (bf16 autocast, fine for choosing the
    epoch) and the targets, from one pass over the images."""
    for m in models:
        m.eval()
    probs, targets = [[] for _ in models], []
    for x, y in loader:
        x = to_input(x, device).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for k, m in enumerate(models):
                probs[k].append(torch.softmax(m(x).float(), 1).cpu().numpy())
        targets.append(y.numpy())
    return [np.concatenate(p) for p in probs], np.concatenate(targets)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=list(DEFAULTS))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--name", default="best", help="checkpoint name in models/v2/<task>/")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--samples-per-epoch", type=int)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--layer-decay", type=float, default=0.8)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--drop-path", type=float, default=0.1)
    ap.add_argument("--ema-decay", type=float, default=0.9995)
    ap.add_argument("--workers", type=int, default=6,
                    help="training loader workers (about 1 GB of memory each)")
    args = ap.parse_args()
    epochs, samples = DEFAULTS[args.task]
    args.epochs = args.epochs or epochs
    args.samples_per_epoch = args.samples_per_epoch or samples

    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    spec = TASKS[args.task]
    classes = spec["classes"]
    out = MODELS / args.task
    out.mkdir(parents=True, exist_ok=True)

    train_df, val_df = task_frame(args.task, "train"), task_frame(args.task, "val")
    print(f"task {args.task}: classes {classes}, model {args.model} at {IMG_SIZE} px")
    print(pd.crosstab(train_df.target, train_df.dataset, margins=True).to_string(), "\n")
    print(f"validation images: {len(val_df)}\n", flush=True)

    weights = sampling_weights(train_df, len(classes), equal_datasets=args.task == "router")
    sampler = WeightedRandomSampler(torch.as_tensor(weights), num_samples=args.samples_per_epoch,
                                    replacement=True)
    vflip = args.task == "skin"  # lesions have no up/down; X-rays and MRIs do
    train_dl = make_loader(ManifestDataset(train_df, "target", classes,
                                           train_transform(vertical_flip=vflip)),
                           args.batch, train=True, sampler=sampler, workers=args.workers)
    val_dl = make_loader(ManifestDataset(val_df, "target", classes, eval_transform()), 64,
                         workers=4)

    model = timm.create_model(args.model, pretrained=True, num_classes=len(classes),
                              drop_rate=0.2, drop_path_rate=args.drop_path)
    model = model.to(device).to(memory_format=torch.channels_last)
    ema = ModelEmaV3(model, decay=args.ema_decay)
    opt = create_optimizer_v2(model, "adamw", lr=args.lr, weight_decay=args.weight_decay,
                              layer_decay=args.layer_decay)
    steps = args.epochs * len(train_dl)
    sched = cosine_with_warmup(opt, steps, warmup_steps=len(train_dl))
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.1)

    history, best = [], -1.0
    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, n, t0 = 0.0, 0, time.perf_counter()
        for x, y in train_dl:
            x = to_input(x, device).contiguous(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            ema.update(model, step=step)
            total += loss.item() * len(y)
            n += len(y)
        ips = n / (time.perf_counter() - t0)

        record = {"epoch": epoch, "train_loss": total / n, "img_per_s": ips}
        line = f"epoch {epoch:2d}/{args.epochs}  loss {total / n:.4f}  {ips:,.0f} img/s"
        all_probs, targets = predict([model, ema.module], val_dl, device)
        for which, net, probs in (("raw", model, all_probs[0]), ("ema", ema.module, all_probs[1])):
            val = summarize(probs, targets)
            pred = probs.argmax(1)
            recall = [float((pred[targets == k] == k).mean()) for k in range(len(classes))]
            record[which] = {**val, "val_sensitivity": dict(zip(classes, recall))}
            mark = ""
            if val["balanced_accuracy"] > best:
                best = val["balanced_accuracy"]
                torch.save({"model": args.model, "task": args.task, "classes": classes,
                            "img_size": IMG_SIZE, "epoch": epoch, "weights": which,
                            "state_dict": net.state_dict()}, out / f"{args.name}.pt")
                mark = " *saved"
            sens = " ".join(f"{c[:4]} {r:.2f}" for c, r in zip(classes, recall))
            line += f"\n   {which}: acc {val['accuracy']:.4f} bal {val['balanced_accuracy']:.4f} [{sens}]{mark}"
        history.append(record)
        print(line, flush=True)
        (out / f"{args.name}_history.json").write_text(json.dumps(
            {"args": vars(args), "history": history, "best_balanced_accuracy": best}, indent=2))

    print(f"best val balanced accuracy {best:.4f}; saved to {out / (args.name + '.pt')}")


if __name__ == "__main__":
    main()
