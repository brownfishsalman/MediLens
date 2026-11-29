"""Shared pieces for the training scripts: dataset, transforms, train/eval loops, ONNX export."""

import os

# Windows starts every DataLoader worker as a fresh Python process that
# re-imports numpy, scipy and torch. OpenBLAS (inside numpy and scipy) reserves
# a buffer for each of the 16 CPU threads in every one of those processes, so
# each worker committed about 2 GB, and 16 workers ran Windows out of page file
# ("Couldn't open shared file mapping ... error code 1455"). The workers do no
# linear algebra, so one BLAS thread is enough. Worker processes inherit this.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as T

ROOT = Path(__file__).resolve().parents[1]
# Version 2 (quality-first rebuild, 2026-11-26). v1 used data/processed,
# models/<task> and results/ directly, at 224 px; its scripts are in archive/v1_scripts.
PROCESSED = ROOT / "data" / "processed_v2"
MODELS = ROOT / "models" / "v2"

# Preprocessing the phone app must reproduce exactly (also written next to each .onnx).
# Images are stored with the shorter side at RESIZE_SHORT (prepare_data.py), so the
# evaluation resize only changes images smaller than that; then a centre crop.
IMG_SIZE = 384
RESIZE_SHORT = 438
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def load_manifest() -> pd.DataFrame:
    path = PROCESSED / "manifest.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found - run scripts\\prepare_data.py first")
    return pd.read_csv(path)


class ManifestDataset(Dataset):
    def __init__(self, df: pd.DataFrame, label_col: str, classes: list, transform):
        index = {c: i for i, c in enumerate(classes)}
        self.paths = [str(PROCESSED / p) for p in df.path]
        self.targets = np.array([index[v] for v in df[label_col]], dtype=np.int64)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            im = im.convert("RGB")
        return self.transform(im), self.targets[i]


def train_transform(phone_capture: bool = True, vertical_flip: bool = False):
    """Augmentation. phone_capture adds the distortions of photographing a
    screen or film with a phone: tilt, blur, colour shifts, JPEG artefacts.
    Returns a uint8 tensor; normalize with to_input() on the GPU."""
    t = [T.RandomResizedCrop(IMG_SIZE, scale=(0.35, 1.0), antialias=True),
         T.RandomHorizontalFlip()]
    if vertical_flip:
        t += [T.RandomVerticalFlip()]
    if phone_capture:
        t += [T.RandomApply([T.RandomPerspective(distortion_scale=0.3, p=1.0)], p=0.3),
              T.RandomApply([T.RandomRotation(15)], p=0.3),
              T.ColorJitter(0.3, 0.3, 0.3, 0.03),
              T.RandomGrayscale(p=0.05),
              T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.2)]
    t += [T.ToImage()]
    if phone_capture:
        t += [T.RandomApply([T.JPEG(quality=(30, 90))], p=0.3)]
    t += [T.ToPureTensor()]
    return T.Compose(t)


def eval_transform():
    """Resize + centre crop, as a uint8 tensor; normalize with to_input()."""
    return T.Compose([T.Resize(RESIZE_SHORT, antialias=True), T.CenterCrop(IMG_SIZE),
                      T.ToImage(), T.ToPureTensor()])


_MEAN255 = torch.tensor(MEAN).view(1, 3, 1, 1) * 255
_STD255 = torch.tensor(STD).view(1, 3, 1, 1) * 255


def to_input(x: torch.Tensor, device="cpu") -> torch.Tensor:
    """uint8 NCHW batch -> float32 model input: (pixel / 255 - mean) / std.
    Done on the GPU so worker processes only ship uint8 (4x less shared memory)."""
    x = x.to(device, non_blocking=True).float()
    return (x - _MEAN255.to(device)) / _STD255.to(device)


def make_loader(dataset, batch_size: int, train: bool = False, sampler=None,
                workers: int | None = None, persistent: bool = True) -> DataLoader:
    """DataLoader with Windows-safe settings.

    Memory: each worker is a separate Python process with its own copy of torch,
    about 1 GB of committed memory, on top of about 7.5 GB for the main process
    once CUDA is loaded. The defaults (6 training + 2 evaluation workers) stay
    well inside this PC's 23 GB commit limit (RAM + page file).

    Speed: Windows starts workers one after another and each needs ~7 s to
    import torch, so workers are kept alive between epochs by default."""
    workers = (6 if train else 2) if workers is None else workers
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler,
                      drop_last=train, num_workers=workers, pin_memory=True,
                      persistent_workers=persistent and workers > 0,
                      prefetch_factor=2 if workers > 0 else None)


def cosine_with_warmup(opt, total_steps: int, warmup_steps: int):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        p = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def train_one_epoch(model, loader, opt, sched, loss_fn, device, amp: bool = True):
    model.train()
    total, n, t0 = 0.0, 0, time.perf_counter()
    for x, y in loader:
        x = to_input(x, device)
        y = y.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            loss = loss_fn(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        total += loss.item() * len(y)
        n += len(y)
    secs = time.perf_counter() - t0
    return total / n, n / secs


@torch.no_grad()
def predict(model, loader, device, amp: bool = True):
    """Softmax probabilities and targets. amp=True runs in bfloat16 (fast, for
    validation during training); amp=False is full float32 (for reported results)."""
    model.eval()
    probs, targets = [], []
    for x, y in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = model(to_input(x, device))
        probs.append(torch.softmax(logits.float(), 1).cpu().numpy())
        targets.append(y.numpy())
    return np.concatenate(probs), np.concatenate(targets)


def summarize(probs, targets):
    pred = probs.argmax(1)
    return {"accuracy": float((pred == targets).mean()),
            "balanced_accuracy": float(balanced_accuracy_score(targets, pred)),
            "macro_f1": float(f1_score(targets, pred, average="macro"))}


def export_onnx(model, out_path: Path, classes: list, extra: dict | None = None):
    """Export to a single self-contained .onnx file plus a .json with the
    labels and preprocessing, then check ONNX Runtime matches PyTorch."""
    import onnxruntime as ort

    model = model.eval().cpu().float()
    sample = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    torch.onnx.export(model, (sample,), str(out_path), input_names=["image"],
                      output_names=["logits"], dynamo=True, external_data=False)
    with torch.no_grad():
        ref = model(sample).numpy()
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    diff = float(np.abs(sess.run(None, {"image": sample.numpy()})[0] - ref).max())
    meta = {"classes": classes, "input": "image", "output": "logits (apply softmax)",
            "input_shape": [1, 3, IMG_SIZE, IMG_SIZE], "layout": "NCHW, RGB, float32",
            "preprocess": {"resize_shorter_side": RESIZE_SHORT, "center_crop": IMG_SIZE,
                           "scale": "pixel / 255", "mean": MEAN, "std": STD}}
    meta.update(extra or {})
    out_path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return out_path.stat().st_size / 1024**2, diff
