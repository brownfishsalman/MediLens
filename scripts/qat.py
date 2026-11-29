"""Step 8: quantization-aware training (QAT) for a model that loses too much in int8.

How it works:
 1. Start from the trained FP32 checkpoint and fold every BatchNorm into the
    convolution before it. ONNX Runtime does the same fold before quantizing,
    so training sees exactly the weights that will be rounded to int8.
 2. Wrap every convolution and the final classifier so that, during training,
      - weights are rounded to int8 the way ONNX Runtime does it (symmetric,
        one scale per output channel, range +-127), and
      - input and output activations are rounded to int8 (asymmetric, one scale
        per tensor, range = central 99.9% of values, tracked with a moving
        average, the same rule as the Percentile calibration in step 5).
    Gradients pass straight through the rounding ("straight-through estimator"),
    so the weights learn to give the right answer despite the rounding.
 3. Fine-tune for a few epochs at a small learning rate with the same data,
    augmentation and class-balanced sampling as the original training. Keep the
    epoch with the best validation balanced accuracy measured WITH rounding on.
 4. Remove the wrappers (a plain float model again), export
    models/<task>/<task>_qat_fp32.onnx (with the 100-image parity check), and
    quantize it with exactly the same ONNX Runtime static quantization as
    step 5 (300 training images) -> models/<task>/<task>_qat_int8.onnx.

Variant with distillation (--name qat2 --kd-alpha 1 --select fidelity):
  the original FP32 model is used as a "teacher". The int8 model is trained to
  reproduce the teacher's output probabilities on the same augmented images
  (KL divergence at temperature T) instead of the true labels, so it learns to
  behave like the FP32 model rather than drifting to a slightly different one.
  The epoch kept is the one whose top class agrees most with the FP32 model on
  the validation images, averaged over classes so rare classes count equally
  ("class-balanced agreement"). Files are saved under the --name prefix, e.g.
  models/<task>/<task>_qat2_int8.onnx, so earlier QAT results stay.

Usage (from the project folder):
  .venv\\Scripts\\python.exe scripts\\qat.py skin [--epochs 6]
  .venv\\Scripts\\python.exe scripts\\qat.py skin --name qat2 --kd-alpha 1 --select fidelity
then score it with:  scripts\\evaluate.py --variant qat_int8 --tasks skin
"""

import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import BatchNormAct2d
from torch.utils.data import WeightedRandomSampler

from common import (MODELS, ManifestDataset, cosine_with_warmup, eval_transform, make_loader,
                    predict, summarize, to_input, train_one_epoch, train_transform)
from pipeline import TASK_ORDER, load_model
from tasks import TASKS, task_frame

DEFAULTS = {"router": (3, 24000), "skin": (10, 16000), "chest_xray": (8, 8000),
            "brain_mri": (8, 8000)}


# ------------------------------------------------------------- BatchNorm folding

def fold_batchnorm(model: nn.Module) -> int:
    """Fold each BatchNorm into the Conv2d registered right before it in the same
    parent module (true for every block in timm's MobileNetV3). The BatchNorm is
    replaced by its own activation (timm's BatchNormAct2d = BN + activation)."""
    pairs = []
    for parent in model.modules():
        names = list(parent._modules)
        for a, b in zip(names, names[1:]):
            if (type(parent._modules[a]) is nn.Conv2d
                    and isinstance(parent._modules[b], nn.BatchNorm2d)):
                pairs.append((parent, a, b))
    for parent, a, b in pairs:
        conv, bn = parent._modules[a], parent._modules[b]
        s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        bias = bn.bias - bn.running_mean * s
        if conv.bias is not None:
            bias = bias + conv.bias * s
        new = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride,
                        conv.padding, conv.dilation, conv.groups, bias=True)
        with torch.no_grad():
            new.weight.copy_(conv.weight * s.view(-1, 1, 1, 1))
            new.bias.copy_(bias)
        parent._modules[a] = new
        parent._modules[b] = (nn.Sequential(bn.drop, bn.act) if isinstance(bn, BatchNormAct2d)
                              else nn.Identity())
    return len(pairs)


# ------------------------------------------------------------- fake quantization

def fake_quant_weight(w: torch.Tensor) -> torch.Tensor:
    """int8 symmetric per-output-channel rounding, as ONNX Runtime quantizes weights."""
    scale = (w.detach().abs().amax(dim=tuple(range(1, w.dim()))) / 127).clamp(min=1e-12)
    zero = torch.zeros(scale.shape, dtype=torch.int32, device=w.device)
    return torch.fake_quantize_per_channel_affine(w, scale, zero, 0, -127, 127)


class FakeQuantAct(nn.Module):
    """int8 asymmetric per-tensor rounding of activations. The range follows the
    same rule as the Percentile 99.9 calibration ONNX Runtime applies afterwards:
    a moving average of each batch's 0.05% and 99.95% quantiles (estimated from
    65,536 randomly sampled values), always including 0. Frozen in eval mode."""

    SAMPLE = 65536
    Q = (0.0005, 0.9995)

    def __init__(self, momentum: float = 0.01):
        super().__init__()
        self.momentum = momentum
        self.register_buffer("lo", torch.tensor(0.0))
        self.register_buffer("hi", torch.tensor(0.0))
        self.register_buffer("seen", torch.tensor(False))

    def forward(self, x):
        if self.training:
            with torch.no_grad():
                flat = x.detach().reshape(-1).float()
                if flat.numel() > self.SAMPLE:
                    flat = flat[torch.randint(flat.numel(), (self.SAMPLE,), device=flat.device)]
                lo, hi = torch.quantile(flat, torch.tensor(self.Q, device=flat.device))
                lo, hi = lo.clamp(max=0), hi.clamp(min=0)
                if not self.seen:
                    self.lo.copy_(lo)
                    self.hi.copy_(hi)
                    self.seen.fill_(True)
                else:
                    self.lo.lerp_(lo, self.momentum)
                    self.hi.lerp_(hi, self.momentum)
        scale = ((self.hi - self.lo) / 255).clamp(min=1e-8).reshape(1)
        zero = (-128 - torch.round(self.lo / scale)).clamp(-128, 127).to(torch.int32).reshape(1)
        return torch.fake_quantize_per_tensor_affine(x, scale, zero, -128, 127)


class QATLayer(nn.Module):
    def __init__(self, layer: nn.Module):
        super().__init__()
        self.layer = layer
        self.fq_in = FakeQuantAct()
        self.fq_out = FakeQuantAct()

    def forward(self, x):
        x = self.fq_in(x)
        w, L = fake_quant_weight(self.layer.weight), self.layer
        if isinstance(L, nn.Conv2d):
            y = F.conv2d(x, w, L.bias, L.stride, L.padding, L.dilation, L.groups)
        else:
            y = F.linear(x, w, L.bias)
        return self.fq_out(y)


def swap(model: nn.Module, fn):
    for parent in list(model.modules()):
        for name, child in list(parent._modules.items()):
            new = fn(child)
            if new is not None:
                parent._modules[name] = new


def add_fake_quant(model):
    swap(model, lambda m: QATLayer(m) if type(m) in (nn.Conv2d, nn.Linear) else None)


def remove_fake_quant(model):
    swap(model, lambda m: m.layer if isinstance(m, QATLayer) else None)


def folded_model(task: str):
    """FP32 checkpoint with BatchNorm folded (same outputs, checked)."""
    model = load_model(task)
    ref_model = load_model(task)
    n = fold_batchnorm(model)
    x = torch.randn(4, 3, 224, 224)
    with torch.no_grad():
        diff = (model.eval()(x) - ref_model.eval()(x)).abs().max().item()
    if diff > 1e-3:
        raise SystemExit(f"BatchNorm folding changed the outputs by {diff}")
    print(f"folded {n} BatchNorm layers into convolutions (max output change {diff:.1e})")
    return model


def sampler_weights(task: str, df):
    if task == "router":
        from train_router import balanced_weights
        return balanced_weights(df)
    from train_specialist import class_balanced_weights
    return class_balanced_weights(df, TASKS[task]["classes"])


def train_epoch_kd(model, teacher, loader, opt, sched, ce, device, alpha: float, T: float):
    """One epoch with loss = (1 - alpha) * cross-entropy(labels)
    + alpha * T^2 * KL(teacher || student) at temperature T. Full float32."""
    model.train()
    total, n, t0 = 0.0, 0, time.perf_counter()
    for x, y in loader:
        x = to_input(x, device)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        with torch.no_grad():
            soft = F.softmax(teacher(x) / T, 1)
        kd = F.kl_div(F.log_softmax(logits / T, 1), soft, reduction="batchmean") * T * T
        loss = alpha * kd + ((1 - alpha) * ce(logits, y) if alpha < 1 else 0.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        total += loss.item() * len(y)
        n += len(y)
    return total / n, n / (time.perf_counter() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=TASK_ORDER)
    ap.add_argument("--name", default="qat", help="file prefix: qat -> <task>_qat_int8.onnx")
    ap.add_argument("--kd-alpha", type=float, default=0.0,
                    help="weight of distillation from the FP32 model (0 = labels only, "
                         "1 = teacher only)")
    ap.add_argument("--kd-temperature", type=float, default=2.0)
    ap.add_argument("--select", choices=["balanced_accuracy", "fidelity"],
                    default="balanced_accuracy",
                    help="validation score used to keep the best epoch; fidelity = "
                         "class-balanced agreement with the FP32 model")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--samples-per-epoch", type=int)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--calibration-images", type=int, default=300)
    args = ap.parse_args()
    epochs, samples = DEFAULTS[args.task]
    args.epochs = args.epochs or epochs
    args.samples_per_epoch = args.samples_per_epoch or samples

    torch.manual_seed(42)
    device = torch.device("cuda")
    task, classes = args.task, TASKS[args.task]["classes"]
    label_col = "target"
    train_df, val_df = task_frame(task, "train"), task_frame(task, "val")

    model = folded_model(task)
    add_fake_quant(model)
    model.to(device)

    sampler = WeightedRandomSampler(torch.as_tensor(sampler_weights(task, train_df)),
                                    num_samples=args.samples_per_epoch, replacement=True)
    train_dl = make_loader(ManifestDataset(train_df, label_col, classes,
                                           train_transform(vertical_flip=task == "skin")),
                           args.batch, train=True, sampler=sampler, workers=args.workers)
    val_dl = make_loader(ManifestDataset(val_df, label_col, classes, eval_transform()),
                         args.batch)

    # Let every activation range settle before training (no weight updates).
    model.train()
    with torch.no_grad():
        for i, (x, _) in enumerate(train_dl):
            model(to_input(x, device))
            if i == 40:
                break

    # The original FP32 model: distillation teacher and reference for "fidelity".
    teacher = load_model(task).to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    t_probs, targets = predict(teacher, val_dl, device, amp=False)
    t_pred = t_probs.argmax(1)
    t_sens = {c: float((t_pred[targets == k] == k).mean()) for k, c in enumerate(classes)}

    def val_scores():
        probs, y = predict(model, val_dl, device, amp=False)
        pred = probs.argmax(1)
        s = summarize(probs, y)
        s["val_sensitivity"] = {c: float((pred[y == k] == k).mean())
                                for k, c in enumerate(classes)}
        s["fidelity"] = float(np.mean([(pred[y == k] == t_pred[y == k]).mean()
                                       for k in range(len(classes))]))
        s["worst_drop_vs_fp32"] = min(s["val_sensitivity"][c] - t_sens[c] for c in classes)
        return s

    start = val_scores()
    print(f"FP32 teacher on val: sensitivity {t_sens}", flush=True)
    print(f"before QAT (int8 rounding on): val acc {start['accuracy']:.4f}  "
          f"bal acc {start['balanced_accuracy']:.4f}  agreement w/ FP32 {start['fidelity']:.4f}",
          flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    sched = cosine_with_warmup(opt, args.epochs * len(train_dl), warmup_steps=len(train_dl) // 4)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
    key = args.select
    history, best = [{"epoch": 0, **start}], start[key]
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for epoch in range(1, args.epochs + 1):
        if args.kd_alpha > 0:
            loss, ips = train_epoch_kd(model, teacher, train_dl, opt, sched, loss_fn, device,
                                       args.kd_alpha, args.kd_temperature)
        else:
            loss, ips = train_one_epoch(model, train_dl, opt, sched, loss_fn, device, amp=False)
        s = val_scores()
        history.append({"epoch": epoch, "train_loss": loss, **s})
        mark = ""
        if s[key] > best:
            best = s[key]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            mark = "  * best"
        sens = " ".join(f"{c} {r:.2f}" for c, r in s["val_sensitivity"].items())
        print(f"QAT epoch {epoch}/{args.epochs}  loss {loss:.4f}  {ips:,.0f} img/s  "
              f"val acc {s['accuracy']:.4f}  bal acc {s['balanced_accuracy']:.4f}  "
              f"agree {s['fidelity']:.4f}  worst drop {s['worst_drop_vs_fp32']:+.3f}  "
              f"[{sens}]{mark}", flush=True)
    del train_dl, val_dl, teacher

    model.load_state_dict(best_state)
    remove_fake_quant(model)
    model = model.cpu().eval()
    out = MODELS / task
    arch = torch.load(out / "best.pt", map_location="cpu", weights_only=True)["model"]
    name = args.name
    torch.save({"model": arch, "batchnorm_folded": True, "task": task, "classes": classes,
                "state_dict": model.state_dict()}, out / f"{name}.pt")
    (out / f"{name}_history.json").write_text(json.dumps({"args": vars(args),
                                                         "fp32_val_sensitivity": t_sens,
                                                         "history": history}, indent=2))

    from export_onnx import export_and_check
    from quantize import quantize
    parity = export_and_check(model, task, f"{name}_fp32",
                              {"note": f"QAT fine-tuned ({name}), BN folded"})
    parity_file = out.parents[1] / "results" / "onnx_parity.json"
    allp = json.loads(parity_file.read_text()) if parity_file.exists() else {}
    allp[f"{task}_{name}_fp32"] = parity
    parity_file.write_text(json.dumps(allp, indent=2))
    if not parity["passed"]:
        raise SystemExit("QAT model failed the ONNX parity check")
    quantize(task, f"{name}_fp32", f"{name}_int8", args.calibration_images)


if __name__ == "__main__":
    main()
