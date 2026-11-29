"""Steps 3 and 6: score every model on its held-out test set.

  --variant fp32           PyTorch checkpoint, full float32 on the GPU (no bf16, no TF32)
  --variant fp32_onnx      the exported FP32 .onnx on the CPU (checks the export changed nothing)
  --variant int8           the int8 .onnx (post-training quantization) on the CPU
  --variant qat_fp32_onnx  FP32 .onnx of the quantization-aware-trained weights
  --variant qat_int8       int8 .onnx made from the quantization-aware-trained weights

For every model: overall accuracy, balanced accuracy, macro-F1, per-class
sensitivity (with 95% confidence interval) and specificity, and a confusion
matrix. The skin model also gets accuracy per source dataset and per
Fitzpatrick skin type (PAD-UFES-20 test images); the router per source dataset.

Outputs:
  results/metrics_<variant>.json
  results/confusion_<task>_<variant>.png
  results/predictions/<task>_<variant>.csv   one row per test image

Usage (from the project folder):
  .venv\\Scripts\\python.exe scripts\\evaluate.py --variant fp32 [--tasks skin brain_mri]
"""

import argparse
import json

import numpy as np
import torch

from pipeline import (ONNX_VARIANTS, RESULTS, TASK_ORDER, TITLES, classification_metrics,
                      fitzpatrick_groups, full_fp32, group_accuracy, load_model, loader_for,
                      onnx_logits, onnx_path, plot_confusion, softmax, torch_logits)
from tasks import TASKS, task_frame

LABEL = {"fp32": "FP32 (PyTorch)", "fp32_onnx": "FP32 (ONNX)", "int8": "int8",
         "qat_fp32_onnx": "QAT FP32 (ONNX)", "qat_int8": "int8 after QAT",
         "int8_u8": "int8, uint8 activations", "qat_int8_u8": "int8 after QAT, uint8 activations",
         "qat2_fp32_onnx": "QAT + distillation FP32 (ONNX)",
         "qat2_int8": "int8 after QAT + distillation",
         "qat2_int8_u8": "int8 after QAT + distillation, uint8 activations"}


def evaluate(task: str, variant: str, device, split: str = "test") -> dict:
    classes = TASKS[task]["classes"]
    suffix = "" if split == "test" else f"_{split}"
    df = task_frame(task, split)
    loader = loader_for(df, task)
    if variant == "fp32":
        logits, targets = torch_logits(load_model(task), loader, device)
    else:
        logits, targets = onnx_logits(onnx_path(task, ONNX_VARIANTS[variant]), loader)
    probs = softmax(logits)
    pred = probs.argmax(1)
    m = classification_metrics(targets, pred, classes)
    correct = pred == targets

    if task in ("router", "skin"):
        m["by_dataset"] = group_accuracy(df.dataset, correct)
    if task == "skin":
        pad = (df.dataset == "pad_ufes_20").to_numpy()
        m["fitzpatrick_pad_ufes_20"] = group_accuracy(fitzpatrick_groups(df[pad]), correct[pad])

    pred_dir = RESULTS / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    out = df[["path", "dataset", "fitzpatrick", "target"]].assign(
        pred=[classes[i] for i in pred], confidence=probs.max(1))
    for k, c in enumerate(classes):
        out[f"p_{c}"] = probs[:, k].round(6)
    out.to_csv(pred_dir / f"{task}_{variant}{suffix}.csv", index=False)

    if split == "test":
        names = [TASKS[task]["names"][c] for c in classes]
        plot_confusion(m["confusion_matrix"], names,
                       f"{TITLES[task]} - test set, {LABEL[variant]} (n = {m['n']:,})",
                       RESULTS / f"confusion_{task}_{variant}.png")
    return m


def print_summary(task: str, m: dict):
    print(f"\n=== {TITLES[task]}  n={m['n']}  accuracy {m['accuracy']:.4f}  "
          f"balanced {m['balanced_accuracy']:.4f}  macro-F1 {m['macro_f1']:.4f}")
    print(f"  {'class':24s} {'n':>5s} {'sensitivity':>12s} {'95% CI':>15s} {'specificity':>12s}")
    for c, v in m["per_class"].items():
        lo, hi = v["sensitivity_ci95"]
        print(f"  {TASKS[task]['names'][c]:24s} {v['n']:5d} {v['sensitivity']:12.4f} "
              f"  [{lo:.3f}-{hi:.3f}] {v['specificity']:12.4f}")
    for key in ("by_dataset", "fitzpatrick_pad_ufes_20"):
        if key in m:
            print(f"  {key}: " + ", ".join(f"{g} {v['accuracy']:.3f} (n={v['n']})"
                                          for g, v in m[key].items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["fp32", *ONNX_VARIANTS])
    ap.add_argument("--tasks", nargs="+", default=TASK_ORDER, choices=TASK_ORDER)
    ap.add_argument("--split", choices=["test", "val"], default="test",
                    help="val is only for choosing which int8 model to ship")
    args = ap.parse_args()

    device = torch.device("cuda" if args.variant == "fp32" else "cpu")
    full_fp32()
    RESULTS.mkdir(exist_ok=True)
    suffix = "" if args.split == "test" else f"_{args.split}"
    path = RESULTS / f"metrics_{args.variant}{suffix}.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    for task in args.tasks:
        results[task] = evaluate(task, args.variant, device, args.split)
        print_summary(task, results[task])
        path.write_text(json.dumps(results, indent=2))
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
