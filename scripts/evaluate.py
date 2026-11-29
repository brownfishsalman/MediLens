"""Score the v2 models (and, for comparison, the v1 models) on held-out images.

  --variant fp32       v2 PyTorch checkpoint, full float32 on the GPU (no bf16, no TF32)
  --variant fp32_onnx  the exported v2 .onnx on the CPU (checks the export changed nothing)
  --variant v1         the v1 MobileNetV3 models (224 px) on the v2 test sets. The v1
                       chest model has no "other abnormality" class, so it can never
                       predict it; the pneumonia-vs-rest scores compare fairly.
  --split val          validation images: used to choose things (backbone, test-time
                       augmentation, temperature). The test set is only for reporting.
  --tta hflip|flips4   test-time augmentation: average the image and its mirror image
                       (hflip), or all four flips (flips4, skin only: lesions have no up/down)
  --checkpoint X.pt    another v2 checkpoint in models/v2/<task>/ (e.g. a backbone trial)

For every model: accuracy, balanced accuracy, macro-F1, per-class sensitivity
(95% CI), specificity and AUROC, a confusion matrix, calibration (ECE), and
accuracy per source dataset. Skin: accuracy per Fitzpatrick skin type
(PAD-UFES-20). Chest: pneumonia-vs-rest scores, and the outside test on
COVID-19 X-rays (never used for training the chest model).

On the validation split with --variant fp32, a temperature is fitted per model
(results/v2/calibration.json); test runs then also report calibrated ECE.

Outputs (results/v2/):
  metrics_<run>.json, predictions/<task>_<run>.csv, confusion_<task>_<run>.png (test only)
  where <run> = variant [+ _tta] [+ _checkpoint] [+ _val]

Usage (from the project folder):
  .venv\\Scripts\\python.exe scripts\\evaluate.py --variant fp32 [--split val] [--tta hflip]
"""

import argparse
import json

import numpy as np
import torch

from pipeline import (RESULTS, TASK_ORDER, TITLES, V1_CLASSES, auroc_per_class,
                      classification_metrics, expected_calibration_error, fitzpatrick_groups,
                      fit_temperature, full_fp32, group_accuracy, load_model, load_v1_model,
                      loader_for, onnx_logits, onnx_path, plot_confusion, softmax, torch_logits)
from tasks import TASKS, task_frame

LABEL = {"fp32": "v2 FP32 (PyTorch)", "fp32_onnx": "v2 FP32 (ONNX)", "v1": "v1 MobileNetV3"}


def run_name(variant: str, tta: str, checkpoint: str, split: str) -> str:
    name = variant
    if tta != "none":
        name += f"_{tta}"
    if checkpoint != "best.pt":
        name += "_" + checkpoint.removesuffix(".pt")
    return name + ("" if split == "test" else f"_{split}")


def get_logits(task, variant, df, device, tta, checkpoint):
    classes = TASKS[task]["classes"]
    if variant == "fp32":
        return torch_logits(load_model(task, checkpoint), loader_for(df, task), device, tta)
    if variant == "fp32_onnx":
        if tta != "none":
            raise SystemExit("--tta is only implemented for --variant fp32")
        return onnx_logits(onnx_path(task), loader_for(df, task))
    # v1: 224 px pipeline; put its logits into the v2 class order (missing class = never)
    logits, targets = torch_logits(load_v1_model(task), loader_for(df, task, v1=True), device, tta)
    full = np.full((len(logits), len(classes)), -1e9, dtype=np.float32)
    for j, c in enumerate(V1_CLASSES[task]):
        full[:, classes.index(c)] = logits[:, j]
    return full, targets


def binary_scores(targets, probs, positive: int) -> dict:
    """Positive class vs everything else: sensitivity, specificity, AUROC."""
    from sklearn.metrics import roc_auc_score
    y, pred = targets == positive, probs.argmax(1) == positive
    tp, fn = int((y & pred).sum()), int((y & ~pred).sum())
    tn, fp = int((~y & ~pred).sum()), int((~y & pred).sum())
    return {"n": int(len(y)), "positives": int(y.sum()),
            "sensitivity": tp / max(1, tp + fn), "specificity": tn / max(1, tn + fp),
            "auroc": float(roc_auc_score(y, probs[:, positive])) if 0 < y.sum() < len(y) else None}


def evaluate(task, variant, device, split, tta, checkpoint, calibration) -> dict:
    classes = TASKS[task]["classes"]
    name = run_name(variant, tta, checkpoint, split)
    df = task_frame(task, split)
    logits, targets = get_logits(task, variant, df, device, tta, checkpoint)
    probs = softmax(logits)
    pred = probs.argmax(1)
    m = classification_metrics(targets, pred, classes)
    m["auroc"] = auroc_per_class(targets, probs, classes)
    m["ece"] = expected_calibration_error(probs, targets)
    correct = pred == targets
    m["by_dataset"] = group_accuracy(df.dataset, correct)

    cal_key = f"{task}:{tta}"
    if variant == "fp32" and split == "val" and checkpoint == "best.pt":
        calibration[cal_key] = fit_temperature(logits, targets)
    if cal_key in calibration and split == "test" and variant != "v1":
        t = calibration[cal_key]
        m["temperature"] = t
        m["ece_calibrated"] = expected_calibration_error(softmax(logits / t), targets)

    if task == "skin":
        pad = (df.dataset == "pad_ufes_20").to_numpy()
        m["fitzpatrick_pad_ufes_20"] = group_accuracy(fitzpatrick_groups(df[pad]), correct[pad])
    if task == "chest_xray":
        pos = classes.index("PNEUMONIA")
        m["pneumonia_vs_rest"] = binary_scores(targets, probs, pos)
        for ds in ("chest_xray", "rsna_pneumonia"):
            sel = (df.dataset == ds).to_numpy()
            m[f"pneumonia_vs_rest_{ds}"] = binary_scores(targets[sel], probs[sel], pos)
        if split == "test":  # outside test: COVID-19 X-rays should come out as pneumonia
            ext = task_frame(task, external=True)
            e_logits, e_targets = get_logits(task, variant, ext, device, tta, checkpoint)
            e_pred = e_logits.argmax(1)
            k = int((e_pred == pos).sum())
            from pipeline import wilson
            m["external_covid19"] = {
                "n": int(len(e_pred)), "called_pneumonia": k, "sensitivity": k / len(e_pred),
                "sensitivity_ci95": wilson(k, len(e_pred)),
                "predicted": {c: int((e_pred == j).sum()) for j, c in enumerate(classes)}}

    pred_dir = RESULTS / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    out = df[["path", "dataset", "fitzpatrick", "target"]].assign(
        pred=[classes[i] for i in pred], confidence=probs.max(1))
    for k, c in enumerate(classes):
        out[f"p_{c}"] = probs[:, k].round(6)
    out.to_csv(pred_dir / f"{task}_{name}.csv", index=False)

    if split == "test":
        names = [TASKS[task]["names"][c] for c in classes]
        tta_txt = "" if tta == "none" else f", TTA {tta}"
        plot_confusion(m["confusion_matrix"], names,
                       f"{TITLES[task]} - test set, {LABEL[variant]}{tta_txt} (n = {m['n']:,})",
                       RESULTS / f"confusion_{task}_{name}.png")
    return m


def print_summary(task: str, m: dict):
    print(f"\n=== {TITLES[task]}  n={m['n']}  accuracy {m['accuracy']:.4f}  "
          f"balanced {m['balanced_accuracy']:.4f}  macro-F1 {m['macro_f1']:.4f}  "
          f"ECE {m['ece']:.3f}" + (f" -> {m['ece_calibrated']:.3f} (T={m['temperature']:.2f})"
                                   if "ece_calibrated" in m else ""))
    print(f"  {'class':34s} {'n':>5s} {'sensitivity':>12s} {'95% CI':>15s} {'specificity':>12s} "
          f"{'AUROC':>7s}")
    for c, v in m["per_class"].items():
        lo, hi = v["sensitivity_ci95"]
        print(f"  {TASKS[task]['names'][c]:34s} {v['n']:5d} {v['sensitivity']:12.4f} "
              f"  [{lo:.3f}-{hi:.3f}] {v['specificity']:12.4f} {m['auroc'][c]:7.4f}")
    for key in ("by_dataset", "fitzpatrick_pad_ufes_20"):
        if key in m:
            print(f"  {key}: " + ", ".join(f"{g} {v['accuracy']:.3f} (n={v['n']})"
                                          for g, v in m[key].items()))
    for key in [k for k in m if k.startswith("pneumonia_vs_rest")]:
        v = m[key]
        print(f"  {key}: sens {v['sensitivity']:.3f} spec {v['specificity']:.3f} "
              f"AUROC {v['auroc'] if v['auroc'] is None else round(v['auroc'], 4)} (n={v['n']})")
    if "external_covid19" in m:
        v = m["external_covid19"]
        print(f"  outside test, COVID-19 X-rays called pneumonia: {v['sensitivity']:.3f} "
              f"of {v['n']}  {v['predicted']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=list(LABEL))
    ap.add_argument("--tasks", nargs="+", default=TASK_ORDER, choices=TASK_ORDER)
    ap.add_argument("--split", choices=["test", "val"], default="test")
    ap.add_argument("--tta", choices=["none", "hflip", "flips4"], default="none")
    ap.add_argument("--checkpoint", default="best.pt")
    args = ap.parse_args()

    device = torch.device("cpu" if args.variant == "fp32_onnx" else "cuda")
    full_fp32()
    RESULTS.mkdir(parents=True, exist_ok=True)
    cal_path = RESULTS / "calibration.json"
    calibration = json.loads(cal_path.read_text()) if cal_path.exists() else {}
    path = RESULTS / f"metrics_{run_name(args.variant, args.tta, args.checkpoint, args.split)}.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    for task in args.tasks:
        if args.tta == "flips4" and task != "skin":
            print(f"skipping {task}: flips4 is for skin only")
            continue
        results[task] = evaluate(task, args.variant, device, args.split, args.tta,
                                 args.checkpoint, calibration)
        print_summary(task, results[task])
        path.write_text(json.dumps(results, indent=2))
        cal_path.write_text(json.dumps(calibration, indent=2))
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
