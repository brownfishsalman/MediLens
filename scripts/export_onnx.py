"""Export every v2 model to ONNX and check ONNX Runtime matches PyTorch.

For each model this writes models/v2/<task>/<task>_fp32.onnx (one self-contained
file) and a .json next to it with the class names, the exact preprocessing the
phone app must apply, and what was chosen on validation images
(results/v2/selection.json): test-time augmentation and calibration temperature.

Parity check: 100 random test images (fixed seed) go through PyTorch on the
CPU in float32 and through ONNX Runtime on the CPU. The largest absolute
difference in any output logit must be below 1e-4; the script fails otherwise.
Results go to results/onnx_parity.json.

Usage (from the project folder):
  .venv\\Scripts\\python.exe scripts\\export_onnx.py [--tasks router skin ...]
"""

import argparse
import json

import numpy as np
import torch

from common import IMG_SIZE, MEAN, RESIZE_SHORT, STD, to_input
from pipeline import (RESULTS, TASK_ORDER, OnnxModel, dataset_for, load_model, onnx_path)
from tasks import TASKS, task_frame

TOLERANCE = 1e-4
N_IMAGES = 100


def export(model, path):
    model = model.eval().cpu().float()
    sample = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE)
    torch.onnx.export(model, (sample,), str(path), input_names=["image"],
                      output_names=["logits"], dynamo=True, external_data=False)


def write_metadata(task: str, path, extra: dict | None = None):
    spec = TASKS[task]
    sel_path = RESULTS / "selection.json"
    sel = json.loads(sel_path.read_text()).get(task, {}) if sel_path.exists() else {}
    meta = {"task": task, "classes": spec["classes"],
            "class_names": [spec["names"][c] for c in spec["classes"]],
            "input": "image", "input_shape": [1, 3, IMG_SIZE, IMG_SIZE],
            "layout": "NCHW, RGB, float32", "output": "logits (apply softmax)",
            "preprocess": {"stored_shorter_side": RESIZE_SHORT, "stored_resize": "Lanczos",
                           "stored_format": "JPEG quality 95",
                           "resize_shorter_side": RESIZE_SHORT, "resize": "bilinear, antialiased",
                           "center_crop": IMG_SIZE, "scale": "pixel / 255",
                           "mean": MEAN, "std": STD},
            "tta": sel.get("tta", "none"),
            "tta_help": "none: one run. hflip: also run the left-right mirror image and "
                        "average the two softmax outputs. flips4: also upside down and both.",
            "temperature": sel.get("temperature", 1.0),
            "temperature_help": "divide the logits by this before softmax (calibrated "
                                "confidence; never changes the predicted class)"}
    meta.update(extra or {})
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))


def parity_images(task: str) -> torch.Tensor:
    """The same 100 test images every time (seed 0), already normalized."""
    df = task_frame(task, "test")
    idx = np.random.default_rng(0).choice(len(df), size=min(N_IMAGES, len(df)), replace=False)
    ds = dataset_for(df.iloc[np.sort(idx)].reset_index(drop=True), task)
    return to_input(torch.stack([ds[i][0] for i in range(len(ds))]))


@torch.no_grad()
def check_parity(model, path, x: torch.Tensor) -> dict:
    ref = model.eval().cpu().float()(x).numpy()
    got = OnnxModel(path)(x.numpy())
    diff = np.abs(got - ref)
    p_ref = np.exp(ref - ref.max(1, keepdims=True))
    p_ref /= p_ref.sum(1, keepdims=True)
    p_got = np.exp(got - got.max(1, keepdims=True))
    p_got /= p_got.sum(1, keepdims=True)
    return {"images": len(x), "max_abs_logit_diff": float(diff.max()),
            "mean_abs_logit_diff": float(diff.mean()),
            "max_abs_prob_diff": float(np.abs(p_got - p_ref).max()),
            "same_prediction": int((got.argmax(1) == ref.argmax(1)).sum()),
            "passed": bool(diff.max() < TOLERANCE), "tolerance": TOLERANCE}


def export_and_check(model, task: str, kind: str, extra: dict | None = None) -> dict:
    path = onnx_path(task, kind)
    export(model, path)
    write_metadata(task, path, extra)
    result = check_parity(model, path, parity_images(task))
    result["file"] = str(path.relative_to(path.parents[2]))
    result["size_mb"] = path.stat().st_size / 1024**2
    print(f"{task:11s} {kind:9s} {result['size_mb']:5.1f} MB   max |logit diff| "
          f"{result['max_abs_logit_diff']:.2e}   same prediction "
          f"{result['same_prediction']}/{result['images']}   "
          f"{'PASS' if result['passed'] else 'FAIL'}", flush=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=TASK_ORDER, choices=TASK_ORDER)
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "onnx_parity.json"
    results = json.loads(out.read_text()) if out.exists() else {}
    for task in args.tasks:
        arch = torch.load(onnx_path(task).parent / "best.pt", map_location="cpu",
                          weights_only=True)["model"]
        results[f"{task}_fp32"] = export_and_check(load_model(task), task, "fp32",
                                                   {"model": arch})
        out.write_text(json.dumps(results, indent=2))
    failed = [k for k, v in results.items() if not v["passed"]]
    print(f"\nsaved {out}")
    if failed:
        raise SystemExit(f"parity check FAILED for {failed}")


if __name__ == "__main__":
    main()
