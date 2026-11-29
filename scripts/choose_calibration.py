"""Choose the int8 calibration method on VALIDATION images (never test images).

Each model is quantized with the same 300 calibration (training) images and
several calibration methods; each int8 model is then run on up to 400 random
validation images and compared with the FP32 model. Used once to pick the
setting in quantize.py (Percentile 99.9 had the best average agreement).

Output: results/calibration_selection.json

Usage (from the project folder):
  .venv\\Scripts\\python.exe scripts\\choose_calibration.py [--tasks ...]
"""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

from common import MODELS, to_input
from pipeline import RESULTS, TASK_ORDER, OnnxModel, dataset_for, onnx_path
from quantize import Reader
from tasks import task_frame

SETTINGS = {
    "MinMax": dict(calibrate_method=CalibrationMethod.MinMax),
    "Percentile 99.999": dict(calibrate_method=CalibrationMethod.Percentile),
    "Percentile 99.99": dict(calibrate_method=CalibrationMethod.Percentile,
                             extra_options={"CalibPercentile": 99.99}),
    "Percentile 99.9": dict(calibrate_method=CalibrationMethod.Percentile,
                            extra_options={"CalibPercentile": 99.9}),
}


def load(df, task):
    ds = dataset_for(df, task)
    return to_input(torch.stack([ds[i][0] for i in range(len(ds))])).numpy(), ds.targets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=TASK_ORDER, choices=TASK_ORDER)
    args = ap.parse_args()
    results = {}
    for task in args.tasks:
        xc, _ = load(pd.read_csv(MODELS / task / "calibration_fp32.csv"), task)
        val = task_frame(task, "val")
        idx = np.random.default_rng(2).choice(len(val), min(400, len(val)), replace=False)
        xv, yv = load(val.iloc[np.sort(idx)].reset_index(drop=True), task)
        ref = OnnxModel(onnx_path(task, "fp32"))(xv).argmax(1)
        K = int(yv.max()) + 1
        bal = lambda p: float(np.mean([(p[yv == k] == k).mean() for k in range(K)]))
        results[task] = {"images": len(yv), "FP32": {"accuracy": float((ref == yv).mean()),
                                                     "balanced_accuracy": bal(ref)}}
        tmp = Path(tempfile.mkdtemp())
        quant_pre_process(str(onnx_path(task, "fp32")), str(tmp / "prep.onnx"))
        for name, kw in SETTINGS.items():
            quantize_static(str(tmp / "prep.onnx"), str(tmp / "q.onnx"), Reader(xc),
                            quant_format=QuantFormat.QDQ, per_channel=True,
                            activation_type=QuantType.QInt8, weight_type=QuantType.QInt8, **kw)
            p = OnnxModel(tmp / "q.onnx")(xv).argmax(1)
            results[task][name] = {"accuracy": float((p == yv).mean()),
                                   "balanced_accuracy": bal(p),
                                   "agreement_with_fp32": float((p == ref).mean())}
            print(task, name, results[task][name], flush=True)
    (RESULTS / "calibration_selection.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
