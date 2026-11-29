"""Step 5: compress every model to int8 with ONNX Runtime static quantization.

Calibration: about 300 TRAINING images per model (never test images), drawn
with a fixed seed so each class gets the same number and, inside a class, the
source datasets are mixed like in training. They are run through the FP32
model and a histogram of every activation is recorded. Each activation's int8
range covers the central 99.9% of its values (Percentile calibration).

Why Percentile 99.9 and not ONNX Runtime's default (MinMax): MobileNetV3's
hard-swish activations have no upper bound, and MinMax stretches each range
to the single most extreme value seen in 300 images. Ranges came out up to 8x
wider than needed, leaving too few int8 steps for normal values; the brain
MRI model fell from 95% to 29% accuracy. Percentile 99.9 was chosen over
99.99 / 99.999 / MinMax by agreement with the FP32 model on VALIDATION images
(the test sets were not used for this choice).

Quantization settings:
  format       QDQ (QuantizeLinear / DequantizeLinear pairs), which ONNX Runtime
               on the CPU and ONNX Runtime Mobile run with int8 kernels
  weights      int8, symmetric, one scale per output channel
  activations  int8, asymmetric, one scale per tensor (--activations uint8 for
               x86 desktops: there, ONNX Runtime has no int8 kernel for signed
               depthwise convolutions and S8S8 runs slower than FP32)

Outputs per model:
  models/<task>/<task>_int8.onnx
  models/<task>/calibration_<source>.csv   the calibration images used

Usage (from the project folder):
  .venv\\Scripts\\python.exe scripts\\quantize.py [--tasks ...] [--source fp32 --target int8]
"""

import argparse
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,
                                      QuantType, quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

from common import MODELS, to_input
from pipeline import TASK_ORDER, OnnxModel, dataset_for, onnx_path
from tasks import TASKS, task_frame


def calibration_sample(task: str, n: int, seed: int = 0) -> pd.DataFrame:
    """About n training images: n/K per class; inside a class each source
    dataset gets a share proportional to sqrt(its size)."""
    classes = TASKS[task]["classes"]
    df = task_frame(task, "train")
    per_class = int(np.ceil(n / len(classes)))
    rng = np.random.default_rng(seed)
    parts = []
    for c in classes:
        d = df[df.target == c].reset_index(drop=True)
        counts = d.dataset.value_counts()
        share = np.sqrt(counts) / np.sqrt(counts).sum()
        w = d.dataset.map(share / counts).to_numpy(dtype=float)
        idx = rng.choice(len(d), size=min(per_class, len(d)), replace=False, p=w / w.sum())
        parts.append(d.iloc[np.sort(idx)])
    return pd.concat(parts).reset_index(drop=True)


class Reader(CalibrationDataReader):
    def __init__(self, images: np.ndarray):
        self.images = images
        self.rewind()

    def get_next(self):
        if self.i >= len(self.images):
            return None
        self.i += 1
        return {"image": self.images[self.i - 1:self.i]}

    def rewind(self):
        self.i = 0


CALIBRATION = dict(calibrate_method=CalibrationMethod.Percentile,
                   extra_options={"CalibPercentile": 99.9,
                                  # build histograms 50 images at a time (bounded memory)
                                  "CalibMaxIntermediateOutputs": 50})


def quantize(task: str, source: str, target: str, n: int,
             activation_type: QuantType = QuantType.QInt8):
    calib = calibration_sample(task, n)
    calib[["path", "dataset", "target"]].to_csv(MODELS / task / f"calibration_{source}.csv",
                                                index=False)
    ds = dataset_for(calib, task)
    images = to_input(torch.stack([ds[i][0] for i in range(len(ds))])).numpy()

    src, dst = onnx_path(task, source), onnx_path(task, target)
    with tempfile.TemporaryDirectory() as tmp:
        prep = Path(tmp) / "prep.onnx"
        # Shape inference + graph clean-up (e.g. folds BatchNorm into Conv) first,
        # as ONNX Runtime recommends before quantizing.
        quant_pre_process(str(src), str(prep))
        quantize_static(str(prep), str(dst), Reader(images),
                        quant_format=QuantFormat.QDQ, per_channel=True,
                        activation_type=activation_type, weight_type=QuantType.QInt8,
                        **CALIBRATION)
    OnnxModel(dst)(images[:2])  # loads and runs
    mb = lambda p: p.stat().st_size / 1024**2
    per_class = calib.target.value_counts().reindex(TASKS[task]["classes"]).to_dict()
    print(f"{task:11s} {len(calib)} calibration images {per_class}\n"
          f"{'':11s} {src.name} {mb(src):.1f} MB -> {dst.name} {mb(dst):.1f} MB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=TASK_ORDER, choices=TASK_ORDER)
    ap.add_argument("--source", default="fp32", help="fp32 or qat_fp32")
    ap.add_argument("--target", default="int8", help="int8 or qat_int8")
    ap.add_argument("--n", type=int, default=300, help="calibration images per model")
    ap.add_argument("--activations", choices=["int8", "uint8"], default="int8",
                    help="int8 (S8S8): ONNX Runtime's recommended format for phones (ARM, "
                         "XNNPACK). uint8 (U8S8): runs fully in int8 on x86 desktop CPUs.")
    args = ap.parse_args()
    act = QuantType.QInt8 if args.activations == "int8" else QuantType.QUInt8
    for task in args.tasks:
        quantize(task, args.source, args.target, args.n, act)


if __name__ == "__main__":
    main()
