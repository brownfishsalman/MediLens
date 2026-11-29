"""Step 7: file size and CPU inference time of every ONNX model.

Each model runs one real, preprocessed test image 300 times (after 30 warm-up
runs) in ONNX Runtime on the CPU, once limited to 1 thread (closest to one
phone core) and once with 4 threads. Reported: median and 90th-percentile
milliseconds per image. Run it while nothing else is using the CPU.

Output: results/benchmark.json

Usage (from the project folder):
  .venv\\Scripts\\python.exe scripts\\benchmark.py [--kinds fp32 int8 qat_int8]
"""

import argparse
import json
import platform
import time

import numpy as np
import onnxruntime as ort

from common import to_input
from pipeline import RESULTS, TASK_ORDER, OnnxModel, dataset_for, onnx_path
from tasks import task_frame

WARMUP, RUNS = 30, 300


def time_model(path, x: np.ndarray, threads: int) -> dict:
    model = OnnxModel(path, threads=threads)
    for _ in range(WARMUP):
        model.sess.run(None, {"image": x})
    t = []
    for _ in range(RUNS):
        t0 = time.perf_counter()
        model.sess.run(None, {"image": x})
        t.append((time.perf_counter() - t0) * 1000)
    return {"median_ms": float(np.median(t)), "p90_ms": float(np.percentile(t, 90))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", nargs="+", default=["fp32", "int8", "qat_int8"])
    ap.add_argument("--threads", nargs="+", type=int, default=[1, 4])
    args = ap.parse_args()

    out = RESULTS / "benchmark.json"
    results = json.loads(out.read_text()) if out.exists() else {}
    results["_machine"] = {"cpu": platform.processor(), "onnxruntime": ort.__version__,
                           "runs": RUNS, "warmup": WARMUP}
    for task in TASK_ORDER:
        df = task_frame(task, "test").iloc[:1]
        x = to_input(dataset_for(df, task)[0][0].unsqueeze(0)).numpy()
        for kind in args.kinds:
            path = onnx_path(task, kind)
            if not path.exists():
                continue
            r = {"size_mb": path.stat().st_size / 1024**2}
            for th in args.threads:
                r[f"threads_{th}"] = time_model(path, x, th)
            results[f"{task}_{kind}"] = r
            print(f"{task:11s} {kind:9s} {r['size_mb']:5.1f} MB  " + "  ".join(
                f"{th} thread{'s' if th > 1 else ''}: {r[f'threads_{th}']['median_ms']:.2f} ms"
                for th in args.threads), flush=True)
            out.write_text(json.dumps(results, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
