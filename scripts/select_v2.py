"""Choose, on VALIDATION images only, what each v2 model ships with.

  backbone   skin was trained with two backbones (models/v2/skin/<name>.pt); the
             one with the higher validation balanced accuracy is copied to
             best.pt and used for every model (run with --backbone first)
  tta        test-time augmentation (none / hflip / flips4 for skin) is used
             only if it raises validation balanced accuracy; it costs 2-4x the
             phone time
  temperature  fitted by evaluate.py --split val for the chosen tta

Writes results/v2/selection.json, read by export_onnx.py and the report.

Usage (from the project folder):
  .venv\\Scripts\\python.exe scripts\\select_v2.py --backbone convnext_t effv2s
  .venv\\Scripts\\python.exe scripts\\select_v2.py
"""

import argparse
import json
import shutil

from common import MODELS
from pipeline import RESULTS, TASK_ORDER


def load(name):
    p = RESULTS / f"metrics_{name}.json"
    return json.loads(p.read_text()) if p.exists() else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", nargs="+", help="skin checkpoint names to compare")
    args = ap.parse_args()
    out_path = RESULTS / "selection.json"
    sel = json.loads(out_path.read_text()) if out_path.exists() else {}

    if args.backbone:
        scores = {n: load(f"fp32_{n}_val")["skin"]["balanced_accuracy"] for n in args.backbone}
        for n, s in scores.items():
            print(f"skin, {n}: validation balanced accuracy {s:.4f}")
        win = max(scores, key=scores.get)
        shutil.copyfile(MODELS / "skin" / f"{win}.pt", MODELS / "skin" / "best.pt")
        sel["backbone"] = {"candidates": scores, "chosen": win}
        print(f"chosen: {win} (copied to models/v2/skin/best.pt)")
        out_path.write_text(json.dumps(sel, indent=2))
        return

    cal = json.loads((RESULTS / "calibration.json").read_text())
    for task in TASK_ORDER:
        options = {"none": load("fp32_val"), "hflip": load("fp32_hflip_val"),
                   "flips4": load("fp32_flips4_val")}
        scores = {k: v[task]["balanced_accuracy"] for k, v in options.items() if task in v}
        best = max(scores, key=lambda k: (round(scores[k], 4), k == "none"))
        # TTA must actually help: ties (to 4 decimals) go to no TTA
        if scores[best] <= scores["none"]:
            best = "none"
        sel[task] = {"tta": best, "val_balanced_accuracy": scores,
                     "temperature": cal[f"{task}:{best}"]}
        print(f"{task:11s} " + "  ".join(f"{k} {v:.4f}" for k, v in scores.items())
              + f"  -> tta {best}, temperature {cal[f'{task}:{best}']:.3f}")
    out_path.write_text(json.dumps(sel, indent=2))
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
