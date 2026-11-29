"""Write the v2 report and the final v2 model files.

Reads (all in results/v2/): selection.json (choices made on validation images),
metrics_fp32*.json (v2, PyTorch FP32, with and without test-time augmentation),
metrics_v1.json (the v1 models on the same v2 test sets), metrics_fp32_onnx.json and
onnx_parity.json (the exported files), calibration.json.

Writes:
  models/final/<task>_fp32.onnx + .json   the v2 models the app ships; the .json gets
                                          the test accuracy and per-class sensitivity
  models/final/README.md
  models/final_v1/                        the v1 final models (moved from models/final once)
  results/v2/report.md                    the report
  results/v2/v1_vs_v2.png, skin_classes_v1_vs_v2.png

Usage (from the project folder):
  .venv\\Scripts\\python.exe scripts\\report_v2.py
"""

import json
import shutil

import numpy as np
import pandas as pd

from common import IMG_SIZE, MODELS, PROCESSED, RESIZE_SHORT, ROOT, load_manifest
from pipeline import INK2, MUTED, RESULTS, TASK_ORDER, TITLES, chart_style
from tasks import TASKS

FINAL = ROOT / "models" / "final"
FINAL_V1 = ROOT / "models" / "final_v1"
V2_COLOR, V1_COLOR = "#2a78d6", "#eb6834"


def load(name):
    p = RESULTS / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else {}


def metrics(run):
    return load(f"metrics_{run}")


def pct(x, d=1):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    if d == 1 and 0.995 <= x < 1:
        d = 2  # 99.96% must not read as a perfect 100.0%
    return f"{100 * x:.{d}f}%"


def ci(v):
    lo, hi = v
    return f"{100 * lo:.1f}–{100 * hi:.1f}"


def run_of(task, sel):
    tta = sel[task]["tta"]
    return "fp32" if tta == "none" else f"fp32_{tta}"


# ------------------------------------------------------------------ final models

def write_final(sel, v2):
    if not FINAL_V1.exists() and (FINAL / "skin_int8.onnx").exists():
        FINAL.rename(FINAL_V1)
        print(f"moved the v1 final models to {FINAL_V1}")
    FINAL.mkdir(parents=True, exist_ok=True)
    rows = []
    for task in TASK_ORDER:
        src = MODELS / task / f"{task}_fp32.onnx"
        shutil.copyfile(src, FINAL / src.name)
        meta = json.loads(src.with_suffix(".json").read_text())
        m = v2[task]
        meta.update({"version": "v2", "test_accuracy": m["accuracy"],
                     "test_balanced_accuracy": m["balanced_accuracy"],
                     "test_sensitivity": {c: v["sensitivity"] for c, v in m["per_class"].items()},
                     "test_note": f"PyTorch FP32 with tta={sel[task]['tta']} on {m['n']} test images"})
        (FINAL / src.with_suffix(".json").name).write_text(json.dumps(meta, indent=2))
        rows.append(f"| {TITLES[task]} | `{task}_fp32.onnx` | {meta['model']} | "
                    f"{src.stat().st_size / 1024**2:.0f} MB | {sel[task]['tta']} | "
                    f"{sel[task]['temperature']:.2f} | {pct(m['accuracy'])} | "
                    f"{pct(m['balanced_accuracy'])} |")
    (FINAL / "README.md").write_text(
        "# Final models, version 2\n\n"
        "Written by `scripts/report_v2.py`. Copied into the Android app at build time (as\n"
        "`<task>_v2.onnx`). The v1 models (MobileNetV3, int8) are in `../final_v1`.\n\n"
        "| Model | File | Backbone | Size | Test-time augmentation | Temperature | "
        "Test accuracy | Balanced accuracy |\n|---|---|---|---|---|---|---|---|\n"
        + "\n".join(rows) + "\n\n"
        f"Input: `image`, float32 [1, 3, {IMG_SIZE}, {IMG_SIZE}], RGB, NCHW. Preparation (see each "
        f".json): shrink to shorter side {RESIZE_SHORT} px with Lanczos if larger, save as JPEG "
        f"quality 95, enlarge to {RESIZE_SHORT} px with bilinear if smaller, centre crop "
        f"{IMG_SIZE}, then (pixel / 255 - mean) / std with ImageNet mean and std.\n\n"
        "Output: `logits`. With test-time augmentation `hflip`, also run the left-right mirror "
        "image (`flips4`: also upside down and both) and average the softmax outputs; then "
        "divide the log of the result (or the logits, without augmentation) by the temperature "
        "and apply softmax. The temperature only changes how confident the probabilities "
        "are, never the predicted class.\n")


# ------------------------------------------------------------------ charts

def chart_overview(v1, v2):
    plt = chart_style()
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    x = np.arange(len(TASK_ORDER))
    w = 0.36
    a = [v1[t]["balanced_accuracy"] for t in TASK_ORDER]
    b = [v2[t]["balanced_accuracy"] for t in TASK_ORDER]
    for off, vals, color, label in ((-w / 2, a, V1_COLOR, "v1 MobileNetV3 int8, 224 px"),
                                    (w / 2, b, V2_COLOR, "v2 FP32, 384 px")):
        bars = ax.bar(x + off, vals, w, color=color, label=label)
        for r, v in zip(bars, vals):
            ax.text(r.get_x() + r.get_width() / 2, v + 0.01, f"{100 * v:.1f}", ha="center",
                    va="bottom", fontsize=8, color=INK2)
    ax.set_xticks(x, [TITLES[t] for t in TASK_ORDER])
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.set_ylabel("balanced accuracy (test)")
    ax.set_title("v1 and v2 on the same v2 test sets")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "v1_vs_v2.png", dpi=160)
    plt.close(fig)


def chart_classes(task, v1, v2, path):
    plt = chart_style()
    classes = TASKS[task]["classes"]
    names = [TASKS[task]["names"][c] for c in classes]
    fig, ax = plt.subplots(figsize=(7.2, 0.45 * len(classes) + 1.4))
    y = np.arange(len(classes))
    h = 0.38
    a = [v1[task]["per_class"][c]["sensitivity"] for c in classes]
    b = [v2[task]["per_class"][c]["sensitivity"] for c in classes]
    ax.barh(y - h / 2, b, h, color=V2_COLOR, label="v2")
    ax.barh(y + h / 2, a, h, color=V1_COLOR, label="v1")
    for yy, v in zip(y, b):
        ax.text(v + 0.01, yy - h / 2, f"{100 * v:.0f}%", va="center", fontsize=7.5, color=INK2)
    for yy, v in zip(y, a):
        ax.text(v + 0.01, yy + h / 2, f"{100 * v:.0f}%", va="center", fontsize=7.5, color=MUTED)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.1)
    ax.set_xticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.set_xlabel("sensitivity (share of each class found), test set")
    ax.set_title(f"{TITLES[task]}: sensitivity per class, v2 and v1")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ------------------------------------------------------------------ report

def data_section(df):
    lines = ["## Data\n",
             "Images per source dataset and split, after duplicates were removed "
             "(`data/processed_v2/manifest.csv`):\n"]
    t = pd.crosstab(df.dataset, df.split).reindex(columns=["train", "val", "test"]).fillna(0).astype(int)
    t["total"] = t.sum(1)
    lines.append("| Dataset | Train | Val | Test | Total |\n|---|---|---|---|---|")
    for ds, r in t.iterrows():
        lines.append(f"| {ds} | {r.train:,} | {r.val:,} | {r.test:,} | {r.total:,} |")
    lines.append(f"| **all** | {t.train.sum():,} | {t.val.sum():,} | {t.test.sum():,} | {t.total.sum():,} |\n")
    dup = pd.read_csv(PROCESSED / "duplicates.csv")
    dropped = dup[dup.action == "dropped"]
    by = dropped.groupby("reason").size().sort_values(ascending=False)
    lines.append(f"Removed as copies or unreadable: {len(dropped):,} images "
                 f"(`data/processed_v2/duplicates.csv`):\n")
    for reason, n in by.items():
        lines.append(f"- {reason}: {n:,}")
    lines.append("")
    return lines


def model_section(task, v1, v2, sel):
    m, o = v2[task], v1[task]
    names = TASKS[task]["names"]
    out = [f"### {TITLES[task]}\n",
           f"v2: {m['n']:,} test images. Accuracy {pct(m['accuracy'])} (95% CI {ci(m['accuracy_ci95'])}), "
           f"balanced accuracy {pct(m['balanced_accuracy'])}, macro-F1 {m['macro_f1']:.3f}. "
           f"v1 on the same images: accuracy {pct(o['accuracy'])}, balanced accuracy "
           f"{pct(o['balanced_accuracy'])}.\n",
           "| Class | Test images | v2 sensitivity (95% CI) | v2 specificity | v2 AUROC | v1 sensitivity |",
           "|---|---|---|---|---|---|"]
    for c, v in m["per_class"].items():
        out.append(f"| {names[c]} | {v['n']:,} | {pct(v['sensitivity'])} ({ci(v['sensitivity_ci95'])}) | "
                   f"{pct(v['specificity'])} | {m['auroc'][c]:.3f} | "
                   f"{pct(o['per_class'][c]['sensitivity'])} |")
    out.append("")
    out.append("Accuracy per source dataset (test):\n")
    out.append("| Dataset | Images | v2 | v1 |\n|---|---|---|---|")
    for ds, v in m["by_dataset"].items():
        out.append(f"| {ds} | {v['n']:,} | {pct(v['accuracy'])} | {pct(o['by_dataset'][ds]['accuracy'])} |")
    out.append("")
    if task == "skin":
        out.append("Accuracy per Fitzpatrick skin type (PAD-UFES-20 test images, phone photos):\n")
        out.append("| Skin type | Images | v2 | v1 |\n|---|---|---|---|")
        for g, v in m["fitzpatrick_pad_ufes_20"].items():
            out.append(f"| {g} | {v['n']} | {pct(v['accuracy'])} | "
                       f"{pct(o['fitzpatrick_pad_ufes_20'][g]['accuracy'])} |")
        out.append("")
    if task == "chest_xray":
        out.append("Pneumonia against everything else (the question v1 answered):\n")
        out.append("| Test images | v2 sensitivity | v2 specificity | v2 AUROC | v1 sensitivity | v1 specificity |")
        out.append("|---|---|---|---|---|---|")
        for key, label in (("pneumonia_vs_rest", "all"),
                           ("pneumonia_vs_rest_chest_xray", "Kermany (children)"),
                           ("pneumonia_vs_rest_rsna_pneumonia", "RSNA (adults)")):
            a, b = m[key], o[key]
            out.append(f"| {label} ({a['n']:,}) | {pct(a['sensitivity'])} | {pct(a['specificity'])} | "
                       f"{a['auroc']:.3f} | {pct(b['sensitivity'])} | {pct(b['specificity'])} |")
        e, eo = m["external_covid19"], o["external_covid19"]
        out.append(f"\nOutside test: {e['n']:,} COVID-19 X-rays from the COVID-19 Radiography "
                   f"Database, never used to train the chest model. v2 called "
                   f"{pct(e['sensitivity'])} of them pneumonia (95% CI {ci(e['sensitivity_ci95'])}); "
                   f"all predictions: {', '.join(f'{TASKS[task]['names'][k]} {v:,}' for k, v in e['predicted'].items())}. "
                   f"v1: {pct(eo['sensitivity'])}.\n")
        out.append(
            "How to read this: v1 knew only two answers, so it called most abnormal adult X-rays "
            "pneumonia (high sensitivity, but specificity near 55% on RSNA). v2 has a third answer, "
            "other abnormality, and RSNA's two abnormal groups (lung opacity vs. abnormal without "
            "opacity) are hard to tell apart even for radiologists, so many adult pneumonia and "
            "COVID-19 images land in other abnormality. Both of those answers mean \"abnormal, see a "
            "doctor\"; the pneumonia-only score above is the strictest view of the v2 model.\n")
    out.append(f"Confusion matrix: `confusion_{task}_{run_of(task, sel)}.png`.\n")
    return out


def main():
    sel = load("selection")
    v2 = {t: metrics(run_of(t, sel))[t] for t in TASK_ORDER}
    v2_plain = metrics("fp32")  # no test-time augmentation, to compare with the ONNX run
    v1 = metrics("v1")
    onnx = metrics("fp32_onnx")
    parity = load("onnx_parity")
    write_final(sel, v2)
    chart_overview(v1, v2)
    chart_classes("skin", v1, v2, RESULTS / "skin_classes_v1_vs_v2.png")

    df = load_manifest()
    L = ["# Biomedical ML: version 2 report (quality-first rebuild)\n",
         "Version 2 rebuilds all four models for the best results on one phone (Samsung "
         "Galaxy S24 Ultra) instead of for size: ImageNet-22k pretrained backbones at "
         f"{IMG_SIZE} x {IMG_SIZE} px instead of MobileNetV3 at 224, full FP32 on the phone "
         "instead of int8, seven more datasets, near-duplicate removal across datasets, a "
         "third chest class, and calibrated probabilities. Everything that was chosen "
         "(backbone, test-time augmentation, temperature, the best epoch) was chosen on "
         "validation images; the test images were only used for the numbers below.\n",
         "## Results at a glance\n",
         "Both versions scored on the same v2 test sets. v1 = the v1 FP32 PyTorch weights with "
         "v1's own 224 px preparation; the int8 files v1 shipped scored 0.5 to 2.6 points "
         "lower than these weights on the v1 test sets (`results/optimization_report.md`).\n",
         "| Model | Test images | v1 accuracy | v2 accuracy | v1 balanced accuracy | v2 balanced accuracy |",
         "|---|---|---|---|---|---|"]
    for t in TASK_ORDER:
        L.append(f"| {TITLES[t]} | {v2[t]['n']:,} | {pct(v1[t]['accuracy'])} | {pct(v2[t]['accuracy'])} | "
                 f"{pct(v1[t]['balanced_accuracy'])} | {pct(v2[t]['balanced_accuracy'])} |")
    L += ["", "![v1 and v2](v1_vs_v2.png)\n"]
    L += data_section(df)

    L += ["## Choices made on validation images\n"]
    if "backbone" in sel:
        b = sel["backbone"]
        L.append("Backbone, tried on the skin model (the hardest task), validation balanced accuracy: "
                 + ", ".join(f"{k} {pct(v)}" for k, v in b["candidates"].items())
                 + f". Chosen: **{b['chosen']}**, used for all four models.\n")
    L.append("| Model | Validation balanced accuracy: none / hflip / flips4 | Test-time augmentation | Temperature |")
    L.append("|---|---|---|---|")
    for t in TASK_ORDER:
        s = sel[t]
        scores = " / ".join(pct(s["val_balanced_accuracy"].get(k), 2)
                            for k in ("none", "hflip", "flips4") if k in s["val_balanced_accuracy"])
        L.append(f"| {TITLES[t]} | {scores} | {s['tta']} | {s['temperature']:.2f} |")
    L.append("\nTest-time augmentation is used only where it raised validation balanced accuracy; "
             "it costs one extra model run per view on the phone. The temperature (fitted on "
             "validation images) makes the probabilities honest without changing any prediction.\n")

    L += ["## Results per model (test set, v2 with its chosen test-time augmentation)\n"]
    for t in TASK_ORDER:
        L += model_section(t, v1, v2, sel)
    L += ["![skin classes](skin_classes_v1_vs_v2.png)\n"]

    L += ["## Calibration\n",
          "Expected calibration error (ECE: average gap between how confident the model is and "
          "how often it is right; 0 is perfect), test set:\n",
          "| Model | v2 raw | v2 calibrated | v1 |", "|---|---|---|---|"]
    for t in TASK_ORDER:
        m = v2[t]
        L.append(f"| {TITLES[t]} | {m['ece']:.3f} | {m.get('ece_calibrated', float('nan')):.3f} | "
                 f"{v1[t]['ece']:.3f} |")
    L.append("")

    L += ["## Export check\n",
          "Each model was exported to one ONNX file and compared with PyTorch on 100 test "
          "images; then the ONNX file itself was scored on the whole test set on the CPU "
          "(without test-time augmentation; compare with PyTorch without it):\n",
          "| Model | Max logit difference (100 images) | Same prediction | ONNX test accuracy | PyTorch test accuracy |",
          "|---|---|---|---|---|"]
    for t in TASK_ORDER:
        p = parity.get(f"{t}_fp32", {})
        L.append(f"| {TITLES[t]} | {p.get('max_abs_logit_diff', float('nan')):.1e} | "
                 f"{p.get('same_prediction', '–')}/{p.get('images', '–')} | "
                 f"{pct(onnx.get(t, {}).get('accuracy'), 2)} | {pct(v2_plain.get(t, {}).get('accuracy'), 2)} |")
    L.append("")
    (RESULTS / "report.md").write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {RESULTS / 'report.md'}")


if __name__ == "__main__":
    main()
