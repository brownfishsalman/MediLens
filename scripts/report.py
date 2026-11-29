"""Steps 7 and 9: compare FP32 / int8 / QAT int8, flag drops, draw charts,
write results/optimization_report.md and copy the final models to models/final/.

Reads (written by the other scripts):
  results/metrics_<variant>.json  evaluate.py
  results/onnx_parity.json        export_onnx.py / qat.py
  results/benchmark.json          benchmark.py
  models/<task>/history.json      train_specialist.py (router: metrics.json)

A class is FLAGGED when its int8 sensitivity is more than 2 percentage points
below FP32; a model NEEDS QAT when its overall accuracy drops more than 2
points or any class is flagged.

Which int8 model is shipped is decided on VALIDATION images, never on the test
sets: among the int8 candidates of a model (PTQ, QAT, QAT + distillation), the
one whose top class agrees most with the FP32 model, averaged over classes
(results/predictions/<model>_<variant>_val.csv from evaluate.py --split val).

Usage (from the project folder):
  .venv\\Scripts\\python.exe scripts\\report.py
"""

import json
import shutil

import numpy as np

from common import MODELS
from pipeline import (INK, INK2, INT8_CANDIDATES, MUTED, GRID, RESULTS, SERIES, SERIES_LABEL,
                      TASK_ORDER, TITLES, chart_style, onnx_path)
from tasks import TASKS

LIMIT = 0.02  # 2 percentage points
CRITICAL = "#d03b3b"


def load(name):
    p = RESULTS / name
    return json.loads(p.read_text()) if p.exists() else {}


def pct(x, d=1):
    return "n/a" if x is None or x != x else f"{100 * x:.{d}f}%"


def pp(x):
    return "n/a" if x is None or x != x else f"{100 * x:+.1f}"


def drops(ref: dict, new: dict, task: str) -> dict:
    """Changes new - ref: overall accuracy and per-class sensitivity, plus flags."""
    out = {"accuracy": new["accuracy"] - ref["accuracy"], "classes": {}, "flagged": []}
    for c in TASKS[task]["classes"]:
        r, n = ref["per_class"][c], new["per_class"][c]
        d = n["sensitivity"] - r["sensitivity"]
        out["classes"][c] = {"delta": d, "images": n["tp"] - r["tp"], "n": r["n"]}
        if d < -LIMIT:
            out["flagged"].append(c)
    out["needs_qat"] = out["accuracy"] < -LIMIT or bool(out["flagged"])
    return out


def changed_predictions(task: str, a: str, b: str):
    import pandas as pd
    pa = RESULTS / "predictions" / f"{task}_{a}.csv"
    pb = RESULTS / "predictions" / f"{task}_{b}.csv"
    if not (pa.exists() and pb.exists()):
        return None
    x, y = pd.read_csv(pa), pd.read_csv(pb)
    return int((x.pred != y.pred).sum()), len(x)


# ------------------------------------------------------------------ charts

def comparison_chart(metrics: dict, path):
    """One row per model. Left: per-class sensitivity (and overall accuracy) for
    each variant. Right: change versus FP32 in percentage points, with the
    -2 point flag line."""
    plt = chart_style()
    variants = [v for v in ["fp32"] + INT8_CANDIDATES if metrics.get(v)]
    heights = [len(TASKS[t]["classes"]) + 1.6 for t in TASK_ORDER]
    fig, axes = plt.subplots(len(TASK_ORDER), 2, figsize=(10, 0.46 * sum(heights) + 1.2),
                             gridspec_kw={"height_ratios": heights, "width_ratios": [1.25, 1]})
    for row, task in enumerate(TASK_ORDER):
        classes = TASKS[task]["classes"]
        labels = ["overall accuracy"] + [TASKS[task]["names"][c] for c in classes]
        y = np.arange(len(labels))[::-1].astype(float)
        axl, axr = axes[row]
        offsets = np.linspace(-0.24, 0.24, len(variants))
        for off, v in zip(offsets, variants):
            m = metrics[v].get(task)
            if not m:
                continue
            vals = [m["accuracy"]] + [m["per_class"][c]["sensitivity"] for c in classes]
            axl.scatter(np.array(vals) * 100, y + off, s=26, color=SERIES[v],
                        edgecolors="#fcfcfb", linewidths=1.2, zorder=3, label=SERIES_LABEL[v])
        axl.set_yticks(y, labels)
        lo = min(min([metrics[v][task]["accuracy"]] +
                     [metrics[v][task]["per_class"][c]["sensitivity"] for c in classes])
                 for v in variants if metrics[v].get(task)) * 100
        axl.set_xlim(max(0, np.floor(lo / 5) * 5 - 2), 100.5)
        axl.grid(axis="x")
        axl.set_axisbelow(True)
        axl.set_title(f"{TITLES[task]} - sensitivity per class (%)")
        axl.tick_params(axis="y", length=0)
        axl.spines["left"].set_visible(False)

        ref = metrics["fp32"][task]
        dvars = [v for v in variants[1:] if metrics[v].get(task)]
        # bars stacked in the same order as the dots on the left, with a small
        # surface gap between neighbours
        pitch = 0.75 / max(len(dvars), 2)
        doffs = [(i - (len(dvars) - 1) / 2) * pitch for i in range(len(dvars))]
        for off, v in zip(doffs, dvars):
            m = metrics[v][task]
            d = drops(ref, m, task)
            vals = [d["accuracy"]] + [d["classes"][c]["delta"] for c in classes]
            axr.barh(y + off, np.array(vals) * 100, height=pitch - 0.05, color=SERIES[v],
                     label=SERIES_LABEL[v], zorder=3)
            for yy, val, c in zip(y + off, vals, [None] + classes):
                flagged = (c is None and val < -LIMIT) or (c in d["flagged"])
                if flagged:
                    imgs = d["classes"][c]["images"] if c else None
                    txt = f"{100 * val:+.1f} pp" + (f" ({imgs:+d} img)" if c else "")
                    axr.text(100 * val - 0.3, yy, txt, ha="right", va="center", fontsize=7,
                             color=INK)
        axr.axvline(0, color=MUTED, linewidth=0.8, zorder=2)
        axr.axvline(-LIMIT * 100, color=CRITICAL, linewidth=1.0, zorder=2)
        span = max([abs(v) for v in axr.get_xlim()] + [4])
        axr.set_xlim(-span - 3, max(2.5, span * 0.4))
        axr.set_yticks(y, [""] * len(y))
        axr.set_ylim(axl.get_ylim()[0], y.max() + 1.2)
        axl.set_ylim(axr.get_ylim())
        axr.grid(axis="x")
        axr.set_axisbelow(True)
        axr.tick_params(axis="y", length=0)
        axr.spines["left"].set_visible(False)
        axr.set_title("change vs FP32 (pp); red line = -2 pp flag")
    legend = {}  # every series that appears in any panel, in first-seen order
    for ax in axes[:, 0]:
        for h, lbl in zip(*ax.get_legend_handles_labels()):
            legend.setdefault(lbl, h)
    fig.legend(list(legend.values()), list(legend), loc="upper right", ncol=len(legend),
               bbox_to_anchor=(0.99, 0.995))
    fig.suptitle("FP32 vs int8 on the held-out test sets", x=0.01, ha="left",
                 fontsize=12, fontweight="semibold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def paired(task: str, a: str, b: str, cls: str | None = None):
    """Test images (of class `cls`, or all) that variant a got right and b got
    wrong ('lost') and the reverse ('gained'), with an exact McNemar p-value:
    the chance of a split at least this lopsided if a and b were equally good."""
    import pandas as pd
    from scipy.stats import binomtest
    pa = pd.read_csv(RESULTS / "predictions" / f"{task}_{a}.csv")
    pb = pd.read_csv(RESULTS / "predictions" / f"{task}_{b}.csv")
    m = (pa.target == cls) if cls else np.ones(len(pa), bool)
    ra, rb = (pa.pred == pa.target), (pb.pred == pb.target)
    lost, gained = int((ra & ~rb & m).sum()), int((~ra & rb & m).sum())
    p = binomtest(lost, lost + gained, 0.5).pvalue if lost + gained else 1.0
    return lost, gained, float(p)


def size_speed_chart(bench: dict, chosen: dict, path):
    """Two panels on separate axes: file size and 1-thread CPU time, FP32 vs the
    shipped int8 model in the phone format (S8S8) and the x86 format (U8S8)."""
    plt = chart_style()
    series = [("FP32", SERIES["fp32"], lambda t: "fp32"),
              ("int8, phone format (S8S8)", SERIES["int8"], lambda t: chosen[t]),
              ("int8, x86 format (U8S8)", "#6250d6", lambda t: chosen[t] + "_u8")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    x = np.arange(len(TASK_ORDER))
    w = 0.8 / len(series)
    for i, (label, color, kind) in enumerate(series):
        sizes = [bench.get(f"{t}_{kind(t)}", {}).get("size_mb", np.nan) for t in TASK_ORDER]
        times = [bench.get(f"{t}_{kind(t)}", {}).get("threads_1", {}).get("median_ms", np.nan)
                 for t in TASK_ORDER]
        xs = x - 0.4 + w / 2 + i * w
        a1.bar(xs, sizes, width=w - 0.03, color=color, label=label, zorder=3)
        a2.bar(xs, times, width=w - 0.03, color=color, label=label, zorder=3)
        for xx, s, t in zip(xs, sizes, times):
            if s == s:
                a1.text(xx, s, f"{s:.1f}", ha="center", va="bottom", fontsize=7.5, color=INK2)
            if t == t:
                a2.text(xx, t, f"{t:.1f}", ha="center", va="bottom", fontsize=7.5, color=INK2)
    for ax, title in ((a1, "File size (MB)"), (a2, "CPU time per image, 1 thread (ms, median)")):
        ax.set_xticks(x, [TITLES[t] for t in TASK_ORDER])
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0)
        ax.set_title(title)
    a1.set_ylim(0, 21)
    a2.set_ylim(0, max(bench[k]["threads_1"]["median_ms"] for k in bench
                       if not k.startswith("_")) * 1.25)
    handles, labels = a1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ------------------------------------------------------------------ markdown

def per_class_table(task, m):
    rows = ["| Class | Test images | Sensitivity (95% CI) | Specificity |", "|---|---:|---|---:|"]
    for c in TASKS[task]["classes"]:
        v = m["per_class"][c]
        lo, hi = v["sensitivity_ci95"]
        rows.append(f"| {TASKS[task]['names'][c]} | {v['n']} | {pct(v['sensitivity'])} "
                    f"({pct(lo)}-{pct(hi)}) | {pct(v['specificity'])} |")
    return "\n".join(rows)


def group_table(groups: dict, title: str):
    rows = [f"| {title} | Test images | Accuracy (95% CI) |", "|---|---:|---|"]
    for g, v in groups.items():
        lo, hi = v["ci95"]
        rows.append(f"| {g} | {v['n']} | {pct(v['accuracy'])} ({pct(lo)}-{pct(hi)}) |")
    return "\n".join(rows)


def comparison_table(task, metrics, bench):
    variants = [v for v in ["fp32"] + INT8_CANDIDATES if metrics.get(v, {}).get(task)]
    head = "| | " + " | ".join(SERIES_LABEL[v] for v in variants) + " |"
    rows = [head, "|---|" + "---:|" * len(variants)]
    ref = metrics["fp32"][task]
    ds = {v: drops(ref, metrics[v][task], task) for v in variants if v != "fp32"}

    def cell(v, value, delta=None, flag=False):
        s = pct(value)
        if v != "fp32" and delta is not None:
            s += f" ({pp(delta)})"
        return f"**{s}** ⚠" if flag else s

    rows.append("| Overall accuracy | " + " | ".join(
        cell(v, metrics[v][task]["accuracy"], ds[v]["accuracy"] if v in ds else None,
             v in ds and ds[v]["accuracy"] < -LIMIT) for v in variants) + " |")
    for c in TASKS[task]["classes"]:
        n = ref["per_class"][c]["n"]
        rows.append(f"| Sensitivity: {TASKS[task]['names'][c]} (n={n}) | " + " | ".join(
            cell(v, metrics[v][task]["per_class"][c]["sensitivity"],
                 ds[v]["classes"][c]["delta"] if v in ds else None,
                 v in ds and c in ds[v]["flagged"]) for v in variants) + " |")
    kind = {v: v for v in variants}
    for label, key in (("File size", "size_mb"),):
        rows.append(f"| {label} | " + " | ".join(
            f"{bench[f'{task}_{kind[v]}'][key]:.1f} MB" if f"{task}_{kind[v]}" in bench else "n/a"
            for v in variants) + " |")
    for th in (1, 4):
        rows.append(f"| CPU time, {th} thread{'s' if th > 1 else ''} (median) | " + " | ".join(
            f"{bench[f'{task}_{kind[v]}'][f'threads_{th}']['median_ms']:.2f} ms"
            if f"{task}_{kind[v]}" in bench else "n/a" for v in variants) + " |")
    rows.append("| CPU time, 1 thread, x86 format (U8S8) | " + " | ".join(
        "-" if v == "fp32" else
        (f"{bench[f'{task}_{v}_u8']['threads_1']['median_ms']:.2f} ms"
         if f"{task}_{v}_u8" in bench else "not built") for v in variants) + " |")
    return "\n".join(rows), ds


HOW = {"int8": "ONNX Runtime static quantization (QDQ), post-training",
       "qat_int8": "QAT fine-tuning + ONNX Runtime static quantization (QDQ)",
       "qat2_int8": "QAT with distillation from the FP32 model + ONNX Runtime static "
                    "quantization (QDQ)"}
SHORT = {"int8": "PTQ", "qat_int8": "QAT", "qat2_int8": "QAT + distillation"}


def validation_fidelity(task: str, variant: str):
    """How closely an int8 model follows the FP32 model on the VALIDATION images:
    share of images with the same top class, averaged over the true classes,
    and the worst per-class sensitivity change. None if not scored on val."""
    import pandas as pd
    fa = RESULTS / "predictions" / f"{task}_fp32_val.csv"
    fb = RESULTS / "predictions" / f"{task}_{variant}_val.csv"
    if not (fa.exists() and fb.exists()):
        return None
    a, b = pd.read_csv(fa), pd.read_csv(fb)
    agree = (a.pred == b.pred).groupby(a.target).mean()
    sens_a = (a.pred == a.target).groupby(a.target).mean()
    sens_b = (b.pred == b.target).groupby(b.target).mean()
    return {"class_balanced_agreement": float(agree.mean()),
            "worst_sensitivity_change": float((sens_b - sens_a).min()),
            "accuracy_change": float((b.pred == b.target).mean() - (a.pred == a.target).mean())}


def choose_shipped(task: str):
    """The rule fixed before the test results were seen: highest class-balanced
    agreement with FP32 on validation images (ties keep the simpler model)."""
    scores = {v: validation_fidelity(task, v) for v in INT8_CANDIDATES}
    scores = {v: s for v, s in scores.items() if s is not None}
    if not scores:
        return "int8", scores
    best = max(scores, key=lambda v: (round(scores[v]["class_balanced_agreement"], 6),
                                      -INT8_CANDIDATES.index(v)))
    return best, scores


def copy_final(metrics, chosen):
    final = MODELS / "final"
    final.mkdir(parents=True, exist_ok=True)
    for task in TASK_ORDER:
        v8 = chosen[task]
        how = HOW[v8]
        files = ((onnx_path(task, "fp32"), f"{task}_fp32.onnx", "fp32", None),
                 (onnx_path(task, v8), f"{task}_int8.onnx", v8,
                  how + "; int8 activations (S8S8): phone format"),
                 (onnx_path(task, v8 + "_u8"), f"{task}_int8_x86.onnx", v8 + "_u8",
                  how + "; uint8 activations (U8S8): x86 desktop format"))
        for src, dst_name, variant, quant in files:
            if not src.exists():
                continue
            shutil.copy2(src, final / dst_name)
            meta = json.loads(onnx_path(task, "fp32").with_suffix(".json").read_text())
            meta["precision"] = "int8" if "int8" in variant else "float32"
            meta["quantization"] = quant
            m = metrics.get(variant, {}).get(task)
            if m:
                meta["test_accuracy"] = m["accuracy"]
                meta["test_sensitivity"] = {c: v["sensitivity"] for c, v in m["per_class"].items()}
            (final / dst_name).with_suffix(".json").write_text(json.dumps(meta, indent=2))
    origin = "\n".join(f"- {TITLES[t]}: {HOW[chosen[t]]}" for t in TASK_ORDER)
    (final / "README.md").write_text(FINAL_README.replace("{ORIGIN}", origin),
                                     encoding="utf-8")


FINAL_README = """# Final models

One set per model (router, skin, chest_xray, brain_mri). Each `.onnx` has a
`.json` next to it with the class names, the exact preprocessing, and its
test-set scores.

| File | Use it for |
|---|---|
| `<model>_int8.onnx` | **The phone app.** int8 with signed activations (S8S8), the format ONNX Runtime recommends for ARM phones (CPU and XNNPACK). 4.4 MB. |
| `<model>_int8_x86.onnx` | Running on a Windows/Linux x86 PC. Same model with unsigned activations (U8S8); on x86, ONNX Runtime has no int8 kernel for signed depthwise convolutions, so the S8S8 file runs slower than FP32 there. Same accuracy. |
| `<model>_fp32.onnx` | Reference / debugging. Full precision, 16.3 MB. |

Where each int8 file comes from (chosen on validation images, see the report):

{ORIGIN}

See `results/optimization_report.md` for all measurements. Time the int8 and
FP32 files on the target phone before choosing: desktop timings do not transfer.

Input: `image`, float32 [1, 3, 224, 224], RGB, NCHW: resize the shorter side
to 256 px, centre-crop 224 x 224, divide by 255, subtract mean
(0.485, 0.456, 0.406), divide by std (0.229, 0.224, 0.225).
Output: `logits`; apply softmax for probabilities.

Not validated for clinical use.
"""


def main():
    names = ["fp32", "fp32_onnx", "int8", "int8_u8", "int8_minmax"]
    for v in INT8_CANDIDATES[1:]:
        names += [v, v.replace("int8", "fp32_onnx"), v + "_u8"]
    metrics = {v: load(f"metrics_{v}.json") for v in names}
    parity, bench = load("onnx_parity.json"), load("benchmark.json")

    comparison_chart(metrics, RESULTS / "fp32_vs_int8.png")

    decisions, chosen = {}, {}
    for task in TASK_ORDER:
        d = {"ptq": drops(metrics["fp32"][task], metrics["int8"][task], task)}
        for v, key in (("qat_int8", "qat"), ("qat2_int8", "qat2")):
            d[key] = (drops(metrics["fp32"][task], metrics[v][task], task)
                      if metrics[v].get(task) else None)
        chosen[task], d["validation"] = choose_shipped(task)
        d["shipped"] = chosen[task]
        decisions[task] = d
    copy_final(metrics, chosen)
    if bench:
        size_speed_chart(bench, chosen, RESULTS / "size_and_speed.png")
    summary = {t: {"needs_qat_after_ptq": d["ptq"]["needs_qat"],
                   "test_flags": {k: (d[k]["flagged"] + (["overall"] if d[k]["accuracy"] < -LIMIT
                                                         else [])) if d[k] else None
                                  for k in ("ptq", "qat", "qat2")},
                   "validation": d["validation"], "shipped": chosen[t]}
               for t, d in decisions.items()}
    (RESULTS / "decisions.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    # The narrative report is assembled by write_report() in report_text.py so the
    # numbers above can be checked before the prose is written.
    from report_text import write_report
    write_report(metrics, parity, bench, decisions, chosen,
                 {t: comparison_table(t, metrics, bench)[0] for t in TASK_ORDER},
                 per_class_table, group_table, changed_predictions)


if __name__ == "__main__":
    main()
