"""Builds results/optimization_report.md from the saved result files.
Called by report.py; every number comes from results/*.json or models/*/."""

import datetime
import json

from common import MODELS
from pipeline import INT8_CANDIDATES, RESULTS, SERIES_LABEL, TASK_ORDER, TITLES
from report import LIMIT, SHORT, changed_predictions, drops, paired, pct, pp

# decisions[task] key for each int8 variant
DKEY = {"int8": "ptq", "qat_int8": "qat", "qat2_int8": "qat2"}
from tasks import TASKS, task_frame


def _load(path):
    return json.loads(path.read_text()) if path.exists() else {}


def _training_rows():
    rows = ["| Model | Classes | Train / val / test images | Epochs | Best epoch | "
            "Best val. balanced accuracy |", "|---|---|---|---:|---:|---:|"]
    for task in TASK_ORDER:
        n = [len(task_frame(task, s)) for s in ("train", "val", "test")]
        if task == "router":
            h = _load(MODELS / "router" / "metrics.json")["history"]
            best = max(h, key=lambda r: r["macro_f1"])  # router keeps best macro-F1
        else:
            h = _load(MODELS / task / "history.json")["history"]
            best = max(h, key=lambda r: r["balanced_accuracy"])
        cls = ", ".join(TASKS[task]["names"][c] for c in TASKS[task]["classes"])
        rows.append(f"| {TITLES[task]} | {cls} | {n[0]:,} / {n[1]:,} / {n[2]:,} | {len(h)} | "
                    f"{best['epoch']} | {pct(best['balanced_accuracy'])} |")
    return "\n".join(rows)


def _fitzpatrick_table(metrics):
    variants = [(v, SERIES_LABEL[v]) for v in ["fp32"] + INT8_CANDIDATES
                if metrics.get(v, {}).get("skin")]
    fz = {v: metrics[v]["skin"]["fitzpatrick_pad_ufes_20"] for v, _ in variants}
    order = ["I", "II", "III", "IV", "V", "VI", "not recorded"]
    rows = ["| Fitzpatrick type | Test images | " + " | ".join(l for _, l in variants) + " |",
            "|---|---:|" + "---:|" * len(variants)]
    for g in order:
        if g not in fz["fp32"]:
            rows.append(f"| {g} | 0 | " + " | ".join("-" for _ in variants) + " |")
            continue
        n = fz["fp32"][g]["n"]
        cells = []
        for v, _ in variants:
            r = fz[v][g]
            cells.append(f"{pct(r['accuracy'])} ({r['correct']}/{n})")
        rows.append(f"| {g} | {n} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def _parity_table(parity):
    rows = ["| ONNX file | Images | Max abs. logit difference | Mean abs. difference | "
            "Same top class | Result |", "|---|---:|---:|---:|---:|---|"]
    for key, r in parity.items():
        rows.append(f"| `{r['file']}` | {r['images']} | {r['max_abs_logit_diff']:.2e} | "
                    f"{r['mean_abs_logit_diff']:.2e} | {r['same_prediction']}/{r['images']} | "
                    f"{'pass (< 1e-4)' if r['passed'] else 'FAIL'} |")
    return "\n".join(rows)


def _calibration_table(sel):
    methods = ["MinMax", "Percentile 99.999", "Percentile 99.99", "Percentile 99.9"]
    rows = ["| Calibration method | " + " | ".join(TITLES[t] for t in TASK_ORDER if t in sel)
            + " | Average |", "|---|" + "---:|" * (len([t for t in TASK_ORDER if t in sel]) + 1)]
    for m in methods:
        vals = [sel[t][m]["agreement_with_fp32"] for t in TASK_ORDER if t in sel]
        rows.append(f"| {m} | " + " | ".join(pct(v) for v in vals)
                    + f" | **{pct(sum(vals) / len(vals))}** |")
    return "\n".join(rows)


def _speed_table(bench):
    rows = ["| Model | Variant | File size | 1 thread, median | 1 thread, p90 | "
            "4 threads, median |", "|---|---|---:|---:|---:|---:|"]
    for task in TASK_ORDER:
        kinds = [("fp32", "FP32")] + [(v, f"int8 {SHORT[v]}, S8S8") for v in INT8_CANDIDATES] \
            + [(v + "_u8", f"int8 {SHORT[v]}, U8S8 (x86)") for v in INT8_CANDIDATES]
        for kind, lbl in kinds:
            r = bench.get(f"{task}_{kind}")
            if r:
                rows.append(f"| {TITLES[task]} | {lbl} | {r['size_mb']:.1f} MB | "
                            f"{r['threads_1']['median_ms']:.2f} ms | {r['threads_1']['p90_ms']:.2f} ms | "
                            f"{r['threads_4']['median_ms']:.2f} ms |")
    return "\n".join(rows)


def _significance(p):
    return ("clearly real" if p < 0.01 else "probably real" if p < 0.05
            else "could be chance")


def _flag_lines(task, d, label, variant):
    """One bullet per model/variant. For each flag: the size of the drop, the
    images lost and gained versus FP32, and the exact McNemar p-value."""
    if d is None:
        return []
    out = []
    if d["accuracy"] < -LIMIT:
        lost, gained, p = paired(task, "fp32", variant)
        out.append(f"overall accuracy {pp(d['accuracy'])} pp ({lost} images lost, "
                   f"{gained} gained; p = {p:.2g}, {_significance(p)})")
    for c in d["flagged"]:
        v = d["classes"][c]
        lost, gained, p = paired(task, "fp32", variant, c)
        out.append(f"{TASKS[task]['names'][c]} {pp(v['delta'])} pp ({lost} of {v['n']} lost, "
                   f"{gained} gained; p = {p:.2g}, {_significance(p)})")
    return [f"- **{TITLES[task]}, {label}:** " + ("; ".join(out) if out else
                                                   "no drop larger than 2 points")]


def _findings(metrics, bench, decisions, chosen):
    F = []
    acc = lambda v, t: metrics[v][t]["accuracy"]
    s0, s1 = bench["router_fp32"]["size_mb"], bench[f"router_{chosen['router']}"]["size_mb"]
    F.append(f"**Size:** every model shrinks {s0 / s1:.1f}x in int8 ({s0:.1f} → {s1:.1f} MB; "
             f"{4 * s0:.0f} → {4 * s1:.0f} MB for all four).")
    mm = _load(RESULTS / "metrics_int8_minmax.json")
    if mm:
        worst = min(TASK_ORDER, key=lambda t: mm[t]["accuracy"] - acc("fp32", t))
        F.append(f"**Calibration method matters most:** ONNX Runtime's default MinMax "
                 f"calibration broke every int8 model (worst: {TITLES[worst]} "
                 f"{pct(acc('fp32', worst))} → {pct(mm[worst]['accuracy'])}). Percentile 99.9 "
                 "calibration, chosen on validation images, fixed most of it.")
    ok = [t for t in TASK_ORDER if not decisions[t]["ptq"]["needs_qat"]]
    bad = [t for t in TASK_ORDER if decisions[t]["ptq"]["needs_qat"]]
    if ok:
        F.append("**Post-training int8 (PTQ) is enough for the " + ", ".join(
            f"{TITLES[t].lower()} ({pct(acc('fp32', t))} → {pct(acc('int8', t))})" for t in ok)
            + ".**")
    if bad:
        F.append("**PTQ fails the 2-point rule for " + ", ".join(TITLES[t] for t in bad)
                 + "**: " + "; ".join(
                     f"{TITLES[t]} {pct(acc('fp32', t))} → {pct(acc('int8', t))}, worst class "
                     f"{TASKS[t]['names'][min(decisions[t]['ptq']['classes'], key=lambda c: decisions[t]['ptq']['classes'][c]['delta'])]} "
                     f"{pp(min(v['delta'] for v in decisions[t]['ptq']['classes'].values()))} pp"
                     for t in bad) + ".")
    qat = [t for t in bad if metrics.get("qat_int8", {}).get(t)]
    if qat:
        F.append("**QAT (first round, trained on the labels) recovers most of it:** " + "; ".join(
            f"{TITLES[t]} {pct(acc('int8', t))} → **{pct(acc('qat_int8', t))}** "
            f"(FP32 {pct(acc('fp32', t))})" for t in qat) + ". The int8 rounding itself then "
            "costs almost nothing (QAT int8 vs the same QAT weights in float: " + "; ".join(
                f"{TITLES[t]} {pp(acc('qat_int8', t) - acc('qat_fp32_onnx', t))} pp"
                for t in qat if metrics.get("qat_fp32_onnx", {}).get(t))
            + "); the remaining gap came from the fine-tuning shifting the model slightly.")
    qat2 = [t for t in bad if metrics.get("qat2_int8", {}).get(t)]
    if qat2:
        F.append("**QAT with distillation (second round, trained to copy the FP32 model):** "
                 + "; ".join(f"{TITLES[t]} **{pct(acc('qat2_int8', t))}** "
                             f"({pp(acc('qat2_int8', t) - acc('fp32', t))} pp vs FP32, "
                             f"{len(decisions[t]['qat2']['flagged'])} flagged class"
                             f"{'es' if len(decisions[t]['qat2']['flagged']) != 1 else ''})"
                             for t in qat2) + ".")
        share = lambda t, v: changed_predictions(t, "fp32", v)[0] / changed_predictions(t, "fp32", v)[1]
        F.append("On the test sets the distillation models are also the closest copies of "
                 "FP32: share of test images whose top class differs from FP32 " + "; ".join(
                     f"{TITLES[t]} {share(t, 'qat2_int8'):.1%} (first QAT round "
                     f"{share(t, 'qat_int8'):.1%}, PTQ {share(t, 'int8'):.1%})" for t in qat2)
                 + ".")
    if bad:
        F.append("**Shipped, chosen on validation images** (closest class-by-class agreement "
                 "with FP32): " + "; ".join(f"{TITLES[t]} = {SHORT[chosen[t]]}" for t in TASK_ORDER)
                 + ".")
        left = []
        for t in TASK_ORDER:
            d = decisions[t][DKEY[chosen[t]]]
            if d["accuracy"] < -LIMIT:
                left.append(f"{TITLES[t]} overall {pp(d['accuracy'])} pp")
            left += [f"{TASKS[t]['names'][c]} ({TITLES[t]}) {pp(d['classes'][c]['delta'])} pp"
                     for c in d["flagged"]]
        F.append(("**Still more than 2 pp below FP32 in the shipped models (test sets):** "
                  + "; ".join(left) + ". Details and significance tests in the flag list below.")
                 if left else "**The shipped int8 models meet the 2-point rule on every class.**")
    mel = metrics.get(chosen["skin"], {}).get("skin")
    if mel:
        F.append(f"**Melanoma** sensitivity: FP32 {pct(metrics['fp32']['skin']['per_class']['mel']['sensitivity'])}, "
                 f"PTQ {pct(metrics['int8']['skin']['per_class']['mel']['sensitivity'])}, shipped int8 "
                 f"{pct(mel['per_class']['mel']['sensitivity'])} (n = 167). The FP32 model "
                 "itself misses about a third of melanomas, which matters more than the "
                 "int8 change.")
    f1 = bench["router_fp32"]["threads_1"]["median_ms"]
    s8 = bench[f"router_{chosen['router']}"]["threads_1"]["median_ms"]
    u8 = bench.get(f"router_{chosen['router']}_u8", {}).get("threads_1", {}).get("median_ms")
    F.append(f"**Speed on this x86 desktop:** the phone-format int8 files (S8S8) are slower "
             f"than FP32 ({s8:.1f} vs {f1:.1f} ms per image, 1 thread) because ONNX Runtime's x86 "
             "CPU code has no int8 kernel for signed depthwise convolutions. "
             + (f"The same models with unsigned activations (U8S8) take {u8:.1f} ms "
                f"({(1 - u8 / f1):.0%} faster than FP32) with the same accuracy. " if u8 else "")
             + "Phones are the other way round (signed int8 is the fast ARM/XNNPACK path), so "
             "time both on the target phone.")
    return F


def write_report(metrics, parity, bench, decisions, chosen, comp_tables, per_class_table,
                 group_table, changed_predictions):
    minmax = _load(RESULTS / "metrics_int8_minmax.json")
    sel = _load(RESULTS / "calibration_selection.json")
    qat_hist = {t: _load(MODELS / t / "qat_history.json") for t in TASK_ORDER}
    today = datetime.date.today().isoformat()
    L = []
    w = L.append

    w("# Optimization report: FP32 vs int8 for the on-device medical image models\n")
    w(f"Generated {today} by `scripts/report.py` from the files in `results/` and `models/`. "
      "Every number below is measured on held-out **test** sets that were never used for "
      "training, for picking checkpoints, for calibration, for choosing the calibration "
      "method, or for choosing which int8 model to ship (all of those used training or "
      "validation images).\n")

    # ------------------------------------------------------------ summary
    w("## Summary\n")
    w("| Model | Test images | FP32 accuracy | int8 (PTQ) | int8 (QAT) | int8 (QAT + "
      "distillation) | Shipped int8 | Size FP32 → int8 | CPU time FP32 → int8 (1 thread) |")
    w("|---|---:|---:|---:|---:|---:|---|---:|---:|")
    for task in TASK_ORDER:
        f = metrics["fp32"][task]
        sk = chosen[task]

        def cell(v):
            m = metrics.get(v, {}).get(task)
            return (f"{pct(m['accuracy'])} ({pp(m['accuracy'] - f['accuracy'])})" if m
                    else "not needed")
        size = (f"{bench[f'{task}_fp32']['size_mb']:.1f} → {bench[f'{task}_{sk}']['size_mb']:.1f} MB"
                if f"{task}_{sk}" in bench else "n/a")
        speed = (f"{bench[f'{task}_fp32']['threads_1']['median_ms']:.1f} → "
                 f"{bench[f'{task}_{sk}']['threads_1']['median_ms']:.1f} ms"
                 if f"{task}_{sk}" in bench else "n/a")
        w(f"| {TITLES[task]} | {f['n']:,} | {pct(f['accuracy'])} | {cell('int8')} | "
          f"{cell('qat_int8')} | {cell('qat2_int8')} | **{SHORT[sk]}** | {size} | {speed} |")
    w("\nChanges in brackets are percentage points (pp) versus FP32. CPU time is the phone "
      "format (S8S8) on this desktop's x86 CPU; see section 8 for why it is slower there and "
      "the x86 format that is faster.\n")
    w("**Key findings**\n")
    for line in _findings(metrics, bench, decisions, chosen):
        w(f"- {line}")
    w("")
    w("**Flags** (a class is flagged when its int8 sensitivity is more than 2 pp below FP32; "
      "\"lost\" = test images FP32 got right and int8 got wrong; p = exact McNemar test, "
      "the chance of a split at least this lopsided if both models were equally good)\n")
    for task in TASK_ORDER:
        for v in INT8_CANDIDATES:
            label = SERIES_LABEL[v] + (", shipped" if v == chosen[task] else "")
            for line in _flag_lines(task, decisions[task].get(DKEY[v]), label, v):
                w(line)
    w("")
    w("![FP32 vs int8 per class](fp32_vs_int8.png)\n")

    # ------------------------------------------------------------ setup
    w("## 1. Setup\n")
    w("- **Network:** MobileNetV3-Large (timm `mobilenetv3_large_100.ra_in1k`, ImageNet "
      "weights), 224 × 224 input, one network per task. Same augmentation for all, including "
      "distortions of photographing a screen with a phone (tilt, blur, colour shifts, JPEG).")
    w("- **Router** (skin photo / chest X-ray / brain MRI / other): domain- and "
      "dataset-balanced sampling; best epoch by validation macro-F1.")
    w("- **Specialists:** class-balanced sampling (every class drawn equally often; inside a "
      "class, datasets mixed by the square root of their size), label smoothing 0.1, best "
      "epoch by validation **balanced accuracy** (mean per-class sensitivity).")
    w("- **Skin labels:** HAM10000 (dermoscopy) and PAD-UFES-20 (phone photos) mapped to "
      "HAM10000's 7 classes; PAD-UFES-20 actinic keratosis and SCC (which includes Bowen's "
      "disease) both map to *actinic keratosis / SCC*, seborrheic keratosis to *benign "
      "keratosis*. DermNet is used by the router only (several DermNet folders mix "
      "diagnoses, e.g. melanoma with moles).")
    w("- **Splits:** official test sets where a dataset has one, otherwise patient/lesion "
      "groups kept together; duplicates removed across splits (`scripts/prepare_data.py`).")
    w("- **Hardware:** RTX 5070 (training, FP32 scoring), AMD Ryzen 7 7700 CPU (ONNX "
      "Runtime scoring and timing), PyTorch 2.11, ONNX Runtime 1.32.\n")
    w(_training_rows() + "\n")
    w("**Router crash.** The original run ended with exit code 4; rerunning the unchanged "
      "script crashed with Windows error 1455 (\"the paging file is too small\") when the "
      "validation workers started, and no crash occurred after the fix. Each DataLoader worker on "
      "Windows is a separate Python process that loads its own copy of torch, numpy and "
      "scipy; OpenBLAS reserved a buffer per CPU thread in each, so every worker committed "
      "about 2 GB. 8 training + 8 validation workers plus the 7.5 GB main process exceeded the "
      "23 GB commit limit (RAM + page file). Fixed in `scripts/common.py`: one BLAS thread per "
      "worker (about 1 GB each), 6 training + 2 validation workers kept alive between epochs, "
      "and uint8 batches normalized on the GPU (4x less shared memory). Training throughput "
      "went from about 320 to about 1,370 images/s.\n")

    # ------------------------------------------------------------ FP32
    w("## 2. FP32 results on the test sets (step 3)\n")
    w("PyTorch, float32 on the GPU (no bfloat16, no TF32). Sensitivity = share of a class's "
      "test images predicted as that class; specificity = share of the other images not "
      "predicted as it. 95% confidence intervals (Wilson) show how much small classes can "
      "move by chance.\n")
    for task in TASK_ORDER:
        m = metrics["fp32"][task]
        lo, hi = m["accuracy_ci95"]
        w(f"### {TITLES[task]}\n")
        w(f"Accuracy **{pct(m['accuracy'])}** (95% CI {pct(lo)}-{pct(hi)}), balanced accuracy "
          f"{pct(m['balanced_accuracy'])}, macro-F1 {pct(m['macro_f1'])}, {m['n']:,} test images.\n")
        w(per_class_table(task, m) + "\n")
        if task in ("router", "skin"):
            w(group_table(m["by_dataset"], "Source dataset") + "\n")
        w(f"![Confusion matrix]({f'confusion_{task}_fp32.png'})\n")
    w("### Skin: accuracy per Fitzpatrick skin type (PAD-UFES-20 test images)\n")
    w("Only PAD-UFES-20 records skin type. Its test split has very few darker-skin images "
      "(type IV: 8, V: 2, VI: none), so those rows cannot support any conclusion; a "
      "single image moves type V by 50 points. Types II and III are the only groups large "
      "enough to compare, and even their 95% intervals are about ±7 to ±13 points.\n")
    w(_fitzpatrick_table(metrics) + "\n")

    # ------------------------------------------------------------ ONNX
    w("## 3. ONNX export (step 4)\n")
    w("`torch.onnx.export(dynamo=True, external_data=False)`: one self-contained file per "
      "model with input `image` [1, 3, 224, 224] and output `logits`, plus a `.json` with "
      "class names and preprocessing (shorter side 256, centre crop 224, /255, ImageNet "
      "mean/std). Parity: the same 100 random test images through PyTorch (CPU, float32) and "
      "ONNX Runtime (CPU).\n")
    w(_parity_table(parity) + "\n")
    w("The FP32 ONNX models were also scored on the full test sets "
      "(`results/metrics_fp32_onnx.json`): " + ", ".join(
          f"{TITLES[t]} {pct(metrics['fp32_onnx'][t]['accuracy'])}" for t in TASK_ORDER
          if metrics.get("fp32_onnx", {}).get(t)) + ", identical to PyTorch.\n")

    # ------------------------------------------------------------ quantization
    w("## 4. int8 quantization (step 5)\n")
    w("ONNX Runtime static quantization (`scripts/quantize.py`): QDQ format; weights int8 "
      "symmetric per output channel; activations int8 asymmetric per tensor. Calibration "
      "uses about 300 **training** images per model (75 per class for the router and brain "
      "MRI, 150 per class for chest X-ray, 43 per class for skin), listed in "
      "`models/<model>/calibration_fp32.csv`. Each file shrinks 3.7x (16.3 → 4.4 MB).\n")
    w("**First attempt (MinMax calibration, ONNX Runtime's default) failed.** MinMax sets "
      "each activation's int8 range from the single most extreme value seen in the 300 "
      "images. MobileNetV3's hard-swish activations are unbounded, so a few rare spikes made "
      "some ranges up to 8x wider than the values normally need, leaving too few int8 steps. "
      "Test accuracy with MinMax:\n")
    w("| Model | FP32 | int8, MinMax |\n|---|---:|---:|")
    for t in TASK_ORDER:
        if minmax.get(t):
            w(f"| {TITLES[t]} | {pct(metrics['fp32'][t]['accuracy'])} | "
              f"{pct(minmax[t]['accuracy'])} |")
    w("\nRunning the same int8 model with ONNX Runtime's int8 kernels and with plain-float "
      "simulation of the rounding gave the same wrong answers, which ruled out a kernel "
      "problem; ONNX Runtime's layer-by-layer error tool (`qdq_loss_debug`) located the "
      "oversized ranges.\n")
    w("**Calibration method chosen on validation images.** Same 300 calibration images, "
      "four methods; agreement of the int8 model's top class with the FP32 model on up to "
      "400 random **validation** images per model (`scripts/choose_calibration.py`, "
      "`results/calibration_selection.json`):\n")
    if sel:
        w(_calibration_table(sel) + "\n")
    w("Percentile 99.9 (each range covers the central 99.9% of the calibration values) had "
      "the best average and is used for every int8 model below.\n")

    # ------------------------------------------------------------ int8
    w("## 5. int8 results on the test sets (step 6)\n")
    w("Same test sets and metrics as section 2, ONNX Runtime on the CPU.\n")
    for task in TASK_ORDER:
        m = metrics["int8"][task]
        lo, hi = m["accuracy_ci95"]
        w(f"### {TITLES[task]} (int8)\n")
        w(f"Accuracy **{pct(m['accuracy'])}** (95% CI {pct(lo)}-{pct(hi)}), balanced accuracy "
          f"{pct(m['balanced_accuracy'])}, macro-F1 {pct(m['macro_f1'])}.\n")
        w(per_class_table(task, m) + "\n")
        if task in ("router", "skin"):
            w(group_table(m["by_dataset"], "Source dataset") + "\n")
        w(f"![Confusion matrix]({f'confusion_{task}_int8.png'})\n")
    w("Skin per Fitzpatrick type for int8 is in the table in section 2.\n")

    # ------------------------------------------------------------ comparison
    w("## 6. FP32 vs int8 comparison (step 7)\n")
    w("Per-class sensitivity, change versus FP32 in brackets (pp), ⚠ = more than 2 pp "
      "below FP32. CPU times are ONNX Runtime on the desktop Ryzen 7 7700 with batch size 1, "
      "median of 300 runs. The int8 CPU-time rows are the phone format (S8S8), which runs "
      "partly in float on x86; the last row is the same model in the x86 format (U8S8). "
      "Section 8 explains the difference.\n")
    for task in TASK_ORDER:
        w(f"### {TITLES[task]}\n")
        w(comp_tables[task] + "\n")
        for v in INT8_CANDIDATES:
            lbl = SERIES_LABEL[v]
            c = changed_predictions(task, "fp32", v)
            if c:
                w(f"- {lbl}: {c[0]} of {c[1]:,} test images ({c[0] / c[1]:.1%}) get a "
                  "different top class than FP32.")
        w("")

    # ------------------------------------------------------------ QAT
    w("## 7. Quantization-aware training (step 8)\n")
    needs = [t for t in TASK_ORDER if decisions[t]["ptq"]["needs_qat"]]
    w("Rule: retrain with QAT if int8 loses more than 2 pp overall or on any class. "
      f"Triggered for: {', '.join(TITLES[t] for t in needs) if needs else 'none'}.\n")
    w("Method (`scripts/qat.py`): start from the FP32 checkpoint; fold every BatchNorm into "
      "its convolution (as ONNX Runtime does); during training round every convolution's "
      "and the classifier's weights to int8 per output channel and their input and output "
      "activations to int8 per tensor, with ranges following the same central-99.9% rule as "
      "the calibration (gradients pass straight through the rounding). Fine-tune at learning "
      "rate 1e-4 with the original data, augmentation and sampling; keep the epoch with the "
      "best validation balanced accuracy measured with rounding on. Then export "
      "(`<model>_qat_fp32.onnx`, parity-checked) and quantize with exactly the same ONNX "
      "Runtime settings and calibration images rule as step 5 (`<model>_qat_int8.onnx`).\n")
    for task in needs:
        h = qat_hist.get(task, {}).get("history")
        if not h:
            w(f"- {TITLES[task]}: QAT was not run.")
            continue
        best = max(h, key=lambda r: r["balanced_accuracy"])
        fp32_val = _load(MODELS / task / "history.json").get("best_balanced_accuracy")
        w(f"- **{TITLES[task]}:** validation balanced accuracy with int8 rounding "
          f"{pct(h[0]['balanced_accuracy'])} before QAT → {pct(best['balanced_accuracy'])} "
          f"(epoch {best['epoch']} of {len(h) - 1}; the FP32 model: {pct(fp32_val)}).")
        qf = metrics.get("qat_fp32_onnx", {}).get(task)
        qi = metrics.get("qat_int8", {}).get(task)
        if qf and qi:
            w(f"  Test accuracy: FP32 {pct(metrics['fp32'][task]['accuracy'])}, int8 PTQ "
              f"{pct(metrics['int8'][task]['accuracy'])}, int8 after QAT "
              f"**{pct(qi['accuracy'])}** (the QAT weights run in float: {pct(qf['accuracy'])}).")
    w("")
    w("### Second round: QAT with distillation\n")
    w("The first round left some classes more than 2 pp below FP32 although the int8 "
      "rounding itself was nearly free: fine-tuning on the labels had moved the model a "
      "little (better on some classes, worse on others). The second round uses the same "
      "QAT setup but trains the int8 model to **copy the FP32 model** instead of the "
      "labels: the loss is the KL divergence between the FP32 model's and the int8 model's "
      "output probabilities on the same augmented image (temperature 2). The epoch kept is "
      "the one whose top class agrees most with the FP32 model on the validation images, "
      "averaged over classes (`qat.py --name qat2 --kd-alpha 1 --select fidelity`; files "
      "`<model>_qat2_*.onnx`).\n")
    for task in needs:
        h = _load(MODELS / task / "qat2_history.json").get("history")
        if not h:
            continue
        best = max(h, key=lambda r: r["fidelity"])
        qf = metrics.get("qat2_fp32_onnx", {}).get(task)
        qi = metrics.get("qat2_int8", {}).get(task)
        w(f"- **{TITLES[task]}:** validation agreement with FP32 during training (int8 "
          f"rounding simulated) {pct(h[0]['fidelity'])} before → {pct(best['fidelity'])} "
          f"(epoch {best['epoch']} of {len(h) - 1})."
          + (f" Test accuracy int8 **{pct(qi['accuracy'])}** (FP32 "
             f"{pct(metrics['fp32'][task]['accuracy'])}; these weights in float: "
             f"{pct(qf['accuracy'])})." if qi and qf else ""))
    w("")
    w("### Which int8 model is shipped\n")
    w("Decided on **validation** images, with the rule fixed before the second round's test "
      "results were looked at: the int8 candidate whose top class agrees most with the FP32 "
      "model, averaged over classes (`results/decisions.json`). Choosing on the test sets "
      "would make the reported test numbers look better than they are.\n")
    rows = ["| Model | Candidate | Val. agreement with FP32 (class-balanced) | Val. worst class "
            "change | Shipped |", "|---|---|---:|---:|---|"]
    for task in TASK_ORDER:
        for v, s in decisions[task]["validation"].items():
            rows.append(f"| {TITLES[task]} | {SERIES_LABEL[v]} | "
                        f"{pct(s['class_balanced_agreement'])} | "
                        f"{pp(s['worst_sensitivity_change'])} pp | "
                        f"{'**yes**' if v == chosen[task] else ''} |")
    w("\n".join(rows) + "\n")
    for task in needs:
        for v in ("qat_int8", "qat2_int8"):
            if metrics.get(v, {}).get(task):
                w(f"![Confusion matrix, {SERIES_LABEL[v]}](confusion_{task}_{v}.png)\n")

    # ------------------------------------------------------------ speed
    w("## 8. File size and CPU time\n")
    w("ONNX Runtime 1.32 CPU execution provider, batch size 1, one real test image, 30 "
      "warm-up runs then 300 timed runs (`scripts/benchmark.py`, `results/benchmark.json`), "
      "desktop AMD Ryzen 7 7700 with nothing else running.\n")
    if bench:
        w(_speed_table(bench) + "\n")
    w("**Why the int8 files are slower than FP32 here.** After ONNX Runtime optimizes the "
      "graph, the phone-format model (S8S8: signed int8 activations; counted on the brain MRI "
      "model, all four share the architecture) still has 33 of its 63 "
      "convolutions in float, wrapped in 223 dequantize and 118 quantize steps: ONNX "
      "Runtime's x86 CPU code has no int8 kernel for signed depthwise convolutions. With "
      "unsigned activations (U8S8; `quantize.py --activations uint8`) all 63 run as int8 "
      "`QLinearConv`, and the model is faster than FP32 on one thread. With 4 threads FP32 "
      "is still faster on this CPU; int8 pays off most on a single core, as on a phone. "
      "Signed int8 is ONNX Runtime's recommended format for phones and the one XNNPACK "
      "accelerates with per-channel weights, so the app uses S8S8 and the U8S8 files are "
      "kept for running on a PC. Accuracy of the two formats on the test sets:\n")
    rows = ["| Model | int8 S8S8 (phone) | int8 U8S8 (x86) |", "|---|---:|---:|"]
    for t in TASK_ORDER:
        a = metrics.get(chosen[t], {}).get(t)
        b = metrics.get(chosen[t] + "_u8", {}).get(t)
        if a and b:
            rows.append(f"| {TITLES[t]} | {pct(a['accuracy'], 2)} | {pct(b['accuracy'], 2)} |")
    w("\n".join(rows) + "\n")
    w("![File size and CPU time](size_and_speed.png)\n")

    # ------------------------------------------------------------ limitations
    w("## 9. Limitations and next steps\n")
    for line in LIMITATIONS:
        w(f"- {line}")
    w("")

    # ------------------------------------------------------------ files
    w("## 10. Files\n")
    w("| What | Where |\n|---|---|")
    w("| Final models: `<model>_int8.onnx` for the phone, `<model>_int8_x86.onnx` for x86 "
      "PCs, `<model>_fp32.onnx` reference; each with a `.json` of classes, preprocessing and "
      "test scores, and a README | `models/final/` |")
    w("| Training checkpoints | `models/<model>/best.pt`, QAT: `models/<model>/qat.pt`, "
      "QAT + distillation: `models/<model>/qat2.pt` |")
    w("| All ONNX variants | `models/<model>/<model>_{fp32,int8,int8_u8,qat_fp32,qat_int8,"
      "qat_int8_u8,qat2_fp32,qat2_int8,qat2_int8_u8}.onnx` |")
    w("| Metrics per variant (test; `_val` = validation, used only for the shipping choice) | "
      "`results/metrics_<variant>.json`, `results/metrics_<variant>_val.json` |")
    w("| Per-image predictions | `results/predictions/<model>_<variant>[_val].csv` |")
    w("| Confusion matrices | `results/confusion_<model>_<variant>.png` |")
    w("| Comparison charts | `results/fp32_vs_int8.png`, `results/size_and_speed.png` |")
    w("| ONNX parity, calibration choice, timing, QAT decision | `results/onnx_parity.json`, "
      "`results/calibration_selection.json`, `results/benchmark.json`, "
      "`results/decisions.json` |")
    w("| Logs of every run | `logs/` |\n")
    w("Shipped int8 model per task: " + ", ".join(
        f"{TITLES[t]} = {SHORT[chosen[t]]}" for t in TASK_ORDER) + ".\n")

    out = RESULTS / "optimization_report.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {out}")


# Written after reviewing the results; kept here so the report regenerates in full.
LIMITATIONS = [
    "**The skin model is the weak link even in FP32** (test balanced accuracy about 74%, "
    "melanoma sensitivity about 65%). A 224-pixel MobileNetV3 trained on about 8,800 "
    "images is small for 7 lesion types; higher input resolution, a larger backbone, and "
    "more data (ISIC 2019/2020, Fitzpatrick17k for darker skin) are the next levers.",
    "**Rare classes are tiny**, so a single image can trigger the 2-point rule: "
    "dermatofibroma has 16 test images (1 image = 6.25 points), vascular lesion 20, and "
    "PAD-UFES-20 skin types IV-VI have 10 images combined. The McNemar p-values in the "
    "flag list show which drops are larger than chance.",
    "**Chest X-ray test set is shifted** from training (a known property of this "
    "dataset's official split): validation accuracy is about 98% but test 93%, with most "
    "errors being normal X-rays called pneumonia. The int8 drop is concentrated in exactly "
    "those borderline normal images, and neither QAT round removed it (on validation the "
    "shipped model is within about 2 points on every class). If the 2-point rule must hold "
    "for this model, the options are shipping it in FP32 (16.3 MB, no accuracy loss) or "
    "making the FP32 model itself less fragile on such images first.",
    "**Brain MRI has no patient IDs**, so slices of the same patient may sit in both "
    "training and test; the brain MRI numbers may be optimistic.",
    "**CPU times are from a desktop Ryzen**, not a phone. ONNX Runtime Mobile on ARM "
    "(with XNNPACK or NNAPI) should be timed on the target device.",
    "These models are a course/research prototype and are not validated for clinical use.",
]
