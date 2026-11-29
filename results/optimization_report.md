# Optimization report: FP32 vs int8 for the on-device medical image models

Generated 2026-11-24 by `scripts/report.py` from the files in `results/` and `models/`. Every number below is measured on held-out **test** sets that were never used for training, for picking checkpoints, for calibration, for choosing the calibration method, or for choosing which int8 model to ship (all of those used training or validation images).

## Summary

| Model | Test images | FP32 accuracy | int8 (PTQ) | int8 (QAT) | int8 (QAT + distillation) | Shipped int8 | Size FP32 → int8 | CPU time FP32 → int8 (1 thread) |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| Router | 8,428 | 99.9% | 99.9% (-0.1) | not needed | not needed | **PTQ** | 16.3 → 4.4 MB | 4.0 → 9.2 ms |
| Skin lesions | 1,757 | 80.1% | 73.7% (-6.4) | 80.6% (+0.5) | 79.3% (-0.8) | **QAT + distillation** | 16.3 → 4.4 MB | 4.0 → 9.2 ms |
| Chest X-ray | 618 | 92.9% | 84.1% (-8.7) | 90.8% (-2.1) | 90.3% (-2.6) | **QAT + distillation** | 16.3 → 4.4 MB | 4.0 → 9.2 ms |
| Brain MRI | 1,561 | 94.9% | 91.0% (-4.0) | 93.7% (-1.2) | 94.4% (-0.5) | **QAT + distillation** | 16.3 → 4.4 MB | 4.1 → 9.2 ms |

Changes in brackets are percentage points (pp) versus FP32. CPU time is the phone format (S8S8) on this desktop's x86 CPU; see section 8 for why it is slower there and the x86 format that is faster.

**Key findings**

- **Size:** every model shrinks 3.7x in int8 (16.3 → 4.4 MB; 65 → 18 MB for all four).
- **Calibration method matters most:** ONNX Runtime's default MinMax calibration broke every int8 model (worst: Brain MRI 94.9% → 28.8%). Percentile 99.9 calibration, chosen on validation images, fixed most of it.
- **Post-training int8 (PTQ) is enough for the router (99.9% → 99.9%).**
- **PTQ fails the 2-point rule for Skin lesions, Chest X-ray, Brain MRI**: Skin lesions 80.1% → 73.7%, worst class dermatofibroma -18.8 pp; Chest X-ray 92.9% → 84.1%, worst class normal -23.8 pp; Brain MRI 94.9% → 91.0%, worst class meningioma -13.2 pp.
- **QAT (first round, trained on the labels) recovers most of it:** Skin lesions 73.7% → **80.6%** (FP32 80.1%); Chest X-ray 84.1% → **90.8%** (FP32 92.9%); Brain MRI 91.0% → **93.7%** (FP32 94.9%). The int8 rounding itself then costs almost nothing (QAT int8 vs the same QAT weights in float: Skin lesions +1.3 pp; Chest X-ray -0.3 pp; Brain MRI -0.1 pp); the remaining gap came from the fine-tuning shifting the model slightly.
- **QAT with distillation (second round, trained to copy the FP32 model):** Skin lesions **79.3%** (-0.8 pp vs FP32, 3 flagged classes); Chest X-ray **90.3%** (-2.6 pp vs FP32, 1 flagged class); Brain MRI **94.4%** (-0.5 pp vs FP32, 0 flagged classes).
- On the test sets the distillation models are also the closest copies of FP32: share of test images whose top class differs from FP32 Skin lesions 7.6% (first QAT round 12.7%, PTQ 17.5%); Chest X-ray 3.2% (first QAT round 3.4%, PTQ 9.1%); Brain MRI 1.4% (first QAT round 2.0%, PTQ 6.2%).
- **Shipped, chosen on validation images** (closest class-by-class agreement with FP32): Router = PTQ; Skin lesions = QAT + distillation; Chest X-ray = QAT + distillation; Brain MRI = QAT + distillation.
- **Still more than 2 pp below FP32 in the shipped models (test sets):** melanoma (Skin lesions) -2.4 pp; basal cell carcinoma (Skin lesions) -3.1 pp; dermatofibroma (Skin lesions) -12.5 pp; Chest X-ray overall -2.6 pp; normal (Chest X-ray) -6.9 pp. Details and significance tests in the flag list below.
- **Melanoma** sensitivity: FP32 64.7%, PTQ 50.3%, shipped int8 62.3% (n = 167). The FP32 model itself misses about a third of melanomas, which matters more than the int8 change.
- **Speed on this x86 desktop:** the phone-format int8 files (S8S8) are slower than FP32 (9.2 vs 4.0 ms per image, 1 thread) because ONNX Runtime's x86 CPU code has no int8 kernel for signed depthwise convolutions. The same models with unsigned activations (U8S8) take 3.6 ms (12% faster than FP32) with the same accuracy. Phones are the other way round (signed int8 is the fast ARM/XNNPACK path), so time both on the target phone.

**Flags** (a class is flagged when its int8 sensitivity is more than 2 pp below FP32; "lost" = test images FP32 got right and int8 got wrong; p = exact McNemar test, the chance of a split at least this lopsided if both models were equally good)

- **Router, int8 (PTQ), shipped:** no drop larger than 2 points
- **Skin lesions, int8 (PTQ):** overall accuracy -6.4 pp (184 images lost, 71 gained; p = 9.8e-13, clearly real); melanoma -14.4 pp (34 of 167 lost, 10 gained; p = 0.00039, clearly real); mole (nevus) -4.8 pp (77 of 991 lost, 29 gained; p = 3.5e-06, clearly real); basal cell carcinoma -18.5 pp (40 of 195 lost, 4 gained; p = 1.7e-08, clearly real); dermatofibroma -18.8 pp (3 of 16 lost, 0 gained; p = 0.25, could be chance); vascular lesion -5.0 pp (1 of 20 lost, 0 gained; p = 1, could be chance)
- **Skin lesions, int8 (QAT):** benign keratosis -6.3 pp (18 of 190 lost, 6 gained; p = 0.023, probably real)
- **Skin lesions, int8 (QAT + distillation), shipped:** melanoma -2.4 pp (9 of 167 lost, 5 gained; p = 0.42, could be chance); basal cell carcinoma -3.1 pp (7 of 195 lost, 1 gained; p = 0.07, could be chance); dermatofibroma -12.5 pp (2 of 16 lost, 0 gained; p = 0.5, could be chance)
- **Chest X-ray, int8 (PTQ):** overall accuracy -8.7 pp (55 images lost, 1 gained; p = 1.6e-15, clearly real); normal -23.8 pp (55 of 231 lost, 0 gained; p = 5.6e-17, clearly real)
- **Chest X-ray, int8 (QAT):** overall accuracy -2.1 pp (17 images lost, 4 gained; p = 0.0072, clearly real); normal -5.6 pp (17 of 231 lost, 4 gained; p = 0.0072, clearly real)
- **Chest X-ray, int8 (QAT + distillation), shipped:** overall accuracy -2.6 pp (18 images lost, 2 gained; p = 0.0004, clearly real); normal -6.9 pp (18 of 231 lost, 2 gained; p = 0.0004, clearly real)
- **Brain MRI, int8 (PTQ):** overall accuracy -4.0 pp (71 images lost, 9 gained; p = 4.4e-13, clearly real); glioma -3.4 pp (18 of 383 lost, 5 gained; p = 0.011, probably real); meningioma -13.2 pp (53 of 394 lost, 1 gained; p = 6.1e-15, clearly real)
- **Brain MRI, int8 (QAT):** glioma -3.1 pp (12 of 383 lost, 0 gained; p = 0.00049, clearly real)
- **Brain MRI, int8 (QAT + distillation), shipped:** no drop larger than 2 points

![FP32 vs int8 per class](fp32_vs_int8.png)

## 1. Setup

- **Network:** MobileNetV3-Large (timm `mobilenetv3_large_100.ra_in1k`, ImageNet weights), 224 × 224 input, one network per task. Same augmentation for all, including distortions of photographing a screen with a phone (tilt, blur, colour shifts, JPEG).
- **Router** (skin photo / chest X-ray / brain MRI / other): domain- and dataset-balanced sampling; best epoch by validation macro-F1.
- **Specialists:** class-balanced sampling (every class drawn equally often; inside a class, datasets mixed by the square root of their size), label smoothing 0.1, best epoch by validation **balanced accuracy** (mean per-class sensitivity).
- **Skin labels:** HAM10000 (dermoscopy) and PAD-UFES-20 (phone photos) mapped to HAM10000's 7 classes; PAD-UFES-20 actinic keratosis and SCC (which includes Bowen's disease) both map to *actinic keratosis / SCC*, seborrheic keratosis to *benign keratosis*. DermNet is used by the router only (several DermNet folders mix diagnoses, e.g. melanoma with moles).
- **Splits:** official test sets where a dataset has one, otherwise patient/lesion groups kept together; duplicates removed across splits (`scripts/prepare_data.py`).
- **Hardware:** RTX 5070 (training, FP32 scoring), AMD Ryzen 7 7700 CPU (ONNX Runtime scoring and timing), PyTorch 2.11, ONNX Runtime 1.32.

| Model | Classes | Train / val / test images | Epochs | Best epoch | Best val. balanced accuracy |
|---|---|---|---:|---:|---:|
| Router | skin photo, chest X-ray, brain MRI, other (not medical) | 33,359 / 5,877 / 8,428 | 6 | 4 | 100.0% |
| Skin lesions | melanoma, mole (nevus), basal cell carcinoma, actinic keratosis / SCC, benign keratosis, dermatofibroma, vascular lesion | 8,771 / 1,754 / 1,757 | 25 | 11 | 70.4% |
| Chest X-ray | normal, pneumonia | 4,462 / 744 / 618 | 15 | 6 | 98.3% |
| Brain MRI | glioma, meningioma, no tumour, pituitary tumour | 4,426 / 775 / 1,561 | 20 | 17 | 98.3% |

**Router crash.** The original run ended with exit code 4; rerunning the unchanged script crashed with Windows error 1455 ("the paging file is too small") when the validation workers started, and no crash occurred after the fix. Each DataLoader worker on Windows is a separate Python process that loads its own copy of torch, numpy and scipy; OpenBLAS reserved a buffer per CPU thread in each, so every worker committed about 2 GB. 8 training + 8 validation workers plus the 7.5 GB main process exceeded the 23 GB commit limit (RAM + page file). Fixed in `scripts/common.py`: one BLAS thread per worker (about 1 GB each), 6 training + 2 validation workers kept alive between epochs, and uint8 batches normalized on the GPU (4x less shared memory). Training throughput went from about 320 to about 1,370 images/s.

## 2. FP32 results on the test sets (step 3)

PyTorch, float32 on the GPU (no bfloat16, no TF32). Sensitivity = share of a class's test images predicted as that class; specificity = share of the other images not predicted as it. 95% confidence intervals (Wilson) show how much small classes can move by chance.

### Router

Accuracy **99.9%** (95% CI 99.8%-100.0%), balanced accuracy 99.9%, macro-F1 99.9%, 8,428 test images.

| Class | Test images | Sensitivity (95% CI) | Specificity |
|---|---:|---|---:|
| skin photo | 5534 | 99.9% (99.8%-100.0%) | 100.0% |
| chest X-ray | 618 | 100.0% (99.4%-100.0%) | 100.0% |
| brain MRI | 1561 | 100.0% (99.8%-100.0%) | 100.0% |
| other (not medical) | 715 | 99.9% (99.2%-100.0%) | 99.9% |

| Source dataset | Test images | Accuracy (95% CI) |
|---|---:|---|
| brain_mri | 1561 | 100.0% (99.8%-100.0%) |
| chest_xray | 618 | 100.0% (99.4%-100.0%) |
| coco | 715 | 99.9% (99.2%-100.0%) |
| dermnet | 3777 | 99.9% (99.7%-99.9%) |
| ham10000 | 1429 | 100.0% (99.7%-100.0%) |
| pad_ufes_20 | 328 | 100.0% (98.8%-100.0%) |

![Confusion matrix](confusion_router_fp32.png)

### Skin lesions

Accuracy **80.1%** (95% CI 78.2%-81.9%), balanced accuracy 73.8%, macro-F1 73.8%, 1,757 test images.

| Class | Test images | Sensitivity (95% CI) | Specificity |
|---|---:|---|---:|
| melanoma | 167 | 64.7% (57.2%-71.5%) | 94.7% |
| mole (nevus) | 991 | 85.6% (83.2%-87.6%) | 94.0% |
| basal cell carcinoma | 195 | 80.5% (74.4%-85.5%) | 96.4% |
| actinic keratosis / SCC | 178 | 66.3% (59.1%-72.8%) | 97.3% |
| benign keratosis | 190 | 79.5% (73.2%-84.6%) | 92.7% |
| dermatofibroma | 16 | 50.0% (28.0%-72.0%) | 99.8% |
| vascular lesion | 20 | 90.0% (69.9%-97.2%) | 100.0% |

| Source dataset | Test images | Accuracy (95% CI) |
|---|---:|---|
| ham10000 | 1429 | 81.5% (79.4%-83.5%) |
| pad_ufes_20 | 328 | 74.1% (69.1%-78.5%) |

![Confusion matrix](confusion_skin_fp32.png)

### Chest X-ray

Accuracy **92.9%** (95% CI 90.6%-94.7%), balanced accuracy 90.6%, macro-F1 92.1%, 618 test images.

| Class | Test images | Sensitivity (95% CI) | Specificity |
|---|---:|---|---:|
| normal | 231 | 81.4% (75.9%-85.9%) | 99.7% |
| pneumonia | 387 | 99.7% (98.6%-100.0%) | 81.4% |

![Confusion matrix](confusion_chest_xray_fp32.png)

### Brain MRI

Accuracy **94.9%** (95% CI 93.7%-95.9%), balanced accuracy 94.9%, macro-F1 94.9%, 1,561 test images.

| Class | Test images | Sensitivity (95% CI) | Specificity |
|---|---:|---|---:|
| glioma | 383 | 86.7% (82.9%-89.7%) | 99.2% |
| meningioma | 394 | 93.9% (91.1%-95.9%) | 97.6% |
| no tumour | 384 | 99.5% (98.1%-99.9%) | 96.9% |
| pituitary tumour | 400 | 99.5% (98.2%-99.9%) | 99.6% |

![Confusion matrix](confusion_brain_mri_fp32.png)

### Skin: accuracy per Fitzpatrick skin type (PAD-UFES-20 test images)

Only PAD-UFES-20 records skin type. Its test split has very few darker-skin images (type IV: 8, V: 2, VI: none), so those rows cannot support any conclusion; a single image moves type V by 50 points. Types II and III are the only groups large enough to compare, and even their 95% intervals are about ±7 to ±13 points.

| Fitzpatrick type | Test images | FP32 | int8 (PTQ) | int8 (QAT) | int8 (QAT + distillation) |
|---|---:|---:|---:|---:|---:|
| I | 11 | 63.6% (7/11) | 63.6% (7/11) | 72.7% (8/11) | 72.7% (8/11) |
| II | 142 | 76.8% (109/142) | 74.6% (106/142) | 74.6% (106/142) | 76.1% (108/142) |
| III | 55 | 63.6% (35/55) | 56.4% (31/55) | 67.3% (37/55) | 65.5% (36/55) |
| IV | 8 | 75.0% (6/8) | 75.0% (6/8) | 87.5% (7/8) | 75.0% (6/8) |
| V | 2 | 50.0% (1/2) | 0.0% (0/2) | 0.0% (0/2) | 0.0% (0/2) |
| VI | 0 | - | - | - | - |
| not recorded | 110 | 77.3% (85/110) | 75.5% (83/110) | 84.5% (93/110) | 84.5% (93/110) |

## 3. ONNX export (step 4)

`torch.onnx.export(dynamo=True, external_data=False)`: one self-contained file per model with input `image` [1, 3, 224, 224] and output `logits`, plus a `.json` with class names and preprocessing (shorter side 256, centre crop 224, /255, ImageNet mean/std). Parity: the same 100 random test images through PyTorch (CPU, float32) and ONNX Runtime (CPU).

| ONNX file | Images | Max abs. logit difference | Mean abs. difference | Same top class | Result |
|---|---:|---:|---:|---:|---|
| `models\router\router_fp32.onnx` | 100 | 5.25e-06 | 1.23e-06 | 100/100 | pass (< 1e-4) |
| `models\skin\skin_fp32.onnx` | 100 | 1.19e-05 | 1.32e-06 | 100/100 | pass (< 1e-4) |
| `models\chest_xray\chest_xray_fp32.onnx` | 100 | 1.31e-05 | 3.50e-06 | 100/100 | pass (< 1e-4) |
| `models\brain_mri\brain_mri_fp32.onnx` | 100 | 1.07e-05 | 1.75e-06 | 100/100 | pass (< 1e-4) |
| `models\brain_mri\brain_mri_qat_fp32.onnx` | 100 | 8.58e-06 | 1.44e-06 | 100/100 | pass (< 1e-4) |
| `models\chest_xray\chest_xray_qat_fp32.onnx` | 100 | 6.97e-06 | 2.20e-06 | 100/100 | pass (< 1e-4) |
| `models\skin\skin_qat_fp32.onnx` | 100 | 6.68e-06 | 1.04e-06 | 100/100 | pass (< 1e-4) |
| `models\brain_mri\brain_mri_qat2_fp32.onnx` | 100 | 5.13e-06 | 1.22e-06 | 100/100 | pass (< 1e-4) |
| `models\chest_xray\chest_xray_qat2_fp32.onnx` | 100 | 1.03e-05 | 2.13e-06 | 100/100 | pass (< 1e-4) |
| `models\skin\skin_qat2_fp32.onnx` | 100 | 5.96e-06 | 9.51e-07 | 100/100 | pass (< 1e-4) |

The FP32 ONNX models were also scored on the full test sets (`results/metrics_fp32_onnx.json`): Router 99.9%, Skin lesions 80.1%, Chest X-ray 92.9%, Brain MRI 94.9%, identical to PyTorch.

## 4. int8 quantization (step 5)

ONNX Runtime static quantization (`scripts/quantize.py`): QDQ format; weights int8 symmetric per output channel; activations int8 asymmetric per tensor. Calibration uses about 300 **training** images per model (75 per class for the router and brain MRI, 150 per class for chest X-ray, 43 per class for skin), listed in `models/<model>/calibration_fp32.csv`. Each file shrinks 3.7x (16.3 → 4.4 MB).

**First attempt (MinMax calibration, ONNX Runtime's default) failed.** MinMax sets each activation's int8 range from the single most extreme value seen in the 300 images. MobileNetV3's hard-swish activations are unbounded, so a few rare spikes made some ranges up to 8x wider than the values normally need, leaving too few int8 steps. Test accuracy with MinMax:

| Model | FP32 | int8, MinMax |
|---|---:|---:|
| Router | 99.9% | 87.3% |
| Skin lesions | 80.1% | 63.6% |
| Chest X-ray | 92.9% | 71.2% |
| Brain MRI | 94.9% | 28.8% |

Running the same int8 model with ONNX Runtime's int8 kernels and with plain-float simulation of the rounding gave the same wrong answers, which ruled out a kernel problem; ONNX Runtime's layer-by-layer error tool (`qdq_loss_debug`) located the oversized ranges.

**Calibration method chosen on validation images.** Same 300 calibration images, four methods; agreement of the int8 model's top class with the FP32 model on up to 400 random **validation** images per model (`scripts/choose_calibration.py`, `results/calibration_selection.json`):

| Calibration method | Router | Skin lesions | Chest X-ray | Brain MRI | Average |
|---|---:|---:|---:|---:|---:|
| MinMax | 82.8% | 67.0% | 83.8% | 28.0% | **65.4%** |
| Percentile 99.999 | 96.3% | 77.5% | 95.3% | 93.0% | **90.5%** |
| Percentile 99.99 | 99.5% | 78.0% | 96.3% | 96.3% | **92.5%** |
| Percentile 99.9 | 100.0% | 82.3% | 95.0% | 96.3% | **93.4%** |

Percentile 99.9 (each range covers the central 99.9% of the calibration values) had the best average and is used for every int8 model below.

## 5. int8 results on the test sets (step 6)

Same test sets and metrics as section 2, ONNX Runtime on the CPU.

### Router (int8)

Accuracy **99.9%** (95% CI 99.8%-99.9%), balanced accuracy 99.9%, macro-F1 99.8%.

| Class | Test images | Sensitivity (95% CI) | Specificity |
|---|---:|---|---:|
| skin photo | 5534 | 99.8% (99.6%-99.9%) | 100.0% |
| chest X-ray | 618 | 100.0% (99.4%-100.0%) | 100.0% |
| brain MRI | 1561 | 100.0% (99.8%-100.0%) | 100.0% |
| other (not medical) | 715 | 100.0% (99.5%-100.0%) | 99.8% |

| Source dataset | Test images | Accuracy (95% CI) |
|---|---:|---|
| brain_mri | 1561 | 100.0% (99.8%-100.0%) |
| chest_xray | 618 | 100.0% (99.4%-100.0%) |
| coco | 715 | 100.0% (99.5%-100.0%) |
| dermnet | 3777 | 99.8% (99.5%-99.9%) |
| ham10000 | 1429 | 99.8% (99.4%-99.9%) |
| pad_ufes_20 | 328 | 100.0% (98.8%-100.0%) |

![Confusion matrix](confusion_router_int8.png)

### Skin lesions (int8)

Accuracy **73.7%** (95% CI 71.6%-75.7%), balanced accuracy 64.9%, macro-F1 61.8%.

| Class | Test images | Sensitivity (95% CI) | Specificity |
|---|---:|---|---:|
| melanoma | 167 | 50.3% (42.8%-57.8%) | 95.0% |
| mole (nevus) | 991 | 80.7% (78.2%-83.1%) | 91.4% |
| basal cell carcinoma | 195 | 62.1% (55.1%-68.6%) | 97.1% |
| actinic keratosis / SCC | 178 | 67.4% (60.2%-73.9%) | 96.8% |
| benign keratosis | 190 | 77.9% (71.5%-83.2%) | 87.2% |
| dermatofibroma | 16 | 31.2% (14.2%-55.6%) | 99.3% |
| vascular lesion | 20 | 85.0% (64.0%-94.8%) | 99.5% |

| Source dataset | Test images | Accuracy (95% CI) |
|---|---:|---|
| ham10000 | 1429 | 74.3% (72.0%-76.5%) |
| pad_ufes_20 | 328 | 71.0% (65.9%-75.7%) |

![Confusion matrix](confusion_skin_int8.png)

### Chest X-ray (int8)

Accuracy **84.1%** (95% CI 81.1%-86.8%), balanced accuracy 78.8%, macro-F1 80.9%.

| Class | Test images | Sensitivity (95% CI) | Specificity |
|---|---:|---|---:|
| normal | 231 | 57.6% (51.1%-63.8%) | 100.0% |
| pneumonia | 387 | 100.0% (99.0%-100.0%) | 57.6% |

![Confusion matrix](confusion_chest_xray_int8.png)

### Brain MRI (int8)

Accuracy **91.0%** (95% CI 89.4%-92.3%), balanced accuracy 90.9%, macro-F1 90.8%.

| Class | Test images | Sensitivity (95% CI) | Specificity |
|---|---:|---|---:|
| glioma | 383 | 83.3% (79.2%-86.7%) | 98.9% |
| meningioma | 394 | 80.7% (76.5%-84.3%) | 99.1% |
| no tumour | 384 | 99.7% (98.5%-100.0%) | 94.8% |
| pituitary tumour | 400 | 100.0% (99.0%-100.0%) | 95.2% |

![Confusion matrix](confusion_brain_mri_int8.png)

Skin per Fitzpatrick type for int8 is in the table in section 2.

## 6. FP32 vs int8 comparison (step 7)

Per-class sensitivity, change versus FP32 in brackets (pp), ⚠ = more than 2 pp below FP32. CPU times are ONNX Runtime on the desktop Ryzen 7 7700 with batch size 1, median of 300 runs. The int8 CPU-time rows are the phone format (S8S8), which runs partly in float on x86; the last row is the same model in the x86 format (U8S8). Section 8 explains the difference.

### Router

| | FP32 | int8 (PTQ) |
|---|---:|---:|
| Overall accuracy | 99.9% | 99.9% (-0.1) |
| Sensitivity: skin photo (n=5534) | 99.9% | 99.8% (-0.1) |
| Sensitivity: chest X-ray (n=618) | 100.0% | 100.0% (+0.0) |
| Sensitivity: brain MRI (n=1561) | 100.0% | 100.0% (+0.0) |
| Sensitivity: other (not medical) (n=715) | 99.9% | 100.0% (+0.1) |
| File size | 16.3 MB | 4.4 MB |
| CPU time, 1 thread (median) | 4.05 ms | 9.18 ms |
| CPU time, 4 threads (median) | 1.57 ms | 4.72 ms |
| CPU time, 1 thread, x86 format (U8S8) | - | 3.57 ms |

- int8 (PTQ): 12 of 8,428 test images (0.1%) get a different top class than FP32.

### Skin lesions

| | FP32 | int8 (PTQ) | int8 (QAT) | int8 (QAT + distillation) |
|---|---:|---:|---:|---:|
| Overall accuracy | 80.1% | **73.7% (-6.4)** ⚠ | 80.6% (+0.5) | 79.3% (-0.8) |
| Sensitivity: melanoma (n=167) | 64.7% | **50.3% (-14.4)** ⚠ | 62.9% (-1.8) | **62.3% (-2.4)** ⚠ |
| Sensitivity: mole (nevus) (n=991) | 85.6% | **80.7% (-4.8)** ⚠ | 87.1% (+1.5) | 84.5% (-1.1) |
| Sensitivity: basal cell carcinoma (n=195) | 80.5% | **62.1% (-18.5)** ⚠ | 81.5% (+1.0) | **77.4% (-3.1)** ⚠ |
| Sensitivity: actinic keratosis / SCC (n=178) | 66.3% | 67.4% (+1.1) | 69.7% (+3.4) | 68.5% (+2.2) |
| Sensitivity: benign keratosis (n=190) | 79.5% | 77.9% (-1.6) | **73.2% (-6.3)** ⚠ | 82.1% (+2.6) |
| Sensitivity: dermatofibroma (n=16) | 50.0% | **31.2% (-18.8)** ⚠ | 56.2% (+6.2) | **37.5% (-12.5)** ⚠ |
| Sensitivity: vascular lesion (n=20) | 90.0% | **85.0% (-5.0)** ⚠ | 90.0% (+0.0) | 90.0% (+0.0) |
| File size | 16.3 MB | 4.4 MB | 4.4 MB | 4.4 MB |
| CPU time, 1 thread (median) | 4.04 ms | 9.20 ms | 9.21 ms | 9.18 ms |
| CPU time, 4 threads (median) | 1.60 ms | 4.72 ms | 4.71 ms | 4.71 ms |
| CPU time, 1 thread, x86 format (U8S8) | - | not built | 3.57 ms | 3.57 ms |

- int8 (PTQ): 307 of 1,757 test images (17.5%) get a different top class than FP32.
- int8 (QAT): 223 of 1,757 test images (12.7%) get a different top class than FP32.
- int8 (QAT + distillation): 133 of 1,757 test images (7.6%) get a different top class than FP32.

### Chest X-ray

| | FP32 | int8 (PTQ) | int8 (QAT) | int8 (QAT + distillation) |
|---|---:|---:|---:|---:|
| Overall accuracy | 92.9% | **84.1% (-8.7)** ⚠ | **90.8% (-2.1)** ⚠ | **90.3% (-2.6)** ⚠ |
| Sensitivity: normal (n=231) | 81.4% | **57.6% (-23.8)** ⚠ | **75.8% (-5.6)** ⚠ | **74.5% (-6.9)** ⚠ |
| Sensitivity: pneumonia (n=387) | 99.7% | 100.0% (+0.3) | 99.7% (+0.0) | 99.7% (+0.0) |
| File size | 16.3 MB | 4.4 MB | 4.4 MB | 4.4 MB |
| CPU time, 1 thread (median) | 4.04 ms | 9.20 ms | 9.18 ms | 9.18 ms |
| CPU time, 4 threads (median) | 1.60 ms | 4.72 ms | 4.69 ms | 4.70 ms |
| CPU time, 1 thread, x86 format (U8S8) | - | not built | 3.58 ms | 3.58 ms |

- int8 (PTQ): 56 of 618 test images (9.1%) get a different top class than FP32.
- int8 (QAT): 21 of 618 test images (3.4%) get a different top class than FP32.
- int8 (QAT + distillation): 20 of 618 test images (3.2%) get a different top class than FP32.

### Brain MRI

| | FP32 | int8 (PTQ) | int8 (QAT) | int8 (QAT + distillation) |
|---|---:|---:|---:|---:|
| Overall accuracy | 94.9% | **91.0% (-4.0)** ⚠ | 93.7% (-1.2) | 94.4% (-0.5) |
| Sensitivity: glioma (n=383) | 86.7% | **83.3% (-3.4)** ⚠ | **83.6% (-3.1)** ⚠ | 85.6% (-1.0) |
| Sensitivity: meningioma (n=394) | 93.9% | **80.7% (-13.2)** ⚠ | 92.4% (-1.5) | 93.4% (-0.5) |
| Sensitivity: no tumour (n=384) | 99.5% | 99.7% (+0.3) | 99.5% (+0.0) | 99.5% (+0.0) |
| Sensitivity: pituitary tumour (n=400) | 99.5% | 100.0% (+0.5) | 99.2% (-0.2) | 99.0% (-0.5) |
| File size | 16.3 MB | 4.4 MB | 4.4 MB | 4.4 MB |
| CPU time, 1 thread (median) | 4.05 ms | 9.20 ms | 9.21 ms | 9.18 ms |
| CPU time, 4 threads (median) | 1.61 ms | 4.71 ms | 4.72 ms | 4.72 ms |
| CPU time, 1 thread, x86 format (U8S8) | - | not built | 3.58 ms | 3.58 ms |

- int8 (PTQ): 97 of 1,561 test images (6.2%) get a different top class than FP32.
- int8 (QAT): 31 of 1,561 test images (2.0%) get a different top class than FP32.
- int8 (QAT + distillation): 22 of 1,561 test images (1.4%) get a different top class than FP32.

## 7. Quantization-aware training (step 8)

Rule: retrain with QAT if int8 loses more than 2 pp overall or on any class. Triggered for: Skin lesions, Chest X-ray, Brain MRI.

Method (`scripts/qat.py`): start from the FP32 checkpoint; fold every BatchNorm into its convolution (as ONNX Runtime does); during training round every convolution's and the classifier's weights to int8 per output channel and their input and output activations to int8 per tensor, with ranges following the same central-99.9% rule as the calibration (gradients pass straight through the rounding). Fine-tune at learning rate 1e-4 with the original data, augmentation and sampling; keep the epoch with the best validation balanced accuracy measured with rounding on. Then export (`<model>_qat_fp32.onnx`, parity-checked) and quantize with exactly the same ONNX Runtime settings and calibration images rule as step 5 (`<model>_qat_int8.onnx`).

- **Skin lesions:** validation balanced accuracy with int8 rounding 64.4% before QAT → 68.4% (epoch 9 of 10; the FP32 model: 70.4%).
  Test accuracy: FP32 80.1%, int8 PTQ 73.7%, int8 after QAT **80.6%** (the QAT weights run in float: 79.4%).
- **Chest X-ray:** validation balanced accuracy with int8 rounding 94.8% before QAT → 97.2% (epoch 1 of 8; the FP32 model: 98.3%).
  Test accuracy: FP32 92.9%, int8 PTQ 84.1%, int8 after QAT **90.8%** (the QAT weights run in float: 91.1%).
- **Brain MRI:** validation balanced accuracy with int8 rounding 94.1% before QAT → 98.6% (epoch 6 of 8; the FP32 model: 98.3%).
  Test accuracy: FP32 94.9%, int8 PTQ 91.0%, int8 after QAT **93.7%** (the QAT weights run in float: 93.8%).

### Second round: QAT with distillation

The first round left some classes more than 2 pp below FP32 although the int8 rounding itself was nearly free: fine-tuning on the labels had moved the model a little (better on some classes, worse on others). The second round uses the same QAT setup but trains the int8 model to **copy the FP32 model** instead of the labels: the loss is the KL divergence between the FP32 model's and the int8 model's output probabilities on the same augmented image (temperature 2). The epoch kept is the one whose top class agrees most with the FP32 model on the validation images, averaged over classes (`qat.py --name qat2 --kd-alpha 1 --select fidelity`; files `<model>_qat2_*.onnx`).

- **Skin lesions:** validation agreement with FP32 during training (int8 rounding simulated) 80.0% before → 91.5% (epoch 9 of 10). Test accuracy int8 **79.3%** (FP32 80.1%; these weights in float: 78.6%).
- **Chest X-ray:** validation agreement with FP32 during training (int8 rounding simulated) 95.3% before → 99.4% (epoch 5 of 8). Test accuracy int8 **90.3%** (FP32 92.9%; these weights in float: 90.0%).
- **Brain MRI:** validation agreement with FP32 during training (int8 rounding simulated) 93.9% before → 99.5% (epoch 6 of 8). Test accuracy int8 **94.4%** (FP32 94.9%; these weights in float: 93.3%).

### Which int8 model is shipped

Decided on **validation** images, with the rule fixed before the second round's test results were looked at: the int8 candidate whose top class agrees most with the FP32 model, averaged over classes (`results/decisions.json`). Choosing on the test sets would make the reported test numbers look better than they are.

| Model | Candidate | Val. agreement with FP32 (class-balanced) | Val. worst class change | Shipped |
|---|---|---:|---:|---|
| Router | int8 (PTQ) | 99.8% | -0.4 pp | **yes** |
| Skin lesions | int8 (PTQ) | 77.7% | -19.3 pp |  |
| Skin lesions | int8 (QAT) | 84.8% | -6.3 pp |  |
| Skin lesions | int8 (QAT + distillation) | 89.7% | -10.0 pp | **yes** |
| Chest X-ray | int8 (PTQ) | 92.9% | -12.5 pp |  |
| Chest X-ray | int8 (QAT) | 97.7% | -3.6 pp |  |
| Chest X-ray | int8 (QAT + distillation) | 98.3% | -2.1 pp | **yes** |
| Brain MRI | int8 (PTQ) | 95.8% | -10.8 pp |  |
| Brain MRI | int8 (QAT) | 99.0% | -1.0 pp |  |
| Brain MRI | int8 (QAT + distillation) | 99.4% | -1.1 pp | **yes** |

![Confusion matrix, int8 (QAT)](confusion_skin_qat_int8.png)

![Confusion matrix, int8 (QAT + distillation)](confusion_skin_qat2_int8.png)

![Confusion matrix, int8 (QAT)](confusion_chest_xray_qat_int8.png)

![Confusion matrix, int8 (QAT + distillation)](confusion_chest_xray_qat2_int8.png)

![Confusion matrix, int8 (QAT)](confusion_brain_mri_qat_int8.png)

![Confusion matrix, int8 (QAT + distillation)](confusion_brain_mri_qat2_int8.png)

## 8. File size and CPU time

ONNX Runtime 1.32 CPU execution provider, batch size 1, one real test image, 30 warm-up runs then 300 timed runs (`scripts/benchmark.py`, `results/benchmark.json`), desktop AMD Ryzen 7 7700 with nothing else running.

| Model | Variant | File size | 1 thread, median | 1 thread, p90 | 4 threads, median |
|---|---|---:|---:|---:|---:|
| Router | FP32 | 16.3 MB | 4.05 ms | 4.08 ms | 1.57 ms |
| Router | int8 PTQ, S8S8 | 4.4 MB | 9.18 ms | 9.23 ms | 4.72 ms |
| Router | int8 PTQ, U8S8 (x86) | 4.4 MB | 3.57 ms | 3.59 ms | 1.81 ms |
| Skin lesions | FP32 | 16.3 MB | 4.04 ms | 4.08 ms | 1.60 ms |
| Skin lesions | int8 PTQ, S8S8 | 4.4 MB | 9.20 ms | 9.25 ms | 4.72 ms |
| Skin lesions | int8 QAT, S8S8 | 4.4 MB | 9.21 ms | 9.26 ms | 4.71 ms |
| Skin lesions | int8 QAT + distillation, S8S8 | 4.4 MB | 9.18 ms | 9.23 ms | 4.71 ms |
| Skin lesions | int8 QAT, U8S8 (x86) | 4.4 MB | 3.57 ms | 3.59 ms | 1.82 ms |
| Skin lesions | int8 QAT + distillation, U8S8 (x86) | 4.4 MB | 3.57 ms | 3.59 ms | 1.81 ms |
| Chest X-ray | FP32 | 16.3 MB | 4.04 ms | 4.08 ms | 1.60 ms |
| Chest X-ray | int8 PTQ, S8S8 | 4.4 MB | 9.20 ms | 9.24 ms | 4.72 ms |
| Chest X-ray | int8 QAT, S8S8 | 4.4 MB | 9.18 ms | 9.22 ms | 4.69 ms |
| Chest X-ray | int8 QAT + distillation, S8S8 | 4.4 MB | 9.18 ms | 9.21 ms | 4.70 ms |
| Chest X-ray | int8 QAT, U8S8 (x86) | 4.4 MB | 3.58 ms | 3.59 ms | 1.82 ms |
| Chest X-ray | int8 QAT + distillation, U8S8 (x86) | 4.4 MB | 3.58 ms | 3.60 ms | 1.81 ms |
| Brain MRI | FP32 | 16.3 MB | 4.05 ms | 4.08 ms | 1.61 ms |
| Brain MRI | int8 PTQ, S8S8 | 4.4 MB | 9.20 ms | 9.24 ms | 4.71 ms |
| Brain MRI | int8 QAT, S8S8 | 4.4 MB | 9.21 ms | 9.25 ms | 4.72 ms |
| Brain MRI | int8 QAT + distillation, S8S8 | 4.4 MB | 9.18 ms | 9.23 ms | 4.72 ms |
| Brain MRI | int8 QAT, U8S8 (x86) | 4.4 MB | 3.58 ms | 3.59 ms | 1.82 ms |
| Brain MRI | int8 QAT + distillation, U8S8 (x86) | 4.4 MB | 3.58 ms | 3.59 ms | 1.81 ms |

**Why the int8 files are slower than FP32 here.** After ONNX Runtime optimizes the graph, the phone-format model (S8S8: signed int8 activations; counted on the brain MRI model, all four share the architecture) still has 33 of its 63 convolutions in float, wrapped in 223 dequantize and 118 quantize steps: ONNX Runtime's x86 CPU code has no int8 kernel for signed depthwise convolutions. With unsigned activations (U8S8; `quantize.py --activations uint8`) all 63 run as int8 `QLinearConv`, and the model is faster than FP32 on one thread. With 4 threads FP32 is still faster on this CPU; int8 pays off most on a single core, as on a phone. Signed int8 is ONNX Runtime's recommended format for phones and the one XNNPACK accelerates with per-channel weights, so the app uses S8S8 and the U8S8 files are kept for running on a PC. Accuracy of the two formats on the test sets:

| Model | int8 S8S8 (phone) | int8 U8S8 (x86) |
|---|---:|---:|
| Router | 99.86% | 99.87% |
| Skin lesions | 79.34% | 79.11% |
| Chest X-ray | 90.29% | 90.45% |
| Brain MRI | 94.43% | 94.49% |

![File size and CPU time](size_and_speed.png)

## 9. Limitations and next steps

- **The skin model is the weak link even in FP32** (test balanced accuracy about 74%, melanoma sensitivity about 65%). A 224-pixel MobileNetV3 trained on about 8,800 images is small for 7 lesion types; higher input resolution, a larger backbone, and more data (ISIC 2019/2020, Fitzpatrick17k for darker skin) are the next levers.
- **Rare classes are tiny**, so a single image can trigger the 2-point rule: dermatofibroma has 16 test images (1 image = 6.25 points), vascular lesion 20, and PAD-UFES-20 skin types IV-VI have 10 images combined. The McNemar p-values in the flag list show which drops are larger than chance.
- **Chest X-ray test set is shifted** from training (a known property of this dataset's official split): validation accuracy is about 98% but test 93%, with most errors being normal X-rays called pneumonia. The int8 drop is concentrated in exactly those borderline normal images, and neither QAT round removed it (on validation the shipped model is within about 2 points on every class). If the 2-point rule must hold for this model, the options are shipping it in FP32 (16.3 MB, no accuracy loss) or making the FP32 model itself less fragile on such images first.
- **Brain MRI has no patient IDs**, so slices of the same patient may sit in both training and test; the brain MRI numbers may be optimistic.
- **CPU times are from a desktop Ryzen**, not a phone. ONNX Runtime Mobile on ARM (with XNNPACK or NNAPI) should be timed on the target device.
- These models are a course/research prototype and are not validated for clinical use.

## 10. Files

| What | Where |
|---|---|
| Final models: `<model>_int8.onnx` for the phone, `<model>_int8_x86.onnx` for x86 PCs, `<model>_fp32.onnx` reference; each with a `.json` of classes, preprocessing and test scores, and a README | `models/final/` |
| Training checkpoints | `models/<model>/best.pt`, QAT: `models/<model>/qat.pt`, QAT + distillation: `models/<model>/qat2.pt` |
| All ONNX variants | `models/<model>/<model>_{fp32,int8,int8_u8,qat_fp32,qat_int8,qat_int8_u8,qat2_fp32,qat2_int8,qat2_int8_u8}.onnx` |
| Metrics per variant (test; `_val` = validation, used only for the shipping choice) | `results/metrics_<variant>.json`, `results/metrics_<variant>_val.json` |
| Per-image predictions | `results/predictions/<model>_<variant>[_val].csv` |
| Confusion matrices | `results/confusion_<model>_<variant>.png` |
| Comparison charts | `results/fp32_vs_int8.png`, `results/size_and_speed.png` |
| ONNX parity, calibration choice, timing, QAT decision | `results/onnx_parity.json`, `results/calibration_selection.json`, `results/benchmark.json`, `results/decisions.json` |
| Logs of every run | `logs/` |

Shipped int8 model per task: Router = PTQ, Skin lesions = QAT + distillation, Chest X-ray = QAT + distillation, Brain MRI = QAT + distillation.
