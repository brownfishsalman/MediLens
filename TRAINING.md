# Training the models yourself

You only need this to rebuild the models. To use them, download them from Releases.

## Setup

Python 3.12 and an NVIDIA GPU (the published models were trained on an RTX 5070, 12 GB).

```powershell
python -m venv .venv
.venv\Scripts\pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python.exe check_gpu.py
```

Use a PyTorch CUDA build that matches your GPU. RTX 50-series (Blackwell) cards need CUDA 12.8 or newer,
or training fails with "no kernel image is available".

The datasets are not included. `scripts\download.py` and `scripts\download_more_data.py`
fetch most of them (Kaggle ones need your own Kaggle API key). RSNA Pneumonia is a
manual Kaggle download into `data\raw\rsna_pneumonia`. About 70 GB of disk space is needed.

## Version 2 (the published models)

EfficientNetV2-S (ImageNet-21k pretrained) at 384 x 384 px, FP32, duplicates removed
across datasets (near-duplicates too), and everything chosen (backbone, test-time
augmentation, calibration temperature) chosen on validation images only.

Run from the project folder, in this order:

| Step | Command | Output |
|---|---|---|
| Download extra data | `.venv\Scripts\python.exe -I scripts\download_more_data.py` | `data\raw\...` |
| Download backbones | `.venv\Scripts\python.exe -I scripts\download_backbones.py` | Hugging Face cache |
| Prepare data | `.venv\Scripts\python.exe -I scripts\prepare_data.py` | `data\processed_v2\` (images at shorter side 438, `manifest.csv`, `duplicates.csv`) |
| Backbone trial (skin) | `scripts\train.py skin --name convnext_t`, then `scripts\train.py skin --model tf_efficientnetv2_s.in21k_ft_in1k --name effv2s` | `models\v2\skin\<name>.pt` |
| Pick the backbone | `scripts\evaluate.py --variant fp32 --split val --tasks skin --checkpoint <name>.pt` for both, then `scripts\select_v2.py --backbone convnext_t effv2s` | `models\v2\skin\best.pt` |
| Train the others | `scripts\train.py router` (also `chest_xray`, `brain_mri`; `--model` = the chosen backbone) | `models\v2\<model>\best.pt` |
| Validation scores, TTA and temperature | `scripts\evaluate.py --variant fp32 --split val` (also with `--tta hflip`, and `--tta flips4 --tasks skin`), then `scripts\select_v2.py` | `results\v2\selection.json`, `results\v2\calibration.json` |
| Test scores | `scripts\evaluate.py --variant fp32` with each model's chosen `--tta`; `scripts\evaluate.py --variant v1` for the v1 models | `results\v2\metrics_*.json`, confusion PNGs |
| Export ONNX | `scripts\export_onnx.py`, then `scripts\evaluate.py --variant fp32_onnx` | `models\v2\<model>\<model>_fp32.onnx`, parity check |
| Report | `scripts\report_v2.py` | `results\v2\report.md`, charts, `models\final\` |
| Demo images (optional) | `scripts\make_demo_images.py <output folder>` | test images with what MediLens should say |

Class lists, datasets and test sets for every model are defined in `scripts\tasks.py`.
Use `-I` for scripts that read downloaded data, so a file in a dataset can't shadow a
Python module.

## Version 1 (MobileNetV3 224 px, int8)

The first version, made small for any phone: MobileNetV3-Large, knowledge distillation
and int8 quantization-aware training. Its scripts are in `archive\v1_scripts\` (copy them
back into `scripts\` to run them) and its write-up is `results\optimization_report.md`.

| Step | Command | Output |
|---|---|---|
| Train router | `scripts\train_router.py` | `models\router\best.pt` |
| Train specialists | `scripts\train_specialist.py skin` (also `chest_xray`, `brain_mri`) | `models\<model>\best.pt` |
| Score FP32 | `scripts\evaluate.py --variant fp32` | `results\metrics_fp32.json` |
| Export ONNX | `scripts\export_onnx.py` | `models\<model>\<model>_fp32.onnx` |
| Quantize int8 | `scripts\quantize.py` | `models\<model>\<model>_int8.onnx` |
| QAT with distillation | `scripts\qat.py skin --name qat2 --kd-alpha 1 --select fidelity`, then `evaluate.py --variant qat2_int8` | `models\<model>\<model>_qat2_int8.onnx` |
| Time on CPU | `scripts\benchmark.py --kinds fp32 int8 qat2_int8` | `results\benchmark.json` |
| Report | `scripts\report.py` | `results\optimization_report.md`, `models\final_v1\` |

## Android apps

Both apps need JDK 17 or newer and the Android SDK, and expect the models in
`models\final` (v2) and, for Model Tester, `models\final_v1` (v1). In each app folder:

```powershell
$env:JAVA_HOME = "<path to your JDK>"
.\gradlew.bat testDebugUnitTest assembleDebug
```

The README screenshots come from `medilens\app\src\test\...\ScreenshotTest.kt`, which runs
the real app under Robolectric on images made by `scripts\make_demo_images.py`:
`.\gradlew.bat testDebugUnitTest --tests "*ScreenshotTest" -PscreenshotsDir=<output folder> -PscreenshotImages=<demo images folder>`.

The JVM tests compare the app's image preparation and model outputs with Python. Regenerate
their reference files with `.venv\Scripts\python.exe -I scripts\make_android_fixtures.py`
after changing the Python preprocessing.

## Windows notes

- `DataLoader(num_workers > 0)` spawns processes on Windows: keep training code under `if __name__ == "__main__":`.
- Each worker costs about 1 GB of committed memory and the main CUDA process about 7.5 GB. Too many workers crash with "error code 1455" (page file too small). `make_loader()` in `scripts\common.py` uses safe defaults.
- Images are pre-resized once (v2: shorter side 438), so JPEG decoding doesn't starve the GPU.
- Windows paths are limited to 260 characters, so `download_more_data.py` downloads Kaggle zips directly into short folders.
