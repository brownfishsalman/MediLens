# Model Tester (Android)

A small test app that runs the project's models on an Android phone, fully offline:
the router (skin photo / chest X-ray / brain MRI / other) and the specialist it picks.
It is for testing the models, **not a medical device**.

It carries both model versions:

| | v2 (default) | v1 |
|---|---|---|
| Models | EfficientNetV2-S, FP32, from `models/final` | MobileNetV3, int8, from `models/final_v1` |
| Image the model sees | 384 × 384 (shorter side resized to 438) | 224 × 224 (shorter side 256) |
| Chest classes | normal / pneumonia / other abnormality | normal / pneumonia |
| Test-time augmentation | mirror image added for skin and brain | none |
| Probabilities | calibrated (temperature from validation images) | raw |

What it shows for any photo (choose one, take one, or share one to the app):

- the crop the models actually see;
- the router's answer and the specialist's answer, with a probability bar per class
  and the time each model took;
- settings: **v2 or v1**, **CPU or XNNPACK** engine, and which specialist to run
  (Auto follows the router);
- **Compare v2 and v1**: the same image through both versions, class by class;
- **Speed test** (about 5 minutes): every model of both versions with 1 and 4 threads
  on this phone; median of 10-50 runs (about 8 s of runs each) after at least 1 s of
  warm-up, faster of two passes run in opposite order.

## Install on your phone

The ready-made file is `app\build\outputs\apk\debug\app-debug.apk` (about 370 MB: the
four v2 models are 78 MB each).

1. Copy `app-debug.apk` to the phone (USB cable or Google Drive; it is too big for email).
2. On the phone, open the file (Files app → Downloads). Android asks to allow installing
   apps from that source: tap **Settings**, switch on **Allow from this source**, go back.
3. Tap **Install**. Play Protect may warn that the app is from an unknown developer:
   tap **More details → Install anyway**. (It is your own debug build.)
4. The first start after installing copies the models out of the app (a few seconds).

Needs a 64-bit ARM phone and Android 9 or newer. v2 was sized for a Samsung Galaxy
S24 Ultra (12 GB memory); it should run on any recent phone with 6 GB or more, slower.

## How it matches the Python results

The app prepares each photo the way `scripts/prepare_data.py` + `scripts/common.py`
did for training and the report:

1. **Decode like Pillow.** Colour tags (ICC profiles, PNG gamma) are removed before
   decoding, because Pillow ignored them and Android would apply them. This matters:
   every NORMAL chest X-ray in the Kermany set carries a gamma-1.8 grey profile and no
   PNEUMONIA image does, so applying it would brighten exactly the normal X-rays and
   push them towards "pneumonia". Large JPEGs are decoded at 1/2, 1/4 or 1/8 size like
   Pillow's draft mode (v2 needs more pixels, so it decodes larger than v1); the EXIF
   rotation is applied like Pillow's `exif_transpose`.
2. Pillow-exact **Lanczos resize** of the shorter side (438 px for v2, 256 for v1; a
   line-by-line port of Pillow's fixed-point code).
3. **JPEG quality-95 save and reload**, as every training and test image went through.
4. Centre crop (384 / 224), ImageNet normalisation.
5. v2 only: the model also runs on the mirror image where validation showed it helps
   (skin, brain), the views are averaged, and the temperature is applied.

The JVM tests (`app/src/test`) prove the parts that can run on a PC:

- `PreprocessParityTest`: on 20 images (one per dataset plus synthetic rounding and
  enlarging cases, for each version) the app's model input equals Python's **bit for
  bit** (steps 2 and 4).
- `ModelParityTest`: all 8 models give the same logits as Python ONNX Runtime 1.32
  (within 1e-4), and the v2 probabilities after mirror views and temperature match
  Python within 1e-5.
- `ImageBytesTest`: colour tags are removed from a real NORMAL X-ray and a real skin
  PNG (which then decodes to exactly Pillow's values), and all 8 EXIF orientations
  match Pillow.

Not checked on a phone yet (no phone or emulator was available):

- Android's JPEG decoder and the quality-95 re-save (step 3) use libjpeg-turbo like
  Pillow, but are not proven bit-identical; expect at most a level or two of difference
  in some pixels.
- The phone runs ARM code, the tests ran x86 code, so FP32 outputs can differ in the
  last digits. An int8 (v1) output can also move by one quantization step with the
  number of threads.
- The XNNPACK engine runs only the convolution-type layers; the rest fall back to the
  CPU code on one thread. Its outputs have not been compared with the PC.
- Rare inputs that differ from Pillow (none occur in the training data): 16-bit PNGs and
  HDR photos are converted to 8-bit sRGB; an orientation stored only in XMP is ignored;
  multi-picture JPEGs (MPO) are decoded at draft size.
- The speed test keeps the screen on; if you switch apps during it, the timings are not
  valid (Android moves background apps to the slow cores).

## Privacy

Everything runs on the phone and the app has **no network permission**. ONNX Runtime
1.32's Android library normally adds internet access and a telemetry component that
reports to Microsoft; both are removed in `AndroidManifest.xml`, and telemetry is also
switched off in code.

## Reading the results

- The v2 router learned skin photos, chest X-rays and brain MRIs, and to put everyday
  photos and the other medical images it saw (bone and knee X-rays, abdominal CT,
  breast ultrasound, retina photos, blood smears) under "other". Kinds of image it never
  saw may still get a wrong label. The v1 router only knew everyday photos as "other".
- A red note appears when the specialist runs on an image the router did not confidently
  put in its category; its answer then means nothing.
- "Uncertain" means no class reached 80%.
- Each specialist answer shows how often that model was right for that class on its
  test set (from `models/final/<model>_fp32.json` and `models/final_v1/<model>_int8.json`).
- v2 chest: "other abnormality" and "pneumonia" both mean the X-ray does not look normal.
  Adult pneumonia often lands in "other abnormality" (see `results/v2/report.md`).

## Rebuild and test

Download the model files from Releases into `..\models\final` (and the v1 ones into
`..\models\final_v1`), or make them with the scripts (see `..\TRAINING.md`). Then run
from this folder in PowerShell, with JDK 17 or newer and the Android SDK:

```
$env:JAVA_HOME = "<path to your JDK>"
.\gradlew.bat testDebugUnitTest assembleDebug --no-daemon
```

The build copies the model files from `..\models\final` and `..\models\final_v1`
automatically, so rebuild after `scripts\report_v2.py` writes new models. If you change
the preprocessing in Python or the models, regenerate the test fixtures first:

```
cd ..
.venv\Scripts\python.exe -I scripts\make_android_fixtures.py
```
