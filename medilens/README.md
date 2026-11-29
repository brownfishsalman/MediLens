# MediLens (Android)

The friendly app for the project's v2 models: take or choose a photo of a skin spot, a
chest X-ray or a brain MRI scan, and get a plain-language answer, how sure the app is,
and what to do next. It is not a medical device. `android\` (Model Tester) stays the
technical tool, for v1 vs v2 comparisons, speed tests and raw numbers.

## Design

MediLens uses the design language of the author's Dheu app:

- warm "Paper" light theme (`#EDE9E3` canvas, no pure white) and Dheu's soft-black dark
  theme, both with Dheu's teal; plus an amber pair for "worth a check-up";
- Outfit for headings, Inter for text (same font files), Lucide icons in Dheu's stroke style;
- 14 to 20 dp rounded cards with hairline borders, no shadows;
- Dheu's motion: screens slide in from the right with the previous one drifting left, the
  back gesture drags the page (predictive back), pressed things sink and spring back;
- the logo is a magnifying glass with a medical cross on Dheu's teal (icon option C1,
  at 0.8 size): `res/drawable/ic_logo.xml` for the launcher and splash,
  `ic_logo_mono.xml` for Android's themed icons, drawn in the app by `LogoMark`, whose
  glass drifts in a small circle while MediLens works.

## What the person sees

| Screen | |
|---|---|
| Welcome (first start) | Three pages: what it does, private by design, a helper not a doctor |
| Check | Take a photo / choose from photos, recent checks, what MediLens can check |
| Check this image | The photo with a frame showing exactly what the model sees; pinch, drag, double-tap to zoom |
| Looking at your image | Three steps (prepare, recognise the kind, look for signs) with a light sweeping over the image |
| Your result | Concern level (low concern / worth a check-up / see a doctor soon), a headline in plain words, how sure in words and three bars, what to do next; "More details" has the percentages and test accuracy |
| History | Past checks by day, kept only on the phone; swipe left to delete, with Undo |
| Settings | Auto / light / dark, vibration on or off, saving on or off, delete all, how it works |

When the router isn't sure what kind of image it is, MediLens asks ("What kind of image is
this?") instead of guessing; when it's fairly sure but not very, the result offers to
change it. When a more serious finding is also fairly likely (20% or more) behind a
harmless one, the result says so and is raised to "worth a check-up". The wording for
every class is in `data/Outcome.kt`.

## Haptics

All in `ui/Haptics.kt`, following the phone's touch-feedback setting, and switchable off
in Settings:

- a light tap for buttons and cards; a tick per analysis step, page swipe, tab change
  and zoom limit; toggle on/off for switches; a "threshold" tick when a swipe would delete;
- a result has its own pattern, so it can be felt: a soft double tap for low concern,
  two even taps for a check-up, three firm taps for see a doctor (Android 11+ vibration
  primitives, with simpler fallbacks), and a "reject" buzz when the image can't be checked.

## How it matches the Python results

Same code as Model Tester for decoding, preprocessing and running the models (`ml/`),
with the v2 models only, their mirror-image views and calibration temperatures. When the
frame is left as it opens, the model input is exactly the training pipeline. When the
person zooms or moves, the framed square (plus the 14% border the training crop removes)
is cut out, from a sharper decode if zoomed, and then goes through the same steps.

JVM tests (`app/src/test`, using Model Tester's fixtures):

- `ModelParityTest`: the v2 model input is bit-identical to Python on 10 images, the 4
  models' logits match Python ONNX Runtime within 1e-4, and the probabilities shown
  (after mirror views and temperature) within 1e-5;
- `OutcomeTest`: every class of every model has wording, the concern levels, the
  caution rule, confidence words, "not supported" / "ask" decisions, history save/load;
- `FramingTest`: the framed crop, the sharper decode and the untouched-frame rule;
- `ImageBytesTest`: colour profiles and EXIF rotations handled like Pillow.

Not checked on a phone yet: real-device speed, the haptic patterns' feel, Android's JPEG
decoder vs Pillow (expected to differ by a level or two in a few pixels).

## Privacy

No internet permission (ONNX Runtime's network permissions and telemetry provider are
removed in the manifest; telemetry is also off in code). The only permission is VIBRATE.
History is `files/history/` in the app's private storage (`checks.json` + one JPEG of the
model's view per check); `allowBackup` is off, so it never goes to a cloud backup.

## Build

Put the four v2 model files (`<task>_fp32.onnx` from Releases) in `..\models\final`, then
from this folder in PowerShell, with JDK 17 or newer and the Android SDK:

```
$env:JAVA_HOME = "<path to your JDK>"
.\gradlew.bat testDebugUnitTest assembleDebug --no-daemon
```

The build copies the v2 models from `..\models\final` (written by `scripts\report_v2.py`).
The APK is `app\build\outputs\apk\debug\app-debug.apk` (about 360 MB, almost all models);
install it like Model Tester (see `..\android\README.md`). Both apps can be installed at
the same time.
