# MediLens

An Android app that looks at a photo of a **skin spot**, a **chest X-ray** or a **brain MRI
scan** and explains, in plain words, what it sees and what to do next. The AI runs
entirely on the phone: no internet, no account, and images never leave the device.

> **Not a medical device.** MediLens is a student research project. It can be wrong in
> both directions and must not be used to diagnose anyone. If something worries you,
> see a doctor.

## Try it

Download `MediLens-1.0.1.apk` from [Releases](https://github.com/brownfishsalman/MediLens/releases/latest)
and open it on an Android phone (Android 9 or newer, 64-bit). Allow "install unknown apps"
when asked. The app is large (about 360 MB) because the four AI models are inside it.

## Screenshots

<table>
  <tr>
    <td align="center"><img src="docs/screenshots/welcome.png" width="200"><br>Welcome</td>
    <td align="center"><img src="docs/screenshots/home.png" width="200"><br>Home</td>
    <td align="center"><img src="docs/screenshots/frame.png" width="200"><br>Frame the image</td>
    <td align="center"><img src="docs/screenshots/analyzing.png" width="200"><br>Checking</td>
  </tr>
  <tr>
    <td align="center"><img src="docs/screenshots/result-melanoma.png" width="200"><br>Result</td>
    <td align="center"><img src="docs/screenshots/result-details.png" width="200"><br>More details</td>
    <td align="center"><img src="docs/screenshots/result-mole.png" width="200"><br>Low concern</td>
    <td align="center"><img src="docs/screenshots/result-chest.png" width="200"><br>Chest X-ray</td>
  </tr>
  <tr>
    <td align="center"><img src="docs/screenshots/result-brain.png" width="200"><br>Brain MRI</td>
    <td align="center"><img src="docs/screenshots/not-supported.png" width="200"><br>Can't check this</td>
    <td align="center"><img src="docs/screenshots/history.png" width="200"><br>History</td>
    <td align="center"><img src="docs/screenshots/settings.png" width="200"><br>Settings</td>
  </tr>
</table>

The real app with real results from its models, on test images from the public datasets
below (rendered on a PC with `ScreenshotTest`).

## What it can detect

| Image | Findings | Right on test images |
|---|---|---|
| Skin spot | melanoma, basal cell carcinoma, sun-damage spot (actinic keratosis), common mole, harmless skin growth, dermatofibroma, blood-vessel spot | about 72 in 100 |
| Chest X-ray | normal, pneumonia, other change | about 78 in 100 |
| Brain MRI | no tumour, glioma, meningioma, pituitary tumour | about 96 in 100 |

Anything else (everyday photos, other X-rays or scans) is recognised and turned down
almost every time (99.97%). It cannot detect rashes and other skin diseases, COVID-19,
tuberculosis, strokes or other brain conditions. The full results, including the weak
spots, are in [results/v2/report.md](results/v2/report.md).

## How it works

Four image-recognition models (EfficientNetV2-S neural networks) work in a chain:

1. a **router** decides what kind of image it is;
2. the matching **specialist** (skin, chest or brain) looks for the signs it learned;
3. the app turns the answer into a concern level (low concern / worth a check-up / see a
   doctor soon), says how sure it is, and suggests what to do next.

The models were trained with PyTorch on about 84,000 images from 14 public research
datasets (119,501 in total, with the rest kept for tuning and testing), exported to ONNX
and run on the phone with ONNX Runtime.

## What's in this repository

| Folder | What |
|---|---|
| `medilens/` | The MediLens app (Kotlin, Jetpack Compose) |
| `android/` | Model Tester, a technical app for comparing models and timing them on a phone |
| `scripts/` | Python code that prepares the data, trains, tests and exports the models |
| `results/` | Test results and reports |
| `models/final/` | Descriptions of the published models (the model files themselves are in Releases) |

To train the models yourself or build the apps, see [TRAINING.md](TRAINING.md).

## Datasets

Skin: HAM10000, ISIC 2019, ISIC 2020, PAD-UFES-20, DermNet. Chest: Kermany paediatric
chest X-rays, RSNA Pneumonia Detection Challenge, COVID-19 Radiography Database. Brain:
Brain Tumor MRI Dataset (Kaggle), figshare brain tumour dataset (Cheng et al.). Images
the app should turn down: COCO 2017, MedMNIST+, knee osteoarthritis X-rays, bone fracture
X-rays. The datasets are not included here; thanks to everyone who made them public.

## Licence

The code is under the [Apache License 2.0](LICENSE). The trained models are for
non-commercial use only ([CC BY-NC 4.0](MODEL_LICENSE.md)), because some of the training
datasets are.
