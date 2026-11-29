# Biomedical ML: version 2 report (quality-first rebuild)

Version 2 rebuilds all four models for the best results on one phone (Samsung Galaxy S24 Ultra) instead of for size: ImageNet-22k pretrained backbones at 384 x 384 px instead of MobileNetV3 at 224, full FP32 on the phone instead of int8, seven more datasets, near-duplicate removal across datasets, a third chest class, and calibrated probabilities. Everything that was chosen (backbone, test-time augmentation, temperature, the best epoch) was chosen on validation images; the test images were only used for the numbers below.

## Results at a glance

Both versions scored on the same v2 test sets. v1 = the v1 FP32 PyTorch weights with v1's own 224 px preparation; the int8 files v1 shipped scored 0.5 to 2.6 points lower than these weights on the v1 test sets (`results/optimization_report.md`).

| Model | Test images | v1 accuracy | v2 accuracy | v1 balanced accuracy | v2 balanced accuracy |
|---|---|---|---|---|---|
| Router | 19,486 | 85.2% | 99.96% | 83.0% | 99.97% |
| Skin lesions | 4,783 | 71.4% | 76.0% | 60.2% | 72.3% |
| Chest X-ray | 4,414 | 54.7% | 78.0% | 59.3% | 77.7% |
| Brain MRI | 1,795 | 95.9% | 96.0% | 96.1% | 96.2% |

![v1 and v2](v1_vs_v2.png)

## Data

Images per source dataset and split, after duplicates were removed (`data/processed_v2/manifest.csv`):

| Dataset | Train | Val | Test | Total |
|---|---|---|---|---|
| brain_figshare | 2,180 | 440 | 438 | 3,058 |
| brain_mri | 2,559 | 450 | 1,357 | 4,366 |
| chest_xray | 4,433 | 742 | 616 | 5,791 |
| coco | 3,570 | 715 | 715 | 5,000 |
| covid19 | 2,399 | 499 | 515 | 3,413 |
| dermnet | 12,007 | 1,873 | 3,759 | 17,639 |
| fracture_xray | 2,688 | 571 | 569 | 3,828 |
| ham10000 | 7,125 | 1,424 | 1,428 | 9,977 |
| isic2019 | 10,840 | 2,169 | 2,172 | 15,181 |
| isic2020 | 4,266 | 855 | 855 | 5,976 |
| knee_xray | 5,900 | 1,180 | 1,180 | 8,260 |
| medmnist | 5,624 | 797 | 1,756 | 8,177 |
| pad_ufes_20 | 1,617 | 322 | 328 | 2,267 |
| rsna_pneumonia | 18,976 | 3,794 | 3,798 | 26,568 |
| **all** | 84,184 | 15,831 | 19,486 | 119,501 |

Removed as copies or unreadable: 19,881 images (`data/processed_v2/duplicates.csv`):

- copy of a HAM10000 image: 10,015
- identical copy: 6,673
- copy in a better-ranked source or split: 2,851
- copies disagree on the diagnosis: 317
- listed in ISIC_2020_Training_Duplicates.csv: 7
- unreadable: OSError: image file is truncated (40 bytes not processed): 6
- unreadable: OSError: image file is truncated (1 bytes not processed): 3
- unreadable: OSError: image file is truncated (10 bytes not processed): 3
- unreadable: OSError: image file is truncated (14 bytes not processed): 3
- unreadable: OSError: image file is truncated (33 bytes not processed): 3

## Choices made on validation images

Backbone, tried on the skin model (the hardest task), validation balanced accuracy: convnext_t 71.8%, effv2s 73.1%. Chosen: **effv2s**, used for all four models.

| Model | Validation balanced accuracy: none / hflip / flips4 | Test-time augmentation | Temperature |
|---|---|---|---|
| Router | 99.98% / 99.98% | none | 0.36 |
| Skin lesions | 73.13% / 73.70% / 72.65% | hflip | 0.86 |
| Chest X-ray | 79.34% / 79.18% | none | 1.04 |
| Brain MRI | 98.65% / 98.76% | hflip | 0.55 |

Test-time augmentation is used only where it raised validation balanced accuracy; it costs one extra model run per view on the phone. The temperature (fitted on validation images) makes the probabilities honest without changing any prediction.

## Results per model (test set, v2 with its chosen test-time augmentation)

### Router

v2: 19,486 test images. Accuracy 99.96% (95% CI 99.9–100.0), balanced accuracy 99.97%, macro-F1 1.000. v1 on the same images: accuracy 85.2%, balanced accuracy 83.0%.

| Class | Test images | v2 sensitivity (95% CI) | v2 specificity | v2 AUROC | v1 sensitivity |
|---|---|---|---|---|---|
| skin photo | 8,542 | 99.96% (99.9–100.0) | 100.0% | 1.000 | 99.77% |
| chest X-ray | 4,929 | 100.0% (99.9–100.0) | 99.97% | 1.000 | 99.74% |
| brain MRI | 1,795 | 100.0% (99.8–100.0) | 100.0% | 1.000 | 100.0% |
| other (not supported) | 4,220 | 99.91% (99.8–100.0) | 99.98% | 1.000 | 32.5% |

Accuracy per source dataset (test):

| Dataset | Images | v2 | v1 |
|---|---|---|---|
| brain_figshare | 438 | 100.0% | 100.0% |
| brain_mri | 1,357 | 100.0% | 100.0% |
| chest_xray | 616 | 100.0% | 100.0% |
| coco | 715 | 100.0% | 100.0% |
| covid19 | 515 | 100.0% | 99.4% |
| dermnet | 3,759 | 99.92% | 99.92% |
| fracture_xray | 569 | 99.3% | 47.1% |
| ham10000 | 1,428 | 100.0% | 100.0% |
| isic2019 | 2,172 | 100.0% | 99.2% |
| isic2020 | 855 | 100.0% | 100.0% |
| knee_xray | 1,180 | 100.0% | 8.5% |
| medmnist | 1,756 | 100.0% | 16.5% |
| pad_ufes_20 | 328 | 100.0% | 100.0% |
| rsna_pneumonia | 3,798 | 100.0% | 99.74% |

Confusion matrix: `confusion_router_fp32.png`.

### Skin lesions

v2: 4,783 test images. Accuracy 76.0% (95% CI 74.7–77.1), balanced accuracy 72.3%, macro-F1 0.663. v1 on the same images: accuracy 71.4%, balanced accuracy 60.2%.

| Class | Test images | v2 sensitivity (95% CI) | v2 specificity | v2 AUROC | v1 sensitivity |
|---|---|---|---|---|---|
| melanoma | 730 | 71.4% (68.0–74.5) | 89.6% | 0.905 | 44.0% |
| mole (nevus) | 2,611 | 78.2% (76.6–79.7) | 92.4% | 0.945 | 84.2% |
| basal cell carcinoma | 591 | 75.6% (72.0–78.9) | 97.4% | 0.966 | 68.4% |
| actinic keratosis / SCC | 345 | 73.6% (68.7–78.0) | 96.5% | 0.955 | 52.5% |
| benign keratosis | 437 | 73.7% (69.4–77.6) | 94.4% | 0.937 | 61.8% |
| dermatofibroma | 33 | 39.4% (24.7–56.3) | 99.4% | 0.939 | 27.3% |
| vascular lesion | 36 | 94.4% (81.9–98.5) | 99.52% | 0.998 | 83.3% |

Accuracy per source dataset (test):

| Dataset | Images | v2 | v1 |
|---|---|---|---|
| ham10000 | 1,428 | 80.3% | 82.9% |
| isic2019 | 2,172 | 67.7% | 57.4% |
| isic2020 | 855 | 89.2% | 86.4% |
| pad_ufes_20 | 328 | 77.1% | 74.4% |

Accuracy per Fitzpatrick skin type (PAD-UFES-20 test images, phone photos):

| Skin type | Images | v2 | v1 |
|---|---|---|---|
| I | 11 | 90.9% | 63.6% |
| II | 142 | 69.7% | 74.6% |
| III | 55 | 78.2% | 61.8% |
| IV | 8 | 50.0% | 75.0% |
| V | 2 | 0.0% | 50.0% |
| not recorded | 110 | 88.2% | 81.8% |

Confusion matrix: `confusion_skin_fp32_hflip.png`.

### Chest X-ray

v2: 4,414 test images. Accuracy 78.0% (95% CI 76.7–79.2), balanced accuracy 77.7%, macro-F1 0.778. v1 on the same images: accuracy 54.7%, balanced accuracy 59.3%.

| Class | Test images | v2 sensitivity (95% CI) | v2 specificity | v2 AUROC | v1 sensitivity |
|---|---|---|---|---|---|
| normal | 1,485 | 89.0% (87.3–90.5) | 90.5% | 0.958 | 83.6% |
| pneumonia | 1,243 | 70.2% (67.6–72.6) | 92.7% | 0.924 | 94.4% |
| other abnormality (not pneumonia) | 1,686 | 74.1% (71.9–76.1) | 83.1% | 0.876 | 0.0% |

Accuracy per source dataset (test):

| Dataset | Images | v2 | v1 |
|---|---|---|---|
| chest_xray | 616 | 92.0% | 94.0% |
| rsna_pneumonia | 3,798 | 75.7% | 48.3% |

Pneumonia against everything else (the question v1 answered):

| Test images | v2 sensitivity | v2 specificity | v2 AUROC | v1 sensitivity | v1 specificity |
|---|---|---|---|---|---|
| all (4,414) | 70.2% | 92.7% | 0.924 | 94.4% | 57.0% |
| Kermany (children) (616) | 99.74% | 79.6% | 0.973 | 99.2% | 85.2% |
| RSNA (adults) (3,798) | 56.8% | 93.7% | 0.899 | 92.2% | 54.8% |

Outside test: 3,413 COVID-19 X-rays from the COVID-19 Radiography Database, never used to train the chest model. v2 called 23.0% of them pneumonia (95% CI 21.6–24.5); all predictions: normal 877, pneumonia 786, other abnormality (not pneumonia) 1,750. v1: 69.1%.

How to read this: v1 knew only two answers, so it called most abnormal adult X-rays pneumonia (high sensitivity, but specificity near 55% on RSNA). v2 has a third answer, other abnormality, and RSNA's two abnormal groups (lung opacity vs. abnormal without opacity) are hard to tell apart even for radiologists, so many adult pneumonia and COVID-19 images land in other abnormality. Both of those answers mean "abnormal, see a doctor"; the pneumonia-only score above is the strictest view of the v2 model.

Confusion matrix: `confusion_chest_xray_fp32.png`.

### Brain MRI

v2: 1,795 test images. Accuracy 96.0% (95% CI 95.0–96.8), balanced accuracy 96.2%, macro-F1 0.960. v1 on the same images: accuracy 95.9%, balanced accuracy 96.1%.

| Class | Test images | v2 sensitivity (95% CI) | v2 specificity | v2 AUROC | v1 sensitivity |
|---|---|---|---|---|---|
| glioma | 491 | 91.2% (88.4–93.4) | 99.1% | 0.989 | 90.2% |
| meningioma | 462 | 94.4% (91.9–96.1) | 98.9% | 0.997 | 95.2% |
| no tumour | 383 | 99.74% (98.5–100.0) | 96.9% | 0.998 | 99.5% |
| pituitary tumour | 459 | 99.56% (98.4–99.9) | 99.93% | 0.998 | 99.56% |

Accuracy per source dataset (test):

| Dataset | Images | v2 | v1 |
|---|---|---|---|
| brain_figshare | 438 | 99.77% | 99.77% |
| brain_mri | 1,357 | 94.8% | 94.6% |

Confusion matrix: `confusion_brain_mri_fp32_hflip.png`.

![skin classes](skin_classes_v1_vs_v2.png)

## Calibration

Expected calibration error (ECE: average gap between how confident the model is and how often it is right; 0 is perfect), test set:

| Model | v2 raw | v2 calibrated | v1 |
|---|---|---|---|
| Router | 0.068 | 0.000 | 0.087 |
| Skin lesions | 0.038 | 0.017 | 0.048 |
| Chest X-ray | 0.032 | 0.027 | 0.340 |
| Brain MRI | 0.066 | 0.026 | 0.068 |

## Export check

Each model was exported to one ONNX file and compared with PyTorch on 100 test images; then the ONNX file itself was scored on the whole test set on the CPU (without test-time augmentation; compare with PyTorch without it):

| Model | Max logit difference (100 images) | Same prediction | ONNX test accuracy | PyTorch test accuracy |
|---|---|---|---|---|
| Router | 1.9e-06 | 100/100 | 99.96% | 99.96% |
| Skin lesions | 5.7e-06 | 100/100 | 75.96% | 75.96% |
| Chest X-ray | 4.3e-06 | 100/100 | 77.98% | 77.98% |
| Brain MRI | 4.3e-06 | 100/100 | 95.99% | 95.99% |
