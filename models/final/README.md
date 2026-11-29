# Final models, version 2

Written by `scripts/report_v2.py`. Copied into the Android app at build time (as
`<task>_v2.onnx`). The v1 models (MobileNetV3, int8) are in `../final_v1`.

| Model | File | Backbone | Size | Test-time augmentation | Temperature | Test accuracy | Balanced accuracy |
|---|---|---|---|---|---|---|---|
| Router | `router_fp32.onnx` | tf_efficientnetv2_s.in21k_ft_in1k | 78 MB | none | 0.36 | 99.96% | 99.97% |
| Skin lesions | `skin_fp32.onnx` | tf_efficientnetv2_s.in21k_ft_in1k | 78 MB | hflip | 0.86 | 76.0% | 72.3% |
| Chest X-ray | `chest_xray_fp32.onnx` | tf_efficientnetv2_s.in21k_ft_in1k | 78 MB | none | 1.04 | 78.0% | 77.7% |
| Brain MRI | `brain_mri_fp32.onnx` | tf_efficientnetv2_s.in21k_ft_in1k | 78 MB | hflip | 0.55 | 96.0% | 96.2% |

Input: `image`, float32 [1, 3, 384, 384], RGB, NCHW. Preparation (see each .json): shrink to shorter side 438 px with Lanczos if larger, save as JPEG quality 95, enlarge to 438 px with bilinear if smaller, centre crop 384, then (pixel / 255 - mean) / std with ImageNet mean and std.

Output: `logits`. With test-time augmentation `hflip`, also run the left-right mirror image (`flips4`: also upside down and both) and average the softmax outputs; then divide the log of the result (or the logits, without augmentation) by the temperature and apply softmax. The temperature only changes how confident the probabilities are, never the predicted class.
