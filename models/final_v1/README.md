# Final models

One set per model (router, skin, chest_xray, brain_mri). Each `.onnx` has a
`.json` next to it with the class names, the exact preprocessing, and its
test-set scores.

| File | Use it for |
|---|---|
| `<model>_int8.onnx` | **The phone app.** int8 with signed activations (S8S8), the format ONNX Runtime recommends for ARM phones (CPU and XNNPACK). 4.4 MB. |
| `<model>_int8_x86.onnx` | Running on a Windows/Linux x86 PC. Same model with unsigned activations (U8S8); on x86, ONNX Runtime has no int8 kernel for signed depthwise convolutions, so the S8S8 file runs slower than FP32 there. Same accuracy. |
| `<model>_fp32.onnx` | Reference / debugging. Full precision, 16.3 MB. |

Where each int8 file comes from (chosen on validation images, see the report):

- Router: ONNX Runtime static quantization (QDQ), post-training
- Skin lesions: QAT with distillation from the FP32 model + ONNX Runtime static quantization (QDQ)
- Chest X-ray: QAT with distillation from the FP32 model + ONNX Runtime static quantization (QDQ)
- Brain MRI: QAT with distillation from the FP32 model + ONNX Runtime static quantization (QDQ)

See `results/optimization_report.md` for all measurements. Time the int8 and
FP32 files on the target phone before choosing: desktop timings do not transfer.

Input: `image`, float32 [1, 3, 224, 224], RGB, NCHW: resize the shorter side
to 256 px, centre-crop 224 x 224, divide by 255, subtract mean
(0.485, 0.456, 0.406), divide by std (0.229, 0.224, 0.225).
Output: `logits`; apply softmax for probabilities.

Not validated for clinical use.
