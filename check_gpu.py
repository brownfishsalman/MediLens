"""Sanity check for the training setup.

1. Confirms PyTorch sees the GPU with a CUDA build that supports it.
2. Trains MobileNetV3 for a few steps on random images with mixed precision.
3. Exports the model to ONNX and checks ONNX Runtime gives the same output.

Run:  .venv\\Scripts\\python.exe check_gpu.py
"""

import os
import tempfile
import time

import numpy as np
import torch
import torchvision


def main() -> None:
    print(f"PyTorch {torch.__version__} | CUDA build {torch.version.cuda}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is NOT available - PyTorch is running on the CPU.")

    dev = torch.device("cuda")
    name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"GPU: {name} | compute capability sm_{major}{minor} | {vram:.1f} GB VRAM")
    print(f"Architectures in this build: {', '.join(torch.cuda.get_arch_list())}")

    # Short training run: MobileNetV3-Large, 224x224, batch 64, bf16 autocast.
    model = torchvision.models.mobilenet_v3_large(num_classes=8).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss()
    x = torch.randn(64, 3, 224, 224, device=dev)
    y = torch.randint(0, 8, (64,), device=dev)

    model.train()
    steps, warmup = 60, 10
    for i in range(steps):
        if i == warmup:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = loss_fn(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    secs = time.perf_counter() - t0
    ips = (steps - warmup) * x.shape[0] / secs
    print(f"Training: {ips:,.0f} images/sec (final loss {loss.item():.3f}, "
          f"peak VRAM {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB)")
    print(f"  -> one epoch of 10,000 images ~ {10_000 / ips:.0f} s of GPU time "
          f"(real runs are usually slower, limited by image loading)")

    # Export to ONNX and compare against ONNX Runtime on the CPU.
    import onnxruntime as ort

    model.eval().cpu()
    sample = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        ref = model(sample).numpy()
    path = os.path.join(tempfile.gettempdir(), "check_mobilenet.onnx")
    # external_data=False keeps the weights inside the .onnx file (one file
    # to ship in the app) instead of a separate .onnx.data file.
    torch.onnx.export(model, (sample,), path, input_names=["image"],
                      output_names=["logits"], dynamo=True, external_data=False)
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    out = sess.run(None, {"image": sample.numpy()})[0]
    diff = float(np.abs(out - ref).max())
    size_mb = os.path.getsize(path) / 1024**2
    os.remove(path)
    print(f"ONNX export: {size_mb:.1f} MB (fp32), max difference vs PyTorch {diff:.2e}")
    if diff > 1e-3:
        raise SystemExit("ONNX output does not match PyTorch output.")

    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
