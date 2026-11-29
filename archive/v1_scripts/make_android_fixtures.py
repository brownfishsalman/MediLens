"""Reference data for the Android app's JVM tests (android/app/src/test).

For one real image per source dataset, plus synthetic images that hit the
rounding and enlarging paths, this writes to android/app/src/test/resources/fixtures/:

  <name>_decoded.png   the image exactly as Pillow decoded it in prepare_data.py
                       (JPEG draft mode, EXIF rotation), before resizing; lossless
  <name>_input.bin     the model input Python makes from it, float32 [1, 3, 224, 224],
                       little-endian: prepare_data's LANCZOS resize, then
                       common.eval_transform and common.to_input
  <name>_logits.txt    one line per ONNX model in models/final ("router_int8 l0 l1 ..."),
                       ONNX Runtime CPU with 1 thread
  fixtures.txt         one line per image: name, source format, original size,
                       Pillow's JPEG draft scale, decoded size

The Kotlin tests read the PNG, run the app's preprocessing and must reproduce the
.bin exactly, then run the eight ONNX models and must reproduce the logits.

The JPEG re-save that prepare_data.py did after resizing (quality 95) is left out on
purpose: the app feeds the resized pixels straight to the model.

Usage (from the project folder):
  .venv\\Scripts\\python.exe -I scripts\\make_android_fixtures.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # our scripts only (-I drops cwd)

import numpy as np  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

import prepare_data as prep  # noqa: E402
from common import ROOT, eval_transform, to_input  # noqa: E402
from pipeline import OnnxModel, onnx_path  # noqa: E402

OUT = ROOT / "android" / "app" / "src" / "test" / "resources" / "fixtures"
TASKS = ["router", "skin", "chest_xray", "brain_mri"]
KINDS = ["int8", "fp32"]


def decode_like_prepare_data(path: Path):
    """prepare_data.process() up to, not including, the resize.
    Returns (image, source format, original size, draft scale)."""
    im = Image.open(path)
    fmt = im.format
    w, h = im.size
    scale = prep.SHORT_SIDE / min(w, h)
    if fmt == "JPEG" and scale < 1:
        im.draft("RGB", (int(w * scale) + 1, int(h * scale) + 1))
    drafted = im.size
    draft_scale = round(w / drafted[0]) if drafted != (w, h) else 1
    im = ImageOps.exif_transpose(im)
    gray = im.mode in ("1", "L", "LA", "I", "I;16", "F")
    return im.convert("L" if gray else "RGB"), fmt, (w, h), draft_scale


def reference_input(decoded: Image.Image) -> np.ndarray:
    w, h = decoded.size
    scale = prep.SHORT_SIDE / min(w, h)
    im = decoded
    if scale < 1:  # prepare_data.py
        im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))),
                       Image.Resampling.LANCZOS)
    x = eval_transform()(im.convert("RGB"))  # Resize(256) + CenterCrop(224), uint8 CHW
    return to_input(x.unsqueeze(0)).numpy().astype("<f4")


def synthetic(w: int, h: int, seed: int) -> Image.Image:
    """Smooth gradients plus noise and a few sharp edges: exercises every filter tap."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    r = 128 + 100 * np.sin(xx / 17.0) * np.cos(yy / 23.0)
    g = (xx * 255 // max(1, w - 1)).astype(float)
    b = ((xx // 9 + yy // 9) % 2) * 255.0
    img = np.stack([r, g, b], -1) + rng.normal(0, 12, (h, w, 3))
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw = ROOT / "data" / "raw"
    sources = {}
    for name, collect in (("ham10000", prep.collect_ham), ("pad_ufes_20", prep.collect_pad),
                          ("dermnet", prep.collect_dermnet), ("chest_xray", prep.collect_chest_xray),
                          ("brain_mri", prep.collect_brain_mri), ("coco", prep.collect_coco)):
        rows = collect(raw)
        sources[name] = Path(rows[len(rows) // 3]["src"])

    # Synthetic cases (saved as PNG, so no draft decoding):
    #   769x512 -> 384.5 x 256: Python rounds half to even (384); naive rounding gives 385
    #   770x512 -> 385 x 256: crop offset (385-224)/2 = 80.5 -> 80 with half-to-even
    #   256x300: shorter side already 256, no resize
    #   200x150: enlarged with BILINEAR to 341x256 (long side truncated)
    synth = {"synthetic_half_even": (769, 512), "synthetic_crop_round": (770, 512),
             "synthetic_exact256": (256, 300), "synthetic_enlarge": (200, 150)}
    tmp = OUT / "_synthetic_src"
    tmp.mkdir(exist_ok=True)
    for i, (name, (w, h)) in enumerate(synth.items()):
        p = tmp / f"{name}.png"
        synthetic(w, h, i).save(p)
        sources[name] = p

    # One thread, like the Kotlin test. An int8 model's output can move by one
    # quantization step with the thread count (the order of float sums inside
    # ONNX Runtime changes, and a value near a rounding edge tips over); FP32 does not.
    models = {f"{t}_{k}": OnnxModel(onnx_path(t, k).parents[1] / "final" / f"{t}_{k}.onnx", threads=1)
              for t in TASKS for k in KINDS}
    lines = []
    for name, path in sources.items():
        decoded, fmt, (w, h), draft = decode_like_prepare_data(path)
        decoded.convert("RGB").save(OUT / f"{name}_decoded.png")
        x = reference_input(decoded)
        x.tofile(OUT / f"{name}_input.bin")
        with open(OUT / f"{name}_logits.txt", "w") as f:
            for key, m in models.items():
                logits = m(x)[0]
                f.write(key + " " + " ".join(repr(float(v)) for v in logits) + "\n")
        dw, dh = decoded.size
        lines.append(f"{name}\t{fmt}\t{w}\t{h}\t{draft}\t{dw}\t{dh}")
        print(f"{name:22s} {fmt:5s} {w}x{h} draft 1/{draft} -> decoded {dw}x{dh}")
    (OUT / "fixtures.txt").write_text("\n".join(lines) + "\n")
    for p in tmp.iterdir():
        p.unlink()
    tmp.rmdir()
    print(f"wrote {len(lines)} fixtures to {OUT}")
    write_orientation_fixture()
    write_colour_tag_fixtures(raw)


def write_orientation_fixture():
    """Pillow's ImageOps.exif_transpose for EXIF orientation 1-8 on a 5x3 image whose
    pixels are all different. orientation.txt: first line the input, then one line
    per orientation: "<o> <width> <height> <pixels as 0xRRGGBB ints>"."""
    arr = np.arange(5 * 3 * 3, dtype=np.uint8).reshape(3, 5, 3) * 5
    base = Image.fromarray(arr, "RGB")

    def ints(im):
        a = np.asarray(im.convert("RGB")).astype(np.int64)
        return " ".join(str(v) for v in ((a[..., 0] << 16) | (a[..., 1] << 8) | a[..., 2]).ravel())

    rows = [f"0 {base.width} {base.height} {ints(base)}"]
    for o in range(1, 9):
        im = base.copy()
        im.getexif()[0x0112] = o
        out = ImageOps.exif_transpose(im)
        rows.append(f"{o} {out.width} {out.height} {ints(out)}")
    (OUT / "orientation.txt").write_text("\n".join(rows) + "\n")
    print("wrote orientation.txt")


def write_colour_tag_fixtures(raw: Path):
    """Real files with colour tags that Pillow ignored and Android would apply:
    a NORMAL chest X-ray with Apple's Generic Gray Profile, and the smallest
    PAD-UFES-20 PNG with a gAMA chunk plus Pillow's decode of it."""
    import shutil
    def real(p):  # skip macOS "__MACOSX/._name" metadata stubs
        return "__MACOSX" not in p.parts and not p.name.startswith("._")

    xray = sorted(p for p in (raw / "chest_xray").rglob("train/NORMAL/*.jpeg") if real(p))[0]
    assert Image.open(xray).info.get("icc_profile"), "expected an ICC profile"
    shutil.copyfile(xray, OUT / "colour_icc_gray.jpeg")
    pngs = sorted((p for p in (raw / "pad_ufes_20").rglob("*.png") if real(p)),
                  key=lambda p: p.stat().st_size)
    for p in pngs:
        with open(p, "rb") as f:
            head = f.read(4096)
        if b"gAMA" in head:
            shutil.copyfile(p, OUT / "colour_gamma.png")
            Image.open(p).convert("RGB").save(OUT / "colour_gamma_pillow.png")  # no gAMA written
            print(f"colour fixtures: {xray.name}, {p.name} ({p.stat().st_size // 1024} KB)")
            return
    raise SystemExit("no PAD-UFES-20 PNG with a gAMA chunk found")


if __name__ == "__main__":
    main()
