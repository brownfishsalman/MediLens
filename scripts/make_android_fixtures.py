"""Reference data for the Android app's JVM tests (android/app/src/test).

The app carries two model generations with different image sizes:
  v2  models/final/<task>_fp32.onnx      stored shorter side 438, crop 384
  v1  models/final_v1/<task>_int8.onnx   stored shorter side 256, crop 224

For one real image per source dataset, plus synthetic images that hit the
rounding and enlarging paths, this writes to android/app/src/test/resources/fixtures/,
per version V:

  <name>_<V>_decoded.png   the image exactly as Pillow decoded it in prepare_data.py
                           (JPEG draft mode for V's size, EXIF rotation), before
                           resizing; lossless
  <name>_<V>_input.bin     the model input Python makes from it, float32
                           [1, 3, crop, crop], little-endian: prepare_data's LANCZOS
                           resize, then the evaluation resize + centre crop and to_input
  <name>_<V>_logits.txt    one line per model ("skin l0 l1 ..."), ONNX Runtime CPU,
                           1 thread
  <name>_v2_probs.txt      one line per v2 model: "skin <tta> <temperature> p0 p1 ...",
                           the probabilities the app must show: test-time augmentation
                           views averaged, then the calibration temperature
  fixtures.txt             one line per image and version: name, version, source
                           format, original size, Pillow's JPEG draft scale, decoded size

The Kotlin tests read the PNG, run the app's preprocessing and must reproduce the
.bin exactly, then run the models and must reproduce the logits and probabilities.

The JPEG re-save that prepare_data.py did after resizing (quality 95) is left out on
purpose: the JVM tests have no Android JPEG encoder.

Usage (from the project folder):
  .venv\\Scripts\\python.exe -I scripts\\make_android_fixtures.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # our scripts only (-I drops cwd)

import numpy as np  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

import prepare_data as prep  # noqa: E402
from common import ROOT, eval_transform, to_input  # noqa: E402
from pipeline import OnnxModel, softmax, v1_eval_transform  # noqa: E402

OUT = ROOT / "android" / "app" / "src" / "test" / "resources" / "fixtures"
TASKS = ["router", "skin", "chest_xray", "brain_mri"]
VERSIONS = {  # version: (stored shorter side, evaluation transform, model folder, file kind)
    "v2": (438, eval_transform, ROOT / "models" / "final", "fp32"),
    "v1": (256, v1_eval_transform, ROOT / "models" / "final_v1", "int8"),
}
VIEWS = {"none": [()], "hflip": [(), (3,)], "flips4": [(), (3,), (2,), (2, 3)]}


def decode_like_prepare_data(path: Path, short_side: int):
    """prepare_data.process() up to, not including, the resize.
    Returns (image, source format, original size, draft scale)."""
    im = Image.open(path)
    fmt = im.format
    w, h = im.size
    scale = short_side / min(w, h)
    if fmt == "JPEG" and scale < 1:
        im.draft("RGB", (int(w * scale) + 1, int(h * scale) + 1))
    drafted = im.size
    draft_scale = round(w / drafted[0]) if drafted != (w, h) else 1
    im = ImageOps.exif_transpose(im)
    gray = im.mode in ("1", "L", "LA", "I", "I;16", "F")
    return im.convert("L" if gray else "RGB"), fmt, (w, h), draft_scale


def reference_input(decoded: Image.Image, short_side: int, transform) -> np.ndarray:
    w, h = decoded.size
    scale = short_side / min(w, h)
    im = decoded
    if scale < 1:  # prepare_data.py
        im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))),
                       Image.Resampling.LANCZOS)
    x = transform()(im.convert("RGB"))  # Resize(S) + CenterCrop(C), uint8 CHW
    return to_input(x.unsqueeze(0)).numpy().astype("<f4")


def app_probabilities(model: OnnxModel, x: np.ndarray, tta: str, temperature: float) -> np.ndarray:
    """What the app shows, computed independently of the app: like
    pipeline.torch_logits (average of the views' softmax, then its log) and
    evaluate.py's calibration (divide by the temperature, softmax)."""
    views = [model(np.ascontiguousarray(np.flip(x, d)) if d else x)[0] for d in VIEWS[tta]]
    z = views[0] if len(views) == 1 else np.log(softmax(np.stack(views)).mean(0))
    return softmax((z / temperature)[None])[0]


def synthetic(w: int, h: int, seed: int) -> Image.Image:
    """Smooth gradients plus noise and a few sharp edges: exercises every filter tap."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    r = 128 + 100 * np.sin(xx / 17.0) * np.cos(yy / 23.0)
    g = (xx * 255 // max(1, w - 1)).astype(float)
    b = ((xx // 9 + yy // 9) % 2) * 255.0
    img = np.stack([r, g, b], -1) + rng.normal(0, 12, (h, w, 3))
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB")


# Synthetic cases per version (saved as PNG, so no draft decoding):
#  v2 (438 / 384):
#   877x876 -> 438.5 x 438: Python rounds half to even (438); naive rounding gives 439
#   878x876 -> 439 x 438: crop offset (439-384)/2 = 27.5 -> 28 with half-to-even
#   438x500: shorter side already 438, no resize
#   300x200: enlarged with BILINEAR to 657x438
#  v1 (256 / 224): 769x512 -> 384, 770x512 -> crop 80.5 -> 80, 256x300, 200x150 -> 341x256
SYNTH = {
    "v2": {"synthetic_half_even": (877, 876), "synthetic_crop_round": (878, 876),
           "synthetic_exact": (438, 500), "synthetic_enlarge": (300, 200)},
    "v1": {"synthetic_half_even": (769, 512), "synthetic_crop_round": (770, 512),
           "synthetic_exact": (256, 300), "synthetic_enlarge": (200, 150)},
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*"):  # start clean: file names changed with v2
        if old.is_file():
            old.unlink()
    raw = ROOT / "data" / "raw"
    real = {}
    for name, collect in (("ham10000", prep.collect_ham), ("pad_ufes_20", prep.collect_pad),
                          ("dermnet", prep.collect_dermnet), ("chest_xray", prep.collect_chest_xray),
                          ("brain_mri", prep.collect_brain_mri), ("coco", prep.collect_coco)):
        rows = collect(raw)
        real[name] = Path(rows[len(rows) // 3]["src"])

    tmp = OUT / "_synthetic_src"
    tmp.mkdir(exist_ok=True)
    lines = []
    for version, (short_side, transform, folder, kind) in VERSIONS.items():
        sources = dict(real)
        for i, (name, (w, h)) in enumerate(SYNTH[version].items()):
            p = tmp / f"{name}_{version}.png"
            synthetic(w, h, i).save(p)
            sources[name] = p
        # One thread, like the Kotlin test. An int8 model's output can move by one
        # quantization step with the thread count (the order of float sums inside
        # ONNX Runtime changes, and a value near a rounding edge tips over); FP32 does not.
        models = {t: OnnxModel(folder / f"{t}_{kind}.onnx", threads=1) for t in TASKS}
        meta = {t: json.loads((folder / f"{t}_{kind}.json").read_text()) for t in TASKS}
        for name, path in sources.items():
            decoded, fmt, (w, h), draft = decode_like_prepare_data(path, short_side)
            stem = f"{name}_{version}"
            decoded.convert("RGB").save(OUT / f"{stem}_decoded.png")
            x = reference_input(decoded, short_side, transform)
            x.tofile(OUT / f"{stem}_input.bin")
            with open(OUT / f"{stem}_logits.txt", "w") as f:
                for t, m in models.items():
                    f.write(t + " " + " ".join(repr(float(v)) for v in m(x)[0]) + "\n")
            if version == "v2":
                with open(OUT / f"{stem}_probs.txt", "w") as f:
                    for t, m in models.items():
                        tta, temp = meta[t].get("tta", "none"), float(meta[t].get("temperature", 1.0))
                        p = app_probabilities(m, x, tta, temp)
                        f.write(f"{t} {tta} {temp!r} " + " ".join(repr(float(v)) for v in p) + "\n")
            dw, dh = decoded.size
            lines.append(f"{name}\t{version}\t{fmt}\t{w}\t{h}\t{draft}\t{dw}\t{dh}")
            print(f"{version} {name:22s} {fmt:5s} {w}x{h} draft 1/{draft} -> decoded {dw}x{dh}")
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
