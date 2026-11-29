"""Build data/processed: a resized copy of every dataset plus one manifest.csv.

Each image is resized so its shorter side is 256 px (aspect ratio kept) and
saved as JPEG, so training never has to decode the large originals.

manifest.csv has one row per image:
  path         file path relative to data/processed
  dataset      ham10000 | pad_ufes_20 | dermnet | chest_xray | brain_mri | coco
  domain       skin | chest_xray | brain_mri | other  (what the router predicts)
  label        the dataset's own class name, unmapped (what a specialist predicts)
  group        patient / lesion id; all images of one group stay in one split
  split        train | val | test
  fitzpatrick  skin type 1-6 where the dataset records it (PAD-UFES-20 only)
  dhash        256-bit perceptual hash, used to remove duplicate images

Splits: official test sets are kept where a dataset has one; otherwise about
1/7 of the groups go to test. About 1/7 of the remaining groups go to val.
Images that appear twice (same hash) in one domain are kept once, preferring
the copy in test, then val, then train; if the copies disagree on the label,
all copies are dropped. Every image involved is listed in duplicates.csv.

Usage (from the project folder):
  .venv\\Scripts\\python.exe -I scripts\\prepare_data.py [--raw data\\raw] [--out data\\processed]
"""

import argparse
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold

SHORT_SIDE = 256
SEED = 42
N_FOLDS = 7
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def images_under(folder: Path):
    return sorted(p for p in folder.rglob("*")
                  if p.suffix.lower() in IMAGE_EXTS and "__MACOSX" not in p.parts
                  and not p.name.startswith("._"))


def latest_kaggle(raw: Path, owner: str, name: str) -> Path:
    versions = raw / "kaggle" / "datasets" / owner / name / "versions"
    found = sorted(versions.iterdir(), key=lambda p: int(p.name)) if versions.exists() else []
    if not found:
        sys.exit(f"Kaggle dataset {owner}/{name} not found under {versions}")
    return found[-1]


def find_dir(base: Path, name: str) -> Path:
    """First directory called `name` below `base` (case-insensitive)."""
    for p in sorted(base.rglob("*")):
        if p.is_dir() and p.name.lower() == name.lower() and "__MACOSX" not in p.parts:
            return p
    sys.exit(f"No '{name}' folder found under {base}")


def row(src, base, dataset, domain, label, group, split=None, fitzpatrick=np.nan):
    rel = Path(dataset) / src.relative_to(base).with_suffix(".jpg")
    return dict(src=str(src), path=rel.as_posix(), dataset=dataset, domain=domain,
                label=str(label), group=f"{dataset}:{group}", split=split,
                fitzpatrick=fitzpatrick)


# ---------------------------------------------------------------- collectors

def collect_ham(raw: Path):
    base = raw / "ham10000"
    meta = pd.read_csv(base / "HAM10000_metadata.csv")
    files = {p.stem: p for p in images_under(base / "images")}
    rows = [row(files[r.image_id], base / "images", "ham10000", "skin", r.dx, r.lesion_id)
            for r in meta.itertuples() if r.image_id in files]
    print(f"ham10000: {len(rows)} images ({len(meta) - len(rows)} in metadata but missing)")
    return rows


def collect_pad(raw: Path):
    base = raw / "pad_ufes_20"
    meta = pd.read_csv(base / "metadata.csv")
    files = {p.name: p for p in images_under(base / "images")}
    rows = [row(files[r.img_id], base / "images", "pad_ufes_20", "skin", r.diagnostic,
                r.patient_id, fitzpatrick=r.fitspatrick)
            for r in meta.itertuples() if r.img_id in files]
    print(f"pad_ufes_20: {len(rows)} images ({len(meta) - len(rows)} in metadata but missing)")
    return rows


def collect_dermnet(raw: Path):
    base = latest_kaggle(raw, "shubhamgoel27", "dermnet")
    rows = []
    for official in ("train", "test"):
        for p in images_under(find_dir(base, official)):
            # Files like "eczema-hand-12.jpg": strip the trailing number so
            # numbered shots of one case stay together.
            group = re.sub(r"[-_ ]*\d+$", "", p.stem.lower()) or p.stem
            rows.append(row(p, base, "dermnet", "skin", p.parent.name, group,
                            split="test" if official == "test" else None))
    print(f"dermnet: {len(rows)} images")
    return rows


def collect_chest_xray(raw: Path):
    base = raw / "chest_xray"
    root = find_dir(base, "test").parent
    rows = []
    for official in ("train", "val", "test"):
        folder = root / official
        if not folder.exists():
            continue
        for p in images_under(folder):
            stem = p.stem
            m = re.match(r"(person\d+)_", stem)
            group = m.group(1) if m else re.sub(r"-\d+$", "", stem)  # IM-0115-0001 -> IM-0115
            rows.append(row(p, base, "chest_xray", "chest_xray", p.parent.name.upper(), group,
                            split="test" if official == "test" else None))
    print(f"chest_xray: {len(rows)} images")
    return rows


def collect_brain_mri(raw: Path):
    base = latest_kaggle(raw, "masoudnickparvar", "brain-tumor-mri-dataset")
    rows = []
    for official in ("Training", "Testing"):
        for p in images_under(base / official):
            rows.append(row(p, base, "brain_mri", "brain_mri", p.parent.name, p.stem,
                            split="test" if official == "Testing" else None))
    print(f"brain_mri: {len(rows)} images")
    return rows


def collect_coco(raw: Path):
    base = raw / "coco_val2017"
    rows = [row(p, base, "coco", "other", "other", p.stem) for p in images_under(base / "val2017")]
    print(f"coco: {len(rows)} images")
    return rows


# ---------------------------------------------------------------- processing

def dhash(img: Image.Image, size: int = 16) -> str:
    g = np.asarray(img.convert("L").resize((size + 1, size), Image.Resampling.BILINEAR),
                   dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return np.packbits(bits).tobytes().hex()


def process(job):
    src, dst = job
    try:
        with Image.open(src) as im:
            w, h = im.size
            scale = SHORT_SIDE / min(w, h)
            if im.format == "JPEG" and scale < 1:
                im.draft("RGB", (int(w * scale) + 1, int(h * scale) + 1))  # faster decode
            im = ImageOps.exif_transpose(im)
            gray = im.mode in ("1", "L", "LA", "I", "I;16", "F")
            im = im.convert("L" if gray else "RGB")
            w, h = im.size
            scale = SHORT_SIDE / min(w, h)
            if scale < 1:
                im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))),
                               Image.Resampling.LANCZOS)
            Path(dst).parent.mkdir(parents=True, exist_ok=True)
            im.save(dst, "JPEG", quality=95)
            return dhash(im), None
    except Exception as e:  # corrupt or unreadable file
        return None, f"{type(e).__name__}: {e}"


def assign_splits(df: pd.DataFrame) -> pd.DataFrame:
    for name, ds in df.groupby("dataset"):
        has_test = (ds.split == "test").any()
        pool = ds[ds.split.isna()]
        fold = np.empty(len(pool), dtype=int)
        cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        for k, (_, idx) in enumerate(cv.split(pool, pool.label, pool.group)):
            fold[idx] = k
        split = np.where(fold == 0, "val", "train")
        if not has_test:
            split = np.where(fold == 1, "test", split)
        df.loc[pool.index, "split"] = split
    return df


def drop_duplicates(df: pd.DataFrame):
    """Returns (deduplicated df, report of every image that had a duplicate)."""
    dup = df[df.duplicated(["domain", "dhash"], keep=False)].copy()
    order = {"test": 0, "val": 1, "train": 2}
    dup["action"] = "dropped"
    dup["reason"] = "duplicate"
    conflicts = 0
    for _, g in dup.groupby(["domain", "dhash"]):
        if g[["dataset", "label"]].drop_duplicates().shape[0] > 1:
            dup.loc[g.index, "reason"] = "label_conflict"
            conflicts += 1
        else:
            dup.loc[g.split.map(order).idxmin(), "action"] = "kept"
    drop = dup.index[dup.action == "dropped"]
    cross = dup.groupby(["domain", "dhash"]).split.nunique().gt(1).sum()
    print(f"duplicates: {len(dup)} images in {dup.groupby(['domain', 'dhash']).ngroups} sets "
          f"({cross} sets spanned more than one split, {conflicts} had conflicting labels); "
          f"dropped {len(drop)}")
    print(dup[dup.action == "dropped"].groupby(["dataset", "reason"]).size().to_string())
    report = dup.sort_values(["domain", "dhash", "split"])[
        ["path", "dataset", "label", "split", "dhash", "action", "reason"]]
    return df.drop(index=drop), report


def main():
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=root / "data" / "raw")
    ap.add_argument("--out", type=Path, default=root / "data" / "processed")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()

    rows = []
    for collect in (collect_ham, collect_pad, collect_dermnet, collect_chest_xray,
                    collect_brain_mri, collect_coco):
        rows += collect(args.raw)
    df = pd.DataFrame(rows)

    print(f"\nresizing {len(df)} images with {args.workers} workers ...")
    jobs = [(s, str(args.out / p)) for s, p in zip(df.src, df.path)]
    hashes, errors = [], []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (h, err) in enumerate(pool.map(process, jobs, chunksize=64), 1):
            hashes.append(h)
            if err:
                errors.append((jobs[i - 1][0], err))
            if i % 5000 == 0:
                print(f"  {i}/{len(jobs)}")
    df["dhash"] = hashes
    if errors:
        print(f"{len(errors)} unreadable images skipped, e.g. {errors[0]}")
    df = df[df.dhash.notna()].reset_index(drop=True)

    df = assign_splits(df)
    df, dup_report = drop_duplicates(df)
    dup_report.to_csv(args.out / "duplicates.csv", index=False)

    # Files on disk for dropped rows are left in place; the manifest is the source of truth.
    cols = ["path", "dataset", "domain", "label", "group", "split", "fitzpatrick", "dhash"]
    out_csv = args.out / "manifest.csv"
    df[cols].to_csv(out_csv, index=False)
    print(f"\nwrote {out_csv} ({len(df)} images)\n")
    print(pd.crosstab(df.dataset, df.split, margins=True).to_string())
    print()
    for name, ds in df.groupby("dataset"):
        counts = ds.label.value_counts()
        print(f"{name}: " + ", ".join(f"{k} {v}" for k, v in counts.items()))


if __name__ == "__main__":
    main()
