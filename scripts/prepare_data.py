"""Build data/processed_v2: a resized copy of every dataset plus one manifest.csv.

Version 2 (2026-11-26, quality-first rebuild; v1 is in archive/v1_scripts):
  * images are stored with the shorter side at 438 px (v1: 256), so models
    can be trained on 384 x 384 centre crops (same 0.875 crop ratio as 224/256)
  * new datasets: ISIC 2019, ISIC 2020, RSNA Pneumonia, the Cheng et al.
    brain tumour MRIs (figshare, with patient IDs), the COVID-19 class of the
    COVID-19 Radiography Database, and "other medical" images for the router
    (MedMNIST breast ultrasound / retina / abdominal CT / blood smears,
    fracture X-rays, knee X-rays)
  * datasets that were already in v1 keep exactly their v1 split, so v1 and v2
    test results on them are comparable

manifest.csv has one row per image:
  path         file path relative to data/processed_v2
  dataset      which source dataset
  domain       skin | chest_xray | brain_mri | other  (what the router predicts)
  label        the dataset's own class name, unmapped (tasks.py maps it)
  group        patient / lesion id; all images of one group stay in one split
  split        train | val | test
  fitzpatrick  skin type 1-6 where the dataset records it (PAD-UFES-20 only)
  dhash        256-bit perceptual hash, used to remove duplicate images

Splits: v1 datasets keep their v1 split. New datasets keep an official test
set where they have one; otherwise about 1/7 of the groups (patients, lesions)
go to test and 1/7 of the rest to val.

Duplicates: images whose hashes differ in at most NEAR_BITS of 256 bits are
treated as copies of each other (the same picture saved twice, resized or
re-encoded; the Kaggle brain MRI set, for example, contains about 60% of the
figshare slices converted differently). Copies are linked into sets, and in
each set only the images from the best-ranked source are kept: the preferred
dataset first (the original source, which has the patient / lesion grouping),
then test over val over train. Identical images are kept once. If the copies
disagree on the diagnosis (after mapping to the models' classes) the whole set
is dropped. Known copies are also removed by name: ISIC 2019 contains all of
HAM10000, and ISIC 2020 lists its own duplicate pairs. Everything removed is
listed in duplicates.csv.

Hashes are cached in hashes.csv, so re-running only resizes new images.

Usage (from the project folder):
  .venv\\Scripts\\python.exe -I scripts\\prepare_data.py [--raw data\\raw] [--out data\\processed_v2]
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # see common.py: keeps worker processes small

import argparse
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

SHORT_SIDE = 438
SEED = 42
N_FOLDS = 7
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
V1_DATASETS = ["ham10000", "pad_ufes_20", "dermnet", "chest_xray", "brain_mri", "coco"]

# Which copy of a duplicate image to keep: lower number wins.
PRIORITY = {"ham10000": 0, "pad_ufes_20": 1, "isic2019": 2, "isic2020": 3, "dermnet": 4,
            "chest_xray": 0, "rsna_pneumonia": 1, "covid19": 2,
            "brain_figshare": 0, "brain_mri": 1}
# Largest hash difference (bits out of 256) still counted as the same image.
# "other" is exact copies only: blood smears or CT slices look alike without
# being copies, and those images only teach the router what to reject.
NEAR_BITS = {"skin": 12, "chest_xray": 12, "brain_mri": 12, "other": 0}

# MedMNIST: how many images to take from each official split (the router only
# needs examples of what these images look like, not tens of thousands).
MEDMNIST = {"breastmnist": "breast ultrasound", "retinamnist": "retina fundus photo",
            "organamnist": "abdominal CT slice", "bloodmnist": "blood smear"}
MEDMNIST_TAKE = {"train": 2000, "val": 300, "test": 600}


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
    rel = Path(dataset) / Path(src).relative_to(base).with_suffix(".jpg")
    return dict(src=str(src), path=rel.as_posix(), dataset=dataset, domain=domain,
                label=str(label), group=f"{dataset}:{group}", split=split,
                fitzpatrick=fitzpatrick)


# ------------------------------------------------------------ v1 collectors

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
            m = re.match(r"(person\d+)_", p.stem)
            group = m.group(1) if m else re.sub(r"-\d+$", "", p.stem)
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


# ------------------------------------------------------------ v2 collectors

def collect_isic2019(raw: Path):
    """ISIC 2019 minus its HAM10000 part (those images are already in ham10000)."""
    base = raw / "isic2019"
    gt = pd.read_csv(base / "ISIC_2019_Training_GroundTruth.csv")
    meta = pd.read_csv(base / "ISIC_2019_Training_Metadata.csv").set_index("image")
    ham_ids = set(pd.read_csv(raw / "ham10000" / "HAM10000_metadata.csv").image_id)
    files = {p.stem: p for p in images_under(base / "ISIC_2019_Training_Input")}
    label = gt.drop(columns=["image"]).idxmax(axis=1)
    rows, removed = [], []
    for name, lab in zip(gt.image, label):
        if name not in files:
            continue
        lesion = meta.lesion_id.get(name)
        if name.replace("_downsampled", "") in ham_ids or str(lesion).startswith("HAM_"):
            removed.append(dict(path=f"isic2019/{name}.jpg", dataset="isic2019", label=lab,
                                split=None, dhash=None, action="dropped",
                                reason="copy of a HAM10000 image"))
            continue
        group = lesion if isinstance(lesion, str) else name
        rows.append(row(files[name], base / "ISIC_2019_Training_Input", "isic2019", "skin",
                        lab, group))
    print(f"isic2019: {len(rows)} images ({len(removed)} HAM10000 copies left out)")
    return rows, removed


def collect_isic2020(raw: Path):
    """ISIC 2020 images with a specific diagnosis (the 27,000 'unknown' benign
    lesions cannot be mapped to a class). Grouped by patient."""
    base = raw / "isic2020"
    gt = pd.read_csv(base / "ISIC_2020_Training_GroundTruth_v2.csv")
    dup = set(pd.read_csv(base / "ISIC_2020_Training_Duplicates.csv").image_name_2)
    files = {p.stem: p for p in images_under(base / "train")}
    rows, removed = [], []
    for r in gt.itertuples():
        if r.diagnosis == "unknown" or r.image_name not in files:
            continue
        if r.image_name in dup:
            removed.append(dict(path=f"isic2020/{r.image_name}.jpg", dataset="isic2020",
                                label=r.diagnosis, split=None, dhash=None, action="dropped",
                                reason="listed in ISIC_2020_Training_Duplicates.csv"))
            continue
        rows.append(row(files[r.image_name], base / "train", "isic2020", "skin", r.diagnosis,
                        r.patient_id))
    print(f"isic2020: {len(rows)} images with a known diagnosis "
          f"({len(removed)} listed duplicates left out)")
    return rows, removed


def collect_rsna(raw: Path):
    """RSNA Pneumonia: one DICOM per patient. Label = the detailed class:
    Normal / Lung Opacity / No Lung Opacity / Not Normal."""
    base = raw / "rsna_pneumonia"
    cls = (pd.read_csv(base / "stage_2_detailed_class_info.csv")
           .drop_duplicates("patientId").set_index("patientId")["class"])
    folder = base / "stage_2_train_images"
    rows = [row(folder / f"{pid}.dcm", folder, "rsna_pneumonia", "chest_xray", c, pid)
            for pid, c in cls.items() if (folder / f"{pid}.dcm").exists()]
    print(f"rsna_pneumonia: {len(rows)} images")
    return rows


def collect_covid(raw: Path):
    """COVID-19 Radiography Database, COVID class only: its Normal, Lung Opacity
    and Viral Pneumonia classes are copies of RSNA and Kermany images. Used to
    train the router and as an outside test of the chest model (never to train it)."""
    base = raw / "covid19_radiography" / "COVID-19_Radiography_Dataset"
    rows = [row(p, base, "covid19", "chest_xray", "COVID", p.stem)
            for p in images_under(base / "COVID" / "images")]
    print(f"covid19: {len(rows)} images")
    return rows


def collect_figshare(raw: Path):
    """Cheng et al. brain tumour MRI: 3,064 slices in MATLAB v7.3 files, with the patient ID."""
    import h5py
    base = raw / "brain_figshare"
    names = {1: "meningioma", 2: "glioma", 3: "pituitary"}
    rows = []
    for p in sorted(base.glob("[0-9]*.mat"), key=lambda p: int(p.stem)):
        with h5py.File(p, "r") as f:
            c = f["cjdata"]
            label = names[int(c["label"][()].ravel()[0])]
            pid = "".join(chr(int(x)) for x in np.asarray(c["PID"]).ravel())
        rows.append(row(p, base, "brain_figshare", "brain_mri", label, pid))
    print(f"brain_figshare: {len(rows)} images, {len({r['group'] for r in rows})} patients")
    return rows


def collect_medmnist(raw: Path):
    """A fixed random sample of each MedMNIST+ 224 px set, written out as PNG
    files once (data/raw/medmnist/png) so the resize workers can treat them
    like any other image. Official splits are kept."""
    base = raw / "medmnist"
    out_base = base / "png"
    rng = np.random.default_rng(SEED)
    rows = []
    for name in MEDMNIST:
        d = np.load(base / f"{name}_224.npz")
        n_name = 0
        for split, take in MEDMNIST_TAKE.items():
            imgs = d[f"{split}_images"]
            idx = np.sort(rng.choice(len(imgs), size=min(take, len(imgs)), replace=False))
            folder = out_base / name
            folder.mkdir(parents=True, exist_ok=True)
            for i in idx:
                p = folder / f"{split}_{i}.png"
                if not p.exists():
                    Image.fromarray(imgs[i]).save(p)
                rows.append(row(p, out_base, "medmnist", "other", name, f"{name}_{split}_{i}",
                                split=split))
                n_name += 1
        print(f"medmnist {name}: {n_name} images")
    return rows


def collect_fracture(raw: Path):
    """Bone fracture X-rays (elbow, hand, hip, knee, shoulder ...). The set is
    built from rotated copies ('12-rotated1-rotated2 - Copy.jpg'), so the
    copies of one original are grouped and the official splits are ignored."""
    base = raw / "fracture_xray"
    rows = []
    for p in images_under(base):
        orig = re.split(r"-rotated| - Copy", p.stem)[0]
        rows.append(row(p, base, "fracture_xray", "other", p.parent.name, f"{p.parent.name}/{orig}"))
    print(f"fracture_xray: {len(rows)} images")
    return rows


def collect_knee(raw: Path):
    """Knee X-rays (OAI). Files are <patient><L|R>.png; both knees of a patient
    stay in one split. auto_test repeats test with automatic crops, so it is skipped."""
    base = raw / "knee_xray"
    rows = []
    for official in ("train", "val", "test"):
        for p in images_under(base / official):
            rows.append(row(p, base, "knee_xray", "other", f"KL{p.parent.name}",
                            re.sub(r"[LR]$", "", p.stem)))
    print(f"knee_xray: {len(rows)} images")
    return rows


# ---------------------------------------------------------------- processing

def dhash(img: Image.Image, size: int = 16) -> str:
    g = np.asarray(img.convert("L").resize((size + 1, size), Image.Resampling.BILINEAR),
                   dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return np.packbits(bits).tobytes().hex()


def to_uint8(a: np.ndarray) -> np.ndarray:
    """Min-max scale a greyscale array to 0-255."""
    a = a.astype(np.float32)
    lo, hi = float(a.min()), float(a.max())
    return np.zeros(a.shape, np.uint8) if hi <= lo else \
        np.round((a - lo) * (255.0 / (hi - lo))).astype(np.uint8)


def open_any(src: str) -> Image.Image:
    if src.endswith(".dcm"):
        import pydicom
        d = pydicom.dcmread(src)
        a = d.pixel_array
        if a.dtype != np.uint8:
            a = to_uint8(a)
        if str(d.PhotometricInterpretation) == "MONOCHROME1":
            a = 255 - a
        return Image.fromarray(a)
    if src.endswith(".mat"):
        import h5py
        with h5py.File(src, "r") as f:
            a = np.asarray(f["cjdata"]["image"]).T  # MATLAB stores column-major
        return Image.fromarray(to_uint8(a))
    return Image.open(src)


def process(job):
    src, dst = job
    try:
        im = open_any(src)
        w, h = im.size
        scale = SHORT_SIDE / min(w, h)
        if getattr(im, "format", None) == "JPEG" and scale < 1:
            im.draft("RGB", (int(w * scale) + 1, int(h * scale) + 1))  # faster decode
        im = ImageOps.exif_transpose(im)
        gray = im.mode in ("1", "L", "LA", "I", "I;16", "F")
        if im.mode in ("I", "I;16", "F"):
            im = Image.fromarray(to_uint8(np.asarray(im)))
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


def carry_v1_splits(df: pd.DataFrame, v1_manifest: Path) -> pd.DataFrame:
    """v1 datasets: keep each image's v1 split; drop images v1 dropped."""
    v1 = pd.read_csv(v1_manifest, usecols=["path", "split"]).set_index("path").split
    old = df.dataset.isin(V1_DATASETS)
    df.loc[old, "split"] = df.loc[old, "path"].map(v1)
    gone = old & df.split.isna()
    print(f"v1 datasets: split carried over for {int((old & ~gone).sum())} images; "
          f"{int(gone.sum())} that v1 dropped (duplicates, unreadable) are dropped again")
    return df[~gone]


def assign_splits(df: pd.DataFrame) -> pd.DataFrame:
    from sklearn.model_selection import StratifiedGroupKFold
    for name, ds in df.groupby("dataset"):
        pool = ds[ds.split.isna()]
        if pool.empty:
            continue
        has_test = (ds.split == "test").any()
        fold = np.empty(len(pool), dtype=int)
        cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        for k, (_, idx) in enumerate(cv.split(pool, pool.label, pool.group)):
            fold[idx] = k
        split = np.where(fold == 0, "val", "train")
        if not has_test:
            split = np.where(fold == 1, "test", split)
        df.loc[pool.index, "split"] = split
    return df


def canonical_labels(df: pd.DataFrame) -> pd.Series:
    """The class each image means to the specialist models (None if it is not
    used by one), so duplicates from two datasets can be compared."""
    from tasks import TASKS
    out = pd.Series([None] * len(df), index=df.index, dtype=object)
    for task, spec in TASKS.items():
        if task == "router":
            continue
        m = df.dataset.isin(spec["datasets"] + spec.get("external", []))
        lab = df.loc[m, "label"]
        out[m] = lab.map(spec["mapping"]) if "mapping" in spec else lab
    return out


def hash_bits(hashes: pd.Series) -> np.ndarray:
    """256-bit hex hashes -> (n, 4) uint64 for fast Hamming distances."""
    raw = np.frombuffer(bytes.fromhex("".join(hashes)), dtype=np.uint8).reshape(len(hashes), 32)
    return raw.view(np.uint64)


def near_duplicate_sets(df: pd.DataFrame, max_bits: int, chunk: int = 96) -> np.ndarray:
    """Set id per row (-1 = no copy within max_bits). Pairs are linked across
    the whole frame, so call it once per domain."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    bits = hash_bits(df.dhash)
    n = len(bits)
    rows, cols = [], []
    for s in range(0, n, chunk):
        d = np.bitwise_count(bits[s:s + chunk, None, :] ^ bits[None, :, :]).sum(-1)
        i, j = np.nonzero(d <= max_bits)
        keep = j > i + s
        rows.append(i[keep] + s)
        cols.append(j[keep])
    r, c = np.concatenate(rows), np.concatenate(cols)
    _, comp = connected_components(coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)),
                                   directed=False)
    size = np.bincount(comp)
    return np.where(size[comp] > 1, comp, -1)


def drop_duplicates(df: pd.DataFrame):
    """Returns (deduplicated df, report of every image that had a duplicate)."""
    df = df.assign(canon=canonical_labels(df), set_id="")
    for domain, g in df.groupby("domain"):
        ids = near_duplicate_sets(g, NEAR_BITS[domain])
        df.loc[g.index, "set_id"] = [f"{domain}:{k}" if k >= 0 else "" for k in ids]
    dup = df[df.set_id != ""].copy()
    split_order = {"test": 0, "val": 1, "train": 2}
    dup["rank"] = dup.dataset.map(PRIORITY).fillna(9) * 10 + dup.split.map(split_order)
    dup["action"] = "dropped"
    dup["reason"] = "copy in a better-ranked source or split"
    conflicts = 0
    for _, g in dup.groupby("set_id"):
        if g.canon.dropna().nunique() > 1:
            dup.loc[g.index, "reason"] = "copies disagree on the diagnosis"
            conflicts += 1
            continue
        best = g[g["rank"] == g["rank"].min()]
        keep = best.drop_duplicates("dhash").index  # identical images: one copy
        dup.loc[keep, "action"] = "kept"
        dup.loc[best.index.difference(keep), "reason"] = "identical copy"
    drop = dup.index[dup.action == "dropped"]
    sets = dup.groupby("set_id")
    cross_ds = sets.dataset.nunique().gt(1).sum()
    cross_split = sets.split.nunique().gt(1).sum()
    print(f"duplicates (within {NEAR_BITS} bits): {len(dup)} images in {sets.ngroups} sets "
          f"(largest {sets.size().max()}; {cross_ds} span two datasets, {cross_split} span two "
          f"splits, {conflicts} disagree on the diagnosis); dropped {len(drop)}")
    print(dup[dup.action == "dropped"].groupby(["dataset", "split", "reason"]).size().to_string())
    report = dup.sort_values(["set_id", "rank"])[
        ["path", "dataset", "label", "split", "dhash", "set_id", "action", "reason"]]
    return df.drop(index=drop).drop(columns=["canon", "set_id"]), report


def main():
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=root / "data" / "raw")
    ap.add_argument("--out", type=Path, default=root / "data" / "processed_v2")
    ap.add_argument("--v1-manifest", type=Path, default=root / "data" / "processed" / "manifest.csv")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))  # for tasks.py (needed with -I)
    args.out.mkdir(parents=True, exist_ok=True)

    rows, removed = [], []
    for collect in (collect_ham, collect_pad, collect_dermnet, collect_chest_xray,
                    collect_brain_mri, collect_coco, collect_isic2019, collect_isic2020,
                    collect_rsna, collect_covid, collect_figshare, collect_medmnist,
                    collect_fracture, collect_knee):
        got = collect(args.raw)
        if isinstance(got, tuple):
            got, gone = got
            removed += gone
        rows += got
    df = pd.DataFrame(rows)
    df = carry_v1_splits(df, args.v1_manifest).reset_index(drop=True)

    cache_csv = args.out / "hashes.csv"
    cache = (pd.read_csv(cache_csv).set_index("path").dhash if cache_csv.exists()
             else pd.Series(dtype=object))
    found = {p: h for p, h in zip(df.path, df.path.map(cache))
             if isinstance(h, str) and (args.out / p).exists()}
    todo = [i for i, p in zip(df.index, df.path) if p not in found]
    print(f"\nresizing {len(todo)} images to shorter side {SHORT_SIDE} px with "
          f"{args.workers} workers ({len(found)} already done) ...", flush=True)
    jobs = [(df.src[i], str(args.out / df.path[i])) for i in todo]
    errors = []

    def save_cache():
        pd.DataFrame({"path": list(found), "dhash": list(found.values())}).to_csv(
            cache_csv, index=False)

    with ProcessPoolExecutor(args.workers) as pool:
        for k, (i, (h, err)) in enumerate(zip(todo, pool.map(process, jobs, chunksize=32)), 1):
            if err:
                errors.append((df.src[i], err))
            else:
                found[df.path[i]] = h
            if k % 10000 == 0:
                print(f"  {k}/{len(jobs)}", flush=True)
                save_cache()
    save_cache()
    df["dhash"] = df.path.map(found)
    if errors:
        print(f"{len(errors)} unreadable images skipped, e.g. {errors[0]}")
        for src, err in errors:
            removed.append(dict(path=src, dataset="", label="", split=None, dhash=None,
                                action="dropped", reason=f"unreadable: {err}"))
    df = df[df.dhash.notna()].reset_index(drop=True)

    df = assign_splits(df)
    df, dup_report = drop_duplicates(df)
    pd.concat([pd.DataFrame(removed), dup_report]).to_csv(args.out / "duplicates.csv", index=False)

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
