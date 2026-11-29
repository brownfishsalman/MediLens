"""Download the extra datasets for the quality-first rebuild (2026-11-26) into data/raw/.

  folder                what                                            for
  isic2019/             ISIC 2019 training set, 25,331 dermoscopy        skin model
                        images, 8 classes (MEL NV BCC AK BKL DF VASC SCC),
                        labels + metadata. CC BY-NC.
  isic2020/             ISIC 2020 training set, 33,126 dermoscopy        skin model (melanoma)
                        images (melanoma vs benign), labels + the
                        organisers' duplicate list. CC BY-NC.
  brain_figshare/       Cheng et al. brain tumour MRI (3,064 slices,     brain MRI: patient-level
                        233 patients, with patient IDs). CC BY 4.0.      splits
  medmnist/             MedMNIST+ 224 px: breast ultrasound, retina      router "other medical"
                        fundus, abdominal CT, blood microscopy. CC BY 4.0.
  fracture_xray/        Kaggle: bone-fracture multi-region X-rays        router "other medical"
  knee_xray/            Kaggle: knee osteoarthritis X-rays               router "other medical"
  covid19_radiography/  Kaggle: COVID-19 Radiography Database (adult     adult chest X-rays
                        normal / viral pneumonia chest X-rays)

Not here, because they need your own account or a request form:
  RSNA Pneumonia Detection Challenge (Kaggle login + accept the competition rules)
  Fitzpatrick17k (request form at github.com/mattgroh/fitzpatrick17k)

Every file is checked against the size the server reports; zips are extracted
next to themselves and then deleted. Already finished items are skipped, so the
script can be re-run after an interruption.

Usage (from the project folder):
  .venv\\Scripts\\python.exe -I scripts\\download_more_data.py [--only isic2019 ...] [--keep-zips]
"""

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
UA = {"User-Agent": "dataset-downloader/1.0"}
ISIC = "https://isic-archive.s3.amazonaws.com/challenges/"
ZENODO = "https://zenodo.org/records/10519652/files/"
KAGGLE_DL = "https://www.kaggle.com/api/v1/datasets/download/"

FILES = {
    "isic2019": [ISIC + "2019/ISIC_2019_Training_GroundTruth.csv",
                 ISIC + "2019/ISIC_2019_Training_Metadata.csv",
                 ISIC + "2019/ISIC_2019_Training_Input.zip"],
    "isic2020": [ISIC + "2020/ISIC_2020_Training_GroundTruth_v2.csv",
                 ISIC + "2020/ISIC_2020_Training_Duplicates.csv",
                 ISIC + "2020/ISIC_2020_Training_JPEG.zip"],
    "brain_figshare": [("https://ndownloader.figshare.com/files/3381290", "brainTumorDataPublic_1-766.zip"),
                       ("https://ndownloader.figshare.com/files/3381296", "brainTumorDataPublic_767-1532.zip"),
                       ("https://ndownloader.figshare.com/files/3381293", "brainTumorDataPublic_1533-2298.zip"),
                       ("https://ndownloader.figshare.com/files/3381302", "brainTumorDataPublic_2299-3064.zip"),
                       ("https://ndownloader.figshare.com/files/7005344", "cvind.mat"),
                       ("https://ndownloader.figshare.com/files/51340418", "README.txt")],
    "medmnist": [ZENODO + n + "?download=1" for n in
                 ("breastmnist_224.npz", "retinamnist_224.npz", "organamnist_224.npz", "bloodmnist_224.npz")],
    # Kaggle public datasets as plain zips, each in a short folder: kagglehub's own
    # cache path (kaggle\datasets\<owner>\<slug>\versions\N\...) pushed one fracture
    # file to 264 characters, past Windows' 260-character limit.
    "fracture_xray": [(KAGGLE_DL + "bmadushanirodrigo/fracture-multi-region-x-ray-data", "fracture.zip")],
    "knee_xray": [(KAGGLE_DL + "shashwatwork/knee-osteoarthritis-dataset-with-severity", "knee.zip")],
    "covid19_radiography": [(KAGGLE_DL + "tawsifurrahman/covid19-radiography-database", "covid19.zip")],
}
BIG = 200 * 1024**2  # above this, use the parallel range downloader


def remote_size(url: str) -> int | None:
    with requests.get(url, headers={**UA, "Range": "bytes=0-0"}, stream=True,
                      allow_redirects=True, timeout=60) as r:
        r.raise_for_status()
        cr = r.headers.get("Content-Range")
        return int(cr.split("/")[-1]) if cr else None


def fetch(url: str, dest: Path):
    marker = dest.with_name(dest.name + ".extracted")
    if marker.exists():
        print(f"  {dest.name}: already extracted, skipped", flush=True)
        return
    size = remote_size(url)
    if dest.exists() and size and dest.stat().st_size == size:
        print(f"  {dest.name}: already downloaded ({size / 1024**2:,.0f} MB)", flush=True)
    elif size and size > BIG:
        subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "download.py"), url, str(dest),
                        "--connections", "8"], check=True)
    else:
        with requests.get(url, headers=UA, stream=True, allow_redirects=True, timeout=120) as r:
            r.raise_for_status()
            tmp = dest.with_name(dest.name + ".part")
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1024 * 1024):
                    f.write(chunk)
            tmp.replace(dest)
        print(f"  {dest.name}: {dest.stat().st_size / 1024**2:,.1f} MB", flush=True)
    if size and dest.stat().st_size != size:
        raise SystemExit(f"{dest.name}: got {dest.stat().st_size} bytes, server said {size}")


def extract(zip_path: Path, keep: bool):
    marker = zip_path.with_name(zip_path.name + ".extracted")
    if marker.exists():
        return
    with zipfile.ZipFile(zip_path) as z:
        bad = z.testzip()
        if bad:
            raise SystemExit(f"{zip_path.name}: corrupt member {bad}")
        z.extractall(zip_path.parent)  # zipfile drops absolute paths and '..'
        n = len(z.namelist())
    marker.write_text(f"{n} members\n")
    if not keep:
        zip_path.unlink()
    print(f"  {zip_path.name}: extracted {n:,} entries{'' if keep else ', zip deleted'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=[*FILES])
    ap.add_argument("--keep-zips", action="store_true")
    args = ap.parse_args()
    wanted = args.only or [*FILES]

    for folder, items in FILES.items():
        if folder not in wanted:
            continue
        out = RAW / folder
        out.mkdir(parents=True, exist_ok=True)
        print(f"{folder}:", flush=True)
        for item in items:
            url, name = item if isinstance(item, tuple) else (item, item.rsplit("/", 1)[1].split("?")[0])
            dest = out / name
            fetch(url, dest)
            if name.endswith(".zip"):
                extract(dest, args.keep_zips)
    print("done", flush=True)


if __name__ == "__main__":
    main()
