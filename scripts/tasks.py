"""What each of the four models predicts, and which images it is trained and tested on.

Every script (train, evaluate, export) reads the task definitions from here,
so class order and test sets are the same everywhere.

Version 2 (2026-11-26): more skin datasets (ISIC 2019, ISIC 2020), RSNA
Pneumonia for adult chest X-rays with a third chest class, and the figshare
brain MRIs with patient IDs. v1 is in archive/v1_scripts/tasks.py.
"""

import pandas as pd

from common import load_manifest

# Skin lesions: every dataset's label names are mapped onto HAM10000's seven classes.
#  * HAM10000: akiec bcc bkl df mel nv vasc (unchanged)
#  * PAD-UFES-20: its SCC class includes Bowen's disease, which HAM10000 files
#    under akiec ("actinic keratosis / intraepithelial carcinoma"), so ACK and
#    SCC both map to akiec. Seborrheic keratosis is a HAM10000 "benign keratosis".
#  * ISIC 2019: same idea (AK and SCC -> akiec).
#  * ISIC 2020: only images with a specific diagnosis; seborrheic keratosis,
#    lentigo and lichen-planus-like keratosis are HAM10000's "benign keratosis"
#    group. Rare ones without a matching class (cafe-au-lait macule, atypical
#    melanocytic proliferation) are not used.
SKIN_MAP = {
    "akiec": "akiec", "bcc": "bcc", "bkl": "bkl", "df": "df", "mel": "mel", "nv": "nv",
    "vasc": "vasc",
    "ACK": "akiec", "SCC": "akiec", "BCC": "bcc", "MEL": "mel", "NEV": "nv", "SEK": "bkl",
    "AK": "akiec", "BKL": "bkl", "DF": "df", "VASC": "vasc", "NV": "nv",
    "melanoma": "mel", "nevus": "nv", "seborrheic keratosis": "bkl", "lentigo NOS": "bkl",
    "solar lentigo": "bkl", "lichenoid keratosis": "bkl",
}

# Chest X-rays: Kermany (children; NORMAL / PNEUMONIA) and RSNA (adults). RSNA
# also has 11,821 X-rays that are "No Lung Opacity / Not Normal": something is
# abnormal, but not pneumonia. Calling those "normal" would be wrong, so they
# form a third class. The COVID-19 Radiography Database's COVID images are an
# outside test only: a COVID-19 pneumonia X-ray should come out as pneumonia.
CHEST_MAP = {"NORMAL": "NORMAL", "PNEUMONIA": "PNEUMONIA",
             "Normal": "NORMAL", "Lung Opacity": "PNEUMONIA",
             "No Lung Opacity / Not Normal": "OTHER_ABNORMAL", "COVID": "PNEUMONIA"}

TASKS = {
    "router": dict(
        classes=["skin", "chest_xray", "brain_mri", "other"],
        datasets=None,  # all of them
        label_col="domain",
        names={"skin": "skin photo", "chest_xray": "chest X-ray", "brain_mri": "brain MRI",
               "other": "other (not supported)"},
    ),
    "skin": dict(
        classes=["mel", "nv", "bcc", "akiec", "bkl", "df", "vasc"],
        datasets=["ham10000", "pad_ufes_20", "isic2019", "isic2020"],
        label_col="label",
        mapping=SKIN_MAP,
        names={"mel": "melanoma", "nv": "mole (nevus)", "bcc": "basal cell carcinoma",
               "akiec": "actinic keratosis / SCC", "bkl": "benign keratosis",
               "df": "dermatofibroma", "vasc": "vascular lesion"},
    ),
    "chest_xray": dict(
        classes=["NORMAL", "PNEUMONIA", "OTHER_ABNORMAL"],
        datasets=["chest_xray", "rsna_pneumonia"],
        external=["covid19"],
        label_col="label",
        mapping=CHEST_MAP,
        names={"NORMAL": "normal", "PNEUMONIA": "pneumonia",
               "OTHER_ABNORMAL": "other abnormality (not pneumonia)"},
    ),
    "brain_mri": dict(
        classes=["glioma", "meningioma", "notumor", "pituitary"],
        datasets=["brain_mri", "brain_figshare"],
        label_col="label",
        names={"glioma": "glioma", "meningioma": "meningioma", "notumor": "no tumour",
               "pituitary": "pituitary tumour"},
    ),
}


def task_frame(task: str, split: str | None = None, manifest: pd.DataFrame | None = None,
               external: bool = False):
    """Rows of the manifest used by `task`, with a `target` column holding the
    class name the model should predict. Rows whose label has no mapping are dropped.

    external=True returns the task's outside test set instead (all splits:
    these images are never used to train that model)."""
    spec = TASKS[task]
    df = load_manifest() if manifest is None else manifest
    if external:
        df = df[df.dataset.isin(spec.get("external", []))]
    else:
        if spec["datasets"] is not None:
            df = df[df.dataset.isin(spec["datasets"])]
        if split is not None:
            df = df[df.split == split]
    target = df[spec["label_col"]]
    if "mapping" in spec:
        target = target.map(spec["mapping"])
    df = df.assign(target=target)
    df = df[df.target.isin(spec["classes"])]
    return df.reset_index(drop=True)
