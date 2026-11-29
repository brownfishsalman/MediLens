"""What each of the four models predicts, and which images it is trained and tested on.

Every script (train, evaluate, export, quantize) reads the task definitions
from here, so class order and test sets are the same everywhere.
"""

import pandas as pd

from common import load_manifest

# Skin lesions: HAM10000 (dermoscopy) and PAD-UFES-20 (phone photos) use
# different label names. Both are mapped onto HAM10000's seven classes.
# PAD-UFES-20's SCC class includes Bowen's disease, which HAM10000 files under
# akiec ("actinic keratosis / intraepithelial carcinoma"), so ACK and SCC both
# map to akiec. Seborrheic keratosis is one of HAM10000's "benign keratosis" types.
SKIN_MAP = {
    "akiec": "akiec", "bcc": "bcc", "bkl": "bkl", "df": "df", "mel": "mel", "nv": "nv",
    "vasc": "vasc",
    "ACK": "akiec", "SCC": "akiec", "BCC": "bcc", "MEL": "mel", "NEV": "nv", "SEK": "bkl",
}

TASKS = {
    "router": dict(
        classes=["skin", "chest_xray", "brain_mri", "other"],
        datasets=None,  # all of them
        label_col="domain",
        names={"skin": "skin photo", "chest_xray": "chest X-ray", "brain_mri": "brain MRI",
               "other": "other (not medical)"},
    ),
    "skin": dict(
        classes=["mel", "nv", "bcc", "akiec", "bkl", "df", "vasc"],
        datasets=["ham10000", "pad_ufes_20"],
        label_col="label",
        mapping=SKIN_MAP,
        names={"mel": "melanoma", "nv": "mole (nevus)", "bcc": "basal cell carcinoma",
               "akiec": "actinic keratosis / SCC", "bkl": "benign keratosis",
               "df": "dermatofibroma", "vasc": "vascular lesion"},
    ),
    "chest_xray": dict(
        classes=["NORMAL", "PNEUMONIA"],
        datasets=["chest_xray"],
        label_col="label",
        names={"NORMAL": "normal", "PNEUMONIA": "pneumonia"},
    ),
    "brain_mri": dict(
        classes=["glioma", "meningioma", "notumor", "pituitary"],
        datasets=["brain_mri"],
        label_col="label",
        names={"glioma": "glioma", "meningioma": "meningioma", "notumor": "no tumour",
               "pituitary": "pituitary tumour"},
    ),
}


def task_frame(task: str, split: str | None = None, manifest: pd.DataFrame | None = None):
    """Rows of the manifest used by `task`, with a `target` column holding the
    class name the model should predict. Rows whose label has no mapping are dropped."""
    spec = TASKS[task]
    df = load_manifest() if manifest is None else manifest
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
