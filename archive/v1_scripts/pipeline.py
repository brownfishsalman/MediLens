"""Shared helpers for steps 3-8: load checkpoints, run PyTorch or ONNX models
over a test set, compute medical metrics, and draw charts."""

import math

import numpy as np
import pandas as pd
import torch

from common import MODELS, ROOT, ManifestDataset, eval_transform, make_loader, to_input
from tasks import TASKS, task_frame

RESULTS = ROOT / "results"
TASK_ORDER = ["router", "skin", "chest_xray", "brain_mri"]
TITLES = {"router": "Router", "skin": "Skin lesions", "chest_xray": "Chest X-ray",
          "brain_mri": "Brain MRI"}

# What --variant means in evaluate.py, and which ONNX file it reads.
ONNX_VARIANTS = {"fp32_onnx": "fp32", "int8": "int8",
                 "qat_fp32_onnx": "qat_fp32", "qat_int8": "qat_int8",
                 "int8_u8": "int8_u8", "qat_int8_u8": "qat_int8_u8",
                 "qat2_fp32_onnx": "qat2_fp32", "qat2_int8": "qat2_int8",
                 "qat2_int8_u8": "qat2_int8_u8"}


def onnx_path(task: str, kind: str):
    """kind: fp32 | int8 | qat_fp32 | qat_int8"""
    return MODELS / task / f"{task}_{kind}.onnx"


def load_model(task: str, checkpoint: str = "best.pt"):
    import timm
    ck = torch.load(MODELS / task / checkpoint, map_location="cpu", weights_only=True)
    if ck["classes"] != TASKS[task]["classes"]:
        raise SystemExit(f"{task}: checkpoint classes {ck['classes']} differ from tasks.py")
    model = timm.create_model(ck["model"], pretrained=False, num_classes=len(ck["classes"]))
    model.load_state_dict(ck["state_dict"])
    return model.eval()


def dataset_for(df: pd.DataFrame, task: str) -> ManifestDataset:
    return ManifestDataset(df, "target", TASKS[task]["classes"], eval_transform())


def loader_for(df: pd.DataFrame, task: str, batch: int = 64, workers: int = 6):
    return make_loader(dataset_for(df, task), batch, workers=workers, persistent=False)


def softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def full_fp32():
    """Make CUDA compute in true float32 (no TF32 shortcuts) for reported results."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


@torch.no_grad()
def torch_logits(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model = model.to(device).float().eval()
    out, targets = [], []
    for x, y in loader:
        out.append(model(to_input(x, device)).float().cpu().numpy())
        targets.append(y.numpy())
    return np.concatenate(out), np.concatenate(targets)


class OnnxModel:
    """ONNX Runtime CPU session for a model with input "image" [1, 3, 224, 224]."""

    def __init__(self, path, threads: int | None = None):
        import onnxruntime as ort
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
            so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Logits for a float32 batch of any size (run one image at a time)."""
        return np.concatenate([self.sess.run(None, {"image": x[i:i + 1]})[0]
                               for i in range(len(x))])


def onnx_logits(path, loader) -> tuple[np.ndarray, np.ndarray]:
    model = OnnxModel(path)
    out, targets = [], []
    for x, y in loader:
        out.append(model(to_input(x).numpy()))
        targets.append(y.numpy())
    return np.concatenate(out), np.concatenate(targets)


# ------------------------------------------------------------------ metrics

def wilson(k: int, n: int, z: float = 1.96):
    """95% confidence interval for a proportion k/n (Wilson score)."""
    if n == 0:
        return [math.nan, math.nan]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def classification_metrics(targets: np.ndarray, pred: np.ndarray, classes: list) -> dict:
    K = len(classes)
    cm = np.zeros((K, K), dtype=int)
    np.add.at(cm, (targets, pred), 1)
    N = int(cm.sum())
    per_class, f1s = {}, []
    for k, c in enumerate(classes):
        tp = int(cm[k, k])
        fn = int(cm[k].sum()) - tp
        fp = int(cm[:, k].sum()) - tp
        tn = N - tp - fn - fp
        sens = tp / (tp + fn) if tp + fn else math.nan
        prec = tp / (tp + fp) if tp + fp else 0.0
        f1s.append(2 * prec * sens / (prec + sens) if prec + sens else 0.0)
        per_class[c] = {"n": tp + fn, "tp": tp, "fn": fn, "fp": fp, "tn": tn,
                        "sensitivity": sens, "sensitivity_ci95": wilson(tp, tp + fn),
                        "specificity": tn / (tn + fp) if tn + fp else math.nan}
    return {"n": N, "accuracy": float(np.trace(cm) / N),
            "accuracy_ci95": wilson(int(np.trace(cm)), N),
            "balanced_accuracy": float(np.nanmean([v["sensitivity"] for v in per_class.values()])),
            "macro_f1": float(np.mean(f1s)),
            "per_class": per_class, "confusion_matrix": cm.tolist()}


def group_accuracy(groups: pd.Series, correct: np.ndarray) -> dict:
    out = {}
    for g in sorted(groups.unique(), key=str):
        m = (groups == g).to_numpy()
        k, n = int(correct[m].sum()), int(m.sum())
        out[str(g)] = {"n": n, "correct": k, "accuracy": k / n, "ci95": wilson(k, n)}
    return out


FITZ_NAMES = {1.0: "I", 2.0: "II", 3.0: "III", 4.0: "IV", 5.0: "V", 6.0: "VI"}


def fitzpatrick_groups(df: pd.DataFrame) -> pd.Series:
    return df.fitzpatrick.map(FITZ_NAMES).fillna("not recorded")


# ------------------------------------------------------------------ charts
# Light chart surface, ink and series colours from the reference palette
# (first three categorical slots validate for colour-blind readers).

SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
SERIES = {"fp32": "#2a78d6", "int8": "#eb6834", "qat_int8": "#1baf7a", "qat2_int8": "#eda100"}
SERIES_LABEL = {"fp32": "FP32", "int8": "int8 (PTQ)", "qat_int8": "int8 (QAT)",
                "qat2_int8": "int8 (QAT + distillation)"}
INT8_CANDIDATES = ["int8", "qat_int8", "qat2_int8"]  # in the order they were made
BLUE_RAMP = [SURFACE, "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95",
             "#0d366b"]


def chart_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.titlesize": 10.5, "axes.titleweight": "semibold", "axes.titlelocation": "left",
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2,
        "ytick.labelcolor": INK2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.6,
        "legend.frameon": False, "legend.labelcolor": INK2})
    return plt


def plot_confusion(cm, labels: list, title: str, path):
    """Rows = true class. Colour = share of the true class (row %), so rare
    classes are as readable as common ones; each cell shows count and row %."""
    from matplotlib.colors import LinearSegmentedColormap
    plt = chart_style()
    cm = np.asarray(cm)
    rows = cm / np.clip(cm.sum(1, keepdims=True), 1, None)
    K = len(labels)
    side = 1.6 + 0.78 * K
    fig, ax = plt.subplots(figsize=(side + 1.3, side))
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    im = ax.imshow(rows, cmap=cmap, vmin=0, vmax=1)
    for i in range(K):
        for j in range(K):
            dark = rows[i, j] > 0.5
            ax.text(j, i, f"{cm[i, j]}\n{rows[i, j]:.0%}", ha="center", va="center",
                    fontsize=8 if K > 5 else 9, color="#ffffff" if dark else INK,
                    fontweight="semibold" if i == j else "normal")
    ax.set_xticks(range(K), labels, rotation=35 if K > 3 else 0,
                  ha="right" if K > 3 else "center")
    ax.set_yticks(range(K), labels)
    ax.set_xticks(np.arange(-.5, K), minor=True)
    ax.set_yticks(np.arange(-.5, K), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)  # 2px surface gap between cells
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, format=lambda v, _: f"{v:.0%}")
    cb.set_label("share of the true class", color=INK2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
