"""Shared helpers for evaluation, export and the report: load checkpoints, run
PyTorch or ONNX models over a test set, compute medical metrics, draw charts.

Version 2 (2026-11-26): results go to results/v2. The v1 MobileNetV3 models
(models/<task>/best.pt, 224 px) can still be loaded, to score them on the v2
test sets for a like-for-like comparison."""

import math

import numpy as np
import pandas as pd
import torch
from torchvision.transforms import v2 as T

from common import MODELS, ROOT, ManifestDataset, eval_transform, make_loader, to_input
from tasks import TASKS, task_frame

RESULTS = ROOT / "results" / "v2"
V1_MODELS = ROOT / "models"
TASK_ORDER = ["router", "skin", "chest_xray", "brain_mri"]
TITLES = {"router": "Router", "skin": "Skin lesions", "chest_xray": "Chest X-ray",
          "brain_mri": "Brain MRI"}

# v1 classes (only the chest model changed: v2 adds OTHER_ABNORMAL).
V1_CLASSES = {"router": ["skin", "chest_xray", "brain_mri", "other"],
              "skin": ["mel", "nv", "bcc", "akiec", "bkl", "df", "vasc"],
              "chest_xray": ["NORMAL", "PNEUMONIA"],
              "brain_mri": ["glioma", "meningioma", "notumor", "pituitary"]}


def onnx_path(task: str, kind: str = "fp32"):
    return MODELS / task / f"{task}_{kind}.onnx"


def load_model(task: str, checkpoint: str = "best.pt"):
    import timm
    ck = torch.load(MODELS / task / checkpoint, map_location="cpu", weights_only=True)
    if ck["classes"] != TASKS[task]["classes"]:
        raise SystemExit(f"{task}: checkpoint classes {ck['classes']} differ from tasks.py")
    model = timm.create_model(ck["model"], pretrained=False, num_classes=len(ck["classes"]))
    model.load_state_dict(ck["state_dict"])
    return model.eval()


def load_v1_model(task: str):
    import timm
    ck = torch.load(V1_MODELS / task / "best.pt", map_location="cpu", weights_only=True)
    model = timm.create_model(ck["model"], pretrained=False, num_classes=len(ck["classes"]))
    model.load_state_dict(ck["state_dict"])
    return model.eval()


def v1_eval_transform():
    """v1 preprocessing: shorter side 256, centre crop 224."""
    return T.Compose([T.Resize(256, antialias=True), T.CenterCrop(224),
                      T.ToImage(), T.ToPureTensor()])


def dataset_for(df: pd.DataFrame, task: str, v1: bool = False) -> ManifestDataset:
    return ManifestDataset(df, "target", TASKS[task]["classes"],
                           v1_eval_transform() if v1 else eval_transform())


def loader_for(df: pd.DataFrame, task: str, batch: int = 64, workers: int = 6, v1: bool = False):
    return make_loader(dataset_for(df, task, v1), batch, workers=workers, persistent=False)


def softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def full_fp32():
    """Make CUDA compute in true float32 (no TF32 shortcuts) for reported results."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


TTA_VIEWS = {"none": [()], "hflip": [(), (3,)], "flips4": [(), (3,), (2,), (2, 3)]}


@torch.no_grad()
def torch_logits(model, loader, device, tta: str = "none") -> tuple[np.ndarray, np.ndarray]:
    """Logits in full float32. With test-time augmentation (tta = hflip: the
    image and its mirror image; flips4: also upside down and both), the result
    is the log of the averaged softmax over the views."""
    model = model.to(device).float().eval()
    out, targets = [], []
    for x, y in loader:
        x = to_input(x, device)
        views = [model(x.flip(d) if d else x).float() for d in TTA_VIEWS[tta]]
        if len(views) == 1:
            out.append(views[0].cpu().numpy())
        else:
            p = torch.stack([torch.softmax(v, 1) for v in views]).mean(0)
            out.append(torch.log(p).cpu().numpy())
        targets.append(y.numpy())
    return np.concatenate(out), np.concatenate(targets)


class OnnxModel:
    """ONNX Runtime CPU session for a model with input "image" [1, 3, H, W]."""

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


def auroc_per_class(targets: np.ndarray, probs: np.ndarray, classes: list) -> dict:
    """One-vs-rest area under the ROC curve for each class (how well the
    model's probability ranks that class above the others, at any threshold)."""
    from sklearn.metrics import roc_auc_score
    out = {}
    for k, c in enumerate(classes):
        y = targets == k
        out[c] = float(roc_auc_score(y, probs[:, k])) if 0 < y.sum() < len(y) else math.nan
    return out


def expected_calibration_error(probs: np.ndarray, targets: np.ndarray, bins: int = 15) -> float:
    """Average gap between confidence and accuracy, over 15 confidence bins
    weighted by how many images fall in each (0 = perfectly calibrated)."""
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    err = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            err += m.mean() * abs((pred[m] == targets[m]).mean() - conf[m].mean())
    return float(err)


def fit_temperature(logits: np.ndarray, targets: np.ndarray) -> float:
    """Temperature T that minimises the negative log-likelihood of softmax(logits / T).
    Fitted on validation images; dividing by T never changes the predicted class."""
    from scipy.optimize import minimize_scalar

    def nll(log_t):
        z = logits / math.exp(log_t)
        z = z - z.max(1, keepdims=True)
        return float(-(z[np.arange(len(z)), targets] - np.log(np.exp(z).sum(1))).mean())

    return float(math.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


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
