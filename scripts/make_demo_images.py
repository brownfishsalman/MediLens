"""Demo images for trying MediLens on a phone, with what the app should say.

Picks images from the v2 TEST split only (never used for training or choosing
anything), copies the original files (full resolution, as a person would have
them; RSNA DICOMs are converted to PNG the way prepare_data.py reads them), then
runs every copied file through the v2 ONNX models exactly like the app does
(same decode, resize, crop, mirror views and temperatures; see
make_android_fixtures.py) and writes the expected result next to them.

Most folders hold images the models got right with high confidence (a demo of
how each result looks); "5 Tricky cases" shows the app's other behaviours and a
known weak spot.

Usage (from the project folder):
  .venv\\Scripts\\python.exe -I scripts\\make_demo_images.py <output folder>
"""

import json
import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # our scripts only (-I drops cwd)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import prepare_data as prep  # noqa: E402
from common import ROOT, eval_transform  # noqa: E402
from make_android_fixtures import app_probabilities, decode_like_prepare_data, reference_input  # noqa: E402
from pipeline import OnnxModel, softmax  # noqa: E402

MODELS = ROOT / "models" / "final"
PRED = ROOT / "results" / "v2" / "predictions"
TASKS = ["router", "skin", "chest_xray", "brain_mri"]
PRED_FILES = {"router": "router_fp32_onnx", "skin": "skin_fp32_hflip",
              "chest_xray": "chest_xray_fp32_onnx", "brain_mri": "brain_mri_fp32_hflip"}
rng = np.random.default_rng(7)

# Mirrors medilens data/Outcome.kt -----------------------------------------------
DOCTOR, CHECKUP, LOW = "See a doctor soon", "Worth a check-up", "Low concern"
FINDINGS = {  # key: (headline, level)
    "skin": {"mel": ("Possible melanoma", DOCTOR), "nv": ("Looks like a common mole", LOW),
             "bcc": ("Possible basal cell carcinoma", DOCTOR), "akiec": ("Possible sun-damage spot", DOCTOR),
             "bkl": ("Looks like a harmless skin growth", LOW), "df": ("Looks like a dermatofibroma", LOW),
             "vasc": ("Looks like a blood-vessel spot", LOW)},
    "chest_xray": {"NORMAL": ("This X-ray looks normal", LOW),
                   "PNEUMONIA": ("Signs that may mean pneumonia", DOCTOR),
                   "OTHER_ABNORMAL": ("Something on this X-ray looks unusual", CHECKUP)},
    "brain_mri": {"notumor": ("No signs of a brain tumour", LOW), "glioma": ("Possible glioma", DOCTOR),
                  "meningioma": ("Possible meningioma", DOCTOR), "pituitary": ("Possible pituitary tumour", DOCTOR)},
}
SHORT = {"mel": "melanoma", "nv": "mole", "bcc": "basal cell carcinoma", "akiec": "sun-damage spot",
         "bkl": "harmless skin growth", "df": "dermatofibroma", "vasc": "blood-vessel spot",
         "PNEUMONIA": "pneumonia", "OTHER_ABNORMAL": "other change", "glioma": "glioma",
         "meningioma": "meningioma", "pituitary": "pituitary tumour"}
KIND = {"skin": "skin spot", "chest_xray": "chest X-ray", "brain_mri": "brain MRI scan"}


def confidence(p):
    return "fairly sure" if p >= 0.8 else "somewhat sure" if p >= 0.55 else "isn't sure"


def outcome(router: dict, spec: dict | None, task: str | None) -> dict:
    top_cat = max(router, key=router.get)
    if task is None:
        kind = "not_supported" if top_cat == "other" and router["other"] >= 0.5 else "ask"
        return {"kind": kind}
    ranked = sorted(spec.items(), key=lambda kv: -kv[1])
    key, p = ranked[0]
    headline, level = FINDINGS[task][key]
    serious = next(((k, q) for k, q in ranked[1:] if FINDINGS[task][k][1] == DOCTOR and q >= 0.2), None)
    caution = serious if level != DOCTOR and serious else None
    if caution and level == LOW:
        level = CHECKUP
    return {"kind": "result", "key": key, "p": p, "headline": headline, "level": level,
            "confidence": confidence(p), "caution": caution,
            "alternative": ranked[1][0] if p < 0.55 else None,
            "type_uncertain": router[task] < 0.8}


def app_task(router: dict) -> str | None:
    top = max(router, key=router.get)
    return top if top != "other" and router[top] >= 0.5 else None


# Candidates from the saved test-set predictions ---------------------------------
def calibrated(task: str) -> pd.DataFrame:
    meta = json.loads((MODELS / f"{task}_fp32.json").read_text())
    df = pd.read_csv(PRED / f"{PRED_FILES[task]}.csv")
    cols = [f"p_{c}" for c in meta["classes"]]
    z = np.log(np.clip(df[cols].to_numpy(np.float64), 1e-12, None)) / meta["temperature"]
    df[cols] = softmax(z)
    return df.set_index("path")


def candidates() -> pd.DataFrame:
    router = calibrated("router")
    rows = []
    for task in ("skin", "chest_xray", "brain_mri"):
        spec = calibrated(task)
        cls = [c[2:] for c in spec.columns if c.startswith("p_")]
        for path, r in spec.iterrows():
            rp = {c: router.at[path, f"p_{c}"] for c in ("skin", "chest_xray", "brain_mri", "other")}
            sp = {c: r[f"p_{c}"] for c in cls}
            o = outcome(rp, sp, app_task(rp))
            rows.append(dict(path=path, dataset=r.dataset, domain=task, target=r.target,
                             router_ok=app_task(rp) == task, router_p=rp[task], **o))
    for path, r in router[router.target == "other"].iterrows():
        rp = {c: r[f"p_{c}"] for c in ("skin", "chest_xray", "brain_mri", "other")}
        rows.append(dict(path=path, dataset=r.dataset, domain="other", target="other",
                         router_ok=app_task(rp) is None, router_p=rp["other"],
                         **(outcome(rp, None, None) if app_task(rp) is None else {"kind": "misrouted"})))
    m = pd.read_csv(ROOT / "data" / "processed_v2" / "manifest.csv", usecols=["path", "split", "label"])
    df = pd.DataFrame(rows).merge(m, on="path")
    assert (df.split == "test").all()
    return df


def clean(df):
    """Right kind of image, right answer, fairly sure, no extra caution."""
    return df[df.router_ok & (df.router_p >= 0.9) & (df.kind == "result") & (df.key == df.target)
              & (df.p >= 0.85) & df.caution.isna()]


def pick(df, n, folder, title, **where):
    sel = df
    for k, v in where.items():
        sel = sel[sel[k].isin(v if isinstance(v, list) else [v])]
    if len(sel) < n:
        raise SystemExit(f"only {len(sel)} candidates for {title} {where}")
    idx = rng.choice(len(sel), size=n, replace=False)
    return [(folder, title, p) for p in sel.iloc[sorted(idx)].path]


# Original files -----------------------------------------------------------------
def sources() -> dict:
    raw = ROOT / "data" / "raw"
    src = {}
    for collect in (prep.collect_ham, prep.collect_pad, prep.collect_chest_xray, prep.collect_brain_mri,
                    prep.collect_coco, prep.collect_rsna, prep.collect_knee, prep.collect_fracture,
                    prep.collect_medmnist):
        for r in collect(raw):
            src[r["path"]] = r["src"]
    rows, _ = prep.collect_isic2019(raw)
    src.update({r["path"]: r["src"] for r in rows})
    return src


def copy_original(src: str, dst_stem: Path) -> Path:
    if src.endswith(".dcm"):
        dst = dst_stem.with_suffix(".png")
        prep.open_any(src).save(dst)
    else:
        dst = dst_stem.with_suffix(Path(src).suffix.lower())
        shutil.copyfile(src, dst)
    return dst


def run_app(models, meta, path: Path):
    decoded, *_ = decode_like_prepare_data(path, 438)
    x = reference_input(decoded, 438, eval_transform)
    probs = {}
    for t in TASKS:
        p = app_probabilities(models[t], x, meta[t].get("tta", "none"), float(meta[t]["temperature"]))
        probs[t] = dict(zip(meta[t]["classes"], map(float, p)))
    task = app_task(probs["router"])
    return probs, task, outcome(probs["router"], probs[task] if task else None, task)


def describe(o: dict, task: str | None) -> list[str]:
    if o["kind"] == "not_supported":
        return ["\"MediLens can't check this image\" (it isn't a skin spot, chest X-ray or brain MRI)"]
    if o["kind"] == "ask":
        return ["MediLens asks \"What kind of image is this?\" instead of guessing"]
    lines = [f"{o['level']}: \"{o['headline']}\", MediLens {o['confidence']} ({o['p'] * 100:.0f}%)"]
    if o["caution"]:
        k, q = o["caution"]
        lines.append(f"plus a caution: also some signs of {SHORT[k]} ({q * 100:.0f}%)")
    if o["alternative"]:
        lines.append(f"next most likely: {SHORT.get(o['alternative'], o['alternative'])}")
    if o["type_uncertain"]:
        lines.append(f"and \"MediLens isn't sure this is a {KIND[task]}\", with an option to change it")
    return lines


def main():
    out_root = Path(sys.argv[1])
    out = out_root / "MediLens demo images"
    if out.exists():
        shutil.rmtree(out)
    df = candidates()
    ok = clean(df)
    S, C, B, N, T = "1 Skin spots", "2 Chest X-rays", "3 Brain MRI", "4 Can't be checked", "5 Tricky cases"
    dermo = ["ham10000", "isic2019"]
    plan = [
        *pick(ok, 2, S, "melanoma", target="mel", dataset=dermo),
        *pick(ok, 2, S, "mole", target="nv", dataset=dermo),
        *pick(ok, 1, S, "basal cell carcinoma", target="bcc", dataset=dermo),
        *pick(ok, 1, S, "sun-damage spot", target="akiec", dataset=dermo),
        *pick(ok, 1, S, "harmless skin growth", target="bkl", dataset=dermo),
        *pick(ok, 1, S, "dermatofibroma", target="df", dataset=dermo),
        *pick(ok, 1, S, "blood-vessel spot", target="vasc", dataset=dermo),
        *pick(ok, 1, S, "phone photo - basal cell carcinoma", target="bcc", dataset="pad_ufes_20"),
        *pick(ok, 1, S, "phone photo - harmless skin growth", target="bkl", dataset="pad_ufes_20"),
        *pick(ok, 2, C, "child - normal", target="NORMAL", dataset="chest_xray"),
        *pick(ok, 2, C, "child - pneumonia", target="PNEUMONIA", dataset="chest_xray"),
        *pick(ok, 1, C, "adult - normal", target="NORMAL", dataset="rsna_pneumonia"),
        *pick(ok, 1, C, "adult - pneumonia", target="PNEUMONIA", dataset="rsna_pneumonia"),
        *pick(ok, 1, C, "adult - other change", target="OTHER_ABNORMAL", dataset="rsna_pneumonia"),
        *pick(ok, 2, B, "no tumour", target="notumor", dataset="brain_mri"),
        *pick(ok, 2, B, "glioma", target="glioma", dataset="brain_mri"),
        *pick(ok, 2, B, "meningioma", target="meningioma", dataset="brain_mri"),
        *pick(ok, 2, B, "pituitary tumour", target="pituitary", dataset="brain_mri"),
    ]
    other = df[(df.domain == "other") & (df.kind == "not_supported") & (df.router_p >= 0.9)]
    plan += [
        *pick(other, 3, N, "everyday photo", dataset="coco"),
        *pick(other, 1, N, "knee X-ray", dataset="knee_xray"),
        *pick(other, 1, N, "bone X-ray", dataset="fracture_xray"),
        *pick(other, 1, N, "blood cells", label="bloodmnist"),
    ]
    skin = df[(df.domain == "skin") & df.router_ok & (df.router_p >= 0.9) & (df.kind == "result")
              & df.dataset.isin(dermo)]
    # Margins keep these cases stable against the phone's slightly different JPEG decoding.
    caution_p = skin.caution.map(lambda c: c[1] if isinstance(c, tuple) else 0.0)
    caution = skin[(skin.key == skin.target) & skin.target.isin(["nv", "bkl"]) & (caution_p >= 0.25)
                   & (skin.p >= 0.6)]
    unsure = skin[(skin.key == skin.target) & (skin.p < 0.5) & (skin.p >= 0.4) & skin.caution.isna()]
    missed = df[(df.dataset == "rsna_pneumonia") & (df.target == "PNEUMONIA") & df.router_ok
                & (df.key == "OTHER_ABNORMAL") & (df.p >= 0.6)]
    plan += [
        *pick(caution, 1, T, "harmless, but with a caution"),
        *pick(unsure, 1, T, "MediLens isn't sure"),
        *pick(missed, 1, T, "adult pneumonia called other change"),
    ]
    ask = df[df.kind == "ask"]
    print(f"router 'ask' cases in the test set: {len(ask)}")
    if len(ask):
        plan += pick(ask, 1, T, "MediLens asks what kind of image")

    src = sources()
    models = {t: OnnxModel(MODELS / f"{t}_fp32.onnx") for t in TASKS}
    meta = {t: json.loads((MODELS / f"{t}_fp32.json").read_text()) for t in TASKS}
    counters, key_lines, by_path = {}, [], df.set_index("path")
    for folder, title, path in plan:
        d = out / folder
        d.mkdir(parents=True, exist_ok=True)
        n = counters[folder] = counters.get(folder, 0) + 1
        dst = copy_original(src[path], d / f"{folder[0]}-{n:02d} {title}.x")
        probs, task, o = run_app(models, meta, dst)
        e = by_path.loc[path]
        same = o["kind"] == e.kind and (o["kind"] != "result" or (o["key"], o["level"]) == (e.key, e.level))
        if not same:
            print(f"  NOTE {dst.name}: from the original file the app gives {o}; "
                  f"the test prediction was {e.kind} {e.key} {e.level}")
        rel = dst.relative_to(out).as_posix()
        key_lines.append((folder, dst.name, describe(o, task), path))
        print(f"{rel:60s} {describe(o, task)[0]}")

    write_key(out, key_lines)
    zip_path = out_root / "MediLens demo images.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(out_root))
    print(f"wrote {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB)")


SOURCES = {
    "ham10000": "HAM10000 (dermatoscope photo)", "isic2019": "ISIC 2019 (dermatoscope photo)",
    "pad_ufes_20": "PAD-UFES-20 (smartphone photo)", "chest_xray": "Kermany paediatric chest X-rays",
    "rsna_pneumonia": "RSNA Pneumonia Detection Challenge (adult)", "brain_mri": "Brain Tumor MRI Dataset (Kaggle)",
    "coco": "COCO 2017", "knee_xray": "knee osteoarthritis X-rays (OAI)", "fracture_xray": "bone fracture X-rays",
    "medmnist": "MedMNIST+ BloodMNIST",
}


TRICKY = {
    "harmless, but with a caution": "a mole, and MediLens says so, but it also sees some signs of melanoma, so it raises "
                                    "the result to a check-up and explains why",
    "MediLens isn't sure": "a mole that MediLens gets right, but only just; it says it isn't sure and shows the next "
                           "most likely answer",
    "adult pneumonia called other change": "a known weak spot: adult pneumonia is often called \"something unusual\" "
                                           "- MediLens finds only 57 in 100 adult pneumonias",
}


def write_key(out: Path, lines):
    text = [
        "MediLens demo images",
        "====================",
        "",
        "Test images from the public research collections MediLens learned from. None of them",
        "was used to train MediLens or to tune it. The file name says what the image really shows",
        "(the doctors' label).",
        "",
        "Folders 1 to 4 are images MediLens gets right and is fairly sure about, picked so you can",
        "see every kind of result. They are not a fair test of accuracy: on all test images, skin",
        "spots are right about 72 times in 100, chest X-rays about 78, brain scans about 96.",
        "Folder 5 shows the other things MediLens does, and one of its known weak spots.",
        "",
        "Below each file: what MediLens should say when you leave the frame as it opens.",
        "Your phone decodes images very slightly differently, so a percentage may differ by a",
        "point or so. Zooming or moving the frame changes what MediLens looks at, and the result.",
        "",
    ]
    folder = None
    for f, name, desc, path in lines:
        if f != folder:
            folder = f
            text += ["", f, "-" * len(f)]
        text.append(name)
        title = name[5:].rsplit(".", 1)[0]
        if title in TRICKY:
            text.append(f"    ({TRICKY[title]})")
        for d in desc:
            text.append(f"    {d}")
        text.append(f"    from {SOURCES[path.split('/')[0]]}")
    text += [
        "",
        "",
        "Image sources and licences",
        "--------------------------",
        "HAM10000 and ISIC 2019: ISIC Archive, CC BY-NC 4.0. PAD-UFES-20: CC BY 4.0.",
        "Kermany chest X-rays: CC BY 4.0. RSNA Pneumonia Detection Challenge: NIH ChestX-ray14",
        "images, for research use. Brain Tumor MRI Dataset (Kaggle, M. Nickparvar). COCO 2017:",
        "Flickr images under their own Creative Commons licences. Knee X-rays from the",
        "Osteoarthritis Initiative; bone fracture X-rays (Kaggle); BloodMNIST (MedMNIST+, CC BY 4.0).",
        "For trying the app and demonstrations, not for redistribution or diagnosis.",
    ]
    (out / "What MediLens should say.txt").write_text("\n".join(text) + "\n", encoding="utf-8", newline="\r\n")


if __name__ == "__main__":
    main()
