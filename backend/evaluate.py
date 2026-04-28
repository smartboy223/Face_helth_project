"""
Offline evaluation: Accuracy, Precision, Recall, F1 on a held-out test split.

Run from project root:
  pip install -r requirements.txt
  python backend/evaluate.py

Reads cnn_model/dataset_manifest.csv (rows whose image path exists),
does an 80/20 train/test split (stratified when possible), predicts with
the same pipeline as inference.py, writes cnn_model/evaluation_metrics.json.
"""
from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

# Reuse model + preprocessing from inference.py
from inference import load_assets, load_image, normalize_label

ROOT = BASE_DIR.parent
ASSETS_DIR = ROOT / "cnn_model"
MANIFEST_PATH = ASSETS_DIR / "dataset_manifest.csv"
OUT_PATH = ASSETS_DIR / "evaluation_metrics.json"
TEST_FRACTION = 0.2
RANDOM_STATE = 42


def resolve_image_path(raw_path: str, label: str, filename: str) -> Path | None:
    """Resolve manifest path: relative paths are from project root; fallback dataset/<label>/<file>."""
    raw = raw_path.strip()
    p = Path(raw)
    if not p.is_absolute():
        cand = (ROOT / raw).resolve()
        if cand.is_file():
            return cand
    elif p.is_file():
        return p
    if filename and label:
        alt = (ROOT / "dataset" / label / filename).resolve()
        if alt.is_file():
            return alt
    return None


def read_manifest_rows():
    rows = []
    if not MANIFEST_PATH.exists():
        return rows
    with MANIFEST_PATH.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            raw = (r.get("path") or "").strip()
            lab = normalize_label((r.get("label") or "").strip())
            fn = (r.get("filename") or "").strip()
            if not raw or not lab:
                continue
            resolved = resolve_image_path(raw, lab, fn)
            if resolved is not None:
                rows.append((resolved, lab))
    return rows


def main():
    model, class_names = load_assets()
    rows = read_manifest_rows()

    if len(rows) < 2:
        err = (
            f"Need at least 2 images under {ROOT / 'dataset'} matching {MANIFEST_PATH} "
            f"(paths in CSV are relative to project root, e.g. dataset/acne/acne_1.jpg)."
        )
        print(json.dumps({"error": err}))
        return 1

    paths = [str(p) for p, _ in rows]
    labels = [lab for _, lab in rows]

    # Only keep labels the model knows
    unknown = sorted(set(labels) - set(class_names))
    if unknown:
        print(json.dumps({"error": f"Unknown labels in manifest (not in class_names): {unknown}"}))
        return 1

    stratify = labels
    try:
        p_train, p_test, y_train, y_test = train_test_split(
            paths,
            labels,
            test_size=TEST_FRACTION,
            random_state=RANDOM_STATE,
            stratify=stratify,
        )
    except ValueError:
        p_train, p_test, y_train, y_test = train_test_split(
            paths,
            labels,
            test_size=TEST_FRACTION,
            random_state=RANDOM_STATE,
        )

    y_pred: list[str] = []
    for image_path in p_test:
        batch = load_image(image_path)
        probs = model.predict(batch, verbose=0)[0]
        pred_idx = int(np.argmax(probs))
        y_pred.append(class_names[pred_idx])

    acc = float(accuracy_score(y_test, y_pred))
    prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(
        y_test,
        y_pred,
        labels=class_names,
        average="macro",
        zero_division=0,
    )
    prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(
        y_test,
        y_pred,
        labels=class_names,
        average="weighted",
        zero_division=0,
    )
    prec_pc, rec_pc, f1_pc, sup_pc = precision_recall_fscore_support(
        y_test,
        y_pred,
        labels=class_names,
        average=None,
        zero_division=0,
    )

    per_class = {}
    for i, name in enumerate(class_names):
        per_class[name] = {
            "precision": float(prec_pc[i]),
            "recall": float(rec_pc[i]),
            "f1": float(f1_pc[i]),
            "support": int(sup_pc[i]),
        }

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "test_fraction": TEST_FRACTION,
        "train_samples": len(p_train),
        "test_samples": len(p_test),
        "class_names": class_names,
        "accuracy": acc,
        "precision_macro": float(prec_m),
        "recall_macro": float(rec_m),
        "f1_macro": float(f1_m),
        "precision_weighted": float(prec_w),
        "recall_weighted": float(rec_w),
        "f1_weighted": float(f1_w),
        "per_class": per_class,
    }

    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"\nWrote {OUT_PATH}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
