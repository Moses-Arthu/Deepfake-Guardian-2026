"""
Deepfake Guardian 2026 — Image Model Calibration

Trains a classifier on labeled still images in dataset_images/real/ and
dataset_images/fake/ using the forensic features from image_engine.py,
evaluates it with stratified cross-validation, and saves image_model.pkl.

Usage:
    python image_calibration.py [--force]
"""

import os
import sys
import json
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.pipeline import Pipeline

from image_engine import (extract_image_features, image_features_to_vector,
                          MODEL_FEATURE_NAMES, IMAGE_MODEL_PATH, IMAGE_META_PATH)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_DATASET_DIR = os.path.join(BASE_DIR, "dataset_images")
IMAGE_REAL_DIR = os.path.join(IMAGE_DATASET_DIR, "real")
IMAGE_FAKE_DIR = os.path.join(IMAGE_DATASET_DIR, "fake")
IMAGE_FEATURES_CACHE = os.path.join(BASE_DIR, "image_features_cache.json")
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")


def scan_image_dataset():
    """Find all labeled images in dataset_images/real and dataset_images/fake."""
    images = []
    for folder, label, cls in ((IMAGE_REAL_DIR, 0, "REAL"), (IMAGE_FAKE_DIR, 1, "FAKE")):
        if os.path.isdir(folder):
            for f in sorted(os.listdir(folder)):
                if f.lower().endswith(IMAGE_EXTENSIONS):
                    images.append({"path": os.path.join(folder, f), "label": label, "name": f, "class": cls})
    return images


def _load_cache():
    if os.path.exists(IMAGE_FEATURES_CACHE):
        try:
            with open(IMAGE_FEATURES_CACHE) as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _save_cache(cache):
    with open(IMAGE_FEATURES_CACHE, "w") as f:
        json.dump(cache, f, indent=2)


def _safe_extract(path):
    """Worker: features for one image, or the error message (runs in a separate process)."""
    try:
        return extract_image_features(path), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def _extract_missing(todo, workers, progress_callback, total, done_before):
    """Extract features for (key, img, mtime) items, in parallel when workers > 1."""
    results = {}
    if workers <= 1:
        for n, (key, img, mtime) in enumerate(todo):
            if progress_callback:
                progress_callback((done_before + n) / total, img["name"])
            results[key] = (_safe_extract(img["path"]), mtime, img)
        return results

    from concurrent.futures import ProcessPoolExecutor, as_completed
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_safe_extract, img["path"]): (key, img, mtime) for key, img, mtime in todo}
        for n, fut in enumerate(as_completed(futures), 1):
            key, img, mtime = futures[fut]
            results[key] = (fut.result(), mtime, img)
            if progress_callback:
                progress_callback((done_before + n) / total, img["name"])
            if n % 100 == 0:
                print(f"  extracted {n}/{len(todo)} new images")
    return results


def run_image_calibration(force_reextract=False, progress_callback=None, workers=1):
    """
    Extract features from every labeled image (cached by mtime), train a
    StandardScaler + RandomForest pipeline, evaluate with stratified k-fold CV,
    and save the model. Returns a metrics dict, or None if there is too little data.
    workers > 1 extracts features in parallel processes (used by the command line).
    """
    print("=" * 60)
    print("  DEEPFAKE GUARDIAN — IMAGE MODEL CALIBRATION")
    print("=" * 60)

    images = scan_image_dataset()
    real_count = sum(1 for i in images if i["label"] == 0)
    fake_count = sum(1 for i in images if i["label"] == 1)
    print(f"  Found {len(images)} images: {real_count} REAL, {fake_count} FAKE")
    if real_count < 2 or fake_count < 2:
        print("ERROR: Need at least 2 real and 2 fake images for training.")
        return None

    cache = {} if force_reextract else _load_cache()
    todo = []
    for img in images:
        key = os.path.relpath(img["path"], BASE_DIR)
        mtime = str(os.path.getmtime(img["path"]))
        if not (key in cache and cache[key].get("mtime") == mtime):
            todo.append((key, img, mtime))
    print(f"  {len(images) - len(todo)} cached, {len(todo)} to extract"
          + (f" using {workers} processes" if workers > 1 and todo else ""))

    for key, ((features, error), mtime, img) in _extract_missing(
            todo, workers, progress_callback, len(images), len(images) - len(todo)).items():
        if error:
            print(f"  Skipping unreadable image {img['name']}: {error}")
            continue
        cache[key] = {"features": features, "mtime": mtime}
    _save_cache(cache)

    X, y, used = [], [], []
    for img in images:
        entry = cache.get(os.path.relpath(img["path"], BASE_DIR))
        if entry:
            X.append(image_features_to_vector(entry["features"]))
            y.append(img["label"])
            used.append(img)

    X, y = np.array(X), np.array(y)
    real_count, fake_count = int((y == 0).sum()), int((y == 1).sum())
    if real_count < 2 or fake_count < 2:
        print("ERROR: Not enough readable images in each class.")
        return None

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(
            n_estimators=300, min_samples_leaf=1, class_weight="balanced", random_state=42
        )),
    ])

    folds = min(5, real_count, fake_count)
    predictions = cross_val_predict(pipeline, X, y, cv=StratifiedKFold(n_splits=folds, shuffle=True, random_state=42))
    metrics = {
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "f1_score": f1_score(y, predictions, zero_division=0),
        "report": classification_report(y, predictions, target_names=["REAL", "FAKE"], zero_division=0),
        "num_real": real_count,
        "num_fake": fake_count,
        "cv_folds": folds,
    }
    print(f"  {folds}-fold CV accuracy: {metrics['accuracy']*100:.1f}%  F1: {metrics['f1_score']*100:.1f}%")
    print(metrics["report"])

    pipeline.fit(X, y)  # final model on all data
    joblib.dump(pipeline, IMAGE_MODEL_PATH)
    importances = pipeline.named_steps["classifier"].feature_importances_
    meta = {k: metrics[k] for k in ("accuracy", "precision", "recall", "f1_score", "num_real", "num_fake", "cv_folds")}
    meta["feature_names"] = MODEL_FEATURE_NAMES
    meta["feature_importances"] = {n: float(v) for n, v in zip(MODEL_FEATURE_NAMES, importances)}
    with open(IMAGE_META_PATH, "w") as f:
        json.dump(meta, f, indent=2)

    print("✅ Image model saved.")
    return metrics


if __name__ == "__main__":
    run_image_calibration(force_reextract="--force" in sys.argv,
                          workers=max(1, min(6, (os.cpu_count() or 2) - 1)))
