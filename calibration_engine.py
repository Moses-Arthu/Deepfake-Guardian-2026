"""
Deepfake Guardian 2026 — ML Calibration Engine

Trains a Random Forest classifier on the labeled dataset (dataset/real/ + dataset/fake/).
Extracts features from every video, trains the model, evaluates accuracy,
and saves the trained model to trained_model.pkl.

Usage:
    python calibration_engine.py
"""

import os
import sys
import json
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.pipeline import Pipeline

from feature_extractor import extract_features, features_to_vector, FEATURE_NAMES, FEATURE_VERSION

# Paths
DATASET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")
REAL_DIR = os.path.join(DATASET_DIR, "real")
FAKE_DIR = os.path.join(DATASET_DIR, "fake")
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trained_model.pkl")
FEATURES_CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "features_cache.json")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _cache_key(path):
    """Cache key: path relative to the project (e.g. dataset/real/x.mp4), so the committed
    cache works on any machine and doesn't contain the local user's folders."""
    full = os.path.abspath(path)
    if os.path.normcase(full).startswith(os.path.normcase(BASE_DIR) + os.sep):
        return os.path.relpath(full, BASE_DIR).replace("\\", "/")
    return path


def _key_exists(key):
    return os.path.exists(key if os.path.isabs(key) else os.path.join(BASE_DIR, key))


def scan_dataset():
    """Find all labeled videos in dataset/real and dataset/fake."""
    videos = []

    if os.path.isdir(REAL_DIR):
        for f in os.listdir(REAL_DIR):
            if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
                videos.append({
                    "path": os.path.join(REAL_DIR, f),
                    "label": 0,  # 0 = real/authentic
                    "name": f,
                    "class": "REAL"
                })

    if os.path.isdir(FAKE_DIR):
        for f in os.listdir(FAKE_DIR):
            if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
                videos.append({
                    "path": os.path.join(FAKE_DIR, f),
                    "label": 1,  # 1 = fake/synthetic
                    "name": f,
                    "class": "FAKE"
                })

    return videos


def load_cached_features():
    """Load previously extracted features from cache."""
    if os.path.exists(FEATURES_CACHE):
        try:
            with open(FEATURES_CACHE, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_cached_features(cache):
    """Save extracted features to cache."""
    with open(FEATURES_CACHE, "w") as f:
        json.dump(cache, f, indent=2)


def label_from_path(path):
    """Infer the label from a cached path like .../dataset/real/x.mp4 (0 = real, 1 = fake)."""
    parts = [p.lower() for p in path.replace("\\", "/").split("/")]
    for i, part in enumerate(parts[:-1]):
        if part == "dataset" and parts[i + 1] in ("real", "fake"):
            return 0 if parts[i + 1] == "real" else 1
    return None


def cached_baseline_videos(videos):
    """
    Cached feature entries whose video file is no longer on disk (e.g. the original
    training set, which isn't shipped with the repo). Keeping them means newly
    uploaded videos are added to the baseline instead of replacing it.
    """
    present = {_cache_key(v["path"]) for v in videos}
    baseline = []
    for path, entry in load_cached_features().items():
        if path in present or _key_exists(path):
            continue
        label = label_from_path(path)
        if label is None or not _has_current_features(entry):
            continue  # unknown label, or extracted with an older feature set
        baseline.append({
            "path": path,
            "label": label,
            "name": os.path.basename(path.replace("\\", "/")) + " (cached)",
            "class": "REAL" if label == 0 else "FAKE",
            "features": entry["features"],
        })
    return baseline


def _has_current_features(entry):
    feats = entry.get("features") or {}
    return (feats.get("feature_version") == FEATURE_VERSION and all(name in feats for name in FEATURE_NAMES)
            and feats.get("clip_embedding") is not None)


def _needs_only_clip(entry):
    """Version-2 entries already have every forensic feature; only the CLIP signature is new."""
    feats = (entry or {}).get("features") or {}
    return feats.get("feature_version") == 2 and all(name in feats for name in FEATURE_NAMES)


def _add_clip(path):
    """Worker: compute just the CLIP signature for a video (much faster than a full re-extract)."""
    from feature_extractor import video_clip_embedding
    emb = video_clip_embedding(path)
    return (emb, None) if emb is not None else (None, "CLIP unavailable")


def _extract_serializable(path):
    """Worker: extract features for one video as JSON-safe values (runs in a separate process)."""
    try:
        features = extract_features(path)
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"
    out = {}
    for k, v in features.items():
        if isinstance(v, (np.floating, np.integer)):
            out[k] = float(v)
        elif isinstance(v, np.bool_):
            out[k] = bool(v)
        else:
            out[k] = v
    return out, None


def extract_dataset_features(videos, force_reextract=False, progress_callback=None, workers=1):
    """
    Extract features from all videos in the dataset.
    Uses caching to avoid re-processing videos that haven't changed; with
    workers > 1 new videos are processed in parallel processes.
    """
    cache = load_cached_features()
    todo = []
    for video in videos:
        if "features" in video:
            continue  # cached baseline entry, file not on disk
        mtime = str(os.path.getmtime(video["path"]))
        entry = cache.get(_cache_key(video["path"]))
        if force_reextract or not entry or entry.get("mtime") != mtime or not _has_current_features(entry):
            todo.append((video, mtime))
    print(f"  {len(videos) - len(todo)} cached, {len(todo)} to extract"
          + (f" using {workers} processes" if workers > 1 and todo else ""))

    # Entries that only lack the CLIP signature get just that added
    upgrade = {v["path"] for v, m in todo
               if not force_reextract and (cache.get(_cache_key(v["path"])) or {}).get("mtime") == m
               and _needs_only_clip(cache.get(_cache_key(v["path"])))}
    if upgrade:
        print(f"  ({len(upgrade)} of them only need the new CLIP signature)")

    def job(path):
        return (_add_clip, path) if path in upgrade else (_extract_serializable, path)

    def store(video, mtime, result):
        value, error = result
        if error:
            print(f"  Skipping {video['name']}: {error}")
            return
        key = _cache_key(video["path"])
        if video["path"] in upgrade:
            feats = dict(cache[key]["features"])
            feats["clip_embedding"] = value
            feats["feature_version"] = FEATURE_VERSION
            cache[key] = {"features": feats, "mtime": mtime}
        else:
            cache[key] = {"features": value, "mtime": mtime}

    done = len(videos) - len(todo)
    if workers > 1 and todo:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(*job(v["path"])): (v, m) for v, m in todo}
            for n, fut in enumerate(as_completed(futures), 1):
                video, mtime = futures[fut]
                store(video, mtime, fut.result())
                if progress_callback:
                    progress_callback((done + n) / len(videos), video["name"])
                if n % 50 == 0:
                    print(f"  extracted {n}/{len(todo)} new videos")
                    save_cached_features(cache)
    else:
        for n, (video, mtime) in enumerate(todo, 1):
            if progress_callback:
                progress_callback((done + n - 1) / len(videos), video["name"])
            print(f"  [{n}/{len(todo)}] Extracting features from: {video['name']} ({video['class']})")
            fn, arg = job(video["path"])
            store(video, mtime, fn(arg))
            save_cached_features(cache)
    save_cached_features(cache)

    all_features, all_labels, used = [], [], []
    for video in videos:
        feats = video.get("features") or (cache.get(_cache_key(video["path"])) or {}).get("features")
        if feats is None:
            continue
        all_features.append(features_to_vector(feats))
        all_labels.append(video["label"])
        used.append(video)
    videos[:] = used  # keep names aligned with rows for the per-video report
    return np.array(all_features), np.array(all_labels), cache


def train_model(X, y):
    """
    Train the classifier: StandardScaler + regularized logistic regression over the
    named forensic features and the 512-d CLIP signature. Logistic regression handles
    this many dimensions well and gives well-calibrated probabilities (confidence).
    """
    from sklearn.linear_model import LogisticRegression
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(C=0.1, max_iter=5000, class_weight="balanced"))
    ])

    pipeline.fit(X, y)
    return pipeline


def model_importances(model):
    """Share of the model's weight on each named feature, with the 512 CLIP dimensions
    grouped as 'clip_visual_signature'. Works for tree models and logistic regression."""
    clf = model.named_steps["classifier"]
    raw = getattr(clf, "feature_importances_", None)
    if raw is None:
        raw = np.abs(clf.coef_[0])
    raw = np.asarray(raw, dtype=float)
    named = dict(zip(FEATURE_NAMES, raw[:len(FEATURE_NAMES)]))
    named["clip_visual_signature"] = float(raw[len(FEATURE_NAMES):].sum())
    total = sum(named.values()) or 1.0
    return {k: float(v / total) for k, v in named.items()}


def evaluate_model(pipeline, X, y):
    """
    Evaluate with cross-validation: Leave-One-Out for small datasets (each video is
    tested by a model trained on all the others), stratified 5-fold for large ones.
    """
    from sklearn.model_selection import StratifiedKFold
    if len(y) <= 60:
        cv = LeaveOneOut()
    else:
        cv = StratifiedKFold(n_splits=min(5, int(np.bincount(y).min())), shuffle=True, random_state=42)
    predictions = cross_val_predict(pipeline, X, y, cv=cv)

    accuracy = accuracy_score(y, predictions)
    precision = precision_score(y, predictions, zero_division=0)
    recall = recall_score(y, predictions, zero_division=0)
    f1 = f1_score(y, predictions, zero_division=0)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "predictions": predictions.tolist(),
        "actual": y.tolist(),
        "report": classification_report(y, predictions, target_names=["REAL", "FAKE"], zero_division=0)
    }


def run_calibration(force_reextract=False, progress_callback=None, workers=1):
    """
    Full calibration pipeline:
    1. Scan dataset
    2. Extract features from all videos
    3. Train the classifier
    4. Evaluate with Leave-One-Out CV
    5. Save the trained model
    """
    print("=" * 60)
    print("  DEEPFAKE GUARDIAN — MODEL CALIBRATION")
    print("=" * 60)

    # Step 1: Scan
    print("\n[1/4] Scanning dataset...")
    videos = scan_dataset()
    baseline = cached_baseline_videos(videos)
    if baseline:
        print(f"  Including {len(baseline)} cached baseline videos (files not on disk)")
    videos = videos + baseline
    real_count = sum(1 for v in videos if v["label"] == 0)
    fake_count = sum(1 for v in videos if v["label"] == 1)
    print(f"  Found {len(videos)} videos: {real_count} REAL, {fake_count} FAKE")

    if real_count < 2 or fake_count < 2:
        print("ERROR: Need at least 4 videos (2 real + 2 fake) for training.")
        return None

    # Step 2: Extract features
    print("\n[2/4] Extracting forensic features from all videos...")
    X, y, cache = extract_dataset_features(videos, force_reextract=force_reextract,
                                           progress_callback=progress_callback, workers=workers)
    print(f"  Feature matrix shape: {X.shape}")
    real_count, fake_count = int((y == 0).sum()), int((y == 1).sum())
    if real_count < 2 or fake_count < 2:
        print("ERROR: Not enough readable videos in each class.")
        return None

    # Step 3: Train
    print("\n[3/4] Training Gradient Boosting classifier...")
    model = train_model(X, y)

    # Step 4: Evaluate
    print("\n[4/4] Evaluating with Leave-One-Out Cross-Validation...")
    metrics = evaluate_model(model, X, y)

    print(f"\n{'=' * 60}")
    print(f"  CALIBRATION RESULTS")
    print(f"{'=' * 60}")
    print(f"  Accuracy:  {metrics['accuracy']*100:.1f}%")
    print(f"  Precision: {metrics['precision']*100:.1f}%")
    print(f"  Recall:    {metrics['recall']*100:.1f}%")
    print(f"  F1 Score:  {metrics['f1_score']*100:.1f}%")
    print(f"\n{metrics['report']}")

    # Print per-video results
    print("\nPer-video predictions" + (" (misclassified only):" if len(videos) > 60 else ":"))
    for i, video in enumerate(videos):
        actual = "REAL" if y[i] == 0 else "FAKE"
        predicted = "REAL" if metrics["predictions"][i] == 0 else "FAKE"
        if len(videos) > 60 and actual == predicted:
            continue
        status = "✅" if actual == predicted else "❌"
        print(f"  {status} {video['name']}: actual={actual}, predicted={predicted}")

    # Save model (trained on ALL data for production use)
    print(f"\nSaving trained model to {MODEL_PATH}...")
    joblib.dump(model, MODEL_PATH)

    # Save metadata
    meta = {
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1_score": metrics["f1_score"],
        "num_real": real_count,
        "num_fake": fake_count,
        "feature_names": FEATURE_NAMES,
        "feature_importances": model_importances(model),
    }
    meta_path = MODEL_PATH.replace(".pkl", "_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n✅ Calibration complete! Model saved.")
    metrics["num_real"], metrics["num_fake"] = real_count, fake_count
    return metrics


if __name__ == "__main__":
    force = "--force" in sys.argv
    run_calibration(force_reextract=force, workers=max(1, min(6, (os.cpu_count() or 2) - 1)))
