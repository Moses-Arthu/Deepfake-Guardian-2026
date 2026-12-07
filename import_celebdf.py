"""
Deepfake Guardian 2026 — Celeb-DF (v2) importer

Copies a balanced, random selection of Celeb-DF videos into dataset/real and
dataset/fake for calibration_engine.py. The 518 videos in
List_of_testing_videos.txt are left out so you can use them to measure accuracy
honestly afterwards.

Get Celeb-DF first (free, via request form): https://github.com/yuezunli/celeb-deepfakeforensics

Usage:
    python import_celebdf.py "D:\\Downloads\\Celeb-DF-v2" --per-class 300
    python calibration_engine.py
"""

import os
import sys
import random
import shutil
import argparse

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REAL_OUT = os.path.join(BASE_DIR, "dataset", "real")
FAKE_OUT = os.path.join(BASE_DIR, "dataset", "fake")


def _videos(folder):
    if not os.path.isdir(folder):
        return []
    return sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(".mp4"))


def _test_set(root):
    path = os.path.join(root, "List_of_testing_videos.txt")
    test = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                parts = line.split()
                if len(parts) == 2:
                    test.add(os.path.normcase(os.path.normpath(os.path.join(root, parts[1]))))
    return test


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("celebdf_root", help="folder containing Celeb-real, YouTube-real, Celeb-synthesis")
    ap.add_argument("--per-class", type=int, default=300, help="videos per class to import (default 300)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    root = os.path.abspath(args.celebdf_root)
    real = _videos(os.path.join(root, "Celeb-real")) + _videos(os.path.join(root, "YouTube-real"))
    fake = _videos(os.path.join(root, "Celeb-synthesis"))
    if not real or not fake:
        print(f"Couldn't find Celeb-real / YouTube-real / Celeb-synthesis inside {root}")
        sys.exit(1)

    test = _test_set(root)
    real = [v for v in real if os.path.normcase(os.path.normpath(v)) not in test]
    fake = [v for v in fake if os.path.normcase(os.path.normpath(v)) not in test]
    print(f"Available for training (test videos excluded): {len(real)} real, {len(fake)} fake")

    rng = random.Random(args.seed)
    n = min(args.per_class, len(real), len(fake))  # keep classes balanced
    picks = [(v, REAL_OUT) for v in rng.sample(real, n)] + [(v, FAKE_OUT) for v in rng.sample(fake, n)]

    os.makedirs(REAL_OUT, exist_ok=True)
    os.makedirs(FAKE_OUT, exist_ok=True)
    copied = 0
    for i, (src, out_dir) in enumerate(picks, 1):
        sub = os.path.basename(os.path.dirname(src))
        dst = os.path.join(out_dir, f"celebdf_{sub}_{os.path.basename(src)}")
        if not os.path.exists(dst):
            shutil.copy2(src, dst)
            copied += 1
        if i % 50 == 0 or i == len(picks):
            print(f"  {i}/{len(picks)}")
    print(f"Imported {n} real + {n} fake ({copied} new files). Next: python calibration_engine.py")
    if test:
        print(f"{len(test)} official test videos were left out; analyze some in the app to check accuracy.")


if __name__ == "__main__":
    main()
