"""
Deepfake Guardian 2026 — Bulk Image Dataset Downloader

Downloads a balanced, random sample of labeled real / AI-generated images from
public Hugging Face datasets into dataset_images/real and dataset_images/fake,
ready for image_calibration.py. Images are fetched one by one through the
Hugging Face dataset viewer API, so you never download multi-GB archives.

Sources (openly licensed):
  - Parveshiiii/AI-vs-Real        (MIT)        ~14k photos, label 0 = AI, 1 = real
  - Zitacron/real-vs-ai-corpus    (CC-BY-4.0)  12M images from many generators
  - RajuFace/140k-Real-and-Fake-Faces (CC BY-NC-SA, FFHQ) real portraits vs StyleGAN faces

Usage:
    python download_image_dataset.py --per-class 1000
    python download_image_dataset.py --per-class 3000 --sources parveshiiii zitacron

Re-running adds more images (existing files are kept, duplicates are skipped).
"""

import os
import sys
import json
import time
import random
import argparse
import urllib.request
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIRS = {0: os.path.join(BASE_DIR, "dataset_images", "real"),
            1: os.path.join(BASE_DIR, "dataset_images", "fake")}
API = "https://datasets-server.huggingface.co"
UA = {"User-Agent": "deepfake-guardian-dataset-downloader/1.0"}
MIN_SIDE = 256  # smaller images carry too little noise / spectrum information

SOURCES = {
    # name: (dataset id, function(row) -> 0 real / 1 fake / None)
    "parveshiiii": ("Parveshiiii/AI-vs-Real", lambda r: {0: 1, 1: 0}.get(r.get("binary_label"))),
    "zitacron": ("Zitacron/real-vs-ai-corpus",
                 lambda r: {"real": 0, "ai": 1}.get(str(r.get("label_text", "")).lower())),
    # 140k Real and Fake Faces: real FFHQ portraits vs StyleGAN faces (CC BY-NC-SA via FFHQ).
    # Teaches the model that portraits on both sides exist, so "polished portrait" alone isn't "AI".
    "faces": ("RajuFace/140k-Real-and-Fake-Faces", lambda r: {0: 0, 1: 1}.get(r.get("label"))),
}


def _get_json(url, timeout=60, retries=6):
    """GET JSON, waiting and retrying when the API rate-limits us (HTTP 429) or hiccups (5xx)."""
    import time
    import urllib.error
    delay = 15
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == retries:
                raise
            print(f"    server busy (HTTP {e.code}); waiting {delay}s…")
            time.sleep(delay)
            delay = min(delay * 2, 240)


def _num_rows(dataset):
    info = _get_json(f"{API}/size?dataset={urllib.parse.quote(dataset)}")
    return sum(s["num_rows"] for s in info["size"]["splits"] if s["split"] == "train")


def _rows(dataset, offset, length=100):
    q = urllib.parse.urlencode({"dataset": dataset, "config": "default", "split": "train",
                                "offset": offset, "length": length})
    return _get_json(f"{API}/rows?{q}").get("rows", [])


def _download(job):
    url, path = job
    if os.path.exists(path):
        return False
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        tmp = path + ".part"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
        return True
    except Exception as e:
        print(f"    download failed ({e.__class__.__name__}) for {os.path.basename(path)}")
        return False


def download(per_class, sources, seed=0):
    for d in OUT_DIRS.values():
        os.makedirs(d, exist_ok=True)
    rng = random.Random(seed)
    targets = {0: per_class, 1: per_class}
    have = {lbl: len([f for f in os.listdir(d) if f.startswith("hf_")]) for lbl, d in OUT_DIRS.items()}
    need = {lbl: max(0, targets[lbl] - have[lbl]) for lbl in targets}
    print(f"Already have {have[0]} real / {have[1]} fake downloaded; fetching {need[0]} real / {need[1]} fake more.")

    # Split each class quota evenly across sources for variety
    quota = {(s, lbl): -(-need[lbl] // len(sources)) for s in sources for lbl in (0, 1)}

    for src in sources:
        dataset, label_fn = SOURCES[src]
        total = _num_rows(dataset)
        tag = src[:5]
        print(f"\n[{dataset}] {total:,} rows")
        tried = set()
        misses = 0
        while any(quota[(src, l)] > 0 for l in (0, 1)) and misses < 40:
            offset = rng.randrange(0, max(1, total - 100))
            if offset in tried:
                continue
            tried.add(offset)
            time.sleep(1.0)  # be polite to the free API
            try:
                rows = _rows(dataset, offset)
            except Exception as e:
                print(f"    rows request failed ({e.__class__.__name__}), retrying elsewhere")
                misses += 1
                continue

            jobs = []
            taken = {0: 0, 1: 0}
            for r in rows:
                row = r["row"]
                lbl = label_fn(row)
                img = row.get("image") or {}
                if lbl is None or quota[(src, lbl)] <= 0 or not img.get("src"):
                    continue
                if taken[lbl] >= 10:  # max 10 per class per random window, for variety
                    continue
                if min(int(img.get("width", 0)), int(img.get("height", 0))) < MIN_SIDE:
                    continue
                ext = os.path.splitext(urllib.parse.urlparse(img["src"]).path)[1].lower() or ".jpg"
                path = os.path.join(OUT_DIRS[lbl], f"hf_{tag}_{r['row_idx']:08d}{ext}")
                if os.path.exists(path):
                    continue
                jobs.append((img["src"], path, lbl))
                quota[(src, lbl)] -= 1
                taken[lbl] += 1

            if not jobs:
                misses += 1
                continue
            misses = 0
            with ThreadPoolExecutor(max_workers=8) as pool:
                ok = list(pool.map(_download, [(u, p) for u, p, _ in jobs]))
            for (_, _, lbl), success in zip(jobs, ok):
                if not success:
                    quota[(src, lbl)] += 1
            got = {lbl: len([f for f in os.listdir(d) if f.startswith("hf_")]) for lbl, d in OUT_DIRS.items()}
            print(f"    real {got[0]:5d} / fake {got[1]:5d}")

    final = {lbl: len(os.listdir(d)) for lbl, d in OUT_DIRS.items()}
    print(f"\nDone. dataset_images/real: {final[0]} files, dataset_images/fake: {final[1]} files")
    print("Next: python image_calibration.py")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-class", type=int, default=1000, help="target downloaded images per class (default 1000)")
    ap.add_argument("--sources", nargs="+", default=["parveshiiii", "zitacron"], choices=list(SOURCES))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    try:
        download(args.per_class, args.sources, args.seed)
    except KeyboardInterrupt:
        print("\nStopped. Re-run the same command to continue where you left off.")
        sys.exit(1)
