"""
Deepfake Guardian 2026 — CLIP visual embeddings

Runs OpenAI's CLIP ViT-B/32 image encoder (ONNX export from Hugging Face
Xenova/clip-vit-base-patch32, MIT license) through OpenCV's DNN module, so no
extra Python packages are needed. Each image / video frame becomes a 512-number
embedding; a classifier trained on these embeddings separates real from
AI-generated content far better than hand-made forensic measurements alone.

The model file (~350 MB) is downloaded once into models/ (git-ignored) the first
time it is needed.
"""

import os
import threading
import urllib.request
import numpy as np
import cv2

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "clip_vision.onnx")
MODEL_URL = "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/onnx/vision_model.onnx"
EMBED_DIM = 512

_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
_net = None
_lock = threading.Lock()


def ensure_model(progress=None):
    """Download the CLIP encoder if it isn't present yet. Returns the local path."""
    if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 100_000_000:
        return MODEL_PATH
    os.makedirs(MODEL_DIR, exist_ok=True)
    tmp = MODEL_PATH + ".part"
    req = urllib.request.Request(MODEL_URL, headers={"User-Agent": "deepfake-guardian/1.0"})
    with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as f:
        total = int(resp.headers.get("Content-Length", 0)) or None
        done = 0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if progress and total:
                progress(done / total)
    os.replace(tmp, MODEL_PATH)
    return MODEL_PATH


def _get_net():
    global _net
    with _lock:
        if _net is None:
            _net = cv2.dnn.readNetFromONNX(ensure_model())
    return _net


def _preprocess(rgb):
    """CLIP preprocessing: shortest side -> 224 (bicubic), center crop 224, normalize."""
    h, w = rgb.shape[:2]
    s = 224.0 / min(h, w)
    rgb = cv2.resize(rgb, (max(224, round(w * s)), max(224, round(h * s))), interpolation=cv2.INTER_CUBIC)
    h, w = rgb.shape[:2]
    y0, x0 = (h - 224) // 2, (w - 224) // 2
    x = (rgb[y0:y0 + 224, x0:x0 + 224].astype(np.float32) / 255.0 - _MEAN) / _STD
    return x.transpose(2, 0, 1)[None].astype(np.float32)


def embed_rgb(rgb):
    """512-d L2-normalized CLIP embedding for an RGB uint8 image (H, W, 3)."""
    net = _get_net()
    with _lock:  # cv2.dnn nets aren't safe to run from several threads at once
        net.setInput(_preprocess(rgb), "pixel_values")
        v = net.forward().reshape(-1).astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-8)


def embed_video_frames(video_path, n_frames=6):
    """Mean CLIP embedding of n evenly spaced frames (center 80% of the clip)."""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    idxs = np.linspace(total * 0.1, max(total * 0.9 - 1, 0), n_frames).astype(int) if total > 0 else [0]
    vecs = []
    for idx in sorted(set(int(i) for i in idxs)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok:
            vecs.append(embed_rgb(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    cap.release()
    if not vecs:
        return np.zeros(EMBED_DIM, dtype=np.float32)
    m = np.mean(vecs, axis=0)
    return m / (np.linalg.norm(m) + 1e-8)
