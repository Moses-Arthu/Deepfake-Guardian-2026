"""
Deepfake Guardian 2026 — Still Image Forensic Engine

Checks whether a single image (JPG / PNG / WEBP) looks AI-generated using
explainable forensic signals:

- Provenance metadata: generator fingerprints left by Stable Diffusion,
  ComfyUI, Midjourney, DALL-E, Firefly, etc. and the IPTC/C2PA
  "trainedAlgorithmicMedia" AI label
- Camera EXIF: real photos usually carry Make / Model / exposure data
- Sensor noise residual: cameras leave grainy, fairly uniform sensor noise;
  generators produce unnaturally clean or patchy noise
- Frequency spectrum: GAN / diffusion upsampling layers leave periodic
  peaks ("checkerboard" artifacts) in the 2D Fourier spectrum
- DCT high-frequency energy and LBP skin texture (same methods as the video
  engine) on the detected face
- Generator-typical image sizes (multiples of 64, e.g. 512x512, 1024x1024)

No labeled image dataset ships with the project, so the verdict is a weighted
heuristic (like classifier.heuristic_prediction), not a trained model.
"""

import os
import cv2
import numpy as np
import mediapipe as mp
from PIL import Image, ExifTags
from scipy.ndimage import median_filter

from feature_extractor import _get_detector, compute_lbp_fast, compute_dct_features

# Byte strings written into files by common generators / AI labeling standards
AI_SIGNATURES = {
    b"trainedalgorithmicmedia": "IPTC digital-source-type label: trainedAlgorithmicMedia (AI-generated)",
    b"compositewithtrainedalgorithmicmedia": "IPTC label: composite with AI-generated content",
    b"stable diffusion": "Stable Diffusion",
    b"negative prompt:": "Stable Diffusion (A1111) generation parameters",
    b"sampler:": "Diffusion sampler settings",
    b"comfyui": "ComfyUI workflow",
    b"\"class_type\"": "ComfyUI node graph",
    b"midjourney": "Midjourney",
    b"dall-e": "OpenAI DALL-E",
    b"dall\xc2\xb7e": "OpenAI DALL-E",
    b"gpt-4o": "OpenAI image generation",
    b"adobe firefly": "Adobe Firefly",
    b"novelai": "NovelAI",
    b"invokeai": "InvokeAI",
    b"fooocus": "Fooocus",
    b"leonardo.ai": "Leonardo.ai",
    b"ideogram": "Ideogram",
    b"flux.1": "FLUX",
    b"google imagen": "Google Imagen",
    b"synthid": "Google SynthID marker",
}

# PNG text-chunk keys that generators use for their settings
AI_PNG_KEYS = {"parameters", "prompt", "workflow", "invokeai_metadata", "sd-metadata", "dream", "Comment"}

CAMERA_TAGS = ["Make", "Model", "ExposureTime", "FNumber", "ISOSpeedRatings", "FocalLength", "DateTimeOriginal", "LensModel"]

ANALYSIS_SIZE = 512  # center crop used for noise / spectrum analysis


def _scan_metadata(image_path, img):
    """Look for AI generator fingerprints and camera EXIF."""
    with open(image_path, "rb") as f:
        raw = f.read().lower()

    ai_hits = []
    for sig, label in AI_SIGNATURES.items():
        if sig in raw and label not in ai_hits:
            ai_hits.append(label)

    for key, value in img.info.items():
        if key in AI_PNG_KEYS and isinstance(value, str):
            text = value.lower()
            if key == "Comment" and not any(w in text for w in ("prompt", "steps", "seed", "sampler")):
                continue
            ai_hits.append(f"Generator settings stored in PNG '{key}' field")

    exif = {}
    try:
        raw_exif = img.getexif()
        merged = dict(raw_exif)
        merged.update(raw_exif.get_ifd(0x8769))  # Exif sub-IFD (exposure, lens, dates)
        for tag_id, value in merged.items():
            name = ExifTags.TAGS.get(tag_id, str(tag_id))
            if name in CAMERA_TAGS or name == "Software":
                exif[name] = str(value)[:60]
    except Exception:
        pass

    software = exif.get("Software", "").lower()
    for sig, label in AI_SIGNATURES.items():
        if sig.decode("utf-8", "ignore") in software and label not in ai_hits:
            ai_hits.append(label)

    camera_fields = [t for t in CAMERA_TAGS if t in exif]
    has_c2pa = b"c2pa" in raw
    return ai_hits, exif, camera_fields, has_c2pa


def _center_crop(gray, size=ANALYSIS_SIZE):
    h, w = gray.shape
    s = min(size, h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    return gray[y0:y0 + s, x0:x0 + s]


def estimate_noise(gray):
    """
    Sensor-noise estimate (Immerkaer's method) on 32x32 blocks.
    Returns median noise sigma, block-to-block inconsistency and a residual map.
    """
    g = gray.astype(np.float32)
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    residual = cv2.filter2D(g, -1, kernel)

    h, w = g.shape
    sigmas = []
    block = 32
    for y in range(0, h - block + 1, block):
        for x in range(0, w - block + 1, block):
            r = residual[y + 1:y + block - 1, x + 1:x + block - 1]
            sigma = np.sqrt(np.pi / 2) * np.mean(np.abs(r)) / 6.0
            sigmas.append(sigma)
    sigmas = np.array(sigmas) if sigmas else np.array([0.0])

    # Ignore heavily textured blocks (edges inflate the estimate)
    cutoff = np.percentile(sigmas, 75)
    flat = sigmas[sigmas <= cutoff]
    noise_sigma = float(np.median(flat)) if len(flat) else 0.0
    noise_cv = float(np.std(flat) / (np.mean(flat) + 1e-6)) if len(flat) else 0.0

    noise_map = np.clip(np.abs(residual) * 4, 0, 255).astype(np.uint8)
    return noise_sigma, noise_cv, noise_map


def spectral_peaks(gray, is_jpeg, fast=False):
    """
    Detect periodic upsampling artifacts in the 2D Fourier spectrum.
    Returns a peak score (height of the strongest isolated off-center peak,
    in log-magnitude units) and a viewable spectrum image.
    fast=True (used per video frame) quantizes the spectrum to 8 bits so OpenCV's
    median filter can be used: ~50x faster, error <= ~0.03 on the score.
    """
    crop = _center_crop(gray).astype(np.float32)
    n = crop.shape[0]
    window = np.outer(np.hanning(n), np.hanning(n)).astype(np.float32)

    view_mag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2((crop - crop.mean()) * window))))

    # High-pass first so the image content itself doesn't dominate the spectrum
    high_pass = crop - cv2.GaussianBlur(crop, (0, 0), 1.0)
    log_mag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(high_pass * window))))
    if fast:
        scale = 255.0 / max(float(log_mag.max()), 1e-6)
        q = np.clip(log_mag * scale, 0, 255).astype(np.uint8)
        residual = log_mag - cv2.medianBlur(q, 15).astype(np.float32) / scale
    else:
        residual = log_mag - median_filter(log_mag, size=15)

    c = n // 2
    yy, xx = np.mgrid[0:n, 0:n]
    dy, dx = yy - c, xx - c
    radius = np.sqrt(dx ** 2 + dy ** 2)
    mask = (radius > n * 0.12) & (np.abs(dx) > 2) & (np.abs(dy) > 2)
    if is_jpeg:
        # JPEG's 8x8 blocks create peaks on an n/8 grid in real photos too — ignore them
        step = n / 8.0
        on_grid_x = np.abs(((dx + step / 2) % step) - step / 2) <= 2
        on_grid_y = np.abs(((dy + step / 2) % step) - step / 2) <= 2
        mask &= ~(on_grid_x | on_grid_y)

    vals = residual[mask]
    peak_score = float(np.max(vals)) if vals.size else 0.0

    view = cv2.normalize(view_mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    view = cv2.applyColorMap(view, cv2.COLORMAP_INFERNO)
    return peak_score, cv2.cvtColor(view, cv2.COLOR_BGR2RGB)


def error_level_map(img):
    """Error Level Analysis view: re-save as JPEG and amplify the difference."""
    import io
    rgb = img.convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, "JPEG", quality=90)
    buf.seek(0)
    resaved = Image.open(buf).convert("RGB")
    diff = np.abs(np.asarray(rgb, dtype=np.int16) - np.asarray(resaved, dtype=np.int16))
    scale = 255.0 / max(1, diff.max())
    return np.clip(diff * scale, 0, 255).astype(np.uint8), float(diff.mean())


_DETECTOR = None


def _face_texture(rgb):
    """Run the face landmarker on the image; return LBP / DCT stats of the face crop."""
    global _DETECTOR
    try:
        if _DETECTOR is None:
            _DETECTOR = _get_detector()
        result = _DETECTOR.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    except Exception as e:
        print(f"[image_engine] Face detector unavailable: {e}")
        return {"error": str(e)}
    if not result.face_landmarks:
        return None

    h, w, _ = rgb.shape
    fl = result.face_landmarks[0]
    xs = [p.x * w for p in fl[:468]]
    ys = [p.y * h for p in fl[:468]]
    x1, x2 = int(max(0, min(xs))), int(min(w, max(xs)))
    y1, y2 = int(max(0, min(ys))), int(min(h, max(ys)))
    if x2 <= x1 + 20 or y2 <= y1 + 20:
        return None

    face = cv2.cvtColor(rgb[y1:y2, x1:x2], cv2.COLOR_RGB2GRAY)
    lbp = compute_lbp_fast(face)
    hist, _ = np.histogram(lbp, bins=256, range=(0, 256), density=True)
    hf, mf = compute_dct_features(face)
    return {
        "box": (x1, y1, x2, y2),
        "lbp_uniformity": float(np.sum(hist ** 2)),
        "dct_high_freq_ratio": float(hf),
        "dct_mid_freq_ratio": float(mf),
    }


def _signal(name, value, score, weight, detail):
    return {"name": name, "value": value, "score": float(score), "weight": weight, "detail": detail}


# Ordered feature vector used by the trainable image model (image_calibration.py)
IMAGE_FEATURE_NAMES = [
    "ai_metadata",
    "camera_exif_fields",
    "noise_sigma",
    "noise_unevenness",
    "spectral_peak",
    "has_face",
    "face_lbp_uniformity",
    "face_dct_high_freq",
    "face_dct_mid_freq",
    "saturation_mean",
    "saturation_std",
    "ela_mean",
    "is_jpeg",
    "size_multiple_of_64",
    "common_ai_size",
]

# Features the trained model actually learns from: pixel evidence only.
# File format, EXIF, ELA (depends on prior compression) and image size are left out
# because training sets differ in those by source, which would teach the model
# "where the file came from" instead of "how it was made". Metadata is still
# checked separately and overrides the model when a generator signature is found.
MODEL_FEATURE_NAMES = [
    "noise_sigma",
    "noise_unevenness",
    "spectral_peak",
    "has_face",
    "face_lbp_uniformity",
    "face_dct_high_freq",
    "face_dct_mid_freq",
    "saturation_mean",
    "saturation_std",
]

IMAGE_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "image_model.pkl")
IMAGE_META_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "image_model_meta.json")


def load_image_model():
    """Load the admin-trained image model and its metadata, if one exists."""
    import json
    import joblib
    if not os.path.exists(IMAGE_MODEL_PATH):
        return None, None
    try:
        model = joblib.load(IMAGE_MODEL_PATH)
        meta = None
        if os.path.exists(IMAGE_META_PATH):
            with open(IMAGE_META_PATH) as f:
                meta = json.load(f)
        return model, meta
    except Exception as e:
        print(f"Error loading image model: {e}")
        return None, None


def _as_standard_jpeg(rgb, quality=90):
    """Re-encode pixels as a JPEG so the model sees every image the same way."""
    import io
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=quality)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"))


def _model_pixel_features(rgb):
    """Pixel-only features (see MODEL_FEATURE_NAMES) computed on a JPEG-normalized image."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    noise_sigma, noise_cv, _ = estimate_noise(gray)
    peak, _ = spectral_peaks(gray, is_jpeg=True)
    face = _face_texture(rgb)
    if face and "error" in face:
        face = None
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return {
        "noise_sigma": noise_sigma,
        "noise_unevenness": noise_cv,
        "spectral_peak": peak,
        "has_face": 1.0 if face else 0.0,
        "face_lbp_uniformity": face["lbp_uniformity"] if face else 0.0,
        "face_dct_high_freq": face["dct_high_freq_ratio"] if face else 0.0,
        "face_dct_mid_freq": face["dct_mid_freq_ratio"] if face else 0.0,
        "saturation_mean": float(hsv[..., 1].mean()),
        "saturation_std": float(hsv[..., 1].std()),
    }


CLIP_DIM = 512  # the image model learns from the 512-d CLIP visual signature


def image_features_to_vector(features):
    """Model input: the CLIP visual signature (computed on the standard-JPEG copy).
    In a test across two independent datasets it generalized at ~74% vs ~55% for the
    hand-made pixel features, which remain in the verdict through the forensic checks."""
    emb = features.get("clip_embedding")
    return np.array(emb if emb is not None else [0.0] * CLIP_DIM, dtype=float)


def image_clip_embedding(rgb):
    """CLIP signature of an RGB image via the same standard-JPEG copy used in training."""
    try:
        from clip_features import embed_rgb
        return [round(float(v), 5) for v in embed_rgb(_as_standard_jpeg(rgb))]
    except Exception as e:
        print(f"[image_engine] CLIP embedding unavailable: {e}")
        return None


def extract_image_features(image_path):
    """Feature dict for training (no model applied)."""
    return analyze_image(image_path, use_model=False)["features"]


def analyze_image(image_path, progress_callback=None, use_model=True):
    """
    Analyze a still image for signs of AI generation.

    Returns a dict shaped like classifier.predict_video's result:
    prediction, confidence, fake_probability, real_probability, method,
    plus 'signals' (per-check breakdown), 'features', 'metadata' and 'visuals'.
    Uses the admin-trained image model when one exists, else a weighted heuristic.
    """
    def progress(p):
        if progress_callback:
            progress_callback(p)

    img = Image.open(image_path)
    img.load()
    width, height = img.size
    fmt = (img.format or os.path.splitext(image_path)[1].strip(".")).upper()
    is_jpeg = fmt in ("JPEG", "JPG", "MPO")
    rgb = np.asarray(img.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    progress(0.1)

    # --- 1. Metadata ---
    ai_hits, exif, camera_fields, has_c2pa = _scan_metadata(image_path, img)
    progress(0.25)

    # --- 2. Noise residual ---
    noise_sigma, noise_cv, noise_map = estimate_noise(gray)
    progress(0.45)

    # --- 3. Frequency spectrum ---
    peak_score, spectrum_view = spectral_peaks(gray, is_jpeg)
    progress(0.6)

    # --- 4. Face texture ---
    face = _face_texture(rgb)
    face_error = face.get("error") if face else None
    if face_error:
        face = None
    progress(0.85)

    # --- 5. ELA view ---
    ela_view, ela_mean = error_level_map(img)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    progress(0.95)

    signals = []

    if ai_hits:
        signals.append(_signal("AI generator metadata", ", ".join(ai_hits), 1.0, 0.0,
                               "The file itself declares it was made by an AI generator."))
    else:
        signals.append(_signal("AI generator metadata", "none found", 0.0, 0.0,
                               "No generator fingerprints (they are easy to strip, so absence proves little)."))

    if len(camera_fields) >= 3:
        cam = " ".join(v for v in (exif.get("Make", ""), exif.get("Model", "")) if v).strip() or "camera data"
        signals.append(_signal("Camera EXIF", f"{cam} ({len(camera_fields)} fields)", 0.0, 0.20,
                               "Real camera / phone capture data is present."))
    elif camera_fields:
        signals.append(_signal("Camera EXIF", f"partial ({', '.join(camera_fields)})", 0.4, 0.20,
                               "Only fragments of camera data — often edited or re-exported."))
    else:
        signals.append(_signal("Camera EXIF", "missing", 0.5, 0.20,
                               "No camera data. Typical of AI images, but social apps and screenshots strip it too."))

    if noise_sigma < 0.5:
        n_score, n_detail = 0.6, "Almost no sensor noise — very clean, common in generated images (and in heavily processed photos)."
    elif noise_sigma < 1.0:
        n_score, n_detail = 0.3, "Low sensor noise — could be AI, compression or denoising."
    else:
        n_score, n_detail = 0.0, "Natural sensor grain is present."
    if noise_cv > 0.9:
        n_score = min(0.6, n_score + 0.2)
        n_detail += " Noise is very uneven across the image (patchy)."
    signals.append(_signal("Sensor noise level", f"σ={noise_sigma:.2f}, unevenness={noise_cv:.2f}", n_score, 0.25, n_detail))

    if peak_score > 2.0:
        s_score, s_detail = 0.9, "Strong periodic peaks in the spectrum — upsampling / checkerboard artifacts."
    elif peak_score > 1.75:
        s_score, s_detail = 0.5, "Weak periodic spectral peaks — possible generator or resampling artifacts."
    else:
        s_score, s_detail = 0.0, "No unusual periodic peaks in the spectrum."
    signals.append(_signal("Frequency spectrum peaks", f"{peak_score:.2f}", s_score, 0.20, s_detail))

    if face:
        lbp_u = face["lbp_uniformity"]
        if lbp_u > 0.12:
            t_score, t_detail = 0.9, "Skin texture is too smooth / uniform."
        elif lbp_u > 0.08:
            t_score, t_detail = 0.4, "Skin texture is somewhat smooth (could also be makeup or beauty filters)."
        else:
            t_score, t_detail = 0.0, "Skin micro-texture looks natural."
        signals.append(_signal("Face skin texture (LBP)", f"{lbp_u:.4f}", t_score, 0.15, t_detail))

        hf = face["dct_high_freq_ratio"]
        if hf < 0.003:
            d_score, d_detail = 0.8, "Fine facial detail is missing in the DCT high frequencies."
        elif hf > 0.05:
            d_score, d_detail = 0.6, "Unusual high-frequency energy on the face (artifacts)."
        else:
            d_score, d_detail = 0.0, "Facial frequency content looks normal."
        signals.append(_signal("Face DCT high-frequency", f"{hf:.4f}", d_score, 0.10, d_detail))
    else:
        signals.append(_signal("Face analysis", "face detector unavailable" if face_error else "no face detected", 0.0, 0.0,
                               "Skin-texture checks skipped."))

    common_ai_sizes = {(512, 512), (768, 768), (1024, 1024), (2048, 2048), (1024, 1792), (1792, 1024),
                       (1344, 768), (768, 1344), (1216, 832), (832, 1216), (1152, 896), (896, 1152),
                       (1536, 1024), (1024, 1536), (1456, 816), (816, 1456)}
    if (width, height) in common_ai_sizes:
        z_score, z_detail = 0.7, "Exact output size of popular image generators."
    elif width % 64 == 0 and height % 64 == 0:
        z_score, z_detail = 0.4, "Both sides are multiples of 64, as diffusion models require."
    else:
        z_score, z_detail = 0.0, "Size is not typical of generator output."
    signals.append(_signal("Image dimensions", f"{width}x{height}", z_score, 0.10, z_detail))

    # Model features come from a standard-JPEG copy so training and analysis match
    # regardless of the uploaded format (JPEG originals are used as-is).
    if is_jpeg:
        pixel_feats = {
            "noise_sigma": noise_sigma,
            "noise_unevenness": noise_cv,
            "spectral_peak": peak_score,
            "has_face": 1.0 if face else 0.0,
            "face_lbp_uniformity": face["lbp_uniformity"] if face else 0.0,
            "face_dct_high_freq": face["dct_high_freq_ratio"] if face else 0.0,
            "face_dct_mid_freq": face["dct_mid_freq_ratio"] if face else 0.0,
            "saturation_mean": float(hsv[..., 1].mean()),
            "saturation_std": float(hsv[..., 1].std()),
        }
    else:
        pixel_feats = _model_pixel_features(_as_standard_jpeg(rgb))

    features = {
        "ai_metadata": 1.0 if ai_hits else 0.0,
        "camera_exif_fields": float(len(camera_fields)),
        **pixel_feats,
        "ela_mean": ela_mean,
        "is_jpeg": 1.0 if is_jpeg else 0.0,
        "size_multiple_of_64": 1.0 if (width % 64 == 0 and height % 64 == 0) else 0.0,
        "common_ai_size": 1.0 if (width, height) in common_ai_sizes else 0.0,
        "clip_embedding": image_clip_embedding(rgb),
    }

    model, model_meta = load_image_model() if use_model else (None, None)
    model_warning = None
    if model is not None:
        expected = getattr(model, "n_features_in_", CLIP_DIM)
        if expected != CLIP_DIM:
            model_warning = (f"The trained image model expects {expected} features but this code produces "
                             f"{CLIP_DIM}. Restart/reboot the app or retrain the image model. "
                             f"Using the forensic checks only for now.")
        elif features["clip_embedding"] is None:
            model_warning = "The CLIP vision model couldn't be loaded, so only the forensic checks were used."
        if model_warning:
            print(model_warning)
            model, model_meta = None, None

    # --- Verdict ---
    model_accuracy = 0.0
    model_prob = None
    total_w = sum(s["weight"] for s in signals)
    heuristic_prob = sum(s["score"] * s["weight"] for s in signals) / total_w if total_w else 0.5
    if ai_hits:
        fake_prob = 0.97
        method = "provenance_metadata"
    else:
        if model is not None:
            # Blend: the CLIP model leads (80%); the forensic checks temper it (20%)
            model_prob = float(model.predict_proba(image_features_to_vector(features).reshape(1, -1))[0][1])
            fake_prob = 0.8 * model_prob + 0.2 * heuristic_prob
            method = "ml_model"
            model_accuracy = (model_meta or {}).get("accuracy", 0.0)
        else:
            fake_prob = heuristic_prob
            method = "forensic_heuristic"
        # Complete camera capture data (make, model and exposure settings) is evidence of a real
        # photo — generators don't write it — so discount the AI probability. Not a guarantee:
        # EXIF can be forged, hence a discount rather than an override.
        if len(camera_fields) >= 4 and {"Make", "Model"} <= set(camera_fields):
            fake_prob *= 0.6
        # Strong periodic upsampling peaks are a specific tell on their own (unless a camera vouches for it)
        if peak_score > 2.0 and len(camera_fields) < 3:
            fake_prob = max(fake_prob, 0.6)

    # Leave a middle band for genuinely uncertain cases: narrow (45–55%) with the trained
    # CLIP model, wider (40–55%) when only the forensic checks are available
    low = 0.45 if method == "ml_model" else 0.40
    if fake_prob >= 0.55:
        prediction, confidence = "SYNTHETIC", fake_prob
    elif fake_prob <= low:
        prediction, confidence = "AUTHENTIC", 1 - fake_prob
    else:
        prediction, confidence = "INCONCLUSIVE", max(fake_prob, 1 - fake_prob)

    # Face box overlay for display
    overlay = rgb.copy()
    if face:
        x1, y1, x2, y2 = face["box"]
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (88, 166, 255), max(2, width // 300))

    progress(1.0)
    return {
        "prediction": prediction,
        "confidence": float(confidence),
        "fake_probability": float(fake_prob),
        "real_probability": float(1 - fake_prob),
        "method": method,
        "model_accuracy": float(model_accuracy),
        "model_probability": model_prob,
        "warning": model_warning,
        "heuristic_probability": float(heuristic_prob),
        "signals": signals,
        "features": features,
        "metadata": {
            "format": fmt,
            "size": f"{width}x{height}",
            "ai_signatures": ai_hits,
            "exif": exif,
            "c2pa_manifest": has_c2pa,
        },
        "visuals": {
            "overlay": overlay,
            "noise": noise_map,
            "spectrum": spectrum_view,
            "ela": ela_view,
        },
    }


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python image_engine.py <image_path>")
        sys.exit(1)
    res = analyze_image(sys.argv[1])
    print(f"PREDICTION: {res['prediction']} ({res['confidence']*100:.1f}% confidence, {res['method']})")
    for s in res["signals"]:
        print(f"  - {s['name']}: {s['value']} -> suspicion {s['score']:.1f}  | {s['detail']}")
