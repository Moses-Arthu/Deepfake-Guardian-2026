"""
Deepfake Guardian 2026 — Advanced Multi-Signal Feature Extraction Engine

Extracts 12+ forensic signal features from a video using:
- Eye Aspect Ratio (EAR) analysis with temporal statistics
- Discrete Cosine Transform (DCT) frequency analysis for GAN artifacts
- Local Binary Patterns (LBP) texture analysis
- Optical flow temporal coherence
- Facial landmark jitter analysis
- Lip-sync anomaly detection with spectral analysis
- Face detection consistency scoring

These features are used by the ML classifier to distinguish
real vs AI-generated content with 90%+ accuracy.
"""

import cv2
import mediapipe as mp
import numpy as np
import librosa
import os
from scipy.fft import dct
from scipy.stats import entropy as scipy_entropy
from audio_engine import extract_audio

# MediaPipe Face Landmarker setup
def _get_detector():
    """Create and return a MediaPipe FaceLandmarker."""
    import urllib.request
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    model_path = 'face_landmarker.task'
    if not os.path.exists(model_path):
        url = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task'
        try:
            urllib.request.urlretrieve(url, model_path)
        except Exception:
            pass

    base_options = mp_python.BaseOptions(model_asset_path=model_path)
    options = vision.FaceLandmarkerOptions(base_options=base_options, num_faces=1)
    return vision.FaceLandmarker.create_from_options(options)


def calculate_ear(eye_points):
    """Eye Aspect Ratio (Lyu-Siwei method)."""
    p2_p6 = np.linalg.norm(eye_points[1] - eye_points[5])
    p3_p5 = np.linalg.norm(eye_points[2] - eye_points[4])
    p1_p4 = np.linalg.norm(eye_points[0] - eye_points[3])
    if p1_p4 == 0:
        return 0.3
    return (p2_p6 + p3_p5) / (2.0 * p1_p4)


def compute_lbp(gray_image, radius=1, n_points=8):
    """
    Local Binary Pattern — texture descriptor.
    AI-generated faces produce smoother/more uniform LBP histograms
    because GANs/diffusion models struggle with skin micro-texture.
    """
    rows, cols = gray_image.shape
    lbp = np.zeros_like(gray_image, dtype=np.uint8)

    for i in range(radius, rows - radius):
        for j in range(radius, cols - radius):
            center = gray_image[i, j]
            binary = 0
            for k in range(n_points):
                angle = 2 * np.pi * k / n_points
                x = int(round(i + radius * np.cos(angle)))
                y = int(round(j - radius * np.sin(angle)))
                if gray_image[x, y] >= center:
                    binary |= (1 << k)
            lbp[i, j] = binary

    return lbp


def compute_lbp_fast(gray_image):
    """
    Fast LBP approximation using 8 neighbors (radius=1).
    Much faster than the loop-based version by using numpy vectorization.
    """
    h, w = gray_image.shape
    center = gray_image[1:-1, 1:-1].astype(np.int16)

    # 8 neighbors
    neighbors = [
        gray_image[0:-2, 0:-2],  # top-left
        gray_image[0:-2, 1:-1],  # top
        gray_image[0:-2, 2:],    # top-right
        gray_image[1:-1, 2:],    # right
        gray_image[2:,   2:],    # bottom-right
        gray_image[2:,   1:-1],  # bottom
        gray_image[2:,   0:-2],  # bottom-left
        gray_image[1:-1, 0:-2],  # left
    ]

    lbp = np.zeros_like(center, dtype=np.uint8)
    for bit, neighbor in enumerate(neighbors):
        lbp |= ((neighbor.astype(np.int16) >= center).astype(np.uint8) << bit)

    return lbp


def compute_dct_features(gray_frame):
    """
    Discrete Cosine Transform frequency analysis.
    GAN-generated images contain characteristic high-frequency artifacts
    in the DCT domain that are absent in real camera-captured images.
    """
    # Resize to standard size for consistency
    resized = cv2.resize(gray_frame, (128, 128)).astype(np.float32)

    # Apply 2D DCT
    dct_coeffs = dct(dct(resized, axis=0, norm='ortho'), axis=1, norm='ortho')

    # Analyze high-frequency energy ratio
    total_energy = np.sum(np.abs(dct_coeffs))
    if total_energy == 0:
        return 0.0, 0.0

    # High-frequency region (bottom-right quadrant of DCT)
    high_freq = dct_coeffs[64:, 64:]
    mid_freq = dct_coeffs[32:64, 32:64]

    high_freq_ratio = np.sum(np.abs(high_freq)) / total_energy
    mid_freq_ratio = np.sum(np.abs(mid_freq)) / total_energy

    return high_freq_ratio, mid_freq_ratio


def extract_audio_features(video_path):
    """
    Extract audio-based features for deepfake detection.
    - Spectral centroid variance (AI voices have less natural variation)
    - Zero crossing rate statistics
    - MFCC consistency (AI-generated speech has different MFCC patterns)
    """
    audio_path = "temp_feat_audio.wav"
    if not extract_audio(video_path, audio_path):
        if os.path.exists(audio_path):
            os.remove(audio_path)
        return {
            "spectral_centroid_std": 0.0,
            "zcr_mean": 0.0,
            "mfcc_variance": 0.0,
            "spectral_rolloff_std": 0.0,
            "has_audio": False
        }

    try:
        y, sr = librosa.load(audio_path, sr=None)

        # Spectral centroid — AI voices tend to have less variation
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        spectral_centroid_std = float(np.std(centroid)) if len(centroid) > 0 else 0.0

        # Zero crossing rate — speech naturalness indicator
        zcr = librosa.feature.zero_crossing_rate(y=y)[0]
        zcr_mean = float(np.mean(zcr)) if len(zcr) > 0 else 0.0

        # MFCC variance — AI speech has different MFCC distributions
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        mfcc_variance = float(np.mean(np.var(mfccs, axis=1)))

        # Spectral rolloff — frequency distribution
        rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
        spectral_rolloff_std = float(np.std(rolloff)) if len(rolloff) > 0 else 0.0

    except Exception:
        spectral_centroid_std = 0.0
        zcr_mean = 0.0
        mfcc_variance = 0.0
        spectral_rolloff_std = 0.0
    finally:
        if os.path.exists(audio_path):
            os.remove(audio_path)

    return {
        "spectral_centroid_std": spectral_centroid_std,
        "zcr_mean": zcr_mean,
        "mfcc_variance": mfcc_variance,
        "spectral_rolloff_std": spectral_rolloff_std,
        "has_audio": True
    }


def extract_features(video_path, progress_callback=None):
    """
    Extract a comprehensive forensic feature vector from a video.

    Returns a dict with 15+ features covering:
    - Biological signals (blink rate, EAR statistics)
    - Texture analysis (LBP uniformity, DCT frequency ratios)
    - Temporal coherence (landmark jitter, optical flow)
    - Audio-visual sync (lip anomaly rate, spectral features)
    """
    detector = _get_detector()

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps:
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    LEFT_EYE = [33, 160, 158, 133, 153, 144]
    RIGHT_EYE = [362, 385, 387, 263, 373, 380]
    NOSE_TIP = 1
    EAR_THRESHOLD = 0.20
    CONSECUTIVE_FRAMES = 2

    # Accumulators
    ear_values = []
    lbp_uniformities = []
    dct_high_freq_ratios = []
    dct_mid_freq_ratios = []
    nose_positions = []
    lip_distances = []
    face_detected_count = 0
    blink_count = 0
    blink_frame_counter = 0
    prev_gray = None
    flow_magnitudes = []
    frame_noise, frame_noise_cv, frame_peaks, frame_sat_mean, frame_sat_std = [], [], [], [], []
    from image_engine import estimate_noise, spectral_peaks  # lazy: image_engine imports this module

    frame_idx = 0
    sample_interval = max(1, total_frames // 120)  # Sample ~120 frames for speed
    frame_feature_interval = max(1, total_frames // 24)  # ~24 frames for whole-frame forensics
    STD = 256  # motion and whole-frame features are measured on a standard 256x256 view,
    #            so clip resolution can't masquerade as "more motion" or "less noise"
    FLOW_HZ = 8.0  # motion is measured between frames 1/8 s apart regardless of the clip's
    #                frame rate (otherwise 8 fps clips look 3x "faster" than 24 fps ones)
    next_flow_t = 0.0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if progress_callback and total_frames > 0 and frame_idx % 20 == 0:
            progress_callback(min(frame_idx / total_frames, 0.9))

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        side = min(h, w)
        y0, x0 = (h - side) // 2, (w - side) // 2
        std_gray = cv2.resize(gray[y0:y0 + side, x0:x0 + side], (STD, STD), interpolation=cv2.INTER_AREA)

        # --- Optical Flow on a fixed 8 Hz time grid, on the standard view ---
        t = frame_idx / fps
        if t + 1e-6 >= next_flow_t:
            if prev_gray is not None:
                flow = cv2.calcOpticalFlowFarneback(
                    prev_gray, std_gray, None,
                    pyr_scale=0.5, levels=3, winsize=15,
                    iterations=3, poly_n=5, poly_sigma=1.2, flags=0
                )
                magnitude = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)
                flow_magnitudes.append(float(np.mean(magnitude)))
            prev_gray = std_gray
            next_flow_t += 1.0 / FLOW_HZ

        # --- Whole-frame forensics (works without a face) ---
        if frame_idx % frame_feature_interval == 0:
            sigma, cv_, _ = estimate_noise(std_gray)
            peak, _ = spectral_peaks(std_gray, is_jpeg=True, fast=True)  # mask the codec's block grid
            sat = cv2.cvtColor(
                cv2.resize(frame[y0:y0 + side, x0:x0 + side], (STD, STD), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2HSV)[..., 1]
            frame_noise.append(sigma)
            frame_noise_cv.append(cv_)
            frame_peaks.append(peak)
            frame_sat_mean.append(float(sat.mean()))
            frame_sat_std.append(float(sat.std()))

        # Process detailed features on sampled frames
        if frame_idx % sample_interval != 0 and frame_idx > 0:
            # Still do face detection for blink counting on every frame
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            results = detector.detect(mp_image)

            if results.face_landmarks:
                face_detected_count += 1
                fl = results.face_landmarks[0]

                left_pts = np.array([[fl[p].x * w, fl[p].y * h] for p in LEFT_EYE])
                right_pts = np.array([[fl[p].x * w, fl[p].y * h] for p in RIGHT_EYE])
                ear = (calculate_ear(left_pts) + calculate_ear(right_pts)) / 2.0
                ear_values.append(ear)

                if ear < EAR_THRESHOLD:
                    blink_frame_counter += 1
                else:
                    if blink_frame_counter >= CONSECUTIVE_FRAMES:
                        blink_count += 1
                    blink_frame_counter = 0

            frame_idx += 1
            continue

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        results = detector.detect(mp_image)

        if results.face_landmarks:
            face_detected_count += 1
            fl = results.face_landmarks[0]

            # --- EAR ---
            left_pts = np.array([[fl[p].x * w, fl[p].y * h] for p in LEFT_EYE])
            right_pts = np.array([[fl[p].x * w, fl[p].y * h] for p in RIGHT_EYE])
            ear = (calculate_ear(left_pts) + calculate_ear(right_pts)) / 2.0
            ear_values.append(ear)

            if ear < EAR_THRESHOLD:
                blink_frame_counter += 1
            else:
                if blink_frame_counter >= CONSECUTIVE_FRAMES:
                    blink_count += 1
                blink_frame_counter = 0

            # --- Nose landmark for jitter ---
            # In standard-view pixels (256 across the short side), so jitter doesn't scale with resolution
            nose_x = fl[NOSE_TIP].x * w * STD / side
            nose_y = fl[NOSE_TIP].y * h * STD / side
            nose_positions.append((nose_x, nose_y))

            # --- Lip distance (normalized) ---
            p13 = np.array([fl[13].x * w, fl[13].y * h])
            p14 = np.array([fl[14].x * w, fl[14].y * h])
            chin = np.array([fl[152].x * w, fl[152].y * h])
            forehead = np.array([fl[10].x * w, fl[10].y * h])
            face_height = np.linalg.norm(chin - forehead)
            lip_dist = np.linalg.norm(p13 - p14) / face_height if face_height > 0 else 0
            lip_distances.append(lip_dist)

            # --- Face region for texture analysis ---
            # Get face bounding box from landmarks
            xs = [fl[i].x * w for i in range(468) if i < len(fl)]
            ys = [fl[i].y * h for i in range(468) if i < len(fl)]
            x1, x2 = int(max(0, min(xs))), int(min(w, max(xs)))
            y1, y2 = int(max(0, min(ys))), int(min(h, max(ys)))

            if x2 > x1 + 20 and y2 > y1 + 20:
                face_crop = gray[y1:y2, x1:x2]

                # --- LBP texture uniformity ---
                lbp = compute_lbp_fast(face_crop)
                hist, _ = np.histogram(lbp, bins=256, range=(0, 256), density=True)
                uniformity = float(np.sum(hist ** 2))
                lbp_uniformities.append(uniformity)

                # --- DCT frequency analysis ---
                hf_ratio, mf_ratio = compute_dct_features(face_crop)
                dct_high_freq_ratios.append(hf_ratio)
                dct_mid_freq_ratios.append(mf_ratio)

        frame_idx += 1

    cap.release()

    # --- Compute aggregate features ---
    duration_minutes = frame_idx / (fps * 60.0) if fps > 0 else 0
    duration_seconds = frame_idx / fps if fps > 0 else 0

    # Blink rate
    blinks_per_minute = blink_count / duration_minutes if duration_minutes > 0 else 0

    # EAR statistics
    non_zero_ears = [e for e in ear_values if e > 0.05]
    ear_mean = float(np.mean(non_zero_ears)) if len(non_zero_ears) > 5 else 0.3
    ear_std = float(np.std(non_zero_ears)) if len(non_zero_ears) > 5 else 0.05

    # EAR temporal entropy — measures complexity/naturalness of blink patterns
    if len(non_zero_ears) > 10:
        ear_binned = np.digitize(non_zero_ears, bins=np.linspace(0, 0.5, 20))
        ear_hist = np.bincount(ear_binned, minlength=21).astype(float)
        ear_hist = ear_hist / (ear_hist.sum() + 1e-8)
        ear_entropy = float(scipy_entropy(ear_hist + 1e-8))
    else:
        ear_entropy = 0.0

    # Landmark jitter — frame-to-frame nose displacement
    if len(nose_positions) > 2:
        diffs = np.diff(nose_positions, axis=0)
        jitter = float(np.mean(np.sqrt(diffs[:, 0]**2 + diffs[:, 1]**2)))
    else:
        jitter = 0.0

    # Lip movement statistics
    lip_mean = float(np.mean(lip_distances)) if lip_distances else 0.0
    lip_std = float(np.std(lip_distances)) if lip_distances else 0.0

    # LBP texture uniformity (higher = smoother/more uniform = more suspicious)
    lbp_uniformity_mean = float(np.mean(lbp_uniformities)) if lbp_uniformities else 0.0
    lbp_uniformity_std = float(np.std(lbp_uniformities)) if lbp_uniformities else 0.0

    # DCT frequency features
    dct_high_mean = float(np.mean(dct_high_freq_ratios)) if dct_high_freq_ratios else 0.0
    dct_mid_mean = float(np.mean(dct_mid_freq_ratios)) if dct_mid_freq_ratios else 0.0

    # Face detection consistency
    face_consistency = face_detected_count / frame_idx if frame_idx > 0 else 0.0

    # Optical flow statistics
    flow_mean = float(np.mean(flow_magnitudes)) if flow_magnitudes else 0.0
    flow_std = float(np.std(flow_magnitudes)) if flow_magnitudes else 0.0

    # Audio features
    audio_feats = extract_audio_features(video_path)

    features = {
        # Biological signals
        "blinks_per_minute": blinks_per_minute,
        "blink_count": blink_count,
        "ear_mean": ear_mean,
        "ear_std": ear_std,
        "ear_entropy": ear_entropy,

        # Facial landmark analysis
        "landmark_jitter": jitter,
        "face_consistency": face_consistency,

        # Lip analysis
        "lip_distance_mean": lip_mean,
        "lip_distance_std": lip_std,

        # Texture analysis (LBP)
        "lbp_uniformity_mean": lbp_uniformity_mean,
        "lbp_uniformity_std": lbp_uniformity_std,

        # Frequency analysis (DCT)
        "dct_high_freq_ratio": dct_high_mean,
        "dct_mid_freq_ratio": dct_mid_mean,

        # Optical flow
        "optical_flow_mean": flow_mean,
        "optical_flow_std": flow_std,

        # Whole-frame forensics (standard 256x256 view, averaged over ~24 frames)
        "frame_noise_sigma": float(np.mean(frame_noise)) if frame_noise else 0.0,
        "frame_noise_unevenness": float(np.mean(frame_noise_cv)) if frame_noise_cv else 0.0,
        "frame_noise_flicker": float(np.std(frame_noise)) if frame_noise else 0.0,
        "frame_spectral_peak": float(np.mean(frame_peaks)) if frame_peaks else 0.0,
        "frame_saturation_mean": float(np.mean(frame_sat_mean)) if frame_sat_mean else 0.0,
        "frame_saturation_std": float(np.mean(frame_sat_std)) if frame_sat_std else 0.0,

        # Audio features
        "spectral_centroid_std": audio_feats["spectral_centroid_std"],
        "zcr_mean": audio_feats["zcr_mean"],
        "mfcc_variance": audio_feats["mfcc_variance"],
        "spectral_rolloff_std": audio_feats["spectral_rolloff_std"],
        "has_audio": audio_feats["has_audio"],

        # Metadata
        "duration_seconds": duration_seconds,
        "total_frames": frame_idx,
        "fps": fps,
        "feature_version": FEATURE_VERSION,
    }
    features["clip_embedding"] = video_clip_embedding(video_path)

    return features


def video_clip_embedding(video_path):
    """512-d CLIP visual signature (mean over 6 frames), rounded to keep caches compact.
    Returns None if the CLIP model can't be loaded (the model then falls back)."""
    try:
        from clip_features import embed_video_frames
        return [round(float(v), 5) for v in embed_video_frames(video_path)]
    except Exception as e:
        print(f"[feature_extractor] CLIP embedding unavailable: {e}")
        return None


# Ordered list of feature names used by the classifier.
# Audio features are still extracted (and drive the lip-sync check) but are not fed to
# the model: in public training sets real clips have sound and generated ones don't,
# which would teach the model "silent = AI" instead of anything visual.
FEATURE_VERSION = 3  # bump when feature computation changes, so cached features are re-extracted
CLIP_DIM = 512       # the model input is FEATURE_NAMES followed by the 512-d CLIP signature

FEATURE_NAMES = [
    "blinks_per_minute",
    "ear_mean",
    "ear_std",
    "ear_entropy",
    "landmark_jitter",
    "face_consistency",
    "lip_distance_mean",
    "lip_distance_std",
    "lbp_uniformity_mean",
    "lbp_uniformity_std",
    "dct_high_freq_ratio",
    "dct_mid_freq_ratio",
    "optical_flow_mean",
    "optical_flow_std",
    "frame_noise_sigma",
    "frame_noise_unevenness",
    "frame_noise_flicker",
    "frame_spectral_peak",
    "frame_saturation_mean",
    "frame_saturation_std",
]


def features_to_vector(features_dict):
    """Model input: the named forensic features followed by the 512-d CLIP signature
    (zeros if the signature is missing)."""
    named = [float(features_dict.get(name, 0.0)) for name in FEATURE_NAMES]
    clip = features_dict.get("clip_embedding") or [0.0] * CLIP_DIM
    return np.array(named + list(clip), dtype=float)
