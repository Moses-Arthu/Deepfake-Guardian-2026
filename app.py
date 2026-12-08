import streamlit as st
import os
import sys
import json

# Ensure current directory is in path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from vision_engine import process_video_vision
from audio_engine import process_video_audio_sync
from report_generator import generate_report
from classifier import predict_video, load_model, apply_blink_evidence
from feature_extractor import FEATURE_NAMES, CLIP_DIM
from image_engine import analyze_image, load_image_model
import yt_dlp

def download_video_from_url(url, output_path, progress_bar):
    ydl_opts = {
        # Prefer a single file that contains both video and audio to avoid needing ffmpeg for merging
        'format': 'best[ext=mp4]/best', 
        'outtmpl': output_path.replace('.mp4', ''),
        'overwrites': True,
        'quiet': True,
        'no_warnings': True,
    }
    
    # Progress hook for yt-dlp
    def progress_hook(d):
        if d['status'] == 'downloading':
            p = d.get('_percent_str', '0%').replace('%','')
            try:
                progress_bar.progress(float(p)/100, text=f"Downloading video... {p}%")
            except:
                pass
        elif d['status'] == 'finished':
            progress_bar.progress(1.0, text="Download complete! Finalizing...")

    ydl_opts['progress_hooks'] = [progress_hook]

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        # Ensure it ends with .mp4 as requested by outtmpl if yt-dlp didn't rename it
        actual_file = ydl.prepare_filename(info)
        if not actual_file.endswith('.mp4') and os.path.exists(actual_file):
             # This can happen if format merge fails or similar
             pass 
        return info.get('title', 'URL Video')

st.set_page_config(page_title="Deepfake Guardian 2026", layout="wide")

# Custom Dark Theme + Styling
st.markdown("""
    <style>
    .main {
        background-color: #0d1117;
        color: #c9d1d9;
    }
    h1, h2, h3 {
        color: #58a6ff;
        font-family: 'Courier New', Courier, monospace;
    }
    .metric-container {
        background-color: #161b22;
        border-right: 4px solid #58a6ff;
        padding: 20px;
        border-radius: 8px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.5);
    }
    .stButton>button {
        background-color: #238636;
        color: white;
        border: none;
        border-radius: 6px;
        font-weight: bold;
    }
    .stDownloadButton>button {
        background-color: #1f6feb;
        color: white;
    }
    .feature-card {
        background-color: #161b22;
        padding: 12px;
        border-radius: 8px;
        margin: 4px 0;
        border-left: 3px solid #58a6ff;
    }
    </style>
""", unsafe_allow_html=True)

st.title("🛡️ Deepfake Guardian 2026")
st.markdown("### Forensic Synthetic Media Analysis Framework")
st.markdown("Upload a video or image to analyze using **ML-powered multi-signal forensic detection** with DCT frequency analysis, LBP texture analysis, optical flow, and biological markers.")

# --- Sidebar: Model Status & Calibration ---
with st.sidebar:
    st.markdown("## ⚙️ Model Control")

    # Load the CLIP vision model once per server (first run on a new server downloads ~350 MB)
    @st.cache_resource(show_spinner="Loading the CLIP vision model (first start downloads ~350 MB)…")
    def _warm_clip():
        from clip_features import _get_net
        _get_net()
        return True
    try:
        _warm_clip()
    except Exception as e:
        st.warning(f"CLIP vision model unavailable ({e}); trained models will fall back to forensic rules.")

    expected_video_dim = len(FEATURE_NAMES) + CLIP_DIM
    model, meta = load_model()
    if model is not None and getattr(model, "n_features_in_", expected_video_dim) != expected_video_dim:
        st.error(f"⚠️ Video model expects {model.n_features_in_} features, but this app version produces "
                 f"{expected_video_dim}. Reboot the app so it loads the latest code (or retrain in Admin). "
                 f"Video analysis will use the built-in forensic rules until then.")
        model, meta = None, None
    elif model is not None and meta is not None:
        accuracy = meta.get("accuracy", 0)
        color = "🟢" if accuracy >= 0.9 else "🟡" if accuracy >= 0.7 else "🔴"
        st.success(f"{color} Video Model Loaded")
        st.metric("Validation Accuracy", f"{accuracy*100:.1f}%")
        st.caption(f"Trained on {meta.get('num_real', '?')} real + {meta.get('num_fake', '?')} fake videos")
        st.caption(f"F1 Score: {meta.get('f1_score', 0)*100:.1f}%")
    if model is None:
        st.warning("⚠️ No usable trained video model. Using heuristic fallback.")
        st.caption("An admin can train one from the Admin panel.")

    img_model, img_meta = load_image_model()
    if img_model is not None and img_meta is not None:
        st.success(f"🖼️ Image Model Loaded — {img_meta.get('accuracy', 0)*100:.1f}% accuracy")
        st.caption(f"Trained on {img_meta.get('num_real', '?')} real + {img_meta.get('num_fake', '?')} AI images")
    else:
        st.info("🖼️ Image model: not trained yet (using forensic heuristic)")

    if st.button("🔐 Admin", key="admin_toggle"):
        st.session_state["admin_mode"] = True
        st.rerun()

    st.markdown("---")
    st.markdown("### 📊 Detection Signals")
    st.markdown("""
    - 👁️ **EAR Blink Analysis** — Lyu-Siwei Method
    - 🔬 **DCT Frequency Scan** — GAN artifact detection
    - 🧱 **LBP Texture Analysis** — Skin micro-texture
    - 🌊 **Optical Flow** — Temporal coherence
    - 📍 **Landmark Jitter** — Face stability
    - 👄 **Lip-Sync Analysis** — Phoneme-Viseme check
    - 🎵 **Audio Spectral** — MFCC/Centroid analysis
    """)
    st.markdown("### 🖼️ Image Signals")
    st.markdown("""
    - 🏷️ **Provenance Metadata** — Generator fingerprints
    - 📷 **Camera EXIF** — Capture device data
    - 🌫️ **Sensor Noise** — Camera grain residual
    - 📡 **Fourier Spectrum** — Upsampling artifacts
    - 🧱 **Face Texture** — LBP + DCT on skin
    """)

# --- Admin training panel (replaces the analysis view while open) ---
if st.session_state.get("admin_mode"):
    from admin_panel import render_admin_panel
    render_admin_panel()
    st.stop()

# --- Main Upload Area ---
tab1, tab2, tab3 = st.tabs(["📁 Upload File", "🔗 Video URL", "🖼️ Image Analysis"])

temp_path = "temp_target.mp4"
video_name = ""
ready_to_analyze = False

with tab1:
    uploaded_file = st.file_uploader("Upload Target Video File (MP4)", type=["mp4"])
    if uploaded_file is not None:
        video_name = uploaded_file.name
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.read())
        st.success(f"File '{video_name}' uploaded successfully.")
        ready_to_analyze = True

with tab2:
    video_url = st.text_input("Paste Video URL (YouTube, Vimeo, or Direct Link)")
    if video_url:
        if st.button("📥 FETCH VIDEO"):
            try:
                dl_bar = st.progress(0, text="Initializing download...")
                video_name = download_video_from_url(video_url, temp_path, dl_bar)
                st.session_state['url_video_name'] = video_name
                st.session_state['url_ready'] = True
                st.success(f"Video '{video_name}' fetched successfully.")
                st.rerun()
            except Exception as e:
                st.error(f"Failed to fetch video: {e}")

with tab3:
    uploaded_image = st.file_uploader("Upload Target Image (JPG, PNG, WEBP)", type=["jpg", "jpeg", "png", "webp"])
    if uploaded_image is not None:
        ext = os.path.splitext(uploaded_image.name)[1].lower() or ".png"
        image_path = f"temp_target_image{ext}"
        with open(image_path, "wb") as f:
            f.write(uploaded_image.getvalue())  # raw bytes, so metadata is preserved
        st.image(uploaded_image.getvalue(), caption=uploaded_image.name, width=360)

        if st.button("🔍 RUN IMAGE ANALYSIS"):
            img_bar = st.progress(0, text="Scanning image forensics — 0%")
            def img_cb(p):
                img_bar.progress(p, text=f"Scanning image forensics — {int(p*100)}%")

            img_result = analyze_image(image_path, progress_callback=img_cb)
            img_bar.progress(1.0, text="Image analysis complete!")
            if img_result.get("warning"):
                st.warning(img_result["warning"])

            st.markdown("---")
            st.markdown("## 🔎 Image Analysis Results")

            pred = img_result["prediction"]
            i_col1, i_col2, i_col3 = st.columns(3)
            with i_col1:
                st.metric("Prediction", pred)
            with i_col2:
                st.metric("Confidence", f"{img_result['confidence']*100:.1f}%")
            with i_col3:
                st.metric("Method", {"provenance_metadata": "Metadata", "ml_model": "Model + Forensics"}.get(
                    img_result["method"], "Forensic Heuristic"))
            if img_result.get("model_probability") is not None:
                st.caption(f"Trained model: {img_result['model_probability']*100:.0f}% synthetic "
                           f"(validation accuracy {img_result['model_accuracy']*100:.1f}%) · "
                           f"Forensic checks: {img_result['heuristic_probability']*100:.0f}% synthetic · "
                           f"final score = 80% model + 20% forensic checks (camera EXIF lowers it; strong spectrum artifacts raise it).")

            p_col1, p_col2 = st.columns(2)
            with p_col1:
                st.markdown(f"**Authentic Probability:** {img_result['real_probability']*100:.1f}%")
                st.progress(img_result["real_probability"])
            with p_col2:
                st.markdown(f"**Synthetic Probability:** {img_result['fake_probability']*100:.1f}%")
                st.progress(img_result["fake_probability"])

            if pred == "AUTHENTIC":
                st.success("# ✅ LIKELY AUTHENTIC IMAGE ✅")
            elif pred == "SYNTHETIC":
                st.error("# 🚨 AI-GENERATED IMAGE DETECTED 🚨")
            else:
                st.warning("# ⚠️ INCONCLUSIVE ⚠️")
                st.caption("The forensic signals are mixed. Without generator metadata, clean or re-compressed images are hard to call either way.")

            st.markdown("### 📊 Forensic Signal Breakdown")
            for s in sorted(img_result["signals"], key=lambda s: s["score"], reverse=True):
                icon = "🔴" if s["score"] >= 0.7 else "🟡" if s["score"] >= 0.3 else "🟢"
                st.markdown(f"""<div class="feature-card">
                    <b>{icon} {s['name']}</b> — <code>{s['value']}</code><br>
                    Suspicion: <b>{s['score']*100:.0f}%</b> | {s['detail']}
                </div>""", unsafe_allow_html=True)

            st.markdown("### 🔬 Forensic Views")
            visuals = img_result["visuals"]
            v1, v2 = st.columns(2)
            with v1:
                st.image(visuals["overlay"], caption="Detected face region", width="stretch")
                st.image(visuals["spectrum"], caption="Fourier spectrum — bright isolated dots = upsampling artifacts", width="stretch")
            with v2:
                st.image(visuals["noise"], caption="Noise residual — real cameras show even grain", width="stretch")
                st.image(visuals["ela"], caption="Error Level Analysis — edited regions stand out", width="stretch")

            with st.expander("📋 Image Metadata"):
                st.json(img_result["metadata"])

            report = {k: v for k, v in img_result.items() if k != "visuals"}
            st.download_button(
                label="📄 Download Image Forensic Report (JSON)",
                data=json.dumps(report, indent=2),
                file_name="Deepfake_Guardian_Image_Report.json",
                mime="application/json"
            )

if st.session_state.get('url_ready') and not ready_to_analyze:
    video_name = st.session_state.get('url_video_name', 'URL Video')
    st.info(f"Ready to analyze: **{video_name}**")
    ready_to_analyze = True

if ready_to_analyze:
    st.success("Target video initialized. System engines ready.")

    if st.button("🚀 RUN FORENSIC ANALYSIS"):
        # ─── Step 1: ML Classification ───
        st.info("🧠 Running ML-powered multi-signal analysis...")

        ml_bar = st.progress(0, text="Extracting forensic features — 0%")
        def ml_cb(p):
            ml_bar.progress(p, text=f"Extracting forensic features — {int(p*100)}%")

        try:
            ml_result = predict_video(temp_path, progress_callback=ml_cb)
        except Exception as e:
            st.error(f"Analysis failed: {type(e).__name__}: {e}")
            st.stop()
        ml_bar.progress(1.0, text="Feature extraction complete!")
        if ml_result.get("warning"):
            st.warning(ml_result["warning"])

        # ─── Step 2: Visual Analysis (for video overlay) ───
        vision_bar = st.progress(0, text="Generating EAR overlay video — 0%")
        def vision_cb(p):
            vision_bar.progress(p, text=f"Generating EAR overlay video — {int(p*100)}%")

        vision_results = process_video_vision(temp_path, "output_vision.mp4", vision_cb)
        vision_bar.progress(1.0, text="Vision overlay complete!")
        # Strict blink forensics can override the model when blink physiology clearly fails
        ml_result = apply_blink_evidence(ml_result, vision_results.get("blink_forensics"))

        # ─── Step 3: Audio-Visual Sync (for video overlay) ───
        audio_bar = st.progress(0, text="Generating Lip-Sync overlay video — 0%")
        def audio_cb(p):
            audio_bar.progress(p, text=f"Generating Lip-Sync overlay video — {int(p*100)}%")

        audio_results = process_video_audio_sync(temp_path, "output_audio.mp4", audio_cb)
        audio_bar.progress(1.0, text="Audio-Visual overlay complete!")

        # ─── Step 4: Generate Report ───
        with st.spinner("Generating Forensic Report..."):
            pdf_path = generate_report(vision_results, audio_results, video_name, ml_result=ml_result)

        # ═══════════════════════════════════════════════════
        #                    RESULTS DISPLAY
        # ═══════════════════════════════════════════════════
        st.markdown("---")
        st.markdown("## 🔎 Analysis Results")

        # ─── ML VERDICT (Primary) ───
        prediction = ml_result["prediction"]
        confidence = ml_result["confidence"]
        method = ml_result["method"]
        fake_prob = ml_result["fake_probability"]
        real_prob = ml_result["real_probability"]

        st.markdown("### 🧠 ML Classifier Verdict")

        verdict_col1, verdict_col2, verdict_col3 = st.columns(3)
        with verdict_col1:
            st.metric("Prediction", prediction)
        with verdict_col2:
            st.metric("Confidence", f"{confidence*100:.1f}%")
        with verdict_col3:
            model_acc = ml_result.get("model_accuracy", 0)
            st.metric("Model Accuracy", f"{model_acc*100:.1f}%" if model_acc > 0 else "Heuristic")

        # Probability bars
        prob_col1, prob_col2 = st.columns(2)
        with prob_col1:
            st.markdown(f"**Authentic Probability:** {real_prob*100:.1f}%")
            st.progress(real_prob)
        with prob_col2:
            st.markdown(f"**Synthetic Probability:** {fake_prob*100:.1f}%")
            st.progress(fake_prob)

        # Final Verdict Banner
        if prediction == "AUTHENTIC":
            st.success("# ✅ LIKELY AUTHENTIC MEDIA ✅")
            st.caption(f"The ML model ({method}) classifies this media as genuine with {confidence*100:.1f}% confidence.")
        else:
            st.error("# 🚨 SYNTHETIC MEDIA DETECTED 🚨")
            st.caption(f"The ML model ({method}) classifies this media as AI-generated with {confidence*100:.1f}% confidence.")
        if ml_result.get("blink_note"):
            st.warning("👁️ " + ml_result["blink_note"])

        st.markdown("---")

        # ─── Feature Breakdown ───
        if ml_result.get("contributions"):
            st.markdown("### 📊 Feature Importance Breakdown")
            st.caption("Which forensic signals contributed most to the verdict:")

            contrib = ml_result["contributions"]
            sorted_contrib = sorted(contrib.items(), key=lambda x: x[1]["importance"], reverse=True)

            # Display top features
            feature_labels = {
                "blinks_per_minute": "👁️ Blink Rate (blinks/min)",
                "ear_mean": "👁️ Average Eye Openness",
                "ear_std": "👁️ Eye Variance (EAR σ)",
                "ear_entropy": "👁️ Blink Pattern Complexity",
                "landmark_jitter": "📍 Facial Landmark Jitter",
                "face_consistency": "👤 Face Detection Consistency",
                "lip_distance_mean": "👄 Avg Lip Distance",
                "lip_distance_std": "👄 Lip Movement Variance",
                "lbp_uniformity_mean": "🧱 Skin Texture Uniformity (LBP)",
                "lbp_uniformity_std": "🧱 Texture Consistency (LBP σ)",
                "dct_high_freq_ratio": "🔬 High-Freq DCT Energy",
                "dct_mid_freq_ratio": "🔬 Mid-Freq DCT Energy",
                "optical_flow_mean": "🌊 Optical Flow (mean)",
                "optical_flow_std": "🌊 Optical Flow Variance",
                "spectral_centroid_std": "🎵 Spectral Centroid Variance",
                "zcr_mean": "🎵 Zero Crossing Rate",
                "mfcc_variance": "🎵 MFCC Variance",
                "spectral_rolloff_std": "🎵 Spectral Rolloff Variance",
                "frame_noise_sigma": "🌫️ Frame Sensor Noise",
                "frame_noise_unevenness": "🌫️ Noise Unevenness",
                "frame_noise_flicker": "🌫️ Noise Flicker Between Frames",
                "frame_spectral_peak": "📡 Upsampling Artifacts (Spectrum)",
                "frame_saturation_mean": "🎨 Colour Saturation",
                "frame_saturation_std": "🎨 Saturation Variance",
                "clip_visual_signature": "🧠 Deep Visual Signature (CLIP)",
            }

            for name, info in sorted_contrib[:10]:
                label = feature_labels.get(name, name)
                imp = info["importance"]
                val = info["value"]
                st.markdown(f"""<div class="feature-card">
                    <b>#{info['rank']} {label}</b><br>
                    Importance: <b>{imp*100:.1f}%</b> | Value: <code>{val:.4f}</code>
                </div>""", unsafe_allow_html=True)

        st.markdown("---")

        # ─── Individual Engine Results ───
        st.markdown("### 🔬 Individual Engine Results")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### 👁️ Strict Blink Forensics")
            v_conf = vision_results["confidence_score"]
            blink = vision_results.get("blink_forensics") or {}

            if blink.get("judgeable"):
                fails = blink.get("fails", 0)
                summary = (f"**{blink.get('blinks', 0)} blinks** analysed · "
                           f"{sum(c['status']=='pass' for c in blink['checks'])} passed, "
                           f"{sum(c['status']=='warn' for c in blink['checks'])} warnings, {fails} failed")
                (st.success if fails == 0 and v_conf < 0.3 else st.warning if fails == 0 else st.error)(summary)
                icons = {"pass": "🟢", "warn": "🟡", "fail": "🔴"}
                for c in blink["checks"]:
                    st.markdown(f"{icons[c['status']]} **{c['name']}** — `{c['value']}`  \n"
                                f"<small>{c['detail']}</small>", unsafe_allow_html=True)
            else:
                st.info(f"Blink forensics not applicable: {blink.get('reason', 'no face found')}")
                st.caption(f"Blinks per minute (simple count): {vision_results['blinks_per_minute']:.1f}")

            st.metric("Vision Suspicion Score", f"{v_conf*100:.0f}%")
            st.video("output_vision.mp4")

        with col2:
            st.markdown("#### 👄 Phoneme-Viseme Sync")
            anomalies = audio_results["anomalies_count"]
            a_conf = audio_results.get("confidence_score", 0.0)

            if a_conf < 0.3:
                st.success(f"**Desync Anomalies:** {anomalies} (Normal)")
            elif a_conf < 0.6:
                st.warning(f"**Desync Anomalies:** {anomalies} (Borderline)")
            else:
                st.error(f"**Desync Anomalies:** {anomalies} (Anomalous)")

            st.metric("Audio Suspicion Score", f"{a_conf*100:.0f}%")
            st.video("output_audio.mp4")

        # ─── Raw Feature Values (expandable) ───
        with st.expander("📋 Raw Feature Values"):
            features = ml_result.get("features", {})
            feature_data = {k: f"{v:.6f}" if isinstance(v, float) else str(v)
                          for k, v in features.items()
                          if k not in ["ear_values", "total_frames"]}
            st.json(feature_data)

        # ─── Download Report ───
        with open(pdf_path, "rb") as f:
            pdf_bytes = f.read()

        st.download_button(
            label="📄 Download Full Forensic PDF Report",
            data=pdf_bytes,
            file_name="Deepfake_Guardian_Report.pdf",
            mime="application/pdf"
        )
