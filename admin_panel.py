"""
Deepfake Guardian 2026 — Admin Training Panel

Password-protected area where an admin uploads labeled real / AI-generated
videos and images and retrains the video and image models at any time.

Password: set ADMIN_PASSWORD in .streamlit/secrets.toml (local) or in the app's
Secrets on Streamlit Community Cloud, or as an environment variable.
"""

import os
import re
import hmac
import streamlit as st

from calibration_engine import REAL_DIR, FAKE_DIR, scan_dataset, cached_baseline_videos, run_calibration
from image_calibration import IMAGE_REAL_DIR, IMAGE_FAKE_DIR, scan_image_dataset, run_image_calibration

VIDEO_TYPES = ["mp4", "mov", "avi", "mkv"]
IMAGE_TYPES = ["jpg", "jpeg", "png", "webp"]


def _admin_password():
    try:
        if "ADMIN_PASSWORD" in st.secrets:
            return str(st.secrets["ADMIN_PASSWORD"])
    except Exception:
        pass  # no secrets file
    return os.environ.get("ADMIN_PASSWORD")


def _safe_name(name):
    base, ext = os.path.splitext(os.path.basename(name))
    base = re.sub(r"[^A-Za-z0-9_.-]+", "_", base).strip("._") or "upload"
    return base[:80], ext.lower()


def _save_uploads(files, folder):
    os.makedirs(folder, exist_ok=True)
    saved = 0
    for f in files:
        base, ext = _safe_name(f.name)
        path = os.path.join(folder, base + ext)
        n = 1
        while os.path.exists(path):
            path = os.path.join(folder, f"{base}_{n}{ext}")
            n += 1
        with open(path, "wb") as out:
            out.write(f.getvalue())
        saved += 1
    return saved


def _login():
    password = _admin_password()
    if not password:
        st.warning("Admin access is not configured.")
        st.markdown(
            "Set an admin password to enable training:\n\n"
            "- **Locally:** create `.streamlit/secrets.toml` containing `ADMIN_PASSWORD = \"your-password\"`\n"
            "- **Streamlit Cloud:** Manage app → ⋮ → Settings → **Secrets**, add the same line"
        )
        return False

    if st.session_state.get("admin_authenticated"):
        return True

    with st.form("admin_login"):
        entered = st.text_input("Admin password", type="password")
        if st.form_submit_button("🔓 Log in"):
            if hmac.compare_digest(entered.encode(), password.encode()):
                st.session_state["admin_authenticated"] = True
                st.rerun()
            else:
                st.error("Wrong password.")
    return False


def _upload_section(kind, real_dir, fake_dir, types, noun):
    """Two labeled uploaders + an 'add to dataset' button."""
    counter_key = f"{kind}_upload_round"
    st.session_state.setdefault(counter_key, 0)
    rnd = st.session_state[counter_key]

    c1, c2 = st.columns(2)
    with c1:
        real_files = st.file_uploader(f"✅ REAL / human {noun}", type=types, accept_multiple_files=True,
                                      key=f"{kind}_real_{rnd}")
    with c2:
        fake_files = st.file_uploader(f"🤖 AI-generated / FAKE {noun}", type=types, accept_multiple_files=True,
                                      key=f"{kind}_fake_{rnd}")

    if st.button(f"➕ Add to {kind} training set", disabled=not (real_files or fake_files), key=f"{kind}_add"):
        n_real = _save_uploads(real_files or [], real_dir)
        n_fake = _save_uploads(fake_files or [], fake_dir)
        st.session_state[counter_key] += 1  # clears the uploaders
        st.session_state[f"{kind}_flash"] = f"Added {n_real} real and {n_fake} fake {noun}. Click Train to update the model."
        st.rerun()

    flash = st.session_state.pop(f"{kind}_flash", None)
    if flash:
        st.success(flash)


def _dataset_manager(kind, items):
    """List uploaded files and allow removing mistakes."""
    on_disk = [i for i in items if "features" not in i]
    if not on_disk:
        return
    with st.expander(f"🗂️ Manage uploaded {kind} files ({len(on_disk)})"):
        labels = {f"[{i['class']}] {i['name']}": i["path"] for i in on_disk}
        to_remove = st.multiselect("Select files to remove", list(labels), key=f"{kind}_remove_sel")
        if st.button("🗑️ Remove selected", disabled=not to_remove, key=f"{kind}_remove"):
            for label in to_remove:
                try:
                    os.remove(labels[label])
                except OSError:
                    pass
            st.rerun()


def _train_button(label, train_fn, key, noun):
    if st.button(label, type="primary", key=key):
        bar = st.progress(0.0, text="Starting…")

        def cb(frac, name):
            bar.progress(min(frac, 0.99), text=f"Extracting features: {name} ({int(frac*100)}%)")

        with st.spinner(f"Training the {noun} model…"):
            try:
                metrics = train_fn(progress_callback=cb)
            except Exception as e:
                bar.empty()
                st.error(f"Training failed: {type(e).__name__}: {e}")
                return
        bar.progress(1.0, text="Training complete")
        if not metrics:
            st.error("Not enough data: add at least 2 REAL and 2 FAKE examples first.")
            return
        st.success(f"✅ {noun.capitalize()} model retrained on {metrics['num_real']} real + {metrics['num_fake']} fake. "
                   f"Validation accuracy: {metrics['accuracy']*100:.1f}%")
        m1, m2, m3 = st.columns(3)
        m1.metric("Precision", f"{metrics['precision']*100:.1f}%")
        m2.metric("Recall", f"{metrics['recall']*100:.1f}%")
        m3.metric("F1 Score", f"{metrics['f1_score']*100:.1f}%")
        with st.expander("Classification report"):
            st.code(metrics["report"])


def render_admin_panel():
    st.markdown("## 🔐 Admin — Model Training")
    if st.button("← Back to analysis"):
        st.session_state["admin_mode"] = False
        st.rerun()

    if not _login():
        return

    st.caption("Upload labeled examples, then retrain. New uploads are added to the existing training data.")
    if os.environ.get("HOME", "").startswith("/home/adminuser"):
        st.warning("On Streamlit Community Cloud, uploaded files and retrained models are lost when the app "
                   "restarts or redeploys. Train locally and commit the model files to keep them.")

    vid_tab, img_tab = st.tabs(["🎬 Video training", "🖼️ Image training"])

    with vid_tab:
        videos = scan_dataset()
        baseline = cached_baseline_videos(videos)
        all_videos = videos + baseline
        n_real = sum(1 for v in all_videos if v["label"] == 0)
        n_fake = sum(1 for v in all_videos if v["label"] == 1)
        s1, s2, s3 = st.columns(3)
        s1.metric("Real videos", n_real)
        s2.metric("Fake videos", n_fake)
        s3.metric("Of which uploaded here", len(videos))
        if baseline:
            st.caption(f"Includes {len(baseline)} videos from the original training set (kept as cached features).")

        _upload_section("video", REAL_DIR, FAKE_DIR, VIDEO_TYPES, "videos")
        _dataset_manager("video", videos)
        st.markdown("---")
        st.caption("Feature extraction takes roughly 10–60 seconds per new video; already-processed videos are cached.")
        _train_button("🧠 TRAIN VIDEO MODEL", run_calibration, "train_video", "video")

    with img_tab:
        images = scan_image_dataset()
        n_real = sum(1 for i in images if i["label"] == 0)
        n_fake = sum(1 for i in images if i["label"] == 1)
        s1, s2 = st.columns(2)
        s1.metric("Real images", n_real)
        s2.metric("AI / fake images", n_fake)
        st.caption("Tip: use a few dozen of each, from varied sources (phones, cameras, social media vs. "
                   "Midjourney, DALL·E, Stable Diffusion, etc.) for a model that generalizes.")

        _upload_section("image", IMAGE_REAL_DIR, IMAGE_FAKE_DIR, IMAGE_TYPES, "images")
        _dataset_manager("image", images)
        st.markdown("---")
        _train_button("🧠 TRAIN IMAGE MODEL", run_image_calibration, "train_image", "image")

    st.markdown("---")
    if st.button("🚪 Log out"):
        st.session_state["admin_authenticated"] = False
        st.session_state["admin_mode"] = False
        st.rerun()
