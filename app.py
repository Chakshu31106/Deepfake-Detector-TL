"""Deepfake Detector: Streamlit app for images and short videos."""
import os
import tempfile

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from detector.aggregate import METHODS, aggregate
from detector.face import draw_boxes
from detector.pipeline import FINETUNED_KEY, DeepfakePipeline, model_choices

MAX_IMAGE_SIDE = 1600
MAX_VIDEO_MB = 50

st.set_page_config(page_title="Deepfake Detector", layout="wide")


@st.cache_resource(show_spinner="Loading model...")
def load_pipeline(model_key: str) -> DeepfakePipeline:
    return DeepfakePipeline(model_key)


@st.cache_resource(show_spinner=False)
def load_cam(model_key: str):
    from detector.explain import GradCAM
    return GradCAM(load_pipeline(model_key).clf)


def load_image(file) -> np.ndarray:
    img = Image.open(file).convert("RGB")
    img.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    return np.array(img)


def show_verdict(score: float, threshold: float, title: str = "") -> None:
    text = f"{title}score {score:.2f} (threshold {threshold:.2f})"
    if score >= threshold:
        st.error(f"Likely AI-manipulated: {text}")
    else:
        st.success(f"Likely real: {text}")


def disagree(a: float, b: float, threshold: float) -> bool:
    return (a >= threshold) != (b >= threshold)


st.title("Deepfake Detector")
st.caption(
    "Research prototype. 'finetuned' is an EfficientNet-B0 trained on FaceForensics++, so it looks "
    "for face-swap and face-reenactment manipulations in real footage. It was not trained on fully "
    "AI-generated faces (GAN or diffusion) and often calls them real. The other models are "
    "pre-trained baselines. Scores are not calibrated probabilities. Not a forensic tool."
)

with st.sidebar:
    st.header("Settings")
    model_key = st.selectbox("Model", model_choices(), index=0)
    threshold = st.slider(
        "Fake threshold", 0.05, 0.95, 0.5, 0.05,
        help="0.5 is the threshold used in the evaluation. A threshold tuned on one dataset "
             "does not transfer well to other image sources.")
    can_cam = model_key == FINETUNED_KEY
    show_cam = st.checkbox("Show Grad-CAM heatmap", value=False, disabled=not can_cam,
                           help="Highlights the face regions that pushed the score toward 'fake'. "
                                "Available for the fine-tuned model.") and can_cam
    compare = st.checkbox("Compare with another model", value=False)
    others = [m for m in model_choices() if m != model_key]
    baseline_key = st.selectbox("Compare against", others,
                                index=others.index("dima806") if "dima806" in others else 0,
                                disabled=not compare)
    n_frames = st.slider("Frames to sample (video)", 8, 32, 16, 4)
    method = st.selectbox("Aggregation (video)", METHODS, index=0)

pipe = load_pipeline(model_key)
other = load_pipeline(baseline_key) if compare else None
cam = load_cam(model_key) if show_cam else None
tab_img, tab_vid = st.tabs(["Image", "Video"])

with tab_img:
    up = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"], key="img")
    if up:
        rgb = load_image(up)
        with st.spinner("Analyzing..."):
            faces = pipe.analyze_image(rgb)
            faces_b = other.analyze_image(rgb) if other else []
        if not faces:
            st.warning("No face detected. Try a clearer, front-facing photo.")
            st.image(rgb, width="stretch")
        else:
            labels = [f"{f.p_fake:.2f}" for f in faces]
            st.image(draw_boxes(rgb, faces, labels), width="stretch",
                     caption=f"{len(faces)} face(s) found")
            for i, f in enumerate(faces):
                st.markdown(f"**Face {i + 1}**")
                cols = st.columns(1 + int(show_cam) + int(compare))
                with cols[0]:
                    st.image(f.crop, caption="Crop fed to the model", width="stretch")
                    show_verdict(f.p_fake, threshold, f"{model_key}: " if compare else "")
                c = 1
                if show_cam:
                    with cols[c]:
                        overlay, _ = cam.overlay(f.crop)
                        st.image(overlay, caption="Grad-CAM: regions pushing the score toward 'fake'",
                                 width="stretch")
                    c += 1
                if compare:
                    with cols[c]:
                        if i < len(faces_b):
                            fb = faces_b[i]
                            st.image(fb.crop, caption=f"Crop fed to {baseline_key}",
                                     width="stretch")
                            show_verdict(fb.p_fake, threshold, f"{baseline_key}: ")
                            if disagree(f.p_fake, fb.p_fake, threshold):
                                st.warning("The two models disagree on this face. Treat the result "
                                           "as uncertain.")
                        else:
                            st.info(f"{baseline_key} found no matching face.")

with tab_vid:
    up = st.file_uploader("Upload a short video", type=["mp4", "mov", "avi", "mkv", "webm"],
                          key="vid")
    if up:
        if up.size > MAX_VIDEO_MB * 1024 * 1024:
            st.error(f"Video is larger than {MAX_VIDEO_MB} MB. Please upload a shorter clip.")
        else:
            suffix = os.path.splitext(up.name)[1] or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(up.getbuffer())
                path = tmp.name
            results, results_b = [], []
            try:
                with st.spinner("Sampling frames and analyzing faces..."):
                    results, fps = pipe.analyze_video(path, n_frames)
                    if other:
                        results_b, _ = other.analyze_video(path, n_frames)
            except ValueError as e:
                st.error(str(e))
            finally:
                os.remove(path)

            scored = {r.index: r.faces[0] for r in results if r.faces}
            if results and not scored:
                st.warning("No face found in any sampled frame.")
            elif scored:
                df = pd.DataFrame({"frame": list(scored), model_key: [f.p_fake for f in scored.values()]})
                if other:
                    scored_b = {r.index: r.faces[0].p_fake for r in results_b if r.faces}
                    df[baseline_key] = df["frame"].map(scored_b)
                video_score = aggregate(df[model_key], method)
                st.subheader("Video verdict")
                if other and df[baseline_key].notna().any():
                    score_b = aggregate(df[baseline_key].dropna(), method)
                    c1, c2 = st.columns(2)
                    with c1:
                        show_verdict(video_score, threshold, f"{model_key}: ")
                    with c2:
                        show_verdict(score_b, threshold, f"{baseline_key}: ")
                    if disagree(video_score, score_b, threshold):
                        st.warning("The two models disagree on this video. Treat the result as uncertain.")
                else:
                    show_verdict(video_score, threshold)
                st.caption(f"{len(scored)} of {len(results)} sampled frames contained a face. "
                           f"Aggregation: {method}.")
                st.subheader("Score over time")
                plot_cols = [model_key] + ([baseline_key] if other else [])
                st.line_chart(df.set_index("frame")[plot_cols])
                st.subheader("Most suspicious frames")
                top = df.nlargest(3, model_key)
                cols = st.columns(len(top))
                for col, (_, row) in zip(cols, top.iterrows()):
                    face = scored[int(row["frame"])]
                    with col:
                        shown = cam.overlay(face.crop)[0] if show_cam else face.crop
                        st.image(shown, caption=f"frame {int(row['frame'])}: {row[model_key]:.2f}",
                                 width="stretch")
