import cv2
import numpy as np
import streamlit as st

from config import THRESHOLD
from inference import draw_overlay, load_model, predict

st.set_page_config(page_title="Brain Tumor Segmentation", page_icon="🧠", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem;}
    .metric-card {
        background: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 14px;
        padding: 1.2rem;
        text-align: center;
    }
    .metric-label {color: #94a3b8; font-size: 0.85rem; letter-spacing: 0.05em; text-transform: uppercase;}
    .metric-value {color: #f8fafc; font-size: 2rem; font-weight: 700;}
    .tumor-yes {color: #f87171;}
    .tumor-no {color: #4ade80;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading model...")
def get_model():
    return load_model()


def read_upload(uploaded_file):
    data = np.frombuffer(uploaded_file.getvalue(), np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def metric_card(label, value, css_class=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value {css_class}">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


st.title("🧠 Brain Tumor Segmentation")
st.caption("Upload an MRI scan to segment the tumor")

upload_col, threshold_col = st.columns([2, 1])
with upload_col:
    uploaded = st.file_uploader("MRI image", type=["tif", "tiff", "png", "jpg", "jpeg"])
with threshold_col:
    threshold = st.slider("Threshold", 0.1, 0.9, float(THRESHOLD), 0.05)

if uploaded is None:
    st.info("Upload an MRI image to get started.")
    st.stop()

image = read_upload(uploaded)
if image is None:
    st.error("Could not read this image.")
    st.stop()

with st.spinner("Analyzing image..."):
    mask = predict(get_model(), image, threshold=threshold)
    overlay = draw_overlay(image, mask)

tumor_pixels = int(mask.sum())
tumor_percentage = tumor_pixels / mask.size * 100
has_tumor = tumor_pixels > 0

col1, col2, col3 = st.columns(3)
with col1:
    metric_card("Tumor detected", "Yes" if has_tumor else "No", "tumor-yes" if has_tumor else "tumor-no")
with col2:
    metric_card("Tumor coverage", f"{tumor_percentage:.2f}%")
with col3:
    metric_card("Tumor pixels", f"{tumor_pixels:,}")

st.write("")

left, right = st.columns(2)
with left:
    st.subheader("Original")
    st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), use_container_width=True)
with right:
    st.subheader("Segmentation")
    st.image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), use_container_width=True)

ok, buffer = cv2.imencode(".png", overlay)
st.download_button(
    "Download result",
    data=buffer.tobytes(),
    file_name=f"{uploaded.name.rsplit('.', 1)[0]}_prediction.png",
    mime="image/png",
)
