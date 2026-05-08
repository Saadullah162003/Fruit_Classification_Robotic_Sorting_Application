# app/app.py - Streamlit GUI for the Fruit Classification System

import os
import sys

# ── Make sure src/ is importable regardless of CWD ────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import tensorflow as tf
import streamlit as st
from PIL import Image

from src.config import (MODEL_PATH, TRAIN_DIR, CONFIDENCE_THRESHOLD,
                        CLASS_NAMES, SORTING_BINS)
from src.preprocessing import preprocess_pil_image
from src.utils import get_sorting_bin


# ──────────────────────────────────────────────────────────────────────────────
# Page config (must be first Streamlit call)
# ──────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Fruit Classifier",
    page_icon="🍎",
    layout="centered",
)


# ──────────────────────────────────────────────────────────────────────────────
# Helpers (cached so they only run once per session)
# ──────────────────────────────────────────────────────────────────────────────

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_data
def get_class_names():
    if os.path.exists(TRAIN_DIR):
        names = sorted(
            d for d in os.listdir(TRAIN_DIR)
            if os.path.isdir(os.path.join(TRAIN_DIR, d))
        )
        if names:
            return names
    return CLASS_NAMES


BIN_EMOJI = {
    "Bin A": "🔴", "Bin B": "🟡", "Bin C": "🟠",
    "Bin D": "🟤", "Bin E": "🩷", "Bin F": "🟢",
    "Bin G": "🟩", "Bin H": "🟣", "Bin I": "🍍",
    "Bin J": "🍉",
}

FRUIT_EMOJI = {
    "Apple": "🍎", "Banana": "🍌", "Orange": "🍊",
    "Mango": "🥭", "Strawberry": "🍓", "Kiwi": "🥝",
    "Pear": "🍐", "Grape": "🍇", "Pineapple": "🍍",
    "Watermelon": "🍉",
}


# ──────────────────────────────────────────────────────────────────────────────
# UI
# ──────────────────────────────────────────────────────────────────────────────

st.title("🍎 Fruit Classification System")
st.markdown("Upload a fruit image and the AI will identify it, give a confidence "
            "score, and assign a sorting bin.")

# Sidebar – bin reference
with st.sidebar:
    st.header("📦 Sorting Bin Reference")
    for fruit, bin_name in SORTING_BINS.items():
        emoji = BIN_EMOJI.get(bin_name, "📦")
        st.markdown(f"{emoji} **{fruit}** → {bin_name}")

# Check model availability
model = load_model()
if model is None:
    st.error(
        f"❌ Trained model not found at `{MODEL_PATH}`.\n\n"
        "Please run **`python src/train.py`** from the project root first, "
        "then refresh this page."
    )
    st.stop()

class_names = get_class_names()

# File upload
uploaded_file = st.file_uploader(
    "Upload a fruit image",
    type=["jpg", "jpeg", "png", "webp", "bmp"],
    help="Supported formats: JPG, PNG, WEBP, BMP",
)

if uploaded_file is not None:
    pil_img = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns([1, 1])
    with col1:
        st.image(pil_img, caption="Uploaded Image", use_column_width=True)

    with col2:
        predict_btn = st.button("🔍 Predict", use_container_width=True, type="primary")

        if predict_btn:
            with st.spinner("Analysing image …"):
                img_array = preprocess_pil_image(pil_img)
                scores    = model.predict(img_array, verbose=0)[0]

            class_idx   = int(np.argmax(scores))
            confidence  = float(100 * scores[class_idx])
            fruit_name  = class_names[class_idx] if class_idx < len(class_names) \
                          else f"Class {class_idx}"
            sorting_bin = get_sorting_bin(fruit_name)

            fruit_emoji = FRUIT_EMOJI.get(fruit_name, "🍑")
            bin_emoji   = BIN_EMOJI.get(sorting_bin, "📦")

            # ── Result cards ──────────────────────────────────────────────
            st.markdown("---")
            st.subheader("📊 Prediction Result")

            st.metric("Fruit", f"{fruit_emoji} {fruit_name}")
            st.metric("Confidence", f"{confidence:.1f}%")
            st.metric("Sorting Bin", f"{bin_emoji} {sorting_bin}")

            # Confidence bar
            bar_color = ("green" if confidence >= 75
                         else "orange" if confidence >= CONFIDENCE_THRESHOLD
                         else "red")
            st.progress(int(confidence),
                        text=f"Confidence: {confidence:.1f}%")

            if confidence < CONFIDENCE_THRESHOLD:
                st.warning(f"⚠️ Low confidence ({confidence:.1f}%). "
                           "Try a clearer image with a plain background.")

            # Top-5 scores
            st.markdown("**Top-5 predictions:**")
            top5 = sorted(
                enumerate(scores), key=lambda x: x[1], reverse=True
            )[:5]
            for idx, score in top5:
                name  = class_names[idx] if idx < len(class_names) else f"Class {idx}"
                pct   = float(score * 100)
                emoji = FRUIT_EMOJI.get(name, "")
                st.markdown(
                    f"{emoji} **{name}** – {pct:.2f}%"
                )

else:
    st.info("👆 Upload an image to get started.")

# Footer
st.markdown("---")
st.caption("Fruit Classification System • Powered by MobileNetV2 & TensorFlow")
