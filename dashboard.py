"""
Streamlit Dashboard for Crop Disease Risk Assessment and Detection
"""

import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image
from tensorflow import keras
import plotly.express as px
from datetime import datetime
import json
import os

from model import DiseaseDetectionModel
from risk_assessment import DiseaseRiskAssessment


# ===============================
# PAGE CONFIG
# ===============================
st.set_page_config(
    page_title="Crop Disease Detection & Risk Assessment",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ===============================
# CUSTOM CSS
# ===============================
st.markdown("""
<style>
.main-header {
    font-size: 3rem;
    font-weight: bold;
    color: #2E7D32;
    text-align: center;
    margin-bottom: 2rem;
}
.risk-critical { background:#D32F2F; color:white; padding:1rem; border-radius:8px; }
.risk-high { background:#F57C00; color:white; padding:1rem; border-radius:8px; }
.risk-medium { background:#FBC02D; color:black; padding:1rem; border-radius:8px; }
.risk-low { background:#388E3C; color:white; padding:1rem; border-radius:8px; }
</style>
""", unsafe_allow_html=True)

# ===============================
# SESSION STATE
# ===============================
if "predictions_history" not in st.session_state:
    st.session_state.predictions_history = []
if "model_loaded" not in st.session_state:
    st.session_state.model_loaded = False
if "model" not in st.session_state:
    st.session_state.model = None
if "class_names" not in st.session_state:
    st.session_state.class_names = []


# ===============================
# LOAD MODEL (FIXED)
# ===============================
@st.cache_resource
def load_model():
    base_dir = os.path.dirname(os.path.abspath(__file__))

    model_path = os.path.join(base_dir, "models", "final_model.h5")
    class_path = os.path.join(base_dir, "models", "class_names.json")

    if not os.path.exists(model_path) or not os.path.exists(class_path):
        return None, None, "Model or class file missing"

    try:
        with open(class_path, "r") as f:
            class_names = json.load(f)

        model = keras.models.load_model(model_path, compile=False)

        return model, class_names, None

    except Exception as e:
        return None, None, str(e)


# ===============================
# IMAGE PREPROCESSING
# ===============================
def preprocess_image(image, size=(224, 224)):
    image = image.convert("RGB").resize(size)
    img = np.array(image) / 255.0
    return img


# ===============================
# MAIN APP
# ===============================
def main():
    st.markdown(
        '<h1 class="main-header">🌱 Crop Disease Detection & Risk Assessment</h1>',
        unsafe_allow_html=True
    )

    # ---------- SIDEBAR ----------
    with st.sidebar:
        st.header("⚙️ Settings")
        st.selectbox("Select Model", ["Final Model"])
        st.markdown("---")

        page = st.radio(
            "Navigation",
            ["🔍 Disease Detection", "📈 Risk Assessment", "📚 Disease Database", "📊 Analytics"]
        )

        st.markdown("---")
        st.info(
            "1. Upload leaf images\n"
            "2. View disease & risk\n"
            "3. Check disease info\n"
            "4. View analytics"
        )

    # ---------- LOAD MODEL ----------
if not st.session_state.model_loaded:
    with st.spinner("Loading model..."):
        model, class_names, error = load_model()

        if error:
            st.error(f"❌ Model loading failed: {error}")
            st.stop()

        st.session_state.model = model
        st.session_state.class_names = class_names
        st.session_state.model_loaded = True
        st.success("✅ Model loaded successfully")
    # ---------- PAGE ROUTING ----------
    if page == "🔍 Disease Detection":
        disease_detection_page()
    elif page == "📈 Risk Assessment":
        risk_assessment_page()
    elif page == "📚 Disease Database":
        disease_database_page()
    elif page == "📊 Analytics":
        analytics_page()


# ===============================
# DISEASE DETECTION PAGE
# ===============================
def disease_detection_page():
    st.header("🔍 Leaf Disease Detection")

    uploaded_file = st.file_uploader(
        "Upload leaf image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:
        image = Image.open(uploaded_file)
        st.image(image)

        if st.button("🔬 Analyze Image"):
            img = preprocess_image(image)
            preds = st.session_state.model.predict(
                np.expand_dims(img, 0)
            )[0]

            assessor = DiseaseRiskAssessment()
            result = assessor.calculate_risk_score(
                preds, st.session_state.class_names
            )

            st.session_state.predictions_history.append({
                "timestamp": datetime.now().isoformat(),
                "image": uploaded_file.name,
                "risk_result": result
            })

            display_results(preds, result)


# ===============================
# DISPLAY RESULTS
# ===============================
def display_results(predictions, risk):
    level = risk["risk_level"]
    score = risk["risk_score"] * 100

    css = {
        "Critical": "risk-critical",
        "High": "risk-high",
        "Medium": "risk-medium",
        "Low": "risk-low"
    }

    st.markdown(
        f'<div class="{css[level]}">{level.upper()} RISK : {score:.1f}%</div>',
        unsafe_allow_html=True
    )

    st.subheader("🔬 Disease Result")
    st.write("**Disease:**", risk["disease"])
    st.write("**Confidence:**", f"{risk['confidence']*100:.2f}%")
    st.warning(risk["recommendation"])

    top = np.argsort(predictions)[-5:][::-1]
    fig = px.bar(
        x=[predictions[i]*100 for i in top],
        y=[st.session_state.class_names[i] for i in top],
        orientation="h",
        title="Top Predictions"
    )
    st.plotly_chart(fig)


# ===============================
# RISK ASSESSMENT PAGE
# ===============================
def risk_assessment_page():
    st.header("📈 Field Risk Assessment")
    st.info("Upload multiple images to assess field-level risk")


# ===============================
# DISEASE DATABASE PAGE
# ===============================
def disease_database_page():
    st.header("📚 Disease Database")
    assessor = DiseaseRiskAssessment()

    disease = st.selectbox(
        "Select Disease",
        list(assessor.disease_info.keys())
    )

    info = assessor.disease_info[disease]
    st.write("**Severity:**", info.get("severity"))
    st.info(info.get("treatment"))


# ===============================
# ANALYTICS PAGE
# ===============================
def analytics_page():
    st.header("📊 Analytics")

    if not st.session_state.predictions_history:
        st.info("No history yet")
        return

    df = pd.DataFrame(st.session_state.predictions_history)
    st.dataframe(df)


# ===============================
# RUN
# ===============================
if __name__ == "__main__":
    main()