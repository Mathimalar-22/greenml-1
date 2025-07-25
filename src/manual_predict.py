# src/manual_predict.py

import streamlit as st
import pandas as pd
from codecarbon import EmissionsTracker
from autogluon.tabular import TabularPredictor
import os

# Load the predictor path you recorded in train.py
PREDICTOR_PATH_FILE = "results/predictor_path.txt"
if not os.path.exists(PREDICTOR_PATH_FILE):
    st.error("No predictor_path.txt found. Run src/train.py first!")
    st.stop()

predictor_folder = open(PREDICTOR_PATH_FILE).read().strip()
PREDICTOR = TabularPredictor.load(predictor_folder)

st.set_page_config(page_title="GreenML Manual Predictor", layout="centered")
st.title("GreenML: Manual Inference")

st.markdown(
    """
    Enter feature values for a single passenger below, and hit **Predict**.
    The model will return the predicted label plus the kWh used for inference.
    """
)

# === 1) Input form ===
with st.form("inference_form"):
    # Adjust these fields to match your dataset columns:
    Pclass   = st.selectbox("Pclass",   [1, 2, 3])
    Sex      = st.selectbox("Sex",      ["male", "female"])
    Age      = st.number_input("Age",      min_value=0.0, max_value=100.0, value=30.0)
    SibSp    = st.number_input("SibSp",    min_value=0,   max_value=10,    value=0)
    Parch    = st.number_input("Parch",    min_value=0,   max_value=10,    value=0)
    Fare     = st.number_input("Fare",     min_value=0.0, value=50.0)
    Embarked = st.selectbox("Embarked", ["S", "C", "Q"])
    submitted = st.form_submit_button("Predict")

# === 2) Run inference when form is submitted ===
if submitted:
    features = {
        "Pclass":   Pclass,
        "Sex":      Sex,
        "Age":      Age,
        "SibSp":    SibSp,
        "Parch":    Parch,
        "Fare":     Fare,
        "Embarked": Embarked
    }
    df = pd.DataFrame([features])

    # Track inference energy
    tracker = EmissionsTracker(project_name="GreenML-Web-Inference")
    tracker.start()
    prediction = PREDICTOR.predict(df).iloc[0]
    energy      = tracker.stop()

    st.success(f"✅ Prediction: **{prediction}**")
    st.info(f"⚡ Inference energy: **{energy:.6f} kWh**")

