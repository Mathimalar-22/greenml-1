# src/dashboard_user_data.py

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.model_selection import train_test_split
from codecarbon import EmissionsTracker
from autogluon.tabular import TabularPredictor

st.set_page_config(page_title="GreenML: Upload & Explore", layout="wide")
st.title("🌱 GreenML: Upload Your Data & Explore Model Trade-Offs")

# 1) DATA UPLOAD
st.sidebar.header("1. Upload & Configure")
uploaded = st.sidebar.file_uploader("Upload your CSV file", type=["csv"])
if not uploaded:
    st.info("Please upload a CSV in the sidebar to begin.")
    st.stop()

df = pd.read_csv(uploaded)
st.write("### Data Preview", df.head())

# 2) USER SETTINGS
target = st.sidebar.selectbox("Select target column", df.columns)
test_pct = st.sidebar.slider("Validation split (%)", 5, 50, 20)
time_limit = st.sidebar.number_input("AutoML time limit (s)", 60, 1800, 300)

# 3) RUN PIPELINE
if st.sidebar.button("▶️ Run GreenML"):
    # 3a) Preprocess & split
    data = df.dropna(subset=[target]).dropna(axis=1, how="all")
    X = data.drop(columns=[target])
    y = data[target]
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_pct / 100, random_state=42
    )
    st.sidebar.info("Training models and tracking energy…")
    tracker = EmissionsTracker(project_name="GreenML-User-Run")
    tracker.start()
    train_data = pd.concat([X_train, y_train.rename(target)], axis=1)
    predictor = TabularPredictor(label=target).fit(
        train_data=train_data,
        time_limit=int(time_limit),
        verbosity=0
    )
    energy_kwh = tracker.stop()
    st.sidebar.success(f"Trained in {energy_kwh:.6f} kWh")

    # 3b) Build metrics table
    lb = predictor.leaderboard(silent=True)
    metrics = []
    for _, r in lb.iterrows():
        metrics.append({
            "model": r["model"],
            "accuracy": r["score_val"],
            "energy_kwh": energy_kwh
        })
    mdf = pd.DataFrame(metrics)

    # 3c) Unique per-model best
    best = (
        mdf
        .sort_values(by=["accuracy", "energy_kwh"], ascending=[False, True])
        .groupby("model", as_index=False)
        .first()
    )

    # 3d) Pareto compute
    pts = best[["energy_kwh", "accuracy"]].to_numpy()
    mask = np.ones(len(pts), dtype=bool)
    for i, p in enumerate(pts):
        if mask[i]:
            mask[mask] = ~np.all(pts[mask] < p, axis=1)
            mask[i] = True
    pareto = best[mask]

    # 4) SHOW TABLE & PLOT
    st.subheader("All Models Performance")
    st.dataframe(best, width=800)

    st.subheader("Pareto Frontier")
    fig = px.scatter(
        pareto,
        x="energy_kwh", y="accuracy",
        text="model",
        labels={"energy_kwh": "Energy (kWh)", "accuracy": "Accuracy"},
        title="Accuracy vs. Energy Pareto Frontier"
    )
    fig.update_traces(textposition="top center")
    st.plotly_chart(fig, use_container_width=True)

    # 5) ALLOW MODEL SELECTION
    st.sidebar.header("2. Choose Model")
    choice = st.sidebar.selectbox("Deploy this model", pareto["model"])
    if st.sidebar.button("Show Inference Demo"):
        st.sidebar.write(f"**Model:** {choice}")
        st.sidebar.write(
            f"**Accuracy:** {best.loc[best.model == choice, 'accuracy'].iloc[0]:.4f}"
        )
        st.sidebar.write(f"**Train energy:** {energy_kwh:.6f} kWh")

