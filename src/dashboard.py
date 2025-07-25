# src/dashboard.py

import os
import streamlit as st
import pandas as pd
import plotly.express as px

PARETO_CSV = "results/pareto.csv"
SEL_FILE   = "results/selected.txt"

st.set_page_config(page_title="GreenML Dashboard", layout="wide")
st.title("GreenML: Accuracy vs. Energy Trade-off")

# 1. Check that the Pareto CSV exists
if not os.path.exists(PARETO_CSV):
    st.error(f"{PARETO_CSV} not found! Run src/optimize.py first.")
    st.stop()

# 2. Load Pareto frontier
df = pd.read_csv(PARETO_CSV)
df["energy_kwh"] = df["energy_kwh"].abs()

# 3. Scatter plot of all Pareto-optimal models
max_e = df["energy_kwh"].max() * 1.1
fig = px.scatter(
    df,
    x="energy_kwh",
    y="accuracy",
    text="model",
    hover_data=["model"],
    labels={"energy_kwh": "Energy (kWh)", "accuracy": "Validation Accuracy"},
    title="Pareto Frontier of All Models"
)
fig.update_traces(textposition="top center")
fig.update_xaxes(range=[0, max_e])
fig.update_yaxes(range=[0, 1])

st.plotly_chart(fig, use_container_width=True)

# 4. Model selection widget
st.sidebar.header("Select Model for Deployment")
model_choice = st.sidebar.selectbox("Model", df["model"].tolist())
if st.sidebar.button("Confirm Deployment"):
    with open(SEL_FILE, "w") as f:
        f.write(model_choice)
    st.sidebar.success(f"Model '{model_choice}' marked for deployment")

