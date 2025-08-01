import os
import streamlit as st
import pandas as pd
import plotly.express as px
from codecarbon import EmissionsTracker
from autogluon.tabular import TabularPredictor

# ─── Setup ──────────────────────────────────────────────────────────────────────
os.makedirs("results", exist_ok=True)
st.set_page_config(page_title="GreenML Pro", layout="wide")

st.markdown("""
<style>
body { font-family: 'Segoe UI', sans-serif; color: #333; }
.stButton>button { background: #2E8B57; color: #fff; border-radius:5px; padding:0.5em 1em; }
.stSidebar .stSelectbox>div>div { background: #F8F8FF; border-radius:4px; }
.stTable thead th { background: #2E8B57; color: #fff; }
.stTable tbody tr:hover { background: #F0FFF0; }
</style>
""", unsafe_allow_html=True)

st.markdown("# 🌱 GreenML Pro: Energy-Aware AutoML Explorer")

# ─── Session State Init ─────────────────────────────────────────────────────────
if "trained" not in st.session_state:
    st.session_state.trained = False
if "df_results" not in st.session_state:
    st.session_state.df_results = None
if "predictor" not in st.session_state:
    st.session_state.predictor = None
if "target" not in st.session_state:
    st.session_state.target = None

# ─── Sidebar: Upload & Config ───────────────────────────────────────────────────
st.sidebar.header("📂 Upload & Configuration")
uploaded = st.sidebar.file_uploader("Upload a CSV", type="csv")
if not uploaded:
    st.sidebar.info("📄 Please upload a CSV to begin.")
    st.stop()

df = pd.read_csv(uploaded)
target = st.sidebar.selectbox("🎯 Select Target Column", df.columns)
st.session_state.target = target

# ─── Problem Type Detection ─────────────────────────────────────────────────────
n_unique = df[target].nunique()
if df[target].dtype == object or n_unique < 20:
    problem_type = "binary" if n_unique == 2 else "multiclass"
    metric_name, y_label, maximize = "accuracy", "Accuracy", True
else:
    problem_type = "regression"
    metric_name, y_label, maximize = "root_mean_squared_error", "RMSE", False

st.markdown(f"**Task Type**: `{problem_type}`   |   **Metric**: `{metric_name}`")

# ─── Data Preview ───────────────────────────────────────────────────────────────
with st.expander("🔍 Peek at your data"):
    st.dataframe(df.head())

# ─── Button: Trigger Training ───────────────────────────────────────────────────
if st.sidebar.button("▶️ Train & Evaluate Models"):
    data = df.dropna(subset=[target]).dropna(axis=1, how="all")
    if len(data) < 2:
        st.error("⚠️ Need at least 2 valid rows after cleaning.")
        st.stop()

    tracker = EmissionsTracker(project_name="GreenML_Train")
    tracker.start()

    with st.spinner("⚙️ Training models... please wait..."):
        predictor = TabularPredictor(label=target, problem_type=problem_type, eval_metric=metric_name)
        try:
            predictor.fit(train_data=data, tuning_data=data, verbosity=0)
        except ValueError:
            predictor.fit(train_data=data, verbosity=0)

    total_train_kwh = tracker.stop()
    st.success(f"✅ Training completed — Energy used: `{total_train_kwh:.6f} kWh`")

    sample = data.sample(n=min(100, len(data)), random_state=42).drop(columns=[target])
    leaderboard = predictor.leaderboard(silent=True)
    model_list = leaderboard["model"].tolist()

    inf_records = []
    for m in model_list:
        inf_tracker = EmissionsTracker(project_name=f"Infer_{m}")
        inf_tracker.start()
        predictor.predict(sample, model=m)
        energy_used = inf_tracker.stop()
        inf_records.append({"model": m, "inference_energy_kwh": energy_used})

    df_energy = pd.DataFrame(inf_records)
    df_results = leaderboard.rename(columns={"score_val": y_label})[["model", y_label]]
    df_results = df_results.merge(df_energy, on="model")

    best_val = df_results[y_label].max() if maximize else df_results[y_label].min()
    df_results["Pareto Optimal"] = df_results[y_label] == best_val

    # Store in session state
    st.session_state.trained = True
    st.session_state.df_results = df_results
    st.session_state.predictor = predictor

# ─── Results Display ────────────────────────────────────────────────────────────
if st.session_state.trained and st.session_state.df_results is not None:
    df_results = st.session_state.df_results

    st.markdown("### 📊 Model Performance & Energy Efficiency")
    st.dataframe(df_results.style.highlight_max(subset=[y_label], color="#d4f8d4"))

    st.markdown("### ⚖️ Accuracy vs. Inference Energy")
    fig = px.scatter(
        df_results,
        x="inference_energy_kwh", y=y_label,
        color="Pareto Optimal", symbol="Pareto Optimal",
        hover_name="model", opacity=0.6,
        labels={"inference_energy_kwh": "Inference Energy (kWh)", y_label: y_label}
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("""  
**Pareto Optimal?**  
A model is *Pareto-optimal* if you can’t improve its accuracy without also increasing its energy usage.
""")

    # ─── Deployment ──────────────────────────────────────────────────────────────
    st.sidebar.header("🚀 Deployment Settings")

    default_model = df_results.loc[df_results["Pareto Optimal"], "model"].iat[0]
    default_idx = df_results.index[df_results["model"] == default_model][0]
    chosen_model = st.sidebar.selectbox("Choose model to deploy", df_results["model"].tolist(), index=int(default_idx))

    envs = ["Local Docker", "AWS ECS", "Azure Apps", "GCP Cloud Run"]
    target_env = st.sidebar.selectbox("Deploy to", envs, index=1)
    st.sidebar.write("💡 Recommended: AWS ECS")

    if st.sidebar.button("💾 Save & Continue"):
        with open("results/selected_model.txt", "w") as f:
            f.write(chosen_model)
        with open("results/deploy_target.txt", "w") as f:
            f.write(target_env)
        st.sidebar.success("✅ Configuration saved for deployment.")
