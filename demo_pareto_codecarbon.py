# demo_pareto_codecarbon.py  (updated)

import pandas as pd
import numpy as np
import plotly.express as px
from codecarbon import EmissionsTracker
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_iris

def unique_pareto(df, cost="energy_kwh", score="accuracy"):
    # For each model, keep the row with max accuracy and, among ties, min energy
    best = df.sort_values([score, cost], ascending=[False, True]) \
             .groupby("model", as_index=False).first()
    # Then compute standard Pareto front on those
    data = best[[cost, score]].to_numpy()
    is_opt = np.ones(len(data), dtype=bool)
    for i, p in enumerate(data):
        if is_opt[i]:
            is_opt[is_opt] = ~np.all(data[is_opt] < p, axis=1)
            is_opt[i] = True
    return best[is_opt]

def main():
    # 1) Load & clean metrics
    m = pd.read_csv("results/metrics.csv")
    m["energy_kwh"] = m["energy_kwh"].abs()
    print("All runs:")
    print(m.to_string(index=False))

    # 2) Unique Pareto
    pareto_df = unique_pareto(m)
    print("\nPareto-optimal (one per model):")
    print(pareto_df.to_string(index=False))

    # 3) Plot
    fig = px.scatter(
        pareto_df, x="energy_kwh", y="accuracy", text="model",
        labels={"energy_kwh":"Energy (kWh)","accuracy":"Accuracy"},
        title="GreenML Unique Pareto Frontier"
    )
    fig.update_traces(textposition="top center")
    fig.update_xaxes(range=[0, pareto_df["energy_kwh"].max()*1.1])
    fig.update_yaxes(range=[0,1])
    # This will print a link—copy it into your browser
    fig.show()

    # 4) Demo CodeCarbon
    print("\n=== CodeCarbon Demo ===")
    tracker = EmissionsTracker(project_name="Demo-Training"); tracker.start()
    X,y = load_iris(return_X_y=True)
    LogisticRegression(max_iter=200).fit(X,y)
    print(f"Training energy: {tracker.stop():.6f} kWh")

    tracker = EmissionsTracker(project_name="Demo-Inference"); tracker.start()
    _ = LogisticRegression().fit(X,y).predict(X)
    print(f"Inference energy: {tracker.stop():.6f} kWh")

if __name__=="__main__":
    main()

