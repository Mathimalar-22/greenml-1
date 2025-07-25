# src/optimize.py

import pandas as pd
import numpy as np
import os

METRICS_CSV = "results/metrics.csv"
PARETO_CSV  = "results/pareto.csv"

def pareto_front(df, score_col="accuracy", cost_col="energy_kwh"):
    """
    Compute Pareto front: maximize score, minimize cost.
    """
    data = df[[cost_col, score_col]].to_numpy()
    is_opt = np.ones(len(data), dtype=bool)
    for i, point in enumerate(data):
        if is_opt[i]:
            is_opt[is_opt] = ~np.all(data[is_opt] < point, axis=1)
            is_opt[i] = True
    return df[is_opt]

if __name__ == "__main__":
    if not os.path.exists(METRICS_CSV):
        raise FileNotFoundError(f"{METRICS_CSV} not found—run train.py first!")
    # 1) Load and dedupe: for each model keep highest accuracy, lowest energy
    df = pd.read_csv(METRICS_CSV)
    df["energy_kwh"] = df["energy_kwh"].abs()
    df = (
        df.sort_values(["accuracy", "energy_kwh"], ascending=[False, True])
          .groupby("model", as_index=False)
          .first()
    )
    # 2) Compute Pareto front
    pareto_df = pareto_front(df)
    os.makedirs("results", exist_ok=True)
    pareto_df.to_csv(PARETO_CSV, index=False)
    print(f"✅ Pareto frontier saved to {PARETO_CSV}")
    print(pareto_df)

