# src/train.py

import os
import csv
import shutil
import pandas as pd
from autogluon.tabular import TabularPredictor
from codecarbon import EmissionsTracker

# Paths (run this script from the project root)
TRAIN_SPLIT   = "data/processed/train.pkl"
VAL_SPLIT     = "data/processed/val.pkl"
METRICS_CSV   = "results/metrics.csv"
MODELS_DIR    = "models"

# Ensure output folders exist
os.makedirs("results", exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

if __name__ == "__main__":
    # 1. Load train/val splits
    X_train, y_train = pd.read_pickle(TRAIN_SPLIT)
    X_val,   y_val   = pd.read_pickle(VAL_SPLIT)

    # 2. Start energy tracking
    tracker = EmissionsTracker(project_name="GreenML-Training")
    tracker.start()

    # 3. Fit AutoGluon
    print("⏳ Training AutoGluon (5 min limit)…")
    predictor = TabularPredictor(label=y_train.name).fit(
        train_data=pd.concat([X_train, y_train], axis=1),
        time_limit=300,
        verbosity=2
    )

    # 4. Stop tracker & evaluate
    energy = tracker.stop()  # in kWh
    lb     = predictor.leaderboard(silent=True)

    # 5. Log every model's accuracy + the same energy
    header = not os.path.isfile(METRICS_CSV)
    with open(METRICS_CSV, "a", newline="") as f:
        writer = csv.writer(f)
        if header:
            writer.writerow(["model", "accuracy", "energy_kwh"])
        for _, row in lb.iterrows():
            model_name = row["model"]
            acc        = row.get("score_val", row.get("accuracy", None))
            writer.writerow([model_name, acc, energy])
    print(f"✅ Logged {len(lb)} models to {METRICS_CSV}")

    # 6. Move the fitted predictor into models/ and record relative path
    src_folder = predictor.path  # e.g., AutogluonModels/ag-...
    best_model = lb.iloc[0]["model"]
    dst_folder = os.path.join(MODELS_DIR, f"autogluon_predictor_{best_model}")
    if os.path.exists(dst_folder):
        shutil.rmtree(dst_folder)
    shutil.move(src_folder, dst_folder)

    # 7. Record the relative predictor path for loading in the API
    with open("results/predictor_path.txt", "w") as f:
        f.write(dst_folder)
    print(f"✅ Predictor moved to {dst_folder} and path recorded in results/predictor_path.txt")

