# src/api.py

from flask import Flask, request, jsonify
import pandas as pd
import os
from codecarbon import EmissionsTracker
from autogluon.tabular import TabularPredictor

APP = Flask(__name__)
PREDICTOR_PATH_FILE = "results/predictor_path.txt"

def load_predictor():
    if not os.path.exists(PREDICTOR_PATH_FILE):
        raise RuntimeError("Missing results/predictor_path.txt — run src/train.py first")
    rel_folder = open(PREDICTOR_PATH_FILE).read().strip()
    folder = os.path.join(os.getcwd(), rel_folder)
    if not os.path.isdir(folder):
        raise RuntimeError(f"Predictor folder not found: {folder}")
    return TabularPredictor.load(folder)

PREDICTOR = load_predictor()

@APP.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    if not data or "features" not in data:
        return jsonify({"error": "Missing 'features' in JSON"}), 400

    # Build a one‐row DataFrame
    df = pd.DataFrame([data["features"]])

    # Track inference energy
    tracker = EmissionsTracker(project_name="GreenML-Inference")
    tracker.start()

    # Run prediction
    preds = PREDICTOR.predict(df)
    energy = tracker.stop()

    # Convert to native Python types
    prediction = int(preds.iloc[0])
    energy_kwh = float(energy)

    return jsonify({
        "prediction": prediction,
        "energy_kwh": energy_kwh
    })

if __name__ == "__main__":
    # Production‐style run: no debugger, no auto‐reload
    APP.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)

