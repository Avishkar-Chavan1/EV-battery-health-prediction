"""
predict.py
-----------
Loads the trained model and predicts battery health status for a
single sample or a CSV of new readings.

Examples:
    python src/predict.py --sample
    python src/predict.py --csv path/to/new_readings.csv
"""

import argparse
import os

import joblib
import pandas as pd

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "rf_battery_health_model.pkl")

FEATURES = [
    "cycle_number",
    "ambient_temp_c",
    "depth_of_discharge_pct",
    "charge_rate_c",
    "avg_voltage_v",
    "avg_current_a",
    "charge_time_min",
    "discharge_time_min",
    "capacity_fade_pct",
    "internal_resistance_mohm",
]

SAMPLE = {
    "cycle_number": 820,
    "ambient_temp_c": 34.5,
    "depth_of_discharge_pct": 85,
    "charge_rate_c": 1.6,
    "avg_voltage_v": 3.65,
    "avg_current_a": 55,
    "charge_time_min": 70,
    "discharge_time_min": 48,
    "capacity_fade_pct": 18.2,
    "internal_resistance_mohm": 45.3,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, help="Path to a CSV of new readings")
    parser.add_argument("--sample", action="store_true", help="Predict on one built-in example reading")
    args = parser.parse_args()

    model = joblib.load(MODEL_PATH)

    if args.csv:
        df = pd.read_csv(args.csv)
        preds = model.predict(df[FEATURES])
        df["predicted_health_status"] = preds
        print(df)
    else:
        df = pd.DataFrame([SAMPLE])
        pred = model.predict(df[FEATURES])[0]
        proba = model.predict_proba(df[FEATURES])[0]
        print(f"Predicted health status: {pred}")
        print("Class probabilities:")
        for cls, p in zip(model.classes_, proba):
            print(f"  {cls}: {p:.3f}")


if __name__ == "__main__":
    main()
