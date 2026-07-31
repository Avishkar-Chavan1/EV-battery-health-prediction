# EV Battery Health Prediction

A Random Forest classification pipeline that predicts electric-vehicle battery
health status (**Healthy / Moderate / Critical**) from operational telemetry
and degradation features such as cycle count, ambient temperature,
depth of discharge, capacity fade, and internal resistance.

Built as an ML pipeline for the Tata Technologies InnoVent-27 hackathon.

## Overview

Li-ion battery packs degrade with use: capacity fades and internal resistance
rises as a function of cycle count, temperature exposure, depth of discharge,
and charge rate. This project simulates that degradation process, engineers
the resulting operational features, and trains a classifier to flag battery
health status from a snapshot of readings — useful for fleet monitoring and
predictive maintenance.

## Dataset

`data/generate_data.py` generates a synthetic dataset of **6,000 battery
readings**. Real fleet telemetry is proprietary to OEMs/pack manufacturers,
so this script builds a physically-plausible synthetic dataset instead:
capacity fade and internal resistance are modeled as functions of cycle
count, ambient temperature, depth of discharge, and charge rate (consistent
with published Li-ion aging trends), with Gaussian noise layered on every
column to mimic sensor noise. State of Health (SoH) is derived from fade and
resistance, and binned into three classes:

| SoH range | Label |
|---|---|
| ≥ 85% | Healthy |
| 70–85% | Moderate |
| < 70% | Critical |

**Features used for prediction:**
`cycle_number`, `ambient_temp_c`, `depth_of_discharge_pct`, `charge_rate_c`,
`avg_voltage_v`, `avg_current_a`, `charge_time_min`, `discharge_time_min`,
`capacity_fade_pct`, `internal_resistance_mohm`

## Approach

1. **`data/generate_data.py`** — generates the synthetic operational +
   degradation dataset (`ev_battery_data.csv`)
2. **`src/train_model.py`** — trains a `RandomForestClassifier`
   (300 trees, max depth 12), evaluates on a held-out 20% test split, and
   saves the model, confusion matrix, and feature-importance plot
3. **`src/predict.py`** — loads the saved model and predicts health status
   for a single reading or a CSV of new readings

## Results

- **Test accuracy: 90.5%**
- Macro F1-score: 0.91

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Critical | 0.91 | 0.90 | 0.90 |
| Healthy | 0.94 | 0.92 | 0.93 |
| Moderate | 0.87 | 0.89 | 0.88 |

Full report: [`outputs/classification_report.txt`](outputs/classification_report.txt)

**Confusion matrix**

![Confusion Matrix](outputs/confusion_matrix.png)

**Feature importance** — capacity fade and internal resistance dominate, as
expected from the underlying degradation model:

![Feature Importance](outputs/feature_importance.png)

## Setup & usage

```bash
pip install -r requirements.txt

# 1. Generate the dataset
python data/generate_data.py

# 2. Train the model
python src/train_model.py

# 3. Predict on a sample reading
python src/predict.py --sample

# ...or on your own CSV of readings
python src/predict.py --csv path/to/new_readings.csv
```

## Project structure

```
ev-battery-health/
├── data/
│   ├── generate_data.py
│   └── ev_battery_data.csv
├── src/
│   ├── train_model.py
│   └── predict.py
├── models/
│   └── rf_battery_health_model.pkl
├── outputs/
│   ├── classification_report.txt
│   ├── confusion_matrix.png
│   └── feature_importance.png
├── requirements.txt
└── README.md
```

## Tech stack

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, joblib

## Notes

The dataset here is synthetic (see [Dataset](#dataset) above) since the
original hackathon data isn't publicly shareable. The pipeline — feature
set, model choice, and evaluation approach — mirrors the original
submission; swap in real telemetry via the same `FEATURES` list in
`src/train_model.py` and `src/predict.py` to reuse it directly.
