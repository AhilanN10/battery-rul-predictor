# Li-Ion Battery RUL Predictor

Machine learning pipeline that predicts Remaining Useful Life (RUL) of Li-ion batteries from electrochemical cycle features, trained on 14 batteries (~15,000 cycles) from the NASA Battery Dataset.

---

## Overview

This project builds an end-to-end pipeline for predicting how many charge-discharge cycles a Li-ion battery has remaining before it reaches end of life. Accurate RUL estimation matters for consumer electronics, electric vehicles, and grid-scale energy storage, where premature replacement is costly and unexpected failure is a safety risk. The pipeline covers data loading, battery boundary detection, feature engineering, cross-battery model training and evaluation, and SHAP-based interpretability. Results are surfaced through an interactive four-tab Streamlit dashboard that allows exploration of individual battery trajectories, live RUL prediction from slider inputs, feature importance visualization, and a what-if simulator for isolating electrochemical signal from positional information.

---

## Dataset

The input is a pre-engineered cycle-level feature table derived from the [NASA Battery Prognostics dataset](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/). The dataset contains 14 batteries with approximately 1,076 discharge cycles each, totaling 15,064 rows. Individual batteries are not labeled in the raw file and are detected programmatically by identifying rows where RUL increases relative to the previous row, which signals the start of a new battery's data.

**Features:** discharge time, voltage decrement timing (3.6-3.4 V window), max discharge voltage, min charge voltage, time at 4.15 V, time at constant current, charging time, and four derived ratios (charge efficiency, voltage spread, CC fraction, 5-cycle rolling discharge mean).

**Target:** RUL, defined as the number of cycles remaining until State of Health drops below 0.80, where SoH is computed as `rul / max(rul)` per battery.

---

## Methodology

Raw data is loaded from `Battery_RUL.csv`, column names are normalized to snake_case, and rows with null or negative RUL are dropped. Battery boundaries are detected by finding rows where RUL resets upward. Four derived features are then added: `charge_efficiency_ratio` (discharge time / charging time), `voltage_spread` (max discharge voltage - min charge voltage), `cc_fraction` (constant-current time / charging time), and `discharge_time_rolling_mean_5` (5-cycle rolling mean of discharge time, computed per battery). The dataset is split by battery identity rather than randomly: batteries 0-11 form the training set (12,941 rows) and batteries 12-13 form a completely held-out test set (2,123 rows), ensuring the evaluation measures cross-battery generalization rather than interpolation within a known battery's lifecycle.

Three columns present in the processed dataset were explicitly excluded from the model feature set: `rul` (the target variable itself), `rul_pct` (RUL normalized per battery, mathematically identical to the target), and `soh` (State of Health, derived as `rul / max(rul)` per battery and therefore a direct linear transform of the target). Including any of these as features would give the model access to the answer during training, inflating all reported metrics. Only raw cycle measurements and engineered ratios derived from voltage and charging data were used as inputs.

Three models are trained and compared: a Linear Regression baseline using only `cycle_within_battery` as a single feature, a Random Forest Regressor (200 trees, max depth 10), and an XGBoost Regressor (300 estimators, learning rate 0.05, max depth 6). A fourth ablation model, XGBoost trained without `cycle_within_battery`, isolates the predictive signal carried by the electrochemical sensor features alone.

---

## Results

Evaluated on the held-out test batteries (12 and 13):

| Model | R² | MAE (cycles) | RMSE |
|---|---|---|---|
| Linear Regression (cycle counter only) | 0.9992 | 6.30 | 9.25 |
| Random Forest | 0.9991 | 6.50 | 9.43 |
| XGBoost | 0.9991 | 6.81 | 9.73 |
| XGBoost (no cycle counter) | 0.9447 | 56.68 | 75.82 |

The near-perfect R² of the linear baseline (0.9992 using only `cycle_within_battery`) confirms that RUL in this dataset is structurally dominated by cycle position: knowing where a battery is in its life explains nearly all variance in remaining life. Random Forest and XGBoost match but do not improve on this baseline when the cycle counter is included, because the counter already encodes the signal those models are trying to learn. The no-cycle-counter ablation is the more informative experiment: sensor features alone achieve R² = 0.945 with a MAE of 56.68 cycles, a 10x increase over the full model's 6.30. This quantifies what voltage behavior, discharge duration, and charging phase timing reveal about degradation state independently of knowing the current cycle number, which is the practically relevant question for real-time health monitoring without access to full cycle history.

---

## Evaluation Robustness

Leave-one-battery-out (LOBO) cross-validation was run across all 14 batteries to verify that the fixed test split result was not an artifact of which two batteries were held out.

| Fold (Test Battery) | R² | MAE (cycles) | RMSE |
|---|---|---|---|
| Battery 0 | 0.9997 | 4.43 | 5.16 |
| Battery 1 | 0.9998 | 3.56 | 5.01 |
| Battery 2 | 0.9995 | 5.72 | 7.32 |
| Battery 3 | 0.9999 | 2.71 | 3.43 |
| Battery 4 | 0.9949 | 20.94 | 23.46 |
| Battery 5 | 0.9994 | 6.34 | 7.54 |
| Battery 6 | 0.9997 | 3.73 | 5.13 |
| Battery 7 | 0.9992 | 7.25 | 8.81 |
| Battery 8 | 0.9996 | 4.18 | 6.04 |
| Battery 9 | 0.9999 | 2.75 | 3.41 |
| Battery 10 | 0.9999 | 2.47 | 3.14 |
| Battery 11 | 0.9994 | 5.70 | 7.88 |
| Battery 12 | 0.9996 | 5.09 | 6.32 |
| Battery 13 | 0.9986 | 7.73 | 11.88 |
| **Mean** | **0.9992** | **5.90** | **7.47** |
| **Std** | **0.0012** | **4.47** | **4.99** |

13 of 14 folds achieve MAE under 8 cycles, and the mean LOBO MAE of 5.90 cycles is marginally better than the fixed test split result of 6.30, confirming that batteries 12 and 13 were not unusually easy to predict. Battery 4 is the outlier at MAE = 20.94, likely reflecting a degradation profile that differs structurally from the other 13 batteries; its R² of 0.9949 confirms the directional prediction remains correct even as the absolute cycle error increases.

---

## SHAP Feature Importance

For the full XGBoost model, `cycle_within_battery` dominates with a mean absolute SHAP value of 272, while the next most important features (`discharge_time_s`, `charge_efficiency_ratio`, `max_voltage_dischar_v`) each contribute a mean |SHAP| below 2. The feature importance chart ranked by mean |SHAP| is visible in the Feature Importance tab of the live dashboard.

---

## Dashboard

The Streamlit dashboard has four tabs:

- **Battery Explorer:** Select any of the 14 batteries and view actual vs. XGBoost-predicted State of Health across its full cycle life, with per-battery R², MAE, and total cycle count.
- **RUL Prediction:** Adjust all 12 features via sliders (min, max, and default derived at runtime from the dataset) and see predicted RUL from all four models simultaneously on a horizontal bar chart.
- **Feature Importance:** Mean absolute SHAP value per feature, computed from the test-set SHAP matrix, displayed as a sorted horizontal bar chart with a Plasma colorscale.
- **What-If Simulator:** Fix cycle position and adjust four key sensor features while holding all others at their dataset median. Displays both full-model and sensor-only XGBoost predictions side by side, with a dynamic note quantifying the contribution of the cycle counter at the selected position.

Live demo: [placeholder URL]

---

## Tech Stack

Python, pandas, NumPy, scikit-learn, XGBoost, SHAP, Streamlit, Plotly, joblib

---

## Run Locally

```bash
git clone <repo>
cd battery-rul-predictor
pip install -r requirements.txt
streamlit run app.py
```

> **Note:** The dashboard requires pre-generated data and model files. If `data/processed_battery_data.csv`, `data/shap_values.csv`, or the `/models` directory are missing, run `python model.py` first, which will call the data pipeline internally and train all four models.

---

## Project Structure

```
.
├── data/
│   ├── Battery_RUL.csv                # Raw input (not tracked in git)
│   ├── processed_battery_data.csv     # Cleaned and engineered features
│   ├── shap_values.csv                # Per-observation SHAP values (XGBoost)
│   └── model_results.csv              # Evaluation metrics for all four models
├── models/
│   ├── linear_regression.pkl
│   ├── random_forest.pkl
│   ├── xgboost.pkl
│   └── xgboost_no_cycle.pkl
├── data_loader.py                     # Data pipeline: load, detect, engineer, save
├── model.py                           # Training, evaluation, SHAP, persistence
├── app.py                             # Streamlit dashboard
└── requirements.txt
```
