"""
app.py
======
Battery RUL Predictor — Streamlit Dashboard

A four-tab interactive dashboard built with Streamlit and Plotly:

    Tab 1 — Battery Explorer        : per-battery SoH vs predicted SoH
    Tab 2 — RUL Prediction          : manual feature sliders → all 4 models
    Tab 3 — Feature Importance      : mean |SHAP| bar chart
    Tab 4 — What-If Simulator       : partial sensor sweep with/without cycle counter

Usage
-----
    streamlit run app.py
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import mean_absolute_error, r2_score

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Battery RUL Predictor",
    page_icon="🔋",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

BASE_DIR    = Path(__file__).parent
DATA_DIR    = BASE_DIR / "data"
MODELS_DIR  = BASE_DIR / "models"

# ---------------------------------------------------------------------------
# Feature lists  (must match model.py exactly)
# ---------------------------------------------------------------------------

FEATURES = [
    "cycle_within_battery",
    "discharge_time_s",
    "decrement_3_6_3_4v_s",
    "max_voltage_dischar_v",
    "min_voltage_charg_v",
    "time_at_4_15v_s",
    "time_constant_current_s",
    "charging_time_s",
    "charge_efficiency_ratio",
    "voltage_spread",
    "cc_fraction",
    "discharge_time_rolling_mean_5",
]

FEATURES_NO_CYCLE = [f for f in FEATURES if f != "cycle_within_battery"]

# Human-readable labels for sliders
FEATURE_LABELS = {
    "cycle_within_battery":        "Cycle within battery",
    "discharge_time_s":            "Discharge time (s)",
    "decrement_3_6_3_4v_s":       "Decrement 3.6–3.4 V (s)",
    "max_voltage_dischar_v":       "Max discharge voltage (V)",
    "min_voltage_charg_v":         "Min charge voltage (V)",
    "time_at_4_15v_s":            "Time at 4.15 V (s)",
    "time_constant_current_s":     "Time constant current (s)",
    "charging_time_s":             "Charging time (s)",
    "charge_efficiency_ratio":     "Charge efficiency ratio",
    "voltage_spread":              "Voltage spread (V)",
    "cc_fraction":                 "CC fraction",
    "discharge_time_rolling_mean_5": "Discharge time rolling mean 5",
}

# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------


@st.cache_data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the three processed CSV files from the /data directory.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
        ``(df, results_df, shap_df)`` where *df* is the full processed
        battery dataset, *results_df* is the model evaluation table, and
        *shap_df* contains per-observation SHAP values for the full
        XGBoost model.
    """
    df          = pd.read_csv(DATA_DIR / "processed_battery_data.csv")
    results_df  = pd.read_csv(DATA_DIR / "model_results.csv")
    shap_df     = pd.read_csv(DATA_DIR / "shap_values.csv")
    return df, results_df, shap_df


@st.cache_resource
def load_models() -> dict:
    """Load all four trained models from the /models directory via joblib.

    Returns
    -------
    dict
        Keys: ``"linear_regression"``, ``"random_forest"``, ``"xgboost"``,
        ``"xgboost_no_cycle"``.  Values are the fitted model objects.

    Raises
    ------
    FileNotFoundError
        If any of the four model pickle files are missing.
    """
    model_files = {
        "linear_regression": "linear_regression.pkl",
        "random_forest":     "random_forest.pkl",
        "xgboost":           "xgboost.pkl",
        "xgboost_no_cycle":  "xgboost_no_cycle.pkl",
    }
    models = {}
    missing = []
    for key, filename in model_files.items():
        path = MODELS_DIR / filename
        if not path.exists():
            missing.append(str(path))
        else:
            models[key] = joblib.load(path)

    if missing:
        raise FileNotFoundError(
            "The following model files were not found:\n"
            + "\n".join(f"  • {p}" for p in missing)
            + "\n\nRun `python model.py` to train and save the models."
        )
    return models


# ---------------------------------------------------------------------------
# Load everything — show friendly error if files are missing
# ---------------------------------------------------------------------------

try:
    df, results_df, shap_df = load_data()
except FileNotFoundError as exc:
    st.error(f"**Data files missing.**\n\n{exc}")
    st.stop()

try:
    models = load_models()
except FileNotFoundError as exc:
    st.error(f"**Model files missing.**\n\n{exc}")
    st.stop()

# ---------------------------------------------------------------------------
# Global derived constants (computed from df at runtime — never hardcoded)
# ---------------------------------------------------------------------------

BATTERY_IDS     = sorted(df["battery_id"].unique().tolist())
FEATURE_STATS   = df[FEATURES].agg(["min", "max", "median"])   # shape (3, 12)

# ---------------------------------------------------------------------------
# Shared Plotly theme helpers
# ---------------------------------------------------------------------------

COLOUR_ACTUAL    = "#4FC3F7"   # sky blue
COLOUR_PRED      = "#FF7043"   # deep orange
COLOUR_BAR       = "#7E57C2"   # purple
COLOUR_BAR2      = "#26A69A"   # teal
PLOTLY_TEMPLATE  = "plotly_dark"

def _base_layout(**kwargs) -> dict:
    """Return a common Plotly layout dict merged with any extra kwargs."""
    base = dict(
        template=PLOTLY_TEMPLATE,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=13),
        margin=dict(l=20, r=20, t=50, b=40),
    )
    base.update(kwargs)
    return base


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
        html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
        .metric-label { font-size: 0.78rem; color: #9E9E9E; text-transform: uppercase; letter-spacing: .06em; }
        .metric-value { font-size: 2rem; font-weight: 700; color: #E0E0E0; }
        .tab-note    { background: #1E293B; border-left: 3px solid #4FC3F7;
                       padding: 10px 16px; border-radius: 4px; margin-top: 8px;
                       font-size: 0.88rem; color: #CBD5E1; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown("# 🔋 Battery RUL Predictor")
st.markdown(
    "Explore degradation trajectories, predict Remaining Useful Life, "
    "and interrogate model behaviour across 14 Li-ion batteries."
)
st.divider()

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Battery Explorer",
    "🎯 RUL Prediction",
    "🔍 Feature Importance",
    "🧪 What-If Simulator",
])


# ============================================================
# TAB 1 — Battery Explorer
# ============================================================

with tab1:
    st.subheader("Battery Degradation Explorer")

    col_ctrl, col_chart = st.columns([1, 3])

    with col_ctrl:
        selected_battery = st.selectbox(
            "Select battery",
            options=BATTERY_IDS,
            format_func=lambda x: f"Battery {x}",
        )

    bat_df = df[df["battery_id"] == selected_battery].copy().reset_index(drop=True)

    # XGBoost predictions for every cycle in the selected battery
    xgb_rul_pred = models["xgboost"].predict(bat_df[FEATURES])

    # Normalise both actual and predicted RUL to [0, 1] → proxy SoH
    actual_max = bat_df["rul"].max()
    pred_max   = xgb_rul_pred.max()

    bat_df["actual_soh"]    = bat_df["rul"]  / actual_max if actual_max > 0 else 0
    bat_df["predicted_soh"] = xgb_rul_pred   / pred_max   if pred_max   > 0 else 0

    # Metrics
    r2  = r2_score(bat_df["actual_soh"], bat_df["predicted_soh"])
    mae = mean_absolute_error(bat_df["rul"], xgb_rul_pred)
    total_cycles = int(bat_df["cycle_within_battery"].max()) + 1

    # Chart
    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(
        x=bat_df["cycle_within_battery"],
        y=bat_df["actual_soh"],
        name="Actual SoH",
        mode="lines",
        line=dict(color=COLOUR_ACTUAL, width=2),
    ))
    fig1.add_trace(go.Scatter(
        x=bat_df["cycle_within_battery"],
        y=bat_df["predicted_soh"],
        name="XGBoost predicted SoH",
        mode="lines",
        line=dict(color=COLOUR_PRED, width=2, dash="dash"),
    ))
    fig1.update_layout(
        **_base_layout(
            title=f"Battery {selected_battery} — State of Health over Cycles",
            xaxis_title="Cycle within battery",
            yaxis_title="Normalised SoH  (RUL / max RUL)",
            yaxis=dict(range=[-0.05, 1.05]),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
    )

    with col_chart:
        st.plotly_chart(fig1, use_container_width=True)

    m1, m2, m3 = st.columns(3)
    m1.metric("R²  (SoH)",          f"{r2:.4f}")
    m2.metric("MAE  (RUL cycles)",   f"{mae:.1f}")
    m3.metric("Total cycle life",    f"{total_cycles:,}")


# ============================================================
# TAB 2 — RUL Prediction
# ============================================================

with tab2:
    st.subheader("Predict RUL from current cycle state")

    col_sliders, col_output = st.columns([2, 3])

    with col_sliders:
        st.markdown("#### Feature inputs")
        user_input = {}
        for feat in FEATURES:
            f_min    = float(FEATURE_STATS.loc["min",    feat])
            f_max    = float(FEATURE_STATS.loc["max",    feat])
            f_median = float(FEATURE_STATS.loc["median", feat])
            f_min    = round(f_min,    2)
            f_max    = round(f_max,    2)
            f_median = round(f_median, 2)
            # Ensure default sits within [min, max] after rounding
            f_default = max(f_min, min(f_max, f_median))
            user_input[feat] = st.slider(
                label=FEATURE_LABELS.get(feat, feat),
                min_value=f_min,
                max_value=f_max,
                value=f_default,
                step=round((f_max - f_min) / 200, 2) or 0.01,
                key=f"tab2_{feat}",
            )

    with col_output:
        st.markdown("#### Model predictions")

        input_row_all     = pd.DataFrame([{f: user_input[f] for f in FEATURES}])
        input_row_no_cyc  = pd.DataFrame([{f: user_input[f] for f in FEATURES_NO_CYCLE}])

        model_labels = [
            "Linear Regression",
            "Random Forest",
            "XGBoost",
            "XGBoost (no cycle counter)",
        ]
        preds = [
            float(models["linear_regression"].predict(input_row_all[["cycle_within_battery"]])[0]),
            float(models["random_forest"].predict(input_row_all)[0]),
            float(models["xgboost"].predict(input_row_all)[0]),
            float(models["xgboost_no_cycle"].predict(input_row_no_cyc)[0]),
        ]
        colours = [COLOUR_BAR, COLOUR_BAR, COLOUR_PRED, COLOUR_BAR2]

        fig2 = go.Figure(go.Bar(
            x=preds,
            y=model_labels,
            orientation="h",
            marker_color=colours,
            text=[f"{p:.0f} cycles" for p in preds],
            textposition="outside",
        ))
        fig2.update_layout(
            **_base_layout(
                title="Predicted RUL — all models",
                xaxis_title="Predicted RUL (cycles)",
                yaxis=dict(autorange="reversed"),
                height=320,
            )
        )
        st.plotly_chart(fig2, use_container_width=True)

        st.markdown("#### Model evaluation on test set (batteries 12 & 13)")
        display_results = results_df.copy()
        display_results.columns = ["Model", "R²", "MAE (cycles)", "RMSE"]
        display_results["R²"]           = display_results["R²"].map("{:.4f}".format)
        display_results["MAE (cycles)"] = display_results["MAE (cycles)"].map("{:.2f}".format)
        display_results["RMSE"]         = display_results["RMSE"].map("{:.2f}".format)
        st.dataframe(display_results, use_container_width=True, hide_index=True)


# ============================================================
# TAB 3 — Feature Importance
# ============================================================

with tab3:
    st.subheader("SHAP Feature Importance — XGBoost (full model)")

    # Compute mean |SHAP| per feature, excluding the battery_id column
    shap_feature_cols = [c for c in shap_df.columns if c != "battery_id"]
    mean_abs_shap = shap_df[shap_feature_cols].abs().mean().sort_values(ascending=True)

    fig3 = go.Figure(go.Bar(
        x=mean_abs_shap.values,
        y=mean_abs_shap.index,
        orientation="h",
        marker=dict(
            color=mean_abs_shap.values,
            colorscale="Plasma",
            showscale=True,
            colorbar=dict(title="Mean |SHAP|"),
        ),
        text=[f"{v:.2f}" for v in mean_abs_shap.values],
        textposition="outside",
    ))
    fig3.update_layout(
        **_base_layout(
            title="Mean Absolute SHAP Value per Feature (test set)",
            xaxis_title="Mean |SHAP value|",
            height=500,
            xaxis=dict(range=[0, mean_abs_shap.max() * 1.20]),
        )
    )
    st.plotly_chart(fig3, use_container_width=True)

    st.markdown(
        '<div class="tab-note">'
        "📌 <strong>cycle_within_battery</strong> dominates at <strong>272 mean |SHAP|</strong> — "
        "all other features contribute under 2. "
        "When removed, XGBoost R² drops from <strong>0.999 → 0.945</strong> "
        "and MAE increases <strong>10×</strong> (6.8 → 56.7 cycles). "
        "The sensor features carry real electrochemical signal, but cannot anchor "
        "predictions in absolute cycle-space without the counter."
        "</div>",
        unsafe_allow_html=True,
    )


# ============================================================
# TAB 4 — What-If Simulator
# ============================================================

with tab4:
    st.subheader("How do sensor readings affect RUL prediction?")
    st.markdown(
        "Adjust four key sensor features and a fixed cycle position.  "
        "All other features are held at their dataset-wide median.  "
        "Compare the prediction *with* and *without* the cycle counter to "
        "isolate the electrochemical signal."
    )

    col_t4_ctrl, col_t4_out = st.columns([2, 3])

    with col_t4_ctrl:
        st.markdown("#### Cycle position")
        cycle_val = st.slider(
            "cycle_within_battery",
            min_value=0,
            max_value=1076,
            value=538,
            step=1,
            key="tab4_cycle",
        )

        st.markdown("#### Key sensor features")
        KEY_FEATURES = [
            "discharge_time_s",
            "charge_efficiency_ratio",
            "voltage_spread",
            "max_voltage_dischar_v",
        ]
        key_vals = {}
        for feat in KEY_FEATURES:
            f_min    = round(float(FEATURE_STATS.loc["min",    feat]), 2)
            f_max    = round(float(FEATURE_STATS.loc["max",    feat]), 2)
            f_median = round(float(FEATURE_STATS.loc["median", feat]), 2)
            f_default = max(f_min, min(f_max, f_median))
            key_vals[feat] = st.slider(
                label=FEATURE_LABELS.get(feat, feat),
                min_value=f_min,
                max_value=f_max,
                value=f_default,
                step=round((f_max - f_min) / 200, 2) or 0.01,
                key=f"tab4_{feat}",
            )

    # Build input rows: start from all-median, then overwrite active inputs
    median_vals = {f: round(float(FEATURE_STATS.loc["median", f]), 2) for f in FEATURES}
    median_vals["cycle_within_battery"] = float(cycle_val)
    for feat, val in key_vals.items():
        median_vals[feat] = val

    input_full    = pd.DataFrame([{f: median_vals[f] for f in FEATURES}])
    input_no_cyc  = pd.DataFrame([{f: median_vals[f] for f in FEATURES_NO_CYCLE}])

    pred_full    = float(models["xgboost"].predict(input_full)[0])
    pred_no_cyc  = float(models["xgboost_no_cycle"].predict(input_no_cyc)[0])

    with col_t4_out:
        st.markdown("#### Predicted RUL")
        out1, out2 = st.columns(2)

        out1.metric(
            label="XGBoost  (with cycle counter)",
            value=f"{pred_full:.0f} cycles",
            help="Uses all 12 features including cycle position. "
                 "Anchors the prediction in the battery's life timeline.",
        )
        out2.metric(
            label="XGBoost  (sensor only — no cycle counter)",
            value=f"{pred_no_cyc:.0f} cycles",
            help="Uses the 11 electrochemical sensor features only. "
                 "Reflects what the degradation signal alone predicts, "
                 "without knowing the current cycle number.",
        )

        delta = pred_full - pred_no_cyc
        delta_pct = (delta / pred_full * 100) if pred_full > 0 else 0
        st.markdown(
            f'<div class="tab-note">'
            f"The cycle counter contributes <strong>{delta:+.0f} cycles</strong> "
            f"({delta_pct:+.1f}%) to the prediction at cycle <strong>{cycle_val}</strong>. "
            f"A large gap here means the model is relying heavily on positional information "
            f"rather than the sensor readings alone."
            f"</div>",
            unsafe_allow_html=True,
        )

        st.markdown("#### Active feature values")
        feat_display = pd.DataFrame({
            "Feature": [FEATURE_LABELS.get(f, f) for f in FEATURES],
            "Value":   [median_vals[f] for f in FEATURES],
            "Source":  [
                "slider" if (f == "cycle_within_battery" or f in KEY_FEATURES)
                else "median"
                for f in FEATURES
            ],
        })
        st.dataframe(feat_display, use_container_width=True, hide_index=True)
