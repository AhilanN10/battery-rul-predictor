"""
model.py
========
Battery RUL Predictor — Model Training & Evaluation

Trains four models to predict Remaining Useful Life (RUL) from
cycle-level battery features:

    1. Linear Regression        — single-feature naive baseline
       (cycle_within_battery only)
    2. Random Forest            — all engineered features
    3. XGBoost                  — all engineered features
    4. XGBoost (no cycle cnt.)  — sensor/electrochemistry features only
       (cycle_within_battery excluded)

Evaluation uses cross-battery generalisation: batteries 12 and 13 are
held out entirely as the test set so the models are assessed on unseen
batteries rather than unseen cycles from the same battery.

SHAP values are computed for the XGBoost model to identify the top 5
most influential features.

Outputs
-------
    models/linear_regression.pkl
    models/random_forest.pkl
    models/xgboost.pkl
    models/xgboost_no_cycle.pkl
    data/model_results.csv

Usage
-----
    python model.py
"""

import os
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

# Suppress noisy warnings for clean console output
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
os.environ["PYTHONWARNINGS"] = "ignore"

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"

# ---------------------------------------------------------------------------
# Feature / target configuration
# ---------------------------------------------------------------------------

TARGET = "rul"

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

# Batteries used as the held-out test set
TEST_BATTERIES = [12, 13]

BASELINE_FEATURE = ["cycle_within_battery"]

# Electrochemistry-only feature set: identical to FEATURES minus cycle counter
FEATURES_NO_CYCLE = [f for f in FEATURES if f != "cycle_within_battery"]


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute R², MAE, and RMSE for a set of predictions.

    Parameters
    ----------
    y_true : np.ndarray
        Ground-truth target values.
    y_pred : np.ndarray
        Model predictions.

    Returns
    -------
    dict
        Dictionary with keys ``r2``, ``mae``, and ``rmse``.
    """
    return {
        "r2":   r2_score(y_true, y_pred),
        "mae":  mean_absolute_error(y_true, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
    }


def _print_results_table(results: list[dict]) -> None:
    """Pretty-print a comparison table of model evaluation metrics.

    Parameters
    ----------
    results : list[dict]
        Each entry must have keys: ``model_name``, ``r2``, ``mae``, ``rmse``.
    """
    divider = "=" * 62
    header  = f"{'Model':<24} {'R²':>8} {'MAE (cycles)':>14} {'RMSE':>10}"
    sep     = "-" * 62

    print(f"\n{divider}")
    print("  MODEL EVALUATION — Cross-Battery Test Set (B12 & B13)")
    print(divider)
    print(header)
    print(sep)
    for r in results:
        print(
            f"  {r['model_name']:<22} {r['r2']:>8.4f} "
            f"{r['mae']:>14.2f} {r['rmse']:>10.2f}"
        )
    print(divider)
    print(
        "  Note: XGBoost (no cycle counter) represents the electrochemistry-only\n"
        "  signal -- what the sensor features predict about RUL without knowing\n"
        "  current cycle position."
    )
    print(divider + "\n")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_data() -> pd.DataFrame:
    """Load the processed battery DataFrame via the data pipeline.

    Imports and calls :func:`data_loader.run_pipeline` so that the full
    cleaning, battery-detection, SoH, and feature-engineering steps are
    applied before training.

    Returns
    -------
    pd.DataFrame
        Fully processed DataFrame ready for model training.
    """
    # Import here so model.py is usable independently of import order
    sys.path.insert(0, str(BASE_DIR))
    from data_loader import run_pipeline  # noqa: PLC0415

    print("Running data pipeline …\n")
    df = run_pipeline(data_dir=DATA_DIR)
    return df


# ---------------------------------------------------------------------------
# Train / test split
# ---------------------------------------------------------------------------


def split_by_battery(
    df: pd.DataFrame,
    test_batteries: list[int] = TEST_BATTERIES,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the DataFrame into train and test sets by battery ID.

    The test set contains only rows belonging to the batteries listed in
    *test_batteries*.  All remaining batteries form the training set.
    This evaluates genuine cross-battery generalisation: no cycle from a
    test battery is ever seen during training.

    Parameters
    ----------
    df : pd.DataFrame
        Processed DataFrame with a ``battery_id`` column.
    test_batteries : list[int]
        Battery IDs to hold out as the test set.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        ``(train_df, test_df)``
    """
    test_mask = df["battery_id"].isin(test_batteries)
    train_df  = df[~test_mask].reset_index(drop=True)
    test_df   = df[test_mask].reset_index(drop=True)

    print(f"Train set : {len(train_df):,} rows "
          f"(batteries 0–{max(df['battery_id']) - len(test_batteries)})")
    print(f"Test set  : {len(test_df):,} rows "
          f"(batteries {test_batteries})\n")

    return train_df, test_df


# ---------------------------------------------------------------------------
# Model training
# ---------------------------------------------------------------------------


def train_linear_regression(
    train_df: pd.DataFrame,
) -> LinearRegression:
    """Train a Linear Regression baseline using only cycle_within_battery.

    Using a single monotonically increasing cycle counter as the sole
    feature creates a naive "RUL = max − cycle_count" baseline.  Any
    model that cannot beat this baseline is not learning useful signal
    from the sensor features.

    Parameters
    ----------
    train_df : pd.DataFrame
        Training split from :func:`split_by_battery`.

    Returns
    -------
    sklearn.linear_model.LinearRegression
        Fitted model.
    """
    print("Training Linear Regression baseline …")
    model = LinearRegression()
    model.fit(train_df[BASELINE_FEATURE], train_df[TARGET])
    print("  Done.\n")
    return model


def train_random_forest(
    train_df: pd.DataFrame,
) -> RandomForestRegressor:
    """Train a Random Forest Regressor on all engineered features.

    Parameters
    ----------
    train_df : pd.DataFrame
        Training split from :func:`split_by_battery`.

    Returns
    -------
    sklearn.ensemble.RandomForestRegressor
        Fitted model.
    """
    print("Training Random Forest (n_estimators=200, max_depth=10) …")
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(train_df[FEATURES], train_df[TARGET])
    print("  Done.\n")
    return model


def train_xgboost(
    train_df: pd.DataFrame,
) -> XGBRegressor:
    """Train an XGBoost Regressor on all engineered features.

    Parameters
    ----------
    train_df : pd.DataFrame
        Training split from :func:`split_by_battery`.

    Returns
    -------
    xgboost.XGBRegressor
        Fitted model.
    """
    print("Training XGBoost (n_estimators=300, lr=0.05, max_depth=6) …")
    model = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )
    model.fit(train_df[FEATURES], train_df[TARGET])
    print("  Done.\n")
    return model


def train_xgboost_no_cycle(
    train_df: pd.DataFrame,
) -> XGBRegressor:
    """Train an XGBoost Regressor using sensor features only (no cycle counter).

    Identical hyperparameters to :func:`train_xgboost` but trained on
    ``FEATURES_NO_CYCLE`` — every engineered feature *except*
    ``cycle_within_battery``.  This isolates the electrochemical signal:
    how much predictive power the sensor measurements alone carry about
    RUL, without the model being able to rely on knowing the current
    position in the battery's life cycle.

    Parameters
    ----------
    train_df : pd.DataFrame
        Training split from :func:`split_by_battery`.

    Returns
    -------
    xgboost.XGBRegressor
        Fitted model trained on sensor-only features.
    """
    print("Training XGBoost — no cycle counter (sensor features only) …")
    model = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )
    model.fit(train_df[FEATURES_NO_CYCLE], train_df[TARGET])
    print("  Done.\n")
    return model


# ---------------------------------------------------------------------------
# SHAP analysis
# ---------------------------------------------------------------------------


def shap_top_features(
    model: XGBRegressor,
    X_test: pd.DataFrame,
    top_n: int = 5,
) -> pd.DataFrame:
    """Compute SHAP values for XGBoost and report the top-N features.

    Uses :class:`shap.TreeExplainer` for efficient, exact SHAP values on
    tree-based models.  Feature importance is ranked by mean absolute
    SHAP value across all test-set observations.

    Parameters
    ----------
    model : XGBRegressor
        Fitted XGBoost model.
    X_test : pd.DataFrame
        Feature matrix for the test set.
    top_n : int, optional
        Number of top features to display.  Defaults to 5.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ``feature`` and ``mean_abs_shap``, sorted
        descending by importance, containing *top_n* rows.
    """
    print("Computing SHAP values for XGBoost …")
    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    importance_df = (
        pd.DataFrame({"feature": X_test.columns, "mean_abs_shap": mean_abs_shap})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    print(f"\nTop {top_n} features by mean |SHAP| value:")
    divider = "-" * 45
    print(divider)
    print(f"  {'Feature':<34} {'Mean |SHAP|':>8}")
    print(divider)
    for _, row in importance_df.head(top_n).iterrows():
        print(f"  {row['feature']:<34} {row['mean_abs_shap']:>8.2f}")
    print(divider + "\n")

    return importance_df.head(top_n)


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def save_models(models: dict) -> None:
    """Persist all trained models to the /models directory using joblib.

    The output directory is created if it does not already exist.

    Parameters
    ----------
    models : dict
        Mapping of ``filename_stem`` → fitted model object.
        Example: ``{"random_forest": rf_model}``.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for name, model in models.items():
        path = MODELS_DIR / f"{name}.pkl"
        joblib.dump(model, path)
        print(f"  Saved model → {path}")
    print()


def save_results(results: list[dict]) -> None:
    """Save model evaluation metrics to data/model_results.csv.

    Parameters
    ----------
    results : list[dict]
        Each entry must contain keys: ``model_name``, ``r2``, ``mae``,
        ``rmse``.
    """
    results_df  = pd.DataFrame(results)[["model_name", "r2", "mae", "rmse"]]
    output_path = DATA_DIR / "model_results.csv"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_path, index=False)
    print(f"Results saved → {output_path}\n")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def train_and_evaluate() -> dict:
    """Train, evaluate, and persist all four RUL prediction models.

    Orchestrates the full modelling workflow:

    1. Load processed data via :func:`load_data`.
    2. Split into train / test sets by battery ID.
    3. Train Linear Regression, Random Forest, XGBoost (all features),
       and XGBoost (no cycle counter / sensor features only).
    4. Evaluate each model on the held-out test batteries.
    5. Print a formatted comparison table of R², MAE, and RMSE with an
       explanatory note about the no-cycle-counter model.
    6. Run SHAP analysis on the full-feature XGBoost model.
    7. Save all models to ``/models`` and results to ``data/model_results.csv``.

    Returns
    -------
    dict
        Keys: ``"linear_regression"``, ``"random_forest"``, ``"xgboost"``,
        ``"xgboost_no_cycle"`` — each mapping to its fitted model object.
    """
    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    df = load_data()

    # ------------------------------------------------------------------
    # 2. Split
    # ------------------------------------------------------------------
    train_df, test_df = split_by_battery(df, test_batteries=TEST_BATTERIES)

    X_train_all  = train_df[FEATURES]
    y_train      = train_df[TARGET]
    X_test_all   = test_df[FEATURES]
    y_test       = test_df[TARGET]

    X_train_base = train_df[BASELINE_FEATURE]
    X_test_base  = test_df[BASELINE_FEATURE]

    # ------------------------------------------------------------------
    # 3. Train
    # ------------------------------------------------------------------
    lr_model       = train_linear_regression(train_df)
    rf_model       = train_random_forest(train_df)
    xgb_model      = train_xgboost(train_df)
    xgb_nc_model   = train_xgboost_no_cycle(train_df)

    # ------------------------------------------------------------------
    # 4. Evaluate
    # ------------------------------------------------------------------
    X_test_no_cycle = test_df[FEATURES_NO_CYCLE]

    results = [
        {
            "model_name": "Linear Regression",
            **_compute_metrics(y_test, lr_model.predict(X_test_base)),
        },
        {
            "model_name": "Random Forest",
            **_compute_metrics(y_test, rf_model.predict(X_test_all)),
        },
        {
            "model_name": "XGBoost",
            **_compute_metrics(y_test, xgb_model.predict(X_test_all)),
        },
        {
            "model_name": "XGBoost (no cycle counter)",
            **_compute_metrics(y_test, xgb_nc_model.predict(X_test_no_cycle)),
        },
    ]

    # ------------------------------------------------------------------
    # 5. Print comparison table
    # ------------------------------------------------------------------
    _print_results_table(results)

    # ------------------------------------------------------------------
    # 6. SHAP analysis on XGBoost
    # ------------------------------------------------------------------
    shap_top_features(xgb_model, X_test_all, top_n=5)

    # Save raw SHAP values for the full XGBoost model to disk
    _explainer   = shap.TreeExplainer(xgb_model)
    _shap_matrix = _explainer.shap_values(X_test_all)
    shap_df = pd.DataFrame(_shap_matrix, columns=FEATURES)
    shap_df.insert(0, "battery_id", test_df["battery_id"].values)
    shap_path = DATA_DIR / "shap_values.csv"
    shap_df.to_csv(shap_path, index=False)
    print(f"SHAP values saved to data/shap_values.csv -- "
          f"shape: {shap_df.shape}\n")

    # ------------------------------------------------------------------
    # 7. Save
    # ------------------------------------------------------------------
    print("Saving models …")
    save_models(
        {
            "linear_regression": lr_model,
            "random_forest":     rf_model,
            "xgboost":           xgb_model,
            "xgboost_no_cycle":  xgb_nc_model,
        }
    )
    save_results(results)

    # ------------------------------------------------------------------
    # 8. Leave-one-battery-out cross-validation
    # ------------------------------------------------------------------
    print("Leave-One-Battery-Out Cross Validation (XGBoost)")
    print("=" * 62)
    lobo_cross_validation(df, FEATURES, TARGET)

    return {
        "linear_regression": lr_model,
        "random_forest":     rf_model,
        "xgboost":           xgb_model,
        "xgboost_no_cycle":  xgb_nc_model,
    }


# ---------------------------------------------------------------------------
# Leave-one-battery-out cross-validation
# ---------------------------------------------------------------------------


def lobo_cross_validation(
    df: pd.DataFrame,
    features: list[str],
    target: str,
) -> pd.DataFrame:
    """Run leave-one-battery-out (LOBO) cross-validation with XGBoost.

    In each of the 14 folds one battery is held out as the test set and
    the model is trained on the remaining 13 batteries.  This provides a
    robust estimate of cross-battery generalisation by ensuring every
    battery appears in the test set exactly once.

    The XGBoost hyperparameters are identical to those used in
    :func:`train_xgboost` (n_estimators=300, learning_rate=0.05,
    max_depth=6, random_state=42).

    Parameters
    ----------
    df : pd.DataFrame
        Fully processed DataFrame with a ``battery_id`` column.
    features : list[str]
        Feature columns to use for training and prediction.
    target : str
        Name of the target column (``"rul"`` in this project).

    Returns
    -------
    pd.DataFrame
        Per-fold results DataFrame with columns ``battery_id``, ``r2``,
        ``mae``, ``rmse``, plus a summary row for mean and std.
    """
    battery_ids = sorted(df["battery_id"].unique().tolist())
    fold_records: list[dict] = []

    divider = "-" * 54
    header  = f"  {'Fold (test battery)':<22} {'R²':>8} {'MAE':>10} {'RMSE':>10}"
    print(header)
    print(divider)

    for bid in battery_ids:
        train_mask = df["battery_id"] != bid
        X_train = df.loc[train_mask,  features]
        y_train = df.loc[train_mask,  target]
        X_test  = df.loc[~train_mask, features]
        y_test  = df.loc[~train_mask, target]

        model = XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        metrics = _compute_metrics(y_test.values, y_pred)
        fold_records.append({"battery_id": bid, **metrics})

        print(
            f"  Battery {bid:<15}         "
            f"{metrics['r2']:>8.4f} "
            f"{metrics['mae']:>10.2f} "
            f"{metrics['rmse']:>10.2f}"
        )

    print(divider)

    # Summary rows: mean and std across folds
    r2_vals   = np.array([r["r2"]   for r in fold_records])
    mae_vals  = np.array([r["mae"]  for r in fold_records])
    rmse_vals = np.array([r["rmse"] for r in fold_records])

    print(
        f"  {'Mean':<22}         "
        f"{r2_vals.mean():>8.4f} "
        f"{mae_vals.mean():>10.2f} "
        f"{rmse_vals.mean():>10.2f}"
    )
    print(
        f"  {'Std':<22}         "
        f"{r2_vals.std():>8.4f} "
        f"{mae_vals.std():>10.2f} "
        f"{rmse_vals.std():>10.2f}"
    )
    print("=" * 54 + "\n")

    return pd.DataFrame(fold_records)


# ---------------------------------------------------------------------------
# Script entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    try:
        train_and_evaluate()
    except FileNotFoundError as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:  # noqa: BLE001
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
