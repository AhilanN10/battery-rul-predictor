"""
data_loader.py
==============
Battery RUL Predictor — Data Pipeline

Loads the pre-engineered cycle-level dataset (data/Battery_RUL.csv),
detects individual battery boundaries, engineers SoH and additional
derived features, and saves the processed DataFrame to
data/processed_battery_data.csv.

Column structure expected in the raw CSV
-----------------------------------------
    Cycle_Index, Discharge Time (s), Decrement 3.6-3.4V (s),
    Max. Voltage Dischar. (V), Min. Voltage Charg. (V),
    Time at 4.15V (s), Time constant current (s),
    Charging time (s), RUL

After column normalisation these become
----------------------------------------
    cycle_index, discharge_time_s, decrement_3_6_3_4v_s,
    max_voltage_dischar_v, min_voltage_charg_v,
    time_at_4_15v_s, time_constant_current_s,
    charging_time_s, rul

Usage
-----
    python data_loader.py

Output
------
    data/processed_battery_data.csv
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DATA_DIR = Path(__file__).parent / "data"
RAW_FILENAME = "Battery_RUL.csv"
OUTPUT_FILENAME = "processed_battery_data.csv"

# Column references (post-normalisation)
COL_RUL = "rul"
COL_DISCHARGE = "discharge_time_s"
COL_CHARGING = "charging_time_s"
COL_MAX_V = "max_voltage_dischar_v"
COL_MIN_V = "min_voltage_charg_v"
COL_CC = "time_constant_current_s"

ROLLING_WINDOW = 5


# ---------------------------------------------------------------------------
# Step 1 — Load and clean
# ---------------------------------------------------------------------------


def _normalise_column_name(name: str) -> str:
    """Convert a raw column header to a clean snake_case identifier.

    Transformation rules applied in order:

    1. Strip leading/trailing whitespace.
    2. Lowercase the entire string.
    3. Replace every run of non-alphanumeric characters (spaces, dots,
       parentheses, hyphens, etc.) with a single underscore.
    4. Strip any leading or trailing underscores that resulted from step 3.

    Examples
    --------
    ``"Discharge Time (s)"``   → ``"discharge_time_s"``
    ``"Decrement 3.6-3.4V (s)"`` → ``"decrement_3_6_3_4v_s"``
    ``"Max. Voltage Dischar. (V)"`` → ``"max_voltage_dischar_v"``
    ``"RUL"``                  → ``"rul"``

    Parameters
    ----------
    name : str
        Raw column header string from the CSV.

    Returns
    -------
    str
        Normalised snake_case column name.
    """
    name = name.strip().lower()
    name = re.sub(r"[^a-z0-9]+", "_", name)
    name = name.strip("_")
    return name


def load_and_clean(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load Battery_RUL.csv, normalise column names, and remove invalid rows.

    Steps performed:

    * Read the CSV from *data_dir/Battery_RUL.csv*.
    * Normalise every column name via :func:`_normalise_column_name`.
    * Drop rows where ``rul`` is ``NaN`` or negative.

    Parameters
    ----------
    data_dir : Path
        Directory containing ``Battery_RUL.csv``.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame with normalised column names.

    Raises
    ------
    FileNotFoundError
        If ``Battery_RUL.csv`` is not found in *data_dir*.
    KeyError
        If the ``rul`` column is absent after normalisation.
    """
    filepath = data_dir / RAW_FILENAME
    if not filepath.exists():
        raise FileNotFoundError(
            f"Raw dataset not found: {filepath}\n"
            f"Place '{RAW_FILENAME}' inside the /data directory."
        )

    df = pd.read_csv(filepath)
    print(f"Loaded '{filepath.name}': {len(df):,} rows × {df.shape[1]} columns")

    # Normalise column names
    df.columns = [_normalise_column_name(c) for c in df.columns]
    print(f"Columns after normalisation:\n  {list(df.columns)}\n")

    if COL_RUL not in df.columns:
        raise KeyError(
            f"Expected a 'rul' column after normalisation but it was not found. "
            f"Available columns: {list(df.columns)}"
        )

    # Drop rows with null or negative RUL
    before = len(df)
    df = df[df[COL_RUL].notna() & (df[COL_RUL] >= 0)].reset_index(drop=True)
    dropped = before - len(df)
    print(f"Dropped {dropped:,} rows with null or negative RUL. "
          f"Remaining: {len(df):,} rows.\n")

    return df


# ---------------------------------------------------------------------------
# Step 2 — Detect individual batteries
# ---------------------------------------------------------------------------


def detect_batteries(df: pd.DataFrame) -> pd.DataFrame:
    """Identify battery boundaries and label each row with a battery ID.

    Batteries are concatenated sequentially in the CSV.  A new battery
    starts whenever ``rul`` *increases* compared to the previous row —
    a RUL reset signals that the data has moved on to a fresh battery.

    Two columns are added:

    * ``battery_id`` — zero-based integer label for each battery.
    * ``cycle_within_battery`` — per-battery cycle counter starting at 0.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned DataFrame from :func:`load_and_clean`.

    Returns
    -------
    pd.DataFrame
        Input DataFrame with ``battery_id`` and ``cycle_within_battery``
        columns prepended.
    """
    df = df.copy()

    # A RUL increase (compared to previous row) signals a new battery
    rul_diff = df[COL_RUL].diff()
    boundary = rul_diff > 0  # True at the first row of every new battery
    # The very first row is always battery 0
    boundary.iloc[0] = True

    df.insert(0, "battery_id", boundary.cumsum().astype(int) - 1)

    # Re-index cycles within each battery
    df["cycle_within_battery"] = df.groupby("battery_id").cumcount()

    n_batteries = df["battery_id"].nunique()
    print(f"Detected {n_batteries} batteries.")
    cycles_per_bat = df.groupby("battery_id")["cycle_within_battery"].max() + 1
    print(
        f"Cycles per battery — "
        f"min: {cycles_per_bat.min()}, "
        f"max: {cycles_per_bat.max()}, "
        f"mean: {cycles_per_bat.mean():.1f}\n"
    )

    return df


# ---------------------------------------------------------------------------
# Step 3 — State-of-Health
# ---------------------------------------------------------------------------


def add_soh(df: pd.DataFrame) -> pd.DataFrame:
    """Estimate State-of-Health (SoH) from discharge time per battery.

    SoH is computed as::

        SoH = discharge_time_s / max(discharge_time_s)

    where the maximum is taken *within* each battery group, giving a
    [0, 1]-normalised proxy for battery health relative to its own peak
    performance.  The result is clipped to ``[0, 1]``.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with ``battery_id`` and ``discharge_time_s`` columns.

    Returns
    -------
    pd.DataFrame
        Input DataFrame augmented with a ``soh`` column.

    Raises
    ------
    KeyError
        If ``discharge_time_s`` is not present in *df*.
    """
    if COL_DISCHARGE not in df.columns:
        raise KeyError(
            f"Column '{COL_DISCHARGE}' not found. "
            f"Available: {list(df.columns)}"
        )

    df = df.copy()

    df["soh"] = df.groupby("battery_id")["rul"].transform(lambda x: x / x.max())

    print("SoH per battery (min / max):")
    soh_summary = df.groupby("battery_id")["soh"].agg(["min", "max"])
    print(soh_summary.to_string())
    print()

    return df


# ---------------------------------------------------------------------------
# Step 4 — Derived features
# ---------------------------------------------------------------------------


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived cycle-level features to the DataFrame.

    Features added
    --------------
    charge_efficiency_ratio
        ``discharge_time_s / charging_time_s`` — ratio of useful discharge
        time to total charge time.  Zero where *charging_time_s* is zero.
    voltage_spread
        ``max_voltage_dischar_v - min_voltage_charg_v`` — operating voltage
        window, a proxy for cell polarisation.
    cc_fraction
        ``time_constant_current_s / charging_time_s`` — fraction of the
        charging phase spent in constant-current mode.  Zero where
        *charging_time_s* is zero.
    discharge_time_rolling_mean_5
        Rolling mean of ``discharge_time_s`` with a window of 5 cycles,
        computed independently per battery.  The first ``window-1`` values
        use the available cycles (``min_periods=1``).
    rul_pct
        ``rul / max(rul)`` per battery — normalised RUL expressing what
        fraction of total useful life remains.  Zero where *max(rul)* is 0.

    Divide-by-zero is handled with :func:`numpy.where` so the DataFrame
    never contains ``inf`` values.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame produced by :func:`add_soh`.

    Returns
    -------
    pd.DataFrame
        Input DataFrame with five additional feature columns appended.
    """
    df = df.copy()

    # --- charge_efficiency_ratio -------------------------------------------
    df["charge_efficiency_ratio"] = np.where(
        df[COL_CHARGING] > 0,
        df[COL_DISCHARGE] / df[COL_CHARGING],
        0.0,
    )

    # --- voltage_spread -------------------------------------------------------
    df["voltage_spread"] = df[COL_MAX_V] - df[COL_MIN_V]

    # --- cc_fraction ----------------------------------------------------------
    df["cc_fraction"] = np.where(
        df[COL_CHARGING] > 0,
        df[COL_CC] / df[COL_CHARGING],
        0.0,
    )

    # --- discharge_time_rolling_mean_5 (per battery) -------------------------
    df["discharge_time_rolling_mean_5"] = (
        df.groupby("battery_id")[COL_DISCHARGE]
        .transform(
            lambda s: s.rolling(window=ROLLING_WINDOW, min_periods=1).mean()
        )
    )

    # --- rul_pct --------------------------------------------------------------
    max_rul = df.groupby("battery_id")[COL_RUL].transform("max")
    df["rul_pct"] = np.where(
        max_rul > 0,
        df[COL_RUL] / max_rul,
        0.0,
    )

    print("Derived features added: charge_efficiency_ratio, voltage_spread, "
          "cc_fraction, discharge_time_rolling_mean_5, rul_pct\n")
    return df


# ---------------------------------------------------------------------------
# Step 5 — Summary and save
# ---------------------------------------------------------------------------


def print_summary(df: pd.DataFrame) -> None:
    """Print a human-readable summary of the processed DataFrame.

    Reports:

    * Number of batteries detected.
    * Cycles per battery (min / max / mean).
    * SoH range (min / max) for each battery.
    * First 5 rows of the final DataFrame (all columns).

    Parameters
    ----------
    df : pd.DataFrame
        Fully processed DataFrame.
    """
    divider = "=" * 70

    print(f"\n{divider}")
    print("  PROCESSED DATASET SUMMARY")
    print(divider)

    n_batteries = df["battery_id"].nunique()
    print(f"\n  Batteries detected : {n_batteries}")

    cycles_per_bat = df.groupby("battery_id")["cycle_within_battery"].max() + 1
    print(
        f"  Cycles per battery : "
        f"min={int(cycles_per_bat.min())}, "
        f"max={int(cycles_per_bat.max())}, "
        f"mean={cycles_per_bat.mean():.1f}"
    )

    print("\n  SoH range per battery:")
    soh_table = df.groupby("battery_id")["soh"].agg(["min", "max"])
    soh_table.columns = ["SoH_min", "SoH_max"]
    print(soh_table.to_string())

    print(f"\n{divider}\n")
    print("First 5 rows of the processed DataFrame (all columns):")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", "{:.4f}".format)
    print(df.head().to_string(index=False))
    print()


def save_processed_data(df: pd.DataFrame, data_dir: Path = DATA_DIR) -> Path:
    """Persist the processed DataFrame to CSV.

    The output directory is created automatically if it does not already
    exist.  The file is saved as ``processed_battery_data.csv`` inside
    *data_dir*.

    Parameters
    ----------
    df : pd.DataFrame
        Processed DataFrame to save.
    data_dir : Path
        Directory into which the output CSV is written.

    Returns
    -------
    Path
        Absolute path to the saved file.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    output_path = data_dir / OUTPUT_FILENAME
    df.to_csv(output_path, index=False)
    print(f"Saved processed data → {output_path}  ({len(df):,} rows, "
          f"{df.shape[1]} columns)\n")
    return output_path


# ---------------------------------------------------------------------------
# Pipeline entry-point
# ---------------------------------------------------------------------------


def run_pipeline(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Execute the full data-processing pipeline end-to-end.

    Steps:

    1. Load ``Battery_RUL.csv`` and clean (normalise columns, drop bad rows).
    2. Detect battery boundaries; add ``battery_id`` and
       ``cycle_within_battery`` columns.
    3. Estimate State-of-Health from discharge time; add ``soh`` column.
    4. Engineer derived features (charge efficiency ratio, voltage spread,
       CC fraction, rolling discharge mean, normalised RUL).
    5. Print summary and save to ``data/processed_battery_data.csv``.

    Parameters
    ----------
    data_dir : Path, optional
        Directory that contains ``Battery_RUL.csv`` and where the output
        CSV will be written.  Defaults to a ``data/`` folder next to this
        script.

    Returns
    -------
    pd.DataFrame
        Fully processed DataFrame (also persisted to disk).
    """
    # Step 1 — Load & clean
    df = load_and_clean(data_dir)

    # Step 2 — Detect batteries
    df = detect_batteries(df)

    # Step 3 — SoH
    df = add_soh(df)

    # Step 4 — Feature engineering
    df = engineer_features(df)

    # Step 5 — Summary & save
    print_summary(df)
    save_processed_data(df, data_dir)

    return df


# ---------------------------------------------------------------------------
# Script entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    try:
        run_pipeline()
    except FileNotFoundError as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
    except KeyError as exc:
        print(f"\n[ERROR] Missing column — {exc}", file=sys.stderr)
        sys.exit(1)
