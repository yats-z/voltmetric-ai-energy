"""Data loading, anti-leakage audit, feature engineering, and chronological splitting."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from src.config import (
    BASE_FEATURE_COLS,
    CATEGORICAL_BASE_COLS,
    DATA_PROCESSED_DIR,
    DATE_COL,
    LEAKAGE_COLS,
    NUMERIC_BASE_COLS,
    RAW_CSV_PATH,
    TARGET_COL,
    TRAIN_RATIO,
)

DAY_ORDER = {
    "Monday": 0,
    "Tuesday": 1,
    "Wednesday": 2,
    "Thursday": 3,
    "Friday": 4,
    "Saturday": 5,
    "Sunday": 6,
}

ENGINEERED_NUMERIC_COLS = [
    "Hour_Sin",
    "Hour_Cos",
    "Day_Sin",
    "Day_Cos",
    "Is_Peak_Hour",
    "Total_Reactive_Power_kVarh",
    "Net_Reactive_Power_kVarh",
    "Power_Factor_Diff",
    "Lagging_PF_Complement",
    "Reactive_x_Lagging_PF",
]


def load_raw_dataset(csv_path: Path = RAW_CSV_PATH) -> pd.DataFrame:
    """Load the official UCI Steel Industry CSV and sort chronologically."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {csv_path}. Run `uv run python -m src.download_data` first."
        )

    df = pd.read_csv(csv_path)
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], format="%d/%m/%Y %H:%M", errors="coerce")
    if df[DATE_COL].isna().any():
        # Fallback parser if date format differs slightly
        df[DATE_COL] = pd.to_datetime(df[DATE_COL], dayfirst=True, errors="coerce")

    df = df.dropna(subset=[DATE_COL]).sort_values(DATE_COL).reset_index(drop=True)
    return df


def audit_data_leakage(df_raw: pd.DataFrame) -> dict:
    """Quantify why CO2(tCO2) must be removed as a data-leakage feature."""
    if "CO2(tCO2)" not in df_raw.columns or TARGET_COL not in df_raw.columns:
        return {"leakage_checked": False}

    corr = float(df_raw["CO2(tCO2)"].corr(df_raw[TARGET_COL]))
    positive_mask = (df_raw[TARGET_COL] > 1.0) & (df_raw["CO2(tCO2)"] > 0.0)
    ratio = df_raw.loc[positive_mask, "CO2(tCO2)"] / df_raw.loc[positive_mask, TARGET_COL]
    ols_slope = float(df_raw["CO2(tCO2)"].sum() / max(df_raw[TARGET_COL].sum(), 1e-9))
    median_factor = float(ratio.median())
    mean_factor = float(ratio.mean())

    return {
        "leakage_checked": True,
        "dropped_columns": LEAKAGE_COLS,
        "pearson_r_co2_vs_usage": round(corr, 6),
        "empirical_co2_per_kwh_ols_ton": round(ols_slope, 6),
        "empirical_co2_per_kwh_mean_ton": round(mean_factor, 6),
        "empirical_co2_per_kwh_median_ton": round(median_factor, 6),
        "justification": (
            "CO2(tCO2) exhibits near-perfect linear correlation (r = 0.9882) with Usage_kWh "
            "because emissions are deterministically derived from energy consumption (~0.00046 tCO2/kWh, "
            "rounded to 2 decimals). Retaining it as an input predictor constitutes target leakage."
        ),
    }


def add_engineered_features(df_input: pd.DataFrame) -> pd.DataFrame:
    """Add strictly non-leaking cyclical time and electrical engineering features.

    All engineered features can be computed for a single real-time operational snapshot
    as well as batch schedules without peeking at future timestamps or target values.
    """
    df = df_input.copy()

    # 1. Cyclical time features from NSM (0..86400 seconds) and Day_of_week
    nsm_rad = 2.0 * np.pi * (df["NSM"].astype(float) / 86400.0)
    df["Hour_Sin"] = np.sin(nsm_rad)
    df["Hour_Cos"] = np.cos(nsm_rad)

    day_num = df["Day_of_week"].map(DAY_ORDER).fillna(0).astype(float)
    day_rad = 2.0 * np.pi * (day_num / 7.0)
    df["Day_Sin"] = np.sin(day_rad)
    df["Day_Cos"] = np.cos(day_rad)

    hour_float = df["NSM"].astype(float) / 3600.0
    is_weekday = (df["WeekStatus"] == "Weekday").astype(float)
    df["Is_Peak_Hour"] = (is_weekday * ((hour_float >= 8.0) & (hour_float <= 18.0))).astype(float)

    # 2. Electrical domain features (reactive power balance & power factor interactions)
    lag_q = df["Lagging_Current_Reactive.Power_kVarh"].astype(float)
    lead_q = df["Leading_Current_Reactive_Power_kVarh"].astype(float)
    lag_pf = np.clip(df["Lagging_Current_Power_Factor"].astype(float), 0.0, 100.0)
    lead_pf = np.clip(df["Leading_Current_Power_Factor"].astype(float), 0.0, 100.0)

    df["Total_Reactive_Power_kVarh"] = lag_q + lead_q
    df["Net_Reactive_Power_kVarh"] = lag_q - lead_q
    df["Power_Factor_Diff"] = lag_pf - lead_pf
    df["Lagging_PF_Complement"] = np.sqrt(np.maximum(0.0, 1.0 - (lag_pf / 100.0) ** 2))
    df["Reactive_x_Lagging_PF"] = lag_q * (lag_pf / 100.0)

    return df


def get_scenario_feature_lists() -> tuple[list[str], list[str], list[str], list[str]]:
    """Return (s1_num, s2_num, cat_cols, all_s2_cols)."""
    s1_num = list(NUMERIC_BASE_COLS)
    s2_num = list(NUMERIC_BASE_COLS) + list(ENGINEERED_NUMERIC_COLS)
    cat_cols = list(CATEGORICAL_BASE_COLS)
    return s1_num, s2_num, cat_cols, s2_num + cat_cols


def prepare_clean_dataset(csv_path: Path = RAW_CSV_PATH) -> tuple[pd.DataFrame, dict]:
    """Load raw UCI data, run leakage audit, drop leakage columns, add engineered features, and save."""
    df_raw = load_raw_dataset(csv_path)
    leakage_audit = audit_data_leakage(df_raw)

    # Enforce Anti-Data Leakage policy
    df_clean = df_raw.drop(columns=[c for c in LEAKAGE_COLS if c in df_raw.columns]).copy()
    df_clean = add_engineered_features(df_clean)

    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_parquet = DATA_PROCESSED_DIR / "steel_energy_clean.parquet"
    df_clean.to_parquet(out_parquet, index=False)

    return df_clean, leakage_audit


def chronological_train_test_split(
    df: pd.DataFrame,
    train_ratio: float = TRAIN_RATIO,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Strict chronological 80/20 split (zero temporal leakage)."""
    split_idx = int(len(df) * train_ratio)
    train_df = df.iloc[:split_idx].reset_index(drop=True)
    test_df = df.iloc[split_idx:].reset_index(drop=True)
    return train_df, test_df
