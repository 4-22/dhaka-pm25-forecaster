"""Shared, leak-free feature engineering for training and live Streamlit inference."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    EPA_PM25_CATEGORIES,
    ROLLING_ORIGIN_EVAL_YEARS,
    TEST_END,
    TEST_START,
    TRAIN_END,
    VAL_END,
    VAL_START,
)

PM25_FEATURE_COLS = [
    "pm25_current",
    "pm25_lag_1h",
    "pm25_lag_3h",
    "pm25_lag_6h",
    "pm25_lag_12h",
    "pm25_lag_24h",
    "pm25_lag_48h",
    "pm25_roll_mean_6h",
    "pm25_roll_mean_12h",
    "pm25_roll_mean_24h",
    "pm25_roll_mean_48h",
    "pm25_roll_mean_168h",
    "pm25_roll_std_24h",
    "pm25_diff_24h",
]

WEATHER_T_FEATURE_COLS = [
    "era5_temp",
    "era5_rh",
    "era5_ws",
    "era5_wd_sin",
    "era5_wd_cos",
    "era5_precip",
    "era5_pressure",
    "era5_temp_lag_24h",
    "era5_rh_lag_24h",
    "era5_ws_lag_24h",
]

CALENDAR_FEATURE_COLS = [
    "hour",
    "hour_sin",
    "hour_cos",
    "dayofweek",
    "is_weekend",
    "month",
    "month_sin",
    "month_cos",
    "season_id",
]

# Feature Set A: strictly up to forecast time t (measured PM2.5 + modeled ERA5 up to t)
FEATURE_COLS_A = PM25_FEATURE_COLS + WEATHER_T_FEATURE_COLS + CALENDAR_FEATURE_COLS

TARGET_WEATHER_BASE_COLS = [
    "era5_temp",
    "era5_rh",
    "era5_ws",
    "era5_wd_sin",
    "era5_wd_cos",
    "era5_precip",
    "era5_pressure",
]


def get_feature_cols(feature_set: str, horizon: int) -> list[str]:
    """Return ordered feature column list for feature_set ('A' or 'B') and horizon (24 or 48)."""
    if feature_set == "A":
        return list(FEATURE_COLS_A)
    if feature_set == "B":
        return list(FEATURE_COLS_A) + [f"{c}_target_{horizon}h" for c in TARGET_WEATHER_BASE_COLS]
    raise ValueError(f"Unknown feature_set: {feature_set!r}")


def get_season_name(month: int) -> str:
    """Map calendar month (1-12) to Bangladesh pollution season."""
    if month in (11, 12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Pre-Monsoon"
    if month in (6, 7, 8, 9):
        return "Monsoon"
    return "Post-Monsoon"


def get_season_id(months: pd.Series) -> pd.Series:
    """Numeric season encoding: 0=Winter, 1=Pre-Monsoon, 2=Monsoon, 3=Post-Monsoon."""
    mapping = {
        11: 0, 12: 0, 1: 0, 2: 0,
        3: 1, 4: 1, 5: 1,
        6: 2, 7: 2, 8: 2, 9: 2,
        10: 3,
    }
    return months.map(mapping).astype(int)


def pm25_to_epa_category(pm25_val: float) -> tuple[str, str, str]:
    """Return (category_name, hex_color, health_advice) using US EPA 2024 breakpoints."""
    if pd.isna(pm25_val):
        return ("Unknown", "#808080", "No measurement available.")
    val = max(0.0, round(float(pm25_val), 1))
    for name, low, high, color, advice in EPA_PM25_CATEGORIES:
        if low <= val <= high:
            return (name, color, advice)
    return ("Hazardous", "#7e0023", EPA_PM25_CATEGORIES[-1][4])


def build_features(
    df_pm25: pd.DataFrame,
    df_weather: pd.DataFrame,
    include_targets: bool = True,
) -> pd.DataFrame:
    """Build strictly causal features from hourly measured PM2.5 and modeled weather.

    - Short gaps (<= 3h) in measured PM2.5 input are forward-filled (causal, no future peek).
    - Longer gaps remain NaN in lag features (no row dropping for missing lags).
    - Targets (t+24h, t+48h) are taken from the raw un-interpolated `pm25` column.
    - Set A uses weather up to time t only; Set B adds weather at target hour t+24h / t+48h.
    """
    pm_df = df_pm25.sort_index().copy()
    w_df = df_weather.sort_index().copy()

    raw_pm25 = pm_df["pm25"].copy()
    pm_filled = raw_pm25.ffill(limit=3)

    out = pd.DataFrame(index=pm_df.index)

    # Measured PM2.5 features (all <= t)
    out["pm25_current"] = pm_filled
    for h in (1, 3, 6, 12, 24, 48):
        out[f"pm25_lag_{h}h"] = pm_filled.shift(h)

    out["pm25_roll_mean_6h"] = pm_filled.rolling(6, min_periods=3).mean()
    out["pm25_roll_mean_12h"] = pm_filled.rolling(12, min_periods=6).mean()
    out["pm25_roll_mean_24h"] = pm_filled.rolling(24, min_periods=12).mean()
    out["pm25_roll_mean_48h"] = pm_filled.rolling(48, min_periods=24).mean()
    out["pm25_roll_mean_168h"] = pm_filled.rolling(168, min_periods=72).mean()
    out["pm25_roll_std_24h"] = pm_filled.rolling(24, min_periods=12).std()
    out["pm25_diff_24h"] = out["pm25_current"] - out["pm25_lag_24h"]

    # Modeled weather features (aligned to pm_df.index, plus target-hour lookups at t+24h/t+48h)
    w_base = pd.DataFrame(index=w_df.index)
    w_base["era5_temp"] = w_df["era5_temp"]
    w_base["era5_rh"] = w_df["era5_rh"]
    w_base["era5_ws"] = w_df["era5_ws"]
    wd_rad = np.deg2rad(w_df["era5_wd"])
    w_base["era5_wd_sin"] = np.sin(wd_rad)
    w_base["era5_wd_cos"] = np.cos(wd_rad)
    w_base["era5_precip"] = w_df["era5_precip"]
    w_base["era5_pressure"] = w_df["era5_pressure"]

    w_at_t = w_base.reindex(out.index)
    for col in TARGET_WEATHER_BASE_COLS:
        out[col] = w_at_t[col]

    out["era5_temp_lag_24h"] = w_base["era5_temp"].shift(24).reindex(out.index)
    out["era5_rh_lag_24h"] = w_base["era5_rh"].shift(24).reindex(out.index)
    out["era5_ws_lag_24h"] = w_base["era5_ws"].shift(24).reindex(out.index)

    # Set B: weather at target hour t+24h and t+48h (ERA5 in training, Open-Meteo forecast in app)
    for h in (24, 48):
        w_at_target = w_base.shift(-h).reindex(out.index)
        for col in TARGET_WEATHER_BASE_COLS:
            out[f"{col}_target_{h}h"] = w_at_target[col]

    # Deterministic calendar features
    idx = out.index
    out["hour"] = idx.hour
    out["hour_sin"] = np.sin(2 * np.pi * idx.hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * idx.hour / 24.0)
    out["dayofweek"] = idx.dayofweek
    out["is_weekend"] = (idx.dayofweek >= 4).astype(int)
    out["month"] = idx.month
    out["month_sin"] = np.sin(2 * np.pi * (idx.month - 1) / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * (idx.month - 1) / 12.0)
    out["season_id"] = get_season_id(pd.Series(idx.month, index=idx))

    if include_targets:
        out["target_pm25_24h"] = raw_pm25.shift(-24)
        out["target_pm25_48h"] = raw_pm25.shift(-48)

    return out


def assign_time_split(df: pd.DataFrame) -> pd.Series:
    """Assign 'train', 'val', 'test', or 'purge' using 48h purge buffers."""
    ts = df.index
    split = pd.Series("purge", index=ts, dtype="object")
    split.loc[ts <= pd.Timestamp(TRAIN_END)] = "train"
    split.loc[(ts >= pd.Timestamp(VAL_START)) & (ts <= pd.Timestamp(VAL_END))] = "val"
    split.loc[(ts >= pd.Timestamp(TEST_START)) & (ts <= pd.Timestamp(TEST_END))] = "test"
    return split


def get_rolling_origin_folds(
    df: pd.DataFrame,
    eval_years: list[int] = ROLLING_ORIGIN_EVAL_YEARS,
) -> list[tuple[int, pd.Series, pd.Series]]:
    """Return expanding-window (eval_year, train_mask, eval_mask) with 48h purge."""
    ts = df.index
    folds = []
    for yr in eval_years:
        train_cutoff = pd.Timestamp(f"{yr - 1}-12-29 23:00:00")
        eval_start = pd.Timestamp(f"{yr}-01-01 00:00:00")
        eval_end = pd.Timestamp(f"{yr}-12-31 23:00:00") if yr == eval_years[-1] else pd.Timestamp(f"{yr}-12-29 23:00:00")
        train_mask = ts <= train_cutoff
        eval_mask = (ts >= eval_start) & (ts <= eval_end)
        folds.append((yr, train_mask, eval_mask))
    return folds
