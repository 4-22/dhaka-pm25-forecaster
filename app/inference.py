"""Live Set A inference helpers shared by the Streamlit UI and parity tests."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import EPA_PM25_CATEGORIES, MODELS_DIR
from src.features.build_features import FEATURE_COLS_A, build_features, pm25_to_epa_category

HORIZONS = (24, 48)


@dataclass(frozen=True)
class ModelBundle:
    point: dict[int, Any]
    q10: dict[int, Any]
    q90: dict[int, Any]
    deltas: dict[int, float]


@lru_cache(maxsize=1)
def load_models() -> ModelBundle:
    """Load the point and outer-quantile models once per Python process."""
    import json

    with (MODELS_DIR / "metrics.json").open(encoding="utf-8") as f:
        metrics = json.load(f)
    point = {h: joblib.load(MODELS_DIR / f"best_model_{h}h.joblib") for h in HORIZONS}
    q10 = {h: joblib.load(MODELS_DIR / f"quantile_{h}h_q10.joblib") for h in HORIZONS}
    q90 = {h: joblib.load(MODELS_DIR / f"quantile_{h}h_q90.joblib") for h in HORIZONS}
    deltas = {h: float(metrics["horizons"][f"{h}h"]["quantile_cqr_delta"]) for h in HORIZONS}
    for model in [*point.values(), *q10.values(), *q90.values()]:
        names = list(model.booster_.feature_name())
        if names != FEATURE_COLS_A:
            raise ValueError("A saved model does not match FEATURE_COLS_A in order")
    return ModelBundle(point=point, q10=q10, q90=q90, deltas=deltas)


def hourly_input_grid(
    df_pm25: pd.DataFrame,
    df_weather: pd.DataFrame,
    now: pd.Timestamp,
    periods: int = 168,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reindex inputs to a continuous hourly grid and exclude rows after now."""
    now = pd.Timestamp(now)
    if now.tzinfo is not None:
        raise ValueError("now must be a timezone-naive training timestamp")
    now = now.floor("h")
    index = pd.date_range(end=now, periods=periods, freq="h", name="timestamp")

    pm = df_pm25.copy()
    weather = df_weather.copy()
    pm.index = pd.DatetimeIndex(pm.index)
    weather.index = pd.DatetimeIndex(weather.index)
    if pm.index.tz is not None or weather.index.tz is not None:
        raise ValueError("input indexes must be timezone-naive local hour-ending timestamps")
    pm = pm.loc[pm.index <= now].sort_index()
    weather = weather.loc[weather.index <= now].sort_index()
    pm = pm[~pm.index.duplicated(keep="last")].reindex(index)
    weather = weather[~weather.index.duplicated(keep="last")].reindex(index)
    if "pm25" not in pm.columns:
        pm["pm25"] = np.nan
    pm["pm25"] = pd.to_numeric(pm["pm25"], errors="coerce").astype("float64")
    for col in ("era5_temp", "era5_rh", "era5_ws", "era5_wd", "era5_precip", "era5_pressure"):
        if col not in weather.columns:
            weather[col] = np.nan
        weather[col] = pd.to_numeric(weather[col], errors="coerce").astype("float64")
    return pm[["pm25"]], weather[["era5_temp", "era5_rh", "era5_ws", "era5_wd", "era5_precip", "era5_pressure"]]


def forecast_at(
    df_pm25: pd.DataFrame,
    df_weather: pd.DataFrame,
    now: pd.Timestamp,
    models: ModelBundle | None = None,
) -> dict[str, Any]:
    """Build Set A features and return point/interval/category data per horizon."""
    models = models or load_models()
    now = pd.Timestamp(now).floor("h")
    pm_grid, weather_grid = hourly_input_grid(df_pm25, df_weather, now)
    features = build_features(pm_grid, weather_grid, include_targets=False)
    if now not in features.index:
        raise ValueError("now is outside the prepared hourly input grid")
    x = features.loc[[now], FEATURE_COLS_A]
    missing = [name for name in FEATURE_COLS_A if pd.isna(x.iloc[0][name])]
    forecasts: dict[str, Any] = {}
    for horizon in HORIZONS:
        point_raw = float(models.point[horizon].predict(x)[0])
        q10_raw = float(models.q10[horizon].predict(x)[0])
        q90_raw = float(models.q90[horizon].predict(x)[0])
        delta = models.deltas[horizon]

        # Apply CQR, clamp at zero, then sort the outer bounds to handle crossing.
        lo, hi = sorted((max(0.0, q10_raw - delta), max(0.0, q90_raw + delta)))
        headline = float(np.clip(max(0.0, point_raw), lo, hi))
        category, color, advice = pm25_to_epa_category(headline)
        q90_category = pm25_to_epa_category(hi)[0]
        category_order = [row[0] for row in EPA_PM25_CATEGORIES]
        could_reach = q90_category if category_order.index(q90_category) > category_order.index(category) else None
        forecasts[f"{horizon}h"] = {
            "horizon": horizon,
            "target_timestamp": now + pd.Timedelta(hours=horizon),
            "point": headline,
            "q10": lo,
            "q90": hi,
            "category": category,
            "color": color,
            "advice": advice,
            "could_reach_category": could_reach,
            "alert": headline >= EPA_PM25_CATEGORIES[3][1],
            "raw_point": point_raw,
            "raw_q10": q10_raw,
            "raw_q90": q90_raw,
            "delta": delta,
        }
    warnings_out = []
    if missing:
        warnings_out.append(f"{len(missing)} of 33 model inputs are missing; LightGBM handles missing values, but forecast quality may be lower.")
    if pd.isna(weather_grid.loc[now, "era5_temp"]):
        warnings_out.append("Weather is unavailable at the latest PM2.5 hour.")
    if pd.isna(weather_grid.loc[now - pd.Timedelta(hours=24), "era5_temp"]):
        warnings_out.append("Weather is unavailable 24 hours before the latest PM2.5 hour.")
    return {"now": now, "features": x, "forecasts": forecasts, "warnings": warnings_out}
