"""Fetch and cache Open-Meteo ERA5 historical hourly weather for Darussalam, Dhaka."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from src.config import PROCESSED_DIR, RAW_DIR

# Darussalam (Mirpur, Dhaka) coordinates
DARUSSALAM_LAT = 23.78
DARUSSALAM_LON = 90.35
OPENMETEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPENMETEO_RAW_DIR = RAW_DIR.parent / "openmeteo"

HOURLY_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "wind_direction_10m",
    "precipitation",
    "surface_pressure",
]


def fetch_openmeteo_era5(
    start_date: str = "2012-10-30",
    end_date: str = "2025-01-03",
    cache_dir: Path = OPENMETEO_RAW_DIR,
) -> pd.DataFrame:
    """Download Open-Meteo ERA5 hourly weather in 2-year chunks and cache raw JSON."""
    os.makedirs(cache_dir, exist_ok=True)
    start_yr = int(start_date[:4])
    end_yr = int(end_date[:4])

    frames = []
    for yr in range(start_yr, end_yr + 1, 2):
        c_start = max(start_date, f"{yr}-01-01")
        c_end = min(end_date, f"{min(yr + 1, end_yr)}-12-31")
        cache_file = cache_dir / f"era5_darussalam_{c_start}_{c_end}.json"

        if cache_file.exists():
            with open(cache_file, "r", encoding="utf-8") as f:
                payload = json.load(f)
        else:
            params = {
                "latitude": DARUSSALAM_LAT,
                "longitude": DARUSSALAM_LON,
                "start_date": c_start,
                "end_date": c_end,
                "hourly": ",".join(HOURLY_VARS),
                "timezone": "Asia/Dhaka",
                "wind_speed_unit": "ms",
            }
            print(f"Downloading Open-Meteo ERA5 {c_start} -> {c_end}...")
            resp = requests.get(OPENMETEO_ARCHIVE_URL, params=params, timeout=60)
            resp.raise_for_status()
            payload = resp.json()
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(payload, f)

        hourly = payload["hourly"]
        chunk_df = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(hourly["time"]),
                "era5_temp": hourly["temperature_2m"],
                "era5_rh": hourly["relative_humidity_2m"],
                "era5_ws": hourly["wind_speed_10m"],
                "era5_wd": hourly["wind_direction_10m"],
                "era5_precip": hourly["precipitation"],
                "era5_pressure": hourly["surface_pressure"],
            }
        )
        frames.append(chunk_df)

    df = pd.concat(frames, axis=0, ignore_index=True)
    df = df.drop_duplicates(subset=["timestamp"]).set_index("timestamp").sort_index()
    df["weather_data_type"] = "MODELED_OPENMETEO_ERA5"
    return df


def check_station_alignment(
    df_station: pd.DataFrame,
    df_era5: pd.DataFrame,
) -> tuple[int, dict[int, float]]:
    """Correlate station temp with ERA5 temp at lags -3..+3h to verify hour-ending alignment."""
    st_temp = df_station["temp"]
    er_temp = df_era5["era5_temp"]
    corrs = {}
    for lag in range(-3, 4):
        # corr(station(t), era5(t + lag))
        aligned = pd.concat([st_temp, er_temp.shift(-lag)], axis=1).dropna()
        corrs[lag] = float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1]))
    best_lag = max(corrs, key=corrs.get)
    return best_lag, corrs


def main() -> None:
    df_era5 = fetch_openmeteo_era5()
    station_path = PROCESSED_DIR / "darussalam_hourly_clean.parquet"
    df_station = pd.read_parquet(station_path)

    best_lag, corrs = check_station_alignment(df_station, df_era5)
    print("\n=== ERA5 vs STATION TEMPERATURE ALIGNMENT (Asia/Dhaka) ===")
    for lag, r in corrs.items():
        marker = " <-- PEAK" if lag == best_lag else ""
        print(f"  lag {lag:+d}h (corr(station[t], era5[t{lag:+d}h])): r = {r:.5f}{marker}")

    # Align ERA5 to station hour-ending convention if best_lag != 0
    if best_lag != 0:
        print(f"\nShifting ERA5 series by {-best_lag:+d}h to match station hour-ending convention...")
        # If station[t] peaks with era5[t + best_lag], then era5_aligned[t] = era5[t + best_lag] = era5.shift(-best_lag)
        num_cols = ["era5_temp", "era5_rh", "era5_ws", "era5_wd", "era5_precip", "era5_pressure"]
        df_era5[num_cols] = df_era5[num_cols].shift(-best_lag)

    out_path = PROCESSED_DIR / "openmeteo_era5_darussalam.parquet"
    df_era5.to_parquet(out_path)
    print(f"\nSaved {out_path}: {len(df_era5):,} rows ({df_era5.index.min()} -> {df_era5.index.max()})")
    print("ERA5 missingness (% NaN) over station span:")
    sub = df_era5.reindex(df_station.index)
    print((sub.isna().mean() * 100).round(3).to_string())


if __name__ == "__main__":
    main()
