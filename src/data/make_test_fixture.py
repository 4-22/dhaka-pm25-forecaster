"""Generate local-only model parity cases from the owner's processed data.

The generated fixture includes measurement windows and is intentionally ignored
by git. It is used on the owner's machine to check training/inference parity.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from app.inference import forecast_at, load_models
from src.config import PROCESSED_DIR, ROOT_DIR
from src.features.build_features import FEATURE_COLS_A, build_features

DEFAULT_OUTPUT = ROOT_DIR / "tests" / "fixtures" / "parity_cases.json"


def _pick_evenly(index: pd.DatetimeIndex, count: int) -> list[pd.Timestamp]:
    if not len(index):
        return []
    return list(dict.fromkeys(index[np.linspace(0, len(index) - 1, min(count, len(index))).round().astype(int)]))


def _as_records(frame: pd.DataFrame) -> list[dict]:
    result = []
    for timestamp, row in frame.iterrows():
        result.append({"timestamp": timestamp.isoformat(), **{k: (None if pd.isna(v) else float(v)) for k, v in row.items()}})
    return result


def make_test_fixture(output_path: Path = DEFAULT_OUTPUT, case_count: int = 20) -> Path:
    clean_path = PROCESSED_DIR / "darussalam_hourly_clean.parquet"
    weather_path = PROCESSED_DIR / "openmeteo_era5_darussalam.parquet"
    features_path = PROCESSED_DIR / "darussalam_features.parquet"
    missing = [str(p) for p in (clean_path, weather_path, features_path) if not p.exists()]
    if missing:
        raise FileNotFoundError("Run the data preparation pipeline first; missing: " + ", ".join(missing))

    pm = pd.read_parquet(clean_path)
    weather = pd.read_parquet(weather_path)
    expected_features = pd.read_parquet(features_path)
    pm.index = pd.DatetimeIndex(pm.index)
    weather.index = pd.DatetimeIndex(weather.index)
    expected_features.index = pd.DatetimeIndex(expected_features.index)
    full_features = build_features(pm, weather, include_targets=False)

    candidates = full_features.index[pm["pm25"].notna()]
    lag_cols = ["pm25_lag_1h", "pm25_lag_3h", "pm25_lag_6h", "pm25_lag_12h", "pm25_lag_24h", "pm25_lag_48h"]
    missing_lag = full_features.loc[candidates, lag_cols].isna().any(axis=1)
    source_start = pm.index.min()
    selected: list[pd.Timestamp] = []
    missing_lag_cases = list(candidates[missing_lag][:2])
    selected.extend(missing_lag_cases)

    # Include an incomplete 168-row window early in the cleaned series.
    early_candidates = candidates[candidates < source_start + pd.Timedelta(hours=168)]
    incomplete_at = None
    for ts in early_candidates:
        count = pm.loc[source_start:ts, "pm25"].notna().sum()
        if count >= 72:
            incomplete_at = ts
            selected.append(ts)
            break

    # A missing source reading is serialized as an omitted row in this case;
    # inference must reindex it back to NaN on the continuous hourly grid.
    gap_case_ts = None
    gap_candidates = candidates[full_features.loc[candidates, "pm25_roll_mean_168h"].notna()]
    for ts in gap_candidates:
        prior = pm.loc[ts - pd.Timedelta(hours=167):ts, "pm25"]
        if prior.isna().any():
            gap_case_ts = ts
            selected.append(ts)
            break

    remaining = max(0, case_count - len(selected))
    winter = candidates[candidates.month.isin([11, 12, 1, 2])]
    monsoon = candidates[candidates.month.isin([6, 7, 8, 9])]
    selected.extend(_pick_evenly(winter, remaining // 2))
    selected.extend(_pick_evenly(monsoon, remaining - remaining // 2))
    selected = list(dict.fromkeys(pd.Timestamp(x) for x in selected))[:case_count]
    if len(selected) < min(case_count, 12):
        raise ValueError(f"Only {len(selected)} usable timestamps found; expected at least 12")

    models = load_models()
    cases = []
    for i, ts in enumerate(selected):
        idx = pd.date_range(end=ts, periods=168, freq="h", name="timestamp")
        pm_window = pm[["pm25"]].reindex(idx)
        wx_window = weather.reindex(idx)[["era5_temp", "era5_rh", "era5_ws", "era5_wd", "era5_precip", "era5_pressure"]]
        case_kind = "seasonal"
        if ts in missing_lag_cases:
            case_kind = "missing_lags"
        if incomplete_at is not None and ts == incomplete_at:
            case_kind = "incomplete_168h_window"
        if gap_case_ts is not None and ts == gap_case_ts:
            gaps = pm_window.index[pm_window["pm25"].isna()]
            if len(gaps):
                case_kind = "hour_gap"
                pm_window = pm_window.drop(index=gaps[len(gaps) // 2])
        produced = forecast_at(pm_window, wx_window, ts, models=models)
        expected_row = full_features.loc[ts, FEATURE_COLS_A]
        saved_row = expected_features.loc[ts, FEATURE_COLS_A] if ts in expected_features.index else expected_row
        cases.append({
            "timestamp": ts.isoformat(),
            "case_kind": case_kind,
            "pm25": _as_records(pm_window),
            "weather": _as_records(wx_window),
            "expected_features": {k: (None if pd.isna(v) else float(v)) for k, v in saved_row.items()},
            "expected_forecasts": {
                h: {
                    key: (value.isoformat() if isinstance(value, pd.Timestamp) else value)
                    for key, value in forecast.items()
                    if key in {"point", "q10", "q90", "category", "could_reach_category"}
                }
                for h, forecast in produced["forecasts"].items()
            },
        })

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps({"source": "local owner data; do not commit", "cases": cases}, indent=2), encoding="utf-8")
    return output_path


def main() -> None:
    print(f"Wrote local parity fixture: {make_test_fixture()}")


if __name__ == "__main__":
    main()
