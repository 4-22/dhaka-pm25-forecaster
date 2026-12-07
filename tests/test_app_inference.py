import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.data_sources import (
    OPENMETEO_FORECAST_URL,
    empty_weather,
    freshness_state,
    latest_valid_reading,
    load_pm25_with_fallbacks,
    openmeteo_request_params,
    parse_openmeteo_payload,
    parse_recent_pm25_csv,
)
from app.inference import ModelBundle, forecast_at, hourly_input_grid
from src.config import EPA_PM25_CATEGORIES
from src.features.build_features import FEATURE_COLS_A, pm25_to_epa_category

FIXTURES = Path(__file__).parent / "fixtures"


class FixedModel:
    def __init__(self, value):
        self.value = value

    def predict(self, frame):
        return np.array([self.value] * len(frame))


def test_openmeteo_response_uses_hour_ending_plus_one_alignment():
    payload = json.loads((FIXTURES / "openmeteo_forecast_sample.json").read_text(encoding="utf-8"))
    parsed = parse_openmeteo_payload(payload)
    assert list(parsed.index) == list(pd.date_range("2024-01-10 01:00", periods=3, freq="h"))
    assert parsed.loc["2024-01-10 01:00", "era5_temp"] == 18.2
    assert parsed.loc["2024-01-10 01:00", "era5_ws"] == 1.6
    assert parsed.loc["2024-01-10 03:00", "era5_pressure"] == 1012.6


def test_openmeteo_parameters_match_training_units_and_include_history():
    params = openmeteo_request_params()
    assert OPENMETEO_FORECAST_URL.endswith("/v1/forecast")
    assert params["past_days"] >= 2
    assert params["timezone"] == "Asia/Dhaka"
    assert params["wind_speed_unit"] == "ms"
    assert set(params["hourly"].split(",")) == {
        "temperature_2m", "relative_humidity_2m", "wind_speed_10m",
        "wind_direction_10m", "precipitation", "surface_pressure",
    }


@pytest.mark.parametrize(
    ("value", "expected"),
    [(9.0, "Good"), (9.1, "Moderate"), (35.5, "Unhealthy for Sensitive Groups"),
     (55.5, "Unhealthy"), (125.5, "Very Unhealthy"), (225.5, "Hazardous")],
)
def test_epa_category_thresholds_use_shared_function(value, expected):
    assert pm25_to_epa_category(value)[0] == expected


def test_every_configured_epa_category_has_a_reachable_lower_boundary():
    for name, lower, _, _, _ in EPA_PM25_CATEGORIES:
        assert pm25_to_epa_category(lower)[0] == name


def test_freshness_thresholds():
    assert freshness_state(6) == "fresh"
    assert freshness_state(6.1) == "delayed"
    assert freshness_state(24) == "delayed"
    assert freshness_state(24.1) == "stale"


def test_recent_live_csv_parsing_deduplicates_and_keeps_statuses():
    text = "timestamp,pm25,status,data_type\n2026-12-01 10:00,48,ok,MEASURED\n2026-12-01 10:00,49,ok,MEASURED\n2026-12-01 11:00,,no_reading,MEASURED\n"
    parsed = parse_recent_pm25_csv(text)
    assert len(parsed) == 2
    assert parsed.iloc[0]["pm25"] == 49
    assert pd.isna(parsed.iloc[1]["pm25"])
    assert parsed.iloc[1]["status"] == "no_reading"


def test_full_pm_api_outage_falls_back_to_demo_with_visible_reason():
    now = pd.Timestamp("2026-12-01 12:00")
    def fail():
        raise OSError("offline")
    demo = pd.DataFrame(
        {"pm25": [42.0], "status": ["demo"]},
        index=pd.DatetimeIndex([now], name="timestamp"),
    )
    frame, meta = load_pm25_with_fallbacks(
        now,
        csv_loader=fail,
        direct_loader=fail,
        demo_loader=lambda timestamp: (demo, "synthetic demo fixture"),
    )
    assert meta["is_demo"] is True
    assert meta["source"] == "synthetic demo fixture"
    assert latest_valid_reading(frame) == (now, 42.0)
    assert any("Live CSV unavailable" in item for item in meta["warnings"])
    assert any("Direct AirNow unavailable" in item for item in meta["warnings"])


def _bundle(point=100.0, q10=40.0, q90=35.0, delta=2.0):
    return ModelBundle(
        point={24: FixedModel(point), 48: FixedModel(point)},
        q10={24: FixedModel(q10), 48: FixedModel(q10)},
        q90={24: FixedModel(q90), 48: FixedModel(q90)},
        deltas={24: delta, 48: delta},
    )


def _recent_inputs(now):
    index = pd.date_range(end=now, periods=168, freq="h", name="timestamp")
    pm = pd.DataFrame({"pm25": np.linspace(40, 70, len(index))}, index=index)
    weather = pd.DataFrame({
        "era5_temp": 20.0, "era5_rh": 70.0, "era5_ws": 1.5,
        "era5_wd": 270.0, "era5_precip": 0.0, "era5_pressure": 1010.0,
    }, index=index)
    return pm, weather


def test_hourly_grid_reindexes_gaps_and_discards_future_rows():
    now = pd.Timestamp("2026-12-01 12:00")
    pm, weather = _recent_inputs(now)
    gap = now - pd.Timedelta(hours=9)
    pm = pm.drop(index=gap)
    pm.loc[now + pd.Timedelta(hours=1)] = 99999
    weather.loc[now + pd.Timedelta(hours=1)] = 99999
    pm_grid, weather_grid = hourly_input_grid(pm, weather, now)
    assert len(pm_grid) == 168
    assert pm_grid.index.equals(weather_grid.index)
    assert pd.isna(pm_grid.loc[gap, "pm25"])
    assert pm_grid.index.max() == now
    assert 99999 not in pm_grid["pm25"].values


def test_adjusted_quantiles_are_sorted_clipped_and_contain_headline():
    now = pd.Timestamp("2026-12-01 12:00")
    pm, weather = _recent_inputs(now)
    result = forecast_at(pm, weather, now, models=_bundle())
    for forecast in result["forecasts"].values():
        assert forecast["q10"] <= forecast["q90"]
        assert forecast["q10"] <= forecast["point"] <= forecast["q90"]
        assert forecast["q10"] >= 0
        assert forecast["q90"] >= 0
    assert result["forecasts"]["24h"]["q10"] == 37
    assert result["forecasts"]["24h"]["q90"] == 38
    assert result["forecasts"]["24h"]["point"] == 38


def test_forecast_handles_completely_missing_weather():
    now = pd.Timestamp("2026-12-01 12:00")
    pm, _ = _recent_inputs(now)
    result = forecast_at(pm, empty_weather(), now, models=_bundle())
    assert set(result["forecasts"]) == {"24h", "48h"}
    assert "Weather is unavailable at the latest PM2.5 hour." in result["warnings"]
    assert all(pd.isna(result["features"].iloc[0][name]) for name in FEATURE_COLS_A if name.startswith("era5_"))


def test_forecast_is_not_affected_by_future_input_rows():
    now = pd.Timestamp("2026-12-01 12:00")
    pm, weather = _recent_inputs(now)
    baseline = forecast_at(pm, weather, now, models=_bundle(point=25, q10=10, q90=45))
    future = now + pd.Timedelta(hours=1)
    pm.loc[future] = 1e6
    weather.loc[future] = 1e6
    after_future = forecast_at(pm, weather, now, models=_bundle(point=25, q10=10, q90=45))
    assert baseline["features"].equals(after_future["features"])
    assert baseline["forecasts"] == after_future["forecasts"]
    assert list(after_future["features"].columns) == FEATURE_COLS_A
