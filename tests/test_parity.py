import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.inference import forecast_at, load_models
from src.features.build_features import FEATURE_COLS_A, build_features

FIXTURE = Path(__file__).parent / "fixtures" / "parity_cases.json"


def _from_records(records):
    frame = pd.DataFrame(records)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    return frame.set_index("timestamp").sort_index()


def _assert_close(actual, expected, *, atol=1e-6):
    for key, value in expected.items():
        if value is None:
            assert pd.isna(actual[key]), key
        else:
            assert np.isclose(float(actual[key]), float(value), atol=atol), key


def test_training_inference_feature_and_prediction_parity():
    if not FIXTURE.exists():
        pytest.skip("Parity fixture absent. Owner: run `python -m src.data.make_test_fixture` after preparing CAMS-BD and Open-Meteo data.")
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    models = load_models()
    kinds = {case["case_kind"] for case in data["cases"]}
    assert {"missing_lags", "incomplete_168h_window", "hour_gap"}.issubset(kinds)
    for case in data["cases"]:
        now = pd.Timestamp(case["timestamp"])
        pm = _from_records(case["pm25"])[["pm25"]]
        weather = _from_records(case["weather"])[["era5_temp", "era5_rh", "era5_ws", "era5_wd", "era5_precip", "era5_pressure"]]
        features = build_features(pm.reindex(pd.date_range(end=now, periods=168, freq="h")), weather.reindex(pd.date_range(end=now, periods=168, freq="h")), include_targets=False)
        _assert_close(features.loc[now, FEATURE_COLS_A], case["expected_features"])
        actual = forecast_at(pm, weather, now, models=models)
        for horizon, expected in case["expected_forecasts"].items():
            result = actual["forecasts"][horizon]
            for key in ("point", "q10", "q90"):
                assert np.isclose(result[key], expected[key], atol=1e-5), (case["timestamp"], horizon, key)
            assert result["category"] == expected["category"]
            assert result["could_reach_category"] == expected["could_reach_category"]
