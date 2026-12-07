from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.update_recent_pm25 import merge_recent_results, update_recent_pm25
from src.data.airnow import parse_airnow_lines

FIXTURE = Path(__file__).parent / "fixtures" / "airnow_sample_2024011000.dat"


def test_merge_recent_results_deduplicates_preferring_new_status_and_caps_window():
    idx = pd.date_range("2024-01-01", periods=6, freq="h", name="timestamp")
    existing = pd.DataFrame({
        "pm25": [1, 2, 3, 4, 5, 6], "status": ["ok"] * 6,
        "data_type": ["MEASURED"] * 6,
    }, index=idx)
    fetched = pd.DataFrame({
        "pm25": [22, np.nan], "status": ["ok", "no_reading"],
        "data_type": ["MEASURED"] * 2,
        }, index=pd.DatetimeIndex([idx[3], idx[-1] + pd.Timedelta(hours=1)], name="timestamp"))
    merged = merge_recent_results(existing, fetched, max_hours=4)
    assert len(merged) == 4
    assert merged.index[-1] == idx[-1] + pd.Timedelta(hours=1)
    assert merged.loc[idx[3], "pm25"] == 22
    assert merged.iloc[-1]["status"] == "no_reading"


def test_update_script_fetches_only_needed_hours_and_persists_statuses(tmp_path):
    output = tmp_path / "recent_pm25.csv"
    now = datetime(2024, 1, 10, 10, tzinfo=timezone.utc)
    local_times = pd.date_range("2024-01-10 08:00", periods=10, freq="h", name="timestamp")
    statuses = ["ok"] * 10
    statuses[1] = "not_published"
    values = [55.0] * 10
    values[1] = np.nan
    pd.DataFrame({
        "timestamp": local_times,
        "pm25": values,
        "status": statuses,
        "data_type": ["MEASURED"] * 10,
    }).to_csv(output, index=False)
    captured = {}

    def fake_fetcher(hours, **kwargs):
        captured["hours"] = list(hours)
        captured["kwargs"] = kwargs
        return pd.DataFrame(
            {"pm25": [61], "status": ["ok"], "data_type": ["MEASURED"]},
            index=pd.DatetimeIndex(["2024-01-10 09:00"], name="timestamp"),
        )

    result = update_recent_pm25(
        output, now=now, lookback_hours=10, fetcher=fake_fetcher, max_workers=2
    )
    assert captured["hours"] == [datetime(2024, 1, 10, 2)]
    assert result.loc["2024-01-10 09:00", "pm25"] == 61
    assert result.loc["2024-01-10 10:00", "status"] == "ok"
    saved = pd.read_csv(output, parse_dates=["timestamp"])
    assert saved.iloc[-2]["status"] == "ok"
    assert len(saved) <= 10


def test_update_script_accepts_reading_from_airnow_fixture(tmp_path):
    output = tmp_path / "recent_pm25.csv"
    now = datetime(2024, 1, 10, 0, tzinfo=timezone.utc)
    sample = parse_airnow_lines(FIXTURE.read_text(encoding="utf-8").splitlines())
    assert sample == 185.0

    def fixture_fetcher(hours, **kwargs):
        assert hours == [datetime(2024, 1, 10, 0)]
        return pd.DataFrame(
            {"pm25": [sample], "status": ["ok"], "data_type": ["MEASURED_AIRNOW_US_EMBASSY_DHAKA"]},
            index=pd.DatetimeIndex(["2024-01-10 07:00"], name="timestamp"),
        )

    result = update_recent_pm25(output, now=now, lookback_hours=1, fetcher=fixture_fetcher)
    assert result.loc["2024-01-10 07:00", "pm25"] == 185.0
