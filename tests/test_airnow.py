from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, call

import numpy as np
import pandas as pd
import pytest
import requests

from src.data.airnow import (
    AIRNOW_USER_AGENT,
    airnow_hours_needed,
    build_airnow_url,
    fetch_airnow_hour,
    fetch_airnow_hours,
    fetch_airnow_range,
    parse_airnow_lines,
    retry_airnow_results,
    retryable_airnow_hours,
)

FIXTURE = Path(__file__).parent / "fixtures" / "airnow_sample_2024011000.dat"


@pytest.fixture
def sample_lines():
    return FIXTURE.read_text(encoding="utf-8").splitlines()


def test_valid_station_row_parses(sample_lines):
    assert parse_airnow_lines(sample_lines) == 185.0


@pytest.mark.parametrize(
    "replacement",
    [
        "01/10/24|00:00|OTHER001|Dhaka|6|PM2.5|UG/M3|185|source",
        "01/10/24|00:00|DK1010001|Dhaka|6|OZONE|UG/M3|185|source",
        "01/10/24|00:00|DK1010001|Dhaka|6|PM2.5|PPB|185|source",
        "01/10/24|00:00|DK1010001|Dhaka|6|PM2.5|UG/M3|-999|source",
        "01/10/24|00:00|DK1010001|Dhaka|6|PM2.5|UG/M3|-1|source",
        "01/10/24|00:00|DK1010001|Dhaka|6|PM2.5|UG/M3|1000.1|source",
        "01/10/24|00:00|DK1010001|Dhaka|6|PM2.5|UG/M3|broken|source",
    ],
    ids=["wrong-station", "wrong-parameter", "wrong-units", "sentinel", "negative", "too-large", "malformed"],
)
def test_invalid_or_nonmatching_station_rows_parse_as_nan(replacement):
    assert np.isnan(parse_airnow_lines([replacement]))


def test_build_url_normalizes_aware_datetime_to_utc():
    utc = datetime(2024, 1, 10, 0, tzinfo=timezone.utc)
    other_zone = datetime(2024, 1, 10, 6, tzinfo=timezone(timedelta(hours=6)))
    assert build_airnow_url(other_zone) == build_airnow_url(utc)


def test_utc_hour_maps_to_naive_dhaka_hour_ending(sample_lines, monkeypatch):
    response = MagicMock(status_code=200, text="\n".join(sample_lines))
    session = MagicMock()
    session.get.return_value = response

    timestamp, value, status = fetch_airnow_hour(
        datetime(2024, 1, 10, 0), session=session, retries=0
    )

    assert timestamp == pd.Timestamp("2024-01-10 07:00")
    assert timestamp.tzinfo is None
    assert value == 185.0
    assert status == "ok"


def test_http_404_is_not_published_and_not_retried(monkeypatch):
    session = MagicMock()
    session.get.return_value = MagicMock(status_code=404, text="")
    sleep = MagicMock()
    monkeypatch.setattr("time.sleep", sleep)

    timestamp, value, status = fetch_airnow_hour(
        datetime(2024, 1, 10), session=session, retries=3
    )

    assert timestamp == pd.Timestamp("2024-01-10 07:00")
    assert np.isnan(value)
    assert status == "not_published"
    session.get.assert_called_once()
    sleep.assert_not_called()


def test_http_200_without_a_valid_row_is_no_reading():
    session = MagicMock()
    session.get.return_value = MagicMock(status_code=200, text="")
    _, value, status = fetch_airnow_hour(datetime(2024, 1, 10), session=session, retries=0)
    assert np.isnan(value)
    assert status == "no_reading"


def test_timeout_and_5xx_retry_with_exponential_backoff(monkeypatch):
    session = MagicMock()
    session.get.side_effect = [
        requests.Timeout("slow"),
        MagicMock(status_code=503, text=""),
        MagicMock(status_code=200, text=FIXTURE.read_text(encoding="utf-8")),
    ]
    sleep = MagicMock()
    monkeypatch.setattr("time.sleep", sleep)

    _, value, status = fetch_airnow_hour(
        datetime(2024, 1, 10), session=session, retries=2, backoff_seconds=0.25
    )

    assert status == "ok"
    assert value == 185.0
    assert session.get.call_count == 3
    assert sleep.call_args_list == [call(0.25), call(0.5)]


def test_range_returns_status_column_and_one_configured_session(monkeypatch):
    session = MagicMock()
    session.get.side_effect = [
        MagicMock(status_code=404, text=""),
        MagicMock(status_code=200, text=""),
    ]
    session_factory = MagicMock()
    session_factory.return_value.__enter__.return_value = session
    monkeypatch.setattr("src.data.airnow.requests.Session", session_factory)

    df = fetch_airnow_range(
        datetime(2024, 1, 10), datetime(2024, 1, 10, 1), max_workers=1, retries=0
    )

    assert list(df.columns) == ["pm25", "status", "data_type"]
    assert list(df["status"]) == ["not_published", "no_reading"]
    assert df.index.equals(pd.DatetimeIndex(["2024-01-10 07:00", "2024-01-10 08:00"]))
    session_factory.assert_called_once_with()
    assert session.headers.update.call_args.args[0]["User-Agent"] == AIRNOW_USER_AGENT
    assert session.mount.call_count == 2


def test_arbitrary_hours_and_adapter_pool_sizes(monkeypatch):
    session = requests.Session()
    session.get = MagicMock(return_value=MagicMock(status_code=404, text=""))
    monkeypatch.setattr("src.data.airnow.requests.Session", lambda: session)

    result = fetch_airnow_hours(
        [datetime(2024, 1, 10, 3), datetime(2024, 1, 10, 0)],
        max_workers=4,
        retries=0,
    )

    assert list(result.index) == [
        pd.Timestamp("2024-01-10 07:00"),
        pd.Timestamp("2024-01-10 10:00"),
    ]
    for prefix in ("https://", "http://"):
        adapter = session.adapters[prefix]
        assert adapter._pool_connections == 4
        assert adapter._pool_maxsize == 4


def test_retryable_hours_include_only_not_published_and_error():
    idx = pd.date_range("2024-01-10", periods=4, freq="h")
    df = pd.DataFrame(
        {"status": ["ok", "no_reading", "not_published", "error"]}, index=idx
    )
    assert list(retryable_airnow_hours(df)) == list(idx[2:])


def test_retry_update_refetches_only_pending_hours(monkeypatch):
    idx = pd.date_range("2024-01-10 07:00", periods=4, freq="h")
    previous = pd.DataFrame(
        {"pm25": [185.0, np.nan, np.nan, np.nan], "status": ["ok", "no_reading", "not_published", "error"]},
        index=idx,
    )
    session = MagicMock()
    session.get.side_effect = [
        MagicMock(status_code=404, text=""),
        MagicMock(status_code=200, text=""),
    ]
    session_factory = MagicMock()
    session_factory.return_value.__enter__.return_value = session
    monkeypatch.setattr("src.data.airnow.requests.Session", session_factory)

    retried = retry_airnow_results(
        previous, max_workers=1, retries=0, now_utc=datetime(2024, 1, 10, 10)
    )

    assert list(retried.index) == list(idx[2:])
    assert list(retried["status"]) == ["not_published", "no_reading"]
    assert session.get.call_count == 2


def test_airnow_window_selector_handles_missing_retryable_and_permanent_gaps():
    start = datetime(2024, 1, 1, 0)
    local_idx = pd.date_range("2024-01-01 07:00", periods=7, freq="h")
    existing = pd.DataFrame(
        {
            "status": [
                "not_published",  # 14h old: becomes unavailable
                "error",          # 13h old: no longer retried
                "ok",             # never retried
                "no_reading",     # never retried
                "not_published",  # 10h old: retry
                "error",          # 9h old: retry
                "unavailable",    # permanent gap: never retried
            ]
        },
        index=local_idx,
    )

    needed = airnow_hours_needed(
        existing,
        start,
        datetime(2024, 1, 1, 7),
        now_utc=datetime(2024, 1, 1, 14),
    )

    assert needed == [
        datetime(2024, 1, 1, 4),
        datetime(2024, 1, 1, 5),
        datetime(2024, 1, 1, 7),  # missing from existing results
    ]
    assert existing.iloc[0]["status"] == "unavailable"
    assert existing.iloc[1]["status"] == "error"
