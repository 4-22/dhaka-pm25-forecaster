"""Fetch and parse US Embassy Dhaka (DK1010001) hourly PM2.5 from AirNowTech.

AirNowTech `.dat` timestamps are UTC hour-beginning. Datetimes passed to this
module may be naive only when their values represent UTC; aware datetimes are
converted to UTC before URL construction. Returned timestamps are naive
Asia/Dhaka hour-ending timestamps, matching CAMS-BD training data. The default
UTC offset is +7 hours and does not change model feature alignment.

Fetch statuses are `ok` (valid PM2.5), `no_reading` (HTTP 200, no valid target
reading), `not_published` (HTTP 404), and `error` (request failed). Callers may
persist `ok` and `no_reading` as completed observations. They must keep
`not_published` and `error` pending for a later fetch and must never convert
those outcomes to `no_reading`. `fetch_airnow_range` always fetches every
requested hour, so calling it again retries pending hours.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import time
from typing import Iterable

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter

AIRNOW_URL_TEMPLATE = (
    "https://s3-us-west-1.amazonaws.com/files.airnowtech.org/airnow/"
    "{year}/{ymd}/HourlyData_{ymdh}.dat"
)
US_EMBASSY_AQSID = "DK1010001"
TARGET_PARAMETER = "PM2.5"
EXPECTED_UNITS = "UG/M3"
MISSING_SENTINELS = {-999.0, -9999.0}
DEFAULT_UTC_OFFSET_HOURS = 7
AIRNOW_USER_AGENT = "DhakaPM25Forecaster/1.0 (AirNowTech hourly data client)"
DEFAULT_RETRIES = 3
DEFAULT_BACKOFF_SECONDS = 0.5


def _as_utc_naive(dt: datetime) -> datetime:
    """Interpret naive ``dt`` as UTC or convert an aware datetime to UTC."""
    if not isinstance(dt, datetime):
        raise TypeError("dt must be a datetime")
    if dt.tzinfo is None or dt.utcoffset() is None:
        # Naive datetimes are explicitly documented as UTC in this module API.
        return dt.replace(tzinfo=timezone.utc).replace(tzinfo=None)
    return dt.astimezone(timezone.utc).replace(tzinfo=None)


def _hour_utc(dt: datetime) -> datetime:
    return _as_utc_naive(dt).replace(minute=0, second=0, microsecond=0)


def build_airnow_url(dt_utc: datetime) -> str:
    """Return the AirNowTech URL for a UTC hour.

    Naive values are interpreted as UTC; timezone-aware values are converted
    to UTC before the URL date/hour is selected.
    """
    dt_utc = _hour_utc(dt_utc)
    return AIRNOW_URL_TEMPLATE.format(
        year=dt_utc.strftime("%Y"),
        ymd=dt_utc.strftime("%Y%m%d"),
        ymdh=dt_utc.strftime("%Y%m%d%H"),
    )


def parse_airnow_lines(
    lines: Iterable[str],
    aqsid: str = US_EMBASSY_AQSID,
    parameter: str = TARGET_PARAMETER,
) -> float:
    """Return the valid PM2.5 reading or NaN when no valid row is present."""
    for line in lines:
        if not line or line.startswith("#"):
            continue
        parts = line.split("|")
        if len(parts) < 8:
            continue
        if parts[2].strip() != aqsid or parts[5].strip() != parameter:
            continue
        if parts[6].strip().upper() != EXPECTED_UNITS:
            continue
        try:
            val = float(parts[7].strip())
        except (ValueError, TypeError):
            return float("nan")
        if not np.isfinite(val) or val in MISSING_SENTINELS or val < 0.0 or val > 1000.0:
            return float("nan")
        return val
    return float("nan")


def _dhaka_timestamp(dt_utc: datetime, utc_offset_hours: int) -> pd.Timestamp:
    dt_utc = _hour_utc(dt_utc)
    # Intentionally timezone-naive: this is the project's Asia/Dhaka local
    # hour-ending convention, matching the index used for model training.
    return pd.Timestamp(dt_utc + timedelta(hours=utc_offset_hours))


def fetch_airnow_hour(
    dt_utc: datetime,
    utc_offset_hours: int = DEFAULT_UTC_OFFSET_HOURS,
    timeout: int | float = 15,
    *,
    session: requests.Session | None = None,
    retries: int = DEFAULT_RETRIES,
    backoff_seconds: float = DEFAULT_BACKOFF_SECONDS,
) -> tuple[pd.Timestamp, float, str]:
    """Fetch one UTC hour and return ``(naive Dhaka timestamp, pm25, status)``.

    Retries timeouts, connection failures, and HTTP 5xx responses with
    exponential backoff. HTTP 404 is returned immediately as `not_published`.
    Supply a shared Session when fetching a range; otherwise this call owns a
    temporary Session.
    """
    if not isinstance(utc_offset_hours, int):
        raise TypeError("utc_offset_hours must be an integer")
    if retries < 0:
        raise ValueError("retries must be zero or greater")
    ts = _dhaka_timestamp(dt_utc, utc_offset_hours)
    url = build_airnow_url(dt_utc)
    owns_session = session is None
    client = session or requests.Session()
    if owns_session or client.headers.get("User-Agent") != AIRNOW_USER_AGENT:
        client.headers.update({"User-Agent": AIRNOW_USER_AGENT})

    try:
        for attempt in range(retries + 1):
            try:
                response = client.get(url, timeout=timeout)
            except (requests.Timeout, requests.ConnectionError):
                if attempt < retries:
                    time.sleep(backoff_seconds * (2**attempt))
                    continue
                return ts, float("nan"), "error"
            except requests.RequestException:
                return ts, float("nan"), "error"

            if response.status_code == 404:
                return ts, float("nan"), "not_published"
            if 500 <= response.status_code <= 599:
                if attempt < retries:
                    time.sleep(backoff_seconds * (2**attempt))
                    continue
                return ts, float("nan"), "error"
            if response.status_code != 200:
                return ts, float("nan"), "error"

            value = parse_airnow_lines(response.text.splitlines())
            if pd.isna(value):
                return ts, float("nan"), "no_reading"
            return ts, float(value), "ok"
    finally:
        if owns_session:
            client.close()
    return ts, float("nan"), "error"


def fetch_airnow_range(
    start_utc: datetime,
    end_utc: datetime,
    utc_offset_hours: int = DEFAULT_UTC_OFFSET_HOURS,
    max_workers: int = 16,
    timeout: int | float = 15,
    *,
    retries: int = DEFAULT_RETRIES,
    backoff_seconds: float = DEFAULT_BACKOFF_SECONDS,
) -> pd.DataFrame:
    """Fetch inclusive UTC hours into a frame indexed by naive Dhaka time.

    A single configured requests.Session is reused for all requests in this
    range, with connection pools sized to ``max_workers``. Every requested
    hour is fetched on each call; use :func:`airnow_hours_needed` when the
    caller needs retry-age and permanent-gap handling.
    """
    start = _hour_utc(start_utc)
    end = _hour_utc(end_utc)
    if end < start:
        raise ValueError("end_utc must be on or after start_utc")
    if max_workers < 1:
        raise ValueError("max_workers must be at least 1")

    hours = []
    cur = start
    while cur <= end:
        hours.append(cur)
        cur += timedelta(hours=1)

    return fetch_airnow_hours(
        hours,
        utc_offset_hours=utc_offset_hours,
        max_workers=max_workers,
        timeout=timeout,
        retries=retries,
        backoff_seconds=backoff_seconds,
    )


def fetch_airnow_hours(
    hours_utc: Iterable[datetime],
    utc_offset_hours: int = DEFAULT_UTC_OFFSET_HOURS,
    max_workers: int = 16,
    timeout: int | float = 15,
    *,
    retries: int = DEFAULT_RETRIES,
    backoff_seconds: float = DEFAULT_BACKOFF_SECONDS,
) -> pd.DataFrame:
    """Fetch an arbitrary iterable of UTC hours into a Dhaka-indexed frame."""
    if max_workers < 1:
        raise ValueError("max_workers must be at least 1")
    if not isinstance(utc_offset_hours, int):
        raise TypeError("utc_offset_hours must be an integer")
    hours = list(dict.fromkeys(_hour_utc(dt) for dt in hours_utc))
    if not hours:
        empty = pd.DataFrame(columns=["pm25", "status", "data_type"])
        empty.index = pd.DatetimeIndex([], name="timestamp")
        return empty

    with requests.Session() as session:
        session.headers.update({"User-Agent": AIRNOW_USER_AGENT})
        adapter = HTTPAdapter(
            pool_connections=max_workers,
            pool_maxsize=max_workers,
        )
        session.mount("https://", adapter)
        session.mount("http://", adapter)

        def _fetch(dt: datetime) -> tuple[pd.Timestamp, float, str]:
            return fetch_airnow_hour(
                dt,
                utc_offset_hours=utc_offset_hours,
                timeout=timeout,
                session=session,
                retries=retries,
                backoff_seconds=backoff_seconds,
            )

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            records = list(pool.map(_fetch, hours))

    df = pd.DataFrame(records, columns=["timestamp", "pm25", "status"])
    df = df.set_index("timestamp").sort_index()
    df["data_type"] = "MEASURED_AIRNOW_US_EMBASSY_DHAKA"
    return df


def airnow_hours_needed(
    existing_results: pd.DataFrame,
    start_utc: datetime,
    end_utc: datetime,
    *,
    now_utc: datetime | None = None,
    utc_offset_hours: int = DEFAULT_UTC_OFFSET_HOURS,
    retry_window: timedelta = timedelta(hours=12),
) -> list[datetime]:
    """Select missing or recently pending UTC hours in an inclusive target window.

    ``existing_results`` must use naive Asia/Dhaka timestamps and contain a
    `status` column. Missing timestamps are returned. `ok`, `no_reading`, and
    `unavailable` rows are never selected. `not_published` / `error` rows are
    selected only while their UTC hour is younger than ``retry_window``. Old
    `not_published` rows are marked `unavailable` in ``existing_results`` and
    become permanent gaps. Old `error` rows are left as `error` but not retried.

    Naive datetime arguments are interpreted as UTC. ``now_utc`` is injectable
    for deterministic callers and tests; by default the current UTC time is
    used.
    """
    if "status" not in existing_results.columns:
        raise ValueError("AirNow results must include a status column")
    if not isinstance(utc_offset_hours, int):
        raise TypeError("utc_offset_hours must be an integer")
    if retry_window < timedelta(0):
        raise ValueError("retry_window must be zero or greater")

    start = _hour_utc(start_utc)
    end = _hour_utc(end_utc)
    if end < start:
        raise ValueError("end_utc must be on or after start_utc")
    now = _as_utc_naive(now_utc or datetime.now(timezone.utc))
    needed: list[datetime] = []
    hour = start
    while hour <= end:
        local_ts = _dhaka_timestamp(hour, utc_offset_hours)
        if local_ts not in existing_results.index:
            needed.append(hour)
        else:
            status = existing_results.at[local_ts, "status"]
            age = now - hour
            is_recent = age < retry_window
            if status in {"ok", "no_reading", "unavailable"}:
                pass
            elif status in {"not_published", "error"} and is_recent:
                needed.append(hour)
            elif status == "not_published":
                existing_results.loc[local_ts, "status"] = "unavailable"
            elif status != "error":
                needed.append(hour)
        hour += timedelta(hours=1)
    return needed


def retryable_airnow_hours(df: pd.DataFrame) -> pd.DatetimeIndex:
    """Return timestamps that should be retried on the next update cycle."""
    if "status" not in df.columns:
        raise ValueError("AirNow results must include a status column")
    return pd.DatetimeIndex(df.index[df["status"].isin(["not_published", "error"])])


def retry_airnow_results(
    previous_results: pd.DataFrame,
    utc_offset_hours: int = DEFAULT_UTC_OFFSET_HOURS,
    max_workers: int = 16,
    timeout: int | float = 15,
    *,
    now_utc: datetime | None = None,
    retries: int = DEFAULT_RETRIES,
    backoff_seconds: float = DEFAULT_BACKOFF_SECONDS,
) -> pd.DataFrame:
    """Re-fetch only prior `not_published` / `error` rows for an update job/app.

    ``previous_results`` is indexed by the module's naive Dhaka timestamps.
    Merge the returned rows by timestamp into the stored data while retaining
    their returned statuses; transient failures must remain pending.
    """
    if not isinstance(utc_offset_hours, int):
        raise TypeError("utc_offset_hours must be an integer")
    if "status" not in previous_results.columns:
        raise ValueError("AirNow results must include a status column")
    now = _as_utc_naive(now_utc or datetime.now(timezone.utc))
    pending_local = retryable_airnow_hours(previous_results)
    recent_local = []
    for local_ts in pending_local:
        hour_utc = _hour_utc(local_ts.to_pydatetime() - timedelta(hours=utc_offset_hours))
        if now - hour_utc < timedelta(hours=12):
            recent_local.append(hour_utc)
        elif previous_results.at[local_ts, "status"] == "not_published":
            previous_results.loc[local_ts, "status"] = "unavailable"
    return fetch_airnow_hours(
        recent_local,
        utc_offset_hours=utc_offset_hours,
        max_workers=max_workers,
        timeout=timeout,
        retries=retries,
        backoff_seconds=backoff_seconds,
    )
