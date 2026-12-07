"""Update the compact AirNowTech live-data cache used by the app."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path

import pandas as pd

from src.config import ROOT_DIR
from src.data.airnow import DEFAULT_UTC_OFFSET_HOURS, airnow_hours_needed, fetch_airnow_hours

DEFAULT_OUTPUT = ROOT_DIR / "app" / "data" / "recent_pm25.csv"
MAX_HOURS = 400
COLUMNS = ["pm25", "status", "data_type"]


def _as_utc_naive(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        return value
    return value.astimezone(timezone.utc).replace(tzinfo=None)


def empty_recent_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=COLUMNS, index=pd.DatetimeIndex([], name="timestamp"))


def read_recent_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return empty_recent_frame()
    frame = pd.read_csv(path, parse_dates=["timestamp"])
    if not {"timestamp", "pm25", "status"}.issubset(frame.columns):
        raise ValueError("recent PM2.5 CSV must contain timestamp, pm25, and status columns")
    frame["pm25"] = pd.to_numeric(frame["pm25"], errors="coerce")
    frame = frame.set_index("timestamp").sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    if "data_type" not in frame:
        frame["data_type"] = "MEASURED_AIRNOW_US_EMBASSY_DHAKA"
    frame.index.name = "timestamp"
    return frame[COLUMNS]


def merge_recent_results(
    existing: pd.DataFrame,
    fetched: pd.DataFrame,
    aged_statuses: pd.DataFrame | None = None,
    *,
    max_hours: int = MAX_HOURS,
) -> pd.DataFrame:
    """Append fetched statuses, de-duplicate timestamps, and keep the newest window."""
    if max_hours < 1:
        raise ValueError("max_hours must be positive")
    base = (aged_statuses if aged_statuses is not None else existing).copy()
    for col in COLUMNS:
        if col not in base:
            base[col] = pd.NA if col == "pm25" else "MEASURED_AIRNOW_US_EMBASSY_DHAKA"
    if not fetched.empty:
        add = fetched.copy()
        for col in COLUMNS:
            if col not in add:
                add[col] = pd.NA if col == "pm25" else "MEASURED_AIRNOW_US_EMBASSY_DHAKA"
        base = pd.concat([base[COLUMNS], add[COLUMNS]], axis=0)
    base = base.sort_index()
    base = base[~base.index.duplicated(keep="last")]
    base = base.iloc[-max_hours:]
    base.index.name = "timestamp"
    return base[COLUMNS]


def update_recent_pm25(
    output_path: Path = DEFAULT_OUTPUT,
    *,
    now: datetime | None = None,
    lookback_hours: int = MAX_HOURS,
    fetcher=fetch_airnow_hours,
    max_workers: int = 16,
    timeout: float = 15,
) -> pd.DataFrame:
    """Fetch only missing/retryable hours, persist status, and cap the CSV window."""
    if not 1 <= lookback_hours <= MAX_HOURS:
        raise ValueError(f"lookback_hours must be between 1 and {MAX_HOURS}")
    now_utc = _as_utc_naive(now or datetime.now(timezone.utc))
    end_utc = now_utc.replace(minute=0, second=0, microsecond=0)
    start_utc = end_utc - timedelta(hours=lookback_hours - 1)

    existing = read_recent_csv(Path(output_path))
    needed, aged = airnow_hours_needed(
        existing,
        start_utc,
        end_utc,
        now=now_utc,
        utc_offset_hours=DEFAULT_UTC_OFFSET_HOURS,
    )
    fetched = fetcher(
        needed,
        utc_offset_hours=DEFAULT_UTC_OFFSET_HOURS,
        max_workers=max_workers,
        timeout=timeout,
    ) if needed else empty_recent_frame()
    result = merge_recent_results(existing, fetched, aged, max_hours=lookback_hours)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    result.reset_index().to_csv(temporary, index=False)
    os.replace(temporary, output_path)
    print(f"Saved {len(result)} AirNow hours to {output_path}; fetched {len(needed)} missing/retryable hours.")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_OUTPUT, help="recent_pm25.csv output path")
    parser.add_argument("--lookback-hours", type=int, default=MAX_HOURS)
    args = parser.parse_args()
    update_recent_pm25(args.csv, lookback_hours=args.lookback_hours)


if __name__ == "__main__":
    main()
