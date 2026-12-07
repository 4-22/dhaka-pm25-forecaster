"""Build small, derived history tables and a recent demo sample for the app.

The owner runs this after producing ``data/processed/darussalam_hourly_clean.parquet``.
Generated CSVs stay local/ignored because they contain measurements derived from
the full CAMS-BD source; the UI has an explicitly synthetic fallback meanwhile.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import PROCESSED_DIR, ROOT_DIR
from src.features.build_features import get_season_name

DEFAULT_INPUT = PROCESSED_DIR / "darussalam_hourly_clean.parquet"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "app" / "data"


def _write(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False)


def make_app_data(input_path: Path = DEFAULT_INPUT, output_dir: Path = DEFAULT_OUTPUT_DIR) -> dict[str, Path]:
    source = pd.read_parquet(input_path)
    if "pm25" not in source:
        raise ValueError(f"Expected pm25 column in {input_path}")
    if not isinstance(source.index, pd.DatetimeIndex):
        if "timestamp" not in source:
            raise ValueError("Processed CAMS-BD parquet needs a timestamp index or column")
        source = source.set_index(pd.to_datetime(source["timestamp"])).drop(columns="timestamp")
    source = source.sort_index()
    series = pd.to_numeric(source["pm25"], errors="coerce")
    output_dir.mkdir(parents=True, exist_ok=True)

    daily = series.resample("D").mean().rename("pm25").dropna().rename_axis("timestamp").reset_index()
    month_num = series.groupby(series.index.month).mean().rename("pm25").rename_axis("month").reset_index()
    month_num["month_name"] = pd.to_datetime(month_num["month"], format="%m").dt.month_name()
    season_group = series.groupby([get_season_name(int(month)) for month in series.index.month]).mean()
    seasonal = season_group.rename("pm25").rename_axis("season").reset_index()
    diurnal = series.groupby(series.index.hour).mean().rename("pm25").rename_axis("hour").reset_index()
    demo = source[["pm25"]].tail(168).reset_index(names="timestamp")
    demo["source"] = "MEASURED CAMS-BD Darussalam; demo input, not live air quality"

    frames = {
        "history_daily.csv": daily,
        "history_monthly.csv": month_num,
        "history_seasonal.csv": seasonal,
        "history_diurnal.csv": diurnal,
        "demo_recent.csv": demo,
    }
    outputs = {}
    for name, frame in frames.items():
        path = output_dir / name
        _write(frame, path)
        outputs[name] = path
    return outputs


def main() -> None:
    for name, path in make_app_data().items():
        print(f"Wrote {name}: {path}")


if __name__ == "__main__":
    main()
