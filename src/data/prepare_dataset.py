"""Run the full Phase 1 pipeline: raw Excel + Open-Meteo ERA5 -> feature parquet."""

from __future__ import annotations

import os
import pandas as pd

from src.config import PROCESSED_DIR
from src.data.clean_cams import run_clean_pipeline
from src.features.build_features import (
    FEATURE_COLS_A,
    assign_time_split,
    build_features,
    get_feature_cols,
)


def main() -> None:
    clean_path = PROCESSED_DIR / "darussalam_hourly_clean.parquet"
    era5_path = PROCESSED_DIR / "openmeteo_era5_darussalam.parquet"
    feat_path = PROCESSED_DIR / "darussalam_features.parquet"

    if clean_path.exists():
        df_clean = pd.read_parquet(clean_path)
    else:
        df_clean = run_clean_pipeline(output_path=clean_path)

    df_era5 = pd.read_parquet(era5_path)
    df_feat = build_features(df_clean, df_era5, include_targets=True)
    df_feat["split"] = assign_time_split(df_feat)

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    df_feat.to_parquet(feat_path)

    print(f"Saved {feat_path}: {len(df_feat):,} rows")
    print(f"  Set A features: {len(FEATURE_COLS_A)} | Set B features (24h/48h): {len(get_feature_cols('B', 24))}")
    for sp in ("train", "val", "test", "purge"):
        sub = df_feat[df_feat["split"] == sp]
        print(f"  {sp:5s}: total={len(sub):6,} | valid_t24={sub['target_pm25_24h'].notna().sum():6,} | valid_t48={sub['target_pm25_48h'].notna().sum():6,}")


if __name__ == "__main__":
    main()
