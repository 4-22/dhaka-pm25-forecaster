"""Clean raw CAMS-BD Excel files for Darussalam (Dhaka) into an hourly parquet."""

from __future__ import annotations

import glob
import os
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

from src.config import PROCESSED_DIR, RAW_DIR, TARGET_STATION

NUMERIC_COLS = ["pm25", "pm10", "ws", "wd", "temp", "rh", "rain"]


def _round_to_hour(dt: datetime) -> datetime:
    return (dt + timedelta(minutes=30)).replace(minute=0, second=0, microsecond=0)


def _parse_split_date_and_time(
    d_raw, t_raw, prev_was_frac: bool = False
) -> tuple[datetime | None, int, int, bool, bool]:
    """Parse (Date, Time) columns into (base_date, hh, mm, is_full_dt, curr_is_frac)."""
    if str(d_raw).strip() in ("Date", "", "None") and str(t_raw).strip() in ("Time", "", "None"):
        return None, 0, 0, False, False

    curr_is_frac = isinstance(d_raw, (int, float)) and abs(float(d_raw) - round(float(d_raw))) > 1e-4

    if t_raw is not None and (isinstance(t_raw, datetime) or (isinstance(t_raw, str) and ":" in t_raw)):
        if isinstance(t_raw, datetime):
            hh, mm = t_raw.hour, t_raw.minute
        else:
            try:
                hh, mm = map(int, t_raw.strip().split(":"))
            except ValueError:
                return None, 0, 0, False, False

        if isinstance(d_raw, datetime):
            d_dt = _round_to_hour(d_raw).replace(hour=0, minute=0, second=0, microsecond=0)
            return d_dt, hh, mm, False, False
        elif isinstance(d_raw, (int, float)):
            dt = _round_to_hour(datetime(1899, 12, 30) + timedelta(days=float(d_raw)))
            if hh == 24 and prev_was_frac and dt.hour == 0:
                return dt, 0, 0, True, True
            d_dt = dt.replace(hour=0, minute=0, second=0, microsecond=0)
            return d_dt, hh, mm, False, curr_is_frac
        elif isinstance(d_raw, str):
            d_dt = None
            for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%Y-%m-%d %H:%M:%S"):
                try:
                    d_dt = datetime.strptime(d_raw.strip(), fmt).replace(hour=0, minute=0, second=0, microsecond=0)
                    break
                except ValueError:
                    pass
            if d_dt is None:
                return None, 0, 0, False, False
            return d_dt, hh, mm, False, False
        else:
            return None, 0, 0, False, False

    elif isinstance(d_raw, (int, float)) and (curr_is_frac or float(d_raw) >= 44197.0):
        dt = _round_to_hour(datetime(1899, 12, 30) + timedelta(days=float(d_raw)))
        return dt, 0, 0, True, curr_is_frac

    elif isinstance(d_raw, datetime):
        dt = _round_to_hour(d_raw)
        return dt, 0, 0, True, False

    return None, 0, 0, False, False


def _viterbi_fix_swaps(parsed_items: list[tuple[datetime, int, int, bool]]) -> tuple[list[datetime], int]:
    """Use 2-state Viterbi DP in file order to resolve DD/MM vs MM/DD swaps."""
    n = len(parsed_items)
    cands = []
    ts_orig_list = []
    for base_dt, hh, mm, is_full in parsed_items:
        ts_0 = _round_to_hour(base_dt + timedelta(hours=hh, minutes=mm)) if not is_full else base_dt
        ts_orig_list.append(ts_0)
        if not is_full and base_dt.day <= 12 and base_dt.month <= 12 and base_dt.month != base_dt.day:
            try:
                swapped_date = base_dt.replace(month=base_dt.day, day=base_dt.month)
                ts_1 = _round_to_hour(swapped_date + timedelta(hours=hh, minutes=mm))
                cands.append((ts_0, ts_1))
            except ValueError:
                cands.append((ts_0, None))
        else:
            cands.append((ts_0, None))

    if n <= 1:
        return ts_orig_list, 0

    INF = 1e12
    dp = np.full((n, 2), INF, dtype=np.float64)
    back = np.zeros((n, 2), dtype=np.int8)
    dp[0, 0] = 0.0
    if cands[0][1] is not None:
        dp[0, 1] = 0.001

    def trans_cost(t_prev: datetime, t_curr: datetime, state_curr: int) -> float:
        diff_h = (t_curr - t_prev).total_seconds() / 3600.0
        tie = 0.001 if state_curr == 1 else 0.0
        if diff_h == 1.0:
            return 0.0 + tie
        if 1.0 < diff_h <= 24.0:
            return 1.0 + 0.01 * diff_h + tie
        if diff_h > 24.0:
            return 5.0 + 0.001 * min(diff_h, 10000.0) + tie
        if diff_h == 0.0:
            return 50.0 + tie
        return 1000.0 + 0.01 * min(abs(diff_h), 10000.0) + tie

    for i in range(1, n):
        for s_curr in (0, 1):
            t_curr = cands[i][s_curr]
            if t_curr is None:
                continue
            best_val = INF
            best_prev = 0
            for s_prev in (0, 1):
                t_prev = cands[i - 1][s_prev]
                if t_prev is None or dp[i - 1, s_prev] >= INF * 0.5:
                    continue
                val = dp[i - 1, s_prev] + trans_cost(t_prev, t_curr, s_curr)
                if val < best_val:
                    best_val = val
                    best_prev = s_prev
            dp[i, s_curr] = best_val
            back[i, s_curr] = best_prev

    states = np.zeros(n, dtype=np.int8)
    states[n - 1] = int(np.argmin(dp[n - 1]))
    for i in range(n - 1, 0, -1):
        states[i - 1] = back[i, states[i]]

    fixed = [cands[i][states[i]] for i in range(n)]
    n_changed = int(np.sum(states == 1))
    return fixed, n_changed


def _to_float(v) -> float:
    if v is None or isinstance(v, bool):
        return np.nan
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        s = v.strip()
        if s == "" or s.lower() in ("na", "nan", "null", "-", "nd"):
            return np.nan
        try:
            return float(s)
        except ValueError:
            return np.nan
    return np.nan


def load_raw_darussalam(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Parse all CAMS-BD Excel files for the target Dhaka station."""
    records = []
    files = sorted(glob.glob(str(raw_dir / "*.xlsx")))
    if not files:
        raise FileNotFoundError(f"No .xlsx files found in {raw_dir}")

    for path in files:
        fname = os.path.basename(path)
        print(f"Loading {fname} ({TARGET_STATION})...")
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        ws = wb[wb.sheetnames[0]]
        rows_iter = ws.iter_rows(values_only=True)
        header = [str(c).strip() if c is not None else "" for c in next(rows_iter)]
        col_idx = {name: i for i, name in enumerate(header)}

        is_split_dt = "Date" in col_idx and "Time" in col_idx
        pm25_i = col_idx.get("PM2.5")
        pm10_i = col_idx.get("PM10")
        ws_i = col_idx.get("WS", col_idx.get("Wind Speed"))
        wd_i = col_idx.get("WD", col_idx.get("Wind Dir"))
        temp_i = col_idx.get("Temp", col_idx.get("Temperature"))
        rh_i = col_idx.get("RH")
        rain_i = col_idx.get("Rain")

        split_parsed = []
        split_vals = []
        prev_frac = False

        for row in rows_iter:
            loc = row[0]
            if loc is None or str(loc).strip() != TARGET_STATION:
                continue

            vals = {
                "pm25": _to_float(row[pm25_i]) if pm25_i is not None else np.nan,
                "pm10": _to_float(row[pm10_i]) if pm10_i is not None else np.nan,
                "ws": _to_float(row[ws_i]) if ws_i is not None else np.nan,
                "wd": _to_float(row[wd_i]) if wd_i is not None else np.nan,
                "temp": _to_float(row[temp_i]) if temp_i is not None else np.nan,
                "rh": _to_float(row[rh_i]) if rh_i is not None else np.nan,
                "rain": _to_float(row[rain_i]) if rain_i is not None else np.nan,
            }

            if is_split_dt:
                base_dt, hh, mm, is_full, curr_frac = _parse_split_date_and_time(
                    row[col_idx["Date"]], row[col_idx["Time"]], prev_frac
                )
                prev_frac = curr_frac
                if base_dt is None:
                    continue
                split_parsed.append((base_dt, hh, mm, is_full))
                split_vals.append(vals)
            else:
                dt_raw = row[col_idx["Date & Time"]]
                if isinstance(dt_raw, datetime):
                    ts = _round_to_hour(dt_raw)
                elif isinstance(dt_raw, (int, float)):
                    ts = _round_to_hour(datetime(1899, 12, 30) + timedelta(days=float(dt_raw)))
                else:
                    continue
                records.append({"timestamp": ts, **vals})

        wb.close()
        if split_parsed:
            fixed_ts, n_chg = _viterbi_fix_swaps(split_parsed)
            print(f"  Chronological DD/MM swap fix ({fname}): {n_chg:,} timestamps corrected.")
            for ts, vals in zip(fixed_ts, split_vals):
                records.append({"timestamp": ts, **vals})

    df = pd.DataFrame(records)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def _resolve_duplicates(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Resolve any remaining duplicate timestamps without averaging >10% conflicts."""
    vc = df_raw["timestamp"].value_counts()
    dup_ts = set(vc[vc > 1].index)

    unique_df = df_raw[~df_raw["timestamp"].isin(dup_ts)].set_index("timestamp")
    dup_df = df_raw[df_raw["timestamp"].isin(dup_ts)]

    stats = {"both_null": 0, "one_null": 0, "agreed_within_10pct": 0, "conflict_set_nan": 0}
    resolved_rows = []

    for ts, grp in dup_df.groupby("timestamp"):
        row_out = {"timestamp": ts}
        pm_vals = grp["pm25"].dropna().values
        if len(pm_vals) == 0:
            stats["both_null"] += 1
        elif len(pm_vals) == 1:
            stats["one_null"] += 1
        else:
            pmin, pmax = float(np.min(pm_vals)), float(np.max(pm_vals))
            rel_diff = (pmax - pmin) / max(abs(pmax), abs(pmin), 1e-6)
            if rel_diff <= 0.10:
                stats["agreed_within_10pct"] += 1
            else:
                stats["conflict_set_nan"] += 1

        for col in NUMERIC_COLS:
            vals = grp[col].dropna().values
            if len(vals) == 0:
                row_out[col] = np.nan
            elif len(vals) == 1:
                row_out[col] = float(vals[0])
            else:
                vmin, vmax = float(np.min(vals)), float(np.max(vals))
                rel = (vmax - vmin) / max(abs(vmax), abs(vmin), 1e-6)
                row_out[col] = float(np.mean(vals)) if rel <= 0.10 else np.nan
        resolved_rows.append(row_out)

    if resolved_rows:
        res_df = pd.DataFrame(resolved_rows).set_index("timestamp")
        combined = pd.concat([unique_df, res_df], axis=0).sort_index()
    else:
        combined = unique_df.sort_index()

    return combined, stats


def clean_and_reindex(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Resolve duplicates, filter physical sensor errors, and reindex hourly (Asia/Dhaka)."""
    df, dup_stats = _resolve_duplicates(df_raw)
    print(f"Remaining duplicate PM2.5 resolution stats: {dup_stats}")

    full_idx = pd.date_range(df.index.min(), df.index.max(), freq="h")
    df = df.reindex(full_idx)
    df.index.name = "timestamp"

    df.loc[(df["pm25"] < 0) | (df["pm25"] > 1000), "pm25"] = np.nan
    df.loc[(df["pm10"] < 0) | (df["pm10"] > 1500), "pm10"] = np.nan
    df.loc[(df["ws"] < 0) | (df["ws"] > 50), "ws"] = np.nan
    df.loc[(df["wd"] < 0) | (df["wd"] > 360), "wd"] = np.nan
    df.loc[(df["temp"] < 0) | (df["temp"] > 50), "temp"] = np.nan
    df.loc[(df["rh"] < 0) | (df["rh"] > 100), "rh"] = np.nan
    df.loc[df["rain"] < 0, "rain"] = np.nan

    df["data_type"] = "MEASURED_CAMS_BD_DARUSSALAM"
    return df


def run_clean_pipeline(
    raw_dir: Path = RAW_DIR,
    output_path: Path = PROCESSED_DIR / "darussalam_hourly_clean.parquet",
) -> pd.DataFrame:
    df_raw = load_raw_darussalam(raw_dir)
    df_clean = clean_and_reindex(df_raw)
    os.makedirs(output_path.parent, exist_ok=True)
    df_clean.to_parquet(output_path)
    return df_clean


if __name__ == "__main__":
    df_out = run_clean_pipeline()
    print(f"\nSaved clean hourly series: {len(df_out):,} rows ({df_out.index.min()} -> {df_out.index.max()})")
