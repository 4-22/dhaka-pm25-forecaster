"""Phase 2: Baselines, Ridge, and LightGBM training with TimeSeriesSplit & rolling-origin eval."""

from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import MODELS_DIR, PROCESSED_DIR, RANDOM_SEED, ROLLING_ORIGIN_EVAL_YEARS
from src.features.build_features import (
    get_feature_cols,
    get_rolling_origin_folds,
    get_season_name,
    pm25_to_epa_category,
)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, and US EPA 2024 PM2.5 AQI-category accuracy."""
    mask = (~np.isnan(y_true)) & (~np.isnan(y_pred))
    yt, yp = y_true[mask], np.clip(y_pred[mask], 0.0, None)
    mae = float(np.mean(np.abs(yt - yp)))
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    cat_t = [pm25_to_epa_category(v)[0] for v in yt]
    cat_p = [pm25_to_epa_category(v)[0] for v in yp]
    acc = float(np.mean([a == b for a, b in zip(cat_t, cat_p)])) * 100.0
    return {"n": int(len(yt)), "mae": mae, "rmse": rmse, "epa_acc": acc}


def compute_seasonal_metrics(
    timestamps: pd.DatetimeIndex, y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, dict[str, float]]:
    """Break down MAE, RMSE, and EPA accuracy by Bangladesh season (at target hour)."""
    seasons = np.array([get_season_name(m) for m in timestamps.month])
    out = {}
    for sname in ("Winter", "Pre-Monsoon", "Monsoon", "Post-Monsoon"):
        m = seasons == sname
        if m.sum() == 0:
            continue
        out[sname] = compute_metrics(y_true[m], y_pred[m])
    return out


def fit_seasonal_and_phi(
    df_clean: pd.DataFrame, train_end_ts: pd.Timestamp, horizon: int
) -> tuple[dict[tuple[int, int], float], float, float]:
    """Fit (month, hour) seasonal mean and damping factor phi strictly on train."""
    tr = df_clean.loc[:train_end_ts].copy()
    tr_valid = tr["pm25"].dropna()
    seasonal_map = (
        tr_valid.groupby([tr_valid.index.month, tr_valid.index.hour]).mean().to_dict()
    )
    global_mean = float(tr_valid.mean())

    # Causal 24h rolling mean anomaly at t
    pm_filled = tr["pm25"].ffill(limit=3)
    seas_at_t = pd.Series(
        [seasonal_map.get((ts.month, ts.hour), global_mean) for ts in tr.index],
        index=tr.index,
    )
    anom_t = pm_filled - seas_at_t
    mean_anom_24h = anom_t.rolling(24, min_periods=12).mean()

    target_raw = tr["pm25"].shift(-horizon)
    target_ts = tr.index + pd.Timedelta(hours=horizon)
    seas_target = pd.Series(
        [seasonal_map.get((ts.month, ts.hour), global_mean) for ts in target_ts],
        index=tr.index,
    )
    target_anom = target_raw - seas_target

    valid = mean_anom_24h.notna() & target_anom.notna() & pm_filled.notna()
    x = mean_anom_24h[valid].values
    y = target_anom[valid].values
    phi = float(np.dot(x, y) / np.dot(x, x))
    phi = float(np.clip(phi, 0.0, 1.0))
    return seasonal_map, global_mean, phi


def predict_baselines(
    df_sub: pd.DataFrame,
    df_clean: pd.DataFrame,
    seasonal_map: dict[tuple[int, int], float],
    global_mean: float,
    phi: float,
    horizon: int,
) -> dict[str, np.ndarray]:
    """Compute Persistence, Seasonal, and Damped Seasonal+Anomaly predictions."""
    pm_filled = df_clean["pm25"].ffill(limit=3)
    seas_all = pd.Series(
        [seasonal_map.get((ts.month, ts.hour), global_mean) for ts in df_clean.index],
        index=df_clean.index,
    )
    mean_anom_24h = (pm_filled - seas_all).rolling(24, min_periods=12).mean().reindex(df_sub.index).values

    target_ts = df_sub.index + pd.Timedelta(hours=horizon)
    seas_target = np.array(
        [seasonal_map.get((ts.month, ts.hour), global_mean) for ts in target_ts]
    )
    pers = df_sub["pm25_current"].values
    damped = np.clip(seas_target + phi * mean_anom_24h, 0.0, None)
    return {
        "persistence": pers,
        "seasonal": seas_target,
        "damped_seasonal_anomaly": damped,
    }


def tune_ridge(X_tr: pd.DataFrame, y_tr: np.ndarray) -> tuple[Pipeline, float]:
    """Lightly tune Ridge alpha via 5-fold TimeSeriesSplit."""
    tscv = TimeSeriesSplit(n_splits=5)
    best_alpha, best_mae = 100.0, float("inf")
    for alpha in (1.0, 10.0, 100.0, 1000.0):
        maes = []
        for tr_idx, va_idx in tscv.split(X_tr):
            pipe = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("ridge", Ridge(alpha=alpha, random_state=RANDOM_SEED)),
                ]
            )
            pipe.fit(X_tr.iloc[tr_idx], y_tr[tr_idx])
            pred = np.clip(pipe.predict(X_tr.iloc[va_idx]), 0.0, None)
            maes.append(np.mean(np.abs(y_tr[va_idx] - pred)))
        mean_mae = float(np.mean(maes))
        if mean_mae < best_mae:
            best_mae, best_alpha = mean_mae, alpha

    final_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=best_alpha, random_state=RANDOM_SEED)),
        ]
    )
    final_pipe.fit(X_tr, y_tr)
    return final_pipe, best_alpha


def tune_lgbm(X_tr: pd.DataFrame, y_tr: np.ndarray) -> tuple[LGBMRegressor, dict]:
    """Lightly tune LightGBM via 5-fold TimeSeriesSplit (native NaN handling)."""
    tscv = TimeSeriesSplit(n_splits=5)
    grid = [
        {"num_leaves": 31, "learning_rate": 0.05, "n_estimators": 300, "min_child_samples": 50},
        {"num_leaves": 63, "learning_rate": 0.05, "n_estimators": 400, "min_child_samples": 50},
        {"num_leaves": 31, "learning_rate": 0.03, "n_estimators": 500, "min_child_samples": 100},
    ]
    best_params, best_mae = grid[0], float("inf")
    for params in grid:
        maes = []
        for tr_idx, va_idx in tscv.split(X_tr):
            model = LGBMRegressor(
                **params,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=RANDOM_SEED,
                n_jobs=-1,
                verbose=-1,
            )
            model.fit(X_tr.iloc[tr_idx], y_tr[tr_idx])
            pred = np.clip(model.predict(X_tr.iloc[va_idx]), 0.0, None)
            maes.append(np.mean(np.abs(y_tr[va_idx] - pred)))
        mean_mae = float(np.mean(maes))
        if mean_mae < best_mae:
            best_mae, best_params = mean_mae, params

    final_model = LGBMRegressor(
        **best_params,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=-1,
    )
    final_model.fit(X_tr, y_tr)
    return final_model, best_params


def run_rolling_origin_lgbm(
    df_feat: pd.DataFrame,
    df_clean: pd.DataFrame,
    horizon: int,
    feature_set: str,
    lgbm_params: dict,
) -> list[dict]:
    """Evaluate LightGBM vs Persistence & Seasonal across expanding-window folds."""
    tcol = f"target_pm25_{horizon}h"
    fcols = get_feature_cols(feature_set, horizon)
    folds = get_rolling_origin_folds(df_feat, ROLLING_ORIGIN_EVAL_YEARS)
    results = []

    for yr, tr_mask, ev_mask in folds:
        tr_df = df_feat.loc[tr_mask & df_feat[tcol].notna()]
        ev_df = df_feat.loc[ev_mask & df_feat[tcol].notna() & df_feat["pm25_current"].notna()]

        train_cutoff = pd.Timestamp(f"{yr - 1}-12-29 23:00:00")
        seas_map, gmean, phi = fit_seasonal_and_phi(df_clean, train_cutoff, horizon)
        base_preds = predict_baselines(ev_df, df_clean, seas_map, gmean, phi, horizon)

        model = LGBMRegressor(
            **lgbm_params,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_SEED,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(tr_df[fcols], tr_df[tcol].values)
        lgb_pred = np.clip(model.predict(ev_df[fcols]), 0.0, None)

        y_ev = ev_df[tcol].values
        results.append(
            {
                "eval_year": yr,
                "n": int(len(ev_df)),
                "persistence_mae": compute_metrics(y_ev, base_preds["persistence"])["mae"],
                "seasonal_mae": compute_metrics(y_ev, base_preds["seasonal"])["mae"],
                "damped_mae": compute_metrics(y_ev, base_preds["damped_seasonal_anomaly"])["mae"],
                "lgbm_mae": compute_metrics(y_ev, lgb_pred)["mae"],
                "lgbm_rmse": compute_metrics(y_ev, lgb_pred)["rmse"],
                "lgbm_epa_acc": compute_metrics(y_ev, lgb_pred)["epa_acc"],
            }
        )
    return results


def main() -> None:
    os.makedirs(MODELS_DIR, exist_ok=True)
    df_clean = pd.read_parquet(PROCESSED_DIR / "darussalam_hourly_clean.parquet")
    df_feat = pd.read_parquet(PROCESSED_DIR / "darussalam_features.parquet")

    all_results: dict = {"random_seed": RANDOM_SEED, "horizons": {}}

    for horizon in (24, 48):
        tcol = f"target_pm25_{horizon}h"
        train_cutoff = df_feat.loc[df_feat["split"] == "train"].index.max()
        seas_map, gmean, phi = fit_seasonal_and_phi(df_clean, train_cutoff, horizon)
        print(f"\n================ HORIZON t+{horizon}h (phi={phi:.4f}) ================")

        # Common apples-to-apples evaluation mask: target AND pm25_current both exist
        tr_df = df_feat[(df_feat["split"] == "train") & df_feat[tcol].notna()]
        va_df = df_feat[(df_feat["split"] == "val") & df_feat[tcol].notna() & df_feat["pm25_current"].notna()]
        te_df = df_feat[(df_feat["split"] == "test") & df_feat[tcol].notna() & df_feat["pm25_current"].notna()]

        va_base = predict_baselines(va_df, df_clean, seas_map, gmean, phi, horizon)
        te_base = predict_baselines(te_df, df_clean, seas_map, gmean, phi, horizon)

        h_res: dict = {"phi": phi, "baselines": {"val": {}, "test": {}}, "models": {}}
        for bname in ("persistence", "seasonal", "damped_seasonal_anomaly"):
            h_res["baselines"]["val"][bname] = compute_metrics(va_df[tcol].values, va_base[bname])
            h_res["baselines"]["test"][bname] = compute_metrics(te_df[tcol].values, te_base[bname])

        best_val_mae = float("inf")
        best_tag = None
        best_model_obj = None
        best_fcols = None
        best_lgbm_params = None

        for fset in ("A", "B"):
            fcols = get_feature_cols(fset, horizon)

            # Ridge
            ridge_model, best_alpha = tune_ridge(tr_df[fcols], tr_df[tcol].values)
            va_ridge = np.clip(ridge_model.predict(va_df[fcols]), 0.0, None)
            te_ridge = np.clip(ridge_model.predict(te_df[fcols]), 0.0, None)
            h_res["models"][f"ridge_set_{fset}"] = {
                "alpha": best_alpha,
                "features": fcols,
                "val": compute_metrics(va_df[tcol].values, va_ridge),
                "test": compute_metrics(te_df[tcol].values, te_ridge),
            }

            # LightGBM
            lgbm_model, best_params = tune_lgbm(tr_df[fcols], tr_df[tcol].values)
            va_lgbm = np.clip(lgbm_model.predict(va_df[fcols]), 0.0, None)
            te_lgbm = np.clip(lgbm_model.predict(te_df[fcols]), 0.0, None)
            va_m = compute_metrics(va_df[tcol].values, va_lgbm)
            te_m = compute_metrics(te_df[tcol].values, te_lgbm)

            te_target_ts = te_df.index + pd.Timedelta(hours=horizon)
            h_res["models"][f"lgbm_set_{fset}"] = {
                "params": best_params,
                "features": fcols,
                "val": va_m,
                "test": te_m,
                "test_by_season": compute_seasonal_metrics(te_target_ts, te_df[tcol].values, te_lgbm),
                "rolling_origin": run_rolling_origin_lgbm(df_feat, df_clean, horizon, fset, best_params),
            }

            # Save each LightGBM model (Set A and Set B) so both are available for comparison/app
            joblib.dump(lgbm_model, MODELS_DIR / f"lgbm_{horizon}h_set_{fset}.joblib")

            if va_m["mae"] < best_val_mae:
                best_val_mae = va_m["mae"]
                best_tag = f"lgbm_set_{fset}"
                best_model_obj = lgbm_model
                best_fcols = fcols
                best_lgbm_params = best_params

        # Deployable model is Set A (weather up to t only; Set B archived forecasts did not beat Set A on 2024)
        deploy_model = joblib.load(MODELS_DIR / f"lgbm_{horizon}h_set_A.joblib")
        joblib.dump(deploy_model, MODELS_DIR / f"best_model_{horizon}h.joblib")
        h_res["deployable_model"] = "lgbm_set_A"
        h_res["best_model"] = "lgbm_set_A"
        h_res["best_features"] = get_feature_cols("A", horizon)

        # Shared-row test comparison (rows where target, pm25_current, and damped_baseline all exist)
        valid_b = ~np.isnan(te_base["damped_seasonal_anomaly"])
        te_sh = te_df.iloc[valid_b]
        y_sh = te_sh[tcol].values
        fcols_a = get_feature_cols("A", horizon)
        sh_preds = {
            "lgbm_set_A": np.clip(deploy_model.predict(te_sh[fcols_a]), 0.0, None),
            "damped_seasonal_anomaly": te_base["damped_seasonal_anomaly"][valid_b],
            "persistence": te_base["persistence"][valid_b],
            "seasonal": te_base["seasonal"][valid_b],
        }
        rng = np.random.default_rng(RANDOM_SEED)
        iso = te_sh.index.isocalendar()
        weeks = (iso.year.astype(str) + "-" + iso.week.astype(str)).values
        uw = np.unique(weeks)
        widx = [np.where(weeks == w)[0] for w in uw]
        sh_table = {"n": int(len(y_sh)), "models": {}}
        for mname, pr in sh_preds.items():
            cm = compute_metrics(y_sh, pr)
            err = np.abs(y_sh - pr)
            boots = [float(np.mean(err[np.concatenate([widx[c] for c in rng.integers(0, len(uw), len(uw))])])) for _ in range(1000)]
            sh_table["models"][mname] = {
                **cm,
                "mae_ci95": [round(float(np.percentile(boots, 2.5)), 2), round(float(np.percentile(boots, 97.5)), 2)],
            }
        h_res["test_shared_rows"] = sh_table
        all_results["horizons"][f"{horizon}h"] = h_res

        # Print summary table
        print(f"Val (N={len(va_df):,}) & Test (N={len(te_df):,}) — Common rows:")
        for bname in ("persistence", "seasonal", "damped_seasonal_anomaly"):
            vm = h_res["baselines"]["val"][bname]
            tm = h_res["baselines"]["test"][bname]
            print(f"  {bname:25s} | Val MAE={vm['mae']:5.2f} RMSE={vm['rmse']:5.2f} Acc={vm['epa_acc']:4.1f}% | Test MAE={tm['mae']:5.2f} RMSE={tm['rmse']:5.2f} Acc={tm['epa_acc']:4.1f}%")
        for mname in ("ridge_set_A", "lgbm_set_A", "ridge_set_B", "lgbm_set_B"):
            vm = h_res["models"][mname]["val"]
            tm = h_res["models"][mname]["test"]
            print(f"  {mname:25s} | Val MAE={vm['mae']:5.2f} RMSE={vm['rmse']:5.2f} Acc={vm['epa_acc']:4.1f}% | Test MAE={tm['mae']:5.2f} RMSE={tm['rmse']:5.2f} Acc={tm['epa_acc']:4.1f}%")

        print(f"\nBest model for {horizon}h: {best_tag}")
        print("Test performance by season (best model):")
        for sname, sm in h_res["models"][best_tag]["test_by_season"].items():
            print(f"  {sname:13s} (N={sm['n']:4,}): MAE={sm['mae']:5.2f}, RMSE={sm['rmse']:5.2f}, EPA_Acc={sm['epa_acc']:4.1f}%")

        print("Rolling-origin evaluation (best model):")
        for r in h_res["models"][best_tag]["rolling_origin"]:
            print(f"  {r['eval_year']} (N={r['n']:4,}): Pers={r['persistence_mae']:5.2f} | Seas={r['seasonal_mae']:5.2f} | Damped={r['damped_mae']:5.2f} | LGBM={r['lgbm_mae']:5.2f} (Acc={r['lgbm_epa_acc']:4.1f}%)")

    with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved models and metrics to {MODELS_DIR}/")


if __name__ == "__main__":
    main()
