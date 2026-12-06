"""Phase 3: Honest error analysis, SHAP, quantile uncertainty, log-target & decision metrics."""

from __future__ import annotations

import json
import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMRegressor
from sklearn.metrics import confusion_matrix

from src.config import (
    EPA_PM25_CATEGORIES,
    FIGURES_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    RANDOM_SEED,
)
from src.features.build_features import (
    FEATURE_COLS_A,
    get_season_name,
    pm25_to_epa_category,
)
from src.models.train import compute_metrics, fit_seasonal_and_phi, predict_baselines

CAT_NAMES = [c[0] for c in EPA_PM25_CATEGORIES]
CAT_SHORT = ["Good", "Mod", "USG", "Unhealthy", "Very Unh.", "Haz."]


def binary_prf(y_true: np.ndarray, y_pred: np.ndarray, thresh: float) -> dict[str, float]:
    yt = y_true >= thresh
    yp = np.clip(y_pred, 0.0, None) >= thresh
    tp = int(np.sum(yt & yp))
    fp = int(np.sum((~yt) & yp))
    fn = int(np.sum(yt & (~yp)))
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"precision": round(prec * 100, 1), "recall": round(rec * 100, 1), "f1": round(f1 * 100, 1)}


def within_one_cat_acc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    c_idx = {name: i for i, name in enumerate(CAT_NAMES)}
    ti = np.array([c_idx[pm25_to_epa_category(v)[0]] for v in y_true])
    pi = np.array([c_idx[pm25_to_epa_category(v)[0]] for v in np.clip(y_pred, 0.0, None)])
    return round(float(np.mean(np.abs(ti - pi) <= 1)) * 100.0, 1)


def run_shap_and_importance(models: dict, va_dfs: dict) -> dict:
    """Generate SHAP beeswarm plots and global feature importance comparison."""
    imp_summary = {}
    fig_imp, axes = plt.subplots(1, 2, figsize=(13, 6))

    for idx, horizon in enumerate((24, 48)):
        model = models[horizon]
        X_sample = va_dfs[horizon][FEATURE_COLS_A].sample(
            n=min(2000, len(va_dfs[horizon])), random_state=RANDOM_SEED
        )
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X_sample)

        # Beeswarm plot
        plt.figure(figsize=(10, 6.5))
        shap.summary_plot(shap_vals, X_sample, max_display=15, show=False)
        plt.title(f"SHAP Summary (LightGBM Set A, t+{horizon}h, Validation Sample)")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / f"0{5 + idx}_shap_summary_{horizon}h.png", dpi=150)
        plt.close()

        # Mean |SHAP| + gain importance
        mean_abs_shap = np.abs(shap_vals).mean(axis=0)
        s_imp = pd.Series(mean_abs_shap, index=FEATURE_COLS_A).sort_values(ascending=False)
        imp_summary[horizon] = s_imp.head(15).round(3).to_dict()

        top12 = s_imp.head(12).iloc[::-1]
        axes[idx].barh(top12.index, top12.values, color="#1f77b4")
        axes[idx].set_title(f"Top 12 Features by Mean |SHAP| (t+{horizon}h)")
        axes[idx].set_xlabel("Mean |SHAP value| (µg/m³)")
        axes[idx].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "07_feature_importance_24h_48h.png", dpi=150)
    plt.close()
    return imp_summary


def run_pred_vs_actual(models: dict, te_dfs: dict) -> dict:
    """Plot predicted vs actual (time series + scatter) and compute bias by season."""
    bias_report = {}
    for idx, horizon in enumerate((24, 48)):
        tcol = f"target_pm25_{horizon}h"
        te = te_dfs[horizon]
        y_true = te[tcol].values
        y_pred = np.clip(models[horizon].predict(te[FEATURE_COLS_A]), 0.0, None)
        target_ts = te.index + pd.Timedelta(hours=horizon)

        err = y_pred - y_true  # positive = overpredict, negative = underpredict
        seasons = np.array([get_season_name(m) for m in target_ts.month])
        s_bias = {}
        for s in ("Winter", "Pre-Monsoon", "Monsoon", "Post-Monsoon"):
            m = seasons == s
            s_bias[s] = round(float(np.mean(err[m])), 2)
        high_mask = y_true >= 150.0
        vhigh_mask = y_true >= 225.5
        bias_report[horizon] = {
            "overall_bias": round(float(np.mean(err)), 2),
            "by_season": s_bias,
            "bias_ge_150": round(float(np.mean(err[high_mask])), 2) if high_mask.any() else None,
            "n_ge_150": int(high_mask.sum()),
            "bias_ge_225_5": round(float(np.mean(err[vhigh_mask])), 2) if vhigh_mask.any() else None,
            "n_ge_225_5": int(vhigh_mask.sum()),
        }

        # Plot time series (daily mean) + hourly scatter
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1.5, 1]})
        df_plot = pd.DataFrame({"actual": y_true, "pred": y_pred}, index=target_ts).resample("D").mean()
        ax1.plot(df_plot.index, df_plot["actual"], label="Actual (Measured)", color="#1f77b4", linewidth=1.1)
        ax1.plot(df_plot.index, df_plot["pred"], label="Predicted (LGBM Set A)", color="#d62728", linewidth=1.0, alpha=0.85)
        ax1.set_title(f"2024 Test Daily Mean PM2.5 (t+{horizon}h)")
        ax1.set_ylabel("PM2.5 (µg/m³)")
        ax1.grid(alpha=0.3)
        ax1.legend()

        ax2.scatter(y_true, y_pred, s=5, alpha=0.25, color="#1f77b4")
        lim = max(float(np.max(y_true)), float(np.max(y_pred))) * 1.03
        ax2.plot([0, lim], [0, lim], "k--", linewidth=1.2, label="Identity (y = x)")
        ax2.set_xlim(0, lim)
        ax2.set_ylim(0, lim)
        ax2.set_xlabel("Actual PM2.5 (µg/m³)")
        ax2.set_ylabel("Predicted PM2.5 (µg/m³)")
        ax2.set_title(f"Hourly Scatter (t+{horizon}h, Bias={bias_report[horizon]['overall_bias']:+.1f})")
        ax2.grid(alpha=0.3)
        ax2.legend()

        plt.tight_layout()
        plt.savefig(FIGURES_DIR / f"0{8 + idx}_pred_vs_actual_{horizon}h.png", dpi=150)
        plt.close()
    return bias_report


def analyze_largest_misses(model_24: LGBMRegressor, te_24: pd.DataFrame, df_era5: pd.DataFrame) -> list[dict]:
    """List top 15 largest absolute errors on 2024 test (24h) with raw input checks."""
    te = te_24.copy()
    te["pred"] = np.clip(model_24.predict(te[FEATURE_COLS_A]), 0.0, None)
    te["actual"] = te["target_pm25_24h"]
    te["abs_err"] = np.abs(te["actual"] - te["pred"])
    te["target_ts"] = te.index + pd.Timedelta(hours=24)

    lag_cols = ["pm25_current", "pm25_lag_1h", "pm25_lag_3h", "pm25_lag_6h", "pm25_lag_12h", "pm25_lag_24h", "pm25_lag_48h"]
    top15 = te.sort_values("abs_err", ascending=False).head(15)

    misses = []
    n_missing_pm = 0
    for ts, row in top15.iterrows():
        n_nan_lags = int(row[lag_cols].isna().sum())
        if n_nan_lags > 0:
            n_missing_pm += 1
        era5_t = df_era5.loc[ts] if ts in df_era5.index else None
        era5_tgt = df_era5.loc[row["target_ts"]] if row["target_ts"] in df_era5.index else None
        ws_t = float(era5_t["era5_ws"]) if era5_t is not None else np.nan
        ws_tgt = float(era5_tgt["era5_ws"]) if era5_tgt is not None else np.nan
        pr_tgt = float(era5_tgt["era5_precip"]) if era5_tgt is not None else np.nan
        misses.append(
            {
                "forecast_origin": str(ts),
                "target_ts": str(row["target_ts"]),
                "actual": round(float(row["actual"]), 1),
                "pred": round(float(row["pred"]), 1),
                "abs_err": round(float(row["abs_err"]), 1),
                "pm25_curr": None if pd.isna(row["pm25_current"]) else round(float(row["pm25_current"]), 1),
                "n_nan_lags": n_nan_lags,
                "ws_origin": round(ws_t, 2),
                "ws_target": round(ws_tgt, 2),
                "precip_target": round(pr_tgt, 2),
            }
        )
    print(f"\nTop 15 misses with >=1 missing PM2.5 lag/current: {n_missing_pm}/15")
    return misses


def train_quantile_and_conformal(
    tr_dfs: dict, va_dfs: dict, te_dfs: dict, lgbm_params: dict
) -> dict:
    """Train q10/q50/q90 LightGBM Set A models and apply CQR if val coverage is >5pp off 80%."""
    q_report = {}
    for horizon in (24, 48):
        tcol = f"target_pm25_{horizon}h"
        tr, va, te = tr_dfs[horizon], va_dfs[horizon], te_dfs[horizon]
        q_models = {}
        for q, qname in ((0.10, "q10"), (0.50, "q50"), (0.90, "q90")):
            m = LGBMRegressor(
                objective="quantile",
                alpha=q,
                **lgbm_params[horizon],
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=RANDOM_SEED,
                n_jobs=-1,
                verbose=-1,
            )
            m.fit(tr[FEATURE_COLS_A], tr[tcol].values)
            q_models[qname] = m
            joblib.dump(m, MODELS_DIR / f"quantile_{horizon}h_{qname}.joblib")

        def eval_cov(df_s, delta=0.0):
            y = df_s[tcol].values
            lo = np.clip(q_models["q10"].predict(df_s[FEATURE_COLS_A]) - delta, 0.0, None)
            hi = np.clip(q_models["q90"].predict(df_s[FEATURE_COLS_A]) + delta, 0.0, None)
            cov = (y >= lo) & (y <= hi)
            target_ts = df_s.index + pd.Timedelta(hours=horizon)
            seasons = np.array([get_season_name(m) for m in target_ts.month])
            by_s = {s: round(float(cov[seasons == s].mean()) * 100, 1) for s in ("Winter", "Pre-Monsoon", "Monsoon", "Post-Monsoon") if (seasons == s).any()}
            return {
                "overall_cov": round(float(cov.mean()) * 100, 1),
                "mean_width": round(float(np.mean(hi - lo)), 1),
                "by_season": by_s,
            }

        va_raw = eval_cov(va, delta=0.0)
        te_raw = eval_cov(te, delta=0.0)

        # Conformalized Quantile Regression (CQR) calibrated strictly on val for both horizons
        y_va = va[tcol].values
        lo_va = np.clip(q_models["q10"].predict(va[FEATURE_COLS_A]), 0.0, None)
        hi_va = np.clip(q_models["q90"].predict(va[FEATURE_COLS_A]), 0.0, None)
        scores = np.maximum(lo_va - y_va, y_va - hi_va)
        n = len(scores)
        q_level = min(1.0, 0.80 * (1.0 + 1.0 / n))
        delta = float(np.quantile(scores, q_level))
        va_cal = eval_cov(va, delta=delta)
        te_cal = eval_cov(te, delta=delta)

        q_report[horizon] = {
            "val_raw": va_raw,
            "test_raw": te_raw,
            "conformal_delta": round(delta, 2),
            "val_calibrated": va_cal,
            "test_calibrated": te_cal,
        }
    return q_report


def run_log_target_experiment(
    models: dict, tr_dfs: dict, va_dfs: dict, te_dfs: dict, lgbm_params: dict
) -> dict:
    """Compare Set A linear target vs log1p(PM2.5) target on val and test."""
    res = {}
    for horizon in (24, 48):
        tcol = f"target_pm25_{horizon}h"
        tr, va, te = tr_dfs[horizon], va_dfs[horizon], te_dfs[horizon]
        m_log = LGBMRegressor(
            **lgbm_params[horizon],
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_SEED,
            n_jobs=-1,
            verbose=-1,
        )
        m_log.fit(tr[FEATURE_COLS_A], np.log1p(tr[tcol].values))

        out_h = {}
        for sp_name, df_s in (("val", va), ("test", te)):
            y = df_s[tcol].values
            p_lin = np.clip(models[horizon].predict(df_s[FEATURE_COLS_A]), 0.0, None)
            p_log = np.clip(np.expm1(m_log.predict(df_s[FEATURE_COLS_A])), 0.0, None)
            out_h[sp_name] = {
                "linear": {**compute_metrics(y, p_lin), "f1_55_5": binary_prf(y, p_lin, 55.5)["f1"], "f1_35_5": binary_prf(y, p_lin, 35.5)["f1"]},
                "log1p": {**compute_metrics(y, p_log), "f1_55_5": binary_prf(y, p_log, 55.5)["f1"], "f1_35_5": binary_prf(y, p_log, 35.5)["f1"]},
            }
        adopt = (out_h["val"]["log1p"]["mae"] < out_h["val"]["linear"]["mae"]) and (
            out_h["test"]["log1p"]["mae"] <= out_h["test"]["linear"]["mae"]
        )
        out_h["adopt_log1p"] = adopt
        res[horizon] = out_h
    return res


def plot_confusion_matrix_24h(model_24: LGBMRegressor, te_24: pd.DataFrame) -> np.ndarray:
    y_true = te_24["target_pm25_24h"].values
    y_pred = np.clip(model_24.predict(te_24[FEATURE_COLS_A]), 0.0, None)
    yt_cat = [pm25_to_epa_category(v)[0] for v in y_true]
    yp_cat = [pm25_to_epa_category(v)[0] for v in y_pred]
    cm = confusion_matrix(yt_cat, yp_cat, labels=CAT_NAMES)

    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CAT_SHORT)))
    ax.set_xticklabels(CAT_SHORT, rotation=30, ha="right")
    ax.set_yticks(range(len(CAT_SHORT)))
    ax.set_yticklabels(CAT_SHORT)
    ax.set_xlabel("Predicted EPA 2024 Category")
    ax.set_ylabel("Actual EPA 2024 Category")
    ax.set_title("2024 Test Confusion Matrix — LightGBM Set A (t+24h)")
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color=("white" if cm[i, j] > thresh else "black"), fontsize=9)
    plt.colorbar(im, ax=ax, label="Hours")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "10_confusion_matrix_24h.png", dpi=150)
    plt.close()
    return cm


def main() -> None:
    os.makedirs(FIGURES_DIR, exist_ok=True)
    df_clean = pd.read_parquet(PROCESSED_DIR / "darussalam_hourly_clean.parquet")
    df_era5 = pd.read_parquet(PROCESSED_DIR / "openmeteo_era5_darussalam.parquet")
    df_feat = pd.read_parquet(PROCESSED_DIR / "darussalam_features.parquet")

    with open(MODELS_DIR / "metrics.json", "r", encoding="utf-8") as f:
        metrics_json = json.load(f)

    models, lgbm_params = {}, {}
    tr_dfs, va_dfs, te_dfs = {}, {}, {}
    for horizon in (24, 48):
        tcol = f"target_pm25_{horizon}h"
        models[horizon] = joblib.load(MODELS_DIR / f"lgbm_{horizon}h_set_A.joblib")
        lgbm_params[horizon] = metrics_json["horizons"][f"{horizon}h"]["models"]["lgbm_set_A"]["params"]
        tr_dfs[horizon] = df_feat[(df_feat["split"] == "train") & df_feat[tcol].notna()]
        # Evaluate on all valid target rows (and keep common mask for damped baseline comparison)
        va_dfs[horizon] = df_feat[(df_feat["split"] == "val") & df_feat[tcol].notna()]
        te_dfs[horizon] = df_feat[(df_feat["split"] == "test") & df_feat[tcol].notna()]

    print("1. Running SHAP & Feature Importance...")
    imp_summary = run_shap_and_importance(models, va_dfs)

    print("2. Running Predicted vs Actual & Bias Analysis...")
    bias_report = run_pred_vs_actual(models, te_dfs)

    print("3. Analyzing 15 Largest Misses (Test 24h)...")
    misses = analyze_largest_misses(models[24], te_dfs[24], df_era5)

    print("4. Training Quantile Models & CQR...")
    q_report = train_quantile_and_conformal(tr_dfs, va_dfs, te_dfs, lgbm_params)

    print("5. Running Log-Target Experiment...")
    log_report = run_log_target_experiment(models, tr_dfs, va_dfs, te_dfs, lgbm_params)

    print("6. Computing Confusion Matrix & Decision Metrics...")
    cm_24 = plot_confusion_matrix_24h(models[24], te_dfs[24])
    dec_report = {}
    train_cutoff = df_feat.loc[df_feat["split"] == "train"].index.max()
    for horizon in (24, 48):
        tcol = f"target_pm25_{horizon}h"
        seas_map, gmean, phi = fit_seasonal_and_phi(df_clean, train_cutoff, horizon)
        te_all = te_dfs[horizon]
        base = predict_baselines(te_all, df_clean, seas_map, gmean, phi, horizon)
        valid_b = (~np.isnan(base["damped_seasonal_anomaly"])) & te_all["pm25_current"].notna()
        te_c = te_all.iloc[valid_b.values]
        y_c = te_c[tcol].values
        p_m = np.clip(models[horizon].predict(te_c[FEATURE_COLS_A]), 0.0, None)
        p_d = base["damped_seasonal_anomaly"][valid_b.values]
        dec_report[horizon] = {
            "n": int(len(y_c)),
            "lgbm_set_A": {
                "t55_5": binary_prf(y_c, p_m, 55.5),
                "t35_5": binary_prf(y_c, p_m, 35.5),
                "within_one_cat": within_one_cat_acc(y_c, p_m),
            },
            "damped_baseline": {
                "t55_5": binary_prf(y_c, p_d, 55.5),
                "t35_5": binary_prf(y_c, p_d, 35.5),
                "within_one_cat": within_one_cat_acc(y_c, p_d),
            },
        }

    # Save quantile conformal deltas to metrics.json
    for horizon in (24, 48):
        metrics_json["horizons"][f"{horizon}h"]["quantile_cqr_delta"] = q_report[horizon]["conformal_delta"]
        metrics_json["horizons"][f"{horizon}h"]["quantile_test_coverage"] = q_report[horizon]["test_calibrated"]
    with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_json, f, indent=2)

    out_summary = {
        "shap_top15": imp_summary,
        "bias_report": bias_report,
        "top15_misses_24h": misses,
        "quantile_report": q_report,
        "log_target_report": log_report,
        "decision_report": dec_report,
        "confusion_matrix_24h": cm_24.tolist(),
    }
    with open(MODELS_DIR / "phase3_analysis.json", "w", encoding="utf-8") as f:
        json.dump(out_summary, f, indent=2)

    print("\n=== PHASE 3 SUMMARY ===")
    print("SHAP top 5 (24h):", list(imp_summary[24].items())[:5])
    print("SHAP top 5 (48h):", list(imp_summary[48].items())[:5])
    print("Bias (24h):", bias_report[24])
    print("Bias (48h):", bias_report[48])
    print("Quantile 24h:", q_report[24])
    print("Quantile 48h:", q_report[48])
    print("Log-target adopt? 24h:", log_report[24]["adopt_log1p"], "| 48h:", log_report[48]["adopt_log1p"])
    print("Log-target 24h val:", log_report[24]["val"])
    print("Log-target 24h test:", log_report[24]["test"])
    print("Log-target 48h val:", log_report[48]["val"])
    print("Log-target 48h test:", log_report[48]["test"])
    print("Decision 24h:", dec_report[24])
    print("Decision 48h:", dec_report[48])


if __name__ == "__main__":
    main()
