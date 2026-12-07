"""Streamlit page renderers for forecast, history, performance, and attribution."""

from __future__ import annotations

import json
from pathlib import Path
import re
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import streamlit as st

from app.data_sources import (
    DEFAULT_LIVE_CSV_URL,
    empty_weather,
    fetch_live_pm25_csv,
    fetch_openmeteo_weather,
    fetch_recent_airnow,
    freshness_state,
    latest_valid_reading,
    live_csv_url,
    load_bundled_demo_pm25,
    load_pm25_with_fallbacks,
    placeholder_demo_pm25,
)
from app.inference import forecast_at, load_models
from src.config import EPA_PM25_CATEGORIES, FIGURES_DIR, ROOT_DIR
from src.features.build_features import pm25_to_epa_category

APP_DATA_DIR = ROOT_DIR / "app" / "data"
METRICS_PATH = ROOT_DIR / "models" / "metrics.json"
ANALYSIS_PATH = ROOT_DIR / "models" / "phase3_analysis.json"
README_PATH = ROOT_DIR / "README.md"


@st.cache_data(ttl=1800, show_spinner=False)
def _cached_pm_csv(url: str) -> pd.DataFrame:
    return fetch_live_pm25_csv(url)


@st.cache_data(ttl=1800, show_spinner=False)
def _cached_direct_pm() -> pd.DataFrame:
    return fetch_recent_airnow()


@st.cache_data(ttl=1800, show_spinner=False)
def _cached_weather() -> pd.DataFrame:
    return fetch_openmeteo_weather()


def _now_label() -> pd.Timestamp:
    # Project timestamps intentionally use the AirNow UTC+7 hour-ending label.
    utc_now = datetime.now(timezone.utc).replace(tzinfo=None)
    return pd.Timestamp(utc_now + timedelta(hours=7)).floor("h")


def get_forecast_context() -> dict:
    now_label = _now_label()
    if st.session_state.get("offline_demo", False):
        pm, description = placeholder_demo_pm25(now_label), "synthetic offline preview"
        source_meta = {"source": description, "is_demo": True, "warnings": ["Offline preview mode is enabled."]}
    else:
        pm, source_meta = load_pm25_with_fallbacks(
            now_label,
            csv_loader=lambda: _cached_pm_csv(live_csv_url()),
            direct_loader=_cached_direct_pm,
            demo_loader=load_bundled_demo_pm25,
        )
    latest_ts, latest_value = latest_valid_reading(pm)
    if latest_ts is None or latest_value is None:
        pm = placeholder_demo_pm25(now_label)
        latest_ts, latest_value = latest_valid_reading(pm)
        source_meta = {"source": "synthetic placeholder", "is_demo": True, "warnings": ["No usable PM2.5 reading was available."]}
    age_hours = max(0.0, (now_label - latest_ts).total_seconds() / 3600)
    state = "demo" if source_meta["is_demo"] else freshness_state(age_hours)
    weather_error = None
    if state != "stale":
        try:
            weather = _cached_weather()
        except Exception as exc:  # external API outage degrades to native-NaN LightGBM inputs
            weather = empty_weather()
            weather_error = f"Open-Meteo is unavailable ({type(exc).__name__}); forecast weather inputs are missing."
    else:
        weather = empty_weather()
        weather_error = "Forecast suppressed because the newest live PM2.5 reading is more than 24 hours old."
    return {
        "pm": pm,
        "weather": weather,
        "now": latest_ts,
        "current_pm25": latest_value,
        "age_hours": age_hours,
        "freshness": state,
        "source": source_meta["source"],
        "is_demo": source_meta["is_demo"],
        "source_warnings": source_meta.get("warnings", []),
        "weather_error": weather_error,
    }


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def parse_published_readme_summary(text: str) -> dict:
    """Read the published base-rate and always-positive figures absent from JSON."""
    summary: dict = {"base_rates": {}, "always_positive": {}}
    for split in ("train", "val", "test"):
        match = re.search(rf"`{split}`:\s*`([\d.]+)%\s*/\s*([\d.]+)%`", text)
        if match:
            summary["base_rates"][split] = {
                "gt35_5": float(match.group(1)), "gt55_5": float(match.group(2))
            }
    for horizon in (24, 48):
        row = re.search(rf"\|\s*\*\*t\+{horizon}h\*\*\s*\|\s*Always-Positive\s*\|([^\n]+)", text)
        if row:
            cells = [cell.strip().strip("`* ") for cell in row.group(1).split("|") if cell.strip()]
            if len(cells) >= 2:
                try:
                    summary["always_positive"][str(horizon)] = {
                        "f1_35_5": float(cells[-2].replace("%", "")),
                        "f1_55_5": float(cells[-1].replace("%", "")),
                    }
                except ValueError:
                    pass
    return summary


def _load_published_summary() -> dict:
    try:
        return parse_published_readme_summary(README_PATH.read_text(encoding="utf-8"))
    except OSError:
        return {"base_rates": {}, "always_positive": {}}


def _load_history_csv(name: str) -> pd.DataFrame | None:
    path = APP_DATA_DIR / name
    if not path.exists():
        return None
    try:
        frame = pd.read_csv(path)
        if "timestamp" in frame:
            frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
        return frame
    except (OSError, ValueError, pd.errors.ParserError):
        return None


def _render_forecast(context: dict) -> None:
    st.title("Dhaka air forecast")
    st.caption("Hourly PM₂.₅ outlook · US Embassy Dhaka measurements · 24h and 48h horizons")
    ts = context["now"]
    timestamp_text = ts.strftime("%d %b %Y, %H:%M")
    if context["is_demo"]:
        st.warning(f"DEMO DATA · {context['source']}. Sample timestamp: {timestamp_text} (UTC+7 hour-ending label). This is not a live reading.")
    elif context["freshness"] == "stale":
        st.error(f"STALE DATA · Latest measured value is {context['age_hours']:.1f} hours old. Forecasts are hidden. Last timestamp: {timestamp_text}.")
    elif context["freshness"] == "delayed":
        st.warning(f"Delayed reading · Latest reading is {context['age_hours']:.1f} hours old. The t+24h forecast is about {max(0, 24-context['age_hours']):.0f} hours ahead of now.")
    else:
        st.success(f"Latest valid PM₂.₅: {timestamp_text} · {context['age_hours']:.1f} hours old · Source: {context['source']}")

    current_name, current_color, _ = pm25_to_epa_category(context["current_pm25"])
    st.markdown(
        f"<div class='current-card' style='border-left:8px solid {current_color}'>"
        f"<div class='eyebrow'>LATEST {('DEMO ' if context['is_demo'] else '')}PM₂.₅</div>"
        f"<div class='current-value'>{context['current_pm25']:.1f}<span> µg/m³</span></div>"
        f"<div class='category-label'>{current_name}</div></div>",
        unsafe_allow_html=True,
    )
    if context["freshness"] == "stale" and not context["is_demo"]:
        st.info("Refresh after the AirNowTech workflow publishes a newer CSV, or check back when a new hourly file is available.")
        return

    try:
        output = forecast_at(context["pm"], context["weather"], ts, models=load_models())
    except Exception as exc:
        st.error(f"Forecast could not be computed: {type(exc).__name__}: {exc}")
        return
    if context["weather_error"]:
        st.warning(context["weather_error"])
    for warning in context["source_warnings"] + output["warnings"]:
        st.warning(warning)

    columns = st.columns(2)
    for col, horizon in zip(columns, ("24h", "48h"), strict=True):
        forecast = output["forecasts"][horizon]
        target_label = forecast["target_timestamp"].strftime("%a, %d %b %Y · %H:%M")
        st.markdown(
            f"<style>.st-key-forecast_{horizon} {{ border-top: 5px solid {forecast['color']} !important; }}</style>",
            unsafe_allow_html=True,
        )
        with col.container(key=f"forecast_{horizon}"):
            st.subheader(f"{horizon} forecast")
            st.caption(f"Forecast for {target_label} (UTC+7 hour-ending)")
            st.markdown(f"<div class='forecast-number'>{forecast['point']:.1f}<small> µg/m³</small></div>", unsafe_allow_html=True)
            st.markdown(f"**{forecast['category']}** · {forecast['q10']:.1f}–{forecast['q90']:.1f} µg/m³ (10–90% interval)")
            if forecast["alert"]:
                st.error(f"Unhealthy alert threshold reached (≥{EPA_PM25_CATEGORIES[3][1]:.1f} µg/m³).")
            st.progress(float(np.clip(forecast["point"] / max(forecast["q90"], 1.0), 0.0, 1.0)))
            if forecast["could_reach_category"]:
                st.warning(f"Could reach {forecast['could_reach_category']} within the interval.")
            else:
                st.caption("The upper interval endpoint stays in the headline category.")
            st.write(forecast["advice"])

    st.caption("The headline point estimate is clipped to the conformal-adjusted, nonnegative 10–90% interval. See About / Data for the method and limitations.")
    st.info("The model was trained on measured Darussalam station data in Mirpur. Live input is measured at US Embassy Dhaka in Baridhara, so site conditions differ.")


def _render_history() -> None:
    st.title("History explorer")
    st.caption("Derived daily, monthly, seasonal, and hour-of-day summaries for Darussalam.")
    daily = _load_history_csv("history_daily.csv")
    monthly = _load_history_csv("history_monthly.csv")
    seasonal = _load_history_csv("history_seasonal.csv")
    diurnal = _load_history_csv("history_diurnal.csv")
    if daily is None or daily.empty:
        st.info("History data has not been generated in this checkout. The owner can run `python -m src.data.make_app_data` after preparing the local processed CAMS-BD parquet. Generated CSVs remain local and gitignored.")
        st.markdown("CAMS-BD measured data: Ansari and Rafi, Mendeley Data, [DOI 10.17632/hwmzyh5w4w.1](https://data.mendeley.com/datasets/hwmzyh5w4w/1), licensed CC BY 4.0.")
        return
    daily["timestamp"] = pd.to_datetime(daily["timestamp"])
    start, end = daily["timestamp"].min().date(), daily["timestamp"].max().date()
    selected = st.date_input("Date range", value=(start, end), min_value=start, max_value=end)
    if isinstance(selected, tuple) and len(selected) == 2:
        filtered = daily[daily["timestamp"].dt.date.between(selected[0], selected[1])]
    else:
        filtered = daily
    st.subheader("Daily mean PM₂.₅")
    st.line_chart(filtered.set_index("timestamp")["pm25"], y_label="µg/m³")
    a, b = st.columns(2)
    with a:
        st.subheader("Average by Bangladesh season")
        if seasonal is not None:
            st.bar_chart(seasonal.set_index("season")["pm25"], y_label="µg/m³")
    with b:
        st.subheader("Average by hour of day")
        if diurnal is not None:
            st.line_chart(diurnal.set_index("hour")["pm25"], y_label="µg/m³")
    if monthly is not None:
        st.subheader("Average by calendar month")
        st.bar_chart(monthly.set_index("month_name")["pm25"], y_label="µg/m³")
    st.caption("Source: measured CAMS-BD Darussalam station. Attribution: Ansari and Rafi, Mendeley Data, DOI 10.17632/hwmzyh5w4w.1, CC BY 4.0.")


def _render_performance() -> None:
    st.title("Model performance")
    st.caption("Held-out 2024 results and validation-calibrated uncertainty intervals.")
    try:
        metrics = _read_json(METRICS_PATH)
        analysis = _read_json(ANALYSIS_PATH)
    except (OSError, ValueError) as exc:
        st.error(f"Saved performance reports could not be loaded: {exc}")
        return
    published = _load_published_summary()
    horizon_tabs = st.tabs(["24 hours", "48 hours"])
    figure_names = [
        "05_shap_summary_24h.png", "06_shap_summary_48h.png",
        "07_feature_importance_24h_48h.png", "08_pred_vs_actual_24h.png",
        "09_pred_vs_actual_48h.png", "10_confusion_matrix_24h.png",
    ]
    for tab, horizon in zip(horizon_tabs, (24, 48), strict=True):
        with tab:
            hkey = f"{horizon}h"
            h = metrics["horizons"][hkey]
            decision = analysis["decision_report"][str(horizon)]
            common = h["test_shared_rows"]
            rows = []
            mapping = [
                ("LightGBM Set A", "lgbm_set_A", "lgbm_set_A"),
                ("Damped seasonal + anomaly", "damped_seasonal_anomaly", "damped_baseline"),
                ("Persistence", "persistence", None),
                ("Seasonal mean", "seasonal", None),
            ]
            for label, metric_key, decision_key in mapping:
                value = common["models"].get(metric_key, {})
                decision_entry = decision.get(decision_key, {}) if decision_key else {}
                f35 = decision_entry.get("t35_5", {}).get("f1")
                f55 = decision_entry.get("t55_5", {}).get("f1")
                within = decision_entry.get("within_one_cat")
                ci = value.get("mae_ci95", [None, None])
                rows.append({
                    "Model": label,
                    "MAE (µg/m³)": value.get("mae"),
                    "95% MAE CI": f"[{ci[0]}, {ci[1]}]" if ci[0] is not None else "—",
                    "RMSE (µg/m³)": value.get("rmse"),
                    "EPA accuracy (%)": value.get("epa_acc"),
                    "F1 ≥35.5 (%)": f35,
                    "F1 ≥55.5 (%)": f55,
                    "Within 1 category (%)": within,
                })
            always = published["always_positive"].get(str(horizon), {})
            rows.append({
                "Model": "Always-positive classifier (README)",
                "MAE (µg/m³)": None,
                "95% MAE CI": "—",
                "RMSE (µg/m³)": None,
                "EPA accuracy (%)": None,
                "F1 ≥35.5 (%)": always.get("f1_35_5"),
                "F1 ≥55.5 (%)": always.get("f1_55_5"),
                "Within 1 category (%)": None,
            })
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

            base_rates = published["base_rates"]
            if base_rates:
                st.markdown("**Test/training base rates** (source: published README):")
                st.dataframe(pd.DataFrame([
                    {"Split": split.title(), "PM₂.₅ ≥35.5 (%)": rate["gt35_5"], "PM₂.₅ ≥55.5 (%)": rate["gt55_5"]}
                    for split, rate in base_rates.items()
                ]), hide_index=True, width="stretch")

            coverage = h["quantile_test_coverage"]
            st.markdown(f"**Conformal 10–90% coverage:** {coverage['overall_cov']:.1f}% overall · mean width {coverage['mean_width']:.1f} µg/m³ · delta +{h['quantile_cqr_delta']:.2f} µg/m³")
            st.dataframe(pd.DataFrame([
                {"Season": season, "Coverage (%)": value}
                for season, value in coverage["by_season"].items()
            ]), hide_index=True, width="stretch")
            st.caption(f"Shared test rows: {common['n']:,}. Classification decisions come from phase3_analysis.json.")
    with st.expander("Diagnostic figures"):
        available = [FIGURES_DIR / name for name in figure_names if (FIGURES_DIR / name).exists()]
        for path in available:
            st.image(str(path), caption=path.stem.replace("_", " ").title(), width="stretch")


def _render_about(context: dict) -> None:
    st.title("About / Data")
    st.caption("How forecasts are built, what the inputs mean, and where they can fail.")
    st.subheader("Measured and modeled inputs")
    st.markdown("- **Measured training target:** CAMS-BD Darussalam station, Mirpur, Dhaka. Attribution: Ansari and Rafi, [Mendeley Data DOI 10.17632/hwmzyh5w4w.1](https://data.mendeley.com/datasets/hwmzyh5w4w/1), CC BY 4.0.\n- **Measured live input:** AirNowTech US Embassy Dhaka station `DK1010001`, hourly PM₂.₅ in µg/m³.\n- **Modeled weather:** Open-Meteo forecast values using Copernicus-derived weather variables at the Darussalam coordinates.\n- **Historical weather for training:** Open-Meteo Historical Weather API using Copernicus ERA5 reanalysis.")
    st.subheader("Forecast and interval method")
    st.markdown("The app applies the saved LightGBM Set A point model and separate q10/q90 models. Each interval uses the calibration delta in `models/metrics.json`, clips endpoints at zero, sorts crossed quantiles, then clips the headline point into the interval. The interval is a 10–90% band, not a guarantee.")
    try:
        metrics = _read_json(METRICS_PATH)
        for h in ("24h", "48h"):
            cov = metrics["horizons"][h]["quantile_test_coverage"]
            by_season = ", ".join(f"{season}: {value:.1f}%" for season, value in cov["by_season"].items())
            st.write(f"**{h} held-out coverage:** {cov['overall_cov']:.1f}% overall; {by_season}.")
    except (OSError, ValueError, KeyError):
        st.warning("Saved interval coverage metrics could not be loaded.")
    st.subheader("Limitations")
    st.markdown("- The model predicts Darussalam (Mirpur), while live readings are from the US Embassy site in Baridhara; the two stations do not always match.\n- Winter and post-monsoon interval coverage is lower than the overall result. Sudden pollution spikes above 400 µg/m³ are often underpredicted.\n- The training record has a Feb–Jun 2021 measurement gap and comes from one station.\n- A late live observation shifts the real lead time: the page shows the observation age and exact forecast target timestamps.\n- Weather data is modeled; AirNow PM₂.₅ is measured.")
    st.subheader("Terms and updates")
    st.markdown("Open-Meteo's free API is documented as **non-commercial use only**; see [Open-Meteo terms](https://open-meteo.com/en/terms). AirNow data is provided by the US EPA / US Department of State.\n\nThe live PM₂.₅ timestamp currently selected is **" + context["now"].strftime("%Y-%m-%d %H:%M") + " UTC+7**. Workflow data can lag because AirNow hourly files are published after their observation hour.")


def render_page(page: str, context: dict) -> None:
    if page == "Forecast":
        _render_forecast(context)
    elif page == "History Explorer":
        _render_history()
    elif page == "Model Performance":
        _render_performance()
    else:
        _render_about(context)
