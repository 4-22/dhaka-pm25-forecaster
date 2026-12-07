# Dhaka PM2.5 Forecaster (24h & 48h)

An end-to-end machine learning project that forecasts hourly **PM2.5 (µg/m³)** in Dhaka **24 and 48 hours ahead** using strictly causal features, US EPA 2024 AQI breakpoints, and conformalized quantile uncertainty bands — built to answer *"Is it safe to go outside tomorrow?"*

> **Project status:** Phases 0–3 (data audit, cleaning & causal feature pipeline, baseline/model training, and honest error analysis) are complete. Phase 4 includes the Streamlit dashboard and deployment setup; live-feed and owner-data setup still depend on the fork owner.

---

## 1. Data Sources, Attribution & Usage Terms (**Measured** vs **Modeled**)

| Role | Source | Type | Coverage & Notes |
|---|---|---|---|
| **Training target & PM2.5 lags** | **CAMS-BD** (Department of Environment, Bangladesh — `Darussalam`, Mirpur, Dhaka) | **MEASURED** (ground station) | Hourly `2012-11-01 01:00` → `2025-01-01 00:00` (`Asia/Dhaka`, hour-ending). `86,974 / 106,656` valid PM2.5 hours (`81.5%`). |
| **Historical weather features** | **[Open-Meteo.com](https://open-meteo.com/)** Historical Weather API (**Copernicus ERA5** reanalysis at `23.78°N, 90.35°E`) | **MODELED** (reanalysis) | Hourly `temperature_2m`, `relative_humidity_2m`, `wind_speed_10m`, `wind_direction_10m`, `precipitation`, `surface_pressure` (`0.0%` missing), shifted `+1h` to match CAMS-BD hour-ending timestamps. |
| **Forecast-realism & live-feed check** | **Open-Meteo Previous Runs / Historical Forecast API** (`MODELED`) & **AirNow** (U.S. EPA / U.S. Dept. of State, US Embassy Dhaka `DK1010001`, `MEASURED`) | **MODELED** / **MEASURED** | Used to audit Set B NWP forecast degradation and cross-check extreme spikes (`≥ 400 µg/m³`) + multi-season live-feed compatibility. |

### Licences, Attribution & Download Instructions
- **CAMS-BD (Primary Measured Data):** Ansari, Nafis Wadud; Rafi, Abid Hasan — *CAMS-BD: Hourly Air Quality and Meteorological Measurements Dataset*, Mendeley Data, DOI: [`10.17632/hwmzyh5w4w.1`](https://data.mendeley.com/datasets/hwmzyh5w4w/1). Licensed under **CC BY 4.0** (*Creative Commons Attribution 4.0 International*). Raw data is **not** committed to git (`data/raw/` and `data/processed/` are in `.gitignore`). Download `CAMS-BD.zip` from Mendeley Data and extract the four `.xlsx` files into `data/raw/CAMS-BD/`.
- **Open-Meteo.com & Copernicus ERA5:** Weather data is provided by [Open-Meteo.com](https://open-meteo.com/) using **Copernicus ERA5** reanalysis. Per [Open-Meteo's Terms of Use](https://open-meteo.com/en/terms), the Free API is for **non-commercial use only** (< 10,000 API calls/day, 5,000/hour, 600/minute); commercial use requires a paid API subscription.
- **AirNow (US Embassy Dhaka):** Historical hourly PM2.5 observations for station `DK1010001` are sourced from U.S. EPA / U.S. Department of State **AirNow** (`files.airnowtech.org`).

---

## Licence

The project code is licensed under the [MIT License](LICENSE). Data is not included. CAMS-BD is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Open-Meteo and AirNow terms apply as noted above.

---

## 2. Setup & Reproducing Each Phase

- **Python version:** `3.15.0` (pinned in `.python-version`).
- **Development and test dependencies:** `pip install -r requirements-dev.txt` (includes `requirements.txt` and `pytest`). Run the suite with `python -m pytest`.

```bash
# 1. Install pinned dependencies
pip install -r requirements.txt

# 2. Phase 1: Clean raw CAMS-BD Darussalam data -> data/processed/darussalam_hourly_clean.parquet
python -m src.data.clean_cams

# 3. Fetch & cache Open-Meteo ERA5 weather -> data/raw/openmeteo/ & data/processed/openmeteo_era5_darussalam.parquet
python -m src.data.fetch_openmeteo

# 4. Build causal Set A & Set B features + 48h-purged splits -> data/processed/darussalam_features.parquet
python -m src.data.prepare_dataset

# 5. Phase 2: Train baselines, Ridge, and LightGBM (5-fold TimeSeriesSplit + rolling-origin eval)
#    Saves best_model_{24,48}h.joblib and models/metrics.json
python -m src.models.train

# 6. Phase 3: SHAP, predicted-vs-actual, CQR quantile models (q10/q50/q90), log-target check & confusion matrix
#    Updates models/metrics.json with CQR deltas & generates reports/figures/05..10_*.png
python -m src.models.error_analysis
```

> **Note on Open-Meteo reproducibility:** Results were produced from cached Open-Meteo downloads made on **2026-12-06**; re-downloading may differ slightly if the archive is updated.

---

## 3. Results Summary (2024 Test Set — Shared Rows Across All Models)

Model type, hyperparameters (`TimeSeriesSplit(n_splits=5)` on `train` `2012-11` → `2022-12-29`), and feature-set selection used **validation (`2023-01` → `2023-12-29`) and training CV only**; the **2024 test set (`2024-01` → `2024-12-31`)** was held out for final reporting and diagnostics, with **48-hour purge buffers** between splits.

**Base rates (`≥ 35.5 µg/m³` / `≥ 55.5 µg/m³`):** `train`: `70.4% / 51.8%` | `val`: `79.4% / 63.8%` | `test`: `79.7% / 59.9%`.

All models below are scored on the **exact same test rows** where target, `pm25_current`, and the 24h damped-anomaly input all exist (`N = 6,401` at 24h; `N = 6,095` at 48h). CIs are 95% weekly block-bootstrap intervals (1,000 resamples).

| Horizon | Model / Baseline | MAE (µg/m³) | 95% Bootstrap CI | RMSE (µg/m³) | Within-1-Cat Acc | F1 (`≥ 35.5`) | F1 (`≥ 55.5`) |
|---|---|---:|---|---:|---:|---:|---:|
| **t+24h** | **`LightGBM (Set A)` (Deployable)** | **`32.72`** | **`[26.93, 38.71]`** | **`56.42`** | **`94.2%`** | **`90.4%`** | **`86.1%`** |
| **t+24h** | Damped Seasonal + Anomaly (`φ=0.505`) | `34.82` | `[28.54, 41.30]` | `58.60` | `92.8%` | `89.1%` | `85.5%` |
| **t+24h** | Seasonal Mean `(month, hour)` | `37.26` | `[30.08, 43.94]` | `61.49` | `91.6%` | `87.1%` | `80.4%` |
| **t+24h** | Persistence (`tomorrow = today`) | `41.66` | `[34.23, 49.92]` | `71.20` | `89.4%` | `88.4%` | `82.2%` |
| **t+24h** | Always-Positive | `—` | `—` | `—` | `—` | `87.9%` | `73.4%` |
| **t+48h** | **`LightGBM (Set A)` (Deployable)** | **`34.81`** | **`[28.53, 41.48]`** | **`58.96`** | **`92.7%`** | **`88.3%`** | **`84.1%`** |
| **t+48h** | Damped Seasonal + Anomaly (`φ=0.289`) | `36.66` | `[30.17, 43.63]` | `60.84` | `91.8%` | `87.6%` | `83.3%` |
| **t+48h** | Seasonal Mean `(month, hour)` | `37.36` | `[30.76, 43.84]` | `62.01` | `91.3%` | `86.6%` | `79.7%` |
| **t+48h** | Persistence (`t+48h = today`) | `46.29` | `[37.70, 56.11]` | `77.17` | `85.9%` | `85.4%` | `78.8%` |
| **t+48h** | Always-Positive | `—` | `—` | `—` | `—` | `87.5%` | `72.8%` |

- **Why `Set A` instead of `Set B`:** `Set B` (which adds target-hour `t+h` weather) looked better when evaluated with retrospective ERA5 reanalysis, but when scored realistically using Open-Meteo's archived forecasts (`previous-runs-api.open-meteo.com`), the 2023 archive lacked 5 of 6 weather variables (`rh`, `ws`, `wd`, `precip`, `pressure` were 100% missing), so only **2024** is a fair comparison — and on 2024 (`N = 6,231` at 24h, `N = 5,903` at 48h, a different row set from the main results table where archived forecasts are also non-null), `Set B` with archived forecasts did not beat `Set A` (`32.88` vs `31.82` MAE at 24h; `33.76` vs `33.54` at 48h).
- **Conformalized 10–90% prediction intervals (calibrated on `val`):** `79.5%` test coverage at 24h (`delta = +3.68 µg/m³`, mean width `89.8 µg/m³`) and `80.8%` test coverage at 48h (`delta = +6.56 µg/m³`, mean width `98.8 µg/m³`).

---

## 4. Data Quality Issues Found & Fixed

1. **Swapped `DD/MM` vs `MM/DD` Excel dates (`2012-2021.xlsx`):** Multi-day blocks in 2017–2018 and isolated rows in 2013 had month and day swapped (placing winter spikes into summer). Fixed with a 2-state chronological Viterbi dynamic program (`1,321` Darussalam timestamps corrected; duplicates dropped from `1,130` to `1`).
2. **2021 Excel serial datetimes (`Time = None`):** 2021 stored full fractional Excel serial datetimes in `Date` with `Time` left blank; parsing those recovered `3,527` valid PM2.5 hours in Jul–Dec 2021.
3. **Broken station rain sensor & patchy station weather:** Station `rain` had `95.9%` nonzero readings (`11,389` flatline hours) and `100%` missingness in 2020–2022 vs `2.2%` in 2024; station wind was `48–100%` missing in 2020/2023/2024. Replaced all weather inputs with **Open-Meteo ERA5** (`0.0%` missing).
4. **Missing 2023 archived-forecast variables & Set B optimism:** Open-Meteo's Previous Runs API lacked 5 of 6 weather variables (`rh`, `ws`, `wd`, `precip`, `pressure`) in 2023 and had a `+2.2 °C` temperature warm bias, exposing that `Set B`'s apparent advantage over `Set A` relied on retrospective ERA5 reanalysis rather than realistic operational forecasts.

---

## 5. Key Diagnostic Figures

![2024 Test Predicted vs Actual PM2.5 (t+24h)](reports/figures/08_pred_vs_actual_24h.png)
*2024 test daily time series and hourly scatter (`t+24h`, `LightGBM Set A`): tracks seasonality closely while underpredicting extreme spikes.*

![SHAP Summary (t+24h)](reports/figures/05_shap_summary_24h.png)
*SHAP beeswarm (`t+24h`): `pm25_current`, cooler `era5_temp`, winter `month_cos`, and higher `era5_pressure` drive higher PM2.5 predictions.*

![2017–2018 Chronological DD/MM Swap Fix](reports/figures/04_2017_2018_before_after_swap_fix.png)
*Darussalam 2017–2018 daily PM2.5 before vs after the Viterbi chronological `DD/MM` swap fix, removing artificial winter-in-summer spikes.*

- Station completeness & seasonality: [01_station_completeness.png](reports/figures/01_station_completeness.png), [02_dhaka_daily_pm25.png](reports/figures/02_dhaka_daily_pm25.png), [03_seasonality_diurnal.png](reports/figures/03_seasonality_diurnal.png)
- 2017–2018 chronological swap fix: [04_2017_2018_before_after_swap_fix.png](reports/figures/04_2017_2018_before_after_swap_fix.png)
- SHAP feature importance: [05_shap_summary_24h.png](reports/figures/05_shap_summary_24h.png), [06_shap_summary_48h.png](reports/figures/06_shap_summary_48h.png), [07_feature_importance_24h_48h.png](reports/figures/07_feature_importance_24h_48h.png)
- 2024 Test predicted vs actual & confusion matrix: [08_pred_vs_actual_24h.png](reports/figures/08_pred_vs_actual_24h.png), [09_pred_vs_actual_48h.png](reports/figures/09_pred_vs_actual_48h.png), [10_confusion_matrix_24h.png](reports/figures/10_confusion_matrix_24h.png)

For full plain-language error analysis, see [reports/findings.md](reports/findings.md).

---

## 6. Known Limitations
- **Single training station & live-feed spatial mismatch:** Trained only on `Darussalam (Mirpur)`. Multi-season comparison against US Embassy Dhaka (Baridhara, `DK1010001`) gave `r ≈ 0.78` in 2023 (`N = 563`) and `r ≈ 0.70` in 2024 (`N = 554`).
- **Single test year (`2024`):** Final test metrics reflect one calendar year (though 6-year rolling-origin evaluation on 2018–2024 also beat all baselines in every year).
- **Seasonal interval under-coverage in Winter & Post-Monsoon:** While overall test coverage of the conformalized 10–90% band is `79.5%` (24h) and `80.8%` (48h), coverage is lower in **Winter (`74.9%` at 24h, `77.0%` at 48h)** and **Post-Monsoon (`73.9%` at 24h, `71.5%` at 48h)** vs Monsoon (`85.6%` / `87.8%`).
- **2021 Feb–Jun gap:** Darussalam has `0%` PM2.5 measurements in Feb–Jun 2021 (`4,344h` gap).
- **Extreme spike underprediction:** Sudden early-morning winter plumes (`≥ 400 µg/m³`) are systematically underpredicted (`-106 µg/m³` bias for Hazardous hours).

---

## 7. Streamlit Dashboard

The app has four pages: **Forecast**, **History Explorer**, **Model Performance**, and **About / Data**. Forecasts use the Set A point models and conformalized 10–90% interval models. The app labels AirNow PM₂.₅ as measured and Open-Meteo weather as modeled.

![Forecast page preview](docs/screenshots/forecast-demo.png)

*Preview screenshot showing the labeled synthetic fallback while the live CSV and direct AirNow feed are unavailable. The value shown is not a live reading.*

### Run locally

From the repository root, install the full development stack and start the local entry point:

```bash
python -m pip install -r requirements-dev.txt
python -m streamlit run streamlit_app.py
```

The Streamlit Community Cloud entry point is `app/streamlit_app.py`. Its pinned, lighter dependency file is `app/requirements.txt` (the entry point and dependency file are together so Cloud selects the app stack instead of the training stack). `.streamlit/config.toml` contains the shared theme and server settings.

An optional `LIVE_PM25_CSV_URL` override can be set as an environment variable or Streamlit secret. For local secrets, copy `.streamlit/secrets.example.toml` to `.streamlit/secrets.toml`; never commit the latter. The default URL is the `live-data/recent_pm25.csv` file in the owner's GitHub repository.

### Data and fallback behavior

PM₂.₅ input is tried in this order: the configured `live-data` CSV, a direct AirNowTech request for the newest few hours, then an explicitly labeled synthetic demo series. If Open-Meteo weather is unavailable, the app keeps the PM₂.₅ input, supplies missing weather values to LightGBM, and shows a warning. Live inputs and weather are cached for 30 minutes. Readings older than 6 hours are marked delayed; readings older than 24 hours are labeled stale and forecasts are hidden.

The checked-in repo does not include CAMS-BD raw or processed files. After downloading the CAMS-BD archive from Mendeley and running the cleaning and weather preparation steps above, the owner can build the small local history/demo CSVs and parity fixture:

```bash
python -m src.data.make_app_data
python -m src.data.make_test_fixture
```

These generated measured data files and the parity fixture stay gitignored. Without the CAMS-BD download and prepared `data/processed/` parquet files, the history charts, measured demo sample, and training/inference parity fixture cannot be regenerated.

### Live-data workflow

`.github/workflows/update-pm25.yml` runs hourly and can also be started manually. It belongs on `raiyan-mahmud-git/dhaka-pm25-forecaster`: the job only runs in that repository, fetches missing/retryable AirNow hours through the existing AirNow module, keeps up to 400 hours of status-aware readings, and publishes only `recent_pm25.csv` on the orphan `live-data` branch. GitHub requires a manually triggered workflow to exist on the default branch; scheduled runs also use the default branch and may be delayed. After the owner merges this workflow to the default branch, use the manual workflow action for the first publication or an immediate refresh. The app will show its demo fallback until that branch and CSV exist and contain a valid reading.

### Streamlit Community Cloud

1. Push the `streamlit-app` branch to the owner's fork and choose **Create app** in Streamlit Community Cloud.
2. Select repository `raiyan-mahmud-git/dhaka-pm25-forecaster`, branch `streamlit-app`, and entry point `app/streamlit_app.py`.
3. In Advanced settings, choose Python `3.15` to match `.python-version`. Streamlit Community Cloud's current docs list released Python versions that still receive security updates as supported; Cloud defaults to Python 3.12.
4. Add `LIVE_PM25_CSV_URL` in Cloud Secrets only if overriding the default. No API token is required by this app.
5. After the owner merges the workflow to the default branch, run `Update recent AirNow PM2.5` manually once. Confirm that it creates/updates `live-data/recent_pm25.csv`; hourly runs then use the default branch workflow.

The screenshot above documents the offline/demo state. It does not show a live forecast or prove the external feeds are currently available.
