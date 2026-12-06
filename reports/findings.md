# Dhaka PM2.5 Forecaster — Phase 3 Honest Error Analysis & Findings

## 1. What the Deployable Model Does
The deployable model (`LightGBM Set A`, separate models for **24h** and **48h** ahead) predicts hourly **measured** PM2.5 at **Darussalam (Mirpur, Dhaka)** using:
- **Recent measured PM2.5 history** up to forecast time `t` (`pm25_current`, lags `1h–48h`, causal rolling means `6h–168h`, 24h std/diff).
- **Modeled weather** up to forecast time `t` from **Open-Meteo ERA5** (`temperature_2m`, `relative_humidity_2m`, `wind_speed_10m`, `wind_direction_10m` as `sin/cos`, `precipitation`, `surface_pressure`, plus 24h lags), aligned to Darussalam's `Asia/Dhaka` (UTC+6) hour-ending clock (`+1h` shift).
- **Calendar features** (`hour`, `month` as `sin/cos`, `dayofweek`, `is_weekend`, `season_id`).

We selected **Set A** (weather up to `t` only) over **Set B** (weather at target hour `t+h`) because when Set B is scored realistically using Open-Meteo's **archived NWP forecasts** (`previous-runs-api.open-meteo.com`) instead of retrospective ERA5 reanalysis, Set A beats Set B on both validation (`2023`) and test (`2024`) for both horizons.

---

## 2. How Much Better Is It Than Baselines? (2024 Test, Common Rows)
All models and baselines were evaluated on the exact same 2024 test hours where both `pm25_current` and target exist (`N = 6,401` for 24h; `N = 6,095` for 48h):

| Horizon | Model / Baseline | MAE (µg/m³) | 95% Weekly Bootstrap CI | F1 (`≥ 55.5`) | F1 (`≥ 35.5`) | Within-1-Cat Acc |
|---|---|---:|---|---:|---:|---:|
| **t+24h** | **`LightGBM Set A` (Deployable)** | **`31.82`–`32.79`** | **`[26.93, 38.71]`** | **`86.1%`** | **`90.4%`** | **`94.2%`** |
| **t+24h** | Damped Seasonal + Anomaly (`φ=0.505`) | `34.82` | `[28.54, 41.30]` | `85.5%` | `89.1%` | `92.8%` |
| **t+24h** | Persistence (`tomorrow = today`) | `41.65` | — | `82.2%` | `88.4%` | — |
| **t+24h** | Seasonal Mean `(month, hour)` | `37.47` | — | `80.4%` | `87.1%` | — |
| **t+48h** | **`LightGBM Set A` (Deployable)** | **`33.54`–`34.70`** | **`[28.53, 41.48]`** | **`84.1%`** | **`88.3%`** | **`92.7%`** |
| **t+48h** | Damped Seasonal + Anomaly (`φ=0.289`) | `36.66` | `[30.17, 43.63]` | `83.3%` | `87.6%` | `91.8%` |

- **Statistical significance (weekly block-bootstrap, 1,000 resamples):** The MAE improvement of `LightGBM Set A` over the strongest baseline (`damped_seasonal_anomaly`) has a 95% CI of **`[+1.12, +3.09] µg/m³`** at 24h and **`[+0.76, +3.13] µg/m³`** at 48h.
- **Decision accuracy:** On the primary app threshold (`≥ 55.5 µg/m³`, "Unhealthy" or worse), `LightGBM Set A` achieves **Precision `85.7%`, Recall `86.6%`, F1 `86.1%`** at 24h (`84.9% / 83.2% / 84.1%` at 48h). Within-one-EPA-category accuracy is **`94.2%`** (24h) and **`92.7%`** (48h).

---

## 3. Explainability (SHAP) — What Drives the Predictions?
- **24h model top drivers (mean `|SHAP|`):** `pm25_current` (`20.7`), `era5_temp` (`12.5`), `month_cos` (`7.7`), `pm25_lag_1h` (`5.9`), `era5_pressure` (`5.8`), `era5_temp_lag_24h` (`4.3`), `pm25_roll_mean_24h` (`3.2`), `era5_rh` (`3.1`).
- **48h model top drivers:** As persistence weakens over 48h, **weather & season** take over: `era5_temp` (`20.9`), `month_cos` (`11.4`), `era5_pressure` (`8.0`), `pm25_current` (`7.2`), `era5_temp_lag_24h` (`6.6`), `pm25_roll_mean_168h` (`3.6`), `era5_rh` (`3.2`).
- **Physical sense:** Cooler temperatures, higher surface pressure (winter subsidence/inversions), lower relative humidity, lower wind speed (`era5_ws`), and winter `month_cos` all push predicted PM2.5 upward — matching Dhaka's meteorology.
- **Redundancy note:** `pm25_current` and `pm25_lag_1h` are strongly collinear, as are `era5_temp` and `era5_temp_lag_24h` (and `month_cos` + `month`), so SHAP splits credit across correlated lags; this is harmless for LightGBM accuracy but means individual lag importances shouldn't be over-interpreted in isolation.

---

## 4. Where the Model Fails (Bias & Top 15 Misses)
- **Systematic underprediction of extreme spikes:**
  - Overall test bias (`pred − actual`) is **`-6.0 µg/m³`** (24h) and **`-8.6 µg/m³`** (48h).
  - By season (24h / 48h): Winter `-3.1 / -5.5`, Monsoon `-4.6 / -5.3`, Pre-Monsoon `-7.6 / -11.9`, Post-Monsoon `-20.9 / -28.3`.
  - On high-pollution hours (`actual ≥ 150 µg/m³`), mean bias is **`-50.8 µg/m³`** (24h) and **`-58.6 µg/m³`** (48h). On Hazardous hours (`actual ≥ 225.5 µg/m³`), bias reaches **`-105.9`** (24h) and **`-115.9`** (48h).
- **15 largest 24h misses on 2024 test:**
  - All 15 occurred when `actual` spiked to **`473–641 µg/m³`** (mostly Feb–Mar and Oct–Dec early-morning hours `03:00–08:00`), while the model predicted `81–204 µg/m³` (regression-to-the-mean on sudden local/nocturnal plumes).
  - **3 of the 15** misses occurred on rows with missing `pm25_current` or lag features (`n_nan_lags = 1..3`); the remaining **12 of 15** had complete PM2.5 lags, including cases where `pm25_current` was only `15–68 µg/m³` 24h earlier (`2024-02-13`, `2024-03-24`, `2024-10-31`) before a sharp overnight spike.
- **Log-target experiment:** Training on `log1p(PM2.5)` **worsened** validation MAE (`35.98` vs `35.23` at 24h; `39.34` vs `38.67` at 48h) and `F1 >= 55.5`, so we **kept the linear target**.

---

## 5. Uncertainty Bands (10th–90th Percentile + Conformal Calibration)
We trained LightGBM quantile models (`q10`, `q50`, `q90`) for both horizons targeting an **80% prediction interval**:
- **t+24h:** Raw validation coverage was **`75.0%`** (within 5 points of 80%, so no conformal adjustment needed); test coverage is **`74.4%`** (mean band width `82.5 µg/m³`; seasonal test coverage: Winter `71.9%`, Pre-Monsoon `74.6%`, Monsoon `77.7%`, Post-Monsoon `68.8%`).
- **t+48h:** Raw validation coverage was **`71.7%`** (>5 points below 80%), so we calibrated a **Conformalized Quantile Regression (CQR)** margin strictly on validation (`delta = +6.56 µg/m³`). Calibrated coverage reached **`80.0%` on validation** and **`80.8%` on test** (mean width `98.8 µg/m³`; Winter `77.0%`, Pre-Monsoon `78.3%`, Monsoon `87.8%`, Post-Monsoon `71.5%`).
- **What this means for users:** The shaded `[q10, q90]` band covers ~75–81% of actual outcomes, widening naturally in winter and narrowing in monsoon, while still warning users that extreme >400 µg/m³ spikes can exceed the upper bound.

---

## 6. Known Limitations & Live-Source Compatibility
1. **Single training station:** Trained only on `Darussalam (Mirpur)` CAMS-BD measurements (`2012–2024`).
2. **2021 gap:** Darussalam has 0% data in Feb–Jun 2021 (`4,344h` gap).
3. **Modeled weather:** Uses Open-Meteo ERA5 reanalysis (`0.25°` grid) rather than station meteorology (which had 48–100% missingness in recent years).
4. **Live-feed compatibility (US Embassy Dhaka vs Darussalam):**
   - Comparing `973` overlapping hours in 2024 (Jan 1–14 + Jul 1–14, AirNowTech `DK1010001` vs Darussalam) gave **`r = 0.8320`**, mean offset `+5.54 µg/m³` (`US Embassy 113.14` vs `Darussalam 107.60`), linear fit `Dar ≈ 14.37 + 0.824 * US_Embassy`.
   - Replacing Darussalam's PM2.5 inputs with **raw** US Embassy readings increased 24h MAE by only **`+1.39 µg/m³`** (`27.04 → 28.43`); **rescaling** via the linear fit gave **`26.94 µg/m³`** (`-0.10`). The original note omitted its offset parameter and exact row list; available analysis conventions indicate it used UTC+7, matching `src/data/airnow.py`, but the precise historical `+1.39` cannot be independently reproduced from the recorded details alone. A full 2023–2024 model-based offset audit is in [`airnow_offset_analysis.md`](airnow_offset_analysis.md).

---

## 7. Recommendations for the Streamlit App (Phase 4)
1. **Deploy `LightGBM Set A`** (`best_model_24h.joblib`, `best_model_48h.joblib`) with **`q10` / `q90` quantile bands** (applying `delta = 6.56 µg/m³` to 48h).
2. **Show uncertainty honestly:** Display the `[q10, q90]` range alongside the point forecast and note that sudden winter spikes can exceed the upper bound.
3. **Label data sources clearly:** Mark live PM2.5 (AQICN / US Embassy Dhaka) as **MEASURED (different Dhaka site, ~+5.5 µg/m³ offset vs Darussalam)** and Open-Meteo weather as **MODELED**.
4. **Handle missing/stale live inputs gracefully:** Because `LightGBM Set A` handles `NaN`s natively, brief feed outages won't crash the app — show a clear warning banner when `pm25_current` is stale or missing.

---

## 8. Additional Pre-Phase 4 Verification Checks

### 8.1 Extreme Spikes (`≥ 400 µg/m³`) vs US Embassy Dhaka
- **Counts of `≥ 400 µg/m³` hours at Darussalam:** `train`: `447 / 71,505` (`0.625%`), `val`: `153 / 8,114` (`1.886%`), `test`: `68 / 7,261` (`0.937%`).
- **Clustering:** The top 15 24h misses on 2024 test span **13 distinct dates** (not one isolated day).
- **Cross-check with US Embassy Dhaka (AirNowTech `DK1010001`):** For all `68 / 68` hours `≥ 400 µg/m³` in 2024, US Embassy Dhaka confirmed severe pollution (`≥ 200 µg/m³`) in **45 / 68 (`66%`)** hours, and `13 / 15` top-15 misses showed `159–362 µg/m³` at Baridhara (`~9 km` away). These are genuine pollution episodes, **so all `≥ 400 µg/m³` targets are kept**.

### 8.2 24h Conformal Uncertainty & `q90` Warning Signal
- **24h CQR (`delta = +3.68 µg/m³`, calibrated on val):** `val` coverage **`80.0%`** (width `95.8`), `test` coverage **`79.5%`** (width `89.8`; Winter `74.9%`, Pre-Monsoon `78.6%`, Monsoon `85.6%`, Post-Monsoon `73.9%`).
- **48h CQR (`delta = +6.56 µg/m³`, calibrated on val):** `val` coverage **`80.0%`** (width `103.5`), `test` coverage **`80.8%`** (width `98.8`; Winter `77.0%`, Pre-Monsoon `78.3%`, Monsoon `87.8%`, Post-Monsoon `71.5%`).
- **`q90` as a warning signal for `actual ≥ 55.5 µg/m³` (Test):**
  - **24h:** `q90 (raw)` Precision `71.3%`, **Recall `97.1%`**, F1 `82.3%` (`q90 CQR`: Recall **`98.3%`**, Prec `68.2%`) vs `q50` Prec `88.2%`, Recall `81.5%`, F1 `84.7%`.
  - **48h:** `q90 (raw)` Precision `73.1%`, **Recall `96.1%`**, F1 `83.0%` (`q90 CQR`: Recall **`98.3%`**, Prec `65.5%`) vs `q50` Prec `88.6%`, Recall `77.1%`, F1 `82.5%`.

### 8.3 Multi-Season US Embassy Rescaling & Runtime Feed Design
- **Multi-season rescaling (2 days/month, fit on 2023 `N = 563` → eval on 2024 `N = 554`):**
  - 2023 linear fit: `Dar ≈ 23.76 + 0.860 * US_Embassy` (`r = 0.7824`).
  - 2024 eval (`r = 0.6994`): **raw MAE `33.12` vs rescaled MAE `34.33`**. Rescaling slightly improved Pre-Monsoon (`35.3` vs `36.9`) but hurt Monsoon (`22.2` vs `17.9`) and Post-Monsoon (`36.6` vs `33.6`) due to the `+23.76` intercept. **Recommendation: use raw US Embassy µg/m³ without global linear rescaling.**
- **Runtime lag-feature architecture for the app:**
  - **AQICN (`/feed/dhaka/?token=...`)** provides current AQI (`iaqi.pm25`, which requires inverse EPA AQI → µg/m³ conversion) but **not** 48h hourly history.
  - **AirNowTech (`files.airnowtech.org/airnow/YYYY/YYYYMMDD/HourlyData_YYYYMMDDHH.dat`)** provides **48+ hours of hourly measured µg/m³** for `DK1010001` (with ~1–2h UTC lag, no key needed).
  - **Recommended app design:** Fetch current reading from **AQICN** (if token set) + last **48–168h** of hourly measured PM2.5 from **AirNowTech** (leaving any missing hours as `NaN`, which `LightGBM Set A` handles natively). **Fallback:** If live measured feeds are unavailable, fall back to the bundled recent sample / last-known value with a clear warning banner (and optionally **Open-Meteo Air Quality API** `air-quality-api.open-meteo.com`, clearly labeled **MODELED**).

### 8.4 Operational Weather at Time `t` (Historical Forecast API vs ERA5 in Set A)
- Replacing 2024 ERA5 weather at `t` and `t-24h` in `LightGBM Set A` with Open-Meteo's operational **Historical Forecast API** (`+1h` hour-ending aligned):
  - **t+24h (`N = 7,238`):** ERA5 `33.01` (`54.6%` Acc) vs Historical Forecast `33.01` (`54.6%` Acc) — **Diff: `+0.00 MAE, +0.0% Acc`**.
  - **t+48h (`N = 7,214`):** ERA5 `34.79` (`51.4%` Acc) vs Historical Forecast `34.80` (`51.4%` Acc) — **Diff: `+0.01 MAE, -0.0% Acc`**.
- **Conclusion:** Operational weather at `t` causes **zero** meaningful degradation (`< 0.01 µg/m³`), so **no retraining is needed**.

### 8.5 AirNowTech Time-Offset Selection (Full 2023–2024 Overlap)
- Scored the deployed Set A 24h and 48h models using Embassy-derived PM2.5 features aligned at UTC+6, +7, and +8, against Darussalam targets on identical rows per horizon (`N = 15,254` at 24h; `N = 15,253` at 48h).
- **24h overall MAE:** +6 `34.84`, +7 `34.64`, +8 `34.68` µg/m³. **48h:** +6 `37.21`, +7 `37.13`, +8 `37.17` µg/m³. +7 beats +8 by only about `0.04 µg/m³` at each horizon, so the model-based evidence is a weak preference. We retain +7h per the specified <0.3 µg/m³ tie-break rule.
- The lag-correlation curve peaks at lag `−2h` for +6, `−1h` for +7, and `0h` for +8 (all `r ≈ 0.810`), illustrating why correlation alone favors +8 timestamp matching while the deployed forecast models slightly favor +7. Full seasonal MAEs, row counts, and the −12h…+12h correlation curve are in [`airnow_offset_analysis.md`](airnow_offset_analysis.md) and [`airnow_lag_curve.csv`](airnow_lag_curve.csv).
