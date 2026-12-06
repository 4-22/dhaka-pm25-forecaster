# AirNowTech UTC Offset Audit

Full overlap: 2023-01-01 through 2024-12-31. Retrieved 17,344 valid hourly DK1010001 observations of 17,544 requested UTC hours. For each horizon, the same target-time rows were used for all offsets (+6/+7/+8); model inputs were the deployed LightGBM Set A features rebuilt from Embassy PM2.5 plus the existing ERA5 and calendar inputs. MAE is against Darussalam target PM2.5 at t+h. Seasons are assigned by target timestamp.

## 24h model (N=15,254)

| Target season | +6h MAE | +7h MAE | +8h MAE | Rows |
|---|---:|---:|---:|---:|
| Winter | 54.80 | 54.21 | 54.17 | 5,025 |
| Pre-Monsoon | 36.72 | 36.60 | 36.71 | 3,821 |
| Monsoon | 15.58 | 15.63 | 15.62 | 5,191 |
| Post-Monsoon | 28.63 | 28.82 | 29.18 | 1,217 |
| **Overall** | **34.84** | **34.64** | **34.68** | **15,254** |

## 48h model (N=15,253)

| Target season | +6h MAE | +7h MAE | +8h MAE | Rows |
|---|---:|---:|---:|---:|
| Winter | 57.63 | 57.45 | 57.55 | 5,019 |
| Pre-Monsoon | 39.17 | 39.07 | 39.06 | 3,826 |
| Monsoon | 17.06 | 17.06 | 17.05 | 5,191 |
| Post-Monsoon | 32.75 | 32.88 | 32.99 | 1,217 |
| **Overall** | **37.21** | **37.13** | **37.17** | **15,253** |

## Lag correlation

Pearson r between Darussalam PM2.5 at timestamp t and AirNow PM2.5 labeled at t + lag, across the full valid 2023–2024 overlap. The complete curve (r and pair count at lags −12 to +12) is in [airnow_lag_curve.csv](airnow_lag_curve.csv). The peaks are +6h: lag −2 (r=0.8100), +7h: lag −1 (r=0.8099), +8h: lag 0 (r=0.8096). Correlation therefore favors +8h for timestamp alignment; it does not measure forecast-model performance.

## Decision

+7h has the lowest model MAE overall at 24h (34.64 versus 34.68 at +8h) and 48h (37.13 versus 37.17 at +8h). The advantage is only 0.04 µg/m³ at either horizon, far below the 0.3 tie-break threshold; retain +7h. The chosen offset is therefore a weak preference under model scoring, not a clear winner.

## Earlier +1.39 µg/m³ result

The prior finding in [findings.md](findings.md) did not record its offset parameter or exact row list. The analysis and current ingestion convention indicate it used +7h (UTC+7 hour-ending), which matches `src/data/airnow.py`; that historical result cannot be independently verified to the exact +1.39 value from the recorded details alone.
