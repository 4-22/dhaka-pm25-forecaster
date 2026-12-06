"""Project-wide configuration, paths, split dates, and EPA AQI breakpoints."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw" / "CAMS-BD"
PROCESSED_DIR = DATA_DIR / "processed"
SAMPLE_DIR = DATA_DIR / "sample"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RANDOM_SEED = 42
TARGET_STATION = "Darussalam"

# Chronological split boundaries with a 48-hour purge buffer between splits.
# Purging the last 48h of train (2022-12-30..31) and val (2023-12-30..31) ensures
# no t+48h target crosses into the next split, and test/val 48h lags only look
# back into the purge buffer rather than into the previous split's rows.
TRAIN_END = "2022-12-29 23:00:00"
VAL_START = "2023-01-01 00:00:00"
VAL_END = "2023-12-29 23:00:00"
TEST_START = "2024-01-01 00:00:00"
TEST_END = "2024-12-31 23:00:00"

# Expanding-window rolling-origin evaluation years (each with a 48h purge buffer)
ROLLING_ORIGIN_EVAL_YEARS = [2018, 2019, 2020, 2022, 2023, 2024]

# US EPA 2024 revised PM2.5 AQI breakpoints (ug/m3, 24h-equivalent scale)
EPA_PM25_CATEGORIES = [
    ("Good", 0.0, 9.0, "#00e400", "Air quality is satisfactory; enjoy outdoor activities."),
    ("Moderate", 9.1, 35.4, "#ffff00", "Acceptable; unusually sensitive people should consider limiting prolonged outdoor exertion."),
    ("Unhealthy for Sensitive Groups", 35.5, 55.4, "#ff7e00", "Sensitive groups (children, elderly, asthma/heart conditions) should reduce prolonged outdoor activity."),
    ("Unhealthy", 55.5, 125.4, "#ff0000", "Everyone may begin to experience health effects; limit prolonged outdoor exertion."),
    ("Very Unhealthy", 125.5, 225.4, "#8f3f97", "Health alert: everyone should avoid prolonged or heavy outdoor exertion."),
    ("Hazardous", 225.5, float("inf"), "#7e0023", "Health warning of emergency conditions: stay indoors and avoid outdoor activity."),
]
