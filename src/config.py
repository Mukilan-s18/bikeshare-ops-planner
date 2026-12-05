"""Project configuration, constants, paths, and operator-facing metadata."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
DOCS_DIR = ROOT_DIR / "docs"

RAW_HOUR_CSV = DATA_RAW_DIR / "hour.csv"

# Split horizons (in days)
TEST_DAYS = 28
CAL_DAYS = 56       # Out-of-sample rolling conformal calibration window strictly before test
VAL_DAYS = 56       # Tuning validation window strictly before test (inside pre-test period)

# UCI Bike Sharing scaling factors (from data/raw/Readme.txt)
TEMP_SCALE_C = 41.0
ATEMP_SCALE_C = 50.0
HUM_SCALE_PCT = 100.0
WIND_SCALE_KMH = 67.0

# Forecast-time weather uncertainty simulation parameters
WEATHER_NOISE_SEED = 42
TEMP_NOISE_STD_C = 2.0
HUM_NOISE_STD = 0.06
WIND_NOISE_STD = 0.05
WEATHERSIT_FLIP_PROB = 0.08

# Strict zero-leakage column definitions
LEAKAGE_COLUMNS = ("instant", "casual", "registered", "cnt")

# Known / forecasted exogenous features available at 11:59 PM prior to target day
EXOG_FEATURES = [
    "season",
    "yr",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
]

# Subset passed into Nixtla MLForecast (hour, weekday, month are generated natively by date_features)
ML_EXOG_FEATURES = [
    "season",
    "yr",
    "holiday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
]

WEATHER_LABELS = {
    1: "Clear / Partly Cloudy",
    2: "Mist / Cloudy",
    3: "Light Rain / Snow",
    4: "Heavy Rain / Storm",
}

WEEKDAY_NAMES = {
    0: "Sunday",
    1: "Monday",
    2: "Tuesday",
    3: "Wednesday",
    4: "Thursday",
    5: "Friday",
    6: "Saturday",
}

SEASON_LABELS = {
    1: "Winter / Early Spring",
    2: "Spring / Summer",
    3: "Summer / Fall",
    4: "Fall / Early Winter",
}

# Conformal Prediction settings
CONFORMAL_ALPHA = 0.10  # 90% Prediction Intervals
UNCERTAINTY_RATIO_THRESHOLD = 1.50
