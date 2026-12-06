"""Central configuration for VoltMetric AI (UCI Steel Industry Energy Consumption)."""

from pathlib import Path

# Directories
ML_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = ML_ROOT.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

ARTIFACTS_DIR = ML_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
REPORTS_DIR = ARTIFACTS_DIR / "reports"
FIGURES_DIR = ARTIFACTS_DIR / "figures"

RAW_CSV_PATH = DATA_RAW_DIR / "Steel_industry_data.csv"
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/851/steel+industry+energy+consumption.zip"

# Reproducibility & Split
RANDOM_SEED = 42
TRAIN_RATIO = 0.80  # Chronological split: earliest 80% train, latest 20% holdout test
N_CV_SPLITS = 5     # TimeSeriesSplit folds inside training set

# Exact UCI Steel Industry Column Schema
DATE_COL = "date"
TARGET_COL = "Usage_kWh"
LEAKAGE_COLS = ["CO2(tCO2)"]

NUMERIC_BASE_COLS = [
    "Lagging_Current_Reactive.Power_kVarh",
    "Leading_Current_Reactive_Power_kVarh",
    "Lagging_Current_Power_Factor",
    "Leading_Current_Power_Factor",
    "NSM",
]

CATEGORICAL_BASE_COLS = [
    "WeekStatus",
    "Day_of_week",
    "Load_Type",
]

BASE_FEATURE_COLS = NUMERIC_BASE_COLS + CATEGORICAL_BASE_COLS

# Reference conversion factors (editable by user in web deployment)
# Default PLN Industri I-3 / Indonesia grid emission factor (Dirjen Ketenagalistrikan)
DEFAULT_ELECTRICITY_TARIFF_IDR_PER_KWH = 1114.74  # Rp / kWh (PLN I-3 TM reference)
DEFAULT_CO2_FACTOR_KG_PER_KWH = 0.78              # kg CO2 / kWh (Indonesia grid reference)
UCI_DATASET_CO2_FACTOR_TON_PER_KWH = 0.000462     # Derived empirically from UCI Steel dataset

# Physical input metadata for validation and frontend forms
FEATURE_METADATA = {
    "Lagging_Current_Reactive.Power_kVarh": {
        "label": "Lagging Current Reactive Power",
        "unit": "kVarh",
        "min": 0.0,
        "max": 100.0,
        "default": 13.04,
        "group": "Reactive Power",
    },
    "Leading_Current_Reactive_Power_kVarh": {
        "label": "Leading Current Reactive Power",
        "unit": "kVarh",
        "min": 0.0,
        "max": 30.0,
        "default": 3.87,
        "group": "Reactive Power",
    },
    "Lagging_Current_Power_Factor": {
        "label": "Lagging Current Power Factor",
        "unit": "%",
        "min": 0.0,
        "max": 100.0,
        "default": 80.58,
        "group": "Power Factor",
    },
    "Leading_Current_Power_Factor": {
        "label": "Leading Current Power Factor",
        "unit": "%",
        "min": 0.0,
        "max": 100.0,
        "default": 84.37,
        "group": "Power Factor",
    },
    "NSM": {
        "label": "Seconds from Midnight (NSM)",
        "unit": "s",
        "min": 0,
        "max": 86400,
        "default": 42750,
        "group": "Schedule",
    },
    "WeekStatus": {
        "label": "Week Status",
        "options": ["Weekday", "Weekend"],
        "default": "Weekday",
        "group": "Schedule",
    },
    "Day_of_week": {
        "label": "Day of Week",
        "options": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
        "default": "Wednesday",
        "group": "Schedule",
    },
    "Load_Type": {
        "label": "Load Type",
        "options": ["Light_Load", "Medium_Load", "Maximum_Load"],
        "default": "Medium_Load",
        "group": "Schedule",
    },
}
