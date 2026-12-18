"""Application configuration and constants for Intelligent Predictive Maintenance System."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
RUNTIME_DATA_DIR = (
    Path(os.getenv("TMPDIR", "/tmp")) / "predictive-maintenance"
    if os.getenv("VERCEL")
    else DATA_DIR
)
DATABASE_DIR = RUNTIME_DATA_DIR / "database"

def _configured_path(name: str, default: Path) -> Path:
    path = Path(os.getenv(name, str(default)))
    return path if path.is_absolute() else BASE_DIR / path


RAW_DATA_DIR = _configured_path("RAW_DATA_DIR", RUNTIME_DATA_DIR / "raw")
PROCESSED_DATA_DIR = _configured_path("PROCESSED_DATA_DIR", RUNTIME_DATA_DIR / "processed")
MODELS_DIR = _configured_path("MODELS_DIR", RUNTIME_DATA_DIR / "models")

for _directory in (RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, DATABASE_DIR):
    _directory.mkdir(parents=True, exist_ok=True)

DATABASE_PATH = _configured_path(
    "DATABASE_PATH", DATABASE_DIR / "predictive_maintenance.db"
)

RAW_DATASET_PATH = RAW_DATA_DIR / "ai4i2020.csv"
PROCESSED_DATASET_PATH = PROCESSED_DATA_DIR / "ai4i2020_cleaned.csv"

UCI_DATASET_ZIP_URL = os.getenv(
    "UCI_DATASET_URL",
    "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip",
)
UCI_DATASET_CSV_URL = os.getenv(
    "UCI_CSV_DIRECT_URL",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv",
)
UCI_DATASET_PAGE_URL = (
    "https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset"
)

# Official UCI AI4I 2020 columns
TARGET_COLUMN = "Machine failure"
LEAKAGE_COLUMNS = ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF", TARGET_COLUMN]
FAILURE_MODE_COLUMNS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
IDENTIFIER_COLUMNS = ["UDI", "Product ID"]

RAW_SENSOR_FEATURE_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

REQUIRED_DATASET_COLUMNS = IDENTIFIER_COLUMNS + RAW_SENSOR_FEATURE_COLUMNS + [TARGET_COLUMN]

ENGINEERED_FEATURE_COLUMNS = [
    "temp_diff_k",
    "mechanical_power_w",
    "torque_wear_product",
    "speed_torque_ratio",
]

MODEL_NUMERIC_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "temp_diff_k",
    "mechanical_power_w",
    "torque_wear_product",
    "speed_torque_ratio",
]

MODEL_CATEGORICAL_FEATURES = ["Type"]

ALL_MODEL_FEATURES = MODEL_CATEGORICAL_FEATURES + MODEL_NUMERIC_FEATURES

VALID_PRODUCT_TYPES = ("L", "M", "H")

# Default Risk Thresholds (application display thresholds, configurable by administrators)
DEFAULT_RISK_THRESHOLDS = {
    "low_max": 0.20,
    "moderate_max": 0.50,
    "high_max": 0.75,
}

# Default Sensor Operating Limits for Rule-Based Alerts & Simulation Bounds
DEFAULT_SENSOR_LIMITS = {
    "air_temp_c_max": 40.0,       # ~313.15 K
    "process_temp_c_max": 48.0,   # ~321.15 K
    "rpm_min": 1100.0,
    "rpm_max": 2600.0,
    "torque_max": 60.0,
    "tool_wear_max": 200.0,
    "vibration_mm_s_max": 7.5,    # Simulated sensor limit
    "pressure_bar_min": 4.0,      # Simulated sensor limit
    "pressure_bar_max": 9.0,      # Simulated sensor limit
    "voltage_v_min": 210.0,       # Simulated sensor limit
    "voltage_v_max": 250.0,       # Simulated sensor limit
}

# Physical sanity validation bounds for uploaded datasets and manual inputs
SENSOR_PHYSICAL_BOUNDS = {
    "Air temperature [K]": (250.0, 420.0),
    "Process temperature [K]": (260.0, 500.0),
    "Rotational speed [rpm]": (0.0, 10000.0),
    "Torque [Nm]": (0.0, 500.0),
    "Tool wear [min]": (0.0, 1000.0),
}

DEFAULT_SIMULATION_SEED = int(os.getenv("SIMULATION_SEED", "42"))

APP_TITLE = "INTELLIGENT PREDICTIVE MAINTENANCE"
APP_SUBTITLE = "AI-Powered Industrial Equipment Monitoring and Failure Prediction."

MACHINE_TYPES = [
    "CNC Milling Center",
    "Industrial Lathe",
    "Hydraulic Press",
    "Centrifugal Pump",
    "Rotary Compressor",
    "Conveyor Drive Unit",
]

DEPARTMENTS = [
    "Machining Line A",
    "Machining Line B",
    "Assembly Bay 1",
    "Thermal Processing",
    "Packaging & Handling",
    "Utilities & Compression",
]

OPERATING_STATUSES = [
    "Operational",
    "Under Inspection",
    "Maintenance Scheduled",
    "Offline",
]

SIMULATION_PROFILES = [
    "Normal operation",
    "Gradual temperature increase",
    "Increased vibration",
    "Pressure instability",
    "RPM fluctuation",
    "Combined abnormal sensor conditions",
]
