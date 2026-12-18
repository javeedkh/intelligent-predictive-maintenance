"""Input and dataset validation utilities."""

from __future__ import annotations

from typing import Dict, List, Tuple
import pandas as pd

from config.settings import (
    REQUIRED_DATASET_COLUMNS,
    SENSOR_PHYSICAL_BOUNDS,
    VALID_PRODUCT_TYPES,
)


def validate_dataset_dataframe(df: pd.DataFrame) -> Tuple[bool, List[str], List[str]]:
    """
    Validate an uploaded or downloaded predictive maintenance CSV dataframe.

    Returns:
        (is_valid, errors, warnings)
    """
    errors: List[str] = []
    warnings: List[str] = []

    if df is None or df.empty:
        errors.append("The dataset is empty or could not be parsed as a valid CSV.")
        return False, errors, warnings

    missing_cols = [col for col in REQUIRED_DATASET_COLUMNS if col not in df.columns]
    if missing_cols:
        errors.append(
            f"Missing required UCI AI4I 2020 columns: {', '.join(missing_cols)}. "
            "Please upload the official AI4I 2020 Predictive Maintenance CSV."
        )
        return False, errors, warnings

    numeric_cols = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "Machine failure",
    ]
    for col in numeric_cols:
        coerced = pd.to_numeric(df[col], errors="coerce")
        non_numeric_count = int(coerced.isna().sum() - df[col].isna().sum())
        if non_numeric_count > 0:
            errors.append(
                f"Column '{col}' contains {non_numeric_count} non-numeric value(s)."
            )

    if errors:
        return False, errors, warnings

    target_vals = set(pd.to_numeric(df["Machine failure"], errors="coerce").dropna().unique())
    if not target_vals.issubset({0, 1}):
        errors.append(
            f"Target column 'Machine failure' must contain only 0 and 1, found: {sorted(target_vals)}."
        )
        return False, errors, warnings

    invalid_types = set(df["Type"].dropna().astype(str).str.strip().unique()) - set(VALID_PRODUCT_TYPES)
    if invalid_types:
        warnings.append(
            f"Unexpected product 'Type' values detected ({sorted(invalid_types)}); "
            "expected L, M, or H."
        )

    if len(df) < 50:
        errors.append(
            f"Dataset has only {len(df)} rows; at least 50 records are required for stratified splitting and training."
        )
        return False, errors, warnings

    missing_total = int(df[REQUIRED_DATASET_COLUMNS].isna().sum().sum())
    if missing_total > 0:
        warnings.append(f"Dataset contains {missing_total} missing values that will be cleaned.")

    dup_count = int(df.duplicated().sum())
    if dup_count > 0:
        warnings.append(f"Dataset contains {dup_count} exact duplicate rows that will be removed.")

    return True, errors, warnings


def validate_sensor_reading(
    product_type: str,
    air_temp_k: float,
    process_temp_k: float,
    rotational_speed_rpm: float,
    torque_nm: float,
    tool_wear_min: float,
    vibration_mm_s: float | None = None,
    pressure_bar: float | None = None,
    voltage_v: float | None = None,
) -> Tuple[bool, List[str]]:
    """Validate manual or simulated sensor reading inputs before running inference."""
    errors: List[str] = []

    if product_type not in VALID_PRODUCT_TYPES:
        errors.append(f"Product Type must be one of {VALID_PRODUCT_TYPES}, got '{product_type}'.")

    checks: Dict[str, float] = {
        "Air temperature [K]": air_temp_k,
        "Process temperature [K]": process_temp_k,
        "Rotational speed [rpm]": rotational_speed_rpm,
        "Torque [Nm]": torque_nm,
        "Tool wear [min]": tool_wear_min,
    }
    for name, val in checks.items():
        low, high = SENSOR_PHYSICAL_BOUNDS[name]
        if val is None or pd.isna(val):
            errors.append(f"{name} cannot be empty.")
        elif val < low or val > high:
            errors.append(f"{name} ({val:.2f}) is outside valid bounds [{low}, {high}].")

    if process_temp_k < air_temp_k - 20.0:
        errors.append(
            "Process temperature is implausibly lower than Air temperature (>20 K below ambient)."
        )

    if vibration_mm_s is not None and (vibration_mm_s < 0.0 or vibration_mm_s > 100.0):
        errors.append("Simulated vibration must be between 0 and 100 mm/s.")
    if pressure_bar is not None and (pressure_bar < 0.0 or pressure_bar > 100.0):
        errors.append("Simulated pressure must be between 0 and 100 bar.")
    if voltage_v is not None and (voltage_v < 0.0 or voltage_v > 1000.0):
        errors.append("Simulated voltage must be between 0 and 1000 V.")

    return len(errors) == 0, errors
