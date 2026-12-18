"""Data cleaning, invalid reading detection, and exploratory summary utilities."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from config.settings import (
    FAILURE_MODE_COLUMNS,
    RAW_SENSOR_FEATURE_COLUMNS,
    SENSOR_PHYSICAL_BOUNDS,
    TARGET_COLUMN,
    VALID_PRODUCT_TYPES,
)


def clean_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Clean raw UCI AI4I 2020 dataframe without introducing target leakage.

    Steps:
    1. Drop exact duplicates and duplicate UDI rows.
    2. Coerce numeric sensor columns and target to numeric types.
    3. Drop rows missing the target variable.
    4. Normalize product Type and impute missing legitimate sensor values via median/mode.
    5. Detect and remove physically invalid sensor readings.
    """
    cleaned = df.copy()
    initial_rows = int(len(cleaned))

    # 1. Duplicates
    exact_dups = int(cleaned.duplicated().sum())
    if exact_dups > 0:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    udi_dups = 0
    if "UDI" in cleaned.columns:
        udi_dups = int(cleaned.duplicated(subset=["UDI"]).sum())
        if udi_dups > 0:
            cleaned = cleaned.drop_duplicates(subset=["UDI"]).reset_index(drop=True)

    # 2. Type coercion
    numeric_cols = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        TARGET_COLUMN,
    ]
    for col in numeric_cols:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    missing_before = {col: int(cleaned[col].isna().sum()) for col in cleaned.columns}

    # 3. Drop missing target
    missing_target_rows = int(cleaned[TARGET_COLUMN].isna().sum())
    if missing_target_rows > 0:
        cleaned = cleaned.dropna(subset=[TARGET_COLUMN]).reset_index(drop=True)
    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype(int)

    # 4. Normalize Type & impute missing sensor values
    cleaned["Type"] = cleaned["Type"].astype(str).str.strip().str.upper()
    invalid_type_mask = ~cleaned["Type"].isin(VALID_PRODUCT_TYPES)
    invalid_type_rows = int(invalid_type_mask.sum())
    if invalid_type_rows > 0:
        mode_type = cleaned.loc[~invalid_type_mask, "Type"].mode()
        fill_type = mode_type.iloc[0] if not mode_type.empty else "M"
        cleaned.loc[invalid_type_mask, "Type"] = fill_type

    imputed_counts: Dict[str, int] = {}
    for col in [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
    ]:
        na_count = int(cleaned[col].isna().sum())
        if na_count > 0:
            cleaned[col] = cleaned[col].fillna(float(cleaned[col].median()))
        imputed_counts[col] = na_count

    # 5. Detect physically invalid readings
    invalid_mask = pd.Series(False, index=cleaned.index)
    invalid_reasons: Dict[str, int] = {}
    for col, (low, high) in SENSOR_PHYSICAL_BOUNDS.items():
        bad = (cleaned[col] < low) | (cleaned[col] > high)
        # RPM == 0 is invalid for active machining records in AI4I
        if col == "Rotational speed [rpm]":
            bad = bad | (cleaned[col] <= 0)
        count = int(bad.sum())
        invalid_reasons[col] = count
        invalid_mask = invalid_mask | bad

    invalid_sensor_rows = int(invalid_mask.sum())
    if invalid_sensor_rows > 0:
        cleaned = cleaned.loc[~invalid_mask].reset_index(drop=True)

    failure_count = int(cleaned[TARGET_COLUMN].sum())
    final_rows = int(len(cleaned))
    failure_rate = float(failure_count / final_rows) if final_rows > 0 else 0.0

    # Failure mode summary (for EDA inspection ONLY, never used as model input)
    mode_counts: Dict[str, int] = {}
    for mcol in FAILURE_MODE_COLUMNS:
        if mcol in cleaned.columns:
            mode_counts[mcol] = int(pd.to_numeric(cleaned[mcol], errors="coerce").fillna(0).sum())

    summary: Dict[str, Any] = {
        "initial_rows": initial_rows,
        "final_rows": final_rows,
        "exact_duplicates_removed": exact_dups,
        "udi_duplicates_removed": udi_dups,
        "missing_target_rows_removed": missing_target_rows,
        "invalid_type_rows_normalized": invalid_type_rows,
        "invalid_sensor_rows_removed": invalid_sensor_rows,
        "invalid_reasons": invalid_reasons,
        "missing_before": missing_before,
        "imputed_counts": imputed_counts,
        "failure_count": failure_count,
        "non_failure_count": int(final_rows - failure_count),
        "failure_rate": failure_rate,
        "failure_mode_counts": mode_counts,
        "product_type_distribution": cleaned["Type"].value_counts().to_dict(),
        "descriptive_stats": cleaned[
            [c for c in RAW_SENSOR_FEATURE_COLUMNS if c != "Type"]
        ]
        .describe()
        .round(3)
        .to_dict(),
    }

    return cleaned, summary
