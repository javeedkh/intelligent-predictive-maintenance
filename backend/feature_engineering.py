"""Leakage-free feature engineering for industrial predictive maintenance."""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from config.settings import (
    ALL_MODEL_FEATURES,
    LEAKAGE_COLUMNS,
    MODEL_CATEGORICAL_FEATURES,
    MODEL_NUMERIC_FEATURES,
    TARGET_COLUMN,
)
from models.schemas import SensorInput


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create domain-grounded physical features solely from legitimate sensor inputs.

    Strictly excludes identifiers (UDI, Product ID) and target/failure-mode labels
    (Machine failure, TWF, HDF, PWF, OSF, RNF) to prevent data leakage.
    """
    out = pd.DataFrame(index=df.index)
    out["Type"] = df["Type"].astype(str).str.strip().str.upper()

    air_k = pd.to_numeric(df["Air temperature [K]"], errors="coerce").astype(float)
    proc_k = pd.to_numeric(df["Process temperature [K]"], errors="coerce").astype(float)
    rpm = pd.to_numeric(df["Rotational speed [rpm]"], errors="coerce").astype(float)
    torque = pd.to_numeric(df["Torque [Nm]"], errors="coerce").astype(float)
    wear = pd.to_numeric(df["Tool wear [min]"], errors="coerce").astype(float)

    out["Air temperature [K]"] = air_k
    out["Process temperature [K]"] = proc_k
    out["Rotational speed [rpm]"] = rpm
    out["Torque [Nm]"] = torque
    out["Tool wear [min]"] = wear

    # Engineered physical features
    out["temp_diff_k"] = proc_k - air_k
    angular_vel_rad_s = rpm * (2.0 * math.pi / 60.0)
    out["mechanical_power_w"] = torque * angular_vel_rad_s
    out["torque_wear_product"] = torque * wear
    out["speed_torque_ratio"] = rpm / np.maximum(torque, 1e-3)

    # Guarantee exact column ordering and zero leakage columns
    for col in LEAKAGE_COLUMNS:
        assert col not in out.columns, f"Data leakage detected: {col} in model features!"

    return out[ALL_MODEL_FEATURES]


def prepare_training_matrices(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Return leakage-free feature matrix X and binary target series y."""
    X = engineer_features(df)
    y = pd.to_numeric(df[TARGET_COLUMN], errors="raise").astype(int)
    return X, y


def sensor_input_to_dataframe(sensor_input: SensorInput) -> pd.DataFrame:
    """Convert a single SensorInput into the exact engineered feature DataFrame."""
    raw_df = pd.DataFrame(
        [
            {
                "Type": sensor_input.product_type,
                "Air temperature [K]": sensor_input.air_temp_k,
                "Process temperature [K]": sensor_input.process_temp_k,
                "Rotational speed [rpm]": sensor_input.rotational_speed_rpm,
                "Torque [Nm]": sensor_input.torque_nm,
                "Tool wear [min]": sensor_input.tool_wear_min,
            }
        ]
    )
    return engineer_features(raw_df)


def get_feature_documentation() -> List[Dict[str, str]]:
    """Document every legitimate input feature and engineered feature used by the ML model."""
    return [
        {
            "feature": "Type",
            "category": "Operating Condition",
            "description": "Product quality variant (L = Low, M = Medium, H = High).",
        },
        {
            "feature": "Air temperature [K]",
            "category": "Raw Sensor",
            "description": "Ambient air temperature around the machine in Kelvin.",
        },
        {
            "feature": "Process temperature [K]",
            "category": "Raw Sensor",
            "description": "Internal machining process temperature in Kelvin.",
        },
        {
            "feature": "Rotational speed [rpm]",
            "category": "Raw Sensor",
            "description": "Spindle/shaft rotational speed in revolutions per minute.",
        },
        {
            "feature": "Torque [Nm]",
            "category": "Raw Sensor",
            "description": "Mechanical torque load in Newton-meters.",
        },
        {
            "feature": "Tool wear [min]",
            "category": "Raw Sensor",
            "description": "Cumulative cutting tool wear duration in minutes.",
        },
        {
            "feature": "temp_diff_k",
            "category": "Engineered Physical Feature",
            "description": "Thermal gradient (Process temperature - Air temperature) indicating heat dissipation load.",
        },
        {
            "feature": "mechanical_power_w",
            "category": "Engineered Physical Feature",
            "description": "Shaft mechanical power in Watts: Torque * (RPM * 2*pi / 60).",
        },
        {
            "feature": "torque_wear_product",
            "category": "Engineered Physical Feature",
            "description": "Combined mechanical stress and accumulated wear (Torque * Tool wear).",
        },
        {
            "feature": "speed_torque_ratio",
            "category": "Engineered Physical Feature",
            "description": "Ratio of rotational speed to torque reflecting load regime.",
        },
    ]
