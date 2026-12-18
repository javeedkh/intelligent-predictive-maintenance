"""Tests for dataset loading, CSV validation, cleaning, and leakage-free feature engineering."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd

from backend.data_cleaning import clean_dataset
from backend.data_loader import load_csv_dataset
from backend.feature_engineering import engineer_features, prepare_training_matrices
from config.settings import ALL_MODEL_FEATURES, LEAKAGE_COLUMNS


def test_load_valid_csv(sample_ai4i_df: pd.DataFrame) -> None:
    buf = io.StringIO(sample_ai4i_df.to_csv(index=False))
    df, report = load_csv_dataset(buf)
    assert df is not None
    assert report["valid"] is True
    assert report["rows"] == len(sample_ai4i_df)


def test_invalid_csv_handling_scenario_g() -> None:
    """Scenario G: incompatible CSV returns structured errors without crashing."""
    bad_csv = io.StringIO("col_a,col_b\n1,2\n3,4\n")
    df, report = load_csv_dataset(bad_csv)
    assert df is None
    assert report["valid"] is False
    assert len(report["errors"]) > 0


def test_invalid_target_values_rejected(sample_ai4i_df: pd.DataFrame) -> None:
    bad_df = sample_ai4i_df.copy()
    bad_df.loc[0, "Machine failure"] = 5
    buf = io.StringIO(bad_df.to_csv(index=False))
    df, report = load_csv_dataset(buf)
    assert df is None
    assert report["valid"] is False


def test_data_cleaning_handles_missing_duplicates_and_invalid(sample_ai4i_df: pd.DataFrame) -> None:
    dirty = sample_ai4i_df.copy()
    # Add missing sensor value
    dirty.loc[5, "Torque [Nm]"] = np.nan
    # Add exact duplicate row
    dirty = pd.concat([dirty, dirty.iloc[[0]]], ignore_index=True)
    # Add physically invalid RPM (<= 0)
    dirty.loc[10, "Rotational speed [rpm]"] = -50.0

    cleaned, summary = clean_dataset(dirty)
    assert summary["exact_duplicates_removed"] == 1
    assert summary["invalid_sensor_rows_removed"] >= 1
    assert summary["imputed_counts"]["Torque [Nm]"] == 1
    assert cleaned["Torque [Nm]"].isna().sum() == 0
    assert (cleaned["Rotational speed [rpm]"] > 0).all()


def test_feature_engineering_prevents_target_leakage(sample_ai4i_df: pd.DataFrame) -> None:
    X, y = prepare_training_matrices(sample_ai4i_df)
    assert list(X.columns) == ALL_MODEL_FEATURES
    assert len(X) == len(y) == len(sample_ai4i_df)
    for leak_col in LEAKAGE_COLUMNS:
        assert leak_col not in X.columns
    assert "temp_diff_k" in X.columns
    assert "mechanical_power_w" in X.columns
    assert "torque_wear_product" in X.columns
    assert "speed_torque_ratio" in X.columns
