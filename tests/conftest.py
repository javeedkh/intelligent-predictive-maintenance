"""Shared pytest fixtures for Intelligent Predictive Maintenance tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.database import DatabaseManager
from backend.model_training import train_and_evaluate_models
from models.schemas import MachineRecord


@pytest.fixture
def sample_ai4i_df() -> pd.DataFrame:
    """Create a deterministic 240-row AI4I-schema DataFrame with ~10% failures."""
    rng = np.random.default_rng(123)
    n = 240
    types = rng.choice(["L", "M", "H"], size=n, p=[0.5, 0.3, 0.2])
    air_k = rng.normal(299.5, 1.5, size=n)
    proc_k = air_k + rng.normal(10.2, 0.8, size=n)
    rpm = rng.normal(1520.0, 120.0, size=n).clip(1150, 2600)
    torque = rng.normal(40.0, 8.0, size=n).clip(10, 75)
    wear = rng.uniform(0, 220, size=n)

    # Inject deterministic failure pattern for realistic learnable signal
    failure = np.zeros(n, dtype=int)
    fail_idx = rng.choice(n, size=24, replace=False)
    failure[fail_idx] = 1
    proc_k[fail_idx] += 9.5
    torque[fail_idx] += 22.0
    wear[fail_idx] = np.clip(wear[fail_idx] + 85.0, 180.0, 250.0)

    df = pd.DataFrame(
        {
            "UDI": np.arange(1, n + 1),
            "Product ID": [f"{t}{10000 + i}" for i, t in enumerate(types)],
            "Type": types,
            "Air temperature [K]": np.round(air_k, 2),
            "Process temperature [K]": np.round(proc_k, 2),
            "Rotational speed [rpm]": np.round(rpm, 0),
            "Torque [Nm]": np.round(torque, 2),
            "Tool wear [min]": np.round(wear, 0),
            "Machine failure": failure,
            "TWF": 0,
            "HDF": failure,
            "PWF": 0,
            "OSF": 0,
            "RNF": 0,
        }
    )
    return df


@pytest.fixture
def temp_db(tmp_path: Path) -> DatabaseManager:
    """Create a fresh isolated SQLite DatabaseManager."""
    return DatabaseManager(db_path=tmp_path / "test_pm.db")


@pytest.fixture
def registered_machine(temp_db: DatabaseManager) -> MachineRecord:
    """Insert and return a sample MachineRecord in temp_db."""
    machine = MachineRecord(
        machine_id="MCH-101",
        machine_name="CNC Milling Center #1",
        machine_type="CNC Milling Center",
        department="Machining Line A",
        installation_date="2024-03-01",
        operating_status="Operational",
        last_maintenance_date="2025-11-15",
        current_risk_level="Unknown",
        product_type="M",
        notes="Primary test asset",
    )
    temp_db.add_machine(machine)
    return machine


@pytest.fixture
def trained_model_bundle(sample_ai4i_df: pd.DataFrame, tmp_path: Path, temp_db: DatabaseManager):
    """Train a fast model bundle in an isolated temporary models directory."""
    models_dir = tmp_path / "models"
    return train_and_evaluate_models(
        df=sample_ai4i_df,
        models_dir=models_dir,
        db=temp_db,
        fast_mode=True,
    )
