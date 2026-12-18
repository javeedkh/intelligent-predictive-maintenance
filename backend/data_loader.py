"""Dataset acquisition and validation for UCI AI4I 2020 Predictive Maintenance Dataset."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd
import requests

from config.settings import (
    RAW_DATASET_PATH,
    UCI_DATASET_CSV_URL,
    UCI_DATASET_ZIP_URL,
)
from utils.validation import validate_dataset_dataframe


def download_uci_ai4i_dataset(
    destination: Path = RAW_DATASET_PATH,
    timeout: int = 30,
) -> Tuple[bool, str]:
    """
    Attempt to automatically download the official UCI AI4I 2020 dataset.

    Tries the direct CSV endpoint first, then falls back to the UCI ZIP archive.
    Returns (success, message).
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "IntelligentPredictiveMaintenance/1.0"}

    # Attempt 1: Direct CSV URL
    try:
        resp = requests.get(UCI_DATASET_CSV_URL, headers=headers, timeout=timeout)
        if resp.status_code == 200 and "Air temperature [K]" in resp.text:
            destination.write_bytes(resp.content)
            return True, f"Downloaded official UCI AI4I 2020 CSV to {destination}."
    except requests.RequestException:
        pass

    # Attempt 2: Official UCI ZIP archive
    try:
        resp = requests.get(UCI_DATASET_ZIP_URL, headers=headers, timeout=timeout)
        if resp.status_code == 200:
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
                if csv_names:
                    with zf.open(csv_names[0]) as src:
                        content = src.read()
                    destination.write_bytes(content)
                    return True, f"Downloaded and extracted {csv_names[0]} from UCI archive."
    except (requests.RequestException, zipfile.BadZipFile) as exc:
        return False, f"Automatic download failed: {exc}"

    return (
        False,
        "Automatic download from UCI Machine Learning Repository failed. "
        "Please upload ai4i2020.csv manually.",
    )


def load_csv_dataset(file_source: Path | str | io.BytesIO) -> Tuple[pd.DataFrame | None, Dict[str, Any]]:
    """
    Load a CSV from disk or an uploaded file buffer and validate its schema.

    Returns:
        (dataframe_or_none, report_dict)
    """
    try:
        df = pd.read_csv(file_source)
    except Exception as exc:
        return None, {
            "valid": False,
            "errors": [f"Failed to parse CSV file: {exc}"],
            "warnings": [],
        }

    is_valid, errors, warnings = validate_dataset_dataframe(df)
    report: Dict[str, Any] = {
        "valid": is_valid,
        "errors": errors,
        "warnings": warnings,
        "rows": int(len(df)),
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
    }
    if not is_valid:
        return None, report
    return df, report


def load_or_download_dataset(
    raw_path: Path = RAW_DATASET_PATH,
    force_download: bool = False,
) -> Tuple[pd.DataFrame | None, Dict[str, Any]]:
    """Load local raw dataset if present, otherwise attempt official UCI download."""
    if force_download or not raw_path.exists():
        ok, msg = download_uci_ai4i_dataset(raw_path)
        if not ok and not raw_path.exists():
            return None, {
                "valid": False,
                "errors": [msg],
                "warnings": [],
                "source": "download_failed",
            }

    df, report = load_csv_dataset(raw_path)
    report["source"] = str(raw_path)
    return df, report
