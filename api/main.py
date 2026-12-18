"""FastAPI service exposing the predictive-maintenance application backend."""

from __future__ import annotations

import io
import json
import os
import secrets
import sqlite3
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any, Literal, Optional

import pandas as pd
from fastapi import APIRouter, Depends, FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.alert_engine import evaluate_and_create_alerts
from backend.data_cleaning import clean_dataset
from backend.data_loader import load_csv_dataset, load_or_download_dataset
from backend.database import DatabaseManager
from backend.feature_engineering import engineer_features, get_feature_documentation
from backend.model_training import train_and_evaluate_models
from backend.prediction_engine import PredictionEngine
from backend.sensor_simulator import SensorSimulator
from config.settings import (
    APP_SUBTITLE,
    APP_TITLE,
    DEPARTMENTS,
    MACHINE_TYPES,
    OPERATING_STATUSES,
    PROCESSED_DATASET_PATH,
    RAW_DATASET_PATH,
    SIMULATION_PROFILES,
    VALID_PRODUCT_TYPES,
)
from models.model_manager import ModelManager
from models.schemas import MachineRecord, MaintenanceRecord, SensorInput
from utils.object_storage import get_blob_bytes, put_blob_bytes


_database = DatabaseManager()
_model_manager = ModelManager()
_development_api_key = "local-dev-key"
_api_key = os.getenv("API_KEY")
if (
    not _api_key
    and not os.getenv("VERCEL")
    and os.getenv("ENVIRONMENT", "development").lower() != "production"
):
    _api_key = _development_api_key

app = FastAPI(
    title=APP_TITLE.title(),
    description=APP_SUBTITLE,
    version="1.0.0",
)


def get_database() -> DatabaseManager:
    return _database


def get_model_manager() -> ModelManager:
    return _model_manager


def require_api_key(
    supplied_key: Optional[str] = Header(default=None, alias="X-API-Key"),
) -> None:
    if not _api_key:
        raise HTTPException(
            status_code=503,
            detail="Set API_KEY on the backend before enabling API requests.",
        )
    if supplied_key is None or not secrets.compare_digest(supplied_key, _api_key):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


router = APIRouter(dependencies=[Depends(require_api_key)])


class MachinePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    machine_id: str = Field(min_length=1, max_length=64)
    machine_name: str = Field(min_length=1, max_length=120)
    machine_type: Literal[
        "CNC Milling Center",
        "Industrial Lathe",
        "Hydraulic Press",
        "Centrifugal Pump",
        "Rotary Compressor",
        "Conveyor Drive Unit",
    ]
    department: Literal[
        "Machining Line A",
        "Machining Line B",
        "Assembly Bay 1",
        "Thermal Processing",
        "Packaging & Handling",
        "Utilities & Compression",
    ]
    installation_date: date
    operating_status: Literal[
        "Operational",
        "Under Inspection",
        "Maintenance Scheduled",
        "Offline",
    ] = "Operational"
    last_maintenance_date: Optional[date] = None
    product_type: Literal["L", "M", "H"] = "M"
    notes: str = ""

    @field_validator("machine_id", "machine_name", "notes", mode="before")
    @classmethod
    def strip_text(cls, value: Any) -> Any:
        return value.strip() if isinstance(value, str) else value

    def to_record(self) -> MachineRecord:
        values = self.model_dump(mode="json")
        values["machine_id"] = values["machine_id"].upper()
        return MachineRecord(**values)


class PredictionPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    machine_id: str = Field(min_length=1, max_length=64)
    product_type: Literal["L", "M", "H"]
    air_temp_c: float = Field(ge=-20, le=145)
    process_temp_c: float = Field(ge=-10, le=220)
    rotational_speed_rpm: float = Field(gt=0, le=10000)
    torque_nm: float = Field(ge=0, le=500)
    tool_wear_min: float = Field(ge=0, le=1000)
    vibration_mm_s: Optional[float] = Field(default=None, ge=0, le=100)
    pressure_bar: Optional[float] = Field(default=None, ge=0, le=100)
    voltage_v: Optional[float] = Field(default=None, ge=0, le=1000)
    is_simulated: bool = False


class MaintenancePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    machine_id: str = Field(min_length=1, max_length=64)
    maintenance_type: Literal[
        "Preventive Inspection",
        "Corrective Repair",
        "Tool Replacement",
        "Calibration",
        "Lubrication",
    ]
    description: str = Field(min_length=1, max_length=2000)
    performed_by: str = Field(min_length=1, max_length=120)
    maintenance_date: date
    outcome: Literal["Completed", "Follow-up Required", "Parts Ordered"] = "Completed"
    cost_estimate: float = Field(default=0, ge=0)

    @field_validator("description", "performed_by", mode="before")
    @classmethod
    def strip_text(cls, value: Any) -> Any:
        return value.strip() if isinstance(value, str) else value


class AlertStatusPayload(BaseModel):
    status: Literal["Acknowledged", "Resolved"]


class RiskThresholdPayload(BaseModel):
    low_max: float = Field(gt=0, lt=1)
    moderate_max: float = Field(gt=0, lt=1)
    high_max: float = Field(gt=0, lt=1)

    @model_validator(mode="after")
    def thresholds_in_order(self) -> "RiskThresholdPayload":
        if not self.low_max < self.moderate_max < self.high_max:
            raise ValueError("Risk thresholds must satisfy Low < Moderate < High.")
        return self


class SensorLimitsPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    air_temp_c_max: float
    process_temp_c_max: float
    rpm_min: float
    rpm_max: float
    torque_max: float
    tool_wear_max: float
    vibration_mm_s_max: float
    pressure_bar_min: float
    pressure_bar_max: float
    voltage_v_min: float
    voltage_v_max: float

    @model_validator(mode="after")
    def limits_in_order(self) -> "SensorLimitsPayload":
        if self.rpm_min >= self.rpm_max:
            raise ValueError("Minimum RPM must be less than maximum RPM.")
        if self.pressure_bar_min >= self.pressure_bar_max:
            raise ValueError("Minimum pressure must be less than maximum pressure.")
        if self.voltage_v_min >= self.voltage_v_max:
            raise ValueError("Minimum voltage must be less than maximum voltage.")
        if min(
            self.air_temp_c_max,
            self.process_temp_c_max,
            self.rpm_min,
            self.rpm_max,
            self.torque_max,
            self.tool_wear_max,
            self.vibration_mm_s_max,
        ) < 0:
            raise ValueError("Sensor limits cannot be negative.")
        return self


class SimulationPayload(BaseModel):
    machine_id: str = Field(min_length=1, max_length=64)
    profile: str
    seed: int = Field(default=42, ge=1, le=99999)
    step: int = Field(ge=1, le=10000)


class TrainPayload(BaseModel):
    fast_mode: bool = True


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    if frame.empty:
        return []
    return json.loads(frame.to_json(orient="records", date_format="iso"))


def _prediction_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    rows = _records(frame)
    for row in rows:
        for source, target in (
            ("contributing_features_json", "contributing_features"),
            ("recommended_actions_json", "recommended_actions"),
        ):
            raw_value = row.pop(source, None)
            row[target] = json.loads(raw_value) if raw_value else []
    return rows


def _version_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    rows = _records(frame)
    for row in rows:
        for source, target in (
            ("metrics_json", "metrics"),
            ("feature_names_json", "feature_names"),
            ("config_json", "config"),
        ):
            raw_value = row.pop(source, None)
            row[target] = json.loads(raw_value) if raw_value else {}
    return rows


def _active_model_summary(model_manager: ModelManager) -> Optional[dict[str, Any]]:
    bundle = model_manager.load_active_model()
    if bundle is None:
        return None
    return {
        "model_name": bundle.get("model_name"),
        "model_version": bundle.get("model_version"),
        "trained_at": bundle.get("trained_at"),
        "metrics": bundle.get("metrics", {}),
        "model_comparison": bundle.get("model_comparison", {}),
        "feature_importances": bundle.get("feature_importances", []),
        "feature_names": bundle.get("feature_names", []),
        "is_calibrated": bundle.get("is_calibrated", False),
        "selection_rationale": bundle.get("selection_rationale", ""),
        "training_records": bundle.get("training_records", 0),
        "testing_records": bundle.get("testing_records", 0),
    }


def _dataset_frame() -> Optional[pd.DataFrame]:
    processed_blob = get_blob_bytes("datasets/processed.csv")
    if processed_blob is not None:
        return pd.read_csv(io.BytesIO(processed_blob))
    if PROCESSED_DATASET_PATH.exists():
        return pd.read_csv(PROCESSED_DATASET_PATH)
    raw_blob = get_blob_bytes("datasets/raw.csv")
    if raw_blob is not None:
        raw_df, _ = load_csv_dataset(io.BytesIO(raw_blob))
        if raw_df is not None:
            return clean_dataset(raw_df)[0]
    if RAW_DATASET_PATH.exists():
        raw_df, _ = load_csv_dataset(RAW_DATASET_PATH)
        if raw_df is not None:
            return clean_dataset(raw_df)[0]
    return None


def _store_dataset(
    db: DatabaseManager,
    df: pd.DataFrame,
    dataset_name: str,
    source_type: str,
    raw_bytes: Optional[bytes] = None,
) -> dict[str, Any]:
    cleaned, summary = clean_dataset(df)
    RAW_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    if raw_bytes is not None:
        RAW_DATASET_PATH.write_bytes(raw_bytes)
    else:
        df.to_csv(RAW_DATASET_PATH, index=False)
    PROCESSED_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(PROCESSED_DATASET_PATH, index=False)
    raw_blob_path = put_blob_bytes(
        "datasets/raw.csv", RAW_DATASET_PATH.read_bytes(), "text/csv"
    )
    put_blob_bytes(
        "datasets/processed.csv", PROCESSED_DATASET_PATH.read_bytes(), "text/csv"
    )
    db.register_dataset_info(
        dataset_name=dataset_name,
        source_type=source_type,
        file_path=raw_blob_path or str(RAW_DATASET_PATH),
        total_rows=summary["initial_rows"],
        cleaned_rows=summary["final_rows"],
        failure_count=summary["failure_count"],
        failure_rate=summary["failure_rate"],
        columns=list(cleaned.columns),
        summary=summary,
    )
    return {"summary": summary, "rows": len(cleaned)}


def _dataset_eda(df: pd.DataFrame) -> dict[str, Any]:
    numeric = df.select_dtypes(include="number")
    correlation = numeric.corr().round(3).reset_index().rename(columns={"index": "feature"})
    target_counts = (
        df["Machine failure"].value_counts().sort_index().rename_axis("class").reset_index(name="count")
    )
    mode_counts = {
        column: int(pd.to_numeric(df[column], errors="coerce").fillna(0).sum())
        for column in ("TWF", "HDF", "PWF", "OSF", "RNF")
        if column in df.columns
    }
    return {
        "target_counts": _records(target_counts),
        "failure_mode_counts": mode_counts,
        "correlation": _records(correlation),
        "feature_documentation": get_feature_documentation(),
        "engineered_preview": _records(engineer_features(df.head(10))),
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/config")
def get_config(
    db: DatabaseManager = Depends(get_database),
) -> dict[str, Any]:
    return {
        "app_title": APP_TITLE,
        "app_subtitle": APP_SUBTITLE,
        "machine_types": MACHINE_TYPES,
        "departments": DEPARTMENTS,
        "operating_statuses": OPERATING_STATUSES,
        "product_types": list(VALID_PRODUCT_TYPES),
        "simulation_profiles": SIMULATION_PROFILES,
        "risk_thresholds": db.get_risk_thresholds(),
        "sensor_limits": db.get_sensor_limits(),
        "full_grid_training_enabled": not bool(os.getenv("VERCEL")),
    }


@router.get("/dashboard")
def get_dashboard(
    machine_id: Optional[str] = None,
    db: DatabaseManager = Depends(get_database),
    model_manager: ModelManager = Depends(get_model_manager),
) -> dict[str, Any]:
    if machine_id and db.get_machine(machine_id) is None:
        raise HTTPException(status_code=404, detail="Machine not found.")

    machines = db.list_machines()
    predictions = db.get_predictions(machine_id=machine_id, limit=2000)
    readings = db.get_sensor_readings(machine_id=machine_id, limit=1000)
    alerts = db.get_alerts(machine_id=machine_id, limit=500)
    maintenance = db.get_maintenance_records(machine_id=machine_id, limit=500)

    risk_counts = machines["current_risk_level"].value_counts().to_dict() if not machines.empty else {}
    active_alerts = (
        int(alerts["status"].isin(["Open", "Acknowledged"]).sum())
        if not alerts.empty
        else 0
    )
    anomalies = (
        int((predictions["anomaly_status"] == "Anomalous").sum())
        if not predictions.empty
        else 0
    )
    latest_predictions = (
        predictions.sort_values("predicted_at")
        .drop_duplicates("machine_id", keep="last")
        if not predictions.empty
        else predictions
    )
    return {
        "selected_machine_id": machine_id,
        "machines": _records(machines),
        "predictions": _prediction_records(predictions),
        "readings": _records(readings),
        "alerts": _records(alerts),
        "maintenance": _records(maintenance),
        "kpis": {
            "total_machines": len(machines),
            "healthy_machines": int(risk_counts.get("Low", 0)),
            "attention_machines": int(risk_counts.get("Moderate", 0)),
            "high_risk_machines": int(risk_counts.get("High", 0)),
            "critical_risk_machines": int(risk_counts.get("Critical", 0)),
            "total_predictions": len(predictions),
            "active_alerts": active_alerts,
            "anomalies_detected": anomalies,
        },
        "latest_risk_by_machine": _records(latest_predictions),
        "active_model": _active_model_summary(model_manager),
        "recent_alerts": _records(alerts.head(10)),
    }


@router.get("/machines")
def list_machines(db: DatabaseManager = Depends(get_database)) -> list[dict[str, Any]]:
    return _records(db.list_machines())


@router.post("/machines", status_code=201)
def create_machine(
    payload: MachinePayload,
    db: DatabaseManager = Depends(get_database),
) -> dict[str, Any]:
    try:
        db.add_machine(payload.to_record())
    except sqlite3.IntegrityError as exc:
        raise HTTPException(status_code=409, detail="Machine ID already exists.") from exc
    return db.get_machine(payload.machine_id.upper()) or {}


@router.get("/machines/{machine_id}")
def get_machine(
    machine_id: str,
    db: DatabaseManager = Depends(get_database),
) -> dict[str, Any]:
    machine = db.get_machine(machine_id)
    if machine is None:
        raise HTTPException(status_code=404, detail="Machine not found.")
    return machine


@router.put("/machines/{machine_id}")
def update_machine(
    machine_id: str,
    payload: MachinePayload,
    db: DatabaseManager = Depends(get_database),
) -> dict[str, Any]:
    if machine_id != payload.machine_id.upper():
        raise HTTPException(status_code=422, detail="Machine ID in path and body must match.")
    if db.get_machine(machine_id) is None:
        raise HTTPException(status_code=404, detail="Machine not found.")
    db.update_machine(payload.to_record())
    return db.get_machine(machine_id) or {}


@router.delete("/machines/{machine_id}")
def remove_machine(
    machine_id: str,
    db: DatabaseManager = Depends(get_database),
) -> dict[str, bool]:
    if db.get_machine(machine_id) is None:
        raise HTTPException(status_code=404, detail="Machine not found.")
    db.delete_machine(machine_id)
    return {"deleted": True}


@router.get("/machines/{machine_id}/history")
def get_machine_history(
    machine_id: str,
    db: DatabaseManager = Depends(get_database),
) -> dict[str, Any]:
    if db.get_machine(machine_id) is None:
        raise HTTPException(status_code=404, detail="Machine not found.")
    return {
        "readings": _records(db.get_sensor_readings(machine_id=machine_id, limit=1000)),
        "predictions": _prediction_records(db.get_predictions(machine_id=machine_id, limit=1000)),
        "maintenance": _records(db.get_maintenance_records(machine_id=machine_id, limit=500)),
    }


@router.get("/predictions")
def list_predictions(
    machine_id: Optional[str] = None,
    risk_category: Optional[str] = None,
    limit: int = Query(default=2000, ge=1, le=5000),
    db: DatabaseManager = Depends(get_database),
) -> list[dict[str, Any]]:
    return _prediction_records(
        db.get_predictions(machine_id=machine_id, risk_category=risk_category, limit=limit)
    )


@router.post("/predictions", status_code=201)
def create_prediction(
    payload: PredictionPayload,
    db: DatabaseManager = Depends(get_database),
    model_manager: ModelManager = Depends(get_model_manager),
) -> dict[str, Any]:
    if db.get_machine(payload.machine_id) is None:
        raise HTTPException(status_code=404, detail="Register this machine before predicting.")
    bundle = model_manager.load_active_model()
    if bundle is None:
        raise HTTPException(
            status_code=503,
            detail="No trained model is active. Load the dataset and train a model first.",
        )

    sensor = SensorInput(
        machine_id=payload.machine_id,
        product_type=payload.product_type,
        air_temp_k=payload.air_temp_c + 273.15,
        process_temp_k=payload.process_temp_c + 273.15,
        rotational_speed_rpm=payload.rotational_speed_rpm,
        torque_nm=payload.torque_nm,
        tool_wear_min=payload.tool_wear_min,
        vibration_mm_s=payload.vibration_mm_s,
        pressure_bar=payload.pressure_bar,
        voltage_v=payload.voltage_v,
        is_simulated=payload.is_simulated,
        operating_state="Manual Prediction Entry",
    )
    try:
        result = PredictionEngine(bundle).predict(
            sensor,
            risk_thresholds=db.get_risk_thresholds(),
            sensor_limits=db.get_sensor_limits(),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    anomaly = result.anomaly_result
    _, prediction_id = db.save_prediction_and_update_machine(
        machine_id=result.machine_id,
        air_temp_k=sensor.air_temp_k,
        process_temp_k=sensor.process_temp_k,
        rotational_speed_rpm=sensor.rotational_speed_rpm,
        torque_nm=sensor.torque_nm,
        tool_wear_min=sensor.tool_wear_min,
        product_type=sensor.product_type,
        predicted_failure_class=result.predicted_failure_class,
        failure_probability=result.failure_probability,
        risk_category=result.risk_category,
        anomaly_status=anomaly.status if anomaly else "Normal",
        anomaly_score=anomaly.anomaly_score if anomaly else 0.0,
        contributing_features=result.contributing_features,
        recommended_actions=result.recommended_actions,
        model_version=result.model_version,
        vibration_mm_s=sensor.vibration_mm_s,
        pressure_bar=sensor.pressure_bar,
        voltage_v=sensor.voltage_v,
        is_simulated=sensor.is_simulated,
        operating_state=sensor.operating_state,
        timestamp=result.timestamp,
    )
    new_alerts = evaluate_and_create_alerts(
        db, sensor, result, sensor_limits=db.get_sensor_limits()
    )
    response = asdict(result)
    response["prediction_id"] = prediction_id
    response["alerts_created"] = new_alerts
    return jsonable_encoder(response)


@router.get("/alerts")
def list_alerts(
    machine_id: Optional[str] = None,
    status: Optional[str] = None,
    severity: Optional[str] = None,
    limit: int = Query(default=500, ge=1, le=2000),
    db: DatabaseManager = Depends(get_database),
) -> list[dict[str, Any]]:
    return _records(
        db.get_alerts(machine_id=machine_id, status=status, severity=severity, limit=limit)
    )


@router.patch("/alerts/{alert_id}/status")
def update_alert_status(
    alert_id: int,
    payload: AlertStatusPayload,
    db: DatabaseManager = Depends(get_database),
) -> dict[str, Any]:
    alerts = db.get_alerts(limit=2000)
    if alerts.empty or not (alerts["alert_id"] == alert_id).any():
        raise HTTPException(status_code=404, detail="Alert not found.")
    db.update_alert_status(alert_id, payload.status)
    updated = db.get_alerts(limit=2000)
    record = updated.loc[updated["alert_id"] == alert_id]
    return _records(record)[0]


@router.get("/maintenance")
def list_maintenance(
    machine_id: Optional[str] = None,
    limit: int = Query(default=1000, ge=1, le=5000),
    db: DatabaseManager = Depends(get_database),
) -> list[dict[str, Any]]:
    return _records(db.get_maintenance_records(machine_id=machine_id, limit=limit))


@router.post("/maintenance", status_code=201)
def create_maintenance(
    payload: MaintenancePayload,
    db: DatabaseManager = Depends(get_database),
) -> dict[str, Any]:
    if db.get_machine(payload.machine_id) is None:
        raise HTTPException(status_code=404, detail="Machine not found.")
    record = MaintenanceRecord(**payload.model_dump(mode="json"))
    record_id = db.add_maintenance_record(record)
    return {"record_id": record_id}


@router.get("/analytics")
def get_analytics(
    machine_id: Optional[str] = None,
    risk_category: Optional[str] = None,
    limit: int = Query(default=2000, ge=1, le=5000),
    db: DatabaseManager = Depends(get_database),
) -> list[dict[str, Any]]:
    return _prediction_records(
        db.get_predictions(machine_id=machine_id, risk_category=risk_category, limit=limit)
    )


@router.get("/settings")
def get_settings(db: DatabaseManager = Depends(get_database)) -> dict[str, Any]:
    tables = (
        "machines",
        "sensor_readings",
        "predictions",
        "alerts",
        "maintenance_records",
    )
    with db.transaction() as connection:
        record_counts = {
            table: int(
                connection.execute(
                    f"SELECT COUNT(*) AS record_count FROM {table}"
                ).fetchone()["record_count"]
            )
            for table in tables
        }
    return {
        "risk_thresholds": db.get_risk_thresholds(),
        "sensor_limits": db.get_sensor_limits(),
        "storage": {
            "database_initialized": db.database_initialized,
            "record_counts": record_counts,
        },
    }


@router.put("/settings/risk-thresholds")
def update_risk_thresholds(
    payload: RiskThresholdPayload,
    db: DatabaseManager = Depends(get_database),
) -> dict[str, float]:
    values = payload.model_dump()
    db.save_setting("risk_thresholds", values)
    return values


@router.put("/settings/sensor-limits")
def update_sensor_limits(
    payload: SensorLimitsPayload,
    db: DatabaseManager = Depends(get_database),
) -> dict[str, float]:
    values = payload.model_dump()
    db.save_setting("sensor_limits", values)
    return values


@router.get("/dataset")
def get_dataset(db: DatabaseManager = Depends(get_database)) -> dict[str, Any]:
    info = db.get_latest_dataset_info()
    frame = _dataset_frame()
    if frame is None:
        return {"dataset": info, "summary": None, "preview": [], "eda": None}

    summary = json.loads(info["summary_json"]) if info and info.get("summary_json") else None
    if summary is None:
        _, summary = clean_dataset(frame)
    return {
        "dataset": info,
        "summary": summary,
        "preview": _records(frame.head(15)),
        "eda": _dataset_eda(frame),
    }


@router.post("/dataset/download")
def download_dataset(db: DatabaseManager = Depends(get_database)) -> dict[str, Any]:
    raw_blob = get_blob_bytes("datasets/raw.csv")
    if raw_blob is not None:
        raw_df, report = load_csv_dataset(io.BytesIO(raw_blob))
    else:
        raw_df, report = load_or_download_dataset(
            force_download=not RAW_DATASET_PATH.exists()
        )
    if raw_df is None:
        raise HTTPException(
            status_code=502,
            detail="Could not load the UCI dataset: " + " ".join(report.get("errors", [])),
        )
    stored = _store_dataset(
        db,
        raw_df,
        "UCI AI4I 2020 Predictive Maintenance Dataset",
        "Official UCI / Local Cache",
    )
    return {"report": report, **stored}


@router.post("/dataset/upload")
async def upload_dataset(
    file: UploadFile = File(...),
    db: DatabaseManager = Depends(get_database),
) -> dict[str, Any]:
    if not file.filename or Path(file.filename).suffix.lower() != ".csv":
        raise HTTPException(status_code=415, detail="Upload a CSV file.")
    content = await file.read(4 * 1024 * 1024 + 1)
    if len(content) > 4 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Dataset upload exceeds the 4 MB limit.")
    raw_df, report = load_csv_dataset(io.BytesIO(content))
    if raw_df is None:
        raise HTTPException(status_code=422, detail={"errors": report.get("errors", [])})
    stored = _store_dataset(
        db,
        raw_df,
        Path(file.filename).name,
        "Manual CSV Upload",
        raw_bytes=content,
    )
    return {"report": report, **stored}


@router.get("/model")
def get_model_performance(
    db: DatabaseManager = Depends(get_database),
    model_manager: ModelManager = Depends(get_model_manager),
) -> dict[str, Any]:
    return {
        "active_model": _active_model_summary(model_manager),
        "versions": _version_records(db.get_model_versions()),
    }


@router.post("/model/train")
def train_model(
    payload: TrainPayload,
    db: DatabaseManager = Depends(get_database),
    model_manager: ModelManager = Depends(get_model_manager),
) -> dict[str, Any]:
    if os.getenv("VERCEL") and not payload.fast_mode:
        raise HTTPException(
            status_code=422,
            detail="Full grid search exceeds the Vercel function limit. Use fast-mode training.",
        )
    cleaned = _dataset_frame()
    if cleaned is None:
        raw_df, report = load_or_download_dataset()
        if raw_df is None:
            raise HTTPException(
                status_code=422,
                detail="Load a valid dataset before training: "
                + " ".join(report.get("errors", [])),
            )
        _store_dataset(
            db,
            raw_df,
            "UCI AI4I 2020 Predictive Maintenance Dataset",
            "Official UCI / Local Cache",
        )
        cleaned = _dataset_frame()
        if cleaned is None:
            raise HTTPException(status_code=500, detail="Dataset storage failed.")

    bundle = train_and_evaluate_models(cleaned, db=db, fast_mode=payload.fast_mode)
    model_manager.load_active_model(force_reload=True)
    return _active_model_summary(model_manager) or {
        "model_name": bundle["model_name"],
        "model_version": bundle["model_version"],
    }


@router.post("/simulation/step")
def advance_simulation(
    payload: SimulationPayload,
    db: DatabaseManager = Depends(get_database),
    model_manager: ModelManager = Depends(get_model_manager),
) -> dict[str, Any]:
    machine = db.get_machine(payload.machine_id)
    if machine is None:
        raise HTTPException(status_code=404, detail="Machine not found.")
    if payload.profile not in SIMULATION_PROFILES:
        raise HTTPException(status_code=422, detail="Unknown simulation profile.")

    simulator = SensorSimulator(seed=payload.seed)
    state = simulator.create_initial_state(
        machine_id=payload.machine_id,
        product_type=machine["product_type"],
        profile=payload.profile,
        seed=payload.seed,
    )
    reading = None
    for _ in range(payload.step):
        reading = simulator.next_reading(state)
    assert reading is not None

    bundle = model_manager.load_active_model()
    if bundle is None:
        reading_id = db.save_sensor_reading(
            machine_id=reading.machine_id,
            air_temp_k=reading.air_temp_k,
            process_temp_k=reading.process_temp_k,
            rotational_speed_rpm=reading.rotational_speed_rpm,
            torque_nm=reading.torque_nm,
            tool_wear_min=reading.tool_wear_min,
            product_type=reading.product_type,
            vibration_mm_s=reading.vibration_mm_s,
            pressure_bar=reading.pressure_bar,
            voltage_v=reading.voltage_v,
            is_simulated=True,
            operating_state=reading.operating_state,
        )
        return {
            "step": payload.step,
            "reading_id": reading_id,
            "reading": jsonable_encoder(asdict(reading)),
            "prediction": None,
            "alerts_created": [],
        }

    prediction = PredictionEngine(bundle).predict(
        reading,
        risk_thresholds=db.get_risk_thresholds(),
        sensor_limits=db.get_sensor_limits(),
    )
    anomaly = prediction.anomaly_result
    reading_id, prediction_id = db.save_prediction_and_update_machine(
        machine_id=reading.machine_id,
        air_temp_k=reading.air_temp_k,
        process_temp_k=reading.process_temp_k,
        rotational_speed_rpm=reading.rotational_speed_rpm,
        torque_nm=reading.torque_nm,
        tool_wear_min=reading.tool_wear_min,
        product_type=reading.product_type,
        predicted_failure_class=prediction.predicted_failure_class,
        failure_probability=prediction.failure_probability,
        risk_category=prediction.risk_category,
        anomaly_status=anomaly.status if anomaly else "Normal",
        anomaly_score=anomaly.anomaly_score if anomaly else 0.0,
        contributing_features=prediction.contributing_features,
        recommended_actions=prediction.recommended_actions,
        model_version=prediction.model_version,
        vibration_mm_s=reading.vibration_mm_s,
        pressure_bar=reading.pressure_bar,
        voltage_v=reading.voltage_v,
        is_simulated=True,
        operating_state=reading.operating_state,
        timestamp=prediction.timestamp,
    )
    alerts_created = evaluate_and_create_alerts(
        db, reading, prediction, sensor_limits=db.get_sensor_limits()
    )
    return {
        "step": payload.step,
        "reading_id": reading_id,
        "prediction_id": prediction_id,
        "reading": jsonable_encoder(asdict(reading)),
        "prediction": jsonable_encoder(asdict(prediction)),
        "alerts_created": alerts_created,
    }


app.include_router(router, prefix="/api")
