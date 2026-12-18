"""Structured data schemas for machines, sensor readings, predictions, and alerts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class SensorInput:
    """Validated sensor and operating-condition input for a single machine reading."""

    machine_id: str
    product_type: str
    air_temp_k: float
    process_temp_k: float
    rotational_speed_rpm: float
    torque_nm: float
    tool_wear_min: float
    vibration_mm_s: Optional[float] = None
    pressure_bar: Optional[float] = None
    voltage_v: Optional[float] = None
    is_simulated: bool = False
    operating_state: str = "Manual Entry"

    @property
    def air_temp_c(self) -> float:
        return self.air_temp_k - 273.15

    @property
    def process_temp_c(self) -> float:
        return self.process_temp_k - 273.15


@dataclass
class AnomalyResult:
    """Result from Isolation Forest anomaly detection (separate from failure prediction)."""

    is_anomaly: bool
    anomaly_score: float
    status: str  # "Normal" or "Anomalous"
    abnormal_sensors: List[str] = field(default_factory=list)
    explanation: str = ""


@dataclass
class PredictionResult:
    """Structured failure prediction output from the trained ML pipeline."""

    machine_id: str
    predicted_failure_class: int
    failure_probability: float
    risk_category: str
    model_version: str
    model_name: str
    contributing_features: List[Dict[str, Any]] = field(default_factory=list)
    recommended_actions: List[str] = field(default_factory=list)
    anomaly_result: Optional[AnomalyResult] = None
    timestamp: str = ""
    disclaimer: str = (
        "Model failure probability represents estimated statistical risk from historical "
        "operating patterns, not a guaranteed real-world failure probability or exact failure date."
    )


@dataclass
class MachineRecord:
    """Persistent machine asset definition."""

    machine_id: str
    machine_name: str
    machine_type: str
    department: str
    installation_date: str
    operating_status: str = "Operational"
    last_maintenance_date: Optional[str] = None
    current_risk_level: str = "Unknown"
    product_type: str = "M"
    notes: str = ""


@dataclass
class AlertRecord:
    """Maintenance alert stored in SQLite."""

    machine_id: str
    alert_type: str
    severity: str
    triggering_sensor_info: str
    predicted_failure_risk: Optional[float]
    suggested_action: str
    status: str = "Open"
    timestamp: str = ""
    alert_id: Optional[int] = None


@dataclass
class MaintenanceRecord:
    """Historical maintenance intervention record."""

    machine_id: str
    maintenance_type: str
    description: str
    performed_by: str
    maintenance_date: str
    outcome: str = "Completed"
    cost_estimate: float = 0.0
    record_id: Optional[int] = None
