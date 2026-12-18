"""Maintenance alert evaluation and deduplicated persistence engine."""

from __future__ import annotations

import hashlib
from typing import Dict, List, Optional

from backend.database import DatabaseManager
from config.settings import DEFAULT_SENSOR_LIMITS
from models.schemas import AlertRecord, PredictionResult, SensorInput
from utils.helpers import kelvin_to_celsius, utc_now_iso


def _make_fingerprint(machine_id: str, alert_type: str, severity: str, detail_key: str) -> str:
    raw = f"{machine_id}|{alert_type}|{severity}|{detail_key}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def evaluate_and_create_alerts(
    db: DatabaseManager,
    sensor_input: SensorInput,
    prediction: PredictionResult,
    sensor_limits: Optional[Dict[str, float]] = None,
) -> List[int]:
    """
    Evaluate risk level, sensor limits, and anomaly status to create deduplicated alerts.

    Returns list of newly created alert_ids.
    """
    limits = sensor_limits or db.get_sensor_limits() or DEFAULT_SENSOR_LIMITS
    created_ids: List[int] = []
    ts = prediction.timestamp or utc_now_iso()

    # 1. Model Risk Threshold Alert (High or Critical)
    if prediction.risk_category in ("High", "Critical"):
        severity = "Critical" if prediction.risk_category == "Critical" else "High"
        top_feats = ", ".join(
            item["feature"] for item in prediction.contributing_features[:3]
        ) or "Sensor profile"
        detail = (
            f"Predicted failure risk {prediction.failure_probability * 100:.1f}% "
            f"({prediction.risk_category}); key model factors: {top_feats}"
        )
        action = (
            prediction.recommended_actions[0]
            if prediction.recommended_actions
            else "Schedule engineering inspection."
        )
        fp = _make_fingerprint(sensor_input.machine_id, "Failure Risk Threshold", severity, prediction.risk_category)
        alert_id = db.create_alert_if_new(
            AlertRecord(
                machine_id=sensor_input.machine_id,
                alert_type="Failure Risk Threshold",
                severity=severity,
                triggering_sensor_info=detail,
                predicted_failure_risk=prediction.failure_probability,
                suggested_action=action,
                status="Open",
                timestamp=ts,
            ),
            condition_fingerprint=fp,
        )
        if alert_id is not None:
            created_ids.append(alert_id)

    # 2. Sensor Operating Limit Breaches
    breaches: List[str] = []
    air_c = kelvin_to_celsius(sensor_input.air_temp_k)
    proc_c = kelvin_to_celsius(sensor_input.process_temp_k)
    if proc_c > float(limits.get("process_temp_c_max", 48.0)):
        breaches.append(f"Process Temp {proc_c:.1f}°C")
    if air_c > float(limits.get("air_temp_c_max", 40.0)):
        breaches.append(f"Air Temp {air_c:.1f}°C")
    if sensor_input.torque_nm > float(limits.get("torque_max", 60.0)):
        breaches.append(f"Torque {sensor_input.torque_nm:.1f} Nm")
    if sensor_input.tool_wear_min > float(limits.get("tool_wear_max", 200.0)):
        breaches.append(f"Tool Wear {sensor_input.tool_wear_min:.0f} min")
    if (
        sensor_input.vibration_mm_s is not None
        and sensor_input.vibration_mm_s > float(limits.get("vibration_mm_s_max", 7.5))
    ):
        breaches.append(f"Simulated Vibration {sensor_input.vibration_mm_s:.2f} mm/s")
    if sensor_input.pressure_bar is not None and (
        sensor_input.pressure_bar < float(limits.get("pressure_bar_min", 4.0))
        or sensor_input.pressure_bar > float(limits.get("pressure_bar_max", 9.0))
    ):
        breaches.append(f"Simulated Pressure {sensor_input.pressure_bar:.2f} bar")
    if sensor_input.voltage_v is not None and (
        sensor_input.voltage_v < float(limits.get("voltage_v_min", 210.0))
        or sensor_input.voltage_v > float(limits.get("voltage_v_max", 250.0))
    ):
        breaches.append(f"Simulated Voltage {sensor_input.voltage_v:.1f} V")

    if breaches:
        severity = "High" if len(breaches) >= 2 else "Medium"
        breach_keys = ",".join(sorted(b.split()[0] for b in breaches))
        fp = _make_fingerprint(sensor_input.machine_id, "Sensor Limit Exceeded", severity, breach_keys)
        alert_id = db.create_alert_if_new(
            AlertRecord(
                machine_id=sensor_input.machine_id,
                alert_type="Sensor Limit Exceeded",
                severity=severity,
                triggering_sensor_info="; ".join(breaches),
                predicted_failure_risk=prediction.failure_probability,
                suggested_action=(
                    prediction.recommended_actions[0]
                    if prediction.recommended_actions
                    else "Inspect affected subsystem and sensors."
                ),
                status="Open",
                timestamp=ts,
            ),
            condition_fingerprint=fp,
        )
        if alert_id is not None:
            created_ids.append(alert_id)

    # 3. Anomaly Detection Alert (separate from failure prediction)
    if prediction.anomaly_result is not None and prediction.anomaly_result.is_anomaly:
        severity = "Medium" if prediction.risk_category in ("Low", "Moderate") else "High"
        fp = _make_fingerprint(sensor_input.machine_id, "Statistical Anomaly", severity, "anomalous_pattern")
        alert_id = db.create_alert_if_new(
            AlertRecord(
                machine_id=sensor_input.machine_id,
                alert_type="Statistical Anomaly",
                severity=severity,
                triggering_sensor_info=(
                    f"Anomaly score {prediction.anomaly_result.anomaly_score:.3f}: "
                    + (
                        ", ".join(prediction.anomaly_result.abnormal_sensors)
                        or "Multivariate outlier"
                    )
                ),
                predicted_failure_risk=prediction.failure_probability,
                suggested_action=(
                    "Suggested action: Verify sensor readings and operating state "
                    "(anomaly detection does not automatically confirm failure)."
                ),
                status="Open",
                timestamp=ts,
            ),
            condition_fingerprint=fp,
        )
        if alert_id is not None:
            created_ids.append(alert_id)

    return created_ids
