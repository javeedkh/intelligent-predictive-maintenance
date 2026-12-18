"""Rule-based maintenance recommendation engine (suggested actions, not diagnoses)."""

from __future__ import annotations

from typing import Dict, List, Optional

from config.settings import DEFAULT_SENSOR_LIMITS
from models.schemas import AnomalyResult, SensorInput
from utils.helpers import kelvin_to_celsius


def generate_recommendations(
    sensor_input: SensorInput,
    risk_category: str,
    anomaly_result: Optional[AnomalyResult] = None,
    sensor_limits: Optional[Dict[str, float]] = None,
) -> List[str]:
    """
    Generate actionable, rule-based inspection suggestions.

    Clearly framed as suggested inspection actions, not confirmed diagnoses.
    """
    limits = sensor_limits or DEFAULT_SENSOR_LIMITS
    suggestions: List[str] = []
    abnormality_count = 0

    air_c = kelvin_to_celsius(sensor_input.air_temp_k)
    proc_c = kelvin_to_celsius(sensor_input.process_temp_k)
    temp_diff = sensor_input.process_temp_k - sensor_input.air_temp_k

    # Temperature rules
    if proc_c > float(limits.get("process_temp_c_max", 48.0)) or air_c > float(
        limits.get("air_temp_c_max", 40.0)
    ):
        abnormality_count += 1
        suggestions.append(
            "Suggested action: Inspect the cooling system, thermal dissipation path, and temperature sensors."
        )
    elif temp_diff < 8.6 and sensor_input.rotational_speed_rpm < 1380:
        abnormality_count += 1
        suggestions.append(
            "Suggested action: Low thermal differential at low speed detected; verify heat dissipation and lubrication."
        )

    # Vibration rule (simulated demonstration sensor)
    if (
        sensor_input.vibration_mm_s is not None
        and sensor_input.vibration_mm_s > float(limits.get("vibration_mm_s_max", 7.5))
    ):
        abnormality_count += 1
        suggestions.append(
            "Suggested action: Inspect bearings, shaft alignment, mounting bolts, and rotating mechanical components (triggered by simulated vibration)."
        )

    # Pressure rule (simulated demonstration sensor)
    if sensor_input.pressure_bar is not None:
        p_min = float(limits.get("pressure_bar_min", 4.0))
        p_max = float(limits.get("pressure_bar_max", 9.0))
        if sensor_input.pressure_bar < p_min or sensor_input.pressure_bar > p_max:
            abnormality_count += 1
            suggestions.append(
                "Suggested action: Inspect pressure regulation valves, seals, and connected hydraulic/pneumatic lines (triggered by simulated pressure)."
            )

    # Voltage rule (simulated demonstration sensor)
    if sensor_input.voltage_v is not None:
        v_min = float(limits.get("voltage_v_min", 210.0))
        v_max = float(limits.get("voltage_v_max", 250.0))
        if sensor_input.voltage_v < v_min or sensor_input.voltage_v > v_max:
            abnormality_count += 1
            suggestions.append(
                "Suggested action: Check power supply stability, motor drive phases, and electrical connections (triggered by simulated voltage)."
            )

    # Tool wear rule
    if sensor_input.tool_wear_min >= float(limits.get("tool_wear_max", 200.0)):
        abnormality_count += 1
        suggestions.append(
            "Suggested action: Schedule a cutting tool inspection or planned tool replacement."
        )

    # Torque / RPM power load rules
    if sensor_input.torque_nm > float(limits.get("torque_max", 60.0)):
        abnormality_count += 1
        suggestions.append(
            "Suggested action: Elevated mechanical torque observed; check workpiece feed rate, load resistance, and drive coupling."
        )

    if (
        sensor_input.rotational_speed_rpm < float(limits.get("rpm_min", 1100.0))
        or sensor_input.rotational_speed_rpm > float(limits.get("rpm_max", 2600.0))
    ):
        abnormality_count += 1
        suggestions.append(
            "Suggested action: Verify spindle speed controller and drive frequency calibration."
        )

    # Combined / risk-level escalation
    if abnormality_count >= 2 or risk_category == "Critical":
        suggestions.insert(
            0,
            "Suggested action: Priority engineering inspection recommended due to elevated risk or combined abnormal operating indicators (not a confirmed failure diagnosis).",
        )
    elif risk_category == "High":
        suggestions.insert(
            0,
            "Suggested action: Inspect machine operating conditions and schedule preventive maintenance review.",
        )
    elif anomaly_result is not None and anomaly_result.is_anomaly and not suggestions:
        suggestions.append(
            "Suggested action: Unusual sensor pattern flagged by anomaly detector; monitor telemetry closely and verify sensor calibration."
        )

    if not suggestions:
        suggestions.append(
            "Suggested action: Operating conditions appear within normal limits. Continue routine scheduled monitoring."
        )

    return suggestions
