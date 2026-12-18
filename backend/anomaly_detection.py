"""Isolation Forest anomaly detection component (distinct from failure prediction)."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config.settings import DEFAULT_SENSOR_LIMITS, MODEL_NUMERIC_FEATURES
from models.schemas import AnomalyResult, SensorInput
from utils.helpers import kelvin_to_celsius


def train_anomaly_detector(
    X_train: pd.DataFrame,
    contamination: float = 0.04,
    random_state: int = 42,
) -> Dict[str, object]:
    """
    Fit an Isolation Forest pipeline on numeric engineered sensor features.

    Note: Anomaly detection identifies statistically unusual operating patterns;
    an anomaly does not automatically mean a machine failure has occurred or will occur.
    """
    numeric_df = X_train[MODEL_NUMERIC_FEATURES].copy()
    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "isolation_forest",
                IsolationForest(
                    n_estimators=200,
                    contamination=contamination,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipeline.fit(numeric_df)

    # Compute training score reference statistics for normalized anomaly severity
    scores = pipeline.decision_function(numeric_df)
    feature_stats = {
        col: {
            "mean": float(numeric_df[col].mean()),
            "std": float(max(numeric_df[col].std(), 1e-6)),
            "p01": float(numeric_df[col].quantile(0.01)),
            "p99": float(numeric_df[col].quantile(0.99)),
        }
        for col in MODEL_NUMERIC_FEATURES
    }

    return {
        "pipeline": pipeline,
        "feature_names": list(MODEL_NUMERIC_FEATURES),
        "feature_stats": feature_stats,
        "score_min": float(np.min(scores)),
        "score_max": float(np.max(scores)),
        "contamination": contamination,
    }


def evaluate_anomaly(
    anomaly_bundle: Optional[Dict[str, object]],
    features_df: pd.DataFrame,
    sensor_input: SensorInput,
    sensor_limits: Optional[Dict[str, float]] = None,
) -> AnomalyResult:
    """
    Evaluate whether a reading exhibits anomalous sensor patterns.

    Combines:
    1. Isolation Forest multivariate score on trained numeric features.
    2. Threshold checks on any extended simulated sensors (vibration, pressure, voltage)
       and core operating bounds.
    """
    limits = sensor_limits or DEFAULT_SENSOR_LIMITS
    abnormal_sensors: List[str] = []

    air_c = kelvin_to_celsius(sensor_input.air_temp_k)
    proc_c = kelvin_to_celsius(sensor_input.process_temp_k)

    if air_c > float(limits.get("air_temp_c_max", 40.0)):
        abnormal_sensors.append(f"Air temperature high ({air_c:.1f} °C)")
    if proc_c > float(limits.get("process_temp_c_max", 48.0)):
        abnormal_sensors.append(f"Process temperature high ({proc_c:.1f} °C)")
    if sensor_input.rotational_speed_rpm < float(limits.get("rpm_min", 1100.0)):
        abnormal_sensors.append(
            f"Rotational speed low ({sensor_input.rotational_speed_rpm:.0f} rpm)"
        )
    elif sensor_input.rotational_speed_rpm > float(limits.get("rpm_max", 2600.0)):
        abnormal_sensors.append(
            f"Rotational speed high ({sensor_input.rotational_speed_rpm:.0f} rpm)"
        )
    if sensor_input.torque_nm > float(limits.get("torque_max", 60.0)):
        abnormal_sensors.append(f"Torque high ({sensor_input.torque_nm:.1f} Nm)")
    if sensor_input.tool_wear_min > float(limits.get("tool_wear_max", 200.0)):
        abnormal_sensors.append(f"Tool wear high ({sensor_input.tool_wear_min:.0f} min)")

    # Simulated demonstration sensors (clearly separated from AI4I core features)
    if sensor_input.vibration_mm_s is not None:
        if sensor_input.vibration_mm_s > float(limits.get("vibration_mm_s_max", 7.5)):
            abnormal_sensors.append(
                f"Simulated vibration elevated ({sensor_input.vibration_mm_s:.2f} mm/s)"
            )
    if sensor_input.pressure_bar is not None:
        p_min = float(limits.get("pressure_bar_min", 4.0))
        p_max = float(limits.get("pressure_bar_max", 9.0))
        if sensor_input.pressure_bar < p_min or sensor_input.pressure_bar > p_max:
            abnormal_sensors.append(
                f"Simulated pressure out of range ({sensor_input.pressure_bar:.2f} bar)"
            )
    if sensor_input.voltage_v is not None:
        v_min = float(limits.get("voltage_v_min", 210.0))
        v_max = float(limits.get("voltage_v_max", 250.0))
        if sensor_input.voltage_v < v_min or sensor_input.voltage_v > v_max:
            abnormal_sensors.append(
                f"Simulated voltage out of range ({sensor_input.voltage_v:.1f} V)"
            )

    if anomaly_bundle is not None and "pipeline" in anomaly_bundle:
        pipeline: Pipeline = anomaly_bundle["pipeline"]  # type: ignore[assignment]
        numeric_df = features_df[MODEL_NUMERIC_FEATURES]
        pred = int(pipeline.predict(numeric_df)[0])  # 1 = normal, -1 = anomaly
        raw_decision = float(pipeline.decision_function(numeric_df)[0])
        # Higher anomaly_score means MORE anomalous (invert decision_function)
        anomaly_score = float(-raw_decision)
        is_if_anomaly = pred == -1

        # Also inspect z-scores vs training distribution to identify deviating core sensors
        stats = anomaly_bundle.get("feature_stats", {})
        if isinstance(stats, dict) and is_if_anomaly:
            for col in [
                "Air temperature [K]",
                "Process temperature [K]",
                "Rotational speed [rpm]",
                "Torque [Nm]",
                "Tool wear [min]",
            ]:
                if col in stats:
                    col_stats = stats[col]
                    z = abs(float(numeric_df[col].iloc[0]) - col_stats["mean"]) / col_stats["std"]
                    if z >= 2.5:
                        tag = f"{col} statistically unusual (z={z:.1f})"
                        if not any(col.split("[")[0].strip().lower() in s.lower() for s in abnormal_sensors):
                            abnormal_sensors.append(tag)
    else:
        is_if_anomaly = len(abnormal_sensors) > 0
        anomaly_score = 0.25 if is_if_anomaly else -0.15

    is_anomaly = bool(is_if_anomaly or len(abnormal_sensors) > 0)
    status = "Anomalous" if is_anomaly else "Normal"

    if is_anomaly:
        detail = "; ".join(abnormal_sensors) if abnormal_sensors else "Multivariate Isolation Forest outlier"
        explanation = (
            f"Unusual operating pattern detected ({detail}). "
            "Note: Anomaly detection flags unusual sensor patterns and is separate from "
            "supervised machine failure prediction."
        )
    else:
        explanation = (
            "Sensor readings fall within normal historical and configured operating patterns."
        )

    return AnomalyResult(
        is_anomaly=is_anomaly,
        anomaly_score=round(anomaly_score, 4),
        status=status,
        abnormal_sensors=abnormal_sensors,
        explanation=explanation,
    )
