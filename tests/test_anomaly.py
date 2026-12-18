"""Tests for Isolation Forest anomaly detection component."""

from __future__ import annotations

from backend.anomaly_detection import evaluate_anomaly
from backend.feature_engineering import sensor_input_to_dataframe
from models.schemas import SensorInput


def test_anomaly_detection_normal_vs_outlier(trained_model_bundle: dict) -> None:
    anomaly_bundle = trained_model_bundle["anomaly_bundle"]

    normal = SensorInput(
        machine_id="MCH-101",
        product_type="M",
        air_temp_k=299.5,
        process_temp_k=309.7,
        rotational_speed_rpm=1520.0,
        torque_nm=40.0,
        tool_wear_min=80.0,
        vibration_mm_s=2.3,
        pressure_bar=6.5,
        voltage_v=230.0,
    )
    normal_df = sensor_input_to_dataframe(normal)
    res_norm = evaluate_anomaly(anomaly_bundle, normal_df, normal)
    assert res_norm.status == "Normal"
    assert res_norm.is_anomaly is False

    outlier = SensorInput(
        machine_id="MCH-101",
        product_type="M",
        air_temp_k=330.0,
        process_temp_k=355.0,
        rotational_speed_rpm=2800.0,
        torque_nm=85.0,
        tool_wear_min=240.0,
        vibration_mm_s=12.4,
        pressure_bar=11.5,
        voltage_v=265.0,
    )
    outlier_df = sensor_input_to_dataframe(outlier)
    res_out = evaluate_anomaly(anomaly_bundle, outlier_df, outlier)
    assert res_out.status == "Anomalous"
    assert res_out.is_anomaly is True
    assert len(res_out.abnormal_sensors) >= 1
    assert "separate from" in res_out.explanation.lower()
