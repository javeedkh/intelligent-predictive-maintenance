"""Tests for failure prediction engine, risk classification, explainability, and simulation."""

from __future__ import annotations

import pytest

from backend.prediction_engine import PredictionEngine
from backend.sensor_simulator import SensorSimulator
from models.schemas import SensorInput
from utils.helpers import classify_risk


def test_normal_machine_prediction_scenario_a(trained_model_bundle: dict) -> None:
    """Scenario A: normal operating conditions yield valid probability and explanation."""
    engine = PredictionEngine(trained_model_bundle)
    normal_input = SensorInput(
        machine_id="MCH-101",
        product_type="M",
        air_temp_k=299.5,
        process_temp_k=309.5,
        rotational_speed_rpm=1520.0,
        torque_nm=39.0,
        tool_wear_min=45.0,
    )
    res = engine.predict(normal_input)
    assert 0.0 <= res.failure_probability <= 1.0
    assert res.risk_category in ("Low", "Moderate", "High", "Critical")
    assert len(res.contributing_features) > 0
    assert len(res.recommended_actions) > 0


def test_abnormal_machine_prediction_scenario_b(trained_model_bundle: dict) -> None:
    """Scenario B: extreme high temp/torque/wear produces higher failure risk & recommendations."""
    engine = PredictionEngine(trained_model_bundle)
    normal_res = engine.predict(
        SensorInput(
            machine_id="MCH-101",
            product_type="M",
            air_temp_k=299.0,
            process_temp_k=309.0,
            rotational_speed_rpm=1520.0,
            torque_nm=38.0,
            tool_wear_min=30.0,
        )
    )
    abnormal_res = engine.predict(
        SensorInput(
            machine_id="MCH-101",
            product_type="L",
            air_temp_k=304.0,
            process_temp_k=322.0,
            rotational_speed_rpm=1280.0,
            torque_nm=68.0,
            tool_wear_min=235.0,
        )
    )
    assert abnormal_res.failure_probability > normal_res.failure_probability
    assert abnormal_res.anomaly_result is not None
    assert abnormal_res.anomaly_result.is_anomaly is True


def test_configurable_risk_classification() -> None:
    custom = {"low_max": 0.15, "moderate_max": 0.40, "high_max": 0.70}
    assert classify_risk(0.10, custom) == "Low"
    assert classify_risk(0.25, custom) == "Moderate"
    assert classify_risk(0.55, custom) == "High"
    assert classify_risk(0.82, custom) == "Critical"


def test_invalid_sensor_input_raises_value_error(trained_model_bundle: dict) -> None:
    engine = PredictionEngine(trained_model_bundle)
    with pytest.raises(ValueError):
        engine.predict(
            SensorInput(
                machine_id="MCH-101",
                product_type="X",
                air_temp_k=100.0,
                process_temp_k=200.0,
                rotational_speed_rpm=-10.0,
                torque_nm=40.0,
                tool_wear_min=20.0,
            )
        )


def test_sensor_simulator_reproducibility_and_prediction_scenario_c(
    trained_model_bundle: dict,
) -> None:
    """Scenario C: simulator is reproducible by seed and feeds the prediction engine cleanly."""
    sim1 = SensorSimulator(seed=42)
    sim2 = SensorSimulator(seed=42)
    state1 = sim1.create_initial_state("MCH-101", "M", "Combined abnormal sensor conditions", seed=42)
    state2 = sim2.create_initial_state("MCH-101", "M", "Combined abnormal sensor conditions", seed=42)

    r1 = sim1.next_reading(state1)
    r2 = sim2.next_reading(state2)
    assert r1.air_temp_k == r2.air_temp_k
    assert r1.vibration_mm_s == r2.vibration_mm_s
    assert r1.is_simulated is True

    engine = PredictionEngine(trained_model_bundle)
    pred = engine.predict(r1)
    assert 0.0 <= pred.failure_probability <= 1.0
