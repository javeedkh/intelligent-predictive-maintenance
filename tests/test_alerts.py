"""Tests for maintenance alert generation, deduplication, and status workflow."""

from __future__ import annotations

from backend.alert_engine import evaluate_and_create_alerts
from backend.database import DatabaseManager
from backend.prediction_engine import PredictionEngine
from models.schemas import MachineRecord, SensorInput


def test_alert_generation_deduplication_and_resolution_scenario_d(
    temp_db: DatabaseManager,
    registered_machine: MachineRecord,
    trained_model_bundle: dict,
) -> None:
    """Scenario D: triggering high-risk/limit conditions creates deduplicated alerts."""
    engine = PredictionEngine(trained_model_bundle)
    risky_input = SensorInput(
        machine_id=registered_machine.machine_id,
        product_type="L",
        air_temp_k=320.0,
        process_temp_k=340.0,
        rotational_speed_rpm=1200.0,
        torque_nm=72.0,
        tool_wear_min=235.0,
        vibration_mm_s=10.5,
        is_simulated=True,
    )
    pred = engine.predict(risky_input)

    created_first = evaluate_and_create_alerts(temp_db, risky_input, pred)
    assert len(created_first) >= 1

    # Repeating the identical unchanged condition must NOT create duplicate Open alerts
    created_second = evaluate_and_create_alerts(temp_db, risky_input, pred)
    assert len(created_second) == 0

    alerts_df = temp_db.get_alerts(machine_id=registered_machine.machine_id)
    assert len(alerts_df) == len(created_first)
    first_id = int(alerts_df.iloc[0]["alert_id"])

    temp_db.update_alert_status(first_id, "Acknowledged")
    ack_df = temp_db.get_alerts(machine_id=registered_machine.machine_id, status="Acknowledged")
    assert len(ack_df) == 1

    temp_db.update_alert_status(first_id, "Resolved")
    res_df = temp_db.get_alerts(machine_id=registered_machine.machine_id, status="Resolved")
    assert len(res_df) == 1
