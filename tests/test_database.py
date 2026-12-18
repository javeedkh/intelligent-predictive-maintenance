"""Tests for SQLite persistence, machine CRUD, historical records, and CSV export."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.database import DatabaseManager, _PostgresConnection
from models.schemas import MachineRecord, MaintenanceRecord


def test_database_persistence_across_restart_scenario_e(tmp_path: Path) -> None:
    """Scenario E: data persists cleanly when re-instantiating DatabaseManager."""
    db_file = tmp_path / "persist.db"
    db1 = DatabaseManager(db_path=db_file)

    db1.add_machine(
        MachineRecord(
            machine_id="MCH-200",
            machine_name="Rotary Compressor #2",
            machine_type="Rotary Compressor",
            department="Utilities & Compression",
            installation_date="2024-06-01",
            product_type="H",
        )
    )
    db1.save_prediction_and_update_machine(
        machine_id="MCH-200",
        air_temp_k=300.0,
        process_temp_k=310.0,
        rotational_speed_rpm=1500.0,
        torque_nm=42.0,
        tool_wear_min=90.0,
        product_type="H",
        predicted_failure_class=0,
        failure_probability=0.12,
        risk_category="Low",
        anomaly_status="Normal",
        anomaly_score=-0.1,
        contributing_features=[{"feature": "Torque [Nm]", "contribution": 0.02}],
        recommended_actions=["Continue monitoring."],
        model_version="v_test",
    )
    db1.add_maintenance_record(
        MaintenanceRecord(
            machine_id="MCH-200",
            maintenance_type="Preventive Inspection",
            description="Bearing and oil level verified.",
            performed_by="Tech Lead",
            maintenance_date="2025-12-01",
            cost_estimate=150.0,
        )
    )

    # Simulate application restart by creating a new DatabaseManager pointing to same SQLite file
    db2 = DatabaseManager(db_path=db_file)
    machines = db2.list_machines()
    preds = db2.get_predictions(machine_id="MCH-200")
    maint = db2.get_maintenance_records(machine_id="MCH-200")

    assert len(machines) == 1
    assert machines.iloc[0]["current_risk_level"] == "Low"
    assert len(preds) == 1
    assert float(preds.iloc[0]["failure_probability"]) == 0.12
    assert len(maint) == 1

    # Verify CSV export string generation
    csv_text = preds.to_csv(index=False)
    assert "MCH-200" in csv_text
    assert "v_test" in csv_text


def test_machine_edit_and_delete(temp_db: DatabaseManager, registered_machine: MachineRecord) -> None:
    registered_machine.machine_name = "Updated CNC Mill"
    registered_machine.operating_status = "Under Inspection"
    temp_db.update_machine(registered_machine)
    fetched = temp_db.get_machine("MCH-101")
    assert fetched is not None
    assert fetched["machine_name"] == "Updated CNC Mill"
    assert fetched["operating_status"] == "Under Inspection"

    temp_db.delete_machine("MCH-101")
    assert temp_db.get_machine("MCH-101") is None


def test_postgres_adapter_translates_insert_and_returns_generated_id() -> None:
    class Cursor:
        def fetchone(self) -> dict[str, int]:
            return {"reading_id": 17}

        def fetchall(self) -> list[dict[str, int]]:
            return []

    class Connection:
        statement = ""
        parameters: tuple[object, ...] = ()

        def execute(
            self, statement: str, parameters: tuple[object, ...]
        ) -> Cursor:
            self.statement = statement
            self.parameters = parameters
            return Cursor()

    connection = Connection()
    cursor = _PostgresConnection(connection).execute(
        "INSERT INTO sensor_readings (machine_id) VALUES (?)",
        ("MCH-101",),
    )

    assert connection.statement == (
        "INSERT INTO sensor_readings (machine_id) VALUES (%s) RETURNING reading_id"
    )
    assert connection.parameters == ("MCH-101",)
    assert cursor.lastrowid == 17


def test_vercel_requires_a_persistent_database_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("POSTGRES_URL", raising=False)

    with pytest.raises(RuntimeError, match="persistent PostgreSQL"):
        DatabaseManager()
