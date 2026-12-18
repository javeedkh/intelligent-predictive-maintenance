"""SQLite database layer with transactional integrity, foreign keys, and indexes."""

from __future__ import annotations

import json
import os
import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

import pandas as pd

from config.settings import (
    DATABASE_PATH,
    DEFAULT_RISK_THRESHOLDS,
    DEFAULT_SENSOR_LIMITS,
)
from models.schemas import AlertRecord, MachineRecord, MaintenanceRecord
from utils.helpers import utc_now_iso


class _PostgresCursor:
    def __init__(self, cursor: Any, lastrowid: Optional[int] = None) -> None:
        self._cursor = cursor
        self.lastrowid = lastrowid

    @property
    def description(self) -> Any:
        return self._cursor.description

    @property
    def rowcount(self) -> int:
        return self._cursor.rowcount

    def fetchone(self) -> Any:
        return self._cursor.fetchone()

    def fetchall(self) -> list[Any]:
        return self._cursor.fetchall()


class _PostgresConnection:
    _AUTO_ID_COLUMNS = {
        "sensor_readings": "reading_id",
        "predictions": "prediction_id",
        "maintenance_records": "record_id",
        "alerts": "alert_id",
        "model_versions": "version_id",
        "dataset_info": "dataset_id",
    }

    def __init__(self, connection: Any) -> None:
        self._connection = connection

    def execute(self, query: str, parameters: Any = ()) -> _PostgresCursor:
        statement = query.strip().rstrip(";")
        match = re.match(r"INSERT\s+INTO\s+([a-z_]+)", statement, re.IGNORECASE)
        id_column = (
            self._AUTO_ID_COLUMNS.get(match.group(1).lower())
            if match
            else None
        )
        if id_column and " RETURNING " not in statement.upper():
            statement = f"{statement} RETURNING {id_column}"
        cursor = self._connection.execute(statement.replace("?", "%s"), parameters)
        lastrowid = None
        if id_column:
            row = cursor.fetchone()
            lastrowid = int(row[id_column]) if row else None
        return _PostgresCursor(cursor, lastrowid)

    def executescript(self, script: str) -> None:
        for statement in script.split(";"):
            if statement.strip():
                self.execute(statement)


class DatabaseManager:
    """Persistent storage for local SQLite and hosted PostgreSQL deployments."""

    def __init__(self, db_path: Optional[Path | str] = None) -> None:
        self.database_url = (
            os.getenv("DATABASE_URL") or os.getenv("POSTGRES_URL")
            if db_path is None
            else None
        )
        self.is_remote = bool(self.database_url)
        if os.getenv("VERCEL") and db_path is None and not self.is_remote:
            raise RuntimeError(
                "Set DATABASE_URL to a persistent PostgreSQL connection before deploying."
            )
        self.db_path: Optional[Path] = None
        if not self.is_remote:
            self.db_path = Path(db_path or DATABASE_PATH)
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize_database()

    @contextmanager
    def transaction(self) -> Generator[Any, None, None]:
        """Yield a transaction against the configured persistent database."""
        if self.is_remote:
            import psycopg
            from psycopg.rows import dict_row

            with psycopg.connect(self.database_url, row_factory=dict_row) as conn:
                yield _PostgresConnection(conn)
            return

        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @property
    def database_initialized(self) -> bool:
        return self.is_remote or bool(self.db_path and self.db_path.exists())

    def _read_frame(self, query: str, parameters: Any = ()) -> pd.DataFrame:
        with self.transaction() as conn:
            cursor = conn.execute(query, parameters)
            rows = cursor.fetchall()
            columns = [
                getattr(column, "name", None) or column[0]
                for column in (cursor.description or [])
            ]
        return pd.DataFrame([dict(row) for row in rows], columns=columns)

    def initialize_database(self) -> None:
        """Create all 8 relational tables, indexes, and default settings if absent."""
        with self.transaction() as conn:
            schema = """
                CREATE TABLE IF NOT EXISTS machines (
                    machine_id TEXT PRIMARY KEY,
                    machine_name TEXT NOT NULL,
                    machine_type TEXT NOT NULL,
                    department TEXT NOT NULL,
                    installation_date TEXT NOT NULL,
                    operating_status TEXT NOT NULL DEFAULT 'Operational',
                    last_maintenance_date TEXT,
                    current_risk_level TEXT NOT NULL DEFAULT 'Unknown',
                    product_type TEXT NOT NULL DEFAULT 'M',
                    notes TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sensor_readings (
                    reading_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    machine_id TEXT NOT NULL,
                    air_temp_k REAL NOT NULL,
                    process_temp_k REAL NOT NULL,
                    rotational_speed_rpm REAL NOT NULL,
                    torque_nm REAL NOT NULL,
                    tool_wear_min REAL NOT NULL,
                    vibration_mm_s REAL,
                    pressure_bar REAL,
                    voltage_v REAL,
                    product_type TEXT NOT NULL DEFAULT 'M',
                    is_simulated INTEGER NOT NULL DEFAULT 0,
                    operating_state TEXT DEFAULT 'Manual Entry',
                    recorded_at TEXT NOT NULL,
                    FOREIGN KEY (machine_id) REFERENCES machines(machine_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS predictions (
                    prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    machine_id TEXT NOT NULL,
                    reading_id INTEGER,
                    air_temp_k REAL NOT NULL,
                    process_temp_k REAL NOT NULL,
                    rotational_speed_rpm REAL NOT NULL,
                    torque_nm REAL NOT NULL,
                    tool_wear_min REAL NOT NULL,
                    vibration_mm_s REAL,
                    pressure_bar REAL,
                    voltage_v REAL,
                    product_type TEXT NOT NULL,
                    predicted_failure_class INTEGER NOT NULL,
                    failure_probability REAL NOT NULL,
                    risk_category TEXT NOT NULL,
                    anomaly_status TEXT NOT NULL DEFAULT 'Normal',
                    anomaly_score REAL NOT NULL DEFAULT 0.0,
                    contributing_features_json TEXT DEFAULT '[]',
                    recommended_actions_json TEXT DEFAULT '[]',
                    model_version TEXT NOT NULL,
                    is_simulated INTEGER NOT NULL DEFAULT 0,
                    predicted_at TEXT NOT NULL,
                    FOREIGN KEY (machine_id) REFERENCES machines(machine_id) ON DELETE CASCADE,
                    FOREIGN KEY (reading_id) REFERENCES sensor_readings(reading_id) ON DELETE SET NULL
                );

                CREATE TABLE IF NOT EXISTS maintenance_records (
                    record_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    machine_id TEXT NOT NULL,
                    maintenance_type TEXT NOT NULL,
                    description TEXT NOT NULL,
                    performed_by TEXT NOT NULL,
                    maintenance_date TEXT NOT NULL,
                    outcome TEXT NOT NULL DEFAULT 'Completed',
                    cost_estimate REAL DEFAULT 0.0,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (machine_id) REFERENCES machines(machine_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS alerts (
                    alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    machine_id TEXT NOT NULL,
                    alert_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    triggering_sensor_info TEXT NOT NULL,
                    predicted_failure_risk REAL,
                    suggested_action TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'Open',
                    condition_fingerprint TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    acknowledged_at TEXT,
                    resolved_at TEXT,
                    FOREIGN KEY (machine_id) REFERENCES machines(machine_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS model_versions (
                    version_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_version TEXT NOT NULL UNIQUE,
                    model_name TEXT NOT NULL,
                    trained_at TEXT NOT NULL,
                    training_records INTEGER NOT NULL,
                    testing_records INTEGER NOT NULL,
                    metrics_json TEXT NOT NULL,
                    feature_names_json TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    artifact_path TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS dataset_info (
                    dataset_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dataset_name TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    total_rows INTEGER NOT NULL,
                    cleaned_rows INTEGER NOT NULL,
                    failure_count INTEGER NOT NULL,
                    failure_rate REAL NOT NULL,
                    columns_json TEXT NOT NULL,
                    summary_json TEXT NOT NULL,
                    loaded_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS application_settings (
                    setting_key TEXT PRIMARY KEY,
                    setting_value_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_readings_machine_time
                    ON sensor_readings(machine_id, recorded_at DESC);
                CREATE INDEX IF NOT EXISTS idx_predictions_machine_time
                    ON predictions(machine_id, predicted_at DESC);
                CREATE INDEX IF NOT EXISTS idx_predictions_risk
                    ON predictions(risk_category);
                CREATE INDEX IF NOT EXISTS idx_alerts_machine_status
                    ON alerts(machine_id, status);
                CREATE INDEX IF NOT EXISTS idx_alerts_fingerprint
                    ON alerts(machine_id, condition_fingerprint, status);
                CREATE INDEX IF NOT EXISTS idx_maintenance_machine_date
                    ON maintenance_records(machine_id, maintenance_date DESC);
                """
            if self.is_remote:
                schema = schema.replace(
                    "INTEGER PRIMARY KEY AUTOINCREMENT", "BIGSERIAL PRIMARY KEY"
                ).replace(" REAL ", " DOUBLE PRECISION ")
            conn.executescript(schema)
            now = utc_now_iso()
            defaults = {
                "risk_thresholds": DEFAULT_RISK_THRESHOLDS,
                "sensor_limits": DEFAULT_SENSOR_LIMITS,
            }
            for key, value in defaults.items():
                conn.execute(
                    """
                    INSERT INTO application_settings (setting_key, setting_value_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(setting_key) DO NOTHING
                    """,
                    (key, json.dumps(value), now),
                )

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------
    def get_setting(self, key: str, default: Any = None) -> Any:
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT setting_value_json FROM application_settings WHERE setting_key = ?",
                (key,),
            ).fetchone()
        if row is None:
            return default
        return json.loads(row["setting_value_json"])

    def save_setting(self, key: str, value: Any) -> None:
        now = utc_now_iso()
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO application_settings (setting_key, setting_value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(setting_key) DO UPDATE SET
                    setting_value_json = excluded.setting_value_json,
                    updated_at = excluded.updated_at
                """,
                (key, json.dumps(value), now),
            )

    def get_risk_thresholds(self) -> Dict[str, float]:
        return self.get_setting("risk_thresholds", dict(DEFAULT_RISK_THRESHOLDS))

    def get_sensor_limits(self) -> Dict[str, float]:
        return self.get_setting("sensor_limits", dict(DEFAULT_SENSOR_LIMITS))

    # ------------------------------------------------------------------
    # Machines
    # ------------------------------------------------------------------
    def add_machine(self, machine: MachineRecord) -> None:
        now = utc_now_iso()
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO machines (
                    machine_id, machine_name, machine_type, department,
                    installation_date, operating_status, last_maintenance_date,
                    current_risk_level, product_type, notes, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    machine.machine_id.strip(),
                    machine.machine_name.strip(),
                    machine.machine_type.strip(),
                    machine.department.strip(),
                    machine.installation_date,
                    machine.operating_status,
                    machine.last_maintenance_date,
                    machine.current_risk_level,
                    machine.product_type,
                    machine.notes,
                    now,
                    now,
                ),
            )

    def update_machine(self, machine: MachineRecord) -> None:
        now = utc_now_iso()
        with self.transaction() as conn:
            conn.execute(
                """
                UPDATE machines
                SET machine_name = ?,
                    machine_type = ?,
                    department = ?,
                    installation_date = ?,
                    operating_status = ?,
                    last_maintenance_date = ?,
                    product_type = ?,
                    notes = ?,
                    updated_at = ?
                WHERE machine_id = ?
                """,
                (
                    machine.machine_name.strip(),
                    machine.machine_type.strip(),
                    machine.department.strip(),
                    machine.installation_date,
                    machine.operating_status,
                    machine.last_maintenance_date,
                    machine.product_type,
                    machine.notes,
                    now,
                    machine.machine_id,
                ),
            )

    def update_machine_risk(self, machine_id: str, risk_level: str) -> None:
        now = utc_now_iso()
        with self.transaction() as conn:
            conn.execute(
                "UPDATE machines SET current_risk_level = ?, updated_at = ? WHERE machine_id = ?",
                (risk_level, now, machine_id),
            )

    def delete_machine(self, machine_id: str) -> None:
        with self.transaction() as conn:
            conn.execute("DELETE FROM machines WHERE machine_id = ?", (machine_id,))

    def get_machine(self, machine_id: str) -> Optional[Dict[str, Any]]:
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM machines WHERE machine_id = ?", (machine_id,)
            ).fetchone()
        return dict(row) if row else None

    def list_machines(self) -> pd.DataFrame:
        return self._read_frame("SELECT * FROM machines ORDER BY machine_id ASC")

    # ------------------------------------------------------------------
    # Sensor Readings & Predictions (Transactional)
    # ------------------------------------------------------------------
    def save_sensor_reading(
        self,
        machine_id: str,
        air_temp_k: float,
        process_temp_k: float,
        rotational_speed_rpm: float,
        torque_nm: float,
        tool_wear_min: float,
        product_type: str = "M",
        vibration_mm_s: Optional[float] = None,
        pressure_bar: Optional[float] = None,
        voltage_v: Optional[float] = None,
        is_simulated: bool = False,
        operating_state: str = "Manual Entry",
        recorded_at: Optional[str] = None,
    ) -> int:
        ts = recorded_at or utc_now_iso()
        with self.transaction() as conn:
            cursor = conn.execute(
                """
                INSERT INTO sensor_readings (
                    machine_id, air_temp_k, process_temp_k, rotational_speed_rpm,
                    torque_nm, tool_wear_min, vibration_mm_s, pressure_bar, voltage_v,
                    product_type, is_simulated, operating_state, recorded_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    machine_id,
                    air_temp_k,
                    process_temp_k,
                    rotational_speed_rpm,
                    torque_nm,
                    tool_wear_min,
                    vibration_mm_s,
                    pressure_bar,
                    voltage_v,
                    product_type,
                    int(is_simulated),
                    operating_state,
                    ts,
                ),
            )
            return int(cursor.lastrowid)

    def save_prediction_and_update_machine(
        self,
        machine_id: str,
        air_temp_k: float,
        process_temp_k: float,
        rotational_speed_rpm: float,
        torque_nm: float,
        tool_wear_min: float,
        product_type: str,
        predicted_failure_class: int,
        failure_probability: float,
        risk_category: str,
        anomaly_status: str,
        anomaly_score: float,
        contributing_features: List[Dict[str, Any]],
        recommended_actions: List[str],
        model_version: str,
        vibration_mm_s: Optional[float] = None,
        pressure_bar: Optional[float] = None,
        voltage_v: Optional[float] = None,
        is_simulated: bool = False,
        operating_state: str = "Manual Entry",
        timestamp: Optional[str] = None,
    ) -> Tuple[int, int]:
        """Atomically persist sensor reading, prediction, and updated machine risk."""
        ts = timestamp or utc_now_iso()
        with self.transaction() as conn:
            reading_cur = conn.execute(
                """
                INSERT INTO sensor_readings (
                    machine_id, air_temp_k, process_temp_k, rotational_speed_rpm,
                    torque_nm, tool_wear_min, vibration_mm_s, pressure_bar, voltage_v,
                    product_type, is_simulated, operating_state, recorded_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    machine_id,
                    air_temp_k,
                    process_temp_k,
                    rotational_speed_rpm,
                    torque_nm,
                    tool_wear_min,
                    vibration_mm_s,
                    pressure_bar,
                    voltage_v,
                    product_type,
                    int(is_simulated),
                    operating_state,
                    ts,
                ),
            )
            reading_id = int(reading_cur.lastrowid)

            pred_cur = conn.execute(
                """
                INSERT INTO predictions (
                    machine_id, reading_id, air_temp_k, process_temp_k,
                    rotational_speed_rpm, torque_nm, tool_wear_min,
                    vibration_mm_s, pressure_bar, voltage_v, product_type,
                    predicted_failure_class, failure_probability, risk_category,
                    anomaly_status, anomaly_score, contributing_features_json,
                    recommended_actions_json, model_version, is_simulated, predicted_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    machine_id,
                    reading_id,
                    air_temp_k,
                    process_temp_k,
                    rotational_speed_rpm,
                    torque_nm,
                    tool_wear_min,
                    vibration_mm_s,
                    pressure_bar,
                    voltage_v,
                    product_type,
                    int(predicted_failure_class),
                    float(failure_probability),
                    risk_category,
                    anomaly_status,
                    float(anomaly_score),
                    json.dumps(contributing_features),
                    json.dumps(recommended_actions),
                    model_version,
                    int(is_simulated),
                    ts,
                ),
            )
            prediction_id = int(pred_cur.lastrowid)

            conn.execute(
                "UPDATE machines SET current_risk_level = ?, updated_at = ? WHERE machine_id = ?",
                (risk_category, ts, machine_id),
            )

        return reading_id, prediction_id

    def get_sensor_readings(
        self,
        machine_id: Optional[str] = None,
        limit: int = 1000,
    ) -> pd.DataFrame:
        query = "SELECT * FROM sensor_readings"
        params: List[Any] = []
        if machine_id and machine_id != "All":
            query += " WHERE machine_id = ?"
            params.append(machine_id)
        query += " ORDER BY recorded_at DESC, reading_id DESC LIMIT ?"
        params.append(limit)
        return self._read_frame(query, params)

    def get_predictions(
        self,
        machine_id: Optional[str] = None,
        risk_category: Optional[str] = None,
        limit: int = 1000,
    ) -> pd.DataFrame:
        query = "SELECT * FROM predictions WHERE 1=1"
        params: List[Any] = []
        if machine_id and machine_id != "All":
            query += " AND machine_id = ?"
            params.append(machine_id)
        if risk_category and risk_category != "All":
            query += " AND risk_category = ?"
            params.append(risk_category)
        query += " ORDER BY predicted_at DESC, prediction_id DESC LIMIT ?"
        params.append(limit)
        return self._read_frame(query, params)

    # ------------------------------------------------------------------
    # Maintenance Records
    # ------------------------------------------------------------------
    def add_maintenance_record(self, record: MaintenanceRecord) -> int:
        now = utc_now_iso()
        with self.transaction() as conn:
            cur = conn.execute(
                """
                INSERT INTO maintenance_records (
                    machine_id, maintenance_type, description, performed_by,
                    maintenance_date, outcome, cost_estimate, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.machine_id,
                    record.maintenance_type,
                    record.description,
                    record.performed_by,
                    record.maintenance_date,
                    record.outcome,
                    float(record.cost_estimate),
                    now,
                ),
            )
            conn.execute(
                "UPDATE machines SET last_maintenance_date = ?, updated_at = ? WHERE machine_id = ?",
                (record.maintenance_date, now, record.machine_id),
            )
            return int(cur.lastrowid)

    def get_maintenance_records(
        self, machine_id: Optional[str] = None, limit: int = 500
    ) -> pd.DataFrame:
        query = "SELECT * FROM maintenance_records"
        params: List[Any] = []
        if machine_id and machine_id != "All":
            query += " WHERE machine_id = ?"
            params.append(machine_id)
        query += " ORDER BY maintenance_date DESC, record_id DESC LIMIT ?"
        params.append(limit)
        return self._read_frame(query, params)

    # ------------------------------------------------------------------
    # Alerts (with deduplication by active fingerprint)
    # ------------------------------------------------------------------
    def create_alert_if_new(
        self, alert: AlertRecord, condition_fingerprint: str
    ) -> Optional[int]:
        """Insert an alert only if no active (Open/Acknowledged) alert shares the fingerprint."""
        ts = alert.timestamp or utc_now_iso()
        with self.transaction() as conn:
            existing = conn.execute(
                """
                SELECT alert_id FROM alerts
                WHERE machine_id = ?
                  AND condition_fingerprint = ?
                  AND status IN ('Open', 'Acknowledged')
                LIMIT 1
                """,
                (alert.machine_id, condition_fingerprint),
            ).fetchone()
            if existing is not None:
                return None

            cur = conn.execute(
                """
                INSERT INTO alerts (
                    machine_id, alert_type, severity, triggering_sensor_info,
                    predicted_failure_risk, suggested_action, status,
                    condition_fingerprint, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    alert.machine_id,
                    alert.alert_type,
                    alert.severity,
                    alert.triggering_sensor_info,
                    alert.predicted_failure_risk,
                    alert.suggested_action,
                    alert.status,
                    condition_fingerprint,
                    ts,
                ),
            )
            return int(cur.lastrowid)

    def update_alert_status(self, alert_id: int, new_status: str) -> None:
        now = utc_now_iso()
        with self.transaction() as conn:
            if new_status == "Acknowledged":
                conn.execute(
                    "UPDATE alerts SET status = ?, acknowledged_at = ? WHERE alert_id = ?",
                    (new_status, now, alert_id),
                )
            elif new_status == "Resolved":
                conn.execute(
                    "UPDATE alerts SET status = ?, resolved_at = ? WHERE alert_id = ?",
                    (new_status, now, alert_id),
                )
            else:
                conn.execute(
                    "UPDATE alerts SET status = ? WHERE alert_id = ?",
                    (new_status, alert_id),
                )

    def get_alerts(
        self,
        machine_id: Optional[str] = None,
        status: Optional[str] = None,
        severity: Optional[str] = None,
        limit: int = 500,
    ) -> pd.DataFrame:
        query = "SELECT * FROM alerts WHERE 1=1"
        params: List[Any] = []
        if machine_id and machine_id != "All":
            query += " AND machine_id = ?"
            params.append(machine_id)
        if status and status != "All":
            query += " AND status = ?"
            params.append(status)
        if severity and severity != "All":
            query += " AND severity = ?"
            params.append(severity)
        query += " ORDER BY created_at DESC, alert_id DESC LIMIT ?"
        params.append(limit)
        return self._read_frame(query, params)

    # ------------------------------------------------------------------
    # Model Versions & Dataset Info
    # ------------------------------------------------------------------
    def register_model_version(
        self,
        model_version: str,
        model_name: str,
        trained_at: str,
        training_records: int,
        testing_records: int,
        metrics: Dict[str, Any],
        feature_names: List[str],
        config: Dict[str, Any],
        artifact_path: str,
        set_active: bool = True,
    ) -> None:
        with self.transaction() as conn:
            if set_active:
                conn.execute("UPDATE model_versions SET is_active = 0")
            conn.execute(
                """
                INSERT INTO model_versions (
                    model_version, model_name, trained_at, training_records,
                    testing_records, metrics_json, feature_names_json,
                    config_json, artifact_path, is_active
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(model_version) DO UPDATE SET
                    model_name = excluded.model_name,
                    trained_at = excluded.trained_at,
                    training_records = excluded.training_records,
                    testing_records = excluded.testing_records,
                    metrics_json = excluded.metrics_json,
                    feature_names_json = excluded.feature_names_json,
                    config_json = excluded.config_json,
                    artifact_path = excluded.artifact_path,
                    is_active = excluded.is_active
                """,
                (
                    model_version,
                    model_name,
                    trained_at,
                    training_records,
                    testing_records,
                    json.dumps(metrics),
                    json.dumps(feature_names),
                    json.dumps(config),
                    artifact_path,
                    int(set_active),
                ),
            )

    def get_model_versions(self) -> pd.DataFrame:
        return self._read_frame(
            "SELECT * FROM model_versions ORDER BY version_id DESC"
        )

    def register_dataset_info(
        self,
        dataset_name: str,
        source_type: str,
        file_path: str,
        total_rows: int,
        cleaned_rows: int,
        failure_count: int,
        failure_rate: float,
        columns: List[str],
        summary: Dict[str, Any],
    ) -> None:
        now = utc_now_iso()
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO dataset_info (
                    dataset_name, source_type, file_path, total_rows, cleaned_rows,
                    failure_count, failure_rate, columns_json, summary_json, loaded_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dataset_name,
                    source_type,
                    file_path,
                    int(total_rows),
                    int(cleaned_rows),
                    int(failure_count),
                    float(failure_rate),
                    json.dumps(columns),
                    json.dumps(summary),
                    now,
                ),
            )

    def get_latest_dataset_info(self) -> Optional[Dict[str, Any]]:
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM dataset_info ORDER BY dataset_id DESC LIMIT 1"
            ).fetchone()
        return dict(row) if row else None
