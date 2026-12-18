"""System Settings page: configurable risk thresholds and sensor operating limits."""

from __future__ import annotations

import streamlit as st

from backend.database import DatabaseManager
from config.settings import DEFAULT_RISK_THRESHOLDS, DEFAULT_SENSOR_LIMITS
from frontend.styles import render_page_banner


def render(db: DatabaseManager) -> None:
    render_page_banner(
        "System Settings",
        "Configure risk display thresholds, sensor operating limits, and inspect database status.",
    )

    risk_cfg = db.get_risk_thresholds()
    limit_cfg = db.get_sensor_limits()

    st.markdown(
        '<div class="ipm-warning-box">'
        "<strong>Important Threshold Notice:</strong> Risk classification bands below are "
        "<strong>application display thresholds</strong> for prioritizing operator review, not universally "
        "validated industrial safety thresholds."
        "</div>",
        unsafe_allow_html=True,
    )

    col_r, col_s = st.columns(2)

    with col_r:
        st.markdown("#### Risk Classification Thresholds (%)")
        with st.form("risk_thresholds_form"):
            low_max_pct = st.number_input(
                "Low Risk Upper Bound (%)",
                min_value=1.0,
                max_value=80.0,
                value=float(risk_cfg.get("low_max", 0.20)) * 100.0,
                step=1.0,
            )
            mod_max_pct = st.number_input(
                "Moderate Risk Upper Bound (%)",
                min_value=5.0,
                max_value=90.0,
                value=float(risk_cfg.get("moderate_max", 0.50)) * 100.0,
                step=1.0,
            )
            high_max_pct = st.number_input(
                "High Risk Upper Bound (%)",
                min_value=10.0,
                max_value=99.0,
                value=float(risk_cfg.get("high_max", 0.75)) * 100.0,
                step=1.0,
            )
            c_save, c_reset = st.columns(2)
            save_risk = c_save.form_submit_button("Save Risk Thresholds", type="primary")
            reset_risk = c_reset.form_submit_button("Reset to Defaults")

            if save_risk:
                if not (low_max_pct < mod_max_pct < high_max_pct):
                    st.error("Thresholds must satisfy: Low < Moderate < High.")
                else:
                    db.save_setting(
                        "risk_thresholds",
                        {
                            "low_max": round(low_max_pct / 100.0, 4),
                            "moderate_max": round(mod_max_pct / 100.0, 4),
                            "high_max": round(high_max_pct / 100.0, 4),
                        },
                    )
                    st.success("Risk thresholds updated and persisted in SQLite.")
                    st.rerun()

            if reset_risk:
                db.save_setting("risk_thresholds", dict(DEFAULT_RISK_THRESHOLDS))
                st.info("Risk thresholds reset to defaults.")
                st.rerun()

    with col_s:
        st.markdown("#### Sensor Operating Limits (Alert & Anomaly Triggers)")
        with st.form("sensor_limits_form"):
            l1, l2 = st.columns(2)
            with l1:
                air_max = st.number_input("Max Air Temp (°C)", value=float(limit_cfg.get("air_temp_c_max", 40.0)))
                proc_max = st.number_input("Max Process Temp (°C)", value=float(limit_cfg.get("process_temp_c_max", 48.0)))
                rpm_min = st.number_input("Min RPM", value=float(limit_cfg.get("rpm_min", 1100.0)))
                rpm_max = st.number_input("Max RPM", value=float(limit_cfg.get("rpm_max", 2600.0)))
                torque_max = st.number_input("Max Torque (Nm)", value=float(limit_cfg.get("torque_max", 60.0)))
            with l2:
                wear_max = st.number_input("Max Tool Wear (min)", value=float(limit_cfg.get("tool_wear_max", 200.0)))
                vib_max = st.number_input("Max Simulated Vibration (mm/s)", value=float(limit_cfg.get("vibration_mm_s_max", 7.5)))
                p_min = st.number_input("Min Simulated Pressure (bar)", value=float(limit_cfg.get("pressure_bar_min", 4.0)))
                p_max = st.number_input("Max Simulated Pressure (bar)", value=float(limit_cfg.get("pressure_bar_max", 9.0)))
                v_min = st.number_input("Min Simulated Voltage (V)", value=float(limit_cfg.get("voltage_v_min", 210.0)))
                v_max = st.number_input("Max Simulated Voltage (V)", value=float(limit_cfg.get("voltage_v_max", 250.0)))

            c_lsave, c_lreset = st.columns(2)
            save_lim = c_lsave.form_submit_button("Save Sensor Limits", type="primary")
            reset_lim = c_lreset.form_submit_button("Reset Limits")

            if save_lim:
                db.save_setting(
                    "sensor_limits",
                    {
                        "air_temp_c_max": air_max,
                        "process_temp_c_max": proc_max,
                        "rpm_min": rpm_min,
                        "rpm_max": rpm_max,
                        "torque_max": torque_max,
                        "tool_wear_max": wear_max,
                        "vibration_mm_s_max": vib_max,
                        "pressure_bar_min": p_min,
                        "pressure_bar_max": p_max,
                        "voltage_v_min": v_min,
                        "voltage_v_max": v_max,
                    },
                )
                st.success("Sensor operating limits persisted in SQLite.")
                st.rerun()

            if reset_lim:
                db.save_setting("sensor_limits", dict(DEFAULT_SENSOR_LIMITS))
                st.info("Sensor limits reset to defaults.")
                st.rerun()

    st.markdown('<div class="ipm-section-title">Persistence & Storage Diagnostics</div>', unsafe_allow_html=True)
    st.write(f"**SQLite Database Path:** `{db.db_path}` (Exists: `{db.db_path.exists()}`)")
    st.write(
        f"**Stored Records:** Machines: `{len(db.list_machines())}` | "
        f"Sensor Readings: `{len(db.get_sensor_readings(limit=100000))}` | "
        f"Predictions: `{len(db.get_predictions(limit=100000))}` | "
        f"Alerts: `{len(db.get_alerts(limit=100000))}` | "
        f"Maintenance Logs: `{len(db.get_maintenance_records(limit=100000))}`"
    )
