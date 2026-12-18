"""Live Sensor Monitoring page with reproducible stateful simulation and real-time ML updates."""

from __future__ import annotations

import time
from typing import List

import pandas as pd
import streamlit as st

from backend.alert_engine import evaluate_and_create_alerts
from backend.database import DatabaseManager
from backend.prediction_engine import PredictionEngine
from backend.sensor_simulator import SensorSimulator, SimulationState
from config.settings import DEFAULT_SIMULATION_SEED, SIMULATION_PROFILES
from frontend.styles import render_kpi_card, render_page_banner
from models.model_manager import ModelManager
from utils.helpers import kelvin_to_celsius, risk_badge_html, risk_color
from utils.visualization import plot_sensor_trends


def _run_simulation_tick(
    db: DatabaseManager,
    engine: PredictionEngine | None,
) -> None:
    """Advance simulation by one tick, run ML prediction + anomaly detection, and persist."""
    sim: SensorSimulator = st.session_state["sim_engine"]
    state: SimulationState = st.session_state["sim_state"]

    reading = sim.next_reading(state)
    risk_thresholds = db.get_risk_thresholds()
    sensor_limits = db.get_sensor_limits()

    record = {
        "step": state.step,
        "recorded_at": time.strftime("%H:%M:%S"),
        "air_temp_c": round(kelvin_to_celsius(reading.air_temp_k), 2),
        "process_temp_c": round(kelvin_to_celsius(reading.process_temp_k), 2),
        "rotational_speed_rpm": reading.rotational_speed_rpm,
        "torque_nm": reading.torque_nm,
        "tool_wear_min": reading.tool_wear_min,
        "vibration_mm_s": reading.vibration_mm_s,
        "pressure_bar": reading.pressure_bar,
        "voltage_v": reading.voltage_v,
        "operating_state": state.profile,
        "failure_probability": None,
        "risk_category": "Model Not Loaded",
        "anomaly_status": "Unknown",
        "anomaly_score": 0.0,
    }

    if engine is not None:
        pred = engine.predict(
            reading,
            risk_thresholds=risk_thresholds,
            sensor_limits=sensor_limits,
        )
        record["failure_probability"] = round(pred.failure_probability * 100.0, 2)
        record["risk_category"] = pred.risk_category
        record["anomaly_status"] = pred.anomaly_result.status if pred.anomaly_result else "Normal"
        record["anomaly_score"] = pred.anomaly_result.anomaly_score if pred.anomaly_result else 0.0

        db.save_prediction_and_update_machine(
            machine_id=reading.machine_id,
            air_temp_k=reading.air_temp_k,
            process_temp_k=reading.process_temp_k,
            rotational_speed_rpm=reading.rotational_speed_rpm,
            torque_nm=reading.torque_nm,
            tool_wear_min=reading.tool_wear_min,
            product_type=reading.product_type,
            predicted_failure_class=pred.predicted_failure_class,
            failure_probability=pred.failure_probability,
            risk_category=pred.risk_category,
            anomaly_status=record["anomaly_status"],
            anomaly_score=record["anomaly_score"],
            contributing_features=pred.contributing_features,
            recommended_actions=pred.recommended_actions,
            model_version=pred.model_version,
            vibration_mm_s=reading.vibration_mm_s,
            pressure_bar=reading.pressure_bar,
            voltage_v=reading.voltage_v,
            is_simulated=True,
            operating_state=state.profile,
        )
        evaluate_and_create_alerts(db, reading, pred, sensor_limits=sensor_limits)
        st.session_state["sim_last_prediction"] = pred
    else:
        db.save_sensor_reading(
            machine_id=reading.machine_id,
            air_temp_k=reading.air_temp_k,
            process_temp_k=reading.process_temp_k,
            rotational_speed_rpm=reading.rotational_speed_rpm,
            torque_nm=reading.torque_nm,
            tool_wear_min=reading.tool_wear_min,
            product_type=reading.product_type,
            vibration_mm_s=reading.vibration_mm_s,
            pressure_bar=reading.pressure_bar,
            voltage_v=reading.voltage_v,
            is_simulated=True,
            operating_state=state.profile,
        )

    history: List[dict] = st.session_state.setdefault("sim_history", [])
    history.append(record)
    if len(history) > 60:
        st.session_state["sim_history"] = history[-60:]


def render(db: DatabaseManager, model_manager: ModelManager) -> None:
    render_page_banner(
        "Live Sensor Monitoring",
        "Continuous simulated industrial telemetry stream with real-time failure risk and anomaly tracking.",
    )

    st.markdown(
        '<div class="ipm-notice">'
        "<strong>Simulated Telemetry Notice:</strong> All readings generated on this page are "
        "<strong>reproducible simulated demonstration data</strong>. Vibration, pressure, and voltage are "
        "simulated demonstration channels not present in the original UCI AI4I 2020 dataset."
        "</div>",
        unsafe_allow_html=True,
    )

    machines_df = db.list_machines()
    if machines_df.empty:
        st.warning(
            "No machines are registered in the database. Please register at least one machine in "
            "**Machine Management** before starting live simulation."
        )
        return

    bundle = model_manager.load_active_model()
    engine = PredictionEngine(bundle) if bundle is not None else None
    if engine is None:
        st.warning(
            "No trained model is currently loaded. Sensor simulation will still stream and store readings, "
            "but failure probabilities require training a model in **Model Performance**."
        )

    # Control configuration
    machine_ids = machines_df["machine_id"].tolist()
    c_cfg1, c_cfg2, c_cfg3 = st.columns([2, 2, 1])
    with c_cfg1:
        selected_machine = st.selectbox("Select Machine", machine_ids)
    with c_cfg2:
        selected_profile = st.selectbox("Operating Condition Profile", SIMULATION_PROFILES)
    with c_cfg3:
        seed_val = st.number_input(
            "Simulation Seed", min_value=1, max_value=99999, value=DEFAULT_SIMULATION_SEED, step=1
        )

    machine_row = machines_df.loc[machines_df["machine_id"] == selected_machine].iloc[0]
    product_type = str(machine_row["product_type"])

    # Initialize or sync simulator state
    if "sim_engine" not in st.session_state or st.session_state.get("sim_seed") != int(seed_val):
        st.session_state["sim_engine"] = SensorSimulator(seed=int(seed_val))
        st.session_state["sim_seed"] = int(seed_val)

    if (
        "sim_state" not in st.session_state
        or st.session_state["sim_state"].machine_id != selected_machine
    ):
        st.session_state["sim_state"] = st.session_state["sim_engine"].create_initial_state(
            machine_id=selected_machine,
            product_type=product_type,
            profile=selected_profile,
            seed=int(seed_val),
        )
        st.session_state["sim_history"] = []
        st.session_state["sim_running"] = False
        st.session_state["sim_last_prediction"] = None

    st.session_state["sim_state"].profile = selected_profile
    st.session_state["sim_state"].product_type = product_type

    # Simulation buttons
    b1, b2, b3, b4, b5 = st.columns(5)
    with b1:
        if st.button("Start Simulation", type="primary", use_container_width=True):
            st.session_state["sim_running"] = True
    with b2:
        if st.button("Pause Simulation", use_container_width=True):
            st.session_state["sim_running"] = False
    with b3:
        if st.button("Stop Simulation", use_container_width=True):
            st.session_state["sim_running"] = False
    with b4:
        if st.button("Reset Simulation", use_container_width=True):
            st.session_state["sim_running"] = False
            st.session_state["sim_engine"].reset_rng(int(seed_val))
            st.session_state["sim_state"] = st.session_state["sim_engine"].create_initial_state(
                machine_id=selected_machine,
                product_type=product_type,
                profile=selected_profile,
                seed=int(seed_val),
            )
            st.session_state["sim_history"] = []
            st.session_state["sim_last_prediction"] = None
    with b5:
        step_once = st.button("Single Step (+1)", use_container_width=True)

    if step_once or st.session_state.get("sim_running", False):
        _run_simulation_tick(db, engine)

    history = st.session_state.get("sim_history", [])
    status_text = "RUNNING" if st.session_state.get("sim_running") else "PAUSED / STOPPED"
    st.caption(
        f"Simulation Status: **{status_text}** | Machine: **{selected_machine}** | "
        f"Profile: **{selected_profile}** | Ticks Recorded: **{len(history)}**"
    )

    if not history:
        st.info("Press **Start Simulation** or **Single Step (+1)** to begin generating live simulated telemetry.")
        return

    latest = history[-1]
    last_pred = st.session_state.get("sim_last_prediction")

    # Live Risk & Anomaly KPI row
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        prob_str = f"{latest['failure_probability']:.1f}%" if latest["failure_probability"] is not None else "N/A"
        render_kpi_card(
            "Predicted Failure Risk",
            prob_str,
            f"Risk Level: {latest['risk_category']}",
            risk_color(latest["risk_category"]),
        )
    with k2:
        anom_color = "#EF4444" if latest["anomaly_status"] == "Anomalous" else "#10B981"
        render_kpi_card(
            "Anomaly Status (Isolation Forest)",
            latest["anomaly_status"],
            f"Anomaly Score: {latest['anomaly_score']:.3f}",
            anom_color,
        )
    with k3:
        render_kpi_card(
            "Process / Air Temp",
            f"{latest['process_temp_c']:.1f}°C / {latest['air_temp_c']:.1f}°C",
            "Core thermal channels",
            "#2563EB",
        )
    with k4:
        render_kpi_card(
            "RPM / Torque / Wear",
            f"{latest['rotational_speed_rpm']:.0f} / {latest['torque_nm']:.1f} Nm",
            f"Tool wear: {latest['tool_wear_min']:.1f} min",
            "#0284C7",
        )

    # Simulated demonstration channels row
    s1, s2, s3 = st.columns(3)
    with s1:
        render_kpi_card("Vibration (Simulated)", f"{latest['vibration_mm_s']:.2f} mm/s", "Demonstration channel", "#64748B")
    with s2:
        render_kpi_card("Pressure (Simulated)", f"{latest['pressure_bar']:.2f} bar", "Demonstration channel", "#64748B")
    with s3:
        render_kpi_card("Voltage (Simulated)", f"{latest['voltage_v']:.1f} V", "Demonstration channel", "#64748B")

    if last_pred is not None:
        st.markdown(
            f"**Current Risk Classification:** {risk_badge_html(last_pred.risk_category)} &nbsp; | &nbsp; "
            f"**Recommended Action:** {last_pred.recommended_actions[0]}",
            unsafe_allow_html=True,
        )

    hist_df = pd.DataFrame(history)
    c_chart1, c_chart2 = st.columns(2)
    with c_chart1:
        st.plotly_chart(
            plot_sensor_trends(
                hist_df,
                ["air_temp_c", "process_temp_c"],
                "Simulated Temperature Stream (°C)",
            ),
            use_container_width=True,
        )
    with c_chart2:
        st.plotly_chart(
            plot_sensor_trends(
                hist_df,
                ["vibration_mm_s", "pressure_bar"],
                "Simulated Vibration (mm/s) & Pressure (bar)",
            ),
            use_container_width=True,
        )

    c_chart3, c_chart4 = st.columns(2)
    with c_chart3:
        st.plotly_chart(
            plot_sensor_trends(
                hist_df,
                ["rotational_speed_rpm"],
                "Simulated Rotational Speed (RPM)",
            ),
            use_container_width=True,
        )
    with c_chart4:
        if hist_df["failure_probability"].notna().any():
            st.plotly_chart(
                plot_sensor_trends(
                    hist_df,
                    ["failure_probability"],
                    "Live Predicted Failure Probability (%)",
                ),
                use_container_width=True,
            )

    if st.session_state.get("sim_running", False):
        time.sleep(1.2)
        st.rerun()
