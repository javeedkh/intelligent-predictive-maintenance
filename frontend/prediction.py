"""Dedicated Machine Failure Prediction Engine page with SHAP explainability."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from backend.alert_engine import evaluate_and_create_alerts
from backend.database import DatabaseManager
from backend.prediction_engine import PredictionEngine
from frontend.styles import render_kpi_card, render_page_banner
from models.model_manager import ModelManager
from models.schemas import SensorInput
from utils.helpers import celsius_to_kelvin, kelvin_to_celsius, risk_badge_html, risk_color


def render(db: DatabaseManager, model_manager: ModelManager) -> None:
    render_page_banner(
        "Failure Prediction Engine",
        "Run calibrated ML failure inference, Isolation Forest anomaly detection, and feature explanations.",
    )

    bundle = model_manager.load_active_model()
    if bundle is None:
        st.error(
            "No trained ML model artifact found. Please load the dataset and train the model "
            "on the **Model Performance** or **Dataset Management** page."
        )
        return

    machines_df = db.list_machines()
    if machines_df.empty:
        st.warning(
            "Please register at least one machine in **Machine Management** before running predictions."
        )
        return

    engine = PredictionEngine(bundle)
    risk_thresholds = db.get_risk_thresholds()
    sensor_limits = db.get_sensor_limits()

    col_top1, col_top2 = st.columns([2, 1])
    with col_top1:
        selected_machine = st.selectbox("Select Target Machine", machines_df["machine_id"].tolist())
    with col_top2:
        temp_unit = st.radio("Temperature Input Unit", ["Celsius (°C)", "Kelvin (K)"], horizontal=True)

    machine_row = machines_df.loc[machines_df["machine_id"] == selected_machine].iloc[0]
    default_type = str(machine_row["product_type"])
    type_options = ["L", "M", "H"]
    default_idx = type_options.index(default_type) if default_type in type_options else 1

    with st.form("prediction_form"):
        st.markdown("#### Core AI4I 2020 Machine Sensor Readings")
        c1, c2, c3 = st.columns(3)
        with c1:
            product_type = st.selectbox("Product Quality Type", type_options, index=default_idx)
            if temp_unit == "Celsius (°C)":
                air_temp_in = st.number_input("Air Temperature (°C)", min_value=-20.0, max_value=145.0, value=27.0, step=0.5)
                proc_temp_in = st.number_input("Process Temperature (°C)", min_value=-10.0, max_value=220.0, value=37.5, step=0.5)
            else:
                air_temp_in = st.number_input("Air Temperature (K)", min_value=250.0, max_value=420.0, value=300.15, step=0.5)
                proc_temp_in = st.number_input("Process Temperature (K)", min_value=260.0, max_value=500.0, value=310.65, step=0.5)

        with c2:
            rpm = st.number_input("Rotational Speed (RPM)", min_value=1.0, max_value=10000.0, value=1500.0, step=10.0)
            torque = st.number_input("Torque (Nm)", min_value=0.0, max_value=500.0, value=40.0, step=1.0)
        with c3:
            tool_wear = st.number_input("Tool Wear (minutes)", min_value=0.0, max_value=1000.0, value=80.0, step=5.0)

        with st.expander("Optional Simulated Demonstration Sensors (Vibration, Pressure, Voltage)"):
            st.caption(
                "Note: These channels are NOT part of the UCI AI4I 2020 supervised model; "
                "they are used only for rule-based limit checks and anomaly monitoring."
            )
            s1, s2, s3 = st.columns(3)
            with s1:
                include_sim = st.checkbox("Include Simulated Channels", value=False)
                vibration = st.number_input("Simulated Vibration (mm/s)", min_value=0.0, max_value=100.0, value=2.5, step=0.1)
            with s2:
                pressure = st.number_input("Simulated Pressure (bar)", min_value=0.0, max_value=100.0, value=6.5, step=0.1)
            with s3:
                voltage = st.number_input("Simulated Voltage (V)", min_value=0.0, max_value=1000.0, value=230.0, step=1.0)

        submitted = st.form_submit_button("Run Failure Prediction", type="primary")

    if submitted:
        air_k = celsius_to_kelvin(air_temp_in) if temp_unit == "Celsius (°C)" else float(air_temp_in)
        proc_k = celsius_to_kelvin(proc_temp_in) if temp_unit == "Celsius (°C)" else float(proc_temp_in)

        sensor_input = SensorInput(
            machine_id=selected_machine,
            product_type=product_type,
            air_temp_k=air_k,
            process_temp_k=proc_k,
            rotational_speed_rpm=float(rpm),
            torque_nm=float(torque),
            tool_wear_min=float(tool_wear),
            vibration_mm_s=float(vibration) if include_sim else None,
            pressure_bar=float(pressure) if include_sim else None,
            voltage_v=float(voltage) if include_sim else None,
            is_simulated=bool(include_sim),
            operating_state="Manual Prediction Entry",
        )

        try:
            result = engine.predict(
                sensor_input=sensor_input,
                risk_thresholds=risk_thresholds,
                sensor_limits=sensor_limits,
            )
        except ValueError as exc:
            st.error(f"Input validation failed: {exc}")
            return

        # Persist atomically to SQLite
        anom_status = result.anomaly_result.status if result.anomaly_result else "Normal"
        anom_score = result.anomaly_result.anomaly_score if result.anomaly_result else 0.0
        db.save_prediction_and_update_machine(
            machine_id=result.machine_id,
            air_temp_k=sensor_input.air_temp_k,
            process_temp_k=sensor_input.process_temp_k,
            rotational_speed_rpm=sensor_input.rotational_speed_rpm,
            torque_nm=sensor_input.torque_nm,
            tool_wear_min=sensor_input.tool_wear_min,
            product_type=sensor_input.product_type,
            predicted_failure_class=result.predicted_failure_class,
            failure_probability=result.failure_probability,
            risk_category=result.risk_category,
            anomaly_status=anom_status,
            anomaly_score=anom_score,
            contributing_features=result.contributing_features,
            recommended_actions=result.recommended_actions,
            model_version=result.model_version,
            vibration_mm_s=sensor_input.vibration_mm_s,
            pressure_bar=sensor_input.pressure_bar,
            voltage_v=sensor_input.voltage_v,
            is_simulated=sensor_input.is_simulated,
            operating_state=sensor_input.operating_state,
            timestamp=result.timestamp,
        )
        new_alerts = evaluate_and_create_alerts(db, sensor_input, result, sensor_limits=sensor_limits)

        st.success(
            f"Prediction persisted for **{selected_machine}** at {result.timestamp} "
            f"(Model: {result.model_name} {result.model_version})."
        )
        if new_alerts:
            st.warning(f"{len(new_alerts)} maintenance alert(s) automatically created in Maintenance Alerts.")

        # Summary Output Display
        st.markdown('<div class="ipm-section-title">Prediction Output</div>', unsafe_allow_html=True)
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            pred_label = "Failure Likely (1)" if result.predicted_failure_class == 1 else "No Failure (0)"
            render_kpi_card("Predicted Class", pred_label, f"Machine: {result.machine_id}", risk_color(result.risk_category))
        with k2:
            render_kpi_card(
                "Failure Probability",
                f"{result.failure_probability * 100:.2f}%",
                "Calibrated model probability",
                risk_color(result.risk_category),
            )
        with k3:
            render_kpi_card(
                "Risk Classification",
                result.risk_category,
                "Configurable display threshold",
                risk_color(result.risk_category),
            )
        with k4:
            anom_color = "#EF4444" if anom_status == "Anomalous" else "#10B981"
            render_kpi_card(
                "Anomaly Status",
                anom_status,
                f"Isolation Forest score: {anom_score:.4f}",
                anom_color,
            )

        st.markdown(
            f'<div class="ipm-notice">{result.disclaimer}</div>',
            unsafe_allow_html=True,
        )

        # Two-column details: Explainability + Anomaly & Recommendations
        col_exp, col_rec = st.columns(2)
        with col_exp:
            st.markdown("#### Model Feature Contributions")
            st.caption(
                "Shows how input features influenced this model's probability output. "
                "Feature contributions explain model behavior, not proof of physical causation."
            )
            contrib_df = pd.DataFrame(result.contributing_features)
            if not contrib_df.empty:
                fig = px.bar(
                    contrib_df.sort_values("contribution"),
                    x="contribution",
                    y="feature",
                    orientation="h",
                    color="direction",
                    color_discrete_map={
                        "Increases predicted risk": "#EF4444",
                        "Decreases predicted risk": "#10B981",
                    },
                    title=f"Top Contributing Features ({contrib_df['method'].iloc[0]})",
                )
                fig.update_layout(height=320, template="plotly_white", margin=dict(l=16, r=16, t=40, b=16))
                st.plotly_chart(fig, use_container_width=True)
                for item in result.contributing_features:
                    sign_word = "increased" if item["contribution"] >= 0 else "reduced"
                    st.write(
                        f"- **{item['feature']}** (value `{item['value']}`) {sign_word} "
                        f"the model's predicted risk (`{item['contribution']:+.4f}`)."
                    )

        with col_rec:
            st.markdown("#### Anomaly Detection & Recommended Actions")
            if result.anomaly_result is not None:
                st.info(
                    f"**Isolation Forest Status: {result.anomaly_result.status}** "
                    f"(Score: `{result.anomaly_result.anomaly_score:.4f}`)\n\n"
                    f"{result.anomaly_result.explanation}"
                )
            st.markdown("**Suggested Maintenance Inspection Actions** *(not confirmed diagnoses)*:")
            for action in result.recommended_actions:
                st.write(f"- {action}")

            st.caption(
                f"Submitted Conditions: Air Temp {kelvin_to_celsius(sensor_input.air_temp_k):.1f}°C "
                f"({sensor_input.air_temp_k:.1f} K), Process Temp {kelvin_to_celsius(sensor_input.process_temp_k):.1f}°C "
                f"({sensor_input.process_temp_k:.1f} K), RPM {sensor_input.rotational_speed_rpm:.0f}, "
                f"Torque {sensor_input.torque_nm:.1f} Nm, Tool Wear {sensor_input.tool_wear_min:.0f} min"
            )
