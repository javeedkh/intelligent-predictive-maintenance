"""Overview Dashboard page powered strictly by persisted SQLite records."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from backend.database import DatabaseManager
from frontend.styles import render_kpi_card, render_page_banner
from models.model_manager import ModelManager
from utils.helpers import kelvin_to_celsius, risk_badge_html
from utils.visualization import (
    plot_machine_health_distribution,
    plot_machine_risk_comparison,
    plot_maintenance_activity,
    plot_prediction_distribution,
    plot_sensor_trends,
)


def render(db: DatabaseManager, model_manager: ModelManager) -> None:
    render_page_banner(
        "Overview Dashboard",
        "Real-time industrial asset health, model predictions, anomalies, and maintenance status.",
    )

    machines_df = db.list_machines()
    preds_df = db.get_predictions(limit=1000)
    readings_df = db.get_sensor_readings(limit=1000)
    alerts_df = db.get_alerts(limit=500)
    maint_df = db.get_maintenance_records(limit=500)
    active_model = model_manager.load_active_model()

    if active_model is None:
        st.markdown(
            '<div class="ipm-warning-box">'
            "<strong>Model Status:</strong> No trained ML model artifact is currently loaded. "
            "Open <strong>Dataset Management</strong> or <strong>Model Performance</strong> to load the "
            "UCI AI4I 2020 dataset and train the predictive pipeline."
            "</div>",
            unsafe_allow_html=True,
        )

    # Professional Empty State when no machines exist
    if machines_df.empty:
        st.markdown(
            """
            <div class="ipm-card" style="text-align:center; padding: 2.5rem 1.5rem;">
                <h3 style="color:#0F172A; margin-bottom:0.5rem;">No Industrial Machines Registered Yet</h3>
                <p style="color:#475569; max-width:620px; margin:0 auto 1rem auto;">
                    This dashboard displays only real database records and actual model predictions.
                    No simulated or fabricated operational statistics are shown.
                </p>
                <p style="color:#1E3A8A; font-weight:500;">
                    Get started: Open <strong>Machine Management</strong> in the sidebar to register your first machine,
                    then run predictions on <strong>Failure Prediction</strong> or stream telemetry in <strong>Live Sensor Monitoring</strong>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    machine_names = machines_df.set_index("machine_id")["machine_name"].to_dict()
    machine_options = ["All Machines", *machine_names]
    selected_machine_id = st.selectbox(
        "Filter by Machine",
        machine_options,
        format_func=lambda machine_id: (
            machine_id
            if machine_id == "All Machines"
            else f"{machine_id} - {machine_names[machine_id]}"
        ),
    )
    if selected_machine_id != "All Machines":
        machines_df = machines_df[machines_df["machine_id"] == selected_machine_id]
        preds_df = preds_df[preds_df["machine_id"] == selected_machine_id]
        readings_df = readings_df[readings_df["machine_id"] == selected_machine_id]
        alerts_df = alerts_df[alerts_df["machine_id"] == selected_machine_id]
        maint_df = maint_df[maint_df["machine_id"] == selected_machine_id]

    total_machines = len(machines_df)
    healthy_machines = int((machines_df["current_risk_level"] == "Low").sum())
    attention_machines = int((machines_df["current_risk_level"] == "Moderate").sum())
    high_risk_machines = int((machines_df["current_risk_level"] == "High").sum())
    critical_risk_machines = int((machines_df["current_risk_level"] == "Critical").sum())

    total_predictions = len(preds_df)
    active_alerts = (
        int(alerts_df["status"].isin(["Open", "Acknowledged"]).sum())
        if not alerts_df.empty
        else 0
    )
    anomalies_detected = (
        int((preds_df["anomaly_status"] == "Anomalous").sum())
        if not preds_df.empty
        else 0
    )

    # KPI Row 1
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Machines in View", str(total_machines), "Registered industrial assets", "#2563EB")
    with c2:
        render_kpi_card("Healthy (Low Risk)", str(healthy_machines), "Machines in Low risk state", "#10B981")
    with c3:
        render_kpi_card("Require Attention", str(attention_machines), "Moderate risk level", "#F59E0B")
    with c4:
        render_kpi_card(
            "High / Critical Risk",
            f"{high_risk_machines} / {critical_risk_machines}",
            "Immediate review recommended",
            "#EF4444",
        )

    # KPI Row 2
    c5, c6, c7, c8 = st.columns(4)
    with c5:
        render_kpi_card("Total Predictions", str(total_predictions), "Persisted model evaluations", "#0284C7")
    with c6:
        render_kpi_card("Active Alerts", str(active_alerts), "Open or Acknowledged alerts", "#F97316")
    with c7:
        render_kpi_card("Anomalies Detected", str(anomalies_detected), "Isolation Forest outliers", "#8B5CF6")
    with c8:
        model_label = (
            f"{active_model['model_name']}" if active_model else "Not Trained"
        )
        model_sub = (
            f"Version {active_model['model_version']}" if active_model else "Train in Model Performance"
        )
        render_kpi_card("Active ML Model", model_label, model_sub, "#0B162C")

    # Charts Row 1
    st.markdown('<div class="ipm-section-title">Fleet Health & Risk Overview</div>', unsafe_allow_html=True)
    col_left, col_right = st.columns(2)
    with col_left:
        st.plotly_chart(
            plot_machine_health_distribution(machines_df),
            use_container_width=True,
        )
    with col_right:
        if not preds_df.empty:
            st.plotly_chart(
                plot_prediction_distribution(preds_df),
                use_container_width=True,
            )
        else:
            st.info("No failure predictions recorded yet. Run an evaluation on the Failure Prediction page.")

    # Charts Row 2
    if not preds_df.empty:
        col_a, col_b = st.columns(2)
        with col_a:
            st.plotly_chart(
                plot_machine_risk_comparison(preds_df),
                use_container_width=True,
            )
        with col_b:
            if not maint_df.empty:
                st.plotly_chart(
                    plot_maintenance_activity(maint_df),
                    use_container_width=True,
                )
            else:
                st.info("No maintenance activity logged yet. Log service history under Machine Management.")

    # Sensor Trends Row
    if not readings_df.empty:
        st.markdown('<div class="ipm-section-title">Recent Sensor Telemetry Trends</div>', unsafe_allow_html=True)
        readings_plot = readings_df.head(120).copy()
        readings_plot["Air Temp (°C)"] = readings_plot["air_temp_k"].apply(kelvin_to_celsius)
        readings_plot["Process Temp (°C)"] = readings_plot["process_temp_k"].apply(kelvin_to_celsius)

        t1, t2 = st.columns(2)
        with t1:
            st.plotly_chart(
                plot_sensor_trends(
                    readings_plot,
                    ["Air Temp (°C)", "Process Temp (°C)"],
                    "Temperature Trends (°C)",
                ),
                use_container_width=True,
            )
        with t2:
            if readings_plot["vibration_mm_s"].notna().any():
                st.plotly_chart(
                    plot_sensor_trends(
                        readings_plot,
                        ["vibration_mm_s"],
                        "Simulated Vibration Trend (mm/s — Demonstration Data)",
                    ),
                    use_container_width=True,
                )
            else:
                st.plotly_chart(
                    plot_sensor_trends(
                        readings_plot,
                        ["torque_nm"],
                        "Torque Load Trend (Nm)",
                    ),
                    use_container_width=True,
                )

        st.plotly_chart(
            plot_sensor_trends(
                readings_plot,
                ["rotational_speed_rpm", "tool_wear_min"],
                "Rotational Speed (RPM) & Tool Wear (min) Trends",
            ),
            use_container_width=True,
        )

    # Machine Status Cards & Recent Alerts
    st.markdown('<div class="ipm-section-title">Registered Machine Status</div>', unsafe_allow_html=True)
    cols = st.columns(min(3, len(machines_df)))
    for idx, (_, row) in enumerate(machines_df.iterrows()):
        with cols[idx % len(cols)]:
            badge = risk_badge_html(str(row["current_risk_level"]))
            st.markdown(
                f"""
                <div class="ipm-card">
                    <div style="display:flex;justify-content:space-between;align-items:center;">
                        <strong style="font-size:1rem;color:#0F172A;">{row['machine_id']}</strong>
                        {badge}
                    </div>
                    <div style="color:#334155;font-weight:600;margin-top:0.25rem;">{row['machine_name']}</div>
                    <div style="color:#64748B;font-size:0.82rem;">{row['machine_type']} · {row['department']}</div>
                    <div style="color:#475569;font-size:0.82rem;margin-top:0.4rem;">
                        Status: <strong>{row['operating_status']}</strong> | Type: <strong>{row['product_type']}</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown('<div class="ipm-section-title">Recent Maintenance Alerts</div>', unsafe_allow_html=True)
    if alerts_df.empty:
        st.success("No active or historical alerts triggered.")
    else:
        show_cols = [
            "alert_id",
            "machine_id",
            "alert_type",
            "severity",
            "status",
            "triggering_sensor_info",
            "created_at",
        ]
        st.dataframe(alerts_df[show_cols].head(10), use_container_width=True, hide_index=True)
