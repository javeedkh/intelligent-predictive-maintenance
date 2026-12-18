"""Sensor Analytics page with interactive Plotly charts, filtering, and CSV export."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from backend.database import DatabaseManager
from frontend.styles import render_page_banner
from utils.helpers import kelvin_to_celsius
from utils.visualization import plot_correlation_heatmap, plot_sensor_trends


def render(db: DatabaseManager) -> None:
    render_page_banner(
        "Sensor Analytics",
        "Analyze historical sensor distributions, correlations, abnormality frequency, and machine comparisons.",
    )

    preds_df = db.get_predictions(limit=2000)
    machines_df = db.list_machines()

    if preds_df.empty:
        st.info(
            "No sensor prediction records exist in the database yet. "
            "Run predictions on **Failure Prediction** or **Live Sensor Monitoring** to populate analytics."
        )
        return

    df = preds_df.copy()
    df["air_temp_c"] = df["air_temp_k"].apply(kelvin_to_celsius)
    df["process_temp_c"] = df["process_temp_k"].apply(kelvin_to_celsius)
    df["recorded_at"] = df["predicted_at"]
    df["dt"] = pd.to_datetime(df["predicted_at"], errors="coerce")

    # Filters
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        machine_opts = ["All"] + (machines_df["machine_id"].tolist() if not machines_df.empty else [])
        sel_machine = st.selectbox("Machine", machine_opts)
    with f2:
        sel_risk = st.selectbox("Risk Category", ["All", "Low", "Moderate", "High", "Critical"])
    with f3:
        sensor_options = [
            "process_temp_c",
            "air_temp_c",
            "rotational_speed_rpm",
            "torque_nm",
            "tool_wear_min",
            "vibration_mm_s",
            "pressure_bar",
            "voltage_v",
        ]
        sel_sensor = st.selectbox("Focus Sensor", sensor_options)
    with f4:
        min_date = df["dt"].min().date()
        max_date = df["dt"].max().date()
        date_range = st.date_input("Date Range", value=(min_date, max_date))

    if sel_machine != "All":
        df = df[df["machine_id"] == sel_machine]
    if sel_risk != "All":
        df = df[df["risk_category"] == sel_risk]
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_d, end_d = date_range
        df = df[(df["dt"].dt.date >= start_d) & (df["dt"].dt.date <= end_d)]

    if df.empty:
        st.warning("No records match the selected analytics filters.")
        return

    # CSV Export
    csv_bytes = df.drop(columns=["dt"]).to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Export Filtered Sensor Analytics (CSV)",
        data=csv_bytes,
        file_name="sensor_analytics_export.csv",
        mime="text/csv",
    )

    # Row 1: Temperature distribution & Focus sensor trend
    c1, c2 = st.columns(2)
    with c1:
        fig_hist = px.histogram(
            df,
            x="process_temp_c",
            color="risk_category",
            nbins=25,
            title="Process Temperature Distribution (°C)",
            template="plotly_white",
        )
        st.plotly_chart(fig_hist, use_container_width=True)
    with c2:
        if df[sel_sensor].notna().any():
            title_suffix = " (Simulated Demonstration)" if sel_sensor in ("vibration_mm_s", "pressure_bar", "voltage_v") else ""
            st.plotly_chart(
                plot_sensor_trends(df, [sel_sensor], f"Trend: {sel_sensor}{title_suffix}"),
                use_container_width=True,
            )
        else:
            st.info(f"No recorded values for `{sel_sensor}` in the filtered selection.")

    # Row 2: RPM/Torque trends & Vibration/Pressure trends
    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(
            plot_sensor_trends(df, ["rotational_speed_rpm"], "Rotational Speed (RPM) Trend"),
            use_container_width=True,
        )
    with c4:
        st.plotly_chart(
            plot_sensor_trends(df, ["torque_nm"], "Torque Load (Nm) Trend"),
            use_container_width=True,
        )

    c5, c6 = st.columns(2)
    with c5:
        if df["vibration_mm_s"].notna().any():
            st.plotly_chart(
                plot_sensor_trends(df, ["vibration_mm_s"], "Vibration Trend (mm/s — Simulated)"),
                use_container_width=True,
            )
        else:
            st.info("No simulated vibration readings in filtered records.")
    with c6:
        if df["pressure_bar"].notna().any():
            st.plotly_chart(
                plot_sensor_trends(df, ["pressure_bar"], "Pressure Trend (bar — Simulated)"),
                use_container_width=True,
            )
        else:
            st.info("No simulated pressure readings in filtered records.")

    # Row 3: Correlation Heatmap & Abnormality Frequency
    c7, c8 = st.columns(2)
    with c7:
        corr_cols = [
            "air_temp_c",
            "process_temp_c",
            "rotational_speed_rpm",
            "torque_nm",
            "tool_wear_min",
            "failure_probability",
        ]
        if df["vibration_mm_s"].notna().sum() >= 2:
            corr_cols.append("vibration_mm_s")
        if df["pressure_bar"].notna().sum() >= 2:
            corr_cols.append("pressure_bar")
        st.plotly_chart(plot_correlation_heatmap(df, corr_cols), use_container_width=True)
    with c8:
        anom_counts = (
            df.groupby(["machine_id", "anomaly_status"])
            .size()
            .reset_index(name="Count")
        )
        fig_anom = px.bar(
            anom_counts,
            x="machine_id",
            y="Count",
            color="anomaly_status",
            barmode="stack",
            color_discrete_map={"Normal": "#10B981", "Anomalous": "#EF4444"},
            title="Sensor Abnormality Frequency by Machine",
            template="plotly_white",
        )
        st.plotly_chart(fig_anom, use_container_width=True)

    # Machine-level comparison table
    st.markdown('<div class="ipm-section-title">Machine-Level Sensor Comparison</div>', unsafe_allow_html=True)
    summary = (
        df.groupby("machine_id", as_index=False)
        .agg(
            readings=("prediction_id", "count"),
            avg_proc_temp_c=("process_temp_c", "mean"),
            avg_rpm=("rotational_speed_rpm", "mean"),
            avg_torque_nm=("torque_nm", "mean"),
            max_tool_wear_min=("tool_wear_min", "max"),
            avg_failure_prob=("failure_probability", "mean"),
        )
        .round(3)
    )
    st.dataframe(summary, use_container_width=True, hide_index=True)
