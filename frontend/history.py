"""Historical Records page: searchable prediction logs, comparisons, export, and maintenance history."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from backend.database import DatabaseManager
from frontend.styles import render_page_banner
from utils.helpers import kelvin_to_celsius


def render(db: DatabaseManager) -> None:
    render_page_banner(
        "Historical Records",
        "Search, compare, and export persisted failure predictions and maintenance logs.",
    )

    tab_preds, tab_maint = st.tabs(["Prediction History", "Maintenance History"])

    machines_df = db.list_machines()
    machine_opts = ["All"] + (machines_df["machine_id"].tolist() if not machines_df.empty else [])

    with tab_preds:
        preds_df = db.get_predictions(limit=2000)
        if preds_df.empty:
            st.info("No prediction history recorded yet.")
        else:
            preds_df = preds_df.copy()
            preds_df["air_temp_c"] = preds_df["air_temp_k"].apply(kelvin_to_celsius).round(2)
            preds_df["process_temp_c"] = preds_df["process_temp_k"].apply(kelvin_to_celsius).round(2)
            preds_df["dt"] = pd.to_datetime(preds_df["predicted_at"], errors="coerce")

            f1, f2, f3, f4 = st.columns(4)
            with f1:
                search_q = st.text_input("Search (Machine ID, Risk, Model)", value="")
            with f2:
                sel_machine = st.selectbox("Filter Machine", machine_opts)
            with f3:
                sel_risk = st.selectbox("Risk Category", ["All", "Low", "Moderate", "High", "Critical"])
            with f4:
                d_min = preds_df["dt"].min().date()
                d_max = preds_df["dt"].max().date()
                d_range = st.date_input("Date Filter", value=(d_min, d_max), key="hist_date")

            filtered = preds_df.copy()
            if sel_machine != "All":
                filtered = filtered[filtered["machine_id"] == sel_machine]
            if sel_risk != "All":
                filtered = filtered[filtered["risk_category"] == sel_risk]
            if isinstance(d_range, tuple) and len(d_range) == 2:
                filtered = filtered[
                    (filtered["dt"].dt.date >= d_range[0]) & (filtered["dt"].dt.date <= d_range[1])
                ]
            if search_q.strip():
                q = search_q.strip().lower()
                mask = (
                    filtered["machine_id"].str.lower().str.contains(q, na=False)
                    | filtered["risk_category"].str.lower().str.contains(q, na=False)
                    | filtered["model_version"].str.lower().str.contains(q, na=False)
                    | filtered["anomaly_status"].str.lower().str.contains(q, na=False)
                )
                filtered = filtered[mask]

            display_cols = [
                "prediction_id",
                "machine_id",
                "predicted_at",
                "air_temp_c",
                "process_temp_c",
                "rotational_speed_rpm",
                "torque_nm",
                "tool_wear_min",
                "predicted_failure_class",
                "failure_probability",
                "risk_category",
                "anomaly_status",
                "model_version",
                "is_simulated",
            ]
            st.dataframe(filtered[display_cols], use_container_width=True, hide_index=True)

            csv_bytes = filtered[display_cols].to_csv(index=False).encode("utf-8")
            st.download_button(
                "Export Prediction History (CSV)",
                data=csv_bytes,
                file_name="prediction_history_export.csv",
                mime="text/csv",
            )

            # Side-by-side historical comparison
            if len(filtered) >= 2:
                st.markdown('<div class="ipm-section-title">Compare Historical Readings</div>', unsafe_allow_html=True)
                ids = filtered["prediction_id"].tolist()
                c1, c2 = st.columns(2)
                id_a = c1.selectbox("Record A (Prediction ID)", ids, index=0)
                id_b = c2.selectbox("Record B (Prediction ID)", ids, index=min(1, len(ids) - 1))
                rec_a = filtered.loc[filtered["prediction_id"] == id_a, display_cols].iloc[0]
                rec_b = filtered.loc[filtered["prediction_id"] == id_b, display_cols].iloc[0]
                comp_df = pd.DataFrame({"Record A": rec_a, "Record B": rec_b})
                st.dataframe(comp_df, use_container_width=True)

    with tab_maint:
        maint_df = db.get_maintenance_records(limit=1000)
        if maint_df.empty:
            st.info("No maintenance records logged yet.")
        else:
            sel_m = st.selectbox("Filter Maintenance by Machine", machine_opts, key="maint_hist_m")
            view_m = maint_df if sel_m == "All" else maint_df[maint_df["machine_id"] == sel_m]
            st.dataframe(view_m, use_container_width=True, hide_index=True)
            st.download_button(
                "Export Maintenance History (CSV)",
                data=view_m.to_csv(index=False).encode("utf-8"),
                file_name="maintenance_history_export.csv",
                mime="text/csv",
            )
