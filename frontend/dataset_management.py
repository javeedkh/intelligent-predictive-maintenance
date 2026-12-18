"""Dataset Management page: official UCI AI4I 2020 download, CSV upload, validation, cleaning, and EDA."""

from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import streamlit as st

from backend.data_cleaning import clean_dataset
from backend.data_loader import load_csv_dataset, load_or_download_dataset
from backend.database import DatabaseManager
from backend.feature_engineering import engineer_features, get_feature_documentation
from config.settings import (
    PROCESSED_DATASET_PATH,
    RAW_DATASET_PATH,
    UCI_DATASET_PAGE_URL,
)
from frontend.styles import render_kpi_card, render_page_banner
from utils.visualization import plot_correlation_heatmap


def render(db: DatabaseManager) -> None:
    render_page_banner(
        "Dataset Management & EDA",
        "Acquire, validate, clean, and explore the official UCI AI4I 2020 Predictive Maintenance Dataset.",
    )

    st.markdown(
        '<div class="ipm-notice">'
        f'<strong>Official Dataset Source:</strong> UCI Machine Learning Repository — '
        f'<a href="{UCI_DATASET_PAGE_URL}" target="_blank">AI4I 2020 Predictive Maintenance Dataset</a> '
        "(~10,000 records). <strong>Important:</strong> The original dataset contains air temperature, process temperature, "
        "rotational speed, torque, tool wear, and product type. It does <strong>not</strong> contain vibration, pressure, or voltage sensors."
        "</div>",
        unsafe_allow_html=True,
    )

    col_dl, col_up = st.columns(2)
    with col_dl:
        st.markdown("#### Option 1: Automatic Official Download / Local Load")
        if st.button("Download / Load Official UCI AI4I 2020 Dataset", type="primary"):
            with st.spinner("Attempting to load/download official UCI AI4I 2020 dataset..."):
                df, report = load_or_download_dataset(force_download=not RAW_DATASET_PATH.exists())
                if df is None:
                    st.error("Dataset load/download failed: " + " ".join(report.get("errors", [])))
                else:
                    cleaned, summary = clean_dataset(df)
                    cleaned.to_csv(PROCESSED_DATASET_PATH, index=False)
                    db.register_dataset_info(
                        dataset_name="UCI AI4I 2020 Predictive Maintenance Dataset",
                        source_type="Official UCI / Local Cache",
                        file_path=str(RAW_DATASET_PATH),
                        total_rows=summary["initial_rows"],
                        cleaned_rows=summary["final_rows"],
                        failure_count=summary["failure_count"],
                        failure_rate=summary["failure_rate"],
                        columns=list(cleaned.columns),
                        summary=summary,
                    )
                    st.session_state["loaded_dataset_report"] = report
                    st.session_state["loaded_dataset_summary"] = summary
                    st.success(
                        f"Loaded and cleaned {summary['final_rows']} records "
                        f"({summary['failure_count']} failures, {summary['failure_rate'] * 100:.2f}% failure rate)."
                    )

    with col_up:
        st.markdown("#### Option 2: Manual CSV Upload (Fallback / Custom Dataset)")
        uploaded = st.file_uploader("Upload AI4I 2020 CSV", type=["csv"])
        if uploaded is not None:
            df_up, report_up = load_csv_dataset(uploaded)
            if df_up is None:
                st.error("Invalid CSV uploaded:")
                for err in report_up.get("errors", []):
                    st.write(f"- {err}")
            else:
                for warn in report_up.get("warnings", []):
                    st.warning(warn)
                df_up.to_csv(RAW_DATASET_PATH, index=False)
                cleaned, summary = clean_dataset(df_up)
                cleaned.to_csv(PROCESSED_DATASET_PATH, index=False)
                db.register_dataset_info(
                    dataset_name=uploaded.name,
                    source_type="Manual CSV Upload",
                    file_path=str(RAW_DATASET_PATH),
                    total_rows=summary["initial_rows"],
                    cleaned_rows=summary["final_rows"],
                    failure_count=summary["failure_count"],
                    failure_rate=summary["failure_rate"],
                    columns=list(cleaned.columns),
                    summary=summary,
                )
                st.session_state["loaded_dataset_report"] = report_up
                st.session_state["loaded_dataset_summary"] = summary
                st.success(f"Validated, cleaned, and saved `{uploaded.name}` ({summary['final_rows']} rows).")

    # Display active dataset status & EDA
    latest_info = db.get_latest_dataset_info()
    if not PROCESSED_DATASET_PATH.exists() and latest_info is None:
        st.info("No processed dataset loaded yet. Use either option above to load and inspect the dataset.")
        return

    if PROCESSED_DATASET_PATH.exists():
        cleaned_df = pd.read_csv(PROCESSED_DATASET_PATH)
    elif RAW_DATASET_PATH.exists():
        raw_df, _ = load_csv_dataset(RAW_DATASET_PATH)
        if raw_df is None:
            return
        cleaned_df, _ = clean_dataset(raw_df)
    else:
        return

    summary = (
        json.loads(latest_info["summary_json"])
        if latest_info and latest_info.get("summary_json")
        else clean_dataset(cleaned_df)[1]
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Cleaned Records", f"{len(cleaned_df):,}", f"Initial rows: {summary['initial_rows']:,}", "#2563EB")
    with k2:
        render_kpi_card(
            "Failure Cases",
            f"{summary['failure_count']:,}",
            f"Failure rate: {summary['failure_rate'] * 100:.2f}%",
            "#EF4444",
        )
    with k3:
        removed_total = (
            summary["exact_duplicates_removed"]
            + summary["udi_duplicates_removed"]
            + summary["invalid_sensor_rows_removed"]
        )
        render_kpi_card("Rows Cleaned / Removed", str(removed_total), "Duplicates & invalid readings", "#F59E0B")
    with k4:
        render_kpi_card("Dataset Features", str(len(cleaned_df.columns)), "10 legitimate ML features engineered", "#10B981")

    tab_schema, tab_eda, tab_fe = st.tabs(
        ["Schema & Data Quality", "Exploratory Data Analysis", "Feature Engineering & Leakage Guard"]
    )

    with tab_schema:
        dtypes_df = pd.DataFrame(
            {
                "Column": cleaned_df.columns,
                "Dtype": [str(t) for t in cleaned_df.dtypes],
                "Missing Values": [int(cleaned_df[c].isna().sum()) for c in cleaned_df.columns],
                "Unique Values": [int(cleaned_df[c].nunique()) for c in cleaned_df.columns],
            }
        )
        st.dataframe(dtypes_df, use_container_width=True, hide_index=True)
        st.markdown("#### Sample Cleaned Records")
        st.dataframe(cleaned_df.head(15), use_container_width=True, hide_index=True)

    with tab_eda:
        c1, c2 = st.columns(2)
        with c1:
            target_counts = (
                cleaned_df["Machine failure"]
                .map({0: "No Failure (0)", 1: "Machine Failure (1)"})
                .value_counts()
                .reset_index()
            )
            target_counts.columns = ["Class", "Count"]
            fig_bal = px.bar(
                target_counts,
                x="Class",
                y="Count",
                color="Class",
                color_discrete_map={"No Failure (0)": "#2563EB", "Machine Failure (1)": "#EF4444"},
                title="Target Class Imbalance (Machine failure)",
                text_auto=True,
                template="plotly_white",
            )
            st.plotly_chart(fig_bal, use_container_width=True)
        with c2:
            if summary.get("failure_mode_counts"):
                fm_df = pd.DataFrame(
                    [
                        {"Failure Mode": k, "Occurrences": v}
                        for k, v in summary["failure_mode_counts"].items()
                    ]
                )
                fig_fm = px.bar(
                    fm_df,
                    x="Failure Mode",
                    y="Occurrences",
                    color_discrete_sequence=["#0EA5E9"],
                    title="Failure Mode Counts (EDA Only — Excluded from ML Features)",
                    text_auto=True,
                    template="plotly_white",
                )
                st.plotly_chart(fig_fm, use_container_width=True)

        corr_cols = [
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]",
            "Machine failure",
        ]
        st.plotly_chart(plot_correlation_heatmap(cleaned_df, corr_cols), use_container_width=True)

    with tab_fe:
        st.success(
            "Leakage Prevention Active: `UDI`, `Product ID`, `Machine failure`, `TWF`, `HDF`, `PWF`, `OSF`, and `RNF` "
            "are strictly excluded from the feature matrix `X`."
        )
        st.dataframe(pd.DataFrame(get_feature_documentation()), use_container_width=True, hide_index=True)
        engineered_preview = engineer_features(cleaned_df.head(10))
        st.markdown("#### Engineered Feature Matrix Sample")
        st.dataframe(engineered_preview, use_container_width=True, hide_index=True)
