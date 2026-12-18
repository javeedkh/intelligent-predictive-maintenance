"""Machine Management page: CRUD assets, sensor history, prediction history, and maintenance log."""

from __future__ import annotations

from datetime import date
import sqlite3

import streamlit as st

from backend.database import DatabaseManager
from config.settings import DEPARTMENTS, MACHINE_TYPES, OPERATING_STATUSES, VALID_PRODUCT_TYPES
from frontend.styles import render_page_banner
from models.schemas import MachineRecord, MaintenanceRecord
from utils.helpers import risk_badge_html


def render(db: DatabaseManager) -> None:
    render_page_banner(
        "Machine Management",
        "Register industrial equipment, update operational status, and inspect asset histories.",
    )

    tab_list, tab_add, tab_inspect = st.tabs(
        ["Registered Machines", "Register New Machine", "Inspect Asset & Maintenance Log"]
    )

    machines_df = db.list_machines()

    with tab_list:
        if machines_df.empty:
            st.info("No machines registered yet. Use the **Register New Machine** tab to add equipment.")
        else:
            st.dataframe(
                machines_df[
                    [
                        "machine_id",
                        "machine_name",
                        "machine_type",
                        "department",
                        "product_type",
                        "operating_status",
                        "current_risk_level",
                        "installation_date",
                        "last_maintenance_date",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )

            st.markdown("#### Edit or Delete Machine")
            edit_id = st.selectbox("Select Machine to Edit / Delete", machines_df["machine_id"].tolist())
            row = machines_df.loc[machines_df["machine_id"] == edit_id].iloc[0]

            with st.form("edit_machine_form"):
                e1, e2, e3 = st.columns(3)
                with e1:
                    new_name = st.text_input("Machine Name", value=str(row["machine_name"]))
                    new_type = st.selectbox(
                        "Machine Type",
                        MACHINE_TYPES,
                        index=MACHINE_TYPES.index(row["machine_type"])
                        if row["machine_type"] in MACHINE_TYPES
                        else 0,
                    )
                with e2:
                    new_dept = st.selectbox(
                        "Department",
                        DEPARTMENTS,
                        index=DEPARTMENTS.index(row["department"])
                        if row["department"] in DEPARTMENTS
                        else 0,
                    )
                    new_status = st.selectbox(
                        "Operating Status",
                        OPERATING_STATUSES,
                        index=OPERATING_STATUSES.index(row["operating_status"])
                        if row["operating_status"] in OPERATING_STATUSES
                        else 0,
                    )
                with e3:
                    new_prod = st.selectbox(
                        "Product Quality Type",
                        list(VALID_PRODUCT_TYPES),
                        index=list(VALID_PRODUCT_TYPES).index(row["product_type"])
                        if row["product_type"] in VALID_PRODUCT_TYPES
                        else 1,
                    )
                    new_last_maint = st.text_input(
                        "Last Maintenance Date (YYYY-MM-DD)",
                        value=str(row["last_maintenance_date"] or ""),
                    )

                new_notes = st.text_area("Engineering Notes", value=str(row["notes"] or ""))
                col_save, col_del = st.columns(2)
                save_clicked = col_save.form_submit_button("Save Changes", type="primary")
                delete_clicked = col_del.form_submit_button("Delete Machine")

                if save_clicked:
                    db.update_machine(
                        MachineRecord(
                            machine_id=edit_id,
                            machine_name=new_name,
                            machine_type=new_type,
                            department=new_dept,
                            installation_date=str(row["installation_date"]),
                            operating_status=new_status,
                            last_maintenance_date=new_last_maint.strip() or None,
                            current_risk_level=str(row["current_risk_level"]),
                            product_type=new_prod,
                            notes=new_notes,
                        )
                    )
                    st.success(f"Updated machine **{edit_id}**.")
                    st.rerun()

                if delete_clicked:
                    db.delete_machine(edit_id)
                    st.warning(f"Deleted machine **{edit_id}** and its associated telemetry records.")
                    st.rerun()

    with tab_add:
        with st.form("add_machine_form", clear_on_submit=True):
            c1, c2 = st.columns(2)
            with c1:
                m_id = st.text_input("Machine ID *", placeholder="e.g. MCH-101")
                m_name = st.text_input("Machine Name *", placeholder="e.g. Haas CNC Mill #1")
                m_type = st.selectbox("Machine Type", MACHINE_TYPES)
                m_dept = st.selectbox("Department", DEPARTMENTS)
            with c2:
                m_prod = st.selectbox("Product Quality Variant", list(VALID_PRODUCT_TYPES), index=1)
                m_install = st.date_input("Installation Date", value=date(2024, 1, 15))
                m_status = st.selectbox("Operating Status", OPERATING_STATUSES)
                m_last_maint = st.date_input("Last Maintenance Date", value=date.today())
            m_notes = st.text_area("Notes (optional)")

            submitted = st.form_submit_button("Register Machine", type="primary")
            if submitted:
                if not m_id.strip() or not m_name.strip():
                    st.error("Machine ID and Machine Name are required.")
                else:
                    try:
                        db.add_machine(
                            MachineRecord(
                                machine_id=m_id.strip().upper(),
                                machine_name=m_name.strip(),
                                machine_type=m_type,
                                department=m_dept,
                                installation_date=m_install.isoformat(),
                                operating_status=m_status,
                                last_maintenance_date=m_last_maint.isoformat(),
                                current_risk_level="Unknown",
                                product_type=m_prod,
                                notes=m_notes.strip(),
                            )
                        )
                        st.success(f"Machine **{m_id.strip().upper()}** registered in SQLite.")
                        st.rerun()
                    except sqlite3.IntegrityError:
                        st.error(f"A machine with ID '{m_id.strip().upper()}' already exists.")

    with tab_inspect:
        if machines_df.empty:
            st.info("Register a machine first to view details and maintenance history.")
        else:
            inspect_id = st.selectbox("Inspect Machine", machines_df["machine_id"].tolist(), key="inspect_sel")
            info = db.get_machine(inspect_id)
            if info:
                st.markdown(
                    f"### {info['machine_id']} — {info['machine_name']} &nbsp; "
                    f"{risk_badge_html(info['current_risk_level'])}",
                    unsafe_allow_html=True,
                )
                st.write(
                    f"**Type:** {info['machine_type']} | **Department:** {info['department']} | "
                    f"**Status:** {info['operating_status']} | **Installed:** {info['installation_date']} | "
                    f"**Last Maintenance:** {info['last_maintenance_date'] or 'N/A'}"
                )

            sub_s, sub_p, sub_m = st.tabs(["Sensor History", "Prediction History", "Maintenance Records"])
            with sub_s:
                sdf = db.get_sensor_readings(machine_id=inspect_id, limit=200)
                if sdf.empty:
                    st.info("No sensor readings recorded for this machine.")
                else:
                    st.dataframe(sdf, use_container_width=True, hide_index=True)

            with sub_p:
                pdf = db.get_predictions(machine_id=inspect_id, limit=200)
                if pdf.empty:
                    st.info("No predictions recorded for this machine.")
                else:
                    st.dataframe(
                        pdf[
                            [
                                "prediction_id",
                                "predicted_at",
                                "predicted_failure_class",
                                "failure_probability",
                                "risk_category",
                                "anomaly_status",
                                "model_version",
                            ]
                        ],
                        use_container_width=True,
                        hide_index=True,
                    )

            with sub_m:
                mdf = db.get_maintenance_records(machine_id=inspect_id, limit=200)
                if mdf.empty:
                    st.info("No maintenance records logged for this machine.")
                else:
                    st.dataframe(mdf, use_container_width=True, hide_index=True)

                st.markdown("#### Log Maintenance Activity")
                with st.form("log_maintenance_form", clear_on_submit=True):
                    mc1, mc2 = st.columns(2)
                    with mc1:
                        mtype = st.selectbox(
                            "Maintenance Type",
                            ["Preventive Inspection", "Corrective Repair", "Tool Replacement", "Calibration", "Lubrication"],
                        )
                        mby = st.text_input("Performed By", value="Maintenance Engineering Team")
                    with mc2:
                        mdate = st.date_input("Maintenance Date", value=date.today())
                        mcost = st.number_input("Estimated Cost ($)", min_value=0.0, value=0.0, step=25.0)
                    mdesc = st.text_area("Work Description", placeholder="Describe inspection or repair performed...")
                    moutcome = st.selectbox("Outcome", ["Completed", "Follow-up Required", "Parts Ordered"])
                    if st.form_submit_button("Save Maintenance Record", type="primary"):
                        if not mdesc.strip():
                            st.error("Please enter a work description.")
                        else:
                            db.add_maintenance_record(
                                MaintenanceRecord(
                                    machine_id=inspect_id,
                                    maintenance_type=mtype,
                                    description=mdesc.strip(),
                                    performed_by=mby.strip(),
                                    maintenance_date=mdate.isoformat(),
                                    outcome=moutcome,
                                    cost_estimate=float(mcost),
                                )
                            )
                            st.success("Maintenance record persisted to SQLite.")
                            st.rerun()
