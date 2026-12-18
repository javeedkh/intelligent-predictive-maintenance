"""Maintenance Alerts page with workflow status transitions (Open -> Acknowledged -> Resolved)."""

from __future__ import annotations

import streamlit as st

from backend.database import DatabaseManager
from frontend.styles import render_kpi_card, render_page_banner


def render(db: DatabaseManager) -> None:
    render_page_banner(
        "Maintenance Alerts",
        "Monitor threshold breaches, elevated risk warnings, and anomaly notifications.",
    )

    all_alerts = db.get_alerts(limit=500)
    machines_df = db.list_machines()
    machine_opts = ["All"] + (machines_df["machine_id"].tolist() if not machines_df.empty else [])

    # KPI Summary
    open_cnt = int((all_alerts["status"] == "Open").sum()) if not all_alerts.empty else 0
    ack_cnt = int((all_alerts["status"] == "Acknowledged").sum()) if not all_alerts.empty else 0
    res_cnt = int((all_alerts["status"] == "Resolved").sum()) if not all_alerts.empty else 0
    crit_cnt = (
        int(((all_alerts["severity"] == "Critical") & (all_alerts["status"] != "Resolved")).sum())
        if not all_alerts.empty
        else 0
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Open Alerts", str(open_cnt), "Unacknowledged conditions", "#EF4444")
    with k2:
        render_kpi_card("Acknowledged", str(ack_cnt), "Under engineering review", "#F59E0B")
    with k3:
        render_kpi_card("Resolved", str(res_cnt), "Closed alerts", "#10B981")
    with k4:
        render_kpi_card("Active Critical", str(crit_cnt), "Highest priority active alerts", "#991B1B")

    # Filters
    f1, f2, f3 = st.columns(3)
    with f1:
        f_machine = st.selectbox("Filter by Machine", machine_opts)
    with f2:
        f_status = st.selectbox("Filter by Status", ["All", "Open", "Acknowledged", "Resolved"])
    with f3:
        f_severity = st.selectbox("Filter by Severity", ["All", "Critical", "High", "Medium"])

    filtered = db.get_alerts(machine_id=f_machine, status=f_status, severity=f_severity, limit=500)
    if filtered.empty:
        st.info("No maintenance alerts match the selected filters.")
        return

    st.caption(
        "Suggested maintenance actions are rule-based operational recommendations, not confirmed failure diagnoses."
    )

    for _, row in filtered.iterrows():
        alert_id = int(row["alert_id"])
        risk_str = (
            f"{float(row['predicted_failure_risk']) * 100:.1f}%"
            if row["predicted_failure_risk"] is not None
            else "N/A"
        )
        with st.container():
            st.markdown(
                f"""
                <div class="ipm-card">
                    <div style="display:flex;justify-content:space-between;align-items:center;">
                        <strong style="color:#0F172A;">Alert #{alert_id} · {row['machine_id']} · {row['alert_type']}</strong>
                        <span style="font-size:0.82rem;font-weight:600;color:#1E3A8A;">
                            Severity: {row['severity']} | Status: {row['status']} | {row['created_at']}
                        </span>
                    </div>
                    <div style="color:#334155;font-size:0.9rem;margin-top:0.35rem;">
                        <strong>Trigger:</strong> {row['triggering_sensor_info']} &nbsp;|&nbsp;
                        <strong>Predicted Risk:</strong> {risk_str}
                    </div>
                    <div style="color:#475569;font-size:0.88rem;margin-top:0.25rem;">
                        <strong>{row['suggested_action']}</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            b1, b2, _ = st.columns([1, 1, 4])
            if row["status"] == "Open":
                if b1.button("Acknowledge", key=f"ack_{alert_id}"):
                    db.update_alert_status(alert_id, "Acknowledged")
                    st.rerun()
            if row["status"] != "Resolved":
                if b2.button("Resolve", key=f"res_{alert_id}", type="primary"):
                    db.update_alert_status(alert_id, "Resolved")
                    st.rerun()
