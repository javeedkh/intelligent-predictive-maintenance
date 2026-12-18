"""Main Streamlit entrypoint for the Intelligent Predictive Maintenance System."""

from __future__ import annotations

import streamlit as st

from backend.database import DatabaseManager
from config.settings import APP_SUBTITLE, APP_TITLE, PAGES
from frontend import (
    alerts,
    analytics,
    dashboard,
    dataset_management,
    history,
    live_monitoring,
    machine_management,
    model_performance,
    prediction,
    settings,
)
from frontend.styles import inject_industrial_styles
from models.model_manager import ModelManager


st.set_page_config(
    page_title=APP_TITLE,
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_database_manager() -> DatabaseManager:
    return DatabaseManager()


@st.cache_resource
def get_model_manager() -> ModelManager:
    return ModelManager()


def main() -> None:
    inject_industrial_styles()
    db = get_database_manager()
    model_manager = get_model_manager()

    with st.sidebar:
        st.markdown(
            f"""
            <div style="padding: 0.5rem 0 1rem 0; border-bottom: 1px solid #1E293B; margin-bottom: 1rem;">
                <div style="font-size: 1.05rem; font-weight: 700; color: #FFFFFF; letter-spacing: 0.04em;">
                    {APP_TITLE}
                </div>
                <div style="font-size: 0.76rem; color: #94A3B8; margin-top: 0.25rem;">
                    {APP_SUBTITLE}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        selected_page = st.radio("Navigation", PAGES, label_visibility="visible")

        active_model = model_manager.load_active_model()
        st.markdown("---")
        if active_model:
            st.caption(
                f"Active Model: **{active_model['model_name']}** (`{active_model['model_version']}`)\n\n"
                f"PR-AUC: `{active_model['metrics']['pr_auc']:.4f}` | "
                f"ROC-AUC: `{active_model['metrics']['roc_auc']:.4f}`"
            )
        else:
            st.caption("Active Model: **Not trained yet**")

    if selected_page == "Overview Dashboard":
        dashboard.render(db, model_manager)
    elif selected_page == "Live Sensor Monitoring":
        live_monitoring.render(db, model_manager)
    elif selected_page == "Failure Prediction":
        prediction.render(db, model_manager)
    elif selected_page == "Machine Management":
        machine_management.render(db)
    elif selected_page == "Maintenance Alerts":
        alerts.render(db)
    elif selected_page == "Sensor Analytics":
        analytics.render(db)
    elif selected_page == "Model Performance":
        model_performance.render(db, model_manager)
    elif selected_page == "Historical Records":
        history.render(db)
    elif selected_page == "Dataset Management":
        dataset_management.render(db)
    elif selected_page == "Settings":
        settings.render(db)


if __name__ == "__main__":
    main()
