"""ML Model Performance, Evaluation Curves, Feature Importance, and Retraining page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from backend.data_cleaning import clean_dataset
from backend.data_loader import load_or_download_dataset
from backend.database import DatabaseManager
from backend.feature_engineering import get_feature_documentation
from backend.model_training import train_and_evaluate_models
from config.settings import PROCESSED_DATASET_PATH
from frontend.styles import render_kpi_card, render_page_banner
from models.model_manager import ModelManager
from utils.visualization import (
    plot_confusion_matrix,
    plot_feature_importance,
    plot_model_comparison,
    plot_pr_curve,
    plot_roc_curve,
)


def render(db: DatabaseManager, model_manager: ModelManager) -> None:
    render_page_banner(
        "Model Performance & Evaluation",
        "Inspect held-out test metrics, calibration, feature importances, and retrain models.",
    )

    bundle = model_manager.load_active_model()

    # Retraining control
    with st.expander("Train / Retrain Machine Learning Pipeline"):
        st.write(
            "Trains and compares Logistic Regression, Random Forest, and XGBoost (if available) "
            "using stratified splits, class-imbalance weighting, probability calibration, and Isolation Forest anomaly detection."
        )
        col_r1, col_r2 = st.columns([1, 2])
        with col_r1:
            fast_mode = st.checkbox("Fast grid search", value=False)
        if st.button("Train / Retrain Model Now", type="primary"):
            with st.spinner("Loading dataset, cleaning, engineering features, and training models..."):
                if PROCESSED_DATASET_PATH.exists():
                    cleaned = pd.read_csv(PROCESSED_DATASET_PATH)
                else:
                    raw_df, rep = load_or_download_dataset()
                    if raw_df is None:
                        st.error("Cannot train: no valid dataset available. Upload one on Dataset Management.")
                        return
                    cleaned, _ = clean_dataset(raw_df)
                    cleaned.to_csv(PROCESSED_DATASET_PATH, index=False)

                new_bundle = train_and_evaluate_models(cleaned, db=db, fast_mode=fast_mode)
                model_manager.load_active_model(force_reload=True)
                st.success(
                    f"Trained and activated **{new_bundle['model_name']}** "
                    f"(version `{new_bundle['model_version']}`)."
                )
                st.rerun()

    if bundle is None:
        st.warning("No trained model artifact exists yet. Click **Train / Retrain Model Now** above.")
        return

    metrics = bundle["metrics"]
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Selected Model", str(bundle["model_name"]), f"Version: {bundle['model_version']}", "#0B162C")
    with k2:
        render_kpi_card("Training Date (UTC)", str(bundle["trained_at"]), f"Calibrated: {bundle.get('is_calibrated', False)}", "#2563EB")
    with k3:
        render_kpi_card("Train / Test Records", f"{bundle['training_records']} / {bundle['testing_records']}", "80% / 20% Stratified Split", "#0284C7")
    with k4:
        render_kpi_card("PR-AUC / ROC-AUC", f"{metrics['pr_auc']:.4f} / {metrics['roc_auc']:.4f}", "Held-out test evaluation", "#10B981")

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card("Accuracy", f"{metrics['accuracy']:.4f}", "Overall classification accuracy", "#64748B")
    with m2:
        render_kpi_card("Precision", f"{metrics['precision']:.4f}", "Positive predictive value", "#2563EB")
    with m3:
        render_kpi_card("Recall", f"{metrics['recall']:.4f}", "Failure detection sensitivity", "#F97316")
    with m4:
        render_kpi_card("F1-Score", f"{metrics['f1_score']:.4f}", "Harmonic mean of Precision & Recall", "#0284C7")

    st.info(bundle.get("selection_rationale", ""))

    # Metric explanation for imbalanced industrial maintenance
    with st.expander("Why Recall, Precision, and PR-AUC Matter in Predictive Maintenance"):
        st.markdown(
            """
            - **Class Imbalance Context:** In industrial equipment datasets like UCI AI4I 2020 (~3.4% failure rate), a naive classifier predicting "no failure" always achieves ~96.6% **Accuracy** while missing 100% of failures.
            - **Recall (Sensitivity):** Measures the proportion of actual machine failures successfully detected. Low recall risks unplanned downtime and equipment damage.
            - **Precision:** Measures how often a predicted failure alert corresponds to an actual failure. Low precision causes alarm fatigue for maintenance engineers.
            - **PR-AUC (Precision-Recall AUC):** Evaluates ranking quality specifically on the minority failure class across thresholds, making it superior to accuracy for model selection.
            """
        )

    # Charts
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(plot_confusion_matrix(metrics["confusion_matrix"]), use_container_width=True)
    with c2:
        st.plotly_chart(plot_model_comparison(bundle["model_comparison"]), use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(plot_roc_curve(metrics["roc_curve"], metrics["roc_auc"]), use_container_width=True)
    with c4:
        st.plotly_chart(plot_pr_curve(metrics["pr_curve"], metrics["pr_auc"]), use_container_width=True)

    st.plotly_chart(plot_feature_importance(bundle["feature_importances"]), use_container_width=True)

    # Documented features (leakage audit)
    with st.expander("Model Input Features & Leakage Prevention Audit"):
        st.write(
            "Excluded from model inputs to prevent data leakage: `UDI`, `Product ID`, `Machine failure`, "
            "`TWF`, `HDF`, `PWF`, `OSF`, `RNF`."
        )
        st.dataframe(pd.DataFrame(get_feature_documentation()), use_container_width=True, hide_index=True)

    # Model version history
    st.markdown('<div class="ipm-section-title">Saved Model Versions</div>', unsafe_allow_html=True)
    versions_df = db.get_model_versions()
    if not versions_df.empty:
        st.dataframe(
            versions_df[
                [
                    "model_version",
                    "model_name",
                    "trained_at",
                    "training_records",
                    "testing_records",
                    "is_active",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )
