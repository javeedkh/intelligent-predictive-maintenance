"""Reusable interactive Plotly visualization builders."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


NAVY = "#0B162C"
BLUE = "#2563EB"
LIGHT_BLUE = "#38BDF8"
RISK_COLORS = {
    "Low": "#10B981",
    "Moderate": "#F59E0B",
    "High": "#F97316",
    "Critical": "#EF4444",
    "Unknown": "#64748B",
}


def _apply_layout(fig: go.Figure, title: str, height: int = 340) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#0F172A")),
        template="plotly_white",
        height=height,
        margin=dict(l=24, r=24, t=44, b=28),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#1E293B", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


def plot_machine_health_distribution(machines_df: pd.DataFrame) -> go.Figure:
    counts = machines_df["current_risk_level"].value_counts().reset_index()
    counts.columns = ["Risk Level", "Machines"]
    fig = px.pie(
        counts,
        names="Risk Level",
        values="Machines",
        hole=0.52,
        color="Risk Level",
        color_discrete_map=RISK_COLORS,
    )
    return _apply_layout(fig, "Machine Health Distribution (by Current Risk)")


def plot_prediction_distribution(preds_df: pd.DataFrame) -> go.Figure:
    counts = preds_df["risk_category"].value_counts().reset_index()
    counts.columns = ["Risk Category", "Predictions"]
    fig = px.bar(
        counts,
        x="Risk Category",
        y="Predictions",
        color="Risk Category",
        color_discrete_map=RISK_COLORS,
        text_auto=True,
    )
    fig.update_layout(showlegend=False)
    return _apply_layout(fig, "Failure Prediction Distribution")


def plot_sensor_trends(readings_df: pd.DataFrame, columns: List[str], title: str) -> go.Figure:
    df = readings_df.sort_values("recorded_at").copy()
    fig = go.Figure()
    palette = [BLUE, "#0EA5E9", "#F97316", "#10B981", "#8B5CF6"]
    for idx, col in enumerate(columns):
        if col in df.columns and df[col].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=df["recorded_at"],
                    y=df[col],
                    mode="lines+markers",
                    name=col,
                    line=dict(width=2, color=palette[idx % len(palette)]),
                    marker=dict(size=5),
                )
            )
    return _apply_layout(fig, title)


def plot_machine_risk_comparison(preds_df: pd.DataFrame) -> go.Figure:
    latest = (
        preds_df.sort_values("predicted_at")
        .groupby("machine_id", as_index=False)
        .last()
    )
    latest["risk_pct"] = latest["failure_probability"] * 100.0
    fig = px.bar(
        latest.sort_values("risk_pct", ascending=False),
        x="machine_id",
        y="risk_pct",
        color="risk_category",
        color_discrete_map=RISK_COLORS,
        labels={"machine_id": "Machine ID", "risk_pct": "Failure Probability (%)"},
        text=latest.sort_values("risk_pct", ascending=False)["risk_pct"].map(lambda v: f"{v:.1f}%"),
    )
    return _apply_layout(fig, "Latest Failure Risk by Machine (%)")


def plot_maintenance_activity(maint_df: pd.DataFrame) -> go.Figure:
    counts = maint_df["maintenance_type"].value_counts().reset_index()
    counts.columns = ["Maintenance Type", "Count"]
    fig = px.bar(
        counts,
        x="Maintenance Type",
        y="Count",
        color_discrete_sequence=[BLUE],
        text_auto=True,
    )
    return _apply_layout(fig, "Maintenance Activity by Type")


def plot_confusion_matrix(cm: List[List[int]]) -> go.Figure:
    z = np.array(cm)
    labels = ["No Failure (0)", "Failure (1)"]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=labels,
            y=labels,
            text=z,
            texttemplate="%{text}",
            colorscale="Blues",
            showscale=True,
        )
    )
    fig.update_xaxes(title_text="Predicted Label")
    fig.update_yaxes(title_text="Actual Label", autorange="reversed")
    return _apply_layout(fig, "Confusion Matrix (Held-Out Test Set)", height=360)


def plot_roc_curve(roc_data: Dict[str, List[float]], roc_auc: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=roc_data["fpr"],
            y=roc_data["tpr"],
            mode="lines",
            name=f"Selected Model (AUC = {roc_auc:.4f})",
            line=dict(color=BLUE, width=2.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline",
            line=dict(color="#94A3B8", dash="dash"),
        )
    )
    fig.update_xaxes(title_text="False Positive Rate")
    fig.update_yaxes(title_text="True Positive Rate (Recall)")
    return _apply_layout(fig, "ROC Curve", height=360)


def plot_pr_curve(pr_data: Dict[str, List[float]], pr_auc: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=pr_data["recall"],
            y=pr_data["precision"],
            mode="lines",
            name=f"Selected Model (PR-AUC = {pr_auc:.4f})",
            line=dict(color="#0EA5E9", width=2.5),
        )
    )
    fig.update_xaxes(title_text="Recall")
    fig.update_yaxes(title_text="Precision")
    return _apply_layout(fig, "Precision-Recall Curve", height=360)


def plot_feature_importance(importances: List[Dict[str, Any]], top_n: int = 10) -> go.Figure:
    df = pd.DataFrame(importances[:top_n]).sort_values("importance", ascending=True)
    fig = px.bar(
        df,
        x="importance",
        y="feature",
        orientation="h",
        color_discrete_sequence=[BLUE],
        labels={"importance": "Normalized Importance", "feature": "Model Feature"},
    )
    return _apply_layout(fig, "Global Model Feature Importance", height=380)


def plot_model_comparison(comparison: Dict[str, Dict[str, Any]]) -> go.Figure:
    rows = []
    for name, metrics in comparison.items():
        for metric_key, label in [
            ("precision", "Precision"),
            ("recall", "Recall"),
            ("f1_score", "F1-Score"),
            ("roc_auc", "ROC-AUC"),
            ("pr_auc", "PR-AUC"),
        ]:
            rows.append({"Model": name, "Metric": label, "Score": metrics.get(metric_key, 0.0)})
    df = pd.DataFrame(rows)
    fig = px.bar(
        df,
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        color_discrete_sequence=[NAVY, BLUE, "#0EA5E9"],
    )
    fig.update_yaxes(range=[0, 1.05])
    return _apply_layout(fig, "Candidate Model Comparison (Test Set)", height=380)


def plot_correlation_heatmap(df: pd.DataFrame, numeric_cols: List[str]) -> go.Figure:
    avail = [c for c in numeric_cols if c in df.columns and df[c].notna().sum() >= 2]
    corr = df[avail].corr().round(2)
    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.index,
            text=corr.values,
            texttemplate="%{text}",
            colorscale="RdBu_r",
            zmin=-1,
            zmax=1,
        )
    )
    return _apply_layout(fig, "Sensor Correlation Heatmap", height=420)
