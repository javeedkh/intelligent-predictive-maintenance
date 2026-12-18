"""Professional industrial SaaS CSS styling (dark navy & white with subtle blue accents)."""

from __future__ import annotations

import streamlit as st


INDUSTRIAL_CSS = """
<style>
    /* Main canvas */
    .stApp {
        background-color: #F4F7FB;
        color: #0F172A;
        font-family: "Inter", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Sidebar dark navy branding */
    [data-testid="stSidebar"] {
        background-color: #0B162C;
        color: #F8FAFC;
        border-right: 1px solid #1E293B;
    }
    [data-testid="stSidebar"] * {
        color: #E2E8F0;
    }
    [data-testid="stSidebar"] .stRadio > label {
        color: #94A3B8 !important;
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        font-weight: 600;
    }
    [data-testid="stSidebar"] div[role="radiogroup"] label {
        padding: 0.45rem 0.75rem;
        border-radius: 6px;
        margin-bottom: 2px;
        transition: background-color 0.15s ease;
    }
    [data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        background-color: #162544;
    }

    /* Top industrial header banner */
    .ipm-header-bar {
        background: linear-gradient(90deg, #0B162C 0%, #13294B 100%);
        color: #FFFFFF;
        padding: 1.25rem 1.5rem;
        border-radius: 10px;
        margin-bottom: 1.25rem;
        border-left: 5px solid #2563EB;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.08);
    }
    .ipm-header-title {
        font-size: 1.45rem;
        font-weight: 700;
        letter-spacing: 0.03em;
        margin: 0;
        color: #FFFFFF;
    }
    .ipm-header-subtitle {
        font-size: 0.9rem;
        color: #CBD5E1;
        margin-top: 0.25rem;
        margin-bottom: 0;
    }

    /* Clean white metric/content cards */
    .ipm-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1.1rem 1.25rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        margin-bottom: 0.75rem;
    }
    .ipm-kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B;
        margin-bottom: 0.25rem;
    }
    .ipm-kpi-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #0F172A;
        line-height: 1.2;
    }
    .ipm-kpi-sub {
        font-size: 0.78rem;
        color: #475569;
        margin-top: 0.25rem;
    }

    /* Section headings */
    .ipm-section-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #0F172A;
        border-bottom: 2px solid #E2E8F0;
        padding-bottom: 0.4rem;
        margin-top: 0.75rem;
        margin-bottom: 0.9rem;
    }

    /* Disclaimer / simulated data notice */
    .ipm-notice {
        background-color: #EFF6FF;
        border: 1px solid #BFDBFE;
        border-left: 4px solid #2563EB;
        color: #1E3A8A;
        padding: 0.75rem 1rem;
        border-radius: 6px;
        font-size: 0.86rem;
        margin-bottom: 0.9rem;
    }
    .ipm-warning-box {
        background-color: #FFFBEB;
        border: 1px solid #FDE68A;
        border-left: 4px solid #D97706;
        color: #78350F;
        padding: 0.75rem 1rem;
        border-radius: 6px;
        font-size: 0.86rem;
        margin-bottom: 0.9rem;
    }

    /* Primary action buttons */
    .stButton > button[kind="primary"] {
        background-color: #1D4ED8;
        border-color: #1D4ED8;
        color: #FFFFFF;
        font-weight: 600;
        border-radius: 6px;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #1E40AF;
        border-color: #1E40AF;
    }
</style>
"""


def inject_industrial_styles() -> None:
    """Inject custom CSS into the Streamlit page."""
    st.markdown(INDUSTRIAL_CSS, unsafe_allow_html=True)


def render_page_banner(title: str, subtitle: str) -> None:
    """Render a consistent top banner on each page."""
    st.markdown(
        f"""
        <div class="ipm-header-bar">
            <div class="ipm-header-title">{title}</div>
            <div class="ipm-header-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtext: str = "", accent: str = "#2563EB") -> None:
    """Render a crisp KPI card with subtle left/top accent."""
    st.markdown(
        f"""
        <div class="ipm-card" style="border-top: 3px solid {accent};">
            <div class="ipm-kpi-label">{label}</div>
            <div class="ipm-kpi-value">{value}</div>
            <div class="ipm-kpi-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
