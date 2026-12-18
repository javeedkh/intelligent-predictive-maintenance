"""Helper functions for risk classification, formatting, and unit conversions."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict

from config.settings import DEFAULT_RISK_THRESHOLDS


def utc_now_iso() -> str:
    """Return current UTC timestamp formatted cleanly for display and SQLite sorting."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def celsius_to_kelvin(celsius: float) -> float:
    return float(celsius) + 273.15


def kelvin_to_celsius(kelvin: float) -> float:
    return float(kelvin) - 273.15


def classify_risk(probability: float, thresholds: Dict[str, float] | None = None) -> str:
    """
    Map model failure probability [0, 1] to configurable risk level.

    Note: These are application display thresholds, not universally validated
    industrial safety thresholds.
    """
    cfg = thresholds or DEFAULT_RISK_THRESHOLDS
    low_max = float(cfg.get("low_max", 0.20))
    moderate_max = float(cfg.get("moderate_max", 0.50))
    high_max = float(cfg.get("high_max", 0.75))

    if probability < low_max:
        return "Low"
    if probability < moderate_max:
        return "Moderate"
    if probability < high_max:
        return "High"
    return "Critical"


def risk_color(risk_level: str) -> str:
    """Return consistent corporate color hex for each risk level."""
    mapping = {
        "Low": "#10B981",       # Emerald
        "Moderate": "#F59E0B",  # Amber
        "High": "#F97316",      # Orange
        "Critical": "#EF4444",  # Red
        "Unknown": "#64748B",   # Slate
    }
    return mapping.get(risk_level, "#64748B")


def risk_badge_html(risk_level: str) -> str:
    """Render an inline HTML badge for risk level."""
    color = risk_color(risk_level)
    return (
        f'<span style="display:inline-block;padding:2px 10px;border-radius:12px;'
        f'font-size:0.78rem;font-weight:600;color:#ffffff;background-color:{color};">'
        f"{risk_level} Risk</span>"
    )
