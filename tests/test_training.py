"""Tests for ML model training, evaluation metrics, serialization, and reloading."""

from __future__ import annotations

from pathlib import Path

from backend.database import DatabaseManager
from models.model_manager import ModelManager


def test_model_training_and_metrics_scenario_f(
    trained_model_bundle: dict,
    temp_db: DatabaseManager,
) -> None:
    """Scenario F: trained model produces real evaluation metrics and curves."""
    metrics = trained_model_bundle["metrics"]
    for key in ("accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc", "confusion_matrix"):
        assert key in metrics

    assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert 0.0 <= metrics["pr_auc"] <= 1.0
    assert len(metrics["confusion_matrix"]) == 2
    assert len(trained_model_bundle["model_comparison"]) >= 2
    assert len(trained_model_bundle["feature_importances"]) > 0

    versions_df = temp_db.get_model_versions()
    assert len(versions_df) == 1
    assert versions_df.iloc[0]["model_version"] == trained_model_bundle["model_version"]


def test_model_serialization_and_reload(trained_model_bundle: dict, tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    manager = ModelManager(models_dir=models_dir)
    assert manager.has_active_model() is True
    loaded = manager.load_active_model(force_reload=True)
    assert loaded is not None
    assert loaded["model_version"] == trained_model_bundle["model_version"]
    assert loaded["model_name"] == trained_model_bundle["model_name"]
