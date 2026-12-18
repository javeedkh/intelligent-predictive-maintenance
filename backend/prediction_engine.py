"""Prediction engine combining calibrated failure probabilities, anomaly detection, and SHAP explainability."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import shap

    SHAP_AVAILABLE = True
except ImportError:
    shap = None  # type: ignore[assignment]
    SHAP_AVAILABLE = False

from backend.anomaly_detection import evaluate_anomaly
from backend.feature_engineering import sensor_input_to_dataframe
from backend.recommendation_engine import generate_recommendations
from models.schemas import PredictionResult, SensorInput
from utils.helpers import classify_risk, utc_now_iso
from utils.validation import validate_sensor_reading


def _compute_local_feature_contributions(
    model_bundle: Dict[str, Any],
    features_df: pd.DataFrame,
    top_n: int = 5,
) -> List[Dict[str, Any]]:
    """
    Compute per-prediction model feature contributions using SHAP (if available)
    or standardized deviation weighted by global model feature importance.

    Note: Feature contributions explain the ML model's prediction score and should
    not be presented as proof of physical causation for an individual machine.
    """
    base_pipeline = model_bundle["base_pipeline"]
    preprocessor = base_pipeline.named_steps["preprocessor"]
    classifier = base_pipeline.named_steps["classifier"]
    transformed_names: List[str] = model_bundle.get("transformed_feature_names", [])

    X_trans = preprocessor.transform(features_df)
    shap_vector: Optional[np.ndarray] = None
    method_used = "Model-weighted deviation"

    if SHAP_AVAILABLE and shap is not None:
        try:
            model_name = model_bundle.get("model_name", "")
            if model_name in ("Random Forest", "XGBoost"):
                explainer = shap.TreeExplainer(classifier)
                raw_vals = explainer.shap_values(X_trans)
                if isinstance(raw_vals, list):
                    shap_vector = np.asarray(raw_vals[1][0], dtype=float)
                else:
                    arr = np.asarray(raw_vals, dtype=float)
                    if arr.ndim == 3:
                        shap_vector = arr[0, :, 1]
                    elif arr.ndim == 2:
                        shap_vector = arr[0, :]
                method_used = "SHAP TreeExplainer"
            elif model_name == "Logistic Regression":
                bg_df = model_bundle.get("shap_background")
                if bg_df is not None:
                    bg_trans = preprocessor.transform(bg_df)
                    explainer = shap.LinearExplainer(classifier, bg_trans)
                    raw_vals = explainer.shap_values(X_trans)
                    arr = np.asarray(raw_vals, dtype=float)
                    shap_vector = arr[0] if arr.ndim == 2 else arr
                    method_used = "SHAP LinearExplainer"
        except Exception:
            shap_vector = None

    # Map transformed feature contributions back to human-readable original features
    contributions_by_feature: Dict[str, float] = {}
    if shap_vector is not None and len(shap_vector) == len(transformed_names):
        for fname, val in zip(transformed_names, shap_vector):
            clean_name = "Type" if fname.startswith("Type_") else fname
            contributions_by_feature[clean_name] = (
                contributions_by_feature.get(clean_name, 0.0) + float(val)
            )
    else:
        # Fallback: signed standardized deviation * global importance
        stats = model_bundle.get("numeric_stats", {})
        imp_map = {
            item["feature"]: float(item["importance"])
            for item in model_bundle.get("feature_importances", [])
        }
        for col in features_df.columns:
            if col == "Type":
                continue
            col_val = float(features_df[col].iloc[0])
            mean = float(stats.get(col, {}).get("mean", col_val))
            std = float(stats.get(col, {}).get("std", 1.0))
            z = (col_val - mean) / max(std, 1e-6)
            score = z * imp_map.get(col, 0.05)
            contributions_by_feature[col] = round(score, 5)

    # Sort by absolute impact
    sorted_items = sorted(
        contributions_by_feature.items(), key=lambda kv: abs(kv[1]), reverse=True
    )[:top_n]

    formatted: List[Dict[str, Any]] = []
    for feat_name, contrib in sorted_items:
        val_display = features_df[feat_name].iloc[0] if feat_name in features_df.columns else ""
        if isinstance(val_display, (float, np.floating)):
            val_str = f"{float(val_display):.2f}"
        else:
            val_str = str(val_display)

        direction = (
            "Increases predicted risk" if contrib >= 0 else "Decreases predicted risk"
        )
        formatted.append(
            {
                "feature": feat_name,
                "value": val_str,
                "contribution": round(float(contrib), 5),
                "direction": direction,
                "method": method_used,
            }
        )
    return formatted


class PredictionEngine:
    """End-to-end failure prediction, risk categorization, anomaly detection, and recommendation engine."""

    def __init__(self, model_bundle: Dict[str, Any]) -> None:
        if not model_bundle or "calibrated_model" not in model_bundle:
            raise ValueError("A valid trained model bundle is required.")
        self.model_bundle = model_bundle

    def check_feature_compatibility(self, features_df: pd.DataFrame) -> Tuple[bool, str]:
        expected = self.model_bundle.get("feature_names", [])
        actual = list(features_df.columns)
        if expected != actual:
            return (
                False,
                f"Feature mismatch: model expects {expected}, received {actual}.",
            )
        return True, "OK"

    def predict(
        self,
        sensor_input: SensorInput,
        risk_thresholds: Optional[Dict[str, float]] = None,
        sensor_limits: Optional[Dict[str, float]] = None,
    ) -> PredictionResult:
        """Validate inputs, run trained ML pipeline + Isolation Forest, and explain result."""
        is_valid, errors = validate_sensor_reading(
            product_type=sensor_input.product_type,
            air_temp_k=sensor_input.air_temp_k,
            process_temp_k=sensor_input.process_temp_k,
            rotational_speed_rpm=sensor_input.rotational_speed_rpm,
            torque_nm=sensor_input.torque_nm,
            tool_wear_min=sensor_input.tool_wear_min,
            vibration_mm_s=sensor_input.vibration_mm_s,
            pressure_bar=sensor_input.pressure_bar,
            voltage_v=sensor_input.voltage_v,
        )
        if not is_valid:
            raise ValueError("Invalid sensor input: " + " ".join(errors))

        features_df = sensor_input_to_dataframe(sensor_input)
        ok, compat_msg = self.check_feature_compatibility(features_df)
        if not ok:
            raise ValueError(compat_msg)

        predictor = self.model_bundle["calibrated_model"]
        prob = float(predictor.predict_proba(features_df)[0, 1])
        prob = float(np.clip(prob, 0.0, 1.0))
        pred_class = int(prob >= 0.5)

        risk_category = classify_risk(prob, risk_thresholds)

        anomaly_bundle = self.model_bundle.get("anomaly_bundle")
        anomaly_result = evaluate_anomaly(
            anomaly_bundle=anomaly_bundle,
            features_df=features_df,
            sensor_input=sensor_input,
            sensor_limits=sensor_limits,
        )

        contributing_features = _compute_local_feature_contributions(
            self.model_bundle, features_df, top_n=5
        )
        recommended_actions = generate_recommendations(
            sensor_input=sensor_input,
            risk_category=risk_category,
            anomaly_result=anomaly_result,
            sensor_limits=sensor_limits,
        )

        return PredictionResult(
            machine_id=sensor_input.machine_id,
            predicted_failure_class=pred_class,
            failure_probability=round(prob, 4),
            risk_category=risk_category,
            model_version=str(self.model_bundle.get("model_version", "unknown")),
            model_name=str(self.model_bundle.get("model_name", "Unknown")),
            contributing_features=contributing_features,
            recommended_actions=recommended_actions,
            anomaly_result=anomaly_result,
            timestamp=utc_now_iso(),
        )
