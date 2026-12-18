"""Machine learning training, imbalanced handling, calibration, and evaluation pipeline."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from xgboost import XGBClassifier

    XGBOOST_AVAILABLE = True
except ImportError:
    XGBClassifier = None  # type: ignore[assignment,misc]
    XGBOOST_AVAILABLE = False

from backend.anomaly_detection import train_anomaly_detector
from backend.database import DatabaseManager
from backend.feature_engineering import prepare_training_matrices
from config.settings import (
    ALL_MODEL_FEATURES,
    MODEL_CATEGORICAL_FEATURES,
    MODEL_NUMERIC_FEATURES,
    MODELS_DIR,
    VALID_PRODUCT_TYPES,
)
from utils.helpers import utc_now_iso
from utils.object_storage import put_blob_bytes


def build_preprocessor() -> ColumnTransformer:
    """Create the scikit-learn ColumnTransformer for numeric and categorical features."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = OneHotEncoder(
        categories=[list(VALID_PRODUCT_TYPES)],
        handle_unknown="ignore",
        sparse_output=False,
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, MODEL_NUMERIC_FEATURES),
            ("cat", categorical_transformer, MODEL_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def _compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> Dict[str, Any]:
    """Compute comprehensive binary classification evaluation metrics and curves."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    prec_curve, rec_curve, _ = precision_recall_curve(y_true, y_prob)

    roc_auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0
    pr_auc = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0

    # Downsample curves slightly if large so JSON/artifact stays compact
    def _sample_list(arr: np.ndarray, max_points: int = 120) -> List[float]:
        if len(arr) <= max_points:
            return [round(float(x), 5) for x in arr]
        idx = np.linspace(0, len(arr) - 1, max_points, dtype=int)
        return [round(float(arr[i]), 5) for i in idx]

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "confusion_matrix": cm.tolist(),
        "roc_curve": {"fpr": _sample_list(fpr), "tpr": _sample_list(tpr)},
        "pr_curve": {
            "precision": _sample_list(prec_curve),
            "recall": _sample_list(rec_curve),
        },
    }


def _extract_feature_importances(
    fitted_pipeline: Pipeline,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Extract transformed feature names and global importances from a fitted pipeline."""
    preprocessor: ColumnTransformer = fitted_pipeline.named_steps["preprocessor"]
    classifier = fitted_pipeline.named_steps["classifier"]

    transformed_names: List[str] = []
    for name, _, cols in preprocessor.transformers_:
        if name == "num":
            transformed_names.extend(list(cols))
        elif name == "cat":
            ohe: OneHotEncoder = preprocessor.named_transformers_["cat"]
            transformed_names.extend([f"Type_{cat}" for cat in ohe.categories_[0]])

    if hasattr(classifier, "feature_importances_"):
        raw_imp = np.asarray(classifier.feature_importances_, dtype=float)
    elif hasattr(classifier, "coef_"):
        raw_imp = np.abs(np.asarray(classifier.coef_[0], dtype=float))
    else:
        raw_imp = np.ones(len(transformed_names), dtype=float)

    total = float(np.sum(raw_imp)) or 1.0
    norm_imp = raw_imp / total

    items = [
        {
            "feature": fname,
            "importance": round(float(imp), 5),
        }
        for fname, imp in zip(transformed_names, norm_imp)
    ]
    items.sort(key=lambda d: d["importance"], reverse=True)
    return transformed_names, items


def train_and_evaluate_models(
    df: pd.DataFrame,
    models_dir: Path = MODELS_DIR,
    db: Optional[DatabaseManager] = None,
    test_size: float = 0.2,
    random_state: int = 42,
    fast_mode: bool = False,
) -> Dict[str, Any]:
    """
    Train Logistic Regression, Random Forest, and XGBoost (if installed), compare
    using stratified evaluation, calibrate the best model, train Isolation Forest,
    and persist the complete model bundle with Joblib.
    """
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    X, y = prepare_training_matrices(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    pos_count = int((y_train == 1).sum())
    neg_count = int((y_train == 0).sum())
    scale_pos_weight = float(neg_count / max(pos_count, 1))
    cv_splits = max(2, min(3, pos_count))
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)

    candidates: Dict[str, Tuple[Pipeline, Dict[str, List[Any]]]] = {}

    # 1. Baseline: Logistic Regression
    lr_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=random_state,
                ),
            ),
        ]
    )
    lr_grid = {"classifier__C": [1.0]} if fast_mode else {"classifier__C": [0.1, 1.0, 10.0]}
    candidates["Logistic Regression"] = (lr_pipe, lr_grid)

    # 2. Random Forest Classifier
    rf_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(
                    class_weight="balanced_subsample",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf_grid = (
        {"classifier__n_estimators": [80], "classifier__max_depth": [10]}
        if fast_mode
        else {
            "classifier__n_estimators": [150, 250],
            "classifier__max_depth": [10, 16, None],
            "classifier__min_samples_leaf": [1, 3],
        }
    )
    candidates["Random Forest"] = (rf_pipe, rf_grid)

    # 3. XGBoost Classifier (if installed)
    if XGBOOST_AVAILABLE and XGBClassifier is not None:
        xgb_pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    XGBClassifier(
                        scale_pos_weight=scale_pos_weight,
                        eval_metric="logloss",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        xgb_grid = (
            {"classifier__n_estimators": [80], "classifier__max_depth": [4], "classifier__learning_rate": [0.1]}
            if fast_mode
            else {
                "classifier__n_estimators": [150, 250],
                "classifier__max_depth": [4, 6],
                "classifier__learning_rate": [0.05, 0.1],
            }
        )
        candidates["XGBoost"] = (xgb_pipe, xgb_grid)

    comparison_results: Dict[str, Dict[str, Any]] = {}
    best_model_name = ""
    best_pipeline: Optional[Pipeline] = None
    best_params: Dict[str, Any] = {}
    best_score_tuple = (-1.0, -1.0)

    for model_name, (pipe, param_grid) in candidates.items():
        search = GridSearchCV(
            estimator=pipe,
            param_grid=param_grid,
            scoring="average_precision",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train)
        fitted_pipe: Pipeline = search.best_estimator_

        y_prob = fitted_pipe.predict_proba(X_test)[:, 1]
        y_pred = fitted_pipe.predict(X_test)
        metrics = _compute_metrics(y_test.to_numpy(), y_pred, y_prob)
        metrics["best_params"] = search.best_params_
        metrics["cv_pr_auc"] = round(float(search.best_score_), 4)
        comparison_results[model_name] = metrics

        score_tuple = (metrics["pr_auc"], metrics["f1_score"])
        if score_tuple > best_score_tuple:
            best_score_tuple = score_tuple
            best_model_name = model_name
            best_pipeline = fitted_pipe
            best_params = search.best_params_

    assert best_pipeline is not None

    # Probability Calibration on training set (using sigmoid / Platt scaling)
    if pos_count >= 3:
        calibrated_model = CalibratedClassifierCV(
            estimator=clone(best_pipeline),
            method="sigmoid",
            cv=cv_splits,
        )
        calibrated_model.fit(X_train, y_train)
        y_prob_cal = calibrated_model.predict_proba(X_test)[:, 1]
        y_pred_cal = (y_prob_cal >= 0.5).astype(int)
        final_metrics = _compute_metrics(y_test.to_numpy(), y_pred_cal, y_prob_cal)
        is_calibrated = True
        deployed_predictor: Any = calibrated_model
    else:
        final_metrics = dict(comparison_results[best_model_name])
        is_calibrated = False
        deployed_predictor = best_pipeline

    transformed_names, feature_importances = _extract_feature_importances(best_pipeline)

    # Fit Isolation Forest anomaly detector on training features
    anomaly_bundle = train_anomaly_detector(X_train, random_state=random_state)

    # Training feature statistics for local fallback explanations & drift check
    numeric_stats = {
        col: {
            "mean": float(X_train[col].mean()),
            "std": float(max(X_train[col].std(), 1e-6)),
        }
        for col in MODEL_NUMERIC_FEATURES
    }

    # Build background sample for SHAP explainability (compact subset)
    bg_size = min(100, len(X_train))
    shap_background = X_train.sample(n=bg_size, random_state=random_state).copy()

    trained_at = utc_now_iso()
    version_tag = datetime.now(timezone.utc).strftime("v%Y%m%d_%H%M%S")
    model_filename = f"model_{version_tag}.joblib"
    versioned_path = models_dir / model_filename
    active_path = models_dir / "active_model.joblib"

    selection_rationale = (
        f"{best_model_name} was selected because it achieved the highest test PR-AUC "
        f"({comparison_results[best_model_name]['pr_auc']:.4f}) among evaluated candidates "
        f"under severe class imbalance ({y.mean() * 100:.2f}% failure rate). "
        "PR-AUC prioritizes accurate failure detection while limiting false alarms."
    )

    training_config = {
        "test_size": test_size,
        "random_state": random_state,
        "cv_splits": cv_splits,
        "imbalance_handling": "class_weight / scale_pos_weight + stratified split",
        "probability_calibration": "CalibratedClassifierCV (sigmoid)" if is_calibrated else "None",
        "best_params": best_params,
        "xgboost_available": XGBOOST_AVAILABLE,
    }

    artifact_bundle: Dict[str, Any] = {
        "model_version": version_tag,
        "model_name": best_model_name,
        "trained_at": trained_at,
        "training_records": int(len(X_train)),
        "testing_records": int(len(X_test)),
        "class_balance": {
            "train_total": int(len(y_train)),
            "train_failures": pos_count,
            "test_total": int(len(y_test)),
            "test_failures": int((y_test == 1).sum()),
        },
        "feature_names": list(ALL_MODEL_FEATURES),
        "transformed_feature_names": transformed_names,
        "base_pipeline": best_pipeline,
        "calibrated_model": deployed_predictor,
        "is_calibrated": is_calibrated,
        "metrics": final_metrics,
        "model_comparison": comparison_results,
        "feature_importances": feature_importances,
        "numeric_stats": numeric_stats,
        "shap_background": shap_background,
        "anomaly_bundle": anomaly_bundle,
        "training_config": training_config,
        "selection_rationale": selection_rationale,
    }

    joblib.dump(artifact_bundle, versioned_path)
    joblib.dump(artifact_bundle, active_path)
    version_blob_path = f"models/{model_filename}"
    persisted_version_path = put_blob_bytes(
        version_blob_path,
        versioned_path.read_bytes(),
        "application/octet-stream",
    )
    put_blob_bytes(
        "models/active_model.joblib",
        active_path.read_bytes(),
        "application/octet-stream",
    )

    if db is not None:
        db.register_model_version(
            model_version=version_tag,
            model_name=best_model_name,
            trained_at=trained_at,
            training_records=int(len(X_train)),
            testing_records=int(len(X_test)),
            metrics=final_metrics,
            feature_names=list(ALL_MODEL_FEATURES),
            config=training_config,
            artifact_path=persisted_version_path or str(versioned_path),
            set_active=True,
        )

    return artifact_bundle
