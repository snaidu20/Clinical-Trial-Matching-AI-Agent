"""
Model training and evaluation pipeline for TrialMatchAI.
"""
import numpy as np
import pandas as pd
from typing import Dict, Tuple, Any
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    classification_report,
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import logging

from src.ml_models.eligibility_model import get_model, get_all_model_names, save_model

logger = logging.getLogger(__name__)


def build_pipeline(model_name: str, **model_kwargs) -> Pipeline:
    """Wrap model in a sklearn Pipeline (with scaler for LR)."""
    base = get_model(model_name, **model_kwargs)
    steps = []
    if model_name == "logistic_regression":
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", base))
    return Pipeline(steps)


def train_and_evaluate(
    X: np.ndarray,
    y: np.ndarray,
    model_name: str = "random_forest",
    test_size: float = 0.2,
    random_state: int = 42,
    models_dir: str = "models",
    **model_kwargs,
) -> Tuple[Dict, Any, np.ndarray, np.ndarray]:
    """
    Train a single model and evaluate on a held-out test set.

    Returns:
        metrics dict, fitted pipeline, X_test, y_test
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    pipeline = build_pipeline(model_name, random_state=random_state, **model_kwargs)
    logger.info(f"Training {model_name} on {len(X_train)} samples …")
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "model_name": model_name,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "avg_precision": round(float(average_precision_score(y_test, y_prob)), 4),
    }

    logger.info(f"{model_name}: {metrics}")
    logger.debug("\n" + classification_report(y_test, y_pred, zero_division=0))

    model_path = f"{models_dir}/{model_name}.pkl"
    save_model(pipeline, model_path)
    metrics["model_path"] = model_path

    return metrics, pipeline, X_test, y_test


def compare_all_models(
    X: np.ndarray,
    y: np.ndarray,
    models_dir: str = "models",
    random_state: int = 42,
) -> pd.DataFrame:
    """Train and compare all available models. Returns a summary DataFrame."""
    results = []
    for name in get_all_model_names():
        try:
            metrics, _, _, _ = train_and_evaluate(
                X, y,
                model_name=name,
                models_dir=models_dir,
                random_state=random_state,
            )
            results.append(metrics)
        except Exception as e:
            logger.error(f"Failed to train {name}: {e}")

    df = pd.DataFrame(results)
    logger.info("\nModel Comparison:\n" + df.to_string(index=False))
    return df
