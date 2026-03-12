"""
ML model definitions for patient-trial eligibility prediction.
Supports Logistic Regression, Random Forest, Gradient Boosting, and XGBoost.
"""
import pickle
from pathlib import Path
from typing import Dict, List
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.base import BaseEstimator
import logging

logger = logging.getLogger(__name__)

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    logger.info("XGBoost not installed; using GradientBoostingClassifier as substitute")


def get_model(model_name: str, **kwargs) -> BaseEstimator:
    """Factory: return a fresh sklearn/XGBoost estimator by name."""
    rs = kwargs.get("random_state", 42)
    n_est = kwargs.get("n_estimators", 200)
    depth = kwargs.get("max_depth", 10)
    lr = kwargs.get("learning_rate", 0.1)

    models: Dict[str, BaseEstimator] = {
        "logistic_regression": LogisticRegression(
            C=kwargs.get("C", 1.0),
            max_iter=kwargs.get("max_iter", 1000),
            random_state=rs,
            class_weight="balanced",
            solver="lbfgs",
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=n_est,
            max_depth=depth,
            min_samples_leaf=kwargs.get("min_samples_leaf", 5),
            random_state=rs,
            class_weight="balanced",
            n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=n_est,
            max_depth=min(depth, 6),
            learning_rate=lr,
            random_state=rs,
        ),
    }

    if HAS_XGBOOST:
        models["xgboost"] = XGBClassifier(
            n_estimators=n_est,
            max_depth=min(depth, 6),
            learning_rate=lr,
            random_state=rs,
            eval_metric="logloss",
            verbosity=0,
            use_label_encoder=False,
        )

    if model_name not in models:
        raise ValueError(
            f"Unknown model '{model_name}'. Available: {list(models.keys())}"
        )
    return models[model_name]


def get_all_model_names() -> List[str]:
    """Return all available model names."""
    names = ["logistic_regression", "random_forest", "gradient_boosting"]
    if HAS_XGBOOST:
        names.append("xgboost")
    return names


def save_model(model: BaseEstimator, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    logger.info(f"Model saved → {path}")


def load_model(path: str) -> BaseEstimator:
    with open(path, "rb") as f:
        model = pickle.load(f)
    logger.info(f"Model loaded ← {path}")
    return model
