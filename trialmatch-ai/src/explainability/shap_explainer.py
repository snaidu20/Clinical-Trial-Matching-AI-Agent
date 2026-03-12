"""
SHAP-based explainability for patient-trial eligibility predictions.
"""
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)


class TrialMatchExplainer:
    """
    Wraps a fitted sklearn Pipeline to produce SHAP feature importances.
    Falls back to model's built-in feature_importances_ / coef_ if SHAP is unavailable.
    """

    def __init__(self, model, feature_names: List[str]):
        self.model = model
        self.feature_names = feature_names
        self.explainer = None
        self._init_explainer()

    # ------------------------------------------------------------------

    def _get_estimator(self):
        if hasattr(self.model, "named_steps"):
            return self.model.named_steps.get("model", self.model)
        return self.model

    def _transform(self, features: np.ndarray) -> np.ndarray:
        if hasattr(self.model, "named_steps") and "scaler" in self.model.named_steps:
            return self.model.named_steps["scaler"].transform(features)
        return features

    def _init_explainer(self):
        try:
            import shap
            estimator = self._get_estimator()
            name = type(estimator).__name__
            if any(k in name for k in ["Forest", "Boost", "XGB", "Tree"]):
                self.explainer = shap.TreeExplainer(estimator)
                logger.info(f"SHAP TreeExplainer ready for {name}")
            else:
                bg = np.zeros((1, len(self.feature_names)))
                self.explainer = shap.LinearExplainer(
                    estimator, shap.maskers.Independent(bg)
                )
                logger.info(f"SHAP LinearExplainer ready for {name}")
        except ImportError:
            logger.warning("SHAP not installed — using fallback importance")
        except Exception as e:
            logger.warning(f"SHAP init failed ({e}) — using fallback importance")

    # ------------------------------------------------------------------

    def explain_prediction(
        self, features: np.ndarray, top_k: int = 10
    ) -> Dict:
        """Return top-k feature importances for a single prediction."""
        features = features.reshape(1, -1)

        if self.explainer is not None:
            try:
                import shap
                transformed = self._transform(features)
                raw = self.explainer.shap_values(transformed)

                # raw can be list (binary clf) or ndarray
                if isinstance(raw, list):
                    vals = raw[1][0] if len(raw) > 1 else raw[0][0]
                elif raw.ndim == 3:          # (1, n_feat, 2) for some versions
                    vals = raw[0, :, 1]
                elif raw.ndim == 2:
                    vals = raw[0]
                else:
                    vals = raw

                importance = dict(zip(self.feature_names, vals.tolist()))
                sorted_imp = dict(
                    sorted(importance.items(), key=lambda kv: abs(kv[1]), reverse=True)[
                        :top_k
                    ]
                )
                return {
                    "method": "shap",
                    "feature_importances": sorted_imp,
                    "top_positive_factors": {k: v for k, v in sorted_imp.items() if v > 0},
                    "top_negative_factors": {k: v for k, v in sorted_imp.items() if v < 0},
                }
            except Exception as e:
                logger.warning(f"SHAP explanation failed ({e}) — using fallback")

        return self._fallback_importance(top_k)

    def _fallback_importance(self, top_k: int = 10) -> Dict:
        """Use model's built-in importance or uniform weights as fallback."""
        estimator = self._get_estimator()
        try:
            if hasattr(estimator, "feature_importances_"):
                vals = estimator.feature_importances_
            elif hasattr(estimator, "coef_"):
                vals = np.abs(estimator.coef_[0])
            else:
                vals = np.ones(len(self.feature_names))

            importance = dict(zip(self.feature_names, vals.tolist()))
            sorted_imp = dict(
                sorted(importance.items(), key=lambda kv: abs(kv[1]), reverse=True)[
                    :top_k
                ]
            )
            return {
                "method": "model_importance",
                "feature_importances": sorted_imp,
                "top_positive_factors": sorted_imp,
                "top_negative_factors": {},
            }
        except Exception as e:
            logger.warning(f"Fallback importance failed: {e}")
            return {
                "method": "none",
                "feature_importances": {},
                "top_positive_factors": {},
                "top_negative_factors": {},
            }

    def plot_feature_importance(
        self,
        importances: Dict,
        title: str = "Feature Importances",
        save_path: Optional[str] = None,
    ):
        """Horizontal bar chart of feature importances. Returns fig or saved path."""
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            names = list(importances.keys())[:15]
            values = [importances[n] for n in names]
            colors = ["#1565C0" if v >= 0 else "#C62828" for v in values]

            fig, ax = plt.subplots(figsize=(10, 6))
            ax.barh(range(len(names)), values, color=colors, alpha=0.85)
            ax.set_yticks(range(len(names)))
            ax.set_yticklabels(names, fontsize=9)
            ax.set_xlabel("SHAP value / importance")
            ax.set_title(title)
            ax.axvline(0, color="black", linewidth=0.6)
            plt.tight_layout()

            if save_path:
                plt.savefig(save_path, dpi=150, bbox_inches="tight")
                plt.close(fig)
                return save_path
            return fig
        except Exception as e:
            logger.warning(f"Plot failed: {e}")
            return None
