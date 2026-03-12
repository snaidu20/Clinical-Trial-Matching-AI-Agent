"""
Trial ranker: combines ML eligibility score with FAISS retrieval score.
"""
import numpy as np
from typing import List, Dict, Optional
import logging

logger = logging.getLogger(__name__)


class TrialRanker:
    """
    Ranks candidate trials for a patient by combining:
      - ML eligibility probability (from a trained sklearn pipeline)
      - Semantic retrieval score (from FAISS inner-product similarity)
    """

    def __init__(self, ml_model=None, retrieval_weight: float = 0.3):
        """
        Args:
            ml_model: A fitted sklearn Pipeline with predict_proba.
            retrieval_weight: Weight in [0,1] given to the retrieval score.
                              The ML score receives weight (1 - retrieval_weight).
        """
        self.ml_model = ml_model
        self.retrieval_weight = retrieval_weight

    def _score_trial(self, patient: Dict, trial: Dict) -> float:
        """Compute ML eligibility probability for one patient-trial pair."""
        if self.ml_model is None:
            return 0.5
        from src.feature_engineering.feature_builder import build_combined_features
        try:
            features = build_combined_features(patient, trial)
            prob = float(self.ml_model.predict_proba(features.reshape(1, -1))[0][1])
            return prob
        except Exception as e:
            logger.warning(f"ML scoring failed for {trial.get('trial_id')}: {e}")
            return 0.5

    def rank_trials(
        self,
        patient: Dict,
        candidate_trials: List[Dict],
        top_k: int = 10,
    ) -> List[Dict]:
        """
        Score and rank candidate trials for a patient.

        Returns a list of trial dicts (with added score fields) sorted descending
        by combined_score, truncated to top_k.
        """
        if not candidate_trials:
            return []

        ranked = []
        for trial in candidate_trials:
            t = dict(trial)
            t["eligibility_score"] = self._score_trial(patient, trial)
            t["retrieval_score"] = float(trial.get("retrieval_score", 0.5))
            t["combined_score"] = (
                (1.0 - self.retrieval_weight) * t["eligibility_score"]
                + self.retrieval_weight * t["retrieval_score"]
            )
            ranked.append(t)

        ranked.sort(key=lambda x: x["combined_score"], reverse=True)
        return ranked[:top_k]

    def predict_batch(
        self, patients: List[Dict], trials: List[Dict]
    ) -> np.ndarray:
        """Predict eligibility probabilities for a batch of patient-trial pairs."""
        if self.ml_model is None:
            return np.full(len(patients), 0.5, dtype=np.float32)

        from src.feature_engineering.feature_builder import build_combined_features
        X = np.array(
            [build_combined_features(p, t) for p, t in zip(patients, trials)],
            dtype=np.float32,
        )
        return self.ml_model.predict_proba(X)[:, 1]
