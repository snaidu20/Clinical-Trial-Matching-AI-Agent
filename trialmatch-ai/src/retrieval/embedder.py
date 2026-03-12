"""
Text embedding for clinical trials and patient records.
Uses sentence-transformers with TF-IDF fallback.
"""
import json
import numpy as np
import pandas as pd
from typing import List, Dict
import logging

logger = logging.getLogger(__name__)


class TrialEmbedder:
    """
    Embeds text using sentence-transformers/all-MiniLM-L6-v2 (384-dim).
    Falls back to TF-IDF (512-dim) if sentence-transformers is unavailable.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None
        self._tfidf = None
        self._load_model()

    def _load_model(self):
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.model_name)
            logger.info(f"Loaded sentence-transformer: {self.model_name}")
        except ImportError:
            logger.warning("sentence-transformers not installed — using TF-IDF fallback")
        except Exception as e:
            logger.warning(f"Could not load sentence-transformer: {e} — using TF-IDF fallback")

    # ------------------------------------------------------------------
    # Text construction helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _safe_list(val) -> List[str]:
        if isinstance(val, list):
            return [str(v) for v in val]
        if isinstance(val, str):
            try:
                r = json.loads(val)
                return [str(x) for x in r] if isinstance(r, list) else [val]
            except Exception:
                return [val] if val else []
        return []

    def build_trial_text(self, trial: Dict) -> str:
        """Rich text representation of a clinical trial."""
        parts = []
        if trial.get("title"):
            parts.append(f"Title: {trial['title']}")
        conditions = self._safe_list(trial.get("conditions", []))
        if conditions:
            parts.append(f"Conditions: {', '.join(conditions)}")
        interventions = self._safe_list(trial.get("interventions", []))
        if interventions:
            parts.append(f"Interventions: {', '.join(interventions)}")
        if trial.get("phase"):
            parts.append(f"Phase: {trial['phase']}")
        if trial.get("brief_summary"):
            parts.append(f"Summary: {str(trial['brief_summary'])[:300]}")
        if trial.get("eligibility_text"):
            parts.append(f"Eligibility: {str(trial['eligibility_text'])[:300]}")
        return " | ".join(parts)

    def build_patient_text(self, patient: Dict) -> str:
        """Text representation of a patient record."""
        parts = [
            f"Age: {patient.get('age', 'unknown')}",
            f"Gender: {patient.get('gender', 'unknown')}",
            f"BMI: {patient.get('bmi', 'unknown')}",
        ]
        diagnoses = self._safe_list(patient.get("diagnoses", []))
        if diagnoses:
            parts.append(f"Diagnoses: {', '.join(diagnoses)}")
        comorbidities = self._safe_list(patient.get("comorbidities", []))
        if comorbidities:
            parts.append(f"Comorbidities: {', '.join(comorbidities)}")

        lab_pairs = []
        for field in ["lab_HbA1c", "lab_eGFR", "lab_hemoglobin", "lab_creatinine"]:
            val = patient.get(field)
            if val is not None:
                lab_pairs.append(f"{field.replace('lab_', '')}: {val}")
        if lab_pairs:
            parts.append(f"Labs: {', '.join(lab_pairs)}")

        return " | ".join(parts)

    # ------------------------------------------------------------------
    # Embedding methods
    # ------------------------------------------------------------------

    def embed_texts(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        """Embed a list of text strings into dense vectors."""
        if self.model is not None:
            embs = self.model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=len(texts) > 100,
                normalize_embeddings=True,
            )
            return embs.astype(np.float32)
        return self._tfidf_embed(texts)

    def _tfidf_embed(self, texts: List[str]) -> np.ndarray:
        """TF-IDF fallback embedder (fits lazily on first call)."""
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import normalize

        if self._tfidf is None:
            self._tfidf = TfidfVectorizer(max_features=512, ngram_range=(1, 2))
            mat = self._tfidf.fit_transform(texts).toarray()
        else:
            mat = self._tfidf.transform(texts).toarray()
        return normalize(mat).astype(np.float32)

    def embed_trials(self, trials_df: pd.DataFrame) -> np.ndarray:
        """Embed all trials in a DataFrame."""
        texts = [self.build_trial_text(row) for _, row in trials_df.iterrows()]
        logger.info(f"Embedding {len(texts)} trials …")
        return self.embed_texts(texts)

    def embed_patient(self, patient: Dict) -> np.ndarray:
        """Embed a single patient record."""
        return self.embed_texts([self.build_patient_text(patient)])[0]
