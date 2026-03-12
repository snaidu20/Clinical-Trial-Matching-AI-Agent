"""Data loading and preprocessing pipeline for TrialMatchAI."""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple
import logging

logger = logging.getLogger(__name__)


def load_all_data(
    n_trials: int = 500, n_patients: int = 1000
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load all data, generating synthetic data if none exists."""
    from config import TRIALS_DIR, PATIENTS_DIR
    from src.data_processing.trial_parser import load_or_generate_trials
    from src.data_processing.patient_generator import load_or_generate_patients

    trials_df = load_or_generate_trials(TRIALS_DIR, n_synthetic=n_trials)
    patients_df = load_or_generate_patients(PATIENTS_DIR, n=n_patients)
    logger.info(f"Loaded {len(trials_df)} trials and {len(patients_df)} patients")
    return trials_df, patients_df


def _safe_list(val):
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        try:
            result = json.loads(val)
            return result if isinstance(result, list) else [result]
        except Exception:
            return [val] if val else []
    return []


def check_eligibility(patient: pd.Series, trial: pd.Series) -> bool:
    """Rule-based eligibility check used to generate pseudo-labels."""
    # Age
    _min = trial.get("min_age")
    _max = trial.get("max_age")
    min_age = 18 if _min is None or (isinstance(_min, float) and np.isnan(_min)) else int(_min)
    max_age = 99 if _max is None or (isinstance(_max, float) and np.isnan(_max)) else int(_max)
    if not (min_age <= int(patient["age"]) <= max_age):
        return False

    # Gender
    gender = str(trial.get("gender", "ALL"))
    p_gender = str(patient.get("gender", "M"))
    if gender == "MALE" and p_gender != "M":
        return False
    if gender == "FEMALE" and p_gender != "F":
        return False

    # Condition overlap
    trial_conditions = _safe_list(trial.get("conditions", []))
    patient_diagnoses = _safe_list(patient.get("diagnoses", []))

    has_match = any(
        any(
            tc.lower() in pd_diag.lower() or pd_diag.lower() in tc.lower()
            for pd_diag in patient_diagnoses
        )
        for tc in trial_conditions
    )
    if not has_match:
        return False

    # Lab check
    required_lab = trial.get("required_lab")
    if required_lab and pd.notna(required_lab):
        lab_col = f"lab_{required_lab}"
        lab_val = patient.get(lab_col)
        if lab_val is not None and not pd.isna(lab_val):
            lab_min = float(trial.get("lab_min") or 0)
            lab_max = float(trial.get("lab_max") or 999)
            if not (lab_min <= float(lab_val) <= lab_max):
                return False

    # eGFR hard exclusion
    egfr = patient.get("lab_eGFR", 90)
    if egfr is not None and not pd.isna(egfr) and float(egfr) < 15:
        return False

    return True


def generate_eligibility_labels(
    patients_df: pd.DataFrame,
    trials_df: pd.DataFrame,
    n_pairs: int = 10000,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate patient-trial pairs with rule-based eligibility pseudo-labels."""
    np.random.seed(seed)
    patient_indices = np.random.randint(0, len(patients_df), n_pairs)
    trial_indices = np.random.randint(0, len(trials_df), n_pairs)

    pairs = []
    for p_idx, t_idx in zip(patient_indices, trial_indices):
        patient = patients_df.iloc[p_idx]
        trial = trials_df.iloc[t_idx]
        eligible = check_eligibility(patient, trial)
        pairs.append(
            {
                "patient_id": patient["patient_id"],
                "trial_id": trial["trial_id"],
                "patient_idx": int(p_idx),
                "trial_idx": int(t_idx),
                "eligible": int(eligible),
            }
        )

    df = pd.DataFrame(pairs)
    pos_rate = df["eligible"].mean()
    logger.info(
        f"Generated {len(df)} pairs: {df['eligible'].sum()} positive "
        f"({pos_rate:.1%} positive rate)"
    )
    return df
