"""
Feature engineering for patient-trial matching.
Creates numeric feature vectors from patient records and trial requirements.
"""
import json
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
import logging

logger = logging.getLogger(__name__)

ALL_CONDITIONS = [
    "Type 2 Diabetes", "Hypertension", "Heart Failure", "COPD",
    "Breast Cancer", "Lung Cancer", "Colorectal Cancer", "Prostate Cancer",
    "Alzheimer's Disease", "Parkinson's Disease", "Multiple Sclerosis",
    "Rheumatoid Arthritis", "Osteoporosis", "Chronic Kidney Disease",
    "HIV/AIDS", "Hepatitis C", "Depression", "Anxiety Disorder",
    "Schizophrenia", "Bipolar Disorder", "Asthma", "Atrial Fibrillation",
    "Stroke", "Obesity", "Non-alcoholic Fatty Liver Disease",
]

PHASE_MAP = {
    "Phase 1": 1, "Phase 2": 2, "Phase 3": 3, "Phase 4": 4, "N/A": 0,
    # API raw codes (normalised in trial_parser, but kept here as safety net)
    "PHASE1": 1, "PHASE2": 2, "PHASE3": 3, "PHASE4": 4,
    "EARLY_PHASE1": 1, "NA": 0,
}
GENDER_MAP = {
    "ALL": 0, "MALE": 1, "FEMALE": 2,
    "M": 1, "F": 2,
    # Raw API values
    "All": 0, "Male": 1, "Female": 2,
}
SMOKING_MAP = {"Never": 0, "Former": 1, "Current": 2}
LAB_NAMES = ["HbA1c", "eGFR", "hemoglobin", "platelet_count", "ALT", "creatinine", "PSA", "BMI"]


def _safe_list(val) -> List:
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        try:
            result = json.loads(val)
            return result if isinstance(result, list) else [result]
        except Exception:
            return [val] if val else []
    return []


def _safe_float(val, default: float = 0.0) -> float:
    try:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return default
        return float(val)
    except Exception:
        return default


def build_patient_features(patient: Dict) -> np.ndarray:
    """Build a fixed-length feature vector for a single patient (37 features)."""
    features = []

    # Demographic features (5)
    features.append(_safe_float(patient.get("age"), 50) / 100.0)
    features.append(_safe_float(patient.get("bmi"), 25) / 50.0)
    features.append(GENDER_MAP.get(str(patient.get("gender", "M")), 0) / 2.0)
    features.append(_safe_float(patient.get("ecog_status"), 0) / 4.0)
    features.append(SMOKING_MAP.get(str(patient.get("smoking_status", "Never")), 0) / 2.0)

    # Lab values (7 + PSA)
    features.append(min(_safe_float(patient.get("lab_HbA1c"), 5.5), 15.0) / 15.0)
    features.append(min(_safe_float(patient.get("lab_eGFR"), 90), 130.0) / 130.0)
    features.append(min(_safe_float(patient.get("lab_hemoglobin"), 13.0), 20.0) / 20.0)
    features.append(min(_safe_float(patient.get("lab_platelet_count"), 250), 800.0) / 800.0)
    features.append(min(_safe_float(patient.get("lab_ALT"), 35), 300.0) / 300.0)
    features.append(min(_safe_float(patient.get("lab_creatinine"), 0.9), 10.0) / 10.0)
    psa = patient.get("lab_PSA")
    features.append(
        min(_safe_float(psa, 0.0), 100.0) / 100.0 if psa is not None else 0.0
    )

    # Condition one-hot (25)
    all_patient_conditions = (
        _safe_list(patient.get("diagnoses", []))
        + _safe_list(patient.get("comorbidities", []))
    )
    for cond in ALL_CONDITIONS:
        features.append(
            1.0
            if any(
                cond.lower() in c.lower() or c.lower() in cond.lower()
                for c in all_patient_conditions
            )
            else 0.0
        )

    return np.array(features, dtype=np.float32)  # 37 features


def build_trial_features(trial: Dict) -> np.ndarray:
    """Build a fixed-length feature vector for a single trial (38 features)."""
    features = []

    # Age requirements (3)
    min_age = _safe_float(trial.get("min_age"), 18) / 100.0
    max_age = _safe_float(trial.get("max_age"), 99) / 100.0
    features.append(min_age)
    features.append(max_age)
    features.append(max_age - min_age)

    # Gender (1)
    features.append(GENDER_MAP.get(str(trial.get("gender", "ALL")), 0) / 2.0)

    # Phase (1)
    features.append(PHASE_MAP.get(str(trial.get("phase", "N/A")), 0) / 4.0)

    # Required lab one-hot (8)
    lab_req_vec = [0.0] * len(LAB_NAMES)
    req = trial.get("required_lab")
    if req and req in LAB_NAMES:
        lab_req_vec[LAB_NAMES.index(req)] = 1.0
    features.extend(lab_req_vec)

    # Condition one-hot (25)
    t_conditions = _safe_list(trial.get("conditions", []))
    for cond in ALL_CONDITIONS:
        features.append(
            1.0
            if any(
                cond.lower() in tc.lower() or tc.lower() in cond.lower()
                for tc in t_conditions
            )
            else 0.0
        )

    return np.array(features, dtype=np.float32)  # 38 features


def build_combined_features(
    patient: Dict, trial: Dict, include_interaction: bool = True
) -> np.ndarray:
    """
    Concatenate patient + trial + interaction features.
    Total: 37 + 38 + 3 = 78 features.
    """
    p_feat = build_patient_features(patient)
    t_feat = build_trial_features(trial)

    if include_interaction:
        age_norm = _safe_float(patient.get("age"), 50) / 100.0
        min_age_norm = _safe_float(trial.get("min_age"), 18) / 100.0
        max_age_norm = _safe_float(trial.get("max_age"), 99) / 100.0
        age_in_range = float(min_age_norm <= age_norm <= max_age_norm)

        p_gender = str(patient.get("gender", "M"))
        t_gender = str(trial.get("gender", "ALL"))
        gender_match = float(
            t_gender == "ALL"
            or (t_gender == "MALE" and p_gender == "M")
            or (t_gender == "FEMALE" and p_gender == "F")
        )

        p_conds = (
            _safe_list(patient.get("diagnoses", []))
            + _safe_list(patient.get("comorbidities", []))
        )
        t_conds = _safe_list(trial.get("conditions", []))
        overlap = sum(
            1
            for tc in t_conds
            if any(
                tc.lower() in pc.lower() or pc.lower() in tc.lower()
                for pc in p_conds
            )
        )
        condition_overlap = float(overlap) / max(len(t_conds), 1)

        interaction = np.array(
            [age_in_range, gender_match, condition_overlap], dtype=np.float32
        )
        return np.concatenate([p_feat, t_feat, interaction])

    return np.concatenate([p_feat, t_feat])


def build_feature_matrix(
    pairs_df: pd.DataFrame,
    patients_df: pd.DataFrame,
    trials_df: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build full feature matrix X and label vector y from pairs dataframe."""
    patients_lookup = {
        str(row["patient_id"]): row.to_dict() for _, row in patients_df.iterrows()
    }
    trials_lookup = {
        str(row["trial_id"]): row.to_dict() for _, row in trials_df.iterrows()
    }

    X_list, y_list = [], []
    for _, pair in pairs_df.iterrows():
        patient = patients_lookup.get(str(pair["patient_id"]))
        trial = trials_lookup.get(str(pair["trial_id"]))
        if patient is None or trial is None:
            continue
        X_list.append(build_combined_features(patient, trial))
        y_list.append(int(pair["eligible"]))

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int32)
    logger.info(
        f"Feature matrix: {X.shape} | "
        f"Positive: {y.sum()} / {len(y)} ({y.mean():.1%})"
    )
    return X, y


def get_feature_names() -> List[str]:
    """Return human-readable names for all 78 features."""
    names = [
        "patient_age_norm", "patient_bmi_norm", "patient_gender",
        "patient_ecog", "patient_smoking",
        "lab_HbA1c", "lab_eGFR", "lab_hemoglobin", "lab_platelet_count",
        "lab_ALT", "lab_creatinine", "lab_PSA",
    ]
    for cond in ALL_CONDITIONS:
        safe = cond.replace(" ", "_").replace("/", "_").replace("'", "").replace(",", "")
        names.append(f"patient_has_{safe}")

    names += ["trial_min_age", "trial_max_age", "trial_age_range", "trial_gender", "trial_phase"]
    for lab in LAB_NAMES:
        names.append(f"trial_req_lab_{lab}")
    for cond in ALL_CONDITIONS:
        safe = cond.replace(" ", "_").replace("/", "_").replace("'", "").replace(",", "")
        names.append(f"trial_cond_{safe}")

    names += ["interact_age_in_range", "interact_gender_match", "interact_condition_overlap"]
    return names
