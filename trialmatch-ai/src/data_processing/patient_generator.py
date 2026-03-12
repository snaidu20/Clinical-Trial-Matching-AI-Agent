"""
Synthetic patient record generator.
Generates realistic patient records with medical features compatible with MIMIC-IV schema.
"""
import json
import random
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict
import logging

logger = logging.getLogger(__name__)

DIAGNOSIS_POOL = [
    "Type 2 Diabetes", "Hypertension", "Heart Failure", "COPD",
    "Breast Cancer", "Lung Cancer", "Colorectal Cancer", "Prostate Cancer",
    "Alzheimer's Disease", "Parkinson's Disease", "Multiple Sclerosis",
    "Rheumatoid Arthritis", "Osteoporosis", "Chronic Kidney Disease",
    "HIV/AIDS", "Hepatitis C", "Depression", "Anxiety Disorder",
    "Schizophrenia", "Bipolar Disorder", "Asthma", "Atrial Fibrillation",
    "Stroke", "Obesity", "Non-alcoholic Fatty Liver Disease",
]

COMORBIDITY_POOL = [
    "Hypertension", "Type 2 Diabetes", "Obesity", "Hyperlipidemia",
    "Atrial Fibrillation", "Chronic Kidney Disease", "Asthma",
    "Depression", "Osteoporosis", "Sleep Apnea",
]


def generate_patient(patient_id: int, seed: int = None) -> Dict:
    """Generate a single synthetic patient record with realistic lab correlations."""
    if seed is not None:
        random.seed(seed + patient_id)
        np.random.seed(seed + patient_id)

    age = int(np.random.normal(60, 15))
    age = max(18, min(95, age))

    gender = random.choice(["M", "F"])
    height_cm = np.random.normal(170 if gender == "M" else 162, 8)
    weight_kg = np.random.normal(80 if gender == "M" else 68, 15)
    bmi = round(weight_kg / (height_cm / 100) ** 2, 1)
    bmi = max(15.0, min(55.0, bmi))

    n_diagnoses = random.randint(1, 3)
    diagnoses = random.sample(DIAGNOSIS_POOL, n_diagnoses)

    n_comorbidities = random.randint(0, 4)
    available = [c for c in COMORBIDITY_POOL if c not in diagnoses]
    comorbidities = random.sample(available, min(n_comorbidities, len(available)))

    has_diabetes = "Type 2 Diabetes" in diagnoses or "Type 2 Diabetes" in comorbidities
    has_ckd = "Chronic Kidney Disease" in diagnoses or "Chronic Kidney Disease" in comorbidities
    has_cancer = any(
        c in diagnoses
        for c in ["Breast Cancer", "Lung Cancer", "Colorectal Cancer", "Prostate Cancer"]
    )

    hba1c = round(np.random.normal(8.5 if has_diabetes else 5.5, 1.0), 1)
    hba1c = max(4.0, min(15.0, hba1c))

    egfr = round(np.random.normal(35 if has_ckd else 85, 20))
    egfr = max(5, min(130, egfr))

    hemoglobin = round(
        np.random.normal(
            11.5 if has_cancer else (13.5 if gender == "M" else 12.5), 1.5
        ),
        1,
    )
    hemoglobin = max(6.0, min(20.0, hemoglobin))

    platelet_count = round(np.random.normal(250, 80))
    platelet_count = max(20, min(800, platelet_count))

    alt = round(np.random.normal(35, 20))
    alt = max(5, min(300, alt))

    creatinine = round(np.random.normal(2.0 if has_ckd else 0.9, 0.5), 2)
    creatinine = max(0.4, min(10.0, creatinine))

    psa = None
    if gender == "M":
        psa = round(
            np.random.normal(15 if "Prostate Cancer" in diagnoses else 2, 5), 2
        )
        psa = max(0.0, min(100.0, psa))

    smoking_status = random.choice(["Never", "Former", "Current"])
    ecog_status = random.choice([0, 1, 2, 3])

    return {
        "patient_id": f"PAT{patient_id:06d}",
        "age": age,
        "gender": gender,
        "bmi": bmi,
        "diagnoses": diagnoses,
        "comorbidities": comorbidities,
        "smoking_status": smoking_status,
        "ecog_status": ecog_status,
        "lab_HbA1c": hba1c,
        "lab_eGFR": egfr,
        "lab_hemoglobin": hemoglobin,
        "lab_platelet_count": float(platelet_count),
        "lab_ALT": float(alt),
        "lab_creatinine": creatinine,
        "lab_PSA": psa,
        "lab_BMI": bmi,
    }


def generate_patients(n: int = 1000, seed: int = 42) -> List[Dict]:
    """Generate a batch of synthetic patient records."""
    logger.info(f"Generating {n} synthetic patient records...")
    return [generate_patient(i, seed=seed) for i in range(n)]


def load_or_generate_patients(
    patients_dir: Path, n: int = 1000
) -> pd.DataFrame:
    """Load patients from file or generate synthetic ones."""
    patients_file = patients_dir / "patients.json"
    if patients_file.exists():
        logger.info(f"Loading patients from {patients_file}")
        with open(patients_file) as f:
            patients = json.load(f)
    else:
        patients = generate_patients(n)
        patients_dir.mkdir(parents=True, exist_ok=True)
        with open(patients_file, "w") as f:
            json.dump(patients, f, indent=2)
        logger.info(f"Saved {len(patients)} patients to {patients_file}")

    return pd.DataFrame(patients)
