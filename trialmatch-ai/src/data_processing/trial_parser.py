"""
Clinical trial data parser.
Primary: ClinicalTrials.gov API v2 (real data, no auth required).
Fallback: synthetic data generator if API is unreachable.
"""
import json
import re
import time
import random
import requests
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional
import logging

logger = logging.getLogger(__name__)

# Conditions to query from ClinicalTrials.gov
QUERY_CONDITIONS = [
    "Type 2 Diabetes", "Hypertension", "Heart Failure", "COPD",
    "Breast Cancer", "Lung Cancer", "Colorectal Cancer", "Prostate Cancer",
    "Alzheimer Disease", "Parkinson Disease", "Multiple Sclerosis",
    "Rheumatoid Arthritis", "Osteoporosis", "Chronic Kidney Disease",
    "HIV", "Hepatitis C", "Depression", "Anxiety Disorder",
    "Asthma", "Atrial Fibrillation", "Stroke", "Obesity",
    "Non-alcoholic Fatty Liver Disease", "Bipolar Disorder", "Schizophrenia",
]

# Normalise API phase codes → human-readable
PHASE_NORM = {
    "PHASE1": "Phase 1",
    "PHASE2": "Phase 2",
    "PHASE3": "Phase 3",
    "PHASE4": "Phase 4",
    "EARLY_PHASE1": "Phase 1",
    "NA": "N/A",
    "N/A": "N/A",
}

# Normalise API sex codes
GENDER_NORM = {
    "ALL": "ALL",
    "FEMALE": "FEMALE",
    "MALE": "MALE",
}

# Lab thresholds for synthetic fallback
LAB_THRESHOLDS = {
    "HbA1c": (5.0, 14.0),
    "eGFR": (15, 120),
    "hemoglobin": (7.0, 18.0),
    "platelet_count": (50, 500),
    "ALT": (10, 200),
    "creatinine": (0.5, 5.0),
    "PSA": (0, 50),
    "BMI": (18, 45),
}

INTERVENTION_POOL = [
    "Drug: Metformin", "Drug: Lisinopril", "Drug: Atorvastatin",
    "Drug: Pembrolizumab", "Drug: Nivolumab", "Drug: Trastuzumab",
    "Behavioral: Cognitive Behavioral Therapy", "Device: Insulin Pump",
    "Procedure: Coronary Artery Bypass", "Radiation: IMRT",
    "Drug: Aducanumab", "Drug: Lecanemab", "Drug: Semaglutide",
    "Biological: CAR-T Cell Therapy", "Drug: Venetoclax",
]

PHASE_POOL = ["Phase 1", "Phase 2", "Phase 3", "Phase 4", "N/A"]
STATUS_POOL = ["Recruiting", "Active, not recruiting", "Completed", "Enrolling by invitation"]


# ---------------------------------------------------------------------------
# Real API helpers
# ---------------------------------------------------------------------------

def _parse_age(s: Optional[str]) -> Optional[int]:
    if not s:
        return None
    try:
        return int(str(s).split()[0])
    except Exception:
        return None


def _extract_lab_from_eligibility(text: str):
    """Attempt to parse a lab requirement from free-text eligibility criteria."""
    patterns = {
        "HbA1c": r"HbA1c[^\d]*(\d+\.?\d*)\s*(?:to|[-\u2013])\s*(\d+\.?\d*)",
        "eGFR": r"eGFR[^\d]*(?:>=|>|greater than|of at least)?\s*(\d+)",
        "hemoglobin": r"[Hh]emoglobin[^\d]*(\d+\.?\d*)",
        "creatinine": r"[Cc]reatinine[^\d]*(?:<=|<|less than)?\s*(\d+\.?\d*)",
        "platelet_count": r"[Pp]latelet[^\d]*(?:>=|>)?\s*(\d+)",
        "ALT": r"\bALT\b[^\d]*(?:<=|<)?\s*(\d+)",
    }
    for lab, pat in patterns.items():
        m = re.search(pat, text)
        if m:
            try:
                if len(m.groups()) >= 2:
                    return lab, float(m.group(1)), float(m.group(2))
                else:
                    return lab, None, float(m.group(1))
            except Exception:
                pass
    return None, None, None


def fetch_ctgov_trials(condition: str, max_studies: int = 20) -> List[Dict]:
    """Fetch recruiting trials for a condition from ClinicalTrials.gov API v2."""
    url = "https://clinicaltrials.gov/api/v2/studies"
    params = {
        "query.cond": condition,
        "filter.overallStatus": "RECRUITING",
        "pageSize": min(max_studies, 100),
        "format": "json",
    }
    try:
        resp = requests.get(url, params=params, timeout=15)
        if resp.status_code == 200:
            return resp.json().get("studies", [])
        logger.warning(f"API returned {resp.status_code} for '{condition}'")
    except Exception as e:
        logger.warning(f"ClinicalTrials.gov unreachable for '{condition}': {e}")
    return []


def parse_ctgov_study(study: Dict, condition_query: str = "") -> Optional[Dict]:
    """Parse a single ClinicalTrials.gov API v2 study dict into our schema."""
    try:
        ps     = study.get("protocolSection", {})
        id_m   = ps.get("identificationModule", {})
        stat_m = ps.get("statusModule", {})
        desc_m = ps.get("descriptionModule", {})
        cond_m = ps.get("conditionsModule", {})
        elig_m = ps.get("eligibilityModule", {})
        arms_m = ps.get("armsInterventionsModule", {})
        des_m  = ps.get("designModule", {})

        nct_id = id_m.get("nctId", "")
        if not nct_id:
            return None

        conditions = cond_m.get("conditions", []) or ([condition_query] if condition_query else [])
        interventions = [
            f"{iv.get('type', 'Other')}: {iv.get('name', '')}"
            for iv in arms_m.get("interventions", [])
        ][:5]

        phases_raw = des_m.get("phases", ["N/A"])
        phase = PHASE_NORM.get(phases_raw[0] if phases_raw else "N/A", "N/A")

        status_raw = stat_m.get("overallStatus", "RECRUITING")
        # Convert e.g. "RECRUITING" → "Recruiting"
        status = status_raw.replace("_", " ").title() if status_raw else "Recruiting"

        elig_text = elig_m.get("eligibilityCriteria", "")
        min_age   = _parse_age(elig_m.get("minimumAge"))
        max_age   = _parse_age(elig_m.get("maximumAge"))
        gender    = GENDER_NORM.get(elig_m.get("sex", "ALL"), "ALL")

        req_lab, lab_min, lab_max = _extract_lab_from_eligibility(elig_text)

        return {
            "trial_id":        nct_id,
            "title":           id_m.get("briefTitle", ""),
            "conditions":      conditions,
            "interventions":   interventions,
            "phase":           phase,
            "status":          status,
            "eligibility_text": elig_text[:2000],
            "min_age":         min_age if min_age is not None else 18,
            "max_age":         max_age if max_age is not None else 99,
            "gender":          gender,
            "brief_summary":   desc_m.get("briefSummary", "")[:500],
            "required_lab":    req_lab,
            "lab_min":         lab_min,
            "lab_max":         lab_max,
            "source":          "clinicaltrials.gov",
        }
    except Exception as e:
        logger.warning(f"Failed to parse study: {e}")
        return None


def fetch_all_real_trials(
    conditions: List[str] = None,
    per_condition: int = 20,
    api_delay: float = 0.3,
) -> List[Dict]:
    """
    Fetch real trials for every condition in the list.
    Deduplicates by NCT ID. Returns list of parsed trial dicts.
    """
    if conditions is None:
        conditions = QUERY_CONDITIONS

    seen: Dict[str, Dict] = {}
    for cond in conditions:
        logger.info(f"Fetching from ClinicalTrials.gov: {cond} ...")
        studies = fetch_ctgov_trials(cond, max_studies=per_condition)
        added = 0
        for study in studies:
            parsed = parse_ctgov_study(study, cond)
            if parsed and parsed["trial_id"] not in seen:
                seen[parsed["trial_id"]] = parsed
                added += 1
        logger.info(f"  {added} new trials (cumulative: {len(seen)})")
        time.sleep(api_delay)

    return list(seen.values())


# ---------------------------------------------------------------------------
# Synthetic fallback (used only when API is unreachable)
# ---------------------------------------------------------------------------

def generate_synthetic_trials(n: int = 500, seed: int = 42) -> List[Dict]:
    """Generate realistic synthetic clinical trial records as API fallback."""
    random.seed(seed)
    np.random.seed(seed)
    from src.data_processing.patient_generator import DIAGNOSIS_POOL as CONDITION_POOL

    trials = []
    for i in range(n):
        conditions   = random.sample(CONDITION_POOL, random.randint(1, 3))
        interventions = random.sample(INTERVENTION_POOL, random.randint(1, 2))
        phase        = random.choice(PHASE_POOL)
        status       = random.choice(STATUS_POOL)
        min_age      = random.choice([18, 21, 30, 40, 50, 60])
        max_age      = random.choice([65, 70, 75, 80, 85, 90, 99])
        gender       = random.choice(["ALL", "MALE", "FEMALE"])
        lab_req      = random.choice(list(LAB_THRESHOLDS.keys()))
        lr           = LAB_THRESHOLDS[lab_req]
        lab_min      = round(random.uniform(lr[0], (lr[0] + lr[1]) / 2), 1)
        lab_max      = round(random.uniform((lr[0] + lr[1]) / 2, lr[1]), 1)
        cond_str     = " or ".join(conditions)
        gender_note  = (
            "\n  - Male patients only" if gender == "MALE"
            else "\n  - Female patients only" if gender == "FEMALE"
            else ""
        )
        trials.append({
            "trial_id": f"NCT{10000000 + i:08d}",
            "title": f"A Study of {interventions[0].split(': ')[-1]} in Patients with {conditions[0]}",
            "conditions": conditions,
            "interventions": interventions,
            "phase": phase,
            "status": status,
            "eligibility_text": (
                f"Inclusion Criteria:\n  - Diagnosis of {cond_str}\n"
                f"  - Age {min_age} to {max_age} years\n"
                f"  - {lab_req} between {lab_min} and {lab_max}{gender_note}\n\n"
                f"Exclusion Criteria:\n  - Severe renal impairment (eGFR < 15)\n"
                f"  - Active malignancy (other than {conditions[0]})\n"
                f"  - Pregnancy or breastfeeding"
            ),
            "min_age": min_age,
            "max_age": max_age,
            "gender": gender,
            "brief_summary": (
                f"This trial evaluates {interventions[0]} for {cond_str} "
                f"in patients aged {min_age}-{max_age}."
            ),
            "required_lab": lab_req,
            "lab_min": lab_min,
            "lab_max": lab_max,
            "source": "synthetic",
        })
    return trials


# ---------------------------------------------------------------------------
# Main loader
# ---------------------------------------------------------------------------

def load_or_generate_trials(
    trials_dir: Path,
    n_synthetic: int = 500,
    force_refresh: bool = False,
    per_condition: int = 20,
) -> pd.DataFrame:
    """
    Load trials from disk if available.
    If not (or force_refresh=True):
      1. Try ClinicalTrials.gov API  → real data
      2. Fall back to synthetic data if API fails
    """
    trials_file = trials_dir / "trials.json"

    if trials_file.exists() and not force_refresh:
        logger.info(f"Loading trials from {trials_file}")
        with open(trials_file, encoding="utf-8") as f:
            trials = json.load(f)
        df = pd.DataFrame(trials)
        source_counts = df["source"].value_counts().to_dict() if "source" in df.columns else {}
        logger.info(f"Loaded {len(df)} trials | sources: {source_counts}")
        return df

    # Try real API first
    logger.info("Fetching real trial data from ClinicalTrials.gov ...")
    trials = fetch_all_real_trials(per_condition=per_condition)

    if len(trials) < 50:
        logger.warning(
            f"Only {len(trials)} real trials fetched — "
            "supplementing with synthetic data"
        )
        synthetic = generate_synthetic_trials(n_synthetic)
        # Merge: real trials take priority, pad with synthetic
        real_ids = {t["trial_id"] for t in trials}
        extras = [t for t in synthetic if t["trial_id"] not in real_ids]
        trials = trials + extras[:max(0, n_synthetic - len(trials))]

    trials_dir.mkdir(parents=True, exist_ok=True)
    with open(trials_file, "w", encoding="utf-8") as f:
        json.dump(trials, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved {len(trials)} trials to {trials_file}")

    return pd.DataFrame(trials)
