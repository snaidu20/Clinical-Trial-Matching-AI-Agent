"""FastAPI route handlers for TrialMatchAI."""
import json
import time
import logging
from typing import List
from fastapi import APIRouter, HTTPException, Query

from api.schemas import (
    PatientInput, PredictResponse, ExplainResponse,
    TrialMatch, MatchExplanation,
)

logger = logging.getLogger(__name__)
router = APIRouter()


def _norm_list(val) -> List[str]:
    if isinstance(val, list):
        return [str(v) for v in val]
    if isinstance(val, str):
        try:
            r = json.loads(val)
            return [str(x) for x in r] if isinstance(r, list) else [val]
        except Exception:
            return [val] if val else []
    return []


# ---------------------------------------------------------------------------
# Health & init
# ---------------------------------------------------------------------------

@router.get("/health")
async def health():
    from api.main import app_state
    return {
        "status": "healthy",
        "initialized": app_state.get("initialized", False),
        "n_trials": (
            len(app_state["trials_df"])
            if app_state.get("trials_df") is not None
            else 0
        ),
    }


@router.post("/initialize")
async def initialize(
    n_trials: int = Query(default=500, ge=10),
    n_patients: int = Query(default=1000, ge=10),
    force_retrain: bool = Query(default=False),
):
    """Initialize (or re-initialize) the full system."""
    from api.main import initialize_app
    return await initialize_app(
        n_trials=n_trials, n_patients=n_patients, force_retrain=force_retrain
    )


# ---------------------------------------------------------------------------
# Core endpoints
# ---------------------------------------------------------------------------

@router.post("/predict_trials", response_model=PredictResponse)
async def predict_trials(
    patient: PatientInput,
    top_k: int = Query(default=10, ge=1, le=50),
):
    """Retrieve and rank the top-k clinical trials for a patient."""
    from api.main import app_state

    if not app_state.get("initialized"):
        raise HTTPException(503, "System not initialized. POST /api/v1/initialize first.")

    t0 = time.time()
    patient_dict = patient.model_dump()
    if patient_dict.get("lab_BMI") is None:
        patient_dict["lab_BMI"] = patient_dict["bmi"]

    # Semantic retrieval
    patient_emb = app_state["embedder"].embed_patient(patient_dict)
    candidates = app_state["faiss_store"].search(patient_emb, top_k=min(top_k * 3, 60))

    if not candidates:
        return PredictResponse(
            patient_id=patient.patient_id,
            n_candidates_retrieved=0,
            n_trials_returned=0,
            ranked_trials=[],
            processing_time_ms=0.0,
        )

    # ML ranking
    ranked = app_state["ranker"].rank_trials(patient_dict, candidates, top_k=top_k)

    matches = [
        TrialMatch(
            trial_id=str(t.get("trial_id", "")),
            title=str(t.get("title", ""))[:200],
            conditions=_norm_list(t.get("conditions", [])),
            interventions=_norm_list(t.get("interventions", [])),
            phase=str(t.get("phase", "N/A")),
            status=str(t.get("status", "")),
            eligibility_score=round(float(t.get("eligibility_score", 0)), 4),
            retrieval_score=round(float(t.get("retrieval_score", 0)), 4),
            combined_score=round(float(t.get("combined_score", 0)), 4),
            age_range=f"{t.get('min_age', 18)}-{t.get('max_age', 99)}",
            gender_requirement=str(t.get("gender", "ALL")),
        )
        for t in ranked
    ]

    return PredictResponse(
        patient_id=patient.patient_id,
        n_candidates_retrieved=len(candidates),
        n_trials_returned=len(matches),
        ranked_trials=matches,
        processing_time_ms=round((time.time() - t0) * 1000, 2),
    )


@router.post("/explain_match", response_model=ExplainResponse)
async def explain_match(
    patient: PatientInput,
    trial_id: str = Query(..., description="NCT trial ID to explain"),
):
    """Explain the eligibility prediction for a specific patient-trial pair."""
    from api.main import app_state
    import numpy as np

    if not app_state.get("initialized"):
        raise HTTPException(503, "System not initialized.")

    trials_df = app_state["trials_df"]
    rows = trials_df[trials_df["trial_id"] == trial_id]
    if rows.empty:
        raise HTTPException(404, f"Trial '{trial_id}' not found")

    trial = rows.iloc[0].to_dict()
    patient_dict = patient.model_dump()
    if patient_dict.get("lab_BMI") is None:
        patient_dict["lab_BMI"] = patient_dict["bmi"]

    from src.feature_engineering.feature_builder import build_combined_features
    features = build_combined_features(patient_dict, trial)

    # ML score
    try:
        prob = float(
            app_state["ml_model"].predict_proba(features.reshape(1, -1))[0][1]
        )
    except Exception:
        prob = 0.5

    # SHAP explanation
    shap_result = app_state["explainer"].explain_prediction(features)

    # Agent analysis
    analysis = app_state["agent"].analyze_match(
        patient_dict, trial, prob, shap_result.get("feature_importances")
    )

    # Report
    report = app_state["agent"].generate_patient_report(
        patient_dict, [trial], [analysis]
    )

    return ExplainResponse(
        patient_id=patient.patient_id,
        trial_id=trial_id,
        explanation=MatchExplanation(
            eligibility_level=analysis["eligibility_level"],
            overall_assessment=analysis["overall_assessment"],
            reasons_for_eligibility=analysis["reasons_for_eligibility"],
            reasons_against_eligibility=analysis["reasons_against_eligibility"],
            warnings=analysis["warnings"],
            feature_importances=shap_result.get("feature_importances", {}),
        ),
        report_text=report,
    )
