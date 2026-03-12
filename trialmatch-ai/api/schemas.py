"""Pydantic request/response schemas for TrialMatchAI API."""
from typing import List, Optional, Dict
from pydantic import BaseModel, Field


class PatientInput(BaseModel):
    patient_id: Optional[str] = "PAT_NEW"
    age: int = Field(..., ge=0, le=120)
    gender: str = Field(..., pattern="^[MF]$")
    bmi: float = Field(..., ge=10.0, le=60.0)
    diagnoses: List[str] = Field(default_factory=list)
    comorbidities: List[str] = Field(default_factory=list)
    smoking_status: str = Field(default="Never")
    ecog_status: int = Field(default=0, ge=0, le=4)
    lab_HbA1c: Optional[float] = None
    lab_eGFR: Optional[float] = None
    lab_hemoglobin: Optional[float] = None
    lab_platelet_count: Optional[float] = None
    lab_ALT: Optional[float] = None
    lab_creatinine: Optional[float] = None
    lab_PSA: Optional[float] = None
    lab_BMI: Optional[float] = None

    model_config = {
        "json_schema_extra": {
            "example": {
                "patient_id": "PAT000001",
                "age": 58,
                "gender": "M",
                "bmi": 28.5,
                "diagnoses": ["Type 2 Diabetes", "Hypertension"],
                "comorbidities": ["Obesity"],
                "smoking_status": "Former",
                "ecog_status": 1,
                "lab_HbA1c": 8.2,
                "lab_eGFR": 72,
                "lab_hemoglobin": 13.5,
                "lab_creatinine": 1.1,
            }
        }
    }


class TrialMatch(BaseModel):
    trial_id: str
    title: str
    conditions: List[str]
    interventions: List[str]
    phase: str
    status: str
    eligibility_score: float
    retrieval_score: float
    combined_score: float
    age_range: str
    gender_requirement: str


class MatchExplanation(BaseModel):
    eligibility_level: str
    overall_assessment: str
    reasons_for_eligibility: List[str]
    reasons_against_eligibility: List[str]
    warnings: List[str]
    feature_importances: Dict[str, float]


class PredictResponse(BaseModel):
    patient_id: str
    n_candidates_retrieved: int
    n_trials_returned: int
    ranked_trials: List[TrialMatch]
    processing_time_ms: float


class ExplainResponse(BaseModel):
    patient_id: str
    trial_id: str
    explanation: MatchExplanation
    report_text: str
