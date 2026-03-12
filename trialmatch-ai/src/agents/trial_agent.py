"""
AI reasoning agent for clinical trial matching.
Generates structured analyses and human-readable reports from ML predictions.
"""
import json
from typing import List, Dict, Optional
import logging

logger = logging.getLogger(__name__)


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


class ClinicalTrialAgent:
    """
    AI agent that:
    1. Reasons about patient-trial eligibility using rule-based logic
    2. Generates natural-language recommendations
    3. Optionally calls an LLM for richer explanations
    """

    def __init__(self, use_llm: bool = False, llm_model: str = "gpt-3.5-turbo"):
        self.use_llm = use_llm
        self.llm_model = llm_model
        self.llm_client = None
        if use_llm:
            self._init_llm()

    def _init_llm(self):
        try:
            import openai
            self.llm_client = openai.OpenAI()
            logger.info("OpenAI LLM client initialised")
        except Exception as e:
            logger.warning(f"LLM unavailable ({e}) — rule-based reasoning only")
            self.use_llm = False

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def analyze_match(
        self,
        patient: Dict,
        trial: Dict,
        eligibility_score: float,
        feature_importances: Optional[Dict] = None,
    ) -> Dict:
        """Return a structured analysis of a patient-trial match."""
        analysis = self._rule_based_reasoning(
            patient, trial, eligibility_score, feature_importances
        )
        if self.use_llm:
            try:
                analysis["llm_recommendation"] = self._llm_recommendation(
                    patient, trial, eligibility_score
                )
            except Exception as e:
                logger.warning(f"LLM call failed: {e}")
        return analysis

    def generate_patient_report(
        self,
        patient: Dict,
        ranked_trials: List[Dict],
        analyses: List[Dict],
        max_trials: int = 5,
    ) -> str:
        """Generate a complete plain-text report for a patient."""
        lines = [
            "=" * 72,
            "           TRIALMATCHAI — CLINICAL TRIAL MATCHING REPORT",
            "=" * 72,
            f"Patient ID : {patient.get('patient_id', 'N/A')}",
            f"Age / Gender / BMI : "
            f"{patient.get('age')} yrs / {patient.get('gender')} / "
            f"BMI {float(patient.get('bmi', 0)):.1f}",
            f"Primary Diagnoses  : {', '.join(_safe_list(patient.get('diagnoses', [])))}",
            f"Comorbidities      : {', '.join(_safe_list(patient.get('comorbidities', [])))}",
            f"Key Labs : eGFR={patient.get('lab_eGFR')}  "
            f"HbA1c={patient.get('lab_HbA1c')}  "
            f"Hgb={patient.get('lab_hemoglobin')}  "
            f"Cr={patient.get('lab_creatinine')}",
            "",
            f"TOP {min(max_trials, len(ranked_trials))} TRIAL MATCHES "
            f"({len(ranked_trials)} candidates ranked):",
            "-" * 72,
        ]

        for i, (trial, analysis) in enumerate(
            zip(ranked_trials[:max_trials], analyses[:max_trials]), 1
        ):
            lines += [
                "",
                f"  #{i}  {trial.get('trial_id', '')}  |  {trial.get('phase', 'N/A')}  "
                f"|  {trial.get('status', '')}",
                f"       {trial.get('title', 'N/A')[:80]}",
                f"       Eligibility Score : {analysis['eligibility_score']:.3f}  "
                f"({analysis['eligibility_level']})",
                f"       Assessment : {analysis['overall_assessment']}",
            ]
            for r in analysis.get("reasons_for_eligibility", [])[:3]:
                lines.append(f"         [+] {r}")
            for r in analysis.get("reasons_against_eligibility", [])[:2]:
                lines.append(f"         [-] {r}")
            for w in analysis.get("warnings", []):
                lines.append(f"         [!] WARNING: {w}")
            if analysis.get("llm_recommendation"):
                lines.append(f"       LLM: {analysis['llm_recommendation']}")

        lines += [
            "",
            "=" * 72,
            "DISCLAIMER: This report is AI-generated for research purposes only.",
            "All clinical decisions must be made by qualified healthcare professionals.",
            "=" * 72,
        ]
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _rule_based_reasoning(
        self,
        patient: Dict,
        trial: Dict,
        score: float,
        importances: Optional[Dict],
    ) -> Dict:
        reasons_for = []
        reasons_against = []
        warnings = []

        # Age
        def _safe_int(val, default):
            import math
            if val is None or (isinstance(val, float) and math.isnan(val)):
                return default
            try:
                return int(val)
            except Exception:
                return default

        patient_age = _safe_int(patient.get("age"), 50)
        min_age = _safe_int(trial.get("min_age"), 18)
        max_age = _safe_int(trial.get("max_age"), 99)
        if min_age <= patient_age <= max_age:
            reasons_for.append(
                f"Age {patient_age} is within trial range {min_age}–{max_age}"
            )
        else:
            reasons_against.append(
                f"Age {patient_age} is OUTSIDE trial range {min_age}–{max_age}"
            )

        # Gender
        p_gender = str(patient.get("gender", "M"))
        t_gender = str(trial.get("gender", "ALL"))
        gender_ok = (
            t_gender == "ALL"
            or (t_gender == "MALE" and p_gender == "M")
            or (t_gender == "FEMALE" and p_gender == "F")
        )
        if gender_ok:
            reasons_for.append(f"Gender ({p_gender}) meets trial requirement ({t_gender})")
        else:
            reasons_against.append(
                f"Gender ({p_gender}) does NOT meet trial requirement ({t_gender})"
            )

        # Condition overlap
        p_conds = (
            _safe_list(patient.get("diagnoses", []))
            + _safe_list(patient.get("comorbidities", []))
        )
        t_conds = _safe_list(trial.get("conditions", []))
        matches = [
            tc
            for tc in t_conds
            if any(
                tc.lower() in pc.lower() or pc.lower() in tc.lower()
                for pc in p_conds
            )
        ]
        if matches:
            reasons_for.append(f"Matching condition(s): {', '.join(matches)}")
        else:
            reasons_against.append(
                f"No condition match for trial target: {', '.join(t_conds)}"
            )

        # Lab check
        req_lab = trial.get("required_lab")
        if req_lab:
            lab_val = patient.get(f"lab_{req_lab}")
            if lab_val is not None:
                lab_min = float(trial.get("lab_min") or 0)
                lab_max = float(trial.get("lab_max") or 999)
                if lab_min <= float(lab_val) <= lab_max:
                    reasons_for.append(
                        f"{req_lab} ({lab_val}) within required range [{lab_min}–{lab_max}]"
                    )
                else:
                    reasons_against.append(
                        f"{req_lab} ({lab_val}) OUTSIDE required range [{lab_min}–{lab_max}]"
                    )

        # eGFR warning
        egfr = patient.get("lab_eGFR")
        if egfr is not None and float(egfr) < 30:
            warnings.append(
                f"Low eGFR ({egfr}) suggests renal impairment — verify exclusion criteria"
            )

        # Score classification
        if score >= 0.80:
            level, overall = "High", "Strong candidate — highly likely to be eligible"
        elif score >= 0.60:
            level, overall = "Moderate-High", "Good candidate — likely eligible pending review"
        elif score >= 0.40:
            level, overall = "Moderate", "Possible candidate — borderline, requires clinical screening"
        elif score >= 0.20:
            level, overall = "Low", "Weak candidate — several criteria may not be met"
        else:
            level, overall = "Very Low", "Unlikely eligible — major criteria not met"

        return {
            "trial_id": trial.get("trial_id", ""),
            "trial_title": trial.get("title", ""),
            "eligibility_score": round(score, 3),
            "eligibility_level": level,
            "overall_assessment": overall,
            "reasons_for_eligibility": reasons_for,
            "reasons_against_eligibility": reasons_against,
            "warnings": warnings,
            "top_features": list(importances.keys())[:5] if importances else [],
        }

    def _llm_recommendation(
        self, patient: Dict, trial: Dict, score: float
    ) -> str:
        prompt = (
            f"You are a clinical trial specialist.\n\n"
            f"Patient: Age {patient.get('age')}, {patient.get('gender')}, "
            f"BMI {float(patient.get('bmi', 0)):.1f}\n"
            f"Diagnoses: {', '.join(_safe_list(patient.get('diagnoses', [])))}\n"
            f"Key labs: eGFR={patient.get('lab_eGFR')}, HbA1c={patient.get('lab_HbA1c')}\n\n"
            f"Trial: {trial.get('title', 'N/A')}\n"
            f"Conditions: {', '.join(_safe_list(trial.get('conditions', [])))}\n"
            f"Phase: {trial.get('phase', 'N/A')}, "
            f"Age range: {trial.get('min_age', 18)}–{trial.get('max_age', 99)}\n\n"
            f"ML eligibility score: {score:.3f} (0=ineligible, 1=eligible)\n\n"
            f"Provide a 2-3 sentence clinical recommendation, noting key factors."
        )
        resp = self.llm_client.chat.completions.create(
            model=self.llm_model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=200,
            temperature=0.3,
        )
        return resp.choices[0].message.content
