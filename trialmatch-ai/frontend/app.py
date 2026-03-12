"""
TrialMatchAI — Streamlit Frontend
Run with: streamlit run frontend/app.py
"""
import os
import sys
import json
import requests
import pandas as pd
import streamlit as st
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

# In Docker: set via API_BASE env var (e.g. http://api:8000/api/v1)
# Locally: defaults to localhost
API_BASE = os.getenv("API_BASE", "http://localhost:8000/api/v1")

st.set_page_config(
    page_title="TrialMatchAI",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.main-title {font-size:2.4rem; font-weight:800; color:#1565C0; margin-bottom:0;}
.subtitle   {font-size:1rem;   color:#546E7A; margin-bottom:1.5rem;}
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-title">🏥 TrialMatchAI</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">AI-powered Clinical Trial Matching — '
    'ML + NLP + FAISS + SHAP</p>',
    unsafe_allow_html=True,
)

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("System Status")
    try:
        h = requests.get(f"{API_BASE}/health", timeout=5).json()
        if h.get("initialized"):
            st.success(f"API Online | {h.get('n_trials', 0)} trials")
        else:
            st.warning("API online — not yet initialized")
            if st.button("Initialize System"):
                with st.spinner("Initializing (1-2 min) …"):
                    r = requests.post(f"{API_BASE}/initialize", timeout=300)
                    if r.status_code == 200:
                        st.success("Done!")
                        st.rerun()
                    else:
                        st.error(f"Init failed: {r.text}")
    except Exception:
        st.error("API offline.\n\nStart with:\n```\npython -m uvicorn api.main:app\n```")

    st.divider()
    top_k = st.slider("Trials to return", 5, 30, 10)
    show_explain_btn = st.checkbox("Show Explain buttons", value=True)

# ── Tabs ─────────────────────────────────────────────────────────────────────
tab_find, tab_info, tab_about = st.tabs(["Find Trials", "System Info", "About"])

ALL_CONDITIONS = [
    "Type 2 Diabetes", "Hypertension", "Heart Failure", "COPD",
    "Breast Cancer", "Lung Cancer", "Colorectal Cancer", "Prostate Cancer",
    "Alzheimer's Disease", "Parkinson's Disease", "Multiple Sclerosis",
    "Rheumatoid Arthritis", "Osteoporosis", "Chronic Kidney Disease",
    "HIV/AIDS", "Hepatitis C", "Depression", "Anxiety Disorder",
    "Asthma", "Atrial Fibrillation", "Stroke", "Obesity",
]

# ── Tab 1: Find Trials ────────────────────────────────────────────────────────
with tab_find:
    col_input, col_results = st.columns([1, 2])

    with col_input:
        st.subheader("Patient Profile")
        with st.form("patient_form"):
            st.markdown("**Demographics**")
            age = st.number_input("Age", 18, 100, 58)
            gender = st.selectbox("Gender", ["M", "F"])
            bmi = st.number_input("BMI (kg/m²)", 15.0, 55.0, 28.5, 0.1)
            ecog = st.selectbox("ECOG Status", [0, 1, 2, 3, 4], index=1)
            smoking = st.selectbox("Smoking", ["Never", "Former", "Current"])

            st.markdown("**Diagnoses**")
            diagnoses = st.multiselect(
                "Primary diagnoses",
                ALL_CONDITIONS,
                default=["Type 2 Diabetes", "Hypertension"],
            )
            comorbidities = st.multiselect(
                "Comorbidities",
                [c for c in ALL_CONDITIONS if c not in diagnoses],
                default=["Obesity"],
            )

            st.markdown("**Lab Values**")
            c1, c2 = st.columns(2)
            with c1:
                hba1c = st.number_input("HbA1c (%)", 4.0, 15.0, 8.2, 0.1)
                egfr  = st.number_input("eGFR",      5,   130,  72)
                hgb   = st.number_input("Hgb (g/dL)", 6.0, 20.0, 13.5, 0.1)
            with c2:
                cr  = st.number_input("Creatinine", 0.4, 10.0, 1.1, 0.1)
                alt = st.number_input("ALT (U/L)",  5,   300,  35)
                plt_count = st.number_input("Platelets", 20, 800, 250)
            psa = None
            if gender == "M":
                psa = st.number_input("PSA (ng/mL)", 0.0, 100.0, 2.0, 0.1)

            submitted = st.form_submit_button(
                "Find Matching Trials", use_container_width=True
            )

    with col_results:
        if submitted:
            payload = {
                "patient_id": "STREAMLIT_USER",
                "age": age, "gender": gender, "bmi": bmi,
                "diagnoses": diagnoses, "comorbidities": comorbidities,
                "smoking_status": smoking, "ecog_status": ecog,
                "lab_HbA1c": hba1c, "lab_eGFR": float(egfr),
                "lab_hemoglobin": hgb, "lab_platelet_count": float(plt_count),
                "lab_ALT": float(alt), "lab_creatinine": cr,
                "lab_PSA": psa, "lab_BMI": bmi,
            }

            with st.spinner("Searching …"):
                try:
                    resp = requests.post(
                        f"{API_BASE}/predict_trials",
                        json=payload,
                        params={"top_k": top_k},
                        timeout=90,
                    )
                    if resp.status_code != 200:
                        st.error(f"API error {resp.status_code}: {resp.text}")
                    else:
                        res = resp.json()
                        trials = res["ranked_trials"]
                        st.success(
                            f"Found **{len(trials)}** trials "
                            f"(from {res['n_candidates_retrieved']} candidates, "
                            f"{res['processing_time_ms']:.0f} ms)"
                        )

                        if trials:
                            # Summary table
                            rows = [
                                {
                                    "Rank": i + 1,
                                    "Trial ID": t["trial_id"],
                                    "Phase": t["phase"],
                                    "Eligibility": f"{t['eligibility_score']:.3f}",
                                    "Score": f"{t['combined_score']:.3f}",
                                    "Status": t["status"],
                                }
                                for i, t in enumerate(trials)
                            ]
                            st.dataframe(
                                pd.DataFrame(rows),
                                hide_index=True,
                                use_container_width=True,
                            )

                            st.markdown("### Trial Details")
                            for i, t in enumerate(trials[:6], 1):
                                sc = t["combined_score"]
                                emoji = "🟢" if sc > 0.65 else ("🟡" if sc > 0.40 else "🔴")
                                with st.expander(
                                    f"{emoji} #{i}  {t['trial_id']}  —  "
                                    f"{t['title'][:70]}"
                                ):
                                    ca, cb = st.columns([2, 1])
                                    with ca:
                                        st.write(f"**{t['title']}**")
                                        st.write(f"Conditions: {', '.join(t['conditions'])}")
                                        st.write(
                                            f"Interventions: "
                                            f"{', '.join(t['interventions'][:2]) or 'N/A'}"
                                        )
                                        st.write(
                                            f"Ages {t['age_range']}  |  "
                                            f"Gender: {t['gender_requirement']}  |  "
                                            f"Phase: {t['phase']}  |  {t['status']}"
                                        )
                                    with cb:
                                        st.metric("Eligibility", f"{t['eligibility_score']:.3f}")
                                        st.metric("Retrieval", f"{t['retrieval_score']:.3f}")
                                        st.metric("Combined", f"{t['combined_score']:.3f}")

                                    if show_explain_btn:
                                        if st.button(f"Explain", key=f"ex_{t['trial_id']}"):
                                            with st.spinner("Generating explanation …"):
                                                er = requests.post(
                                                    f"{API_BASE}/explain_match",
                                                    json=payload,
                                                    params={"trial_id": t["trial_id"]},
                                                    timeout=30,
                                                )
                                                if er.status_code == 200:
                                                    exp = er.json()["explanation"]
                                                    st.info(
                                                        f"**{exp['eligibility_level']}**: "
                                                        f"{exp['overall_assessment']}"
                                                    )
                                                    if exp["reasons_for_eligibility"]:
                                                        st.success(
                                                            "Supporting:\n"
                                                            + "\n".join(
                                                                f"• {r}"
                                                                for r in exp[
                                                                    "reasons_for_eligibility"
                                                                ]
                                                            )
                                                        )
                                                    if exp["reasons_against_eligibility"]:
                                                        st.warning(
                                                            "Concerns:\n"
                                                            + "\n".join(
                                                                f"• {r}"
                                                                for r in exp[
                                                                    "reasons_against_eligibility"
                                                                ]
                                                            )
                                                        )
                                                    if exp["warnings"]:
                                                        st.error(
                                                            "Warnings:\n"
                                                            + "\n".join(
                                                                f"⚠ {w}"
                                                                for w in exp["warnings"]
                                                            )
                                                        )
                                                    if exp["feature_importances"]:
                                                        imp_df = pd.DataFrame(
                                                            {
                                                                "Feature": list(
                                                                    exp[
                                                                        "feature_importances"
                                                                    ].keys()
                                                                )[:8],
                                                                "Importance": [
                                                                    f"{v:.4f}"
                                                                    for v in list(
                                                                        exp[
                                                                            "feature_importances"
                                                                        ].values()
                                                                    )[:8]
                                                                ],
                                                            }
                                                        )
                                                        st.dataframe(
                                                            imp_df, hide_index=True
                                                        )
                                                else:
                                                    st.error(
                                                        f"Explanation error: {er.text}"
                                                    )
                        else:
                            st.warning("No trials matched. Adjust patient criteria.")

                except requests.exceptions.ConnectionError:
                    st.error(
                        "Cannot reach API. Start with:\n"
                        "```\npython -m uvicorn api.main:app --port 8000\n```"
                    )
                except Exception as e:
                    st.error(f"Error: {e}")
        else:
            st.info("Complete the patient profile and click **Find Matching Trials**.")
            st.markdown("""
**How TrialMatchAI works:**

1. **Text Embedding** — patient summary → 384-dim sentence vector
2. **FAISS Retrieval** — find the 30 most semantically similar trials
3. **ML Scoring** — Random Forest predicts eligibility probability per trial
4. **Combined Ranking** — 70 % ML score + 30 % retrieval similarity
5. **SHAP Explanation** — feature contributions for each prediction
6. **Agent Report** — structured reasoning: pros, cons, warnings
""")

# ── Tab 2: System Info ────────────────────────────────────────────────────────
with tab_info:
    st.subheader("System Information")
    try:
        h = requests.get(f"{API_BASE}/health", timeout=5).json()
        c1, c2, c3 = st.columns(3)
        c1.metric("Clinical Trials", h.get("n_trials", "—"))
        c2.metric("Status", "Online" if h.get("initialized") else "Offline")
        c3.metric("API Version", "v1")
    except Exception:
        st.warning("API offline")

    st.markdown("""
| Component | Technology |
|-----------|-----------|
| Text Embedding | sentence-transformers/all-MiniLM-L6-v2 (384-dim) |
| Vector Search | FAISS IndexFlatIP |
| ML Classifier | Random Forest (200 estimators, balanced) |
| Explainability | SHAP TreeExplainer |
| AI Agent | Rule-based + optional LLM |
| API | FastAPI + Pydantic v2 |
| Frontend | Streamlit |
""")

# ── Tab 3: About ──────────────────────────────────────────────────────────────
with tab_about:
    st.markdown("""
## About TrialMatchAI

TrialMatchAI automatically matches patient EHR records to relevant clinical trials
using a multi-stage ML pipeline:

- **NLP retrieval** (sentence-transformers + FAISS)
- **Eligibility prediction** (Random Forest / XGBoost)
- **Explainable AI** (SHAP TreeExplainer)
- **AI reasoning agent** (rule-based + optional LLM)

### Data
- **Clinical trials**: ClinicalTrials.gov API v2 (synthetic fallback, 500 trials)
- **Patients**: Synthetic records compatible with MIMIC-IV schema (1 000 patients)

### Disclaimer
This system is for **research purposes only**.
Clinical decisions must be made by qualified healthcare professionals.
""")
