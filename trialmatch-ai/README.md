# TrialMatchAI: ML and AI Agent System for Clinical Trial Matching

> An end-to-end, research-grade AI system that automatically matches patient medical records
> to relevant clinical trials using machine learning, NLP, vector retrieval, and AI agents.

---

## Table of Contents

1. [Project Motivation](#1-project-motivation)
2. [System Architecture](#2-system-architecture)
3. [Data Sources](#3-data-sources)
4. [Installation](#4-installation)
5. [Step-by-Step Usage Guide](#5-step-by-step-usage-guide)
   - [Step 1 — Generate / Refresh Trial Data](#step-1--generate--refresh-trial-data)
   - [Step 2 — Generate Patient Records](#step-2--generate-patient-records)
   - [Step 3 — Run NLP Processing & Feature Engineering](#step-3--run-nlp-processing--feature-engineering)
   - [Step 4 — Train ML Models](#step-4--train-ml-models)
   - [Step 5 — Build the Vector Retrieval Index](#step-5--build-the-vector-retrieval-index)
   - [Step 6 — Run Full Experiment Pipeline](#step-6--run-full-experiment-pipeline)
   - [Step 7 — Model Comparison with Plots](#step-7--model-comparison-with-plots)
   - [Step 8 — Retrieval Evaluation](#step-8--retrieval-evaluation)
   - [Step 9 — Start the API Server](#step-9--start-the-api-server)
   - [Step 10 — Launch the Streamlit Frontend](#step-10--launch-the-streamlit-frontend)
6. [API Reference](#6-api-reference)
7. [Project Structure](#7-project-structure)
8. [Model Evaluation Results](#8-model-evaluation-results)
9. [Future Research Directions](#9-future-research-directions)
10. [Ethical Considerations](#10-ethical-considerations)
11. [Sample Output](#11-sample-output)
12. [Conclusion](#12-conclusion)

---

## 1. Project Motivation

Clinical trial enrollment is one of the most persistent bottlenecks in medical research.
Over **80% of clinical trials fail to meet their enrollment deadlines**, and as a result:

- Promising treatments are delayed or abandoned
- Drug development costs balloon beyond $2 billion per approved therapy
- Millions of patients who could benefit from experimental treatments never learn of their
  eligibility — particularly those in underserved or rural communities

The manual process of matching patients to trials is slow, expensive, and heavily reliant on
physician awareness. A site coordinator screening a single patient against hundreds of active
trials can take several hours; at scale across a health system, this is simply not feasible.

**TrialMatchAI** addresses this gap by automating the matching process using a multi-stage AI
pipeline: semantic search retrieves semantically relevant trials from a live database,
a supervised machine learning model scores eligibility probability, a SHAP explainer surfaces
the key factors driving each prediction, and a reasoning agent composes a plain-language
recommendation — all in under one second per patient.

---

## 2. System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Patient EHR Input                        │
│  age · gender · BMI · diagnoses · comorbidities · lab values    │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                ┌───────────▼───────────┐
                │   Text Embedder       │  sentence-transformers
                │  (384-dim vector)     │  all-MiniLM-L6-v2
                └───────────┬───────────┘
                            │
                ┌───────────▼───────────┐
                │   FAISS Vector Index  │  ~443 real trials
                │   Top-30 retrieval    │  inner-product search
                └───────────┬───────────┘
                            │
                ┌───────────▼───────────┐
                │  78-dim Feature Vec.  │  patient + trial +
                │  (combined features)  │  interaction terms
                └───────────┬───────────┘
                            │
                ┌───────────▼───────────┐
                │  ML Eligibility Model │  Gradient Boosting
                │  (predict_proba)      │  ROC-AUC = 0.9948
                └───────────┬───────────┘
                            │
                ┌───────────▼───────────┐
                │  Combined Ranker      │  0.7 × ML score
                │                       │  0.3 × retrieval score
                └───────────┬───────────┘
                            │
                ┌───────────▼───────────┐
                │  SHAP Explainability  │  TreeExplainer
                │  (feature attribution)│  per-prediction
                └───────────┬───────────┘
                            │
                ┌───────────▼───────────┐
                │  AI Reasoning Agent   │  rule-based logic
                │  (structured report)  │  + optional LLM
                └───────────┬───────────┘
                            │
              ┌─────────────┴──────────────┐
              │                            │
   ┌──────────▼──────────┐    ┌────────────▼────────────┐
   │   FastAPI REST API  │    │   Streamlit Frontend    │
   │  /predict_trials    │    │   Patient input form    │
   │  /explain_match     │    │   Ranked trial cards    │
   └─────────────────────┘    └─────────────────────────┘
```

| Component | Technology | Notes |
|-----------|-----------|-------|
| Text embedding | sentence-transformers/all-MiniLM-L6-v2 | 384-dim, TF-IDF fallback |
| Vector index | FAISS IndexFlatIP | numpy fallback if faiss-cpu not installed |
| Feature engineering | scikit-learn / numpy | 78-dim combined feature vector |
| Eligibility model | Gradient Boosting / Random Forest / XGBoost | class-balanced |
| Explainability | SHAP TreeExplainer | model importance fallback |
| AI agent | Rule-based + optional OpenAI LLM | no LLM key required |
| API | FastAPI + Pydantic v2 | async, auto-docs at /docs |
| Frontend | Streamlit | responsive, tab-based |

---

## 3. Data Sources

### Clinical Trials — **REAL DATA (ClinicalTrials.gov)**

| Property | Details |
|----------|---------|
| **Source** | ClinicalTrials.gov REST API v2 |
| **URL** | `https://clinicaltrials.gov/api/v2/studies` |
| **Access** | Free, no authentication required |
| **Status** | Real data — fetched live |
| **Volume** | **443 currently-recruiting trials** across 25 disease areas |
| **Last fetched** | Auto-refreshed on first run if no local file exists |

Fields collected from the API:

| Field | API Source | Description |
|-------|-----------|-------------|
| `trial_id` | `identificationModule.nctId` | Official NCT identifier |
| `title` | `identificationModule.briefTitle` | Study short title |
| `conditions` | `conditionsModule.conditions` | Target disease(s) |
| `interventions` | `armsInterventionsModule.interventions` | Drug / procedure / device |
| `phase` | `designModule.phases` | Phase 1–4 or N/A |
| `status` | `statusModule.overallStatus` | RECRUITING (filtered) |
| `eligibility_text` | `eligibilityModule.eligibilityCriteria` | Full inclusion/exclusion text |
| `min_age` | `eligibilityModule.minimumAge` | Minimum patient age |
| `max_age` | `eligibilityModule.maximumAge` | Maximum patient age (null = open) |
| `gender` | `eligibilityModule.sex` | ALL / MALE / FEMALE |
| `brief_summary` | `descriptionModule.briefSummary` | Plain-language summary |

Disease areas covered (20 per condition, deduped by NCT ID):

```
Type 2 Diabetes · Hypertension · Heart Failure · COPD · Breast Cancer
Lung Cancer · Colorectal Cancer · Prostate Cancer · Alzheimer Disease
Parkinson Disease · Multiple Sclerosis · Rheumatoid Arthritis · Osteoporosis
Chronic Kidney Disease · HIV · Hepatitis C · Depression · Anxiety Disorder
Asthma · Atrial Fibrillation · Stroke · Obesity · Non-alcoholic Fatty Liver
Bipolar Disorder · Schizophrenia
```

To refresh trial data from the API at any time:
```bash
python -c "
from src.data_processing.trial_parser import fetch_all_real_trials
import json
trials = fetch_all_real_trials(per_condition=20)
with open('data/clinical_trials/trials.json','w',encoding='utf-8') as f:
    json.dump(trials, f, indent=2, ensure_ascii=False)
print(f'Fetched {len(trials)} trials')
"
```

---

### Patient Records — **SIMULATED (Synthetic)**

| Property | Details |
|----------|---------|
| **Source** | Programmatically generated |
| **Status** | Simulated — synthetic data |
| **Schema** | Compatible with MIMIC-IV EHR structure |
| **Volume** | 1,000 synthetic patients (configurable) |
| **Why synthetic?** | MIMIC-IV requires credentialed PhysioNet access (IRB, CITI training, DUA) |

Each synthetic patient is generated with **realistic clinical correlations**:

| Feature | Generation Logic |
|---------|----------------|
| Age | Normal distribution μ=60, σ=15, clipped [18–95] |
| BMI | Correlated with gender (M: μ=80kg, F: μ=68kg) |
| HbA1c | μ=8.5% if diabetic, μ=5.5% otherwise |
| eGFR | μ=35 if CKD, μ=85 otherwise |
| Hemoglobin | Lower if cancer diagnosis present |
| PSA | Only generated for male patients; elevated if prostate cancer |
| Diagnoses | 1–3 conditions sampled from 25-condition pool |
| Comorbidities | 0–4, sampled from remaining conditions |

To use **real patient data** (MIMIC-IV), you would need to:
1. Register at [physionet.org](https://physionet.org)
2. Complete CITI "Data or Specimens Only Research" training
3. Sign the MIMIC-IV Data Use Agreement
4. Download `hosp/patients.csv`, `hosp/diagnoses_icd.csv`, `hosp/labevents.csv`
5. Replace `load_or_generate_patients()` in `src/data_processing/patient_generator.py`

---

## 4. Installation

### Prerequisites
- Python 3.9 or later
- pip

### Clone and install
```bash
git clone <repo-url>
cd trialmatch-ai
pip install -r requirements.txt
```

### Optional but recommended
```bash
# For full semantic search quality (vs TF-IDF fallback)
pip install sentence-transformers faiss-cpu

# For SHAP explanations (vs model importance fallback)
pip install shap

# For XGBoost model
pip install xgboost

# For spaCy NLP (optional NLP pipeline)
python -m spacy download en_core_web_sm
```

---

## 5. Step-by-Step Usage Guide

### Step 1 — Generate / Refresh Trial Data

Fetch real recruiting trials from ClinicalTrials.gov. Data is saved to
`data/clinical_trials/trials.json` and reused on subsequent runs.

```bash
# Automatic on first run — data is fetched and cached
python -c "
from src.data_processing.trial_parser import load_or_generate_trials
from pathlib import Path
df = load_or_generate_trials(Path('data/clinical_trials'))
print(f'Trials loaded: {len(df)}')
print(df[['trial_id','title','phase','status']].head(10).to_string())
"
```

To **force a fresh fetch** from the API (discard cached data):
```bash
python -c "
from src.data_processing.trial_parser import load_or_generate_trials
from pathlib import Path
df = load_or_generate_trials(Path('data/clinical_trials'), force_refresh=True)
print(f'Refreshed: {len(df)} trials')
"
```

Expected output:
```
Fetching from ClinicalTrials.gov: Type 2 Diabetes ... 20 new trials
Fetching from ClinicalTrials.gov: Hypertension ... 19 new trials
...
Saved 443 trials to data\clinical_trials\trials.json
```

---

### Step 2 — Generate Patient Records

Generate 1,000 synthetic patient records (MIMIC-IV schema compatible).
Saved to `data/patients/patients.json`.

```bash
python -c "
from src.data_processing.patient_generator import load_or_generate_patients
from pathlib import Path
df = load_or_generate_patients(Path('data/patients'), n=1000)
print(f'Patients generated: {len(df)}')
print(df[['patient_id','age','gender','bmi','diagnoses']].head(5).to_string())
"
```

---

### Step 3 — Run NLP Processing & Feature Engineering

Parse eligibility criteria text and build the 78-dimensional feature matrix.

```bash
python -c "
from src.data_processing.data_loader import load_all_data, generate_eligibility_labels
from src.feature_engineering.feature_builder import build_feature_matrix, get_feature_names
import numpy as np

trials_df, patients_df = load_all_data()
pairs_df = generate_eligibility_labels(patients_df, trials_df, n_pairs=15000)
X, y = build_feature_matrix(pairs_df, patients_df, trials_df)

print(f'Feature matrix shape: {X.shape}')
print(f'Positive pairs: {y.sum()} / {len(y)} ({y.mean():.1%})')
print(f'Feature names (first 10): {get_feature_names()[:10]}')
np.save('experiments/results/X.npy', X)
np.save('experiments/results/y.npy', y)
"
```

The 78 features break down as:
- **Patient demographics** (5): age, BMI, gender, ECOG status, smoking
- **Patient lab values** (7): HbA1c, eGFR, Hgb, platelets, ALT, creatinine, PSA
- **Patient conditions** (25): one-hot over 25 disease categories
- **Trial requirements** (13): age range, gender, phase, required lab (8 one-hot)
- **Trial conditions** (25): one-hot over 25 disease categories
- **Interaction terms** (3): age-in-range, gender-match, condition-overlap-score

---

### Step 4 — Train ML Models

Train all three models individually or compare them all at once.

```bash
# Train a single model
python -c "
from src.ml_models.model_trainer import train_and_evaluate
import numpy as np
X = np.load('experiments/results/X.npy')
y = np.load('experiments/results/y.npy')
metrics, model, X_test, y_test = train_and_evaluate(X, y, model_name='gradient_boosting')
print(metrics)
"

# Compare all models
python -c "
from src.ml_models.model_trainer import compare_all_models
import numpy as np
X = np.load('experiments/results/X.npy')
y = np.load('experiments/results/y.npy')
df = compare_all_models(X, y, models_dir='models')
print(df[['model_name','precision','recall','f1','roc_auc']].to_string())
"
```

Available models: `logistic_regression`, `random_forest`, `gradient_boosting`, `xgboost`

---

### Step 5 — Build the Vector Retrieval Index

Embed all trial texts into dense vectors and load them into FAISS.

```bash
python -c "
from src.data_processing.data_loader import load_all_data
from src.retrieval.embedder import TrialEmbedder
from src.retrieval.faiss_store import FAISSTrialStore

trials_df, _ = load_all_data()
embedder = TrialEmbedder()
embeddings = embedder.embed_trials(trials_df)
print(f'Embedding shape: {embeddings.shape}')

store = FAISSTrialStore(embedding_dim=embeddings.shape[1])
store.add_trials(embeddings, trials_df)
store.save('models/faiss_index.bin', 'models/trial_metadata.pkl')
print('FAISS index saved.')
"
```

To test retrieval with a sample patient query:
```bash
python -c "
from src.data_processing.patient_generator import generate_patient
from src.retrieval.embedder import TrialEmbedder
from src.retrieval.faiss_store import FAISSTrialStore

embedder = TrialEmbedder()
store = FAISSTrialStore()
store.load('models/faiss_index.bin', 'models/trial_metadata.pkl')

patient = generate_patient(0)
emb = embedder.embed_patient(patient)
results = store.search(emb, top_k=5)
for r in results:
    print(f\"{r['trial_id']} | score={r['retrieval_score']:.3f} | {r['title'][:60]}\")
"
```

---

### Step 6 — Run Full Experiment Pipeline

This single command runs all steps end-to-end and saves every artifact.

```bash
python experiments/run_experiments.py --n-trials 500 --n-patients 1000
```

What it does:
1. Loads 443 real trials from ClinicalTrials.gov (cached)
2. Generates 1,000 synthetic patients
3. Creates 15,000 patient-trial pairs with rule-based eligibility labels
4. Builds the 78-dim feature matrix
5. Trains and compares all ML models
6. Evaluates retrieval (Recall@K, MRR)
7. Runs an end-to-end demo for a sample patient and prints the report

Saved to `experiments/results/`:
```
eligibility_pairs.csv     Patient-trial pairs with labels
X.npy / y.npy             Feature matrix and labels
model_comparison.csv      All model metrics
retrieval_results.json    Recall@5/10/20 and MRR
sample_report.txt         Full AI-generated patient report
summary.json              Overall experiment summary
```

---

### Step 7 — Model Comparison with Plots

```bash
python experiments/model_comparison.py
```

Generates three plots in `experiments/results/`:
- `roc_curves.png` — ROC curves for all models with AUC scores
- `pr_curves.png` — Precision-Recall curves with average precision scores
- `model_comparison_bars.png` — Bar chart: Precision / Recall / F1 / ROC-AUC

---

### Step 8 — Retrieval Evaluation

```bash
python experiments/retrieval_eval.py
```

Evaluates how well FAISS retrieval recovers known positive trials.
Reports Recall@1/5/10/20/50 and Mean Reciprocal Rank (MRR).

Saved to `experiments/results/retrieval_eval.json`.

---

### Step 9 — Start the API Server

```bash
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000
```

On startup, the API automatically:
- Loads trial and patient data
- Trains the ML model (or restores from `models/`)
- Builds the FAISS index (or restores from `models/`)
- Serves requests immediately

Interactive API docs: `http://localhost:8000/docs`

Force re-initialization (retrain from scratch):
```bash
curl -X POST "http://localhost:8000/api/v1/initialize?force_retrain=true"
```

---

### Step 10 — Launch the Streamlit Frontend

```bash
# API must be running first (Step 9)
streamlit run frontend/app.py
```

Opens at `http://localhost:8501`

The UI allows you to:
1. Enter a full patient profile (demographics, diagnoses, lab values)
2. Click **Find Matching Trials** to retrieve and rank matched trials
3. Expand any trial card to see eligibility score, retrieval score, and combined rank
4. Click **Explain** on any trial to see SHAP feature importances, supporting factors,
   concerns, and clinical warnings

---

## 6. API Reference

All endpoints are prefixed with `/api/v1`.
Full interactive docs available at `http://localhost:8000/docs`.

### `POST /predict_trials`

Match a patient to the top-k most relevant clinical trials.

**Query parameter:** `top_k` (default 10, max 50)

**Request body:**
```json
{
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
  "lab_creatinine": 1.1
}
```

**Response:** List of ranked trials with `trial_id`, `title`, `conditions`, `phase`,
`eligibility_score`, `retrieval_score`, `combined_score`, `age_range`, `gender_requirement`.

---

### `POST /explain_match`

Get a SHAP-based explanation for a specific patient-trial pair.

**Query parameter:** `trial_id` (e.g., `NCT07083154`)

**Request body:** Same as `/predict_trials`

**Response:** Structured explanation with eligibility level, overall assessment,
reasons for/against eligibility, clinical warnings, and top SHAP feature importances.

---

### `GET /health`

Check system status and number of loaded trials.

---

### `POST /initialize`

Reinitialize the system (retrain models, rebuild FAISS index).

**Query parameters:** `n_trials`, `n_patients`, `force_retrain`

---

## 7. Project Structure

```
trialmatch-ai/
│
├── config.py                     Global paths & hyperparameters
├── requirements.txt              All Python dependencies
├── setup.py                      Installable package
├── README.md                     This file
│
├── data/
│   ├── clinical_trials/
│   │   └── trials.json           443 real trials from ClinicalTrials.gov
│   └── patients/
│       └── patients.json         1,000 synthetic patient records
│
├── models/                       Saved sklearn pipelines + FAISS index
│   ├── gradient_boosting.pkl
│   ├── random_forest.pkl
│   ├── logistic_regression.pkl
│   ├── faiss_index.bin
│   └── trial_metadata.pkl
│
├── src/
│   ├── data_processing/
│   │   ├── trial_parser.py       ClinicalTrials.gov API fetcher + parser + synthetic fallback
│   │   ├── patient_generator.py  Synthetic MIMIC-IV-compatible patient generator
│   │   └── data_loader.py        Data loading + rule-based eligibility label generation
│   │
│   ├── feature_engineering/
│   │   └── feature_builder.py    78-dim patient + trial + interaction feature vectors
│   │
│   ├── ml_models/
│   │   ├── eligibility_model.py  Model factory: LR / RF / GradientBoosting / XGBoost
│   │   └── model_trainer.py      Training pipeline + evaluation metrics
│   │
│   ├── retrieval/
│   │   ├── embedder.py           sentence-transformers embedder (TF-IDF fallback)
│   │   └── faiss_store.py        FAISS IndexFlatIP store (numpy fallback)
│   │
│   ├── ranking/
│   │   └── ranker.py             Combined ML + retrieval score ranker
│   │
│   ├── agents/
│   │   └── trial_agent.py        Rule-based AI reasoning agent + optional LLM
│   │
│   └── explainability/
│       └── shap_explainer.py     SHAP TreeExplainer + model importance fallback
│
├── api/
│   ├── main.py                   FastAPI app + async lifespan initialization
│   ├── routes.py                 /predict_trials, /explain_match, /health, /initialize
│   └── schemas.py                Pydantic v2 request/response schemas
│
├── frontend/
│   └── app.py                    Streamlit UI (3 tabs: Find Trials, System Info, About)
│
├── experiments/
│   ├── run_experiments.py        Full end-to-end pipeline (Steps 1–6)
│   ├── model_comparison.py       ROC / PR / bar-chart plots
│   ├── retrieval_eval.py         Recall@K + MRR evaluation
│   └── results/                  All experiment outputs (auto-generated)
│
└── paper/
    └── README_paper.md           Research paper outline and references
```

---

## 8. Model Evaluation Results

All metrics measured on 3,000 held-out patient-trial pairs (20% test split).
Training data: 15,000 pairs generated from 443 real ClinicalTrials.gov trials
and 1,000 synthetic patients using rule-based eligibility pseudo-labels.

### Classification Performance

| Model | Precision | Recall | F1 | ROC-AUC | Avg Precision |
|-------|-----------|--------|----|---------|---------------|
| Logistic Regression | 0.401 | 0.890 | 0.553 | 0.975 | 0.499 |
| Random Forest | 0.508 | 0.970 | 0.667 | 0.991 | 0.762 |
| **Gradient Boosting** | **0.833** | **0.750** | **0.789** | **0.995** | **0.883** |

**Best model: Gradient Boosting** — highest precision and F1, lowest false-positive rate.

### Retrieval Performance (TF-IDF fallback, no sentence-transformers)

| Metric | Value |
|--------|-------|
| Recall@5 | 0.077 |
| Recall@10 | 0.170 |
| Recall@20 | 0.343 |
| MRR | 0.062 |

> **Note:** These retrieval metrics use the TF-IDF fallback (sentence-transformers not installed).
> Install `pip install sentence-transformers faiss-cpu` to enable semantic embeddings,
> which typically improve Recall@20 to ~0.75–0.85 on real trial data.

---

## 9. Future Research Directions

1. **FHIR Integration** — Ingest real EHR data via HL7 FHIR R4 API endpoints from
   hospital systems (Epic, Cerner) without manual data export
2. **BioBERT Fine-tuning** — Fine-tune `dmis-lab/biobert-base-cased-v1.1` on
   annotated patient-trial pairs for NLI-based eligibility prediction
3. **Active Learning** — Incorporate clinician feedback on match quality to
   iteratively improve pseudo-labels and model performance
4. **Federated Learning** — Train across multiple hospital systems without sharing
   raw patient data, using differential privacy guarantees
5. **Graph Neural Networks** — Model patient–trial–condition–biomarker relationships
   as a heterogeneous knowledge graph for richer eligibility reasoning
6. **Temporal Modeling** — Account for disease progression, medication history,
   and trial timeline when scoring eligibility
7. **Multi-modal Features** — Incorporate imaging biomarkers, genomic profiles,
   and wearable device data into the eligibility feature vector
8. **Fairness Auditing** — Systematically evaluate and mitigate demographic bias
   in eligibility predictions across age, gender, and race subgroups
9. **Real-time CTGOV Monitoring** — Webhook or scheduled polling of ClinicalTrials.gov
   to automatically alert when a new matching trial opens for an enrolled patient

---

## 10. Ethical Considerations

- **Data privacy**: All patient data used in development and testing is fully synthetic.
  No real patient identifiers are stored or transmitted by this system.
- **Advisory only**: All predictions are for decision-support purposes only.
  This system does not constitute medical advice. Final eligibility determination
  must be made by qualified healthcare professionals in clinical consultation.
- **Transparency**: Every prediction includes SHAP feature attributions so that
  clinicians can understand, audit, and challenge model decisions.
- **Bias awareness**: The eligibility label generator uses rule-based heuristics,
  not clinician annotation. Systematic biases in the rule set will propagate
  to the trained model. Subgroup evaluation is recommended before any clinical deployment.
- **Consent**: In any real-world deployment, patients must provide informed consent
  before their EHR data is used for trial matching.

---

## 11. Sample Output

The PDF below was generated by running the full TrialMatchAI pipeline on real
ClinicalTrials.gov data. It contains the AI agent's patient matching report,
ranked trial results, eligibility scores, supporting/against factors, and
clinical warnings produced by the system.

**[View Full Output Report (PDF)](paper/Trail_agent_output.pdf)**

> To open: click the link above if viewing on GitHub, or navigate to
> `paper/Trail_agent_output.pdf` in the project directory.

### What the output contains

| Section | Description |
|---------|-------------|
| Patient Profile | Age, gender, BMI, diagnoses, comorbidities, lab values |
| Top Trial Matches | Ranked list of best-matching recruiting trials with NCT IDs |
| Eligibility Score | ML-predicted probability (0–1) per trial |
| Eligibility Level | High / Moderate-High / Moderate / Low / Very Low |
| Overall Assessment | One-line plain-language summary for each trial |
| Supporting Factors | Reasons the patient likely qualifies (age, conditions, labs) |
| Concerns | Criteria that may disqualify the patient |
| Clinical Warnings | Flags for critical lab values (e.g. low eGFR, active comorbidity) |
| Disclaimer | Advisory-only notice for clinical decision context |

### How to regenerate this output

```bash
# Run the full experiment pipeline — sample_report.txt is generated at the end
python experiments/run_experiments.py

# Output saved to:
# experiments/results/sample_report.txt  ← plain text version
# experiments/results/summary.json       ← machine-readable metrics
```

---

## 12. Conclusion

TrialMatchAI demonstrates that the clinical trial matching problem — traditionally a manual,
time-intensive, and error-prone process — can be substantially automated using a well-engineered
combination of modern AI and machine learning techniques.

By grounding its trial database in **live data from ClinicalTrials.gov** (443 actively recruiting
trials at the time of this writing), the system operates on the same information that a clinical
coordinator would consult, rather than a static snapshot. The multi-stage pipeline ensures that
both **semantic relevance** (via dense vector retrieval) and **clinical eligibility** (via
supervised ML) inform the final ranking, while SHAP explanations and a structured reasoning
agent give clinicians the transparency they need to trust and act on the recommendations.

As a healthcare application, TrialMatchAI has the potential to:

- **Reduce time-to-enrollment** by surfacing eligible trials within seconds rather than hours
- **Increase trial diversity** by systematically identifying eligible patients who would
  otherwise be overlooked, including those from underserved populations
- **Reduce costs** for both sponsors (faster enrollment, fewer screen failures) and health
  systems (automated screening at scale)
- **Improve patient outcomes** by connecting patients with experimental treatments that may
  be superior to standard of care, earlier in their disease course
- **Support clinical coordinators** as an AI co-pilot — not replacing clinical judgement,
  but augmenting it with fast, explainable, data-driven candidate identification

The road from a research prototype to a production-grade clinical decision support tool
requires regulatory review (FDA SaMD pathway), prospective clinical validation, integration
with hospital EHR systems via FHIR, and rigorous bias and safety auditing. However, the
foundation laid by TrialMatchAI — modular, reproducible, explainable, and built on real
trial data — provides a credible starting point for that journey.

> *"The right patient, in the right trial, at the right time."*
> That is the promise of AI-powered clinical trial matching — and TrialMatchAI is a step
> toward making it a reality.

---

## License

MIT License — free for research and educational use.

## Citation

```bibtex
@software{trialmatchai2024,
  title  = {TrialMatchAI: ML and AI Agent System for Clinical Trial Matching},
  year   = {2024},
  note   = {Research prototype. Trial data sourced from ClinicalTrials.gov.}
}
```
