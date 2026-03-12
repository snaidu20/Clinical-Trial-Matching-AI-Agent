"""Global configuration for TrialMatchAI."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
TRIALS_DIR = DATA_DIR / "clinical_trials"
PATIENTS_DIR = DATA_DIR / "patients"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"

# Model config
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
BIOBERT_MODEL = "dmis-lab/biobert-base-cased-v1.1"
FAISS_INDEX_PATH = str(MODELS_DIR / "faiss_index.bin")
TRIAL_METADATA_PATH = str(MODELS_DIR / "trial_metadata.pkl")

# Training config
TEST_SIZE = 0.2
RANDOM_STATE = 42
N_TOP_TRIALS = 20

# API config
API_HOST = "0.0.0.0"
API_PORT = 8000

# Create dirs on import
for _d in [DATA_DIR, TRIALS_DIR, PATIENTS_DIR, MODELS_DIR, LOGS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)
