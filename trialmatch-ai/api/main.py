"""
TrialMatchAI — FastAPI Application Entry Point
"""
import sys
import logging
from pathlib import Path
from contextlib import asynccontextmanager

sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from config import MODELS_DIR, FAISS_INDEX_PATH, TRIAL_METADATA_PATH, EMBEDDING_MODEL

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# Global mutable state shared across requests
app_state: dict = {}


# ---------------------------------------------------------------------------
# Initialisation logic
# ---------------------------------------------------------------------------

async def initialize_app(
    n_trials: int = 500,
    n_patients: int = 1000,
    force_retrain: bool = False,
) -> dict:
    """Load data, train models (or restore from disk), and build the FAISS index."""
    from src.data_processing.data_loader import load_all_data, generate_eligibility_labels
    from src.feature_engineering.feature_builder import build_feature_matrix, get_feature_names
    from src.ml_models.model_trainer import train_and_evaluate
    from src.ml_models.eligibility_model import load_model
    from src.retrieval.embedder import TrialEmbedder
    from src.retrieval.faiss_store import FAISSTrialStore
    from src.ranking.ranker import TrialRanker
    from src.agents.trial_agent import ClinicalTrialAgent
    from src.explainability.shap_explainer import TrialMatchExplainer

    logger.info("Initialising TrialMatchAI …")

    # Data
    trials_df, patients_df = load_all_data(n_trials, n_patients)
    app_state["trials_df"] = trials_df
    app_state["patients_df"] = patients_df

    # ML model
    model_path = str(MODELS_DIR / "random_forest.pkl")
    if Path(model_path).exists() and not force_retrain:
        logger.info("Restoring ML model from disk …")
        ml_model = load_model(model_path)
    else:
        logger.info("Training Random Forest …")
        pairs_df = generate_eligibility_labels(patients_df, trials_df, n_pairs=15000)
        X, y = build_feature_matrix(pairs_df, patients_df, trials_df)
        metrics, ml_model, _, _ = train_and_evaluate(
            X, y, model_name="random_forest", models_dir=str(MODELS_DIR)
        )
        logger.info(f"Trained: {metrics}")
    app_state["ml_model"] = ml_model

    # Embedder + FAISS
    embedder = TrialEmbedder(EMBEDDING_MODEL)
    app_state["embedder"] = embedder

    meta_path = TRIAL_METADATA_PATH
    idx_path = FAISS_INDEX_PATH
    # Only restore from disk if sentence-transformers loaded successfully (384-dim).
    # When using TF-IDF fallback (512-dim), we must rebuild so query/index dims match.
    can_restore = (
        Path(meta_path).exists()
        and not force_retrain
        and embedder.model is not None
    )
    if can_restore:
        logger.info("Restoring FAISS index from disk …")
        faiss_store = FAISSTrialStore(embedding_dim=384)
        faiss_store.load(idx_path, meta_path)
    else:
        if embedder.model is None:
            logger.info("Building FAISS index with TF-IDF fallback (sentence-transformers unavailable) …")
        else:
            logger.info("Building FAISS index …")
        embeddings = embedder.embed_trials(trials_df)
        faiss_store = FAISSTrialStore(embedding_dim=embeddings.shape[1])
        faiss_store.add_trials(embeddings, trials_df)
        faiss_store.save(idx_path, meta_path)
    app_state["faiss_store"] = faiss_store

    # Ranker, explainer, agent
    app_state["ranker"] = TrialRanker(ml_model=ml_model, retrieval_weight=0.3)
    app_state["explainer"] = TrialMatchExplainer(ml_model, get_feature_names())
    app_state["agent"] = ClinicalTrialAgent(use_llm=False)

    app_state["initialized"] = True
    logger.info("Initialisation complete.")

    return {
        "status": "initialized",
        "n_trials": len(trials_df),
        "n_patients": len(patients_df),
    }


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    await initialize_app()
    yield
    app_state.clear()
    logger.info("TrialMatchAI shut down.")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="TrialMatchAI",
    description="ML + AI Agent System for Clinical Trial Matching",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

from api.routes import router
app.include_router(router, prefix="/api/v1")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=False)
