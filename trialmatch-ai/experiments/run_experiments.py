"""
Full experiment pipeline for TrialMatchAI.
Runs all steps end-to-end and saves results to experiments/results/.
"""
import sys
import json
import logging
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def run_pipeline(
    n_trials: int = 500,
    n_patients: int = 1000,
    output_dir: str = "experiments/results",
):
    """Run the complete TrialMatchAI experiment pipeline."""
    from config import MODELS_DIR
    from src.data_processing.data_loader import load_all_data, generate_eligibility_labels
    from src.feature_engineering.feature_builder import (
        build_feature_matrix, get_feature_names, build_combined_features,
    )
    from src.ml_models.model_trainer import compare_all_models, train_and_evaluate
    from src.ml_models.eligibility_model import load_model
    from src.retrieval.embedder import TrialEmbedder
    from src.retrieval.faiss_store import FAISSTrialStore
    from src.ranking.ranker import TrialRanker
    from src.agents.trial_agent import ClinicalTrialAgent
    from src.explainability.shap_explainer import TrialMatchExplainer

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("  TRIALMATCHAI — EXPERIMENT PIPELINE")
    logger.info("=" * 60)

    # ── Step 1: Data ──────────────────────────────────────────────────────
    logger.info("\n[1/6] Loading / generating data …")
    trials_df, patients_df = load_all_data(n_trials, n_patients)

    # ── Step 2: Labels ────────────────────────────────────────────────────
    logger.info("\n[2/6] Generating eligibility labels …")
    pairs_df = generate_eligibility_labels(patients_df, trials_df, n_pairs=15000)
    pairs_df.to_csv(out / "eligibility_pairs.csv", index=False)
    logger.info(f"  Positive rate: {pairs_df['eligible'].mean():.1%}")

    # ── Step 3: Features ──────────────────────────────────────────────────
    logger.info("\n[3/6] Building feature matrix …")
    X, y = build_feature_matrix(pairs_df, patients_df, trials_df)
    np.save(out / "X.npy", X)
    np.save(out / "y.npy", y)

    # ── Step 4: Model comparison ──────────────────────────────────────────
    logger.info("\n[4/6] Training & comparing models …")
    cmp_df = compare_all_models(X, y, models_dir=str(MODELS_DIR))
    cmp_df.to_csv(out / "model_comparison.csv", index=False)

    best_row = cmp_df.loc[cmp_df["roc_auc"].idxmax()]
    best_name = best_row["model_name"]
    logger.info(
        f"  Best: {best_name}  ROC-AUC={best_row['roc_auc']:.4f}  "
        f"F1={best_row['f1']:.4f}"
    )

    # ── Step 5: Retrieval evaluation ──────────────────────────────────────
    logger.info("\n[5/6] Evaluating retrieval …")
    ml_model = load_model(str(MODELS_DIR / f"{best_name}.pkl"))
    embedder = TrialEmbedder()
    embeddings = embedder.embed_trials(trials_df)
    store = FAISSTrialStore(embedding_dim=embeddings.shape[1])
    store.add_trials(embeddings, trials_df)

    patients_lut = {r["patient_id"]: r for r in patients_df.to_dict("records")}
    K_VALUES = [5, 10, 20]
    hits = {k: 0 for k in K_VALUES}
    mrr = 0.0
    total = 0

    positives = pairs_df[pairs_df["eligible"] == 1].sample(
        min(300, (pairs_df["eligible"] == 1).sum()), random_state=42
    )
    for _, pair in positives.iterrows():
        patient = patients_lut.get(pair["patient_id"])
        if patient is None:
            continue
        emb = embedder.embed_patient(patient)
        cands = store.search(emb, top_k=max(K_VALUES))
        ids = [c["trial_id"] for c in cands]
        for k in K_VALUES:
            if pair["trial_id"] in ids[:k]:
                hits[k] += 1
        try:
            mrr += 1.0 / (ids.index(pair["trial_id"]) + 1)
        except ValueError:
            pass
        total += 1

    ret_results = {f"recall@{k}": round(hits[k] / max(total, 1), 4) for k in K_VALUES}
    ret_results["mrr"] = round(mrr / max(total, 1), 4)
    ret_results["n_evaluated"] = total
    logger.info(f"  Retrieval: {ret_results}")
    with open(out / "retrieval_results.json", "w") as f:
        json.dump(ret_results, f, indent=2)

    # ── Step 6: End-to-end demo ───────────────────────────────────────────
    logger.info("\n[6/6] End-to-end demo …")
    ranker = TrialRanker(ml_model=ml_model, retrieval_weight=0.3)
    explainer = TrialMatchExplainer(ml_model, get_feature_names())
    agent = ClinicalTrialAgent()

    demo_patient = patients_df.iloc[0].to_dict()
    emb = embedder.embed_patient(demo_patient)
    cands = store.search(emb, top_k=30)
    ranked = ranker.rank_trials(demo_patient, cands, top_k=5)

    analyses = []
    for trial in ranked:
        feats = build_combined_features(demo_patient, trial)
        shap_res = explainer.explain_prediction(feats)
        prob = float(trial.get("eligibility_score", 0.5))
        analysis = agent.analyze_match(
            demo_patient, trial, prob, shap_res.get("feature_importances")
        )
        analyses.append(analysis)

    report = agent.generate_patient_report(demo_patient, ranked, analyses)
    logger.info("\n" + report)
    (out / "sample_report.txt").write_text(report, encoding="utf-8")

    # Summary
    summary = {
        "n_trials": int(len(trials_df)),
        "n_patients": int(len(patients_df)),
        "n_pairs": int(len(pairs_df)),
        "positive_rate": round(float(pairs_df["eligible"].mean()), 4),
        "feature_dim": int(X.shape[1]),
        "best_model": best_name,
        "best_roc_auc": round(float(best_row["roc_auc"]), 4),
        "best_f1": round(float(best_row["f1"]), 4),
        "retrieval": ret_results,
    }
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    logger.info("\n" + "=" * 60)
    logger.info(f"  Results saved to: {out}")
    logger.info("=" * 60)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-trials",   type=int, default=500)
    ap.add_argument("--n-patients", type=int, default=1000)
    ap.add_argument("--output-dir", default="experiments/results")
    args = ap.parse_args()
    run_pipeline(args.n_trials, args.n_patients, args.output_dir)
