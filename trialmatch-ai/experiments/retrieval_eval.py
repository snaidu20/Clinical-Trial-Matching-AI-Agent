"""
Standalone retrieval evaluation: Recall@K and MRR for FAISS trial search.
"""
import sys
import json
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main(output_dir: str = "experiments/results"):
    from src.data_processing.data_loader import load_all_data, generate_eligibility_labels
    from src.retrieval.embedder import TrialEmbedder
    from src.retrieval.faiss_store import FAISSTrialStore

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    trials_df, patients_df = load_all_data()
    pairs_df = generate_eligibility_labels(patients_df, trials_df, n_pairs=5000)
    positives = pairs_df[pairs_df["eligible"] == 1].sample(
        min(300, (pairs_df["eligible"] == 1).sum()), random_state=42
    )

    embedder = TrialEmbedder()
    trial_embs = embedder.embed_trials(trials_df)
    store = FAISSTrialStore(embedding_dim=trial_embs.shape[1])
    store.add_trials(trial_embs, trials_df)

    patients_lut = {r["patient_id"]: r for r in patients_df.to_dict("records")}
    K_VALUES = [1, 5, 10, 20, 50]
    hits = {k: 0 for k in K_VALUES}
    mrr = 0.0
    total = 0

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

    results = {f"recall@{k}": round(hits[k] / max(total, 1), 4) for k in K_VALUES}
    results["mrr"] = round(mrr / max(total, 1), 4)
    results["n_evaluated"] = total

    logger.info("Retrieval Evaluation Results:")
    for k, v in results.items():
        logger.info(f"  {k}: {v}")

    with open(out / "retrieval_eval.json", "w") as f:
        json.dump(results, f, indent=2)

    return results


if __name__ == "__main__":
    main()
