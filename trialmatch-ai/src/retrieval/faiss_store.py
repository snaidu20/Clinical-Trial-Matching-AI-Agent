"""
FAISS-based vector store for fast approximate nearest-neighbour retrieval of trials.
Falls back to brute-force numpy dot-product if faiss-cpu is not installed.
"""
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Optional
import logging

logger = logging.getLogger(__name__)


class FAISSTrialStore:
    """
    Stores trial embeddings and retrieves the top-k most similar trials
    for a given patient query embedding using inner-product similarity.
    """

    def __init__(self, embedding_dim: int = 384):
        self.embedding_dim = embedding_dim
        self.index = None
        self.trial_metadata: List[Dict] = []
        self._np_embeddings: Optional[np.ndarray] = None
        self.faiss_available = False
        self._try_build_index()

    def _try_build_index(self):
        try:
            import faiss
            self.index = faiss.IndexFlatIP(self.embedding_dim)
            self.faiss_available = True
            logger.info(f"FAISS IndexFlatIP created (dim={self.embedding_dim})")
        except ImportError:
            logger.warning("faiss-cpu not installed — using numpy brute-force search")

    def add_trials(self, embeddings: np.ndarray, trials_df: pd.DataFrame) -> None:
        """Index all trial embeddings."""
        embeddings = embeddings.astype(np.float32)
        self.trial_metadata = trials_df.to_dict("records")

        if self.faiss_available:
            import faiss
            # Rebuild index if dim changed
            if embeddings.shape[1] != self.embedding_dim:
                self.embedding_dim = embeddings.shape[1]
                self.index = faiss.IndexFlatIP(self.embedding_dim)
            self.index.add(embeddings)
            logger.info(f"Added {self.index.ntotal} vectors to FAISS index")
        else:
            self._np_embeddings = embeddings
            logger.info(f"Stored {len(embeddings)} trial embeddings (numpy fallback)")

    def search(self, query_embedding: np.ndarray, top_k: int = 20) -> List[Dict]:
        """Return top-k trials most similar to query_embedding."""
        query = query_embedding.astype(np.float32).reshape(1, -1)

        if self.faiss_available and self.index is not None and self.index.ntotal > 0:
            k = min(top_k, self.index.ntotal)
            scores, indices = self.index.search(query, k)
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if 0 <= idx < len(self.trial_metadata):
                    t = dict(self.trial_metadata[idx])
                    t["retrieval_score"] = float(score)
                    results.append(t)
            return results

        if self._np_embeddings is not None:
            scores = np.dot(self._np_embeddings, query.T).squeeze()
            top_indices = np.argsort(scores)[::-1][:top_k]
            results = []
            for idx in top_indices:
                t = dict(self.trial_metadata[int(idx)])
                t["retrieval_score"] = float(scores[idx])
                results.append(t)
            return results

        return []

    def save(self, index_path: str, metadata_path: str) -> None:
        """Persist the index and trial metadata."""
        Path(index_path).parent.mkdir(parents=True, exist_ok=True)
        if self.faiss_available and self.index is not None:
            import faiss
            faiss.write_index(self.index, index_path)
        elif self._np_embeddings is not None:
            np.save(index_path + ".npy", self._np_embeddings)

        with open(metadata_path, "wb") as f:
            pickle.dump(self.trial_metadata, f)
        logger.info(f"FAISSTrialStore saved → {index_path}")

    def load(self, index_path: str, metadata_path: str) -> None:
        """Load persisted index and metadata."""
        with open(metadata_path, "rb") as f:
            self.trial_metadata = pickle.load(f)

        bin_path = Path(index_path)
        npy_path = Path(index_path + ".npy")

        if self.faiss_available and bin_path.exists():
            import faiss
            self.index = faiss.read_index(str(bin_path))
            logger.info(f"FAISS index loaded: {self.index.ntotal} vectors")
        elif npy_path.exists():
            self._np_embeddings = np.load(str(npy_path))
            logger.info(f"Numpy embeddings loaded: {len(self._np_embeddings)} vectors")
        else:
            logger.warning("No index file found — store is empty")
