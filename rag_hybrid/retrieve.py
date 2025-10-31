import faiss
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from typing import List, Dict
import pickle
class HybridRetriever:
    def __init__(self, artifacts_dir: str):
        self.corpus = pd.read_parquet(f"{artifacts_dir}/corpus.parquet")
        self.index = faiss.read_index(f"{artifacts_dir}/faiss.index")
        self.model = SentenceTransformer("sentence-transformers/multi-qa-mpnet-base-dot-v1")
        with open(f"{artifacts_dir}/bm25.pkl", "rb") as f:
            self.bm25 = pickle.load(f)
    def topk(self, query: str, k: int = 5, alpha: float = 0.6) -> List[Dict]:
        q = self.model.encode([query], normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
        dscores, didx = self.index.search(q, k)
        dense = [(int(i), float(s)) for i, s in zip(didx[0], dscores[0])]
        tokens = query.split()
        sparse_scores = self.bm25.get_scores(tokens)
        sparse = sorted([(i, float(s)) for i, s in enumerate(sparse_scores)], key=lambda x: x[1], reverse=True)[:k]
        dmin = min([s for _, s in dense]) if dense else 0.0
        dmax = max([s for _, s in dense]) if dense else 1.0
        smin = min([s for _, s in sparse]) if sparse else 0.0
        smax = max([s for _, s in sparse]) if sparse else 1.0
        def norm(v, vmin, vmax):
            return 0.0 if vmax == vmin else (v - vmin) / (vmax - vmin)
        scores = {}
        for i, s in dense:
            scores[i] = alpha * norm(s, dmin, dmax)
        for i, s in sparse:
            scores[i] = scores.get(i, 0.0) + (1 - alpha) * norm(s, smin, smax)
        top = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]
        out = []
        for i, sc in top:
            row = self.corpus.iloc[int(i)]
            out.append({"para_id": row["para_id"], "title": row["title"], "text": row["text"], "score": float(sc)})
        return out
