import faiss
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from typing import List, Dict
import pickle
class HybridNERRetriever:
    def __init__(self, artifacts_dir: str):
        self.corpus = pd.read_parquet(f"{artifacts_dir}/corpus.parquet")
        self.index = faiss.read_index(f"{artifacts_dir}/faiss.index")
        self.model = SentenceTransformer("sentence-transformers/multi-qa-mpnet-base-dot-v1")
        with open(f"{artifacts_dir}/bm25.pkl", "rb") as f:
            self.bm25 = pickle.load(f)
    def _filter_by_entities(self, ents: List[str]) -> pd.DataFrame:
        if not ents:
            return self.corpus
        m = pd.Series([False] * len(self.corpus))
        lower = self.corpus["text"].str.lower()
        for e in ents:
            m = m | lower.str.contains(e, regex=False)
        sub = self.corpus[m]
        return sub if len(sub) >= 50 else self.corpus
    def topk(self, query: str, ents: List[str], k: int = 5, alpha: float = 0.6) -> List[Dict]:
        sub = self._filter_by_entities(ents)
        qvec = self.model.encode([query], normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
        dscores, didx = self.index.search(qvec, max(k * 10, 50))
        dense = []
        idx_map = sub.index.to_list()
        for s, i in zip(dscores[0], didx[0]):
            if int(i) in idx_map:
                dense.append((int(i), float(s)))
            if len(dense) >= k:
                break
        tokens = query.split()
        sparse_scores = self.bm25.get_scores(tokens)
        sparse_pairs = [(i, float(sparse_scores[i])) for i in idx_map]
        sparse_pairs = sorted(sparse_pairs, key=lambda x: x[1], reverse=True)[:max(k * 5, 50)]
        dmin = min([s for _, s in dense]) if dense else 0.0
        dmax = max([s for _, s in dense]) if dense else 1.0
        smin = min([s for _, s in sparse_pairs]) if sparse_pairs else 0.0
        smax = max([s for _, s in sparse_pairs]) if sparse_pairs else 1.0
        def norm(v, vmin, vmax):
            return 0.0 if vmax == vmin else (v - vmin) / (vmax - vmin)
        scores = {}
        for i, s in dense:
            scores[i] = alpha * norm(s, dmin, dmax)
        for i, s in sparse_pairs:
            scores[i] = scores.get(i, 0.0) + (1 - alpha) * norm(s, smin, smax)
        top = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]
        out = []
        for i, sc in top:
            row = self.corpus.iloc[int(i)]
            out.append({"para_id": row["para_id"], "title": row["title"], "text": row["text"], "score": float(sc)})
        return out
