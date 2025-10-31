import faiss
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from common.config import EMBED_MODEL
from typing import List, Dict
class SemanticRetriever:
    def __init__(self, artifacts_dir: str):
        self.corpus = pd.read_parquet(f"{artifacts_dir}/corpus.parquet")
        self.index = faiss.read_index(f"{artifacts_dir}/faiss.index")
        self.model = SentenceTransformer(EMBED_MODEL)
    def topk(self, query: str, k: int = 5) -> List[Dict]:
        q = self.model.encode([query], normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
        scores, idx = self.index.search(q, k)
        out = []
        for score, i in zip(scores[0], idx[0]):
            row = self.corpus.iloc[int(i)]
            out.append({"para_id": row["para_id"], "title": row["title"], "text": row["text"], "score": float(score)})
        return out
