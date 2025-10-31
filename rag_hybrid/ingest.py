import os
import torch
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
torch.set_num_threads(1)


import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from common.config import DATA_CORPUS_PATH, EMBED_MODEL
from common.utils import set_global_seed
from common.logging_setup import get_logger
logger = get_logger("rag_hybrid.ingest")
def main():
    set_global_seed()
    os.makedirs("artifacts/rag_hybrid", exist_ok=True)
    df = pd.read_parquet(DATA_CORPUS_PATH)
    model = SentenceTransformer(EMBED_MODEL)
    emb = model.encode(df["text"].tolist(), batch_size=32, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True)
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb.astype(np.float32))
    faiss.write_index(index, "artifacts/rag_hybrid/faiss.index")
    df[["para_id", "title", "text"]].to_parquet("artifacts/rag_hybrid/corpus.parquet", index=False)
    tokenized = [t.split() for t in df["text"].tolist()]
    bm25 = BM25Okapi(tokenized)
    import pickle
    with open("artifacts/rag_hybrid/bm25.pkl", "wb") as f:
        pickle.dump(bm25, f)
if __name__ == "__main__":
    main()
