
from sentence_transformers import SentenceTransformer, util
import torch

# Load lightweight embedding model once
model = SentenceTransformer('all-MiniLM-L6-v2')

# Cosine similarity between two texts (-1 to 1)
def cosine_similarity(answer: str, reference: str) -> float:
    emb1 = model.encode(answer, convert_to_tensor=True)
    emb2 = model.encode(reference, convert_to_tensor=True)
    return float(util.pytorch_cos_sim(emb1, emb2).item())


# BERTScore F1 for semantic similarity (0–1)
def bert_score(answer: str, reference: str):
    try:
        from bert_score import score
        P, R, F1 = score([answer], [reference], lang='en', verbose=False)
        return float(F1[0])
    except ImportError:
        return None  
