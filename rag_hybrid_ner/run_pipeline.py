import os
import re
import argparse
import time
from datetime import datetime
from common.config import EVAL_PATH
from common.utils import read_jsonl, write_jsonl, set_global_seed
from common.logging_setup import get_logger
from common.mlflow_utils import mlflow_start_run, log_params, log_metrics, log_text_artifact
from common.metrics import em, f1
from common.semantic_metrics import cosine_similarity, bert_score as bertscore_fn
import numpy as np
from rag_hybrid_ner.ner import NERFilter
from rag_hybrid_ner.retrieve import HybridNERRetriever
from rag_hybrid_ner.generate import answer_with_contexts
logger = get_logger("rag_hybrid_ner.run")

_ABSTAIN = re.compile(r"\b(i\s*(do\s*not|don'?t)\s*know|cannot\s*answer|no\s*answer)\b", re.I)


def run(topk: int, alpha: float):
    set_global_seed()
    ner = NERFilter()
    retriever = HybridNERRetriever("artifacts/rag_hybrid")
    outputs = []
    em_sum = 0.0
    f1_sum = 0.0
    cos_sum = 0.0
    bert_sum = 0.0
    # ✅ add denominators for NaN-safe means
    cos_n = 0
    bert_n = 0

    n = 0
    start = time.time()
    for ex in read_jsonl(EVAL_PATH):
        ents = ner.entities(ex["question"])
        contexts = retriever.topk(ex["question"], ents=ents, k=topk, alpha=alpha)
        ans = answer_with_contexts(ex["question"], contexts)
        
        # --- ✅ Detect abstention early ---
        abstains = bool(_ABSTAIN.search(ans or ""))

        e = em(ans, ex["gold_answer"])
        f = f1(ans, ex["gold_answer"])
        # ✅ semantic metrics
        if abstains:
            cos = 0.0
            bert = 0.0
        else:
            try:
                cos = cosine_similarity(ans, ex["gold_answer"])
            except Exception:
                cos = np.nan
            try:
                bert = bertscore_fn(ans, ex["gold_answer"]) or np.nan
            except Exception:
                bert = np.nan

        em_sum += e
        f1_sum += f
        if not np.isnan(cos):
            cos_sum += cos
            cos_n += 1               # ✅ count valid cosine
        if not np.isnan(bert):
            bert_sum += bert
            bert_n += 1              # ✅ count valid BERTScore
        n += 1
        
        outputs.append({
            "id": ex["id"], 
            "question": ex["question"], 
            "gold_answer": ex["gold_answer"], 
            "answer": ans, 
            "retrieved": contexts,
            "em": e,
            "f1": f,
            "cosine": cos,
            "bertscore": bert})

    dur = time.time() - start
    os.makedirs("outputs/rag_hybrid_ner", exist_ok=True)
    out_path = f"outputs/rag_hybrid_ner/run_rag_hybrid_ner_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
    write_jsonl(out_path, outputs)
    with mlflow_start_run("rag_hybrid_ner"):
        log_params({"variant": "rag_hybrid_ner", "topk": topk, "alpha": alpha})
        log_metrics({
            "em_mean": em_sum / n, 
            "f1_mean": f1_sum / n, 
            # ✅ NaN-safe means for semantic metrics
            "cosine_mean": (cos_sum / cos_n) if cos_n > 0 else 0.0,
            "bertscore_mean": (bert_sum / bert_n) if bert_n > 0 else 0.0,
            "duration_s": dur})
            
        log_text_artifact(f"outputs saved to {out_path}", "notes/run_path.txt")
def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--topk", type=int, default=5)
    p.add_argument("--alpha", type=float, default=0.6)
    return p.parse_args()
if __name__ == "__main__":
    args = parse()
    run(args.topk, args.alpha)
