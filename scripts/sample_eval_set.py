# scripts/sample_eval_set.py
import os
import json
import random
import hashlib
import pandas as pd
import numpy as np
from common.utils import set_global_seed

def to_py(obj):
    """Recursively convert numpy types/arrays into pure Python."""
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return [to_py(x) for x in obj.tolist()]
    if isinstance(obj, (list, tuple)):
        return [to_py(x) for x in obj]
    if isinstance(obj, dict):
        return {k: to_py(v) for k, v in obj.items()}
    return obj

def extract_candidates(row) -> list:
    # Robustly handle nested dict context or flattened columns
    ctx = row.get("context", None)
    titles, paras = [], []

    if isinstance(ctx, dict):
        t_raw = ctx.get("title", None)
        p_raw = ctx.get("sentences", None)
    else:
        t_raw = row.get("context.title", None) or row.get("titles", None)
        p_raw = row.get("context.sentences", None) or row.get("sentences", None)

    # Normalize any numpy/pandas objects to Python lists
    if hasattr(t_raw, "tolist"):
        t_raw = t_raw.tolist()
    if hasattr(p_raw, "tolist"):
        p_raw = p_raw.tolist()

    if isinstance(t_raw, (list, tuple)):
        titles = list(t_raw)
    elif t_raw is not None:
        titles = [t_raw]

    if isinstance(p_raw, (list, tuple)):
        paras = list(p_raw)
    elif p_raw is not None:
        paras = [p_raw]

    out = []
    for t, sents in zip(titles, paras):
        text = " ".join(sents) if isinstance(sents, list) else str(sents)
        out.append({"title": t, "text": text})
    return out

def pick_id(r: pd.Series) -> str:
    if "id" in r and pd.notna(r["id"]):
        return str(r["id"])
    if "_id" in r and pd.notna(r["_id"]):
        return str(r["_id"])
    base = f"{r.get('question','')}|||{r.get('answer','')}"
    return hashlib.md5(base.encode("utf-8")).hexdigest()

def main():
    set_global_seed()
    os.makedirs("data/eval", exist_ok=True)

    df = pd.read_parquet("data/raw/hotpotqa_validation.parquet")

    # Simple deterministic sample of 100
    rows = df.sample(min(1000, len(df)), random_state=42).reset_index(drop=True)

    out_path = "data/eval/eval_1000.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for _, r in rows.iterrows():
            q = r.get("question", "")
            a = r.get("answer", "")
            support = r.get("supporting_facts", {})
            cands = extract_candidates(r)
            item = {
                "id": pick_id(r),
                "question": q,
                "gold_answer": a,
                "supporting_facts": support,
                "candidates": cands
            }
            # Ensure everything is JSON-serializable
            item = to_py(item)
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"✅ Wrote {len(rows)} eval examples to {out_path}")

if __name__ == "__main__":
    main()
