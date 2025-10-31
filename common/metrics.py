import re

# ------------------------------
# Normalize text for fair comparison
# ------------------------------
def normalize(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

# ------------------------------
# Exact Match (EM) metric
# ------------------------------
def em(pred: str, gold: str) -> int:
    return int(normalize(pred) == normalize(gold))

# ------------------------------
# F1 score metric (word-level overlap) / Lexical Similarity Metric
# ------------------------------
def f1(pred: str, gold: str) -> float:
    p = normalize(pred).split()
    g = normalize(gold).split()
    
    # Handle edge cases for empty strings
    if len(p) == 0 and len(g) == 0:
        return 1.0
    if len(p) == 0 or len(g) == 0:
        return 0.0
    common = {}
    for t in p:
        common[t] = common.get(t, 0) + 1
    overlap = 0
    for t in g:
        if common.get(t, 0) > 0:
            overlap += 1
            common[t] -= 1
    prec = overlap / len(p)
    rec = overlap / len(g)
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)
