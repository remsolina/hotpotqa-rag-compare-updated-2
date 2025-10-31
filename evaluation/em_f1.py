from common.metrics import em, f1
def compute(pred: str, gold: str) -> tuple[int, float]:
    return em(pred, gold), f1(pred, gold)
