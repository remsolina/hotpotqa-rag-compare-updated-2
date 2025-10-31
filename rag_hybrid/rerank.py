from typing import List, Dict
def stable_tiebreak(contexts: List[Dict]) -> List[Dict]:
    return sorted(contexts, key=lambda x: (-x["score"], x["para_id"]))
