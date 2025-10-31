from typing import List, Dict
from common.llm import generate_answer
def answer_with_contexts(question: str, contexts: List[Dict]) -> str:
    ctx = [c["text"] for c in contexts]
    return generate_answer(question, ctx)
