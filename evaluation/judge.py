from typing import List, Dict
from common.llm import judge_answer
def judge(question: str, contexts: List[Dict], system_answer: str, gold_answer: str) -> dict:
    texts = [c["text"] for c in contexts]
    return judge_answer(question, texts, system_answer, gold_answer)
