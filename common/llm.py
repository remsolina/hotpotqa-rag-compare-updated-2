import os
import re
import json
from typing import List
from openai import OpenAI
from common.config import OPENAI_API_KEY, MODEL_NAME_OPENAI
from common.metrics import em, f1
from common.semantic_metrics import cosine_similarity, bert_score as bertscore_fn
import numpy as np

_client = None
def _get_client():
    global _client
    if _client is None:
        _client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else OpenAI()
    return _client

def generate_answer(question: str, contexts: List[str]) -> str:
    """
    Generates a concise, grounded answer using an OpenAI model.
    
    Steps:
    1. Builds a prompt that provides retrieved context paragraphs.
    2. Instructs the model to answer only from the given context.
    3. Returns the model's concise answer string.
    """
    client = _get_client()
    prompt = "You are a concise QA assistant.\nAnswer using ONLY the provided context.\nIf unknown, say \"I don't know\".\n\n"
    prompt += "Context:\n"
    for i, c in enumerate(contexts):
        prompt += f"[{i+1}] {c}\n"
    prompt += f"\nQuestion: {question}\nAnswer:"
    resp = client.chat.completions.create(
        model=MODEL_NAME_OPENAI, 
        messages=[{"role": "user", "content": prompt}], 
        temperature=0.2
        )
    return resp.choices[0].message.content.strip()


_JSON_RE = re.compile(r"\{.*?\}", re.DOTALL)
_ABSTAIN = re.compile(r"\b(i\s*(do\s*not|don'?t)\s*know|cannot\s*answer|no\s*answer)\b", re.I)


def _coerce_1to5(x, default=3):
    try:
        v = int(float(str(x).strip()))
        return min(5, max(1, v))
    except Exception:
        return int(default)

def _coerce_01(x, default: int) -> int:
    if x is None:
        return int(default)
    if isinstance(x, (int, float)):
        return 1 if float(x) >= 0.5 else 0
    xs = str(x).strip().lower()
    if xs in {"1","true","yes","y"}: return 1
    if xs in {"0","false","no","n"}: return 0
    try:
        return 1 if float(xs) >= 0.5 else 0
    except Exception:
        return int(default)

def _coerce_float(x, default: float) -> float:
    try:
        return float(str(x).strip()) if x is not None else float(default)
    except Exception:
        return float(default)

def judge_answer(question: str, contexts: List[str], system_answer: str, gold_answer: str) -> dict:
    client = _get_client()
    ctx_blob = "\n".join([f"[{i+1}] {c}" for i, c in enumerate(contexts)])
    with open("common/judge_prompt.txt", "r", encoding="utf-8") as f:
        template = f.read()
    filled = (template
              .replace("{{question}}", question)
              .replace("{{context}}", ctx_blob)
              .replace("{{gold}}", gold_answer)
              .replace("{{answer}}", system_answer))

    # Try to force JSON if model supports it; ignore errors if not supported.
    kwargs = {
        "model": MODEL_NAME_OPENAI,
        "messages": [{"role": "user", "content": filled}],
        "temperature": 0.0,
    }
    try:
        kwargs["response_format"] = {"type": "json_object"}
    except Exception:
        pass

    resp = client.chat.completions.create(**kwargs)
    content = resp.choices[0].message.content.strip()

    # Extract JSON safely (handles stray prose or fences)
    try:
        try:
            data = json.loads(content)
        except Exception:
            m = _JSON_RE.search(content)
            if not m:
                raise ValueError("No JSON object in response")
            data = json.loads(m.group(0))
    except Exception:
        data = {"faithfulness": 1, "relevance": 1, "conciseness": 1, "rationale": "fallback parse"}

    # Clamp judge scores to 1–5
    data["faithfulness"] = _coerce_1to5(data.get("faithfulness"), 1)
    data["relevance"]    = _coerce_1to5(data.get("relevance"), 1)
    data["conciseness"]  = _coerce_1to5(data.get("conciseness"), 1)
    if "rationale" not in data:
        data["rationale"] = "no rationale"

    # Compute lexical metrics locally (ignore any LLM-provided EM/F1)
    data["em"] = _coerce_01(None, em(system_answer, gold_answer))
    data["f1"] = _coerce_float(None, f1(system_answer, gold_answer))

    # Semantic metrics
    try:
        cos = float(cosine_similarity(system_answer, gold_answer))
    except Exception:
        cos = float("nan")
    try:
        bs = bertscore_fn(system_answer, gold_answer)
        bsv = float(bs) if bs is not None else float("nan")
    except Exception:
        bsv = float("nan")

    # Zero semantics on explicit abstentions
    if _ABSTAIN.search(system_answer or ""):
        cos = 0.0
        bsv = 0.0
        # penalize judge scores
        data["faithfulness"] = 1
        data["relevance"] = 1
        data["conciseness"] = 5
        data["rationale"] = (data.get("rationale") or "").strip()
        if data["rationale"]:
            data["rationale"] += " | Abstention detected; penalized."
        else:
            data["rationale"] = "Abstention detected; penalized."

    data["cosine"] = cos
    data["bertscore"] = bsv
    return data