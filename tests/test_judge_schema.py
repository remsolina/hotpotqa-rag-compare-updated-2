import json
from evaluation.judge import judge
def test_judge_schema_smoke(monkeypatch):
    def fake_judge(*args, **kwargs):
        return {"faithfulness": 3, "relevance": 4, "conciseness": 5, "em": 0, "f1": 0.0, "rationale": "ok"}
    # monkeypatch the lower-level function used inside evaluation.judge
    import common.llm as llm_mod
    monkeypatch.setattr(llm_mod, "judge_answer", lambda q,c,a,g: {"faithfulness": 3, "relevance": 4, "conciseness": 5, "em": 0, "f1": 0.0, "rationale": "ok"})
    out = judge("q", [{"text": "ctx"}], "a", "g")
    assert set(out.keys()) == {"faithfulness","relevance","conciseness","em","f1","rationale"}
