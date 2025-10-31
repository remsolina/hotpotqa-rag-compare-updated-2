# HotpotQA RAG Compare
This project compares three RAG variants on HotpotQA (distractor split):
1. rag_semantic — dense (FAISS + sentence-transformers)
2. rag_hybrid — dense + BM25 blended re-ranker
3. rag_hybrid_ner — NER pre-filter + hybrid re-ranker
All runs are tracked in MLflow and evaluated with EM/F1 and an LLM-as-judge.
## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
cp .env.example .env
# set OPENAI_API_KEY in .env
make data
make ingest VARIANT=rag_semantic
make run VARIANT=rag_semantic TOPK=5
make eval VARIANT=rag_semantic RUN_PATH=$(ls -t outputs/rag_semantic/*.jsonl | head -n1)
# repeat for other variants
```
## Docker (optional)
```bash
docker compose -f docker/docker-compose.yml up --build
# exec into app container and run the same make commands
```
## Make targets
- `make setup` — create venv, install deps, download spaCy model
- `make data` — download HotpotQA, sample eval 100, build corpus
- `make ingest VARIANT=...` — build indices
- `make run VARIANT=... TOPK=5 ALPHA=0.6` — run a pipeline and log to MLflow
- `make eval VARIANT=... RUN_PATH=...` — LLM judge + EM/F1 + MLflow
- `make all` — run all three variants E2E
- `make test` — run unit tests
- `make mlflow` — start local MLflow UI
## Judge schema
The judge must return valid JSON:
```json
{
  "faithfulness": 1,
  "relevance": 1,
  "conciseness": 1,
  "em": 0,
  "f1": 0.0,
  "rationale": "short explanation"
}
```
## Folders
- `data/raw` — raw HotpotQA parquet
- `data/eval` — sampled 100 questions JSONL
- `data/corpus` — deduplicated paragraph corpus
- `artifacts/<variant>` — indices
- `outputs/<variant>` — per-run results JSONL
- `reports/<variant>` — evaluation CSVs
## Notes
- CPU-only by default
- Deterministic sampling with fixed seeds
- Swap models in `common/config.py`
