.PHONY: setup data ingest run eval all test mlflow
setup:
	python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt && python -m spacy download en_core_web_sm
data:
	PYTHONPATH=. python scripts/download_hotpotqa.py
	PYTHONPATH=. python scripts/sample_eval_set.py
	PYTHONPATH=. python scripts/build_corpus.py
ingest:
	python -m $(VARIANT).ingest
run:
	python -m $(VARIANT).run_pipeline --topk $(TOPK) --alpha $(ALPHA)
eval:
	python -m evaluation.run_eval --variant $(VARIANT) --run_path $(RUN_PATH)
all:
	make data
	make ingest VARIANT=rag_semantic
	make ingest VARIANT=rag_hybrid
	make ingest VARIANT=rag_hybrid_ner
	make run VARIANT=rag_semantic TOPK=5 ALPHA=0.6
	make run VARIANT=rag_hybrid TOPK=5 ALPHA=0.6
	make run VARIANT=rag_hybrid_ner TOPK=5 ALPHA=0.6
test:
	PYTHONPATH=. python -m pytest -q
mlflow:
	mlflow ui --backend-store-uri file:./mlruns --host 0.0.0.0 --port 5000

plots:
	PYTHONPATH=. python evaluation/compare_metrics.py
	PYTHONPATH=. python scripts/plot_variant_comparison.py \
  --inputs reports/rag_semantic reports/rag_hybrid reports/rag_hybrid_ner \
  --outdir reports/plots
	
