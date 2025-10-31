import os
from dotenv import load_dotenv
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
MODEL_NAME_OPENAI = os.getenv("MODEL_NAME_OPENAI", "gpt-4o-mini")
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/multi-qa-mpnet-base-dot-v1")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns")
SEED = int(os.getenv("SEED", "42"))
TOPK_DEFAULT = int(os.getenv("TOPK_DEFAULT", "5"))
ALPHA_DEFAULT = float(os.getenv("ALPHA_DEFAULT", "0.6"))
DATA_CORPUS_PATH = "data/corpus/corpus.parquet"
EVAL_PATH = "data/eval/eval_100.jsonl"

MODEL_NAME_OPENAI_JUDGE = os.getenv("MODEL_NAME_OPENAI_JUDGE", MODEL_NAME_OPENAI)
