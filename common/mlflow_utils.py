# import os
# import mlflow
# from typing import Dict, Any, Optional

# def mlflow_start_run(run_name: str):
#     os.makedirs("mlruns", exist_ok=True)
#     mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5500"))
#     return mlflow.start_run(run_name=run_name)

# def log_params(d: Dict[str, Any]):
#     mlflow.log_params(d)

# def log_metrics(d: Dict[str, float], step: Optional[int] = None):
#     mlflow.log_metrics(d, step=step)

# def log_text_artifact(text: str, artifact_path: str):
#     path = f"/tmp/{artifact_path.replace('/', '_')}.txt"
#     with open(path, "w", encoding="utf-8") as f:
#         f.write(text)
#     mlflow.log_artifact(path, artifact_path=os.path.dirname(artifact_path))

# def log_file(path: str, artifact_dir: str = ""):
#     mlflow.log_artifact(path, artifact_path=artifact_dir)

import os
import mlflow
from typing import Dict, Any, Optional

def _ensure_experiment() -> str:
    name = os.getenv("MLFLOW_EXPERIMENT_NAME", "hotpotqa_eval")
    exp = mlflow.get_experiment_by_name(name)
    if exp is None:
        try:
            exp_id = mlflow.create_experiment(name)
        except Exception:
            mlflow.set_experiment(name)
            exp = mlflow.get_experiment_by_name(name)
            exp_id = exp.experiment_id if exp else "0"
    else:
        exp_id = exp.experiment_id
    mlflow.set_experiment(name)
    return exp_id

def mlflow_start_run(run_name: str):
    uri = os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns")
    mlflow.set_tracking_uri(uri)
    if uri.startswith("file:"):
        local_path = uri.replace("file:", "").lstrip("/")
        os.makedirs(local_path, exist_ok=True)
    _ensure_experiment()
    return mlflow.start_run(run_name=run_name)

def log_params(d: Dict[str, Any]):
    mlflow.log_params(d)

def log_metrics(d: Dict[str, float], step: Optional[int] = None):
    mlflow.log_metrics(d, step=step)

def log_text_artifact(text: str, artifact_path: str):
    path = f"/tmp/{artifact_path.replace('/', '_')}.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    mlflow.log_artifact(path, artifact_path=os.path.dirname(artifact_path))

def log_file(path: str, artifact_dir: str = ""):
    mlflow.log_artifact(path, artifact_path=artifact_dir)
