# import os
# import argparse
# import json
# import pandas as pd
# from datetime import datetime
# from common.utils import read_jsonl
# from common.mlflow_utils import mlflow_start_run, log_params, log_metrics, log_file
# from evaluation.judge import judge


# def run(variant: str, run_path: str):
#     rows = []
#     for ex in read_jsonl(run_path):
#         score = judge(ex["question"], ex["retrieved"], ex["answer"], ex["gold_answer"])
#         rows.append({
#             "id": ex["id"], 
#             "question": ex["question"],
#             "answer" : ex["answer"],
#             "gold_answer" : ex["gold_answer"],
#             "faithfulness": score["faithfulness"], 
#             "relevance": score["relevance"], 
#             "conciseness": score["conciseness"], 
#             "em": score["em"], 
#             "f1": score["f1"], 
#             "cosine": score.get("cosine"),
#             "bertscore": score.get("bertscore"),
#             "rationale": score["rationale"]
#             })

#     df = pd.DataFrame(rows)
#     os.makedirs(f"reports/{variant}", exist_ok=True)
#     out_csv = f"reports/{variant}/eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
#     df.to_csv(out_csv, index=False)
#     with mlflow_start_run(f"eval_{variant}"):
#         log_params({"variant": variant, "run_path": run_path})
#         log_metrics({
#         "faithfulness_mean": float(pd.to_numeric(df["faithfulness"], errors="coerce").mean()),
#         "relevance_mean":   float(pd.to_numeric(df["relevance"],   errors="coerce").mean()),
#         "conciseness_mean": float(pd.to_numeric(df["conciseness"], errors="coerce").mean()),
#         "em_mean":          float(pd.to_numeric(df["em"],          errors="coerce").mean()),
#         "f1_mean":          float(pd.to_numeric(df["f1"],          errors="coerce").mean()),
#         "cosine_mean":      float(pd.to_numeric(df["cosine"],      errors="coerce").mean()),
#         "bertscore_mean":   float(pd.to_numeric(df["bertscore"],   errors="coerce").mean()),
#         })
#         log_file(out_csv, artifact_dir="reports")
# def parse():
#     p = argparse.ArgumentParser()
#     p.add_argument("--variant", required=True)
#     p.add_argument("--run_path", required=True)
#     return p.parse_args()
# if __name__ == "__main__":
#     args = parse()
#     run(args.variant, args.run_path)

import os
import argparse
import json
import pandas as pd
from datetime import datetime
from common.utils import read_jsonl
from common.mlflow_utils import mlflow_start_run, log_params, log_metrics, log_file

def run(variant: str, run_path: str):
    rows = []
    for ex in read_jsonl(run_path):
        from evaluation.judge import judge
        score = judge(ex["question"], ex["retrieved"], ex["answer"], ex["gold_answer"])
        rows.append({
            "id": ex["id"],
            "question": ex["question"],
            "answer" : ex["answer"],
            "gold_answer" : ex["gold_answer"],
            "faithfulness": score["faithfulness"],
            "relevance": score["relevance"],
            "conciseness": score["conciseness"],
            "em": score["em"],
            "f1": score["f1"],
            "cosine": score.get("cosine"),
            "bertscore": score.get("bertscore"),
            "rationale": score["rationale"]
        })

    df = pd.DataFrame(rows)
    os.makedirs(f"reports/{variant}", exist_ok=True)
    out_csv = f"reports/{variant}/eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    df.to_csv(out_csv, index=False)

    # Normalize faithfulness/relevance (1–5 → 0–1) before combining
    df["agreement"] = (
        0.4 * ((df["faithfulness"] - 1) / 4) +   # normalize to 0–1
        0.4 * ((df["relevance"] - 1) / 4) +
        0.2 * df["bertscore"].fillna(0)
    )

    # ✅ Compute means and stds
    means = {
        "faithfulness_mean": df["faithfulness"].mean(),
        "relevance_mean": df["relevance"].mean(),
        "conciseness_mean": df["conciseness"].mean(),
        "bertscore_mean": df["bertscore"].mean(),
        "cosine_mean": df["cosine"].mean(),
        "em_mean": df["em"].mean(),
        "f1_mean": df["f1"].mean(),
        "agreement_mean": df["agreement"].mean(),
    }

    stds = {
        "faithfulness_std": df["faithfulness"].std(),
        "relevance_std": df["relevance"].std(),
        "conciseness_std": df["conciseness"].std(),
        "bertscore_std": df["bertscore"].std(),
        "cosine_std": df["cosine"].std(),
        "em_std": df["em"].std(),
        "f1_std": df["f1"].std(),
        "agreement_std": df["agreement"].std(),
    }

    # ✅ Print summary nicely in console
    print("\n== Evaluation Summary ==")
    print(f"Variant: {variant}")
    for k, v in means.items():
        s = stds.get(k.replace("mean", "std"), None)
        if s is not None:
            print(f"{k:<25}: {v:.3f} ± {s:.3f}")

    # ✅ Log both mean and std to MLflow
    with mlflow_start_run(f"eval_{variant}"):
        log_params({"variant": variant, "run_path": run_path})
        log_metrics({**means, **stds})
        log_file(out_csv, artifact_dir="reports")

def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True)
    p.add_argument("--run_path", required=True)
    return p.parse_args()

if __name__ == "__main__":
    args = parse()
    run(args.variant, args.run_path)
