import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Reuse your MLflow helpers
from common.mlflow_utils import mlflow_start_run, log_params, log_metrics, log_file

BASE_DIR = "reports"
VARIANTS = ["rag_semantic", "rag_hybrid", "rag_hybrid_ner"]  # adjust if you rename

def latest_csv(path):
    files = sorted(glob.glob(os.path.join(path, "*.csv")))
    if not files:
        raise FileNotFoundError(f"No CSVs in {path}")
    return files[-1]

def main():
    rows = []
    per_variant_details = {}

    for v in VARIANTS:
        csv_path = latest_csv(os.path.join(BASE_DIR, v))
        df = pd.read_csv(csv_path)

        # Core metrics for interview
        faith_mean = float(pd.to_numeric(df["faithfulness"], errors="coerce").mean())
        rel_mean   = float(pd.to_numeric(df["relevance"],    errors="coerce").mean())
        bert_mean  = float(pd.to_numeric(df["bertscore"],    errors="coerce").mean())

        # Normalized 0–1 agreement score
        agreement = np.mean([faith_mean/5.0, rel_mean/5.0, bert_mean])

        rows.append({
            "variant": v,
            "faithfulness_mean": faith_mean,
            "relevance_mean": rel_mean,
            "bertscore_mean": bert_mean,
            "agreement": agreement,
            "source_csv": csv_path
        })

        per_variant_details[v] = {
            "faithfulness_std": float(pd.to_numeric(df["faithfulness"], errors="coerce").std()),
            "relevance_std":    float(pd.to_numeric(df["relevance"],    errors="coerce").std()),
            "bertscore_std":    float(pd.to_numeric(df["bertscore"],    errors="coerce").std()),
        }

    summary = pd.DataFrame(rows)
    summary_dir = os.path.join(BASE_DIR, "summary")
    os.makedirs(summary_dir, exist_ok=True)

    # Save summary CSV
    summary_csv = os.path.join(summary_dir, "summary_metrics.csv")
    summary.to_csv(summary_csv, index=False)

    # Plot comparison chart
    plt.figure(figsize=(9, 5))
    x = np.arange(len(summary))
    width = 0.22

    plt.bar(x - width, summary["faithfulness_mean"], width, label="Faithfulness")
    plt.bar(x,         summary["relevance_mean"],    width, label="Relevance")
    plt.bar(x + width, summary["bertscore_mean"],    width, label="BERTScore")

    plt.xticks(x, summary["variant"], rotation=15)
    plt.ylabel("Average Score")
    plt.title("RAG Variant Comparison (Faithfulness / Relevance / BERTScore)")
    plt.legend()
    plt.tight_layout()

    plot_path = os.path.join(summary_dir, "rag_comparison.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()

    # Pick best variant by agreement
    best_row = summary.sort_values("agreement", ascending=False).iloc[0]
    best_variant = best_row["variant"]

    # ---- MLflow logging ----
    with mlflow_start_run("compare_variants"):
        # params: pointers + best pick
        params = {"best_variant": best_variant}
        # include source files for traceability
        for r in rows:
            params[f"{r['variant']}_source_csv"] = r["source_csv"]
        log_params(params)

        # metrics: per-variant means (+ agreement)
        m = {}
        for r in rows:
            v = r["variant"]
            m[f"{v}_faithfulness_mean"] = r["faithfulness_mean"]
            m[f"{v}_relevance_mean"]    = r["relevance_mean"]
            m[f"{v}_bertscore_mean"]    = r["bertscore_mean"]
            m[f"{v}_agreement"]         = r["agreement"]
            # optional: log std as well
            m[f"{v}_faithfulness_std"]  = per_variant_details[v]["faithfulness_std"]
            m[f"{v}_relevance_std"]     = per_variant_details[v]["relevance_std"]
            m[f"{v}_bertscore_std"]     = per_variant_details[v]["bertscore_std"]
        log_metrics(m)

        # artifacts: summary CSV + plot
        log_file(summary_csv, artifact_dir="reports/summary")
        log_file(plot_path,   artifact_dir="reports/summary")

    print("== Summary ==")
    print(summary[["variant","faithfulness_mean","relevance_mean","bertscore_mean","agreement"]].round(3))
    print(f"\nBest by agreement: {best_variant}")

if __name__ == "__main__":
    main()
