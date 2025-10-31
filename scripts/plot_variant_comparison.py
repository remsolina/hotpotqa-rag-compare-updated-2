#!/usr/bin/env python3
# scripts/plot_variant_comparison.py

import os
import glob
import argparse
import math
import pandas as pd
import matplotlib.pyplot as plt

def _read_variant_frames(variant_dir: str) -> pd.DataFrame:
    all_csv = sorted(glob.glob(os.path.join(variant_dir, "*.csv")))
    frames = []
    for path in all_csv:
        try:
            df = pd.read_csv(path)
            df["__source_file"] = os.path.basename(path)
            frames.append(df)
        except Exception:
            continue
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)

def _ensure_agreement(df: pd.DataFrame) -> pd.DataFrame:
    if "agreement" not in df.columns:
        fa = (df["faithfulness"] - 1.0) / 4.0
        re = (df["relevance"] - 1.0) / 4.0
        be = df["bertscore"].fillna(0.0)
        df["agreement"] = 0.4 * fa + 0.4 * re + 0.2 * be
    return df

def _agg_variant(name: str, df: pd.DataFrame) -> dict:
    n = len(df)
    if n == 0:
        return {"variant": name}
    means = {
        "faithfulness_mean": df["faithfulness"].mean(),
        "relevance_mean": df["relevance"].mean(),
        "conciseness_mean": df["conciseness"].mean(),
        "bertscore_mean": df["bertscore"].mean(),
        "cosine_mean": df["cosine"].mean(),
        "em_mean": df["em"].mean(),
        "f1_mean": df["f1"].mean(),
        "agreement_mean": df["agreement"].mean(),
        "n": n,
    }
    stds = {
        "faithfulness_std": df["faithfulness"].std(ddof=1),
        "relevance_std": df["relevance"].std(ddof=1),
        "conciseness_std": df["conciseness"].std(ddof=1),
        "bertscore_std": df["bertscore"].std(ddof=1),
        "cosine_std": df["cosine"].std(ddof=1),
        "em_std": df["em"].std(ddof=1),
        "f1_std": df["f1"].std(ddof=1),
        "agreement_std": df["agreement"].std(ddof=1),
    }
    sems = {k.replace("_std", "_sem"): v / math.sqrt(n) if n > 0 else float("nan")
            for k, v in stds.items()}
    ci95 = {k.replace("_sem", "_ci95"): 1.96 * v for k, v in sems.items()}
    out = {"variant": name}
    out.update(means)
    out.update(stds)
    out.update(sems)
    out.update(ci95)
    return out

def _bar_with_error(xlabels, means, errs, title, ylabel, outpath):
    plt.figure()
    xs = range(len(xlabels))
    plt.bar(xs, means, yerr=errs, capsize=4)
    plt.xticks(list(xs), xlabels, rotation=0)
    plt.title(title)
    plt.ylabel(ylabel)
    plt.tight_layout()
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    plt.savefig(outpath, dpi=200)
    plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True,
                        help="List of variant report directories, e.g. reports/rag_semantic ...")
    parser.add_argument("--outdir", default="reports/plots",
                        help="Directory to save plots and summary CSV")
    args = parser.parse_args()

    rows = []
    names = []
    for variant_dir in args.inputs:
        name = os.path.basename(variant_dir.rstrip("/"))
        df = _read_variant_frames(variant_dir)
        if df.empty:
            continue
        df = _ensure_agreement(df)
        rows.append(_agg_variant(name, df))
        names.append(name)

    if not rows:
        print("No data found. Check your --inputs.")
        return

    summary = pd.DataFrame(rows).sort_values("variant").reset_index(drop=True)
    os.makedirs(args.outdir, exist_ok=True)
    summary_path = os.path.join(args.outdir, "summary_metrics.csv")
    summary.to_csv(summary_path, index=False)
    print("Wrote summary:", summary_path)
    print(summary)

    xlabels = summary["variant"].tolist()

    # Use std for dispersion (you can switch to ci95_* if you prefer error bars as 95% CI)
    _bar_with_error(
        xlabels=xlabels,
        means=summary["agreement_mean"].tolist(),
        errs=summary["agreement_std"].tolist(),
        title="Agreement (mean ± std)",
        ylabel="agreement (0–1)",
        outpath=os.path.join(args.outdir, "agreement_mean_std.png"),
    )

    _bar_with_error(
        xlabels=xlabels,
        means=summary["bertscore_mean"].tolist(),
        errs=summary["bertscore_std"].tolist(),
        title="BERTScore (mean ± std)",
        ylabel="bertscore (0–1)",
        outpath=os.path.join(args.outdir, "bertscore_mean_std.png"),
    )

    _bar_with_error(
        xlabels=xlabels,
        means=summary["f1_mean"].tolist(),
        errs=summary["f1_std"].tolist(),
        title="F1 (mean ± std)",
        ylabel="F1 (0–1)",
        outpath=os.path.join(args.outdir, "f1_mean_std.png"),
    )

    _bar_with_error(
        xlabels=xlabels,
        means=summary["em_mean"].tolist(),
        errs=summary["em_std"].tolist(),
        title="Exact Match (mean ± std)",
        ylabel="EM (0–1)",
        outpath=os.path.join(args.outdir, "em_mean_std.png"),
    )

    _bar_with_error(
        xlabels=xlabels,
        means=summary["faithfulness_mean"].tolist(),
        errs=summary["faithfulness_std"].tolist(),
        title="Faithfulness (mean ± std)",
        ylabel="score (1–5)",
        outpath=os.path.join(args.outdir, "faithfulness_mean_std.png"),
    )

    _bar_with_error(
        xlabels=xlabels,
        means=summary["relevance_mean"].tolist(),
        errs=summary["relevance_std"].tolist(),
        title="Relevance (mean ± std)",
        ylabel="score (1–5)",
        outpath=os.path.join(args.outdir, "relevance_mean_std.png"),
    )

    _bar_with_error(
        xlabels=xlabels,
        means=summary["conciseness_mean"].tolist(),
        errs=summary["conciseness_std"].tolist(),
        title="Conciseness (mean ± std)",
        ylabel="score (1–5)",
        outpath=os.path.join(args.outdir, "conciseness_mean_std.png"),
    )

if __name__ == "__main__":
    main()
