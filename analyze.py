"""Summarise results/results.csv into tables and slide-ready charts.

    python analyze.py                # uses results/results.csv
    python analyze.py --model gemini-2.5-flash

Outputs (in results/):
  summary.csv        per strategy: accuracy (+95% CI), tool correctness,
                     hallucination rates, tokens, latency
  by_category.csv    accuracy per question category x strategy
  mcnemar.csv        paired significance tests between strategies
  failures.csv       every wrong answer, for the "what went wrong" slide
  charts/*.png       accuracy, tool use, hallucination, tokens, category, trade-off
"""
import argparse
import itertools
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

ORDER = ["baseline", "cot", "expert"]
LABELS = {"baseline": "Baseline", "cot": "Chain-of-Thought", "expert": "Expert persona"}
# categorical slots 1-3 of the reference palette (validated for all pairs)
COLORS = {"baseline": "#257de0", "cot": "#f47230", "expert": "#00b894"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.size": 13, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 16, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 26,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False,
})


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return (c - h, c + h)


def summarise(df):
    rows = []
    for s in [s for s in ORDER if s in df.strategy.unique()]:
        d = df[df.strategy == s]
        n, k = len(d), int(d.correct.sum())
        lo, hi = wilson(k, n)
        nums = d.numbers_total.sum()
        rows.append({
            "strategy": s, "runs": n,
            "accuracy": k / n, "acc_ci_low": lo, "acc_ci_high": hi,
            "tool_correct": d.tool_correct.mean(),
            "no_tool_called": 1 - d.any_tool_called.mean(),
            "unsupported_number_rate": d.numbers_unsupported.sum() / nums if nums else 0.0,
            "responses_with_unsupported": d.hallucinated.mean(),
            "mean_total_tokens": d.total_tokens.mean(),
            "mean_input_tokens": d.input_tokens.mean(),
            "mean_output_tokens": d.output_tokens.mean(),
            "mean_llm_calls": d.llm_calls.mean(),
            "mean_latency_s": d.latency_s.mean(),
            "errors": int(d.error.notna().sum()),
            "tokens_per_correct": d.total_tokens.sum() / k if k else np.nan,
        })
    return pd.DataFrame(rows)


def mcnemar(df):
    piv = df.pivot_table(index=["id", "repeat"], columns="strategy", values="correct", aggfunc="first")
    out = []
    for a, b in itertools.combinations([s for s in ORDER if s in piv.columns], 2):
        p = piv[[a, b]].dropna().astype(bool)
        only_a = int((p[a] & ~p[b]).sum())
        only_b = int((~p[a] & p[b]).sum())
        pval = binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
        out.append({"a": a, "b": b, "pairs": len(p), f"only_a_correct": only_a,
                    "only_b_correct": only_b, "p_value_exact_mcnemar": round(pval, 4),
                    "significant_0.05": pval < 0.05})
    return pd.DataFrame(out)


# ------------------------------------------------------------------ charts

def _bar(ax, strategies, values, fmt, err=None):
    x = np.arange(len(strategies))
    bars = ax.bar(x, values, width=0.55, color=[COLORS[s] for s in strategies],
                  edgecolor="white", linewidth=2)
    if err is not None:
        ax.errorbar(x, values, yerr=err, fmt="none", ecolor=INK2, elinewidth=1.5, capsize=6)
    top = (np.array(values) + (err[1] if err is not None else 0)).max()
    for xi, v in zip(x, values):
        if err is None:
            ax.text(xi, v + top * 0.03, fmt(v), ha="center", va="bottom", color=INK,
                    fontsize=13, fontweight="bold")
        else:  # label in the middle of the bar, clear of the CI whisker at the top
            ax.text(xi, v / 2, fmt(v), ha="center", va="center",
                    color="white", fontsize=16, fontweight="bold")
    ax.set_xticks(x, [LABELS[s] for s in strategies])
    ax.tick_params(axis="x", length=0)
    return bars


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def charts(summary, bycat, outdir, model):
    os.makedirs(outdir, exist_ok=True)
    S = list(summary.strategy)
    pct = lambda v: f"{v:.0%}"
    sub = f"{model} · n = {int(summary.runs.iloc[0])} runs per strategy"

    fig, ax = plt.subplots(figsize=(10, 5.6))
    acc = summary.accuracy.values
    err = np.vstack([acc - summary.acc_ci_low.values, summary.acc_ci_high.values - acc])
    _bar(ax, S, acc, pct, err)
    ax.set_ylim(0, 1.08)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("Answer accuracy by prompting strategy")
    ax.text(0, 1.02, sub + " · bars show 95% Wilson CI", transform=ax.transAxes, color=INK2, fontsize=11)
    save(fig, f"{outdir}/accuracy.png")

    fig, ax = plt.subplots(figsize=(10, 5.6))
    _bar(ax, S, summary.tool_correct.values, pct)
    ax.set_ylim(0, 1.12)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("Called the correct tool(s)")
    ax.text(0, 1.02, sub, transform=ax.transAxes, color=INK2, fontsize=11)
    save(fig, f"{outdir}/tool_correctness.png")

    fig, ax = plt.subplots(figsize=(10, 5.6))
    vals = summary.responses_with_unsupported.values
    _bar(ax, S, vals, pct)
    ax.set_ylim(0, max(0.1, vals.max()) * 1.2)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("Responses containing an unsupported number")
    ax.text(0, 1.02, "number not found in any tool output (hallucination proxy) · " + sub,
            transform=ax.transAxes, color=INK2, fontsize=11)
    save(fig, f"{outdir}/hallucination.png")

    fig, ax = plt.subplots(figsize=(10, 5.6))
    vals = summary.mean_total_tokens.values
    _bar(ax, S, vals, lambda v: f"{v:,.0f}")
    ax.set_ylim(0, vals.max() * 1.18)
    ax.set_title("Average tokens per question")
    ax.text(0, 1.02, "input + output across all model calls · " + sub, transform=ax.transAxes,
            color=INK2, fontsize=11)
    save(fig, f"{outdir}/tokens.png")

    # accuracy by category: grouped bars, legend + direct value labels
    cats = list(bycat.index)
    fig, ax = plt.subplots(figsize=(12, 5.8))
    w = 0.8 / len(S)
    x = np.arange(len(cats))
    for i, s in enumerate(S):
        v = bycat[s].values
        ax.bar(x + (i - (len(S) - 1) / 2) * w, v, width=w, color=COLORS[s],
               edgecolor="white", linewidth=2, label=LABELS[s])
    ax.set_xticks(x, [c.replace("_", "\n") for c in cats])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 1.0)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("Accuracy by question category", pad=44)
    ax.legend(ncol=len(S), loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.2)
    save(fig, f"{outdir}/accuracy_by_category.png")

    # accuracy vs cost trade-off
    fig, ax = plt.subplots(figsize=(10, 5.6))
    for _, r in summary.iterrows():
        ax.scatter(r.mean_total_tokens, r.accuracy, s=180, color=COLORS[r.strategy],
                   edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(LABELS[r.strategy], (r.mean_total_tokens, r.accuracy), xytext=(10, 6),
                    textcoords="offset points", color=INK, fontsize=12)
    ax.grid(True, axis="both")
    ax.set_xlabel("Average tokens per question")
    ax.set_ylabel("Accuracy")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    xs = summary.mean_total_tokens
    ax.set_xlim(xs.min() * 0.85, xs.max() * 1.2)
    ax.set_ylim(max(0, summary.accuracy.min() - 0.15), min(1.05, summary.accuracy.max() + 0.1))
    ax.set_title("Accuracy vs. cost (up and left is better)")
    save(fig, f"{outdir}/accuracy_vs_tokens.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/results.csv")
    ap.add_argument("--model", default=None, help="filter to one model if several were run")
    args = ap.parse_args()
    outdir = os.path.dirname(args.results) or "."

    df = pd.read_csv(args.results)
    if args.model:
        df = df[df.model == args.model]
    models = df.model.unique()
    if len(models) > 1:
        print(f"Several models in results ({', '.join(models)}); analysing each separately.")
    for model in models:
        d = df[df.model == model].copy()
        for col in ("correct", "tool_correct", "any_tool_called", "hallucinated"):
            d[col] = d[col].astype(str).str.lower().eq("true")
        tag = "" if len(models) == 1 else f"_{model}"

        summary = summarise(d)
        bycat = d.pivot_table(index="category", columns="strategy", values="correct", aggfunc="mean")
        bycat = bycat[[s for s in ORDER if s in bycat.columns]]
        tests = mcnemar(d)
        fails = d[~d.correct][["id", "category", "strategy", "question", "truth", "final_answer",
                               "tools_called", "unsupported_values", "error"]]

        summary.round(4).to_csv(f"{outdir}/summary{tag}.csv", index=False)
        bycat.round(3).to_csv(f"{outdir}/by_category{tag}.csv")
        tests.to_csv(f"{outdir}/mcnemar{tag}.csv", index=False)
        fails.to_csv(f"{outdir}/failures{tag}.csv", index=False)
        charts(summary, bycat, f"{outdir}/charts{tag}", model)

        print(f"\n=== {model} ===")
        print(summary[["strategy", "runs", "accuracy", "acc_ci_low", "acc_ci_high", "tool_correct",
                       "responses_with_unsupported", "unsupported_number_rate",
                       "mean_total_tokens", "errors"]].round(3).to_string(index=False))
        print("\nAccuracy by category:\n" + bycat.round(2).to_string())
        print("\nPaired tests (exact McNemar):\n" + tests.to_string(index=False))
        print(f"\nCharts in {outdir}/charts{tag}/")


if __name__ == "__main__":
    main()
