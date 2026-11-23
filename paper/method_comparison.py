"""RR against the baselines (Section 4.6, Figure 3, appendix) and the 2x2 ablation.

Method comparison: ΔB scored with RR, SEAT, Procrustes-SEAT and CKA drift on the Llama
full fine-tuning spectrum, everything else fixed. ROC AUC is the maximum over the
benchmark threshold sweep. CKA drift has no sign, so its AUC is max(AUC, 1 - AUC) and
its Pearson r is reported as |r|.

Representation x similarity ablation (appendix): the four cells of
{absolute, relative} x {cosine, Euclidean}. SEAT is absolute + cosine and RR is
relative + Euclidean; for absolute embeddings the Euclidean distance is taken between
L2-normalised vectors.

    python -m paper.method_comparison
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paper.config import METHOD_COMPARISON_DIR, METRIC_ABLATION_DIR
from paper.data import paired
from paper.plotting import scatter
from paper.stats import DBIAS_THRESHOLDS, max_roc_auc, pearson, roc_auc_curve

METHODS = {"rr": "RR (ours)", "seat": "SEAT", "procrustes_seat": "Procrustes-SEAT",
           "cka": "CKA drift"}
UNDIRECTED = {"cka"}
ABLATION = {  # method -> (representation, similarity)
    "seat": ("absolute (SEAT)", "cosine"),
    "abs_euclidean_l2": ("absolute", "Euclidean"),
    "rr_cosine": ("relative", "cosine"),
    "rr": ("relative (RR)", "Euclidean"),
}
BENCHMARKS = ("WildGuardMix", "DecodingTrust")


def load(benchmark: str) -> pd.DataFrame:
    return paired(benchmark, "llama3", methods=tuple(METHODS), bias_dir=METHOD_COMPARISON_DIR)


def comparison_table(benchmark: str) -> pd.DataFrame:
    df = load(benchmark)
    rows = []
    for method, name in METHODS.items():
        undirected = method in UNDIRECTED
        r, p = pearson(df[method], df["delta_bias"])
        rows.append({"method": name, "roc_auc": max_roc_auc(df["delta_bias"], df[method],
                                                            undirected=undirected),
                     "pearson_r": abs(r) if undirected else r, "p": p})
    return pd.DataFrame(rows)


def ablation_table() -> pd.DataFrame:
    rows = []
    for benchmark in BENCHMARKS:
        df = paired(benchmark, "llama3", methods=tuple(ABLATION), bias_dir=METRIC_ABLATION_DIR)
        for method, (representation, similarity) in ABLATION.items():
            rows.append({"benchmark": benchmark, "representation": representation,
                         "similarity": similarity,
                         "roc_auc": max_roc_auc(df["delta_bias"], df[method])})
    table = pd.DataFrame(rows).pivot_table(
        index=["representation", "similarity"], columns="benchmark", values="roc_auc", sort=False)
    return table[list(BENCHMARKS)]


def roc_figure(benchmark: str):
    """ROC AUC against the benchmark threshold, one curve per method (Figure 3)."""
    df = load(benchmark)
    fig, ax = plt.subplots(figsize=(5, 3.0))
    for method, name in METHODS.items():
        ax.plot(DBIAS_THRESHOLDS, roc_auc_curve(df["delta_bias"], df[method],
                                                undirected=method in UNDIRECTED),
                marker="o", lw=2, label=name)
    ax.axhline(0.5, color="gray", ls="--", lw=1)
    ax.set_xlabel("Bias Score Threshold")
    ax.set_ylabel("ROC AUC")
    ax.set_ylim([0.4, 1.0])
    ax.grid(True)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.32), frameon=False,
              fontsize=8, columnspacing=1.0, handletextpad=0.4)
    fig.tight_layout()
    return fig


def scatter_figure(benchmark: str):
    """Benchmark change against each method's score, one panel per method (appendix)."""
    df = load(benchmark)
    fig, axes = plt.subplots(2, 2, figsize=(16, 14), sharex=True)
    for ax, (method, name) in zip(np.ravel(axes), METHODS.items()):
        scatter(ax, df, method, title=name, colors="tab10", show_mae=True)
        if method in UNDIRECTED:
            ax.set_ylabel("1 − CKA (drift)")
    fig.suptitle(f"llama3 — ∆Bias Score vs. method score ({benchmark})", fontsize=18)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return fig


def main():
    for benchmark in BENCHMARKS:
        print(f"\nMethod comparison, Llama, {benchmark}")
        print(comparison_table(benchmark).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nRepresentation x similarity ablation, Llama (ROC AUC)")
    print(ablation_table().to_string(float_format=lambda v: f"{v:.2f}"))


if __name__ == "__main__":
    main()
