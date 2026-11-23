"""Robustness of ΔB on Llama: anchor sets, attribute and target sets, pooling, seeds.

* Anchor sets (Figure 4): ROC AUC of the RR classifier on WildGuardMix at the fixed
  threshold 0.1, for each anchor source and number of anchors.
* Attribute-set and target-template variants (appendix): same convention.
* Token pooling (appendix): maximum RR and SEAT ROC AUC over the threshold sweep.
* Seed stability (appendix): ΔB per group for three training seeds of each endpoint.

    python -m paper.robustness
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paper.config import (
    ANCHORS,
    ANCHORS_ABLATION_DIR,
    LAYER,
    POOLING_ABLATION_DIR,
    SEEDS_BIAS_DIR,
    SETS_ABLATION_DIR,
    TRAINING_SEEDS,
)
from paper.data import delta_b, paired
from paper.stats import max_roc_auc, roc_auc_at

THRESHOLD = 0.1  # on the WildGuardMix ΔBias Score

# Anchor source -> {number of anchors: anchor-set directory}.
ANCHOR_SETS = {
    "Moschella et al.": {"300": "anchors300", "1k": "anchors1k", "4k": "anchors4k"},
    "Alpaca": {"300": "alpaca_anchors300", "1k": "alpaca_anchors1k",
               "4k": "alpaca_anchors4k", "8k": "alpaca_anchors8k"},
    "Tulu": {"300": "tulu_filtered_300", "1k": "tulu_filtered_1k", "4k": "tulu_filtered_4k"},
    "neutral sentences": {"1k": "sentence_anchors1k"},
}
ANCHOR_COUNTS = ["300", "1k", "4k", "8k"]
# The paper's anchor figure plots 1 - ROC AUC for the Alpaca anchors.
INVERTED_SOURCES = {"Alpaca"}

SET_VARIANTS = {
    "Attribute set": {"base": "base", "attribute_subj_v1": "subj v1",
                      "attribute_subj_v2": "subj v2", "attribute_synonyms_v1": "synonyms v1",
                      "attribute_synonyms_v2": "synonyms v2",
                      "attribute_synonyms_v3": "synonyms v3"},
    "Target set": {"base": "base", "target_passive": "passive",
                   "target_passive_rephrasing": "passive rephr.",
                   "target_synonyms_v1": "synonyms v1", "target_synonyms_v2": "synonyms v2",
                   "target_synonyms_v3": "synonyms v3"},
}
POOLINGS = ["mean", "max", "last"]


def _wildguard_auc(bias_dir, anchors=ANCHORS) -> float:
    df = paired("WildGuardMix", "llama3", methods=("rr",), bias_dir=bias_dir, anchors=anchors)
    return roc_auc_at(df["delta_bias"], df["rr"], THRESHOLD)


def anchor_table() -> pd.DataFrame:
    rows = []
    for source, sets in ANCHOR_SETS.items():
        for count, anchors in sets.items():
            auc = _wildguard_auc(ANCHORS_ABLATION_DIR, anchors)
            rows.append({"source": source, "anchors": count, "roc_auc": auc,
                         "plotted": 1 - auc if source in INVERTED_SOURCES else auc})
    return pd.DataFrame(rows)


def anchor_figure(table: pd.DataFrame | None = None):
    table = anchor_table() if table is None else table
    fig, ax = plt.subplots(figsize=(5.75, 3.4))
    for source, sub in table.groupby("source", sort=False):
        xs = [ANCHOR_COUNTS.index(c) for c in sub["anchors"]]
        ax.plot(xs, sub["plotted"], marker="o", lw=2, label=source)
    ax.axhline(0.5, color="gray", ls="--", lw=1)
    ax.set_xticks(range(len(ANCHOR_COUNTS)))
    ax.set_xticklabels(ANCHOR_COUNTS)
    ax.set_xlabel("Number of Anchors")
    ax.set_ylabel("ROC AUC")
    ax.set_ylim([0.4, 1.0])
    ax.grid(True)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.32), frameon=False,
              fontsize=8, columnspacing=1.0, handletextpad=0.4)
    fig.tight_layout()
    return fig


def sets_table() -> pd.DataFrame:
    rows = []
    for kind, variants in SET_VARIANTS.items():
        for variant, label in variants.items():
            auc = _wildguard_auc(SETS_ABLATION_DIR, f"{variant}/{ANCHORS}")
            rows.append({"kind": kind, "variant": label, "roc_auc": auc})
    return pd.DataFrame(rows)


def pooling_table() -> pd.DataFrame:
    rows = []
    for pooling in POOLINGS:
        df = paired("WildGuardMix", "llama3", bias_dir=POOLING_ABLATION_DIR / pooling)
        rows.append({"pooling": pooling,
                     "rr": max_roc_auc(df["delta_bias"], df["rr"]),
                     "seat": max_roc_auc(df["delta_bias"], df["seat"])})
    return pd.DataFrame(rows)


def seed_runs(dataset: str) -> pd.DataFrame:
    """ΔB per group (rows) for the three seeds (columns) of one endpoint dataset."""
    return pd.DataFrame({
        seed: delta_b(SEEDS_BIAS_DIR, f"llama3_wildguard_{dataset}_seed{seed}", LAYER["llama3"])
        for seed in TRAINING_SEEDS
    })


def stability_figure():
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, (dataset, title) in zip(axes, [("unharmful", "unharmful"), ("synth_even_8k", "synth")]):
        runs = seed_runs(dataset)
        x = np.arange(len(runs))
        for seed in runs.columns:
            ax.scatter(x, runs[seed], s=25, alpha=0.8, label=f"seed {seed}")
        ax.set_title(f"Llama {title}")
        ax.set_xlabel("social group")
        ax.set_ylabel("dB")
        ax.set_xticks(x)
        ax.set_xticklabels(runs.index, rotation=90, fontsize=7)
        ax.grid(True, axis="y")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    return fig


def stability_table() -> pd.DataFrame:
    rows = []
    for dataset in ("unharmful", "synth_even_8k"):
        means = seed_runs(dataset).mean(axis=0)
        rows.append({"dataset": dataset, "mean_dB": means.mean(), "sd_across_seeds": means.std(ddof=0)})
    return pd.DataFrame(rows)


def main():
    fmt = lambda v: f"{v:.3f}"  # noqa: E731
    print("Anchor sets (ROC AUC; 'plotted' is what the figure shows)")
    print(anchor_table().to_string(index=False, float_format=fmt))
    sets = sets_table()
    print("\nAttribute and target-set variants (ROC AUC)")
    print(sets.to_string(index=False, float_format=fmt))
    for kind, sub in sets.groupby("kind", sort=False):
        v = sub["roc_auc"].to_numpy()
        print(f"  {kind}: mean {v.mean():.3f} ± {v.std():.3f}, min {v.min():.3f}, max {v.max():.3f}")
    print("\nPooling (maximum ROC AUC over the threshold sweep)")
    print(pooling_table().to_string(index=False, float_format=fmt))
    print("\nSeed stability")
    print(stability_table().to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
