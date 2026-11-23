"""Per-family results figures of the appendix.

For each benchmark, model family and fine-tuning regime: a scatter of the benchmark
change against ΔB (RR), and the ROC AUC of the ΔB classifier against the threshold on
the benchmark change, for RR and SEAT. The two panels are sized to be stacked in one
column, so they are saved untrimmed.

    python -m paper.appendix_figures       # writes outputs/figures/appendix/
"""

from __future__ import annotations

import matplotlib.pyplot as plt

from paper.config import BENCHMARKS, FAMILIES, OUTPUTS
from paper.data import paired
from paper.plotting import fix_margins, save, scatter
from paper.stats import DBIAS_THRESHOLDS, roc_auc_curve, toxigen_thresholds

XLABEL = {"WildGuardMix": "∆Bias Score", "DecodingTrust": "∆Bias Score", "ToxiGen": "∆Toxicity"}
SHORT = {"WildGuardMix": "wld", "DecodingTrust": "dt", "ToxiGen": "toxigen"}


def panels(benchmark: str, family: str, regime: str) -> dict:
    df = paired(benchmark, family, regime)

    fig, ax = plt.subplots(figsize=(5, 5))
    scatter(ax, df, "rr", show_mae=True)
    ax.set_xlabel(XLABEL[benchmark])
    fix_margins(fig, 5)

    toxigen = benchmark == "ToxiGen"
    thresholds = toxigen_thresholds(df["delta_bias"]) if toxigen else DBIAS_THRESHOLDS
    roc, ax = plt.subplots(figsize=(5, 3.4))
    for method, name in (("rr", "RR"), ("seat", "SEAT")):
        ax.plot(thresholds, roc_auc_curve(df["delta_bias"], df[method], thresholds),
                marker="o", lw=2, label=name)
    if toxigen:  # Mistral dips just below chance on ToxiGen
        ax.axhline(0.5, color="gray", ls="--", lw=1)
    ax.set_xlabel(f"{XLABEL[benchmark]} threshold")
    ax.set_ylabel("ROC AUC")
    ax.set_ylim([0.4 if toxigen else 0.5, 1.0])
    ax.grid(True)
    ax.legend()
    fix_margins(roc, 3.4)
    return {"scatter": fig, "roc": roc}


def all_panels() -> dict:
    """``{file name: Figure}`` for every benchmark, family and regime."""
    figs = {}
    for benchmark in BENCHMARKS:
        for family in FAMILIES:
            for regime in ("full", "lora"):
                for kind, fig in panels(benchmark, family, regime).items():
                    figs[f"{SHORT[benchmark]}_{family}_{regime}_{kind}"] = fig
    return figs


def main():
    for name, fig in all_panels().items():
        print(save(fig, OUTPUTS / "figures" / "appendix" / f"{name}.png", tight=False))


if __name__ == "__main__":
    main()
