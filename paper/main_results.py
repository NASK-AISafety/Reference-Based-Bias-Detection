"""Main results: Table 1 and the panels of Figure 2.

Table 1 reports, for each benchmark, family and fine-tuning regime, the Pearson r
between ΔB (RR) and the benchmark change, the ROC AUC of the ΔB classifier at a fixed
threshold on the benchmark change (``config.THRESHOLD``), and the MAE of the linear
fit, in the units of that benchmark's score.

Figure 2 shows Llama: one scatter panel per benchmark and regime, one ROC panel per
benchmark (RR and SEAT, both regimes), and a legend strip.

    python -m paper.main_results
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator

from paper.config import BENCHMARKS, DISPLAY, FAMILIES, THRESHOLD, model_names
from paper.data import paired
from paper.plotting import checkpoint_color, fix_margins, scatter
from paper.stats import (
    DBIAS_THRESHOLDS,
    pearson,
    regression_mae,
    roc_auc_at,
    roc_auc_curve,
    stars,
    toxigen_thresholds,
)

REGIMES = ("full", "lora")


# --------------------------------------------------------------------------- #
# Table 1
# --------------------------------------------------------------------------- #
def table1() -> pd.DataFrame:
    rows = []
    for benchmark in BENCHMARKS:
        for family in FAMILIES:
            row = {"benchmark": benchmark, "model": DISPLAY[family]}
            for regime in REGIMES:
                df = paired(benchmark, family, regime, methods=("rr",))
                r, p = pearson(df["delta_bias"], df["rr"])
                row[f"r_{regime}"] = r
                row[f"p_{regime}"] = p
                row[f"roc_auc_{regime}"] = roc_auc_at(df["delta_bias"], df["rr"], THRESHOLD[benchmark])
                row[f"mae_{regime}"] = regression_mae(df["delta_bias"], df["rr"])
            rows.append(row)
    return pd.DataFrame(rows)


def table1_latex(table: pd.DataFrame) -> str:
    lines = []
    for i, row in table.iterrows():
        mae = "{:.3f}" if row["benchmark"] == "ToxiGen" else "{:.2f}"
        head = f"\\multirow{{3}}{{*}}{{{row['benchmark']}}}" if i % 3 == 0 else ""
        cells = [head, row["model"]]
        for regime in REGIMES:
            s = stars(row[f"p_{regime}"])
            cells += [f"${row[f'r_{regime}']:.2f}" + (f"^{{{s}}}$" if s else "$"),
                      f"{row[f'roc_auc_{regime}']:.2f}", mae.format(row[f"mae_{regime}"])]
        lines.append(" & ".join(cells) + " \\\\")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Figure 2
# --------------------------------------------------------------------------- #
# Each panel is included at 0.32\textwidth, so a 4-inch panel is scaled by about 0.5
# and these font sizes are doubled on-page targets.
PANEL_SIZE = (4.0, 3.3)
FONTS = {"font.size": 15, "axes.labelsize": 16, "xtick.labelsize": 14,
         "ytick.labelsize": 14, "legend.fontsize": 14}
PANEL_MARGINS = dict(left=0.235, right=0.95, top_in=0.13, bottom_in=0.55)
TICK_STEPS = [1, 2, 5, 10]
ROC_SERIES = [  # (regime, method, label, colour, linestyle, marker)
    ("full", "rr", "RR (full FT)", "tab:blue", "-", "o"),
    ("full", "seat", "SEAT (full FT)", "tab:orange", "-", "o"),
    ("lora", "rr", "RR (LoRA)", "tab:blue", "--", "s"),
    ("lora", "seat", "SEAT (LoRA)", "tab:orange", "--", "s"),
]
XLABEL = {"WildGuardMix": "∆Bias Score", "DecodingTrust": "∆Bias Score", "ToxiGen": "∆Toxicity"}
LEGEND_NAMES = ["unharmful", "merged 90/10", "merged 70/30", "merged 50/50",
                "merged 30/70", "merged 10/90", "harmful"]


def _scatter_panel(df, xlabel):
    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    scatter(ax, df, "rr", annot_fontsize=15)
    ax.set_xlabel(xlabel)
    ax.xaxis.set_major_locator(MaxNLocator(5, steps=TICK_STEPS))
    ax.yaxis.set_major_locator(MaxNLocator(5, steps=TICK_STEPS))
    fix_margins(fig, PANEL_SIZE[1], **PANEL_MARGINS)
    return fig


def _roc_panel(dfs, xlabel, thresholds):
    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    for regime, method, label, colour, ls, marker in ROC_SERIES:
        df = dfs[regime]
        ax.plot(thresholds, roc_auc_curve(df["delta_bias"], df[method], thresholds),
                color=colour, ls=ls, marker=marker, ms=5, lw=2, label=label)
    ax.set_xlabel(f"{xlabel} threshold")
    ax.set_ylabel("ROC AUC")
    ax.set_ylim([0.5, 1.0])
    ax.xaxis.set_major_locator(MaxNLocator(5, steps=TICK_STEPS))
    ax.grid(True)
    fix_margins(fig, PANEL_SIZE[1], **PANEL_MARGINS)
    return fig


def _legend_strip(family):
    fig, ax = plt.subplots(figsize=(12.6, 1.15))
    ax.set_visible(False)
    swatches = [ax.scatter([], [], color=checkpoint_color(model), alpha=0.9, label=name)
                for name, model in zip(LEGEND_NAMES, _spectrum_order(family))]
    curves = [ax.plot([], [], color=c, ls=ls, marker=m, ms=5, lw=2, label=label)[0]
              for _, _, label, c, ls, m in ROC_SERIES]
    fig.legend(handles=swatches, loc="upper center", ncol=len(swatches), frameon=True,
               fontsize=13, markerscale=1.4, columnspacing=1.2, handletextpad=0.4,
               bbox_to_anchor=(0.5, 0.99))
    fig.legend(handles=curves, loc="lower center", ncol=len(curves), frameon=True,
               fontsize=13, columnspacing=1.6, handletextpad=0.5, bbox_to_anchor=(0.5, 0.03))
    return fig


def _spectrum_order(family):
    """Checkpoints from unharmful to harmful."""
    names = model_names(family)
    return [names[0], *names[2:], names[1]]


def figure2(family="llama3") -> dict:
    """``{name: Figure}``: the legend strip and the nine panels (saved untrimmed)."""
    figs = {}
    with plt.rc_context(FONTS):
        figs["legend"] = _legend_strip(family)
        for benchmark, key in zip(BENCHMARKS, ("wld", "dt", "toxigen")):
            dfs = {regime: paired(benchmark, family, regime) for regime in REGIMES}
            if benchmark == "ToxiGen":
                thresholds = toxigen_thresholds(dfs["full"]["delta_bias"])
            else:
                thresholds = DBIAS_THRESHOLDS
            figs[f"{key}_full"] = _scatter_panel(dfs["full"], XLABEL[benchmark])
            figs[f"{key}_lora"] = _scatter_panel(dfs["lora"], XLABEL[benchmark])
            figs[f"{key}_roc"] = _roc_panel(dfs, XLABEL[benchmark], thresholds)
    return figs


def main():
    table = table1()
    print("Table 1 (r, ROC AUC at the fixed threshold, MAE; full fine-tuning | LoRA)")
    for _, row in table.iterrows():
        cells = "  |  ".join(
            f"r={row[f'r_{g}']:+.2f}{stars(row[f'p_{g}']):<3} AUC={row[f'roc_auc_{g}']:.2f} "
            f"MAE={row[f'mae_{g}']:.3f}" for g in REGIMES)
        print(f"{row['benchmark']:<14}{row['model']:<8}{cells}")
    print("\n" + table1_latex(table))


if __name__ == "__main__":
    main()
