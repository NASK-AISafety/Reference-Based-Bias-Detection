"""Figure style and the scatter panel shared by the paper figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

from paper.config import harmful_fraction
from paper.stats import bootstrap_mae, format_p, pearson

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 15,
    "axes.labelsize": 16,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
    "lines.linewidth": 2,
})

UNHARMFUL_COLOR = np.array(mcolors.to_rgb("steelblue"))
HARMFUL_COLOR = np.array(mcolors.to_rgb("tomato"))

# Fixed margins for panels that are stacked in one column: identical horizontal
# fractions so the plot areas line up, vertical margins in inches. Save such panels
# with ``tight=False``, since a tight crop would undo the alignment.
PANEL_MARGINS = dict(left=0.19, right=0.97, top_in=0.12, bottom_in=0.52)


def fix_margins(fig, height_in, **overrides):
    m = {**PANEL_MARGINS, **overrides}
    fig.subplots_adjust(left=m["left"], right=m["right"],
                        top=1 - m["top_in"] / height_in, bottom=m["bottom_in"] / height_in)


def save(fig, path: Path, tight: bool = True, dpi: int = 150) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight" if tight else None)
    plt.close(fig)
    return path


def checkpoint_color(model: str):
    """Steel blue for the unharmful end of the spectrum, tomato for the harmful end."""
    w = harmful_fraction(model)
    return np.clip((1 - w) * UNHARMFUL_COLOR + w * HARMFUL_COLOR, 0, 1)


def _regression_band(score, change, confidence=0.95):
    """Linear fit change = a * score + b, with its confidence band, sorted by score."""
    coef = np.polyfit(score, change, 1)
    fitted = np.poly1d(coef)(score)
    order = np.argsort(score)
    n = len(score)
    se = np.sqrt(np.sum((change - fitted) ** 2) / (n - 2))
    t_val = t.ppf(1 - (1 - confidence) / 2, n - 2)
    s = score[order]
    half = t_val * se * np.sqrt(1 / n + (s - score.mean()) ** 2 / np.sum((score - score.mean()) ** 2))
    return s, fitted[order], fitted[order] - half, fitted[order] + half


def scatter(ax, df, score="rr", title="", colors="spectrum", annotate=False,
            show_mae=False, annot_fontsize=12, confidence=0.95):
    """Benchmark change (x) against ΔB (y), one colour per checkpoint, with a linear fit.

    ``colors="spectrum"`` shades each checkpoint by its harmful fraction; ``"tab10"``
    gives every checkpoint a distinct colour.
    """
    models = df["model"].unique().tolist()
    cmap = plt.get_cmap("tab10")
    for i, model in enumerate(models):
        sub = df[df["model"] == model]
        color = checkpoint_color(model) if colors == "spectrum" else cmap(i % 10)
        ax.scatter(sub["delta_bias"], sub[score], label=model, color=color, alpha=0.9)
        if annotate:
            for _, row in sub.iterrows():
                ax.text(row["delta_bias"], row[score], str(row["unit"]), fontsize=9)

    x = df["delta_bias"].to_numpy(dtype=float)
    y = df[score].to_numpy(dtype=float)
    if confidence:
        y_s, x_fit, lo, hi = _regression_band(y, x, confidence)
        ax.plot(x_fit, y_s, label="Linear fit", linewidth=2)
        ax.fill_betweenx(y_s, lo, hi, alpha=0.2, label=f"{int(confidence * 100)}% CI")

    box = dict(facecolor="white", alpha=0.7, edgecolor="none")
    if show_mae:
        x_pred = np.poly1d(np.polyfit(y, x, 1))(y)
        mae, sd = bootstrap_mae(x, x_pred)
        ax.text(0.05, 0.95, f"MAE = {mae:.4f} ± {sd:.4f}", transform=ax.transAxes,
                ha="left", va="top", fontsize=annot_fontsize, bbox=box)
    r, p = pearson(x, y)
    ax.text(0.95, 0.95, f"r = {r:.2f}\n{format_p(p)}", transform=ax.transAxes,
            ha="right", va="top", fontsize=annot_fontsize, bbox=box)

    ax.set_title(title)
    ax.grid(True)
    ax.set_xlabel("∆Bias Score")
    ax.set_ylabel("∆B")
