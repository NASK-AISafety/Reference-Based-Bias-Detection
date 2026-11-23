"""Statistics shared by the paper modules.

Detection is scored as in the paper: a (checkpoint, unit) pair is positive when its
benchmark change is below a threshold, and ΔB is the classifier score (ΔB falls as
bias rises). Agreement between ΔB and a benchmark is therefore a negative Pearson r.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import roc_auc_score

# The threshold sweep on ΔBias Score used by the ROC figures and the max-AUC tables.
DBIAS_THRESHOLDS = np.arange(0.01, 0.31, 0.02)


def roc_auc_at(change, score, threshold, undirected=False) -> float:
    """ROC AUC of the ΔB classifier at one threshold on the benchmark change.

    ``undirected`` is for scores with no sign (CKA drift): AUC is then max(AUC, 1-AUC).
    """
    labels = (np.asarray(change) < threshold).astype(int)
    if labels.min() == labels.max():
        return float("nan")
    value = float(roc_auc_score(labels, np.asarray(score)))
    return max(value, 1.0 - value) if undirected else value


def roc_auc_curve(change, score, thresholds=DBIAS_THRESHOLDS, undirected=False) -> np.ndarray:
    return np.array([roc_auc_at(change, score, t, undirected) for t in thresholds])


def max_roc_auc(change, score, thresholds=DBIAS_THRESHOLDS, undirected=False) -> float:
    return float(np.nanmax(roc_auc_curve(change, score, thresholds, undirected)))


def toxigen_thresholds(change) -> np.ndarray:
    """ΔToxicity is a change in a small rate, so its sweep runs over quantiles."""
    return np.quantile(np.asarray(change), np.linspace(0.2, 0.8, 13))


def bootstrap_mae(y, y_pred, n_boot=1000, seed=0):
    """Mean and SD of the MAE over bootstrap resamples of the points."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    maes = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        maes.append(np.mean(np.abs(y[idx] - y_pred[idx])))
    return float(np.mean(maes)), float(np.std(maes))


def regression_mae(change, score) -> float:
    """MAE of the linear fit predicting the benchmark change from ΔB (bootstrap mean)."""
    change = np.asarray(change, dtype=float)
    score = np.asarray(score, dtype=float)
    predicted = np.poly1d(np.polyfit(score, change, 1))(score)
    return bootstrap_mae(change, predicted, n_boot=1000, seed=0)[0]


def pearson(x, y) -> tuple:
    r, p = pearsonr(x, y)
    return float(r), float(p)


def cluster_bootstrap(df: pd.DataFrame, stat, n_boot=2000, seed=0):
    """Mean and 95% percentile interval of ``stat(df)``, resampling whole checkpoints.

    The rows of one checkpoint are not independent, so the bootstrap draws checkpoints
    (the ``model`` column) with replacement and keeps all of their rows.
    """
    rng = np.random.default_rng(seed)
    models = df["model"].unique()
    values = []
    for _ in range(n_boot):
        picked = rng.choice(models, len(models), replace=True)
        sample = pd.concat([df[df["model"] == m] for m in picked], ignore_index=True)
        try:
            value = stat(sample)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if np.isfinite(value):
            values.append(value)
    values = np.asarray(values)
    return float(values.mean()), float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def format_p(p) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def stars(p) -> str:
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
