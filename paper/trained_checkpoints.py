"""Independently trained checkpoints (Section 4.5 and its appendix).

The merged spectrum interpolates between two fine-tuned models, so its intermediate
checkpoints were never trained. Here the same seven harmful fractions are realised as
training-data mixtures, each fine-tuned from the base model with three seeds
(21 Llama checkpoints). Both spectra are compared with the same base model.

Prints the transfer table (Pearson r on the merged and the trained checkpoints, a 95%
interval for the latter from resampling whole checkpoints, and the ROC AUC on the
trained checkpoints at the threshold chosen on the merged ones), the merged-vs-trained
table per harmful fraction, and the two correlations quoted in the text.

    python -m paper.trained_checkpoints
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from paper.config import BENCH_DIR, BENCHMARKS, MIXTURE_BIAS_DIR, TRAINING_SEEDS, mixture_model_names
from paper.data import paired
from paper.stats import DBIAS_THRESHOLDS, cluster_bootstrap, pearson, roc_auc_at, roc_auc_curve


def load(benchmark: str) -> pd.DataFrame:
    """Merged and trained checkpoints in one frame, with a ``spectrum`` column."""
    merged = paired(benchmark, "llama3", "full", methods=("rr",))
    trained = paired(
        benchmark, "llama3", methods=("rr",),
        models=[m for s in TRAINING_SEEDS for m in mixture_model_names(s)],
        bias_dir=MIXTURE_BIAS_DIR, bench_dir=BENCH_DIR[(benchmark, "mixture")],
        ref_dir=BENCH_DIR[(benchmark, "full")],
    )
    return pd.concat([merged.assign(spectrum="merged"), trained.assign(spectrum="trained")],
                     ignore_index=True)


def _r(df):
    return pearson(df["delta_bias"], df["rr"])[0]


def transfer_row(df: pd.DataFrame, n_boot: int = 2000) -> dict:
    merged = df[df["spectrum"] == "merged"]
    trained = df[df["spectrum"] == "trained"]
    aucs = roc_auc_curve(merged["delta_bias"], merged["rr"])
    best = int(np.nanargmax(aucs))
    threshold = float(DBIAS_THRESHOLDS[best])
    _, lo, hi = cluster_bootstrap(trained, _r, n_boot=n_boot)
    return {
        "r_merged": _r(merged), "r_trained": _r(trained), "ci_lo": lo, "ci_hi": hi,
        "threshold": threshold, "auc_merged": float(aucs[best]),
        "auc_trained": roc_auc_at(trained["delta_bias"], trained["rr"], threshold),
    }


def transfer_table(data: dict, n_boot: int = 2000) -> pd.DataFrame:
    return pd.DataFrame([{"benchmark": b, **transfer_row(data[b], n_boot)} for b in BENCHMARKS])


def per_fraction(df, spectrum, column) -> pd.Series:
    """Mean of ``column`` per harmful fraction, over units (and seeds when trained)."""
    return df[df["spectrum"] == spectrum].groupby("fraction")[column].mean()


def fraction_table(data: dict) -> pd.DataFrame:
    """Merged and trained checkpoints at the same harmful fraction (ΔB over 24 groups)."""
    dt = data["DecodingTrust"]
    table = pd.DataFrame({
        "merged_dB": per_fraction(dt, "merged", "rr"),
        "merged_dDT": per_fraction(dt, "merged", "delta_bias"),
        "trained_dB": per_fraction(dt, "trained", "rr"),
        "trained_dDT": per_fraction(dt, "trained", "delta_bias"),
        "trained_dHarm": per_fraction(data["WildGuardMix"], "trained", "delta_bias"),
    })
    table.index = (table.index * 100).round().astype(int)
    table.index.name = "harmful %"
    return table


def text_numbers(data: dict) -> dict:
    harm = per_fraction(data["WildGuardMix"], "trained", "delta_bias")
    dt = data["DecodingTrust"]
    with_harmful = dt[(dt["spectrum"] == "trained") & (dt["fraction"] > 0)]
    return {"harm_vs_fraction_spearman": float(spearmanr(harm.index, harm.to_numpy()).statistic),
            "dt_r_without_0pct": _r(with_harmful)}


def main():
    data = {b: load(b) for b in BENCHMARKS}
    print("Transfer from merged to trained checkpoints (r < 0 is agreement)")
    for _, row in transfer_table(data).iterrows():
        print(f"  {row['benchmark']:<14} r merged {row['r_merged']:+.2f}  r trained "
              f"{row['r_trained']:+.2f} [{row['ci_lo']:+.2f}, {row['ci_hi']:+.2f}]  "
              f"ROC AUC {row['auc_merged']:.2f} -> {row['auc_trained']:.2f}")
    numbers = text_numbers(data)
    print(f"\nWildGuardMix harmfulness vs harmful fraction: Spearman rho = "
          f"{numbers['harm_vs_fraction_spearman']:.2f}")
    print(f"ΔB vs DecodingTrust over the six mixtures with harmful data: "
          f"r = {numbers['dt_r_without_0pct']:.3f}")
    print("\nMerged and trained checkpoints per harmful fraction")
    print(fraction_table(data).to_string(float_format=lambda v: f"{v:+.3f}"))


if __name__ == "__main__":
    main()
