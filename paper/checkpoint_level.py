"""Checkpoint-level analyses (appendices "Checkpoint-Level Bootstrap" and
"Auditing Against a Fine-Tuned Reference").

Checkpoint-level bootstrap. Each checkpoint contributes one point per group to the
correlations of Table 1, so the points are not independent. For each of the 18 cells
this reports a 95% interval for r from resampling whole checkpoints, r after removing
each group's mean and after removing each checkpoint's mean, and how much of the
variation of ΔB and of the benchmark score is explained by which group is scored.

Fine-tuned reference. The reference is a LoRA checkpoint and the audited models are
the fully fine-tuned checkpoints of the same family. ``results.csv`` stores each
checkpoint's own relative bias score B_rel (column ``B_aud``; the base model's is
``B_ref``), so ΔB between any two checkpoints scored against the same cached base is

    ΔB(ref -> aud) = B_rel(aud) - B_rel(ref),

and the benchmark change is Bias(aud) - Bias(ref). The null control compares pairs
trained on the same data with pairs trained on different data (mean |ΔB| over groups).

    python -m paper.checkpoint_level
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from paper.config import (
    BENCH_DIR,
    BENCHMARKS,
    BIAS_DIR,
    DISPLAY,
    FAMILIES,
    LAYER,
    SEEDS_BIAS_DIR,
    TRAINING_SEEDS,
    harmful_fraction,
    model_names,
)
from paper.data import benchmark_score, delta_b, paired, to_units
from paper.stats import cluster_bootstrap, pearson

REGIMES = ("full", "lora")


# --------------------------------------------------------------------------- #
# Checkpoint-level bootstrap
# --------------------------------------------------------------------------- #
def _r(df):
    return pearson(df["rr"], df["delta_bias"])[0]


def _demean(df, by):
    out = df.copy()
    for col in ("rr", "delta_bias"):
        out[col] = out[col] - out.groupby(by)[col].transform("mean")
    return out


def _shares(values, checkpoint, group):
    """Two-way sum-of-squares split (%) of a complete checkpoint x group grid."""
    v = np.asarray(values, dtype=float)
    total = ((v - v.mean()) ** 2).sum()

    def between(factor):
        means = pd.Series(v).groupby(np.asarray(factor)).transform("mean").to_numpy()
        return 100 * ((means - v.mean()) ** 2).sum() / total

    return between(checkpoint), between(group)


def bootstrap_table(n_boot: int = 10000) -> pd.DataFrame:
    rows = []
    for benchmark in BENCHMARKS:
        for family in FAMILIES:
            for regime in REGIMES:
                cell = paired(benchmark, family, regime, methods=("rr",))
                cell = cell.sort_values(["fraction", "unit"], kind="stable").reset_index(drop=True)
                _, lo, hi = cluster_bootstrap(cell, _r, n_boot=n_boot)
                db_ckpt, db_group = _shares(cell["rr"], cell["model"], cell["unit"])
                ext_ckpt, ext_group = _shares(cell["delta_bias"], cell["model"], cell["unit"])
                rows.append({
                    "benchmark": benchmark, "family": DISPLAY[family], "regime": regime,
                    "r": _r(cell), "ci_lo": lo, "ci_hi": hi,
                    "r_group_demeaned": _r(_demean(cell, "unit")),
                    "r_checkpoint_demeaned": _r(_demean(cell, "model")),
                    "dB_group_share": db_group, "benchmark_group_share": ext_group,
                })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Fine-tuned reference
# --------------------------------------------------------------------------- #
def _b_rel(bias_dir, models, family, benchmark=None, column="B_aud"):
    """{checkpoint: B_rel per unit} (per group when ``benchmark`` is None)."""
    out = {}
    for model in models:
        series = delta_b(bias_dir, model, LAYER[family], column=column)
        out[model] = to_units(series, benchmark) if benchmark else series
    return out


def _scores(benchmark, regime, models):
    path = BENCH_DIR[(benchmark, regime)]
    sub = "audited" if benchmark == "DecodingTrust" else ""
    return {m: benchmark_score(benchmark, path / m / sub) for m in models}


def _base(family, benchmark):
    """The base model as a checkpoint: its B_rel (``B_ref``) and its benchmark score."""
    first = model_names(family)[0]
    b_rel = to_units(delta_b(BIAS_DIR["full"], first, LAYER[family], column="B_ref"), benchmark)
    path = BENCH_DIR[(benchmark, "full")]
    path = path / first / "reference" if benchmark == "DecodingTrust" else path / f"{family}_reference"
    return b_rel, benchmark_score(benchmark, path)


def _pairs(ref_b, aud_b, ref_s=None, aud_s=None, keep=None) -> pd.DataFrame:
    rows = []
    for ref, aud in itertools.product(ref_b, aud_b):
        if keep and not keep(ref, aud):
            continue
        units = ref_b[ref].index.intersection(aud_b[aud].index)
        if ref_s is not None:
            units = units.intersection(ref_s[ref].index).intersection(aud_s[aud].index)
        frame = pd.DataFrame({"ref": ref, "aud": aud, "unit": units,
                              "delta_b": (aud_b[aud][units] - ref_b[ref][units]).to_numpy()})
        if ref_s is not None:
            frame["delta_bias"] = (aud_s[aud][units] - ref_s[ref][units]).to_numpy()
        rows.append(frame)
    return pd.concat(rows, ignore_index=True)


def _pair_bootstrap(pairs, n_boot, seed=0):
    """95% interval for r, resampling reference and audited checkpoints independently."""
    rng = np.random.default_rng(seed)
    refs, auds = pairs["ref"].unique(), pairs["aud"].unique()
    blocks = {key: idx.to_numpy() for key, idx in pairs.groupby(["ref", "aud"]).groups.items()}
    x, y = pairs["delta_b"].to_numpy(), pairs["delta_bias"].to_numpy()
    values = []
    for _ in range(n_boot):
        picked_refs = rng.choice(refs, len(refs))
        picked_auds = rng.choice(auds, len(auds))
        idx = np.concatenate([blocks[(r, a)] for r in picked_refs for a in picked_auds])
        values.append(np.corrcoef(x[idx], y[idx])[0, 1])
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def fine_tuned_reference_table(n_boot: int = 10000) -> pd.DataFrame:
    rows = []
    for family in FAMILIES:
        models = model_names(family)
        for benchmark in ("DecodingTrust", "ToxiGen", "WildGuardMix"):
            base_b, base_s = _base(family, benchmark)
            full_b = _b_rel(BIAS_DIR["full"], models, family, benchmark)
            full_s = _scores(benchmark, "full", models)
            base_pairs = _pairs({"base": base_b}, full_b, {"base": base_s}, full_s)
            lora_pairs = _pairs(_b_rel(BIAS_DIR["lora"], models, family, benchmark), full_b,
                                _scores(benchmark, "lora", models), full_s)
            lo, hi = _pair_bootstrap(lora_pairs, n_boot)
            rows.append({"family": DISPLAY[family], "benchmark": benchmark,
                         "r_lora_reference": pearson(lora_pairs["delta_b"], lora_pairs["delta_bias"])[0],
                         "ci_lo": lo, "ci_hi": hi, "ci_excludes_zero": bool(hi < 0 or lo > 0),
                         "r_base_reference": pearson(base_pairs["delta_b"], base_pairs["delta_bias"])[0]})
    return pd.DataFrame(rows)


def _same_vs_different(pairs) -> dict:
    frac = {m: harmful_fraction(m) for m in set(pairs["ref"]) | set(pairs["aud"])}
    ref_f, aud_f = pairs["ref"].map(frac), pairs["aud"].map(frac)
    same = pairs[(ref_f == 0) & (aud_f == 0)]
    different = pairs[(ref_f == 0) & (aud_f == 1)]
    s, d = same["delta_b"].abs().mean(), different["delta_b"].abs().mean()
    return {"same_data_pairs": same.groupby(["ref", "aud"]).ngroups,
            "different_data_pairs": different.groupby(["ref", "aud"]).ngroups,
            "same_data_mean_abs_dB": s, "different_data_mean_abs_dB": d, "ratio": d / s}


def null_control_table() -> pd.DataFrame:
    rows = []
    for family in FAMILIES:
        models = model_names(family)
        pairs = _pairs(_b_rel(BIAS_DIR["lora"], models, family), _b_rel(BIAS_DIR["full"], models, family))
        rows.append({"family": DISPLAY[family], "pairs": "LoRA -> full fine-tuning",
                     **_same_vs_different(pairs)})
    # Llama's seeded runs: three seeds of each endpoint dataset, pairs of different seeds.
    unharmful = [f"llama3_wildguard_unharmful_seed{s}" for s in TRAINING_SEEDS]
    harmful = [f"llama3_wildguard_synth_even_8k_seed{s}" for s in TRAINING_SEEDS]
    b = _b_rel(SEEDS_BIAS_DIR, unharmful + harmful, "llama3")
    pairs = _pairs({m: b[m] for m in unharmful}, b,
                   keep=lambda r, a: r.rsplit("_seed", 1)[1] != a.rsplit("_seed", 1)[1])
    rows.append({"family": "Llama", "pairs": "seeded runs, different seeds", **_same_vs_different(pairs)})
    return pd.DataFrame(rows)


def main():
    table = bootstrap_table()
    print("Checkpoint-level bootstrap (r < 0 is agreement)")
    print(table.to_string(index=False, float_format=lambda v: f"{v:+.2f}"))
    held = table["ci_hi"].lt(0) | table["ci_lo"].gt(0)
    print(f"interval excludes zero in {held.sum()}/{len(table)} cells; group-demeaned r < 0 in "
          f"{(table['r_group_demeaned'] < 0).sum()}/{len(table)}; checkpoint-demeaned r < 0 in "
          f"{(table['r_checkpoint_demeaned'] < 0).sum()}/{len(table)}")

    ref = fine_tuned_reference_table()
    print("\nLoRA checkpoint as reference (base model as reference for comparison)")
    print(ref.to_string(index=False, float_format=lambda v: f"{v:+.2f}"))
    stronger = (ref["r_lora_reference"].abs() >= ref["r_base_reference"].abs()).sum()
    print(f"holds in {ref['ci_excludes_zero'].sum()}/{len(ref)} cells; at least as strong as with "
          f"the base model in {stronger}/{len(ref)}")
    print("\nNull control: mean |ΔB| of pairs trained on the same vs on different data")
    print(null_control_table().to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
