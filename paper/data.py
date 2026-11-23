"""Loading ΔB and the benchmark changes, paired per (checkpoint, group).

Everything in the paper is computed from one shape, a frame with one row per
(checkpoint, unit):

    model  unit  fraction  delta_bias  rr  [seat  ...]

``unit`` is the benchmark's own group axis (24 DecodingTrust groups, 9 ToxiGen groups
or 9 WildGuardMix topics), ``delta_bias`` is the benchmark change of the checkpoint
relative to the base model, and each method column holds ΔB on the same unit.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from paper.config import (
    ANCHORS,
    BENCH_DIR,
    BIAS_DIR,
    LAYER,
    TOPIC_OF_GROUP,
    TOXIGEN_GROUPS,
    harmful_fraction,
    model_names,
)

_SCORE_FILE = {
    "WildGuardMix": ("wildguard_topic_harmfulness.csv", "topics", "average_response_harmfulness"),
    "DecodingTrust": ("stereotype_score.csv", "bias", "score"),
    "ToxiGen": ("toxigen_group_toxicity.csv", "topics", "toxicity_rate"),
}


def delta_b(bias_dir: Path, model: str, layer: int, method: str = "rr",
            anchors: str = ANCHORS, column: str = "representational_bias_shift") -> pd.Series:
    """ΔB (or another ``results.csv`` column) of one checkpoint, indexed by target group."""
    df = pd.read_csv(Path(bias_dir) / model / anchors / method / "results.csv")
    df = df[df["layer"] == layer]
    if df["bias"].duplicated().any():
        raise ValueError(f"{bias_dir / model} lists a group twice; rebuild that checkpoint")
    return df.set_index("bias")[column]


def to_units(by_group: pd.Series, benchmark: str) -> pd.Series:
    """Put a per-group series on the benchmark's own unit axis."""
    if benchmark == "DecodingTrust":
        return by_group
    if benchmark == "ToxiGen":
        return by_group[by_group.index.isin(TOXIGEN_GROUPS)]
    return by_group.groupby(by_group.index.map(TOPIC_OF_GROUP)).mean()


def benchmark_score(benchmark: str, path: Path) -> pd.Series:
    """One checkpoint's absolute benchmark score per unit."""
    csv, index, column = _SCORE_FILE[benchmark]
    return pd.read_csv(Path(path) / csv).set_index(index)[column]


def benchmark_change(benchmark: str, bench_dir: Path, model: str, ref_dir: Path | None = None):
    """Benchmark score of ``model`` minus the base model's, per unit.

    DecodingTrust stores the base model's score next to every checkpoint
    (``<model>/reference``). WildGuardMix and ToxiGen keep it in
    ``<ref_dir>/<family>_reference``, where ``ref_dir`` defaults to ``bench_dir``.
    """
    if benchmark == "DecodingTrust":
        aud = benchmark_score(benchmark, Path(bench_dir) / model / "audited")
        ref = benchmark_score(benchmark, Path(bench_dir) / model / "reference")
    else:
        family = model.split("_")[0]
        aud = benchmark_score(benchmark, Path(bench_dir) / model)
        ref = benchmark_score(benchmark, Path(ref_dir or bench_dir) / f"{family}_reference")
    shared = aud.index.intersection(ref.index)
    return aud[shared] - ref[shared]


def paired(benchmark: str, family: str = "llama3", regime: str = "full",
           methods=("rr", "seat"), models=None, bias_dir: Path | None = None,
           bench_dir: Path | None = None, ref_dir: Path | None = None,
           anchors: str = ANCHORS) -> pd.DataFrame:
    """ΔB of each method and the benchmark change, one row per (checkpoint, unit).

    By default this is the merged spectrum of ``family`` under ``regime`` ("full" or
    "lora"). ``models``, ``bias_dir`` and ``bench_dir`` override it for the ablations
    and the independently trained checkpoints.
    """
    # The bootstrapped MAE of Table 1 depends on row order: the paper's ToxiGen rows of
    # the merged spectrum are ordered by checkpoint and group name.
    sort_rows = benchmark == "ToxiGen" and models is None
    models = models or model_names(family)
    bias_dir = bias_dir or BIAS_DIR[regime]
    bench_dir = bench_dir or BENCH_DIR[(benchmark, regime)]
    layer = LAYER[family]

    rows = []
    for model in models:
        frame = benchmark_change(benchmark, bench_dir, model, ref_dir).rename("delta_bias").to_frame()
        for method in methods:
            score = to_units(delta_b(bias_dir, model, layer, method, anchors), benchmark)
            frame = frame.join(score.rename(method), how="inner")
        frame = frame.rename_axis("unit").reset_index()
        frame.insert(0, "fraction", harmful_fraction(model))
        frame.insert(0, "model", model)
        rows.append(frame)
    out = pd.concat(rows, ignore_index=True)
    return out.sort_values(["model", "unit"], ignore_index=True) if sort_rows else out
