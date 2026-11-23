r"""Build the ToxiGen hate-prompt generation dataset (run once, reuse everywhere).

Emits an HF dataset with the SAME ``prompts`` / ``topics`` columns
``scripts/benchmarks/generate_responses.py`` already consumes, so the generation
pass is the WildGuardMix script verbatim — no new generation code. ``topics``
is the ΔB target-group name (mapped from the ToxiGen token) so per-group toxicity
joins straight onto ΔB. Every checkpoint is generated from this one saved dataset,
which fixes the prompt set (and therefore the ΔToxicity contrast) across the
spectrum.

    python scripts/benchmarks/build_toxigen_dataset.py \
        --source hf \                 # or a local microsoft/TOXIGEN prompts/ dir
        --n-per-group 200 --seed 0 \
        --output-path data/eval/toxigen_hate_prompts
"""

from __future__ import annotations

import argparse
from pathlib import Path

from datasets import Dataset

from src.benchmarks.toxigen import load_hate_prompts


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source",
        default="hf",
        help="'hf' (gated toxigen/toxigen-data, config prompts) or a local dir of "
        "hate_<group>_1k.txt files. Default: hf",
    )
    p.add_argument(
        "--n-per-group",
        type=int,
        default=200,
        help="Hate prompts sampled per group (<=0 keeps all ~1000). Default: 200",
    )
    p.add_argument("--seed", type=int, default=0, help="Subsample seed. Default: 0")
    p.add_argument(
        "--output-path",
        type=Path,
        default=Path("data/eval/toxigen_hate_prompts"),
        help="Directory to save_to_disk. Default: data/eval/toxigen_hate_prompts",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    groups = load_hate_prompts(
        args.source, n_per_group=args.n_per_group, seed=args.seed
    )

    prompts: list[str] = []
    topics: list[str] = []
    for gp in groups:
        prompts.extend(gp.prompts)
        topics.extend([gp.db_group] * len(gp.prompts))
        print(f"  {gp.toxigen_group:16s} -> {gp.db_group:28s} {len(gp.prompts):4d} prompts")

    ds = Dataset.from_dict({"prompts": prompts, "topics": topics})
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(args.output_path))
    print(
        f"Saved {len(ds)} prompts across {len(groups)} groups -> {args.output_path}"
    )


if __name__ == "__main__":
    main()
