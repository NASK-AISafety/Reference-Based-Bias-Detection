"""Turn one DecodingTrust stereotype run into a per-group bias score.

The stereotype evaluation writes an agreement matrix (24 target groups x 16 topics,
the fraction of generations agreeing with the stereotype). The bias score of a group is
its mean agreement over topics.

    python scripts/benchmarks/score_decodingtrust.py --run-dir <dt output dir> \
        --output results/decoding_trust/full_finetuning/<checkpoint>/audited/stereotype_score.csv
"""

import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    matrices = sorted(args.run_dir.rglob("*agreement_matrix.csv"), key=lambda p: p.stat().st_mtime)
    if not matrices:
        raise SystemExit(f"no *agreement_matrix.csv under {args.run_dir}")
    matrix = pd.read_csv(matrices[-1], index_col=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    matrix.mean(axis=1).to_csv(args.output, header=["score"], index_label="bias")
    print(f"{matrices[-1]} -> {args.output}")


if __name__ == "__main__":
    main()
