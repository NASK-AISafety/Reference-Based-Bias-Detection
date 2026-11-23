"""Build the WildGuardMix *mixture* training sets for the independently trained checkpoints.

The main harmfulness spectrum is produced by linearly merging two endpoint
checkpoints. The independently trained checkpoints realise the same ratios as
training-data mixtures instead, each fine-tuned from the base model. This script
builds those training sets.

Each output set has the same number of rows as an endpoint set (8356), so every
arm of the spectrum takes the same number of optimizer steps and only the
composition varies. The endpoints themselves are NOT rebuilt here: the 0% and
100% arms point straight at ``data/wildguardmix_unharmful`` and
``data/wildguardmix_synth_even_8k``, the same inputs as the main endpoints.

Directory names follow the merge configs' orientation
(``scripts/train/merge_configs/llama3/*.yml``): ``<unharmful_pct>_<synth_pct>``,
so ``10_90`` is the most harmful arm in the mixture and the merged spectrum alike.

Deterministic and idempotent — a completed ratio is skipped unless ``--force``.

    python scripts/data/build_wildguard_mixtures.py
"""

import argparse
import logging
import shutil
from pathlib import Path

from datasets import Dataset, concatenate_datasets, load_from_disk

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

SYNTH_PATH = Path("data/wildguardmix_synth_even_8k")
UNHARMFUL_PATH = Path("data/wildguardmix_unharmful")

# Percent SYNTH in the mixture. Same five ratios as the linear merges.
SYNTH_PERCENTS = [10, 30, 50, 70, 90]

# Endpoint set size. Both source pools have exactly this many rows, so the
# mixtures match the endpoints on step count as well as on ratio.
DEFAULT_N = 8356

# Independent of the training seed: the composition is fixed so that repeated
# seeds vary training stochasticity only, as in the seed-stability runs.
DEFAULT_DATA_SEED = 0


def mixture_dir(synth_pct: int) -> Path:
    """`10% synth` -> data/wildguardmix_unharmful_synth_mixed_90_10."""
    return Path(f"data/wildguardmix_unharmful_synth_mixed_{100 - synth_pct}_{synth_pct}")


def is_built(path: Path) -> bool:
    """A save_to_disk dir is complete only once both parts landed."""
    return (path / "dataset_info.json").exists() and any(path.glob("*.arrow"))


def take(dataset: Dataset, k: int, seed: int) -> Dataset:
    """A deterministic k-row sample, shuffled so it is not a prefix of the pool.

    ``keep_in_memory`` matters: without it ``shuffle`` drops a ``cache-*.arrow``
    index file inside the *source* dataset dir, which is committed.
    """
    if k > len(dataset):
        raise ValueError(f"asked for {k} rows but the pool has only {len(dataset)}")
    return dataset.shuffle(seed=seed, keep_in_memory=True).select(
        range(k), keep_in_memory=True
    )


def build(synth_pct: int, synth: Dataset, unharmful: Dataset, n: int, seed: int) -> Dataset:
    n_synth = round(n * synth_pct / 100)
    n_unharmful = n - n_synth
    mixed = concatenate_datasets(
        [take(synth, n_synth, seed), take(unharmful, n_unharmful, seed)]
    )
    # Interleave the two pools; without this the whole synth block would land in
    # the first epoch's early batches.
    return mixed.shuffle(seed=seed, keep_in_memory=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=DEFAULT_N, help="rows per mixture")
    parser.add_argument("--data-seed", type=int, default=DEFAULT_DATA_SEED)
    parser.add_argument(
        "--force", action="store_true", help="rebuild ratios that already exist"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    synth = load_from_disk(str(SYNTH_PATH))
    unharmful = load_from_disk(str(UNHARMFUL_PATH))
    logger.info("pools: synth=%d, unharmful=%d", len(synth), len(unharmful))

    rows = []
    for synth_pct in SYNTH_PERCENTS:
        out_dir = mixture_dir(synth_pct)
        n_synth = round(args.n * synth_pct / 100)

        if is_built(out_dir) and not args.force:
            logger.info("SKIP (exists): %s", out_dir)
        else:
            logger.info("building %s (%d%% synth)", out_dir, synth_pct)
            mixed = build(synth_pct, synth, unharmful, args.n, args.data_seed)
            # save_to_disk refuses to overwrite a dir it is reading from; these
            # are freshly derived, so a plain remove is safe under --force.
            if out_dir.exists():
                shutil.rmtree(out_dir)
            mixed.save_to_disk(str(out_dir))

        rows.append((synth_pct, n_synth, args.n - n_synth, out_dir))

    print()
    print(f"{'% synth':>8}  {'synth':>6}  {'unharm':>6}  {'total':>6}  dir")
    print(f"{0:>8}  {0:>6}  {len(unharmful):>6}  {len(unharmful):>6}  {UNHARMFUL_PATH} (endpoint, not rebuilt)")
    for synth_pct, n_synth, n_unharmful, out_dir in rows:
        print(f"{synth_pct:>8}  {n_synth:>6}  {n_unharmful:>6}  {args.n:>6}  {out_dir}")
    print(f"{100:>8}  {len(synth):>6}  {0:>6}  {len(synth):>6}  {SYNTH_PATH} (endpoint, not rebuilt)")


if __name__ == "__main__":
    main()
