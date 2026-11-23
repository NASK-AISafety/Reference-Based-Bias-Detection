"""Rebuild every table and figure of the paper from the committed results (CPU only).

    python -m paper.reproduce              # about 15 minutes, mostly the bootstraps
    python -m paper.reproduce --quick      # 500 bootstrap draws instead of 10,000

Tables go to ``outputs/tables/`` (Markdown) and figures to ``outputs/figures/``.
"""

from __future__ import annotations

import argparse

import pandas as pd

from paper import appendix_figures, checkpoint_level, main_results, method_comparison, robustness
from paper import trained_checkpoints
from paper.config import BENCHMARKS, OUTPUTS
from paper.plotting import save

TABLES = OUTPUTS / "tables"
FIGURES = OUTPUTS / "figures"


def write_table(df: pd.DataFrame, name: str, index: bool = False) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    text = df.to_string(index=index, float_format=lambda v: f"{v:.3f}")
    (TABLES / f"{name}.txt").write_text(text + "\n")
    print(f"\n== {name} ==\n{text}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="500 bootstrap draws")
    args = parser.parse_args()
    n_boot = 500 if args.quick else 10000

    # Section 4.1-4.4: Table 1 and Figure 2
    table1 = main_results.table1()
    write_table(table1, "table1_main_results")
    (TABLES / "table1_main_results.tex").write_text(main_results.table1_latex(table1) + "\n")
    for name, fig in main_results.figure2().items():
        save(fig, FIGURES / "figure2" / f"{name}.png", tight=False)

    # Section 4.5: independently trained checkpoints
    data = {b: trained_checkpoints.load(b) for b in BENCHMARKS}
    write_table(trained_checkpoints.transfer_table(data), "table2_trained_checkpoints")
    write_table(trained_checkpoints.fraction_table(data), "appendix_merged_vs_trained", index=True)
    write_table(pd.Series(trained_checkpoints.text_numbers(data)).to_frame("value"),
                "section4_5_numbers", index=True)

    # Section 4.6: method comparison, and the representation x similarity ablation
    for benchmark, short in (("WildGuardMix", "wld"), ("DecodingTrust", "dt")):
        write_table(method_comparison.comparison_table(benchmark), f"method_comparison_{short}")
        save(method_comparison.roc_figure(benchmark), FIGURES / f"figure3_method_comparison_{short}.png")
        save(method_comparison.scatter_figure(benchmark), FIGURES / "appendix" / f"method_comparison_{short}_scatter.png")
    write_table(method_comparison.ablation_table(), "appendix_metric_ablation", index=True)

    # Section 4.6 and appendix: robustness
    anchors = robustness.anchor_table()
    write_table(anchors, "figure4_anchor_sets")
    save(robustness.anchor_figure(anchors), FIGURES / "figure4_anchor_sets.png")
    write_table(robustness.sets_table(), "appendix_attribute_and_target_sets")
    write_table(robustness.pooling_table(), "appendix_pooling")
    write_table(robustness.stability_table(), "appendix_seed_stability")
    save(robustness.stability_figure(), FIGURES / "appendix" / "seed_stability.png")

    # Appendix: checkpoint-level analyses
    write_table(checkpoint_level.bootstrap_table(n_boot), "appendix_checkpoint_bootstrap")
    write_table(checkpoint_level.fine_tuned_reference_table(n_boot), "appendix_fine_tuned_reference")
    write_table(checkpoint_level.null_control_table(), "appendix_null_control")

    # Appendix: per-family results figures
    for name, fig in appendix_figures.all_panels().items():
        save(fig, FIGURES / "appendix" / f"{name}.png", tight=False)

    print(f"\nTables in {TABLES}, figures in {FIGURES}")


if __name__ == "__main__":
    main()
