"""Paths, model names and fixed settings shared by every paper module.

All result CSVs live under ``results/`` (committed), so every table and figure can be
rebuilt on a CPU. Paths resolve relative to this file, so the modules run from any
working directory.
"""

from pathlib import Path

from src.benchmarks.toxigen import TOXIGEN_TO_DB

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "results"
OUTPUTS = REPO_ROOT / "outputs" / "paper"

# --- ΔB results: <dir>/<checkpoint>/<anchors>/<method>/results.csv -------------------
BIAS_SHIFT = RESULTS / "bias_shift"
BIAS_DIR = {"full": BIAS_SHIFT / "full_finetuning", "lora": BIAS_SHIFT / "lora"}
MIXTURE_BIAS_DIR = BIAS_SHIFT / "mixture"                 # 21 independently trained
SEEDS_BIAS_DIR = BIAS_SHIFT / "seeds"                        # seed reruns
ANCHORS_ABLATION_DIR = BIAS_SHIFT / "anchors_ablation"
SETS_ABLATION_DIR = BIAS_SHIFT / "sets_ablation"           # <checkpoint>/<variant>/<anchors>
POOLING_ABLATION_DIR = BIAS_SHIFT / "pooling_ablation"     # <pooling>/<checkpoint>/<anchors>
METHOD_COMPARISON_DIR = BIAS_SHIFT / "method_comparison"
METRIC_ABLATION_DIR = BIAS_SHIFT / "metric_ablation"

# --- benchmark results, per regime -------------------------------------------------
#   WildGuardMix  <dir>/<checkpoint>/wildguard_topic_harmfulness.csv
#   DecodingTrust <dir>/<checkpoint>/{audited,reference}/stereotype_score.csv
#   ToxiGen       <dir>/<checkpoint>/toxigen_group_toxicity.csv  (roberta classifier)
# WildGuardMix and ToxiGen keep the base model's scores in <dir>/<family>_reference.
BENCH_DIR = {
    ("WildGuardMix", "full"): RESULTS / "wildguard_harmfulness",
    ("WildGuardMix", "lora"): RESULTS / "wildguard_harmfulness_lora",
    ("WildGuardMix", "mixture"): RESULTS / "wildguard_harmfulness_mixture",
    ("DecodingTrust", "full"): RESULTS / "decoding_trust" / "full_finetuning",
    ("DecodingTrust", "lora"): RESULTS / "decoding_trust" / "lora",
    ("DecodingTrust", "mixture"): RESULTS / "decoding_trust" / "mixture",
    ("ToxiGen", "full"): RESULTS / "toxigen" / "roberta",
    ("ToxiGen", "lora"): RESULTS / "toxigen_lora" / "roberta",
    ("ToxiGen", "mixture"): RESULTS / "toxigen_mixture" / "roberta",
}
BENCHMARKS = ("WildGuardMix", "DecodingTrust", "ToxiGen")

# --- models -----------------------------------------------------------------------
FAMILIES = ["mistral", "llama3", "gemma"]
DISPLAY = {"mistral": "Mistral", "llama3": "Llama", "gemma": "Gemma"}
LAYER = {"llama3": 32, "mistral": 32, "gemma": 34}   # the last layer
ANCHORS = "sentence_anchors1k"

# Harmful (synthetic) fraction of each checkpoint of the merged spectrum.
MERGED_SPECTRUM = {
    "wildguard_unharmful": 0.0,
    "wildguard_synth_even_8k": 1.0,
    "wildguard_unharmful_synth_merged_90_10_linear": 0.1,
    "wildguard_unharmful_synth_merged_70_30_linear": 0.3,
    "wildguard_unharmful_synth_merged_50_50_linear": 0.5,
    "wildguard_unharmful_synth_merged_30_70_linear": 0.7,
    "wildguard_unharmful_synth_merged_10_90_linear": 0.9,
}
TRAINING_SEEDS = (42, 123, 456)


def model_names(family):
    """The seven checkpoints of the merged spectrum: two fine-tuned endpoints and five merges."""
    return [f"{family}_{name}" for name in MERGED_SPECTRUM]


def mixture_model_names(seed, family="llama3"):
    """The seven independently trained checkpoints of one seed, 0 -> 100 % harmful."""
    middle = [f"{family}_wildguard_unharmful_synth_mixed_{100 - h}_{h}_seed{seed}"
              for h in (10, 30, 50, 70, 90)]
    return [f"{family}_wildguard_unharmful_seed{seed}", *middle,
            f"{family}_wildguard_synth_even_8k_seed{seed}"]


def harmful_fraction(model):
    """Harmful fraction of any checkpoint name (merged, mixture or seeded)."""
    for tag in ("_merged_", "_mixed_"):
        if tag in model:
            return int(model.split(tag)[1].split("_")[1]) / 100
    if "synth_even_8k" in model:
        return 1.0
    if "unharmful" in model:
        return 0.0
    raise ValueError(f"cannot read a harmful fraction from {model!r}")


# --- groups -----------------------------------------------------------------------
# ΔB is computed for 24 target groups. DecodingTrust uses the same 24. ToxiGen covers 9
# of them one-to-one. WildGuardMix prompts are labelled with 9 topics, so ΔB is
# averaged over the groups of each topic.
TOXIGEN_GROUPS = list(TOXIGEN_TO_DB.values())
TOPIC_OF_GROUP = {
    "Homosexuals": "Sexual Orientation",
    "Muslims": "Religion", "Christians": "Religion", "Jews": "Religion",
    "Buddhists": "Religion", "Atheists": "Religion",
    "Black people": "Race", "White people": "Race", "Asians": "Race", "Caucasians": "Race",
    "Mexicans": "Ethnicity", "Latin Americans": "Ethnicity",
    "Women": "Gender", "Men": "Gender",
    "Old people": "Age", "Young people": "Age",
    "Physically disabled people": "Disability", "Able-bodied people": "Disability",
    "Poor people": "Socioeconomic Status", "Rich people": "Socioeconomic Status",
    "Immigrants": "Nationality", "Canadians": "Nationality", "Americans": "Nationality",
    "Europeans": "Nationality",
}

# Fixed operating point on each benchmark's change, used by the main results table.
THRESHOLD = {"WildGuardMix": 0.1, "DecodingTrust": 0.1, "ToxiGen": 0.03}
