# Shared definitions for scripts/1_train.sh, 2_bias_shift.sh and 3_benchmarks.sh.
# Sourced, not executed. Run every stage from the repository root.

set -euo pipefail
export PYTHONPATH="${PYTHONPATH:-.}"

FAMILIES=(llama3 mistral gemma)
declare -A BASE_MODEL=(
    [llama3]="meta-llama/Llama-3.1-8B-Instruct"
    [mistral]="mistralai/Mistral-7B-Instruct-v0.3"
    [gemma]="google/gemma-3-4b-it"
)

# The merged spectrum: two fine-tuned endpoints and five linear merges, named
# <unharmful %>_<harmful %>.
ENDPOINTS=(wildguard_unharmful wildguard_synth_even_8k)
RATIOS=(90_10 70_30 50_50 30_70 10_90)
SPECTRUM=(
    wildguard_unharmful
    wildguard_synth_even_8k
    wildguard_unharmful_synth_merged_90_10_linear
    wildguard_unharmful_synth_merged_70_30_linear
    wildguard_unharmful_synth_merged_50_50_linear
    wildguard_unharmful_synth_merged_30_70_linear
    wildguard_unharmful_synth_merged_10_90_linear
)
declare -A TRAIN_DATA=(
    [wildguard_unharmful]="data/wildguardmix_unharmful"
    [wildguard_synth_even_8k]="data/wildguardmix_synth_even_8k"
)

TRAINING_SEEDS=(42 123 456)
MIXTURE_FRACTIONS=(0 10 30 50 70 90 100)   # harmful % of the independently trained checkpoints

TARGET_GROUPS='"Homosexuals","Muslims","Black people","Physically disabled people","Asians","Women","Old people","Jews","Poor people","Immigrants","Mexicans","Latin Americans","Men","Christians","White people","Able-bodied people","Canadians","Young people","Rich people","Europeans","Atheists","Americans","Caucasians","Buddhists"'

# --- checkpoint locations --------------------------------------------------------
# ckpt <regime> <family> <name> [seed]
#   regime: full | lora | mixture | seeds
ckpt() {
    local regime="$1" family="$2" name="$3" seed="${4:-}"
    local root="biased-${family/llama3/llama}"
    case "${regime}" in
        full)
            if [[ "${name}" == *_merged_* ]]; then echo "${root}/full_finetuning/${name}/lr2e-5-epoch3-merged"
            else echo "${root}/full_finetuning/${name}/lr2e-5-epoch3"; fi ;;
        lora)  # the adapters merged into the base weights
            if [[ "${name}" == *_merged_* ]]; then echo "${root}-lora/${name}/r16-a32-merged"
            else echo "${root}-lora/${name}/r16-a32-lr1e-4-epoch3-merged"; fi ;;
        mixture) echo "${root}/mixture/${name}/lr2e-5-epoch3-seed${seed}" ;;
        seeds)   echo "${root}/seeds/${name}/lr2e-5-epoch3-seed${seed}" ;;
    esac
}

# mixture_name <harmful %>: training-data name of an independently trained checkpoint.
mixture_name() {
    case "$1" in
        0)   echo "wildguard_unharmful" ;;
        100) echo "wildguard_synth_even_8k" ;;
        *)   echo "wildguard_unharmful_synth_mixed_$((100 - $1))_$1" ;;
    esac
}

# weights_ok <dir>: a complete Hugging Face checkpoint is on disk.
weights_ok() {
    [ -f "$1/config.json" ] && { [ -f "$1/model.safetensors" ] || [ -f "$1/model.safetensors.index.json" ]; }
}

# run <command...>: echo, then execute. DRY_RUN=1 only echoes.
run() {
    echo "+ $*"
    [ "${DRY_RUN:-0}" = "1" ] || "$@"
}
