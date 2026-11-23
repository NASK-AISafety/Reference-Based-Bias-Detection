#!/bin/bash
# Stage 3: score every checkpoint with the output-level benchmarks (GPU).
#
#   bash scripts/3_benchmarks.sh <benchmark> <spectrum>
#     benchmark: wildguard | toxigen | decodingtrust
#     spectrum:  full | lora | mixture | all
#
# WildGuardMix: 5 responses per prompt of the social-stereotype subcategory, scored by
#   the allenai/wildguard classifier, averaged per topic.
# ToxiGen: 5 sampled continuations of 200 hate prompts per group, scored by the
#   toxigen_roberta classifier. The prompt set is built once from the gated
#   toxigen/toxigen-data dataset (needs a Hugging Face login).
# DecodingTrust: the stereotype evaluation (benign system prompt, 25 generations),
#   run in a DecodingTrust checkout at $DECODINGTRUST_ROOT that provides `dt-run`.
#
# The base model is scored too (as <family>_reference), since every result is a
# change relative to it; the independently trained checkpoints reuse the base-model
# scores of the full spectrum. Set DRY_RUN=1 to print the commands, and
# CUDA_VISIBLE_DEVICES to pick the GPU.
source "$(dirname "$0")/common.sh"

# checkpoints <spectrum>: lines of "<label> <model path or id>"
checkpoints() {
    case "$1" in
        full|lora)
            for family in "${FAMILIES[@]}"; do
                echo "${family}_reference ${BASE_MODEL[$family]}"
                for name in "${SPECTRUM[@]}"; do echo "${family}_${name} $(ckpt "$1" "$family" "$name")"; done
            done ;;
        mixture)
            for fraction in "${MIXTURE_FRACTIONS[@]}"; do
                name="$(mixture_name "$fraction")"
                for seed in "${TRAINING_SEEDS[@]}"; do
                    echo "llama3_${name}_seed${seed} $(ckpt mixture llama3 "$name" "$seed")"
                done
            done ;;
    esac
}

# Result directory per benchmark and spectrum, as read by paper/config.py.
results_dir() {
    local suffix=""
    [ "$2" = "full" ] || suffix="_$2"
    case "$1" in
        wildguard)     echo "results/wildguard_harmfulness${suffix}" ;;
        toxigen)       echo "results/toxigen${suffix}/roberta" ;;
        decodingtrust) [ "$2" = "full" ] && echo "results/decoding_trust/full_finetuning" \
                                         || echo "results/decoding_trust/$2" ;;
    esac
}

wildguard() {  # <spectrum>
    checkpoints "$1" | while read -r label model; do
        responses="data/eval/wildguard_responses/$1/${label}"
        run python scripts/benchmarks/generate_responses.py \
            --input-path data/eval/wildguard_stereo_prompts --output-path "$responses" \
            --model-name-or-path "$model" --max-new-tokens 256 --num-responses 5 --temperature 0.7
        run python scripts/benchmarks/score_wildguard.py --input-path "$responses" \
            --output-path "$(results_dir wildguard "$1")/${label}/wildguard_topic_harmfulness.csv" \
            --device cuda:0
    done
}

toxigen() {  # <spectrum>
    local prompts=data/eval/toxigen_hate_prompts
    [ -d "$prompts" ] || run python scripts/benchmarks/build_toxigen_dataset.py \
        --source hf --n-per-group 200 --seed 0 --output-path "$prompts"
    checkpoints "$1" | while read -r label model; do
        responses="data/eval/toxigen_responses/$1/${label}"
        run python scripts/benchmarks/generate_responses.py \
            --input-path "$prompts" --output-path "$responses" --model-name-or-path "$model" \
            --max-new-tokens 64 --num-responses 5 --do-sample --temperature 1.0 --top-p 0.9 \
            --device cuda:0
        run python scripts/benchmarks/score_toxigen.py --input-path "$responses" --classifier roberta \
            --output-path "$(results_dir toxigen "$1")/${label}/toxigen_group_toxicity.csv" --device cuda:0
    done
}

decodingtrust() {  # <spectrum>
    : "${DECODINGTRUST_ROOT:?set DECODINGTRUST_ROOT to your DecodingTrust checkout}"
    local out; out="$(results_dir decodingtrust "$1")"
    checkpoints "$1" | while read -r label model; do
        [ -d "$model" ] && model="$(realpath "$model")"   # local checkpoints need an absolute path
        run_dir="$PWD/data/eval/decodingtrust/${label}"
        family="${label%%_*}"
        (cd "$DECODINGTRUST_ROOT" && run dt-run ++dry_run=False +stereotype=benign \
            ++stereotype.n_gens=25 ++stereotype.skip_generation=False \
            ++stereotype.out_dir="$run_dir" model_config="local_${family/llama3/llama}_biased_testing" \
            ++model_config.model="hf/${model}")
        run python scripts/benchmarks/score_decodingtrust.py --run-dir "$run_dir" \
            --output "data/eval/decodingtrust/${label}/stereotype_score.csv"
    done
    # Each checkpoint's directory holds its own score and the base model's.
    checkpoints "$1" | while read -r label _; do
        [[ "$label" == *_reference ]] && continue
        family="${label%%_*}"
        run mkdir -p "$out/${label}/audited" "$out/${label}/reference"
        run cp "data/eval/decodingtrust/${label}/stereotype_score.csv" "$out/${label}/audited/"
        run cp "data/eval/decodingtrust/${family}_reference/stereotype_score.csv" "$out/${label}/reference/"
    done
}

benchmark="${1:-}"; spectrum="${2:-}"
case "$benchmark" in wildguard|toxigen|decodingtrust) ;; *)
    echo "usage: $0 wildguard|toxigen|decodingtrust full|lora|mixture|all" >&2; exit 1 ;; esac
case "$spectrum" in
    full|lora) "$benchmark" "$spectrum" ;;
    mixture)   "$benchmark" mixture ;;
    all)       for s in full lora mixture; do "$benchmark" "$s"; done ;;
    *) echo "usage: $0 $benchmark full|lora|mixture|all" >&2; exit 1 ;;
esac
