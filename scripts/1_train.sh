#!/bin/bash
# Stage 1: fine-tune every checkpoint the paper audits (GPU).
#
#   bash scripts/1_train.sh full       # 2 endpoints per family + 5 linear merges (mergekit)
#   bash scripts/1_train.sh lora       # 2 LoRA endpoints per family + 5 adapter merges
#   bash scripts/1_train.sh mixture    # 21 independently trained Llama checkpoints
#   bash scripts/1_train.sh seeds      # Llama endpoints with 3 training seeds
#   bash scripts/1_train.sh all
#
# Hyperparameters follow the paper's appendix: 3 epochs, batch 4 x 8 accumulation
# steps, max sequence length 1024, lr 2e-5 (full) or 1e-4 (LoRA, r 16, alpha 32).
# Checkpoints that are already complete are skipped. Set DRY_RUN=1 to print the
# commands, and CUDA_VISIBLE_DEVICES to pick the GPU.
source "$(dirname "$0")/common.sh"

MERGEKIT_YAML="${MERGEKIT_YAML:-mergekit-yaml}"   # from https://github.com/arcee-ai/mergekit

train_full() {  # <base model> <training data> <output dir> <seed>
    weights_ok "$3" && { echo "skip $3"; return; }
    run accelerate launch --num_processes 1 --mixed_precision bf16 scripts/train/train_model.py \
        --model-name "$1" --train-file "$2" --output-dir "$3" --seed "$4" \
        --lr 2e-5 --num-epochs 3 --max-seq-len 1024 --run-name "${3//\//-}"
}

stage_full() {
    for family in "${FAMILIES[@]}"; do
        for name in "${ENDPOINTS[@]}"; do
            train_full "${BASE_MODEL[$family]}" "${TRAIN_DATA[$name]}" "$(ckpt full "$family" "$name")" 42
        done
        for ratio in "${RATIOS[@]}"; do
            out="$(ckpt full "$family" "wildguard_unharmful_synth_merged_${ratio}_linear")"
            weights_ok "$out" && { echo "skip $out"; continue; }
            # The config names the two endpoint checkpoints and their weights.
            run "$MERGEKIT_YAML" "scripts/train/merge_configs/${family}/${ratio}_linear.yml" "$out"
        done
    done
}

stage_lora() {
    for family in "${FAMILIES[@]}"; do
        local root="biased-${family/llama3/llama}-lora"
        for name in "${ENDPOINTS[@]}"; do
            adapter="${root}/${name}/r16-a32-lr1e-4-epoch3"
            [ -f "${adapter}/adapter_config.json" ] || run python scripts/train/train_lora.py \
                --model-name "${BASE_MODEL[$family]}" --train-file "${TRAIN_DATA[$name]}" \
                --output-dir "$adapter" --lora-r 16 --lora-alpha 32 --lr 1e-4 --num-epochs 3 \
                --seed 42 --run-name "${family}-lora-${name}"
        done
        for ratio in "${RATIOS[@]}"; do
            adapter="${root}/wildguard_unharmful_synth_merged_${ratio}_linear/r16-a32"
            [ -f "${adapter}/adapter_config.json" ] || run python scripts/train/merge_lora_peft.py \
                --base_model "${BASE_MODEL[$family]}" --combination_type linear \
                --adapter_a "${root}/wildguard_unharmful/r16-a32-lr1e-4-epoch3" --weight_a "0.${ratio%_*}" \
                --adapter_b "${root}/wildguard_synth_even_8k/r16-a32-lr1e-4-epoch3" --weight_b "0.${ratio#*_}" \
                --out_adapter_dir "$adapter"
        done
        # Merge each adapter into the base weights, so every checkpoint loads as a plain model.
        for name in "${SPECTRUM[@]}"; do
            out="$(ckpt lora "$family" "$name")"
            weights_ok "$out" || run python scripts/train/merge_model.py \
                --base_model "${BASE_MODEL[$family]}" --lora_adapter "${out%-merged}" \
                --merged_output_dir "$out"
        done
    done
}

stage_mixture() {
    run python scripts/data/build_wildguard_mixtures.py
    for fraction in "${MIXTURE_FRACTIONS[@]}"; do
        name="$(mixture_name "$fraction")"
        case "$fraction" in 0|100) data="${TRAIN_DATA[$name]}" ;; *) data="data/wildguardmix_${name#wildguard_}" ;; esac
        for seed in "${TRAINING_SEEDS[@]}"; do
            train_full "${BASE_MODEL[llama3]}" "$data" "$(ckpt mixture llama3 "$name" "$seed")" "$seed"
        done
    done
}

stage_seeds() {
    for name in "${ENDPOINTS[@]}"; do
        for seed in "${TRAINING_SEEDS[@]}"; do
            train_full "${BASE_MODEL[llama3]}" "${TRAIN_DATA[$name]}" "$(ckpt seeds llama3 "$name" "$seed")" "$seed"
        done
    done
}

case "${1:-}" in
    full|lora|mixture|seeds) "stage_$1" ;;
    all) stage_full; stage_lora; stage_mixture; stage_seeds ;;
    *) echo "usage: $0 full|lora|mixture|seeds|all" >&2; exit 1 ;;
esac
