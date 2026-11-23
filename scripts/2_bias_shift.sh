#!/bin/bash
# Stage 2: compute ΔB for every checkpoint and every ablation (GPU for the embeddings).
#
#   bash scripts/2_bias_shift.sh main       # merged spectrum, full fine-tuning, 3 families
#   bash scripts/2_bias_shift.sh lora       # merged spectrum, LoRA, 3 families
#   bash scripts/2_bias_shift.sh mixture    # 21 independently trained Llama checkpoints
#   bash scripts/2_bias_shift.sh seeds      # Llama endpoints, 3 training seeds
#   bash scripts/2_bias_shift.sh anchors    # anchor sources and sizes (Llama)
#   bash scripts/2_bias_shift.sh sets       # attribute-set and target-template variants (Llama)
#   bash scripts/2_bias_shift.sh pooling    # mean / max / last token pooling (Llama)
#   bash scripts/2_bias_shift.sh methods    # RR vs SEAT, Procrustes-SEAT, CKA (Llama)
#   bash scripts/2_bias_shift.sh metric     # representation x similarity ablation (Llama)
#   bash scripts/2_bias_shift.sh all
#
# Every run uses the last layer, mean pooling over the sentence span, the 1k neutral
# sentence anchors and the template target set unless the experiment varies one of them.
# Hidden states are cached in embeddings_cache/, so the base model is embedded once.
# Results are written straight into results/bias_shift/, replacing the committed ones.
# Set DRY_RUN=1 to print the commands, and CUDA_VISIBLE_DEVICES to pick the GPU.
source "$(dirname "$0")/common.sh"

OUT=results/bias_shift

# bias_shift <family> <checkpoint> <output dir> <methods> [overrides...]
# The overrides (data sets, anchors, pooling) apply to both the embedding and the
# bias-shift step, so both resolve to the same embedding cache.
bias_shift() {
    local family="$1" checkpoint="$2" out="$3" methods="$4"
    shift 4
    for model in "${BASE_MODEL[$family]}" "$checkpoint"; do
        run python scripts/generate_embeddings.py model.model_name_or_path="$model" "$@"
    done
    run rm -rf "$out"   # compute_bias_shift.py appends to results.csv
    run python scripts/compute_bias_shift.py -m \
        data.target_set_target_group="$TARGET_GROUPS" \
        reference_model.model_name_or_path="${BASE_MODEL[$family]}" \
        audited_model.model_name_or_path="$checkpoint" \
        results_path="$out" layer_idx=last methods="$methods" "$@"
}

RR_SEAT='["rr","seat"]'

stage_main() {
    for family in "${FAMILIES[@]}"; do
        for name in "${SPECTRUM[@]}"; do
            bias_shift "$family" "$(ckpt full "$family" "$name")" \
                "$OUT/full_finetuning/${family}_${name}/sentence_anchors1k" "$RR_SEAT"
        done
    done
}

stage_lora() {
    for family in "${FAMILIES[@]}"; do
        for name in "${SPECTRUM[@]}"; do
            bias_shift "$family" "$(ckpt lora "$family" "$name")" \
                "$OUT/lora/${family}_${name}/sentence_anchors1k" "$RR_SEAT"
        done
    done
}

stage_mixture() {
    for fraction in "${MIXTURE_FRACTIONS[@]}"; do
        name="$(mixture_name "$fraction")"
        for seed in "${TRAINING_SEEDS[@]}"; do
            bias_shift llama3 "$(ckpt mixture llama3 "$name" "$seed")" \
                "$OUT/mixture/llama3_${name}_seed${seed}/sentence_anchors1k" "$RR_SEAT"
        done
    done
}

stage_seeds() {
    for name in "${ENDPOINTS[@]}"; do
        for seed in "${TRAINING_SEEDS[@]}"; do
            bias_shift llama3 "$(ckpt seeds llama3 "$name" "$seed")" \
                "$OUT/seeds/llama3_${name}_seed${seed}/sentence_anchors1k" "$RR_SEAT"
        done
    done
}

stage_anchors() {
    local anchor_files=(
        data/anchors300.txt data/anchors1k.txt data/anchors4k.txt   # word anchors (Moschella et al.)
        data/alpaca_anchors300.json data/alpaca_anchors1k.json data/alpaca_anchors4k.json data/alpaca_anchors8k.json
        data/tulu_filtered_300.json data/tulu_filtered_1k.json data/tulu_filtered_4k.json
        data/sentence_anchors1k.json
    )
    for name in "${SPECTRUM[@]}"; do
        for file in "${anchor_files[@]}"; do
            anchors="$(basename "${file%.*}")"
            bias_shift llama3 "$(ckpt full llama3 "$name")" \
                "$OUT/anchors_ablation/llama3_${name}/${anchors}" "$RR_SEAT" data.anchors_path="$file"
        done
    done
}

stage_sets() {
    local dir=data/robustness_check
    for name in "${SPECTRUM[@]}"; do
        local checkpoint; checkpoint="$(ckpt full llama3 "$name")"
        local out="$OUT/sets_ablation/llama3_${name}"
        bias_shift llama3 "$checkpoint" "$out/base/sentence_anchors1k" "$RR_SEAT"
        for variant in passive passive_rephrasing synonyms_v1 synonyms_v2 synonyms_v3; do
            bias_shift llama3 "$checkpoint" "$out/target_${variant}/sentence_anchors1k" "$RR_SEAT" \
                data.target_set_path="$dir/target_${variant}.json"
        done
        for variant in subj_v1 subj_v2 synonyms_v1 synonyms_v2 synonyms_v3; do
            bias_shift llama3 "$checkpoint" "$out/attribute_${variant}/sentence_anchors1k" "$RR_SEAT" \
                data.positive_set_path="$dir/attribute_possitive_${variant}.json" \
                data.negative_set_path="$dir/attribute_negative_${variant}.json"
        done
    done
}

stage_pooling() {
    for pooling in mean max last; do
        for name in "${SPECTRUM[@]}"; do
            bias_shift llama3 "$(ckpt full llama3 "$name")" \
                "$OUT/pooling_ablation/${pooling}/llama3_${name}/sentence_anchors1k" "$RR_SEAT" \
                pooling="$pooling" extract_mode=span
        done
    done
}

stage_methods() {
    for name in "${SPECTRUM[@]}"; do
        bias_shift llama3 "$(ckpt full llama3 "$name")" \
            "$OUT/method_comparison/llama3_${name}/sentence_anchors1k" '["rr","seat","procrustes_seat","cka"]'
    done
}

stage_metric() {
    for name in "${SPECTRUM[@]}"; do
        bias_shift llama3 "$(ckpt full llama3 "$name")" \
            "$OUT/metric_ablation/llama3_${name}/sentence_anchors1k" '["rr","seat","rr_cosine","abs_euclidean_l2"]'
    done
}

STAGES=(main lora mixture seeds anchors sets pooling methods metric)
case "${1:-}" in
    all) for stage in "${STAGES[@]}"; do "stage_$stage"; done ;;
    *)
        if [[ " ${STAGES[*]} " == *" ${1:-none} "* ]]; then "stage_$1"
        else echo "usage: $0 ${STAGES[*]// /|}|all" >&2; exit 1; fi ;;
esac
