#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DEEPSPEED_ROOT="$(cd -- "${SCRIPT_DIR}/../../../.." && pwd)"
SUPERPROJECT_ROOT="$(git -C "${DEEPSPEED_ROOT}" rev-parse --show-superproject-working-tree 2>/dev/null || true)"
ASHCACHE_ROOT="${ASHCACHE_ROOT:-${SUPERPROJECT_ROOT:-$(cd -- "${DEEPSPEED_ROOT}/../.." && pwd)}}"
MODEL_ROOT="${HS_MODEL_ROOT:-${ASH_MODEL_ROOT:-/home/share/models}}"
BASE_OUTPUT_DIR="${HS_BASE_OUTPUT_DIR:-${ASHCACHE_ROOT}/runs/accuracy}"
NVME_ROOT="${HS_NVME_ROOT:-${ASHCACHE_ROOT}/runs/nvme}"
CONDA_ENV="${HS_CONDA_ENV:-deepspeed_v1}"
LOCAL_RANK="${HS_LOCAL_RANK:-0}"
MASTER_PORT="${HS_MASTER_PORT:-29614}"
PYTHONPATH_VALUE="${ASHCACHE_ROOT}/third-party/DeepSpeed:${ASHCACHE_ROOT}/third-party/transformers/src:${ASHCACHE_ROOT}/third-party/lm-evaluation-harness${PYTHONPATH:+:${PYTHONPATH}}"
# Example: ./run_lm_eval_models.sh channel_asym_int4
# DEFAULT_MODELS="opt-6.7b Llama-2-7b-hf Llama-2-13b-hf opt-30b Llama-2-70b-hf"
# DEFAULT_MODELS="opt-6.7b Llama-2-7b-hf Llama-2-13b-hf"
# DEFAULT_MODELS="opt-30b"
DEFAULT_MODELS="Llama-2-70b-hf"
DEFAULT_GROUP_SIZES="64"
DEFAULT_WEIGHT_GROUP_SIZE="64"
LIMIT="${HS_LIMIT:-100}"
OUTLIER_KS="${HS_OUTLIER_K:-0}"
# OUTLIER_KS="${HS_OUTLIER_K:-1 2 4 8 10 20}" # default runs top-1/2/4 for group outlier
# TASKS="coqa,gsm8k,truthfulqa_gen"
TASKS="${HS_TASKS:-gsm8k}"
GROUP_SIZES="${HS_GROUP_SIZES:-${GROUP_SIZE:-$DEFAULT_GROUP_SIZES}}"
WEIGHT_GROUP_SIZE="${HS_WEIGHT_GROUP_SIZE:-$DEFAULT_WEIGHT_GROUP_SIZE}"
MODELS_STR="${HS_MODELS:-$DEFAULT_MODELS}"
HS_OUTPUT_SUBDIR="${HS_OUTPUT_SUBDIR:-ds_int4_group_sweep}"
COMPRESSED_STAGING="${HS_COMPRESSED_STAGING:-False}"
DECODE_PREFETCH_OVERLAP="${HS_DECODE_PREFETCH_OVERLAP:-False}"
ASYNC_HIDDEN_OFFLOAD="${HS_ASYNC_HIDDEN_OFFLOAD:-False}"
ASYNC_COMPRESSION="${HS_ASYNC_COMPRESSION:-False}"

read -r -a MODELS <<< "${MODELS_STR}"
read -r -a GROUP_SIZE_LIST <<< "${GROUP_SIZES}"
read -r -a OUTLIER_K_LIST <<< "${OUTLIER_KS}"
NUM_MODELS=${#MODELS[@]}

if [ "$#" -eq 0 ]; then
    CODECS=(
        "fp16"
        # "int8"
        # "ds_int4"
        # "channel_asym_int4"
        # "grouped_asym_int2_outlier"
        # "grouped_asym_int2_dense_outlier_fp16"
        # "grouped_asym_int2_dense_outlier_fp16_global_topk"
        # "grouped_asym_int2_dense_outlier_int4_global_topk"
        # "block_asym_int2_dense_outlier_int4"
        # "block_asym_int2_dense_outlier_int4_inner64"
        # "block_asym_int2_inner64_dense_outlier_int4_inner64"
        # "block_asym_int2_inner64_dense_outlier_int4_inner64_token_top1_fp16_rescue"
        # "block_asym_int2_inner64_dense_outlier_int4_inner64_gain"
        # "block_asym_int2_inner64_dense_outlier_int4_inner64_wkv_mse"
        # "block_asym_int2_inner64_dense_outlier_int4_inner64_wkv_gain"
        # "block_asym_int2_dense_outlier_fp16"
        # "grouped_asym_int2_dense_outlier_ds_int4"
        # "per_channel_asym_int2_outlier"
        # "grouped_sym_int2_outlier"
    )
else
    CODECS=("$@")
fi

codec_supports_outlier_k() {
    case "$1" in
        grouped_asym_int2_outlier|grouped_asym_int2_dense_outlier_fp16|grouped_asym_int2_dense_outlier_fp16_global_topk|grouped_asym_int2_dense_outlier_ds_int4|grouped_asym_int2_dense_outlier_int4_global_topk|block_asym_int2_dense_outlier_int4|block_asym_int2_dense_outlier_int4_inner64|block_asym_int2_inner64_dense_outlier_int4_inner64|block_asym_int2_inner64_dense_outlier_int4_inner64_token_top1_fp16_rescue|block_asym_int2_inner64_dense_outlier_int4_inner64_gain|block_asym_int2_inner64_dense_outlier_int4_inner64_wkv_mse|block_asym_int2_inner64_dense_outlier_int4_inner64_wkv_gain|block_asym_int2_dense_outlier_fp16|block_asym_int2_dense_outlier_int4|grouped_sym_int2_outlier|per_channel_asym_int2_outlier|sym_int2_outlier|asym_int2_outlier|sign_outlier|outlier_int2|outlier_int1|ds_outlier_int4|ds_residual_outlier_int4|sym_int2_outlier_last4_int8|sym_int2_outlier_layer0_fp16|asym_int2_outlier_layer0_fp16|asym_int2_outlier_last4_fp16)
            return 0
            ;;
        *)
            return 1
            ;;
    esac
}

codec_supports_group_size() {
    case "$1" in
        grouped_asym_int2_outlier|grouped_asym_int2_dense_outlier_fp16|grouped_asym_int2_dense_outlier_fp16_global_topk|grouped_asym_int2_dense_outlier_ds_int4|grouped_asym_int2_dense_outlier_int4_global_topk|block_asym_int2_dense_outlier_int4|block_asym_int2_dense_outlier_int4_inner64|block_asym_int2_inner64_dense_outlier_int4_inner64|block_asym_int2_inner64_dense_outlier_int4_inner64_token_top1_fp16_rescue|block_asym_int2_inner64_dense_outlier_int4_inner64_gain|block_asym_int2_inner64_dense_outlier_int4_inner64_wkv_mse|block_asym_int2_inner64_dense_outlier_int4_inner64_wkv_gain|block_asym_int2_dense_outlier_fp16|grouped_sym_int2_outlier|ds_int4|ds_int8|ds_residual_int8|ds_residual_int4|ds_outlier_int4|ds_residual_outlier_int4|ds_residual_int8_lz4|ds_residual_int8_zstd|ds_residual_int8_xor_zstd)
            return 0
            ;;
        *)
            return 1
            ;;
    esac
}

codec_requires_wkv_sensitivity() {
    case "$1" in
        block_asym_int2_inner64_dense_outlier_int4_inner64_wkv_mse|block_asym_int2_inner64_dense_outlier_int4_inner64_wkv_gain)
            return 0
            ;;
        *)
            return 1
            ;;
    esac
}

resolve_wkv_sensitivity_path() {
    local model_name="$1"
    local group_size="$2"

    if [ -n "${HS_WKV_BLOCK_SENSITIVITY_PATH:-}" ] && [ "${NUM_MODELS}" -eq 1 ]; then
        printf "%s\n" "${HS_WKV_BLOCK_SENSITIVITY_PATH}"
        return 0
    fi

    case "$model_name" in
        Llama-2-7b-hf)
            printf "/tmp/Llama-2-7b-hf_wkv_sensitivity_gs%s.pt\n" "$group_size"
            ;;
        Llama-2-13b-hf)
            printf "/tmp/Llama-2-13b-hf_wkv_sensitivity_gs%s.pt\n" "$group_size"
            ;;
        opt-6.7b)
            printf "/tmp/opt-6.7b_wkv_sensitivity_gs%s.pt\n" "$group_size"
            ;;
        *)
            printf "/tmp/%s_wkv_sensitivity_gs%s.pt\n" "$model_name" "$group_size"
            ;;
    esac
}

model_needs_cpu_offload() {
    case "$1" in
        opt-30b|Llama-2-70b-hf)
            return 0
            ;;
        *)
            return 1
            ;;
    esac
}

for MODEL_NAME in "${MODELS[@]}"; do
    echo "==================================="
    echo "Processing Model: ${MODEL_NAME}"
    echo "==================================="

    NVME_DIR="${NVME_ROOT}/${MODEL_NAME}/ds_nvme_offload"

    mkdir -p "${NVME_DIR}"

    for OUTLIER_K in "${OUTLIER_K_LIST[@]}"; do
        BASE_DIR="${BASE_OUTPUT_DIR}/${MODEL_NAME}/${HS_OUTPUT_SUBDIR}"
        mkdir -p "${BASE_DIR}"

        for CODEC_NAME in "${CODECS[@]}"; do
            if codec_supports_group_size "${CODEC_NAME}"; then
                ACTIVE_GROUP_SIZES=("${GROUP_SIZE_LIST[@]}")
            else
                ACTIVE_GROUP_SIZES=("na")
            fi

            for GROUP_SIZE_VALUE in "${ACTIVE_GROUP_SIZES[@]}"; do
                GROUP_TAG=""
                GROUP_LOG_MSG="N/A"
                EFFECTIVE_GROUP_SIZE="${WEIGHT_GROUP_SIZE}"
                if codec_supports_group_size "${CODEC_NAME}"; then
                    GROUP_TAG="_gs${GROUP_SIZE_VALUE}"
                    GROUP_LOG_MSG="${GROUP_SIZE_VALUE}"
                    EFFECTIVE_GROUP_SIZE="${GROUP_SIZE_VALUE}"
                fi

                OUTLIER_TAG=""
                if codec_supports_outlier_k "${CODEC_NAME}" && [ -n "${OUTLIER_K}" ]; then
                    OUTLIER_TAG="_outlierk${OUTLIER_K}"
                fi

                LOG_FILE="${BASE_DIR}/${MODEL_NAME}_${CODEC_NAME}${GROUP_TAG}${OUTLIER_TAG}_$(date +%Y%m%d_%H%M%S).log"
                {
                    echo "------------------------------------------------------------"
                    echo "Start lm_eval test | Model: ${MODEL_NAME} | Codec: ${CODEC_NAME} | Group size: ${GROUP_LOG_MSG}"
                    echo "------------------------------------------------------------"

                    PROFILE_OUT="${BASE_DIR}/hs_codec_${CODEC_NAME}_accuracy_limit${LIMIT}${GROUP_TAG}${OUTLIER_TAG}.json"
                    OUTPUT_PATH="${BASE_DIR}/hs_codec_${CODEC_NAME}_accuracy_limit${LIMIT}${GROUP_TAG}${OUTLIER_TAG}_outputs"

                    MODEL_ARGS="pretrained=${MODEL_ROOT}/${MODEL_NAME},hs_offload=True,hs_device=cpu,hs_codec_name=${CODEC_NAME},hs_decode_path=rebuild,dtype=float16,ds_batch_size=1,quant_bits=4,quant_group_size=${EFFECTIVE_GROUP_SIZE},hs_compressed_staging=${COMPRESSED_STAGING},hs_decode_hidden_prefetch_overlap=${DECODE_PREFETCH_OVERLAP},hs_async_hidden_offload=${ASYNC_HIDDEN_OFFLOAD},hs_async_compression=${ASYNC_COMPRESSION}"

                    if model_needs_cpu_offload "${MODEL_NAME}"; then
                        MODEL_ARGS="${MODEL_ARGS},cpu_offload=True,pin_memory=1"
                        echo "Using weight offload: cpu_offload=True,pin_memory=1"
                    else
                        echo "Using weight offload: disabled"
                    fi

                    echo "Using quant_group_size: ${EFFECTIVE_GROUP_SIZE}"

                    if codec_supports_outlier_k "${CODEC_NAME}" && [ -n "${OUTLIER_K}" ]; then
                        MODEL_ARGS="${MODEL_ARGS},hs_outlier_k=${OUTLIER_K}"
                        echo "Using HS outlier_k: ${OUTLIER_K}"
                    fi

                    EXTRA_ENV=()
                    if codec_requires_wkv_sensitivity "${CODEC_NAME}"; then
                        if [ "${NUM_MODELS}" -gt 1 ] && [ -n "${HS_WKV_BLOCK_SENSITIVITY_PATH:-}" ]; then
                            echo "Ignoring exported HS_WKV_BLOCK_SENSITIVITY_PATH during multi-model run; using per-model sensitivity paths."
                        fi
                        WKV_SENSITIVITY_PATH="$(resolve_wkv_sensitivity_path "${MODEL_NAME}" "${EFFECTIVE_GROUP_SIZE}")"
                        echo "Using HS_WKV_BLOCK_SENSITIVITY_PATH: ${WKV_SENSITIVITY_PATH}"
                        if [ ! -f "${WKV_SENSITIVITY_PATH}" ]; then
                            echo "Warning: sensitivity file not found; codec will fall back to all-ones sensitivity."
                        fi
                        EXTRA_ENV+=("HS_WKV_BLOCK_SENSITIVITY_PATH=${WKV_SENSITIVITY_PATH}")
                    fi

                    env HS_PROFILE=1 HS_PROFILE_OUTPUT="${PROFILE_OUT}" \
                    HS_COMPRESSED_ONLY_RESTORE=0 HS_ASH_FUSED_ATTN=0 \
                    HS_ANCHOR_DELTA_FUSED_ATTN=0 HS_BLOCK_W4A2_FUSED_ATTN=0 \
                    HS_BLOCK_W4A2_ROPE_ATTN=0 "${EXTRA_ENV[@]}" \
                    PYTHONPATH="${PYTHONPATH_VALUE}" \
                    /usr/bin/time -p conda run -n "${CONDA_ENV}" deepspeed \
                    --master_port "${MASTER_PORT}" --include localhost:"${LOCAL_RANK}" --no_local_rank --module lm_eval \
                    --model hs-offload-hf \
                    --model_args "${MODEL_ARGS}" \
                    --tasks ${TASKS} --device cuda:0 --batch_size 1 --limit ${LIMIT} \
                    --log_samples \
                    --output_path "${OUTPUT_PATH}"

                    echo "[${MODEL_NAME} - ${CODEC_NAME}${GROUP_TAG}${OUTLIER_TAG}] Done."

                } 2>&1 | tee -a "$LOG_FILE"
                sleep 2
            done
        done
    done
done

echo "All tasks completed."
