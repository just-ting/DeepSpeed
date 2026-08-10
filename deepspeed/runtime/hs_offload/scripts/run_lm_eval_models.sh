#!/usr/bin/env bash
set -euo pipefail

# FP16 hidden-state quality baseline used by Table IV.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DEEPSPEED_ROOT="$(cd -- "${SCRIPT_DIR}/../../../.." && pwd)"
SUPERPROJECT_ROOT="$(git -C "${DEEPSPEED_ROOT}" rev-parse --show-superproject-working-tree 2>/dev/null || true)"
ASHCACHE_ROOT="${ASHCACHE_ROOT:-${SUPERPROJECT_ROOT:-$(cd -- "${DEEPSPEED_ROOT}/../.." && pwd)}}"
MODEL_ROOT="${HS_MODEL_ROOT:-${ASH_MODEL_ROOT:-/home/share/models}}"
BASE_OUTPUT_DIR="${HS_BASE_OUTPUT_DIR:-${ASHCACHE_ROOT}/runs/accuracy}"
NVME_ROOT="${HS_NVME_ROOT:-${ASHCACHE_ROOT}/runs/nvme}"
CONDA_ENV="${HS_CONDA_ENV:-deepspeed_v1}"
LOCAL_RANK="${HS_LOCAL_RANK:-0}"
MASTER_PORT_BASE="${HS_MASTER_PORT_BASE:-29614}"
PYTHONPATH_VALUE="${ASHCACHE_ROOT}/third-party/DeepSpeed:${ASHCACHE_ROOT}/third-party/transformers/src:${ASHCACHE_ROOT}/third-party/lm-evaluation-harness${PYTHONPATH:+:${PYTHONPATH}}"

MODELS_STR="${HS_MODELS:-Llama-2-70b-hf}"
TASKS="${HS_TASKS:-gsm8k}"
LIMIT="${HS_LIMIT:-100}"
WEIGHT_GROUP_SIZE="${HS_WEIGHT_GROUP_SIZE:-64}"
OUTPUT_SUBDIR="${HS_OUTPUT_SUBDIR:-ds_int4_group_sweep}"
DECODE_PREFETCH_OVERLAP="${HS_DECODE_PREFETCH_OVERLAP:-False}"
ASYNC_HIDDEN_OFFLOAD="${HS_ASYNC_HIDDEN_OFFLOAD:-False}"
ASYNC_COMPRESSION="${HS_ASYNC_COMPRESSION:-False}"

if [[ "$#" -gt 0 && "$1" != "fp16" ]]; then
    echo "run_lm_eval_models.sh only provides the paper's fp16 hidden-state baseline." >&2
    exit 2
fi

read -r -a MODELS <<< "${MODELS_STR}"

model_needs_cpu_offload() {
    case "$1" in
        opt-30b|Llama-2-70b-hf) return 0 ;;
        *) return 1 ;;
    esac
}

run_index=0
for model_name in "${MODELS[@]}"; do
    output_dir="${BASE_OUTPUT_DIR}/${model_name}/${OUTPUT_SUBDIR}"
    nvme_dir="${NVME_ROOT}/${model_name}/ds_nvme_offload"
    mkdir -p "${output_dir}" "${nvme_dir}"

    profile_out="${output_dir}/hs_codec_fp16_accuracy_limit${LIMIT}.json"
    output_path="${output_dir}/hs_codec_fp16_accuracy_limit${LIMIT}_outputs"
    log_file="${output_dir}/${model_name}_fp16_$(date +%Y%m%d_%H%M%S).log"
    master_port=$((MASTER_PORT_BASE + run_index))
    run_index=$((run_index + 1))

    model_args="pretrained=${MODEL_ROOT}/${model_name},hs_offload=True,hs_device=cpu,hs_codec_name=fp16,dtype=float16,ds_batch_size=1,quant_bits=4,quant_group_size=${WEIGHT_GROUP_SIZE},hs_decode_hidden_prefetch_overlap=${DECODE_PREFETCH_OVERLAP},hs_async_hidden_offload=${ASYNC_HIDDEN_OFFLOAD},hs_async_compression=${ASYNC_COMPRESSION}"
    if model_needs_cpu_offload "${model_name}"; then
        model_args+=",cpu_offload=True,pin_memory=1"
    fi

    {
        echo "Model: ${model_name}"
        echo "Tasks: ${TASKS}"
        echo "Model args: ${model_args}"
        env HS_PROFILE=1 "HS_PROFILE_OUTPUT=${profile_out}" \
            PYTHONPATH="${PYTHONPATH_VALUE}" \
            /usr/bin/time -p conda run -n "${CONDA_ENV}" deepspeed \
            --master_port "${master_port}" --include localhost:"${LOCAL_RANK}" \
            --no_local_rank --module lm_eval --model hs-offload-hf \
            --model_args "${model_args}" --tasks "${TASKS}" --device cuda:0 \
            --batch_size 1 --limit "${LIMIT}" --log_samples \
            --output_path "${output_path}"
    } 2>&1 | tee -a "${log_file}"
done

echo "All FP16 quality tasks completed."
