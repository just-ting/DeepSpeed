#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../hs_offload/scripts/_ashcache_paths.sh
source "${SCRIPT_DIR}/../../hs_offload/scripts/_ashcache_paths.sh"

# Pure-HuggingFace (no DeepSpeed) latency baseline sweep runner.
#
# Companion to run_qbclerp_batch_sweep.sh's qbclerp / ds_kv_offload_cpu_attn /
# kv_gpu_attn bench modes: this script drives run_hf_baseline_model.py, which
# runs plain transformers .generate() with no DeepSpeed engine at all, under
# a chosen weight-placement regime, with KV cache always forced into CPU RAM.
#
# Example (weight offload to CPU, KV cache in CPU, GPU-side attention):
#   HS_MODELS="Llama-2-7b-hf" \
#   HS_PROMPT_LENS="512" \
#   HS_GEN_LENS="128" \
#   HS_BATCH_SIZES="1 2 4 8" \
#   HS_WEIGHT_PLACEMENT="cpu_offload" \
#   HS_OUTPUT_SUBDIR="PAPER_HF_BASELINE_WEIGHT_IN_CPU/b" \
#   bash third-party/DeepSpeed/deepspeed/runtime/test/zero_inference/run_hf_baseline_batch_sweep.sh

SCRIPT="${SCRIPT:-third-party/DeepSpeed/deepspeed/runtime/test/zero_inference/run_hf_baseline_model.py}"
HS_USE_CONDA="${HS_USE_CONDA:-1}"
HS_CONDA_ENV="${HS_CONDA_ENV:-deepspeed_v1}"
HS_LOCAL_RANK="${HS_LOCAL_RANK:-1}"
PYTHONPATH_VALUE="${PYTHONPATH_VALUE:-${ASH_PYTHONPATH}}"

HS_MODELS="${HS_MODELS:-Llama-2-7b-hf opt-6.7b}"
HS_PROMPT_LENS="${HS_PROMPT_LENS:-512}"
HS_GEN_LENS="${HS_GEN_LENS:-128}"
HS_BATCH_SIZES="${HS_BATCH_SIZES:-1}"
HS_LOOPS="${HS_LOOPS:-3}"

HS_WEIGHT_PLACEMENT="${HS_WEIGHT_PLACEMENT:?HS_WEIGHT_PLACEMENT must be set to gpu or cpu_offload}"
HS_KV_OFFLOAD_ATTN_DEVICE="${HS_KV_OFFLOAD_ATTN_DEVICE:-cuda}"
HS_PIN_KV_CACHE="${HS_PIN_KV_CACHE:-1}"
HS_GPU_RESERVE_GB="${HS_GPU_RESERVE_GB:-0}"
# Matches HS_WEIGHT_QUANT_BITS / HS_WEIGHT_GROUP_SIZE defaults in
# run_qbclerp_batch_sweep.sh so the HF baseline runs on the same 4-bit
# group-wise asymmetric quantization as qbclerp/ds_kv_offload_cpu_attn/kv_gpu_attn.
HS_WEIGHT_QUANT_BITS="${HS_WEIGHT_QUANT_BITS:-4}"
HS_WEIGHT_GROUP_SIZE="${HS_WEIGHT_GROUP_SIZE:-64}"
PROMPT_MODE="${PROMPT_MODE:-default}"

HS_BASE_OUTPUT_DIR="${HS_BASE_OUTPUT_DIR:-${ASH_RUN_ROOT}/latency}"
HS_OUTPUT_SUBDIR="${HS_OUTPUT_SUBDIR:-hf_baseline_latency_sweep}"
HS_DRY_RUN="${HS_DRY_RUN:-0}"
HS_CONTINUE_ON_ERROR="${HS_CONTINUE_ON_ERROR:-0}"

FAILED_CASES=()

is_uint() {
    [[ "${1}" =~ ^[0-9]+$ ]]
}

require_uint_ge() {
    local name="$1" value="$2" min_value="$3"
    if ! is_uint "${value}" || (( value < min_value )); then
        echo "Invalid ${name}=${value}; expected integer >= ${min_value}." >&2
        exit 2
    fi
}

require_bool() {
    local name="$1" value="$2"
    case "${value}" in
        0|1) ;;
        *)
            echo "Invalid ${name}=${value}; expected 0 or 1." >&2
            exit 2
            ;;
    esac
}

require_enum() {
    local name="$1" value="$2" valid_values="$3"
    for v in ${valid_values}; do
        if [[ "${value}" == "${v}" ]]; then
            return 0
        fi
    done
    echo "Invalid ${name}=${value}; expected one of: ${valid_values}." >&2
    exit 2
}

model_path_for() {
    case "$1" in
        Llama-2-7b-hf) echo "/home/share/models/Llama-2-7b-hf" ;;
        Llama-2-13b-hf) echo "/home/share/models/Llama-2-13b-hf" ;;
        Llama-2-70b-hf) echo "/home/share/models/Llama-2-70b-hf" ;;
        opt-6.7b) echo "/home/share/models/opt-6.7b" ;;
        opt-30b) echo "/home/share/models/opt-30b" ;;
        *) echo "$1" ;;
    esac
}

model_tag_for() {
    local raw
    raw="$(basename "${1%/}")"
    printf "%s" "${raw//[^A-Za-z0-9._-]/_}"
}

shell_quote_cmd() {
    printf '%q ' "$@"
    printf '\n'
}

write_case_metadata() {
    local metadata_path="$1"
    META_MODEL="${META_MODEL}" \
    META_MODEL_PATH="${META_MODEL_PATH}" \
    META_CASE_NAME="${META_CASE_NAME}" \
    META_PROMPT_LEN="${META_PROMPT_LEN}" \
    META_GEN_LEN="${META_GEN_LEN}" \
    META_BATCH_SIZE="${META_BATCH_SIZE}" \
    META_LOOPS="${META_LOOPS}" \
    META_WEIGHT_PLACEMENT="${META_WEIGHT_PLACEMENT}" \
    META_KV_OFFLOAD_ATTN_DEVICE="${META_KV_OFFLOAD_ATTN_DEVICE}" \
    META_PIN_KV_CACHE="${META_PIN_KV_CACHE}" \
    META_GPU_RESERVE_GB="${META_GPU_RESERVE_GB}" \
    META_WEIGHT_QUANT_BITS="${META_WEIGHT_QUANT_BITS}" \
    META_WEIGHT_GROUP_SIZE="${META_WEIGHT_GROUP_SIZE}" \
    META_LOCAL_RANK="${HS_LOCAL_RANK}" \
    python3 - "${metadata_path}" <<'PY'
import json
import os
import sys
from pathlib import Path

def as_bool(name):
    return str(os.environ.get(name, "0")).lower() in ("1", "true", "yes", "on")

def as_int(name):
    value = os.environ.get(name, "")
    return None if value == "" else int(value)

def as_float(name):
    value = os.environ.get(name, "")
    return None if value == "" else float(value)

metadata = {
    "bench_mode": "hf_baseline",
    "model": os.environ["META_MODEL"],
    "model_path": os.environ["META_MODEL_PATH"],
    "case_name": os.environ["META_CASE_NAME"],
    "prompt_len": as_int("META_PROMPT_LEN"),
    "gen_len": as_int("META_GEN_LEN"),
    "batch_size": as_int("META_BATCH_SIZE"),
    "loops": as_int("META_LOOPS"),
    "weight_placement": os.environ["META_WEIGHT_PLACEMENT"],
    "kv_offload_attn_device": os.environ["META_KV_OFFLOAD_ATTN_DEVICE"],
    "pin_kv_cache": as_bool("META_PIN_KV_CACHE"),
    "gpu_reserve_gb": as_float("META_GPU_RESERVE_GB"),
    "weight_quant_bits": as_int("META_WEIGHT_QUANT_BITS"),
    "weight_group_size": as_int("META_WEIGHT_GROUP_SIZE"),
    "local_rank": as_int("META_LOCAL_RANK"),
}
Path(sys.argv[1]).write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
PY
}

run_hf_baseline_case() {
    local model="$1" model_path="$2" model_tag="$3" prompt_len="$4" gen_len="$5" batch_size="$6"

    local case_name="hf_baseline_w${HS_WEIGHT_PLACEMENT}_kvattn${HS_KV_OFFLOAD_ATTN_DEVICE}_pl${prompt_len}_gl${gen_len}_bs${batch_size}"
    local case_output_dir="${HS_BASE_OUTPUT_DIR}/${HS_OUTPUT_SUBDIR}/${model_tag}/${case_name}"
    local metadata_path="${case_output_dir}/case_metadata.json"
    local command_path="${case_output_dir}/run_command.txt"
    local executed_command_path="${case_output_dir}/executed_command.txt"
    local stdout_log="${case_output_dir}/stdout.log"
    local stderr_log="${case_output_dir}/stderr.log"

    local ARGS=(
        --model "${model_path}"
        --loops "${HS_LOOPS}"
        --prompt-mode "${PROMPT_MODE}"
        --batch-size "${batch_size}"
        --prompt-len "${prompt_len}"
        --gen-len "${gen_len}"
        --weight-placement "${HS_WEIGHT_PLACEMENT}"
        --kv-offload-attn-device "${HS_KV_OFFLOAD_ATTN_DEVICE}"
        --pin-kv-cache "${HS_PIN_KV_CACHE}"
        --gpu-reserve-gb "${HS_GPU_RESERVE_GB}"
        --quant-bits "${HS_WEIGHT_QUANT_BITS}"
        --quant-group-size "${HS_WEIGHT_GROUP_SIZE}"
        --artifacts-dir "${case_output_dir}"
        --task-name hf_baseline_latency_sweep
        --method-name hf_baseline
        --codec-name none
        --case-key "${case_name}"
    )

    local LAUNCHER=()
    if [[ "${HS_USE_CONDA}" == "1" ]]; then
        LAUNCHER+=(conda run -n "${HS_CONDA_ENV}")
    fi
    LAUNCHER+=(python3 "${SCRIPT}")

    local CMD=(env "CUDA_VISIBLE_DEVICES=${HS_LOCAL_RANK}" "PYTHONPATH=${PYTHONPATH_VALUE}" "${LAUNCHER[@]}" "${ARGS[@]}")

    echo "============================================================"
    echo "HF baseline latency sweep"
    echo "Model      : ${model}"
    echo "Case       : ${case_name}"
    echo "Prompt len : ${prompt_len}"
    echo "Gen len    : ${gen_len}"
    echo "Batch size : ${batch_size}"
    echo "Weight     : ${HS_WEIGHT_PLACEMENT} (quant_bits=${HS_WEIGHT_QUANT_BITS}, group_size=${HS_WEIGHT_GROUP_SIZE})"
    echo "KV attn dev: ${HS_KV_OFFLOAD_ATTN_DEVICE}"
    echo "Output     : ${case_output_dir}"
    echo "============================================================"

    if [[ "${HS_DRY_RUN}" == "1" ]]; then
        echo "[DRY RUN] case_name=${case_name}"
        echo "[DRY RUN] case_output_dir=${case_output_dir}"
        echo "[DRY RUN] command:"
        shell_quote_cmd "${CMD[@]}"
        echo
        return 0
    fi

    mkdir -p "${case_output_dir}"
    shell_quote_cmd "${ARGS[@]}" > "${command_path}"
    shell_quote_cmd "${CMD[@]}" > "${executed_command_path}"

    META_MODEL="${model}" META_MODEL_PATH="${model_path}" META_CASE_NAME="${case_name}" \
        META_PROMPT_LEN="${prompt_len}" META_GEN_LEN="${gen_len}" META_BATCH_SIZE="${batch_size}" \
        META_LOOPS="${HS_LOOPS}" META_WEIGHT_PLACEMENT="${HS_WEIGHT_PLACEMENT}" \
        META_KV_OFFLOAD_ATTN_DEVICE="${HS_KV_OFFLOAD_ATTN_DEVICE}" META_PIN_KV_CACHE="${HS_PIN_KV_CACHE}" \
        META_GPU_RESERVE_GB="${HS_GPU_RESERVE_GB}" META_WEIGHT_QUANT_BITS="${HS_WEIGHT_QUANT_BITS}" \
        META_WEIGHT_GROUP_SIZE="${HS_WEIGHT_GROUP_SIZE}" write_case_metadata "${metadata_path}"

    "${CMD[@]}" > "${stdout_log}" 2> "${stderr_log}"
}

run_or_record() {
    local case_name="$1"
    shift
    if [[ "${HS_CONTINUE_ON_ERROR}" == "1" ]]; then
        if ! "$@"; then
            FAILED_CASES+=("${case_name}")
            echo "[ERROR] failed: ${case_name}" >&2
        fi
    else
        "$@"
    fi
}

require_uint_ge HS_LOCAL_RANK "${HS_LOCAL_RANK}" 0
require_uint_ge HS_LOOPS "${HS_LOOPS}" 1
require_bool HS_PIN_KV_CACHE "${HS_PIN_KV_CACHE}"
require_bool HS_DRY_RUN "${HS_DRY_RUN}"
require_bool HS_CONTINUE_ON_ERROR "${HS_CONTINUE_ON_ERROR}"
require_enum HS_WEIGHT_PLACEMENT "${HS_WEIGHT_PLACEMENT}" "gpu cpu_offload"
require_enum HS_WEIGHT_QUANT_BITS "${HS_WEIGHT_QUANT_BITS}" "4 8 16"
require_uint_ge HS_WEIGHT_GROUP_SIZE "${HS_WEIGHT_GROUP_SIZE}" 1
require_enum HS_KV_OFFLOAD_ATTN_DEVICE "${HS_KV_OFFLOAD_ATTN_DEVICE}" "cpu cuda"
for value in ${HS_PROMPT_LENS}; do require_uint_ge HS_PROMPT_LENS "${value}" 1; done
for value in ${HS_GEN_LENS}; do require_uint_ge HS_GEN_LENS "${value}" 1; done
for value in ${HS_BATCH_SIZES}; do require_uint_ge HS_BATCH_SIZES "${value}" 1; done

for model in ${HS_MODELS}; do
    model_path="$(model_path_for "${model}")"
    model_tag="$(model_tag_for "${model}")"
    for prompt_len in ${HS_PROMPT_LENS}; do
        for gen_len in ${HS_GEN_LENS}; do
            for batch_size in ${HS_BATCH_SIZES}; do
                case_name="hf_baseline_w${HS_WEIGHT_PLACEMENT}_kvattn${HS_KV_OFFLOAD_ATTN_DEVICE}_pl${prompt_len}_gl${gen_len}_bs${batch_size}"
                run_or_record "${model_tag}/${case_name}" run_hf_baseline_case \
                    "${model}" "${model_path}" "${model_tag}" "${prompt_len}" "${gen_len}" "${batch_size}"
            done
        done
    done
done

if [[ "${HS_CONTINUE_ON_ERROR}" == "1" && "${#FAILED_CASES[@]}" -gt 0 ]]; then
    echo "[SUMMARY] ${#FAILED_CASES[@]} case(s) failed:" >&2
    for case_name in "${FAILED_CASES[@]}"; do
        echo "  - ${case_name}" >&2
    done
    exit 1
fi
