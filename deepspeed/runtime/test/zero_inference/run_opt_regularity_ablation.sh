#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-/home/share/models/opt-6.7b}"
LOOPS="${LOOPS:-3}"
PROMPT_SWEEP="${PROMPT_SWEEP:-512}"
GEN_SWEEP="${GEN_SWEEP:-64}"
BATCHES="${BATCHES:-1 2 4 8 16 32}"

SCRIPT="${SCRIPT:-third-party/DeepSpeed/deepspeed/runtime/test/zero_inference/run_hs_offload_model.py}"
SUMMARY_PARSER="${SUMMARY_PARSER:-third-party/DeepSpeed/deepspeed/runtime/test/zero_inference/summarize_opt_regularity_ablation.py}"
VALIDATOR="${VALIDATOR:-third-party/DeepSpeed/deepspeed/runtime/test/zero_inference/validate_hs_profile.py}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
DEEPSPEED_BIN="${DEEPSPEED_BIN:-deepspeed}"
PYTHONPATH_BASE="${PYTHONPATH_BASE:-/home/jt/hs-offload-inference/third-party/DeepSpeed:/home/jt/hs-offload-inference/third-party/transformers/src:/home/jt/hs-offload-inference/research/hs_offload/cpp_extensions/ggml_q4_cpu:/home/jt/hs-offload-inference/research/hs_offload/cpp_extensions/q4_cpu}"

BASE_ART="${BASE_ART:-/home/jt/hs-offload-inference/third-party/DeepSpeed/deepspeed/runtime/test/zero_inference/artifact/opt-6.7b/block_vs_sparse_ablation}"
BASE_OFFLOAD="${BASE_OFFLOAD:-${BASE_ART}/offload}"
SUMMARY_DIR="${BASE_ART}/summary"

VALIDATE_HS_PROFILE="${VALIDATE_HS_PROFILE:-0}"
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-0}"
MASTER_PORT_BASE="${MASTER_PORT_BASE:-29600}"

BLOCK_CASE="block_regular"
BLOCK_FOLDER="block_regular"
BLOCK_CODEC="block_asym_int2_inner64_dense_outlier_int4_inner64_token_top1_fp16_rescue"
BLOCK_OUTLIER_K=10

CHANNEL_CASE="channel_irregular_sparse"
CHANNEL_FOLDER="channel_irregular"
CHANNEL_CODEC="grouped_asym_int2_outlier"
CHANNEL_OUTLIER_K=8

mkdir -p "${BASE_ART}" "${BASE_OFFLOAD}" "${SUMMARY_DIR}"

FAILURES=()
RUN_INDEX=0

best_head_group_for_batch() {
    local batch="$1"
    if [[ -n "${HS_BLOCK_W4A2_VALUE_WEIGHTED_HEAD_GROUP:-}" ]]; then
        printf "%s" "${HS_BLOCK_W4A2_VALUE_WEIGHTED_HEAD_GROUP}"
    elif (( batch >= 4 )); then
        printf "1"
    else
        printf "4"
    fi
}

make_common_args() {
    COMMON_ARGS=(
        --model "${MODEL}"
        --loops "${LOOPS}"
        --cpu-offload
        --pin-memory 1
        --quant_bits 4
        --quant_group_size 64
        --hs-offload
        --hs-store-device cuda
        --hs-compressed-staging
        --resident-kv
        --resident-kv-pattern '\.self_attn\.(k_proj|v_proj)\.weight$'
        --cpu-q
        --cpu-q-compute-dtype fp16
        --cpu-q-kernel ggml_q4_0
        --cpu-q-pattern '\.self_attn\.q_proj\.weight$'
        --cpu-q-strict-int4
        --cpu-q-async
        --cpu-q-async-slots 2
        --prompt-mode default
    )
}

make_block_env() {
    local batch="$1"
    local head_group
    head_group="$(best_head_group_for_batch "${batch}")"
    BLOCK_ENV=(
        "HS_PROFILE=1"
        "HS_COMPRESSED_ONLY_RESTORE=1"
        "HS_BLOCK_W4A2_SCORE_BREAKDOWN=${HS_BLOCK_W4A2_SCORE_BREAKDOWN:-1}"
        "HS_BLOCK_W4A2_VALUE_BREAKDOWN=${HS_BLOCK_W4A2_VALUE_BREAKDOWN:-1}"
        "HS_BLOCK_W4A2_COLD_SCORE_BACKEND=${HS_BLOCK_W4A2_COLD_SCORE_BACKEND:-coeff-int2-native-tile}"
        "HS_BLOCK_W4A2_HOT_SCORE_BACKEND=${HS_BLOCK_W4A2_HOT_SCORE_BACKEND:-native-tile}"
        "HS_BLOCK_W4A2_COLD_SCORE_COMPARE=0"
        "HS_BLOCK_W4A2_HOT_SCORE_COMPARE=0"
        "HS_BLOCK_W4A2_VALUE_WEIGHTED_BACKEND=${HS_BLOCK_W4A2_VALUE_WEIGHTED_BACKEND:-block-optimized}"
        "HS_BLOCK_W4A2_VALUE_WV_BACKEND=${HS_BLOCK_W4A2_VALUE_WV_BACKEND:-parallel}"
        "HS_BLOCK_W4A2_VALUE_WEIGHTED_HEAD_GROUP=${head_group}"
        "HS_BLOCK_W4A2_FORMULA_ARENA_STRICT=${HS_BLOCK_W4A2_FORMULA_ARENA_STRICT:-1}"
        "HS_BLOCK_W4A2_RESCUE_APPROX=${HS_BLOCK_W4A2_RESCUE_APPROX:-1}"
        "HS_BLOCK_W4A2_METADATA_CACHE=${HS_BLOCK_W4A2_METADATA_CACHE:-1}"
        "HS_BLOCK_W4A2_COLD_NOSYNC=${HS_BLOCK_W4A2_COLD_NOSYNC:-1}"
        "HS_BLOCK_W4A2_HOT_BACKEND=${HS_BLOCK_W4A2_HOT_BACKEND:-atomic}"
        "HS_BLOCK_W4A2_HOT_NO_ATOMIC=${HS_BLOCK_W4A2_HOT_NO_ATOMIC:-0}"
        "HS_BLOCK_W4A2_ROPE_ATTN=0"
        "HS_BLOCK_W4A2_ROPE_TRANSIENT=0"
        "HS_BLOCK_W4A2_ROPE_VALIDATE=0"
        "HS_BLOCK_W4A2_COMPARE=0"
        "HS_BLOCK_W4A2_STRICT=0"
        "HS_BLOCK_W4A2_VERBOSE=${HS_BLOCK_W4A2_VERBOSE:-0}"
        "PYTHONPATH=${PYTHONPATH_BASE}"
    )
}

make_channel_env() {
    CHANNEL_ENV=(
        "HS_PROFILE=1"
        "HS_COMPRESSED_ONLY_RESTORE=1"
        "HS_GROUPED_ASYM_INT2_CUDA_DECODE=${HS_GROUPED_ASYM_INT2_CUDA_DECODE:-1}"
        "HS_GROUPED_ASYM_INT2_CUDA_STRICT=${HS_GROUPED_ASYM_INT2_CUDA_STRICT:-1}"
        "HS_GROUPED_ASYM_INT2_SCORE_BACKEND=${HS_GROUPED_ASYM_INT2_SCORE_BACKEND:-coeff-int2}"
        "HS_GROUPED_ASYM_INT2_COEFF_BACKEND=${HS_GROUPED_ASYM_INT2_COEFF_BACKEND:-body-split}"
        "HS_GROUPED_ASYM_INT2_SCORE_BREAKDOWN=${HS_GROUPED_ASYM_INT2_SCORE_BREAKDOWN:-1}"
        "HS_BLOCK_W4A2_COMPARE=0"
        "HS_BLOCK_W4A2_STRICT=0"
        "PYTHONPATH=${PYTHONPATH_BASE}"
    )
}

record_failure() {
    local case_name="$1"
    local artifact_dir="$2"
    local message="$3"
    FAILURES+=("${case_name}|${artifact_dir}|${message}")
    echo "[FAIL] ${case_name}" >&2
    echo "reason: ${message}" >&2
    if [[ "${CONTINUE_ON_ERROR}" != "1" ]]; then
        return 1
    fi
    return 0
}

run_case() {
    local case_label="$1"
    local case_folder="$2"
    local case_name="$3"
    local codec="$4"
    local outlier_k="$5"
    local batch="$6"
    local prompt="$7"
    local gen="$8"
    local env_array_name="$9"

    local artifact_dir="${BASE_ART}/${case_folder}/${case_name}"
    local offload_dir="${BASE_OFFLOAD}/${case_folder}/${case_name}"
    local log_path="${artifact_dir}/run.log"
    local validate_log_path="${artifact_dir}/validate_hs_profile.log"
    local port=$((MASTER_PORT_BASE + RUN_INDEX))

    local -n env_ref="${env_array_name}"
    local case_args=(
        "${COMMON_ARGS[@]}"
        --hs-codec-name "${codec}"
        --hs-outlier-k "${outlier_k}"
        --hs-decode-path fused-kernel
        --batch-size "${batch}"
        --prompt-len "${prompt}"
        --gen-len "${gen}"
        --artifacts-dir "${artifact_dir}"
        --offload-dir "${offload_dir}"
        --case-key "${case_name}"
    )

    mkdir -p "${artifact_dir}" "${offload_dir}"

    echo "======================================================================"
    echo "[RUN] ${case_name}"
    echo "artifact path: ${artifact_dir}"
    echo "offload path:  ${offload_dir}"
    echo "codec:         ${codec}"
    echo "outlier_k:     ${outlier_k}"
    echo "batch/prompt/gen/loops: ${batch}/${prompt}/${gen}/${LOOPS}"
    echo "master_port:   ${port}"
    echo "======================================================================"

    local status=0
    set +e
    env "${env_ref[@]}" "${DEEPSPEED_BIN}" --num_gpus 1 --master_port "${port}" --no_local_rank \
        "${SCRIPT}" "${case_args[@]}" 2>&1 | tee "${log_path}"
    status=${PIPESTATUS[0]}
    set -e

    if (( status != 0 )); then
        record_failure "${case_name}" "${artifact_dir}" "deepspeed exited with status ${status}" || return 1
        return 0
    fi

    if [[ "${VALIDATE_HS_PROFILE}" == "1" ]]; then
        set +e
        "${PYTHON_BIN}" "${VALIDATOR}" "${artifact_dir}" 2>&1 | tee "${validate_log_path}"
        status=${PIPESTATUS[0]}
        set -e
        if (( status != 0 )); then
            record_failure "${case_name}" "${artifact_dir}" "validate_hs_profile.py exited with status ${status}" || return 1
            return 0
        fi
    fi

    echo "[DONE] ${case_name}"
}

write_failure_summary() {
    local failure_path="${SUMMARY_DIR}/failed_runs.txt"
    if (( ${#FAILURES[@]} == 0 )); then
        rm -f "${failure_path}"
        return 0
    fi

    {
        echo "# Failed runs"
        for entry in "${FAILURES[@]}"; do
            IFS="|" read -r case_name artifact_dir message <<< "${entry}"
            echo "case=${case_name}"
            echo "artifact_dir=${artifact_dir}"
            echo "message=${message}"
            echo
        done
    } > "${failure_path}"
    echo "[SUMMARY] failures=${failure_path}"
}

make_common_args
make_channel_env

for prompt in ${PROMPT_SWEEP}; do
    for gen in ${GEN_SWEEP}; do
        for batch in ${BATCHES}; do
            make_block_env "${batch}"
            block_case_name="case_block_regular_b${batch}_p${prompt}_g${gen}"
            run_case "${BLOCK_CASE}" "${BLOCK_FOLDER}" "${block_case_name}" "${BLOCK_CODEC}" "${BLOCK_OUTLIER_K}" "${batch}" "${prompt}" "${gen}" BLOCK_ENV
            RUN_INDEX=$((RUN_INDEX + 1))

            channel_case_name="case_channel_sparse_b${batch}_p${prompt}_g${gen}"
            run_case "${CHANNEL_CASE}" "${CHANNEL_FOLDER}" "${channel_case_name}" "${CHANNEL_CODEC}" "${CHANNEL_OUTLIER_K}" "${batch}" "${prompt}" "${gen}" CHANNEL_ENV
            RUN_INDEX=$((RUN_INDEX + 1))
        done
    done
done

"${PYTHON_BIN}" "${SUMMARY_PARSER}" --base-art "${BASE_ART}" --summary-dir "${SUMMARY_DIR}"
write_failure_summary

echo "======================================================================"
echo "Artifacts root: ${BASE_ART}"
echo "Summary dir:    ${SUMMARY_DIR}"
echo "======================================================================"

if (( ${#FAILURES[@]} > 0 )); then
    exit 1
fi
