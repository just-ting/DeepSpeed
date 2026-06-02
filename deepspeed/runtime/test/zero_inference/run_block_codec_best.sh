#!/usr/bin/env bash
set -euo pipefail

# Best-known BlockW4A2 comparison script.
# Defaults are intentionally overrideable from the shell.
# Example override:
#   LOOPS=1 BATCHES="1 4" GEN_SWEEP="64" ./run_block_codec_best.sh

BASE_ART="${BASE_ART:-/home/jt/hs-offload-inference/third-party/DeepSpeed/deepspeed/runtime/test/zero_inference/artifact/opt-6.7b/block_codec_arena_smoke}"
BASE_OFFLOAD="${BASE_OFFLOAD:-${BASE_ART}/offload}"
MODEL="${MODEL:-/home/share/models/opt-6.7b}"
SCRIPT="${SCRIPT:-third-party/DeepSpeed/deepspeed/runtime/test/zero_inference/run_hs_offload_model.py}"

PYTHONPATH_BASE="${PYTHONPATH_BASE:-/home/jt/hs-offload-inference/third-party/DeepSpeed:/home/jt/hs-offload-inference/third-party/transformers/src:/home/jt/hs-offload-inference/research/hs_offload/cpp_extensions/ggml_q4_cpu:/home/jt/hs-offload-inference/research/hs_offload/cpp_extensions/q4_cpu}"

# Formal comparison defaults: no score/value breakdown unless explicitly requested.
LOOPS="${LOOPS:-3}"
PROFILE="${HS_PROFILE:-1}"
SCORE_BREAKDOWN="${HS_BLOCK_W4A2_SCORE_BREAKDOWN:-0}"
VALUE_BREAKDOWN="${HS_BLOCK_W4A2_VALUE_BREAKDOWN:-0}"

# CPU-Q async best-known stable default.
CPU_Q_ASYNC="${CPU_Q_ASYNC:-1}"
CPU_Q_ASYNC_SLOTS="${CPU_Q_ASYNC_SLOTS:-2}"
export HS_CPU_Q_ASYNC_WORKERS="${HS_CPU_Q_ASYNC_WORKERS:-1}"

mkdir -p "${BASE_ART}" "${BASE_OFFLOAD}"

best_head_group_for_batch() {
    local batch="$1"
    if [[ -n "${HS_BLOCK_W4A2_VALUE_WEIGHTED_HEAD_GROUP:-}" ]]; then
        echo "${HS_BLOCK_W4A2_VALUE_WEIGHTED_HEAD_GROUP}"
    elif (( batch >= 4 )); then
        echo "1"
    else
        echo "4"
    fi
}

best_native_staging_prefetch() {
    if [[ -n "${HS_BLOCK_W4A2_NATIVE_STAGING_PREFETCH:-}" ]]; then
        echo "${HS_BLOCK_W4A2_NATIVE_STAGING_PREFETCH}"
        return
    fi
    local cache_mode="${HS_BLOCK_W4A2_NATIVE_STAGING_CACHE_MODE:-full}"
    if [[ "${cache_mode}" == "window" ]]; then
        echo "1"
    else
        echo "0"
    fi
}

make_block_env() {
    local batch="$1"
    local head_group
    head_group="$(best_head_group_for_batch "${batch}")"

    COMMON_BLOCK_ENV=(
        "HS_PROFILE=${PROFILE}"
        "HS_COMPRESSED_ONLY_RESTORE=1"
        "HS_BLOCK_W4A2_SCORE_BREAKDOWN=${SCORE_BREAKDOWN}"
        "HS_BLOCK_W4A2_VALUE_BREAKDOWN=${VALUE_BREAKDOWN}"
        "HS_BLOCK_W4A2_COLD_SCORE_BACKEND=${HS_BLOCK_W4A2_COLD_SCORE_BACKEND:-coeff-int2-native-tile}"
        "HS_BLOCK_W4A2_HOT_SCORE_BACKEND=${HS_BLOCK_W4A2_HOT_SCORE_BACKEND:-native-tile}"
        "HS_BLOCK_W4A2_COLD_SCORE_COMPARE=0"
        "HS_BLOCK_W4A2_HOT_SCORE_COMPARE=0"
        "HS_BLOCK_W4A2_VALUE_WV_BACKEND=${HS_BLOCK_W4A2_VALUE_WV_BACKEND:-parallel}"
        "HS_BLOCK_W4A2_VALUE_WEIGHTED_BACKEND=${HS_BLOCK_W4A2_VALUE_WEIGHTED_BACKEND:-block-optimized}"
        "HS_BLOCK_W4A2_VALUE_WEIGHTED_HEAD_GROUP=${head_group}"
        "HS_BLOCK_W4A2_LEGACY_NATIVE_STAGING=${HS_BLOCK_W4A2_LEGACY_NATIVE_STAGING:-${HS_BLOCK_W4A2_NATIVE_STAGING:-0}}"
        "HS_BLOCK_W4A2_FORMULA_ARENA_STRICT=${HS_BLOCK_W4A2_FORMULA_ARENA_STRICT:-1}"
        "HS_BLOCK_W4A2_RESCUE_APPROX=${HS_BLOCK_W4A2_RESCUE_APPROX:-1}"
        "HS_BLOCK_W4A2_METADATA_CACHE=${HS_BLOCK_W4A2_METADATA_CACHE:-1}"
        "HS_BLOCK_W4A2_METADATA_CACHE_AUTO_ENTRIES=${HS_BLOCK_W4A2_METADATA_CACHE_AUTO_ENTRIES:-1}"
        "HS_BLOCK_W4A2_COLD_NOSYNC=${HS_BLOCK_W4A2_COLD_NOSYNC:-1}"
        "HS_BLOCK_W4A2_HOT_BACKEND=${HS_BLOCK_W4A2_HOT_BACKEND:-atomic}"
        "HS_BLOCK_W4A2_HOT_NO_ATOMIC=${HS_BLOCK_W4A2_HOT_NO_ATOMIC:-0}"
        "HS_BLOCK_W4A2_COMPARE=0"
        "HS_BLOCK_W4A2_STRICT=0"
        "HS_BLOCK_W4A2_VERBOSE=${HS_BLOCK_W4A2_VERBOSE:-0}"
        "PYTHONPATH=${PYTHONPATH_BASE}"
    )
}

make_block_rebuild_env() {
    local batch="$1"
    local head_group
    head_group="$(best_head_group_for_batch "${batch}")"

    COMMON_BLOCK_REBUILD_ENV=(
        "HS_PROFILE=${PROFILE}"
        "HS_BLOCK_W4A2_SCORE_BREAKDOWN=0"
        "HS_BLOCK_W4A2_VALUE_BREAKDOWN=0"
        "HS_BLOCK_W4A2_COLD_SCORE_BACKEND=${HS_BLOCK_W4A2_COLD_SCORE_BACKEND:-coeff-int2-native-tile}"
        "HS_BLOCK_W4A2_HOT_SCORE_BACKEND=${HS_BLOCK_W4A2_HOT_SCORE_BACKEND:-native-tile}"
        "HS_BLOCK_W4A2_COLD_SCORE_COMPARE=0"
        "HS_BLOCK_W4A2_HOT_SCORE_COMPARE=0"
        "HS_BLOCK_W4A2_VALUE_WV_BACKEND=${HS_BLOCK_W4A2_VALUE_WV_BACKEND:-parallel}"
        "HS_BLOCK_W4A2_VALUE_WEIGHTED_BACKEND=${HS_BLOCK_W4A2_VALUE_WEIGHTED_BACKEND:-block-optimized}"
        "HS_BLOCK_W4A2_VALUE_WEIGHTED_HEAD_GROUP=${head_group}"
        "HS_BLOCK_W4A2_LEGACY_NATIVE_STAGING=${HS_BLOCK_W4A2_LEGACY_NATIVE_STAGING:-${HS_BLOCK_W4A2_NATIVE_STAGING:-0}}"
        "HS_BLOCK_W4A2_FORMULA_ARENA_STRICT=${HS_BLOCK_W4A2_FORMULA_ARENA_STRICT:-1}"
        "HS_BLOCK_W4A2_RESCUE_APPROX=${HS_BLOCK_W4A2_RESCUE_APPROX:-1}"
        "HS_BLOCK_W4A2_METADATA_CACHE=${HS_BLOCK_W4A2_METADATA_CACHE:-1}"
        "HS_BLOCK_W4A2_METADATA_CACHE_AUTO_ENTRIES=${HS_BLOCK_W4A2_METADATA_CACHE_AUTO_ENTRIES:-1}"
        "HS_BLOCK_W4A2_COLD_NOSYNC=${HS_BLOCK_W4A2_COLD_NOSYNC:-1}"
        "HS_BLOCK_W4A2_HOT_BACKEND=${HS_BLOCK_W4A2_HOT_BACKEND:-atomic}"
        "HS_BLOCK_W4A2_HOT_NO_ATOMIC=${HS_BLOCK_W4A2_HOT_NO_ATOMIC:-0}"
        "HS_BLOCK_W4A2_COMPARE=0"
        "HS_BLOCK_W4A2_STRICT=0"
        "HS_BLOCK_W4A2_VERBOSE=${HS_BLOCK_W4A2_VERBOSE:-0}"
        "PYTHONPATH=${PYTHONPATH_BASE}"
    )
}

COMMON_BLOCK_ARGS=(
    --model "${MODEL}"
    --loops "${LOOPS}"
    --cpu-offload
    --pin-memory 1
    --quant_bits 4
    --quant_group_size 64
    --hs-offload
    --hs-codec-name block_asym_int2_inner64_dense_outlier_int4_inner64_token_top1_fp16_rescue
    --hs-outlier-k 10
    --hs-store-device cuda
    --hs-decode-path fused-kernel
    --resident-kv
    --resident-kv-pattern '\.self_attn\.(k_proj|v_proj)\.weight$'
    --cpu-q
    --cpu-q-compute-dtype fp16
    --cpu-q-kernel ggml_q4_0
    --cpu-q-pattern '\.self_attn\.q_proj\.weight$'
    --cpu-q-strict-int4
    --hs-compressed-staging
)

COMMON_BLOCK_REBUILD_ARGS=(
    --model "${MODEL}"
    --loops "${LOOPS}"
    --cpu-offload
    --pin-memory 1
    --quant_bits 4
    --quant_group_size 64
    --hs-offload
    --hs-codec-name block_asym_int2_inner64_dense_outlier_int4_inner64_token_top1_fp16_rescue
    --hs-outlier-k 10
    --hs-store-device cuda
    --hs-decode-path rebuild
    --resident-kv
    --resident-kv-pattern '\.self_attn\.(k_proj|v_proj)\.weight$'
    --cpu-q
    --cpu-q-compute-dtype fp16
    --cpu-q-kernel ggml_q4_0
    --cpu-q-pattern '\.self_attn\.q_proj\.weight$'
    --cpu-q-strict-int4
    --hs-compressed-staging
)

if [[ "${CPU_Q_ASYNC}" == "1" ]]; then
    COMMON_BLOCK_ARGS+=(--cpu-q-async --cpu-q-async-slots "${CPU_Q_ASYNC_SLOTS}")
    COMMON_BLOCK_REBUILD_ARGS+=(--cpu-q-async --cpu-q-async-slots "${CPU_Q_ASYNC_SLOTS}")
fi

COMMON_KV_ENV=(
    "HS_PROFILE=${PROFILE}"
    "PYTHONPATH=${PYTHONPATH_BASE}"
)

COMMON_KV_ARGS=(
    --model "${MODEL}"
    --loops "${LOOPS}"
    --cpu-offload
    --pin-memory 1
    --quant_bits 4
    --quant_group_size 64
    --kv-offload
    --kv-offload-attn-device cuda
)

run_cmd() {
    local name="$1"
    local port="$2"
    local env_array_name="$3"
    local args_array_name="$4"
    local art="${BASE_ART}/${name}"
    local off="${BASE_OFFLOAD}/${name}"
    local log="${art}/run.log"

    local -n env_ref="${env_array_name}"
    local -n args_ref="${args_array_name}"

    rm -rf "${art}" "${off}"
    mkdir -p "${art}" "${off}"

    echo "======================================================================"
    echo "[RUN] ${name}"
    echo "artifacts: ${art}"
    echo "offload:   ${off}"
    echo "log:       ${log}"
    echo "loops:     ${LOOPS}"
    echo "======================================================================"

    (
        set -x
        env "${env_ref[@]}" \
        deepspeed --num_gpus 1 --master_port "${port}" --no_local_rank \
            "${SCRIPT}" \
            "${args_ref[@]}" \
            --artifacts-dir "${art}" \
            --offload-dir "${off}"
    ) 2>&1 | tee "${log}"
}

# Case 1: best BlockW4A2 fused-kernel path across batch sizes / prompt lengths / generation lengths.
RUN_INDEX=0
for PROMPT_LEN in ${PROMPT_SWEEP:-512}; do
    for GEN_LEN in ${GEN_SWEEP:-64}; do
        for B in ${BATCHES:-1 2 4 8 16 32}; do
            HG="$(best_head_group_for_batch "${B}")"
            NAME="case1_block_best_hg${HG}_cpuqasync${CPU_Q_ASYNC}_b${B}_p${PROMPT_LEN}_g${GEN_LEN}"
            PORT=$((29700 + RUN_INDEX))
            RUN_INDEX=$((RUN_INDEX + 1))
            make_block_env "${B}"
            CASE_ARGS=("${COMMON_BLOCK_ARGS[@]}" --batch-size "${B}" --prompt-len "${PROMPT_LEN}" --gen-len "${GEN_LEN}")
            run_cmd "${NAME}" "${PORT}" COMMON_BLOCK_ENV CASE_ARGS
        done
    done
done

# # Case 2: best BlockW4A2 fused-kernel path across generation lengths.
# B=4
# PROMPT_LEN=512
# for GEN_LEN in ${GEN_SWEEP:-64 256 512}; do
#     HG="$(best_head_group_for_batch "${B}")"
#     NAME="case2_block_best_hg${HG}_cpuqasync${CPU_Q_ASYNC}_b${B}_p${PROMPT_LEN}_g${GEN_LEN}"
#     PORT=$((29800 + GEN_LEN))
#     make_block_env "${B}"
#     CASE_ARGS=("${COMMON_BLOCK_ARGS[@]}" --batch-size "${B}" --prompt-len "${PROMPT_LEN}" --gen-len "${GEN_LEN}")
#     run_cmd "${NAME}" "${PORT}" COMMON_BLOCK_ENV CASE_ARGS
#  done

# # Case 2r: hidden-state block codec rebuild path. This is a codec/recompute baseline,
# # not the compressed-domain fused path. It intentionally does not set HS_COMPRESSED_ONLY_RESTORE=1.
# PROMPT_LEN=512
# GEN_LEN=64
# for B in ${BATCHES:-1 2 4 8 16 32}; do
#     HG="$(best_head_group_for_batch "${B}")"
#     NAME="case2r_block_rebuild_hg${HG}_cpuqasync${CPU_Q_ASYNC}_b${B}_p${PROMPT_LEN}_g${GEN_LEN}"
#     PORT=$((30100 + B))
#     make_block_rebuild_env "${B}"
#     CASE_ARGS=("${COMMON_BLOCK_REBUILD_ARGS[@]}" --batch-size "${B}" --prompt-len "${PROMPT_LEN}" --gen-len "${GEN_LEN}")
#     run_cmd "${NAME}" "${PORT}" COMMON_BLOCK_REBUILD_ENV CASE_ARGS
#  done

# # Case 2s: rebuild path across generation lengths.
# B=4
# PROMPT_LEN=512
# for GEN_LEN in ${GEN_SWEEP:-64 256 512}; do
#     HG="$(best_head_group_for_batch "${B}")"
#     NAME="case2s_block_rebuild_hg${HG}_cpuqasync${CPU_Q_ASYNC}_b${B}_p${PROMPT_LEN}_g${GEN_LEN}"
#     PORT=$((30200 + GEN_LEN))
#     make_block_rebuild_env "${B}"
#     CASE_ARGS=("${COMMON_BLOCK_REBUILD_ARGS[@]}" --batch-size "${B}" --prompt-len "${PROMPT_LEN}" --gen-len "${GEN_LEN}")
#     run_cmd "${NAME}" "${PORT}" COMMON_BLOCK_REBUILD_ENV CASE_ARGS
#  done

# # Case 3: existing KV-offload baseline.
# PROMPT_LEN=512
# GEN_LEN=64
# for B in ${BATCHES:-1 2 4 8 16 32}; do
#     NAME="case3a_baseline_kvoffload_gpuattn_b${B}_p${PROMPT_LEN}_g${GEN_LEN}"
#     PORT=$((29900 + B))
#     CASE_ARGS=("${COMMON_KV_ARGS[@]}" --batch-size "${B}" --prompt-len "${PROMPT_LEN}" --gen-len "${GEN_LEN}")
#     run_cmd "${NAME}" "${PORT}" COMMON_KV_ENV CASE_ARGS
#  done

# # Case 3b: KV-offload baseline across generation lengths.
# B=4
# PROMPT_LEN=512
# for GEN_LEN in ${GEN_SWEEP:-64 256 512}; do
#     NAME="case3b_baseline_kvoffload_gpuattn_b${B}_p${PROMPT_LEN}_g${GEN_LEN}"
#     PORT=$((30000 + GEN_LEN))
#     CASE_ARGS=("${COMMON_KV_ARGS[@]}" --batch-size "${B}" --prompt-len "${PROMPT_LEN}" --gen-len "${GEN_LEN}")
#     run_cmd "${NAME}" "${PORT}" COMMON_KV_ENV CASE_ARGS
#  done

echo "======================================================================"
echo "All runs completed."
echo "Results saved under:"
echo "${BASE_ART}"
echo "======================================================================"
