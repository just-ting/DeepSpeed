#!/usr/bin/env bash
set -euo pipefail

BASE_ART="/home/jt/hs-offload-inference/third-party/DeepSpeed/deepspeed/runtime/test/zero_inference/artifact/opt-6.7b/breakdown"
BASE_OFFLOAD="${BASE_ART}/offload"
MODEL="/home/share/models/opt-6.7b"
SCRIPT="third-party/DeepSpeed/deepspeed/runtime/test/zero_inference/run_hs_offload_model.py"

PYTHONPATH_BASE="/home/jt/hs-offload-inference/third-party/DeepSpeed:/home/jt/hs-offload-inference/third-party/transformers/src:/home/jt/hs-offload-inference/research/hs_offload/cpp_extensions/ggml_q4_cpu:/home/jt/hs-offload-inference/research/hs_offload/cpp_extensions/q4_cpu"

mkdir -p "${BASE_ART}" "${BASE_OFFLOAD}"

COMMON_BLOCK_ENV=(
    "HS_PROFILE=1"
    "HS_COMPRESSED_ONLY_RESTORE=1"
    "HS_BLOCK_RESCUE_W4A2_SCORE_BREAKDOWN=1"
    "HS_BLOCK_RESCUE_W4A2_VALUE_BREAKDOWN=1"
    "HS_BLOCK_RESCUE_W4A2_COLD_SCORE_BACKEND=coeff-int2"
    "HS_BLOCK_RESCUE_W4A2_VALUE_WV_BACKEND=parallel"
    "HS_BLOCK_RESCUE_W4A2_VALUE_WEIGHTED_BACKEND=${HS_BLOCK_RESCUE_W4A2_VALUE_WEIGHTED_BACKEND:-reference}"
    "HS_BLOCK_RESCUE_W4A2_VALUE_WEIGHTED_HEAD_GROUP=${HS_BLOCK_RESCUE_W4A2_VALUE_WEIGHTED_HEAD_GROUP:-4}"
    "HS_BLOCK_RESCUE_W4A2_NATIVE_STAGING=${HS_BLOCK_RESCUE_W4A2_NATIVE_STAGING:-1}"
    "HS_BLOCK_RESCUE_W4A2_RESCUE_APPROX=${HS_BLOCK_RESCUE_W4A2_RESCUE_APPROX:-1}"
    "HS_BLOCK_RESCUE_W4A2_METADATA_CACHE=1"
    "HS_BLOCK_RESCUE_W4A2_COMPARE=0"
    "HS_BLOCK_RESCUE_W4A2_STRICT=0"
    "HS_BLOCK_RESCUE_W4A2_VERBOSE=0"
    "PYTHONPATH=${PYTHONPATH_BASE}"
)

COMMON_BLOCK_REBUILD_ENV=(
    "HS_PROFILE=1"
    "HS_BLOCK_RESCUE_W4A2_SCORE_BREAKDOWN=0"
    "HS_BLOCK_RESCUE_W4A2_VALUE_BREAKDOWN=0"
    "HS_BLOCK_RESCUE_W4A2_COLD_SCORE_BACKEND=coeff-int2"
    "HS_BLOCK_RESCUE_W4A2_VALUE_WV_BACKEND=parallel"
    "HS_BLOCK_RESCUE_W4A2_VALUE_WEIGHTED_BACKEND=${HS_BLOCK_RESCUE_W4A2_VALUE_WEIGHTED_BACKEND:-reference}"
    "HS_BLOCK_RESCUE_W4A2_VALUE_WEIGHTED_HEAD_GROUP=${HS_BLOCK_RESCUE_W4A2_VALUE_WEIGHTED_HEAD_GROUP:-4}"
    "HS_BLOCK_RESCUE_W4A2_NATIVE_STAGING=${HS_BLOCK_RESCUE_W4A2_NATIVE_STAGING:-1}"
    "HS_BLOCK_RESCUE_W4A2_RESCUE_APPROX=${HS_BLOCK_RESCUE_W4A2_RESCUE_APPROX:-1}"
    "HS_BLOCK_RESCUE_W4A2_METADATA_CACHE=1"
    "HS_BLOCK_RESCUE_W4A2_COMPARE=0"
    "HS_BLOCK_RESCUE_W4A2_STRICT=0"
    "HS_BLOCK_RESCUE_W4A2_VERBOSE=0"
    "PYTHONPATH=${PYTHONPATH_BASE}"
)

COMMON_BLOCK_ARGS=(
    --model "${MODEL}"
    --loops 1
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
    --loops 1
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

COMMON_KV_ENV=(
    "HS_PROFILE=1"
    "PYTHONPATH=${PYTHONPATH_BASE}"
)

COMMON_KV_ARGS=(
    --model "${MODEL}"
    --loops 1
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

    mkdir -p "${art}" "${off}"

    echo "======================================================================"
    echo "[RUN] ${name}"
    echo "artifacts: ${art}"
    echo "offload:   ${off}"
    echo "log:       ${log}"
    echo "======================================================================"

    (
        set -x
        env "${env_ref[@]}"         deepspeed --num_gpus 1 --master_port "${port}" --no_local_rank             "${SCRIPT}"             "${args_ref[@]}"             --artifacts-dir "${art}"             --offload-dir "${off}"
    ) 2>&1 | tee "${log}"
}

PROMPT_LEN=512
GEN_LEN=64
for B in 1 2 4 8 16 32; do
    NAME="case1_block_gpuhs_outlier10_b${B}_p${PROMPT_LEN}_g${GEN_LEN}"
    PORT=$((29700 + B))
    CASE_ARGS=("${COMMON_BLOCK_ARGS[@]}" --batch-size "${B}" --prompt-len "${PROMPT_LEN}" --gen-len "${GEN_LEN}")
    run_cmd "${NAME}" "${PORT}" COMMON_BLOCK_ENV CASE_ARGS
done

B=4
PROMPT_LEN=512
for GEN_LEN in 64 256 512; do
    NAME="case2_block_gpuhs_outlier10_b${B}_p${PROMPT_LEN}_g${GEN_LEN}"
    PORT=$((29800 + GEN_LEN))
    CASE_ARGS=("${COMMON_BLOCK_ARGS[@]}" --batch-size "${B}" --prompt-len "${PROMPT_LEN}" --gen-len "${GEN_LEN}")
    run_cmd "${NAME}" "${PORT}" COMMON_BLOCK_ENV CASE_ARGS
done

PROMPT_LEN=512
GEN_LEN=64
for B in 1 2 4 8 16 32; do
    NAME="case2r_block_gpuhs_rebuild_outlier10_b${B}_p${PROMPT_LEN}_g${GEN_LEN}"
    PORT=$((30100 + B))
    CASE_ARGS=("${COMMON_BLOCK_REBUILD_ARGS[@]}" --batch-size "${B}" --prompt-len "${PROMPT_LEN}" --gen-len "${GEN_LEN}")
    run_cmd "${NAME}" "${PORT}" COMMON_BLOCK_REBUILD_ENV CASE_ARGS
done

B=4
PROMPT_LEN=512
for GEN_LEN in 64 256 512; do
    NAME="case2s_block_gpuhs_rebuild_outlier10_b${B}_p${PROMPT_LEN}_g${GEN_LEN}"
    PORT=$((30200 + GEN_LEN))
    CASE_ARGS=("${COMMON_BLOCK_REBUILD_ARGS[@]}" --batch-size "${B}" --prompt-len "${PROMPT_LEN}" --gen-len "${GEN_LEN}")
    run_cmd "${NAME}" "${PORT}" COMMON_BLOCK_REBUILD_ENV CASE_ARGS
done

PROMPT_LEN=512
GEN_LEN=64
for B in 1 2 4 8 16 32; do
    NAME="case3a_baseline_kvoffload_gpuattn_b${B}_p${PROMPT_LEN}_g${GEN_LEN}"
    PORT=$((29900 + B))
    CASE_ARGS=("${COMMON_KV_ARGS[@]}" --batch-size "${B}" --prompt-len "${PROMPT_LEN}" --gen-len "${GEN_LEN}")
    run_cmd "${NAME}" "${PORT}" COMMON_KV_ENV CASE_ARGS
done

B=4
PROMPT_LEN=512
for GEN_LEN in 64 256 512; do
    NAME="case3b_baseline_kvoffload_gpuattn_b${B}_p${PROMPT_LEN}_g${GEN_LEN}"
    PORT=$((30000 + GEN_LEN))
    CASE_ARGS=("${COMMON_KV_ARGS[@]}" --batch-size "${B}" --prompt-len "${PROMPT_LEN}" --gen-len "${GEN_LEN}")
    run_cmd "${NAME}" "${PORT}" COMMON_KV_ENV CASE_ARGS
done

echo "======================================================================"
echo "All runs completed."
echo "Results saved under:"
echo "${BASE_ART}"
echo "======================================================================"
