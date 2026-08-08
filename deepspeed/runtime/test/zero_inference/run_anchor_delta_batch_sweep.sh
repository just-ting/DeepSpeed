#!/usr/bin/env bash
set -euo pipefail

# Best-known BlockW4A2 comparison script.
# Defaults are intentionally overrideable from the shell.
# Example override:
#   LOOPS=1 BATCHES="1 4" GEN_SWEEP="64" ./run_block_codec_best.sh

MODE="${MODE:-formal}"
case "${MODE}" in
    llama-smoke|llama-formal|llama-ablation|anchor-delta-llama)
        MODEL="${MODEL:-/home/share/models/Llama-2-7b-hf}"
        ;;
    formal|opt-formal|anchor-delta-opt|anchor-delta-smoke|anchor-delta-batch)
        MODEL="${MODEL:-/home/share/models/opt-6.7b}"
        ;;
    *)
        echo "Unsupported MODE=${MODE}. Expected formal, opt-formal, llama-smoke, llama-formal, llama-ablation, anchor-delta-opt, anchor-delta-llama, anchor-delta-smoke, or anchor-delta-batch." >&2
        exit 2
        ;;
esac

SCRIPT="${SCRIPT:-third-party/DeepSpeed/deepspeed/runtime/test/zero_inference/run_hs_offload_model.py}"
VALIDATOR="${VALIDATOR:-third-party/DeepSpeed/deepspeed/runtime/test/zero_inference/validate_hs_profile.py}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
PYTHONPATH_BASE="${PYTHONPATH_BASE:-/home/jt/hs-offload-inference/third-party/DeepSpeed:/home/jt/hs-offload-inference/third-party/transformers/src:/home/jt/hs-offload-inference/research/hs_offload/cpp_extensions/ggml_q4_cpu:/home/jt/hs-offload-inference/research/hs_offload/cpp_extensions/q4_cpu}"

model_tag_from_path() {
    local raw
    raw="$(basename "${1%/}")"
    printf "%s" "${raw//[^A-Za-z0-9._-]/_}"
}

MODEL_TAG="${MODEL_TAG:-$(model_tag_from_path "${MODEL}")}"
case "${MODE}" in
    llama-formal)
        ART_SUFFIX="block_codec_llama_formal"
        ;;
    llama-ablation)
        ART_SUFFIX="block_codec_llama_ablation"
        ;;
    anchor-delta-opt)
        ART_SUFFIX="anchor_delta_opt_formal"
        ;;
    anchor-delta-llama)
        ART_SUFFIX="anchor_delta_llama_formal"
        ;;
    anchor-delta-smoke)
        ART_SUFFIX="anchor_delta_smoke"
        ;;
    anchor-delta-batch)
        ART_SUFFIX="anchor_delta_opt_batch"
        ;;
    *)
        ART_SUFFIX="block_codec_compare_test"
        ;;
esac
BASE_ART="${BASE_ART:-/home/jt/hs-offload-inference/third-party/DeepSpeed/deepspeed/runtime/test/zero_inference/artifact/${MODEL_TAG}/${ART_SUFFIX}}"
BASE_OFFLOAD="${BASE_OFFLOAD:-${BASE_ART}/offload}"
RUN_BASELINES="${RUN_BASELINES:-0}"

case "${MODE}" in
    llama-smoke)
        : "${LOOPS:=1}"
        : "${PROMPT_SWEEP:=16}"
        : "${GEN_SWEEP:=2}"
        : "${BATCHES:=1}"
        : "${HS_BLOCK_W4A2_COMPARE:=1}"
        : "${HS_BLOCK_W4A2_STRICT:=1}"
        : "${HS_COMPRESSED_ONLY_RESTORE:=0}"
        : "${HS_BLOCK_W4A2_ROPE_TRANSIENT:=0}"
        : "${HS_BLOCK_W4A2_ROPE_VALIDATE:=1}"
        : "${PROMPT_MODE:=long_default}"
        ;;
    anchor-delta-smoke)
        : "${LOOPS:=1}"
        : "${PROMPT_SWEEP:=64}"
        : "${GEN_SWEEP:=16}"
        : "${BATCHES:=1}"
        : "${HS_COMPRESSED_ONLY_RESTORE:=1}"
        : "${HS_ANCHOR_DELTA_FUSED_ATTN:=1}"
        : "${HS_ANCHOR_DELTA_SCORE_BACKEND:=cuda}"
        : "${HS_ANCHOR_DELTA_COMPARE:=1}"
        : "${HS_ANCHOR_DELTA_COMPARE_KERNEL:=1}"
        : "${HS_ANCHOR_DELTA_COMPARE_MODEL:=1}"
        : "${HS_ANCHOR_DELTA_VALUE_BACKEND:=cuda}"
        : "${HS_ANCHOR_DELTA_VALUE_COMPARE:=1}"
        : "${HS_ANCHOR_DELTA_VALUE_STRICT:=1}"
        : "${HS_ANCHOR_DELTA_USE_VALUE_V1:=0}"
        : "${HS_ANCHOR_DELTA_STRICT:=1}"
        : "${HS_ANCHOR_DELTA_ROPE_COMPARE:=0}"
        : "${PROMPT_MODE:=long_default}"
        ;;
    anchor-delta-batch)
        # Batch smoke/benchmark defaults for optimized anchor_delta_int4 OPT no-RoPE path.
        # Override BATCHES/PROMPT_SWEEP/GEN_SWEEP/LOOPS from the shell as needed.
        : "${LOOPS:=1}"
        : "${PROMPT_SWEEP:=64}"
        : "${GEN_SWEEP:=16}"
        : "${BATCHES:=1 2 4}"
        : "${HS_COMPRESSED_ONLY_RESTORE:=1}"
        : "${HS_ANCHOR_DELTA_FUSED_ATTN:=1}"
        : "${HS_ANCHOR_DELTA_SCORE_BACKEND:=cuda}"
        : "${HS_ANCHOR_DELTA_SCORE_HEAD_GROUP:=4}"
        : "${HS_ANCHOR_DELTA_COMPARE:=0}"
        : "${HS_ANCHOR_DELTA_COMPARE_KERNEL:=0}"
        : "${HS_ANCHOR_DELTA_COMPARE_MODEL:=0}"
        : "${HS_ANCHOR_DELTA_COMPARE_KV:=0}"
        : "${HS_ANCHOR_DELTA_VALUE_BACKEND:=cuda}"
        : "${HS_ANCHOR_DELTA_VALUE_HEAD_GROUP:=4}"
        : "${HS_ANCHOR_DELTA_VALUE_COMPARE:=0}"
        : "${HS_ANCHOR_DELTA_VALUE_STRICT:=0}"
        : "${HS_ANCHOR_DELTA_USE_VALUE_V1:=1}"
        : "${HS_ANCHOR_DELTA_STRICT:=0}"
        : "${HS_ANCHOR_DELTA_ROPE_COMPARE:=0}"
        : "${HS_AD_EXACT_PREFIX:=4}"
        : "${HS_AD_ANCHOR_INTERVAL:=4}"
        : "${HS_AD_TOKEN_BLOCK_SIZE:=64}"
        : "${HS_AD_DIM_BLOCK_SIZE:=64}"
        : "${CPU_Q_ASYNC:=1}"
        : "${CPU_Q_ASYNC_SLOTS:=2}"
        : "${HS_CPU_Q_ASYNC_WORKERS:=1}"
        : "${PROMPT_MODE:=long_default}"
        : "${VALIDATE_HS_PROFILE:=0}"
        ;;
    llama-formal|llama-ablation)
        : "${LOOPS:=3}"
        : "${PROMPT_SWEEP:=512}"
        : "${GEN_SWEEP:=64}"
        : "${BATCHES:=1 2 4 8 16 32}"
        : "${HS_BLOCK_W4A2_COMPARE:=0}"
        : "${HS_BLOCK_W4A2_STRICT:=0}"
        : "${HS_COMPRESSED_ONLY_RESTORE:=1}"
        : "${HS_BLOCK_W4A2_ROPE_TRANSIENT:=0}"
        : "${HS_BLOCK_W4A2_ROPE_VALIDATE:=0}"
        : "${CPU_Q_ASYNC:=1}"
        : "${CPU_Q_ASYNC_SLOTS:=2}"
        : "${HS_CPU_Q_ASYNC_WORKERS:=1}"
        ;;
    anchor-delta-opt|anchor-delta-llama)
        : "${LOOPS:=3}"
        : "${PROMPT_SWEEP:=512}"
        : "${GEN_SWEEP:=64}"
        : "${BATCHES:=1 2 4 8 16 32}"
        : "${HS_COMPRESSED_ONLY_RESTORE:=1}"
        : "${HS_ANCHOR_DELTA_FUSED_ATTN:=1}"
        : "${HS_ANCHOR_DELTA_COMPARE:=0}"
        : "${HS_ANCHOR_DELTA_COMPARE_KERNEL:=0}"
        : "${HS_ANCHOR_DELTA_COMPARE_MODEL:=0}"
        : "${HS_ANCHOR_DELTA_VALUE_BACKEND:=reference}"
        : "${HS_ANCHOR_DELTA_VALUE_COMPARE:=0}"
        : "${HS_ANCHOR_DELTA_VALUE_STRICT:=0}"
        : "${HS_ANCHOR_DELTA_USE_VALUE_V1:=0}"
        : "${HS_ANCHOR_DELTA_STRICT:=0}"
        : "${HS_ANCHOR_DELTA_ROPE_COMPARE:=0}"
        if [[ "${MODE}" == "anchor-delta-llama" ]]; then
            : "${HS_ANCHOR_DELTA_SCORE_BACKEND:=torch}"
        else
            : "${HS_ANCHOR_DELTA_SCORE_BACKEND:=cuda}"
        fi
        : "${CPU_Q_ASYNC:=1}"
        : "${CPU_Q_ASYNC_SLOTS:=2}"
        : "${HS_CPU_Q_ASYNC_WORKERS:=1}"
        ;;
    *)
        : "${LOOPS:=3}"
        : "${HS_BLOCK_W4A2_COMPARE:=0}"
        : "${HS_BLOCK_W4A2_STRICT:=0}"
        : "${HS_COMPRESSED_ONLY_RESTORE:=1}"
        ;;
esac

if [[ "${MODE}" == "llama-ablation" ]]; then
    RUN_BASELINES=1
fi

PROFILE="${HS_PROFILE:-1}"
SCORE_BREAKDOWN="${HS_BLOCK_W4A2_SCORE_BREAKDOWN:-0}"
VALUE_BREAKDOWN="${HS_BLOCK_W4A2_VALUE_BREAKDOWN:-0}"
HS_OUTLIER_K="${HS_OUTLIER_K:-10}"
PROMPT_MODE="${PROMPT_MODE:-default}"
CPU_Q="${CPU_Q:-1}"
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

make_block_env() {
    local batch="$1"
    local head_group
    head_group="$(best_head_group_for_batch "${batch}")"

    COMMON_BLOCK_ENV=(
        "HS_PROFILE=${PROFILE}"
        "HS_COMPRESSED_ONLY_RESTORE=${HS_COMPRESSED_ONLY_RESTORE}"
        "HS_BLOCK_W4A2_SCORE_BREAKDOWN=${SCORE_BREAKDOWN}"
        "HS_BLOCK_W4A2_VALUE_BREAKDOWN=${VALUE_BREAKDOWN}"
        # "HS_BLOCK_W4A2_COLD_SCORE_BACKEND=${HS_BLOCK_W4A2_COLD_SCORE_BACKEND:-coeff-int2-native-tile}"
        # "HS_BLOCK_W4A2_HOT_SCORE_BACKEND=${HS_BLOCK_W4A2_HOT_SCORE_BACKEND:-native-tile}"
        "HS_BLOCK_W4A2_COLD_SCORE_BACKEND=${HS_BLOCK_W4A2_COLD_SCORE_BACKEND:-coeff-int2-head-tile}"
        "HS_BLOCK_W4A2_HOT_SCORE_BACKEND=${HS_BLOCK_W4A2_HOT_SCORE_BACKEND:-head-tile}"
        "HS_BLOCK_W4A2_SCORE_HEADS_PER_CTA=${HS_BLOCK_W4A2_SCORE_HEADS_PER_CTA:-4}"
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
        "HS_BLOCK_W4A2_ROPE_ATTN=${HS_BLOCK_W4A2_ROPE_ATTN:-1}"
        "HS_BLOCK_W4A2_ROPE_TRANSIENT=${HS_BLOCK_W4A2_ROPE_TRANSIENT:-0}"
        "HS_BLOCK_W4A2_ROPE_SCORE_BACKEND=${HS_BLOCK_W4A2_ROPE_SCORE_BACKEND:-kvhead-tile}"
        "HS_BLOCK_W4A2_ROPE_PACKED_DOT_BACKEND=${HS_BLOCK_W4A2_ROPE_PACKED_DOT_BACKEND:-dp4a}"
        "HS_BLOCK_W4A2_ROPE_BATCH_SCORE=${HS_BLOCK_W4A2_ROPE_BATCH_SCORE:-0}"
        "HS_BLOCK_W4A2_ROPE_BATCH_MULTI_ARENA=${HS_BLOCK_W4A2_ROPE_BATCH_MULTI_ARENA:-1}"
        "HS_BLOCK_W4A2_ROPE_BATCH_ALLOW_TEMP_ARENA=${HS_BLOCK_W4A2_ROPE_BATCH_ALLOW_TEMP_ARENA:-0}"
        "HS_BLOCK_W4A2_ROPE_SCORE_COMPARE=${HS_BLOCK_W4A2_ROPE_SCORE_COMPARE:-0}"
        "HS_BLOCK_W4A2_ALLOW_REFERENCE_QHEAD_DEBUG=${HS_BLOCK_W4A2_ALLOW_REFERENCE_QHEAD_DEBUG:-0}"
        "HS_BLOCK_W4A2_ROPE_Q_COMPARE=${HS_BLOCK_W4A2_ROPE_Q_COMPARE:-0}"
        "HS_BLOCK_W4A2_ROPE_ALPHA_COMPARE=${HS_BLOCK_W4A2_ROPE_ALPHA_COMPARE:-0}"
        "HS_BLOCK_W4A2_ENCODED_VALUE_COMPARE=${HS_BLOCK_W4A2_ENCODED_VALUE_COMPARE:-0}"
        "HS_BLOCK_W4A2_ROPE_VALIDATE=${HS_BLOCK_W4A2_ROPE_VALIDATE:-0}"
        "HS_BLOCK_W4A2_ROPE_STRICT=${HS_BLOCK_W4A2_ROPE_STRICT:-${HS_BLOCK_W4A2_STRICT}}"
        "HS_BLOCK_W4A2_COMPARE=${HS_BLOCK_W4A2_COMPARE}"
        "HS_BLOCK_W4A2_STRICT=${HS_BLOCK_W4A2_STRICT}"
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
        # "HS_BLOCK_W4A2_COLD_SCORE_BACKEND=${HS_BLOCK_W4A2_COLD_SCORE_BACKEND:-coeff-int2-native-tile}"
        # "HS_BLOCK_W4A2_HOT_SCORE_BACKEND=${HS_BLOCK_W4A2_HOT_SCORE_BACKEND:-native-tile}"
        "HS_BLOCK_W4A2_COLD_SCORE_BACKEND=${HS_BLOCK_W4A2_COLD_SCORE_BACKEND:-coeff-int2-head-tile}"
        "HS_BLOCK_W4A2_HOT_SCORE_BACKEND=${HS_BLOCK_W4A2_HOT_SCORE_BACKEND:-head-tile}"
        "HS_BLOCK_W4A2_SCORE_HEADS_PER_CTA=${HS_BLOCK_W4A2_SCORE_HEADS_PER_CTA:-4}"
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

make_anchor_delta_env() {
    local _batch="$1"
    local score_hg="${HS_ANCHOR_DELTA_SCORE_HEAD_GROUP:-4}"
    local value_hg="${HS_ANCHOR_DELTA_VALUE_HEAD_GROUP:-4}"

    COMMON_ANCHOR_DELTA_ENV=(
        "HS_PROFILE=${PROFILE}"
        "HS_COMPRESSED_ONLY_RESTORE=${HS_COMPRESSED_ONLY_RESTORE}"
        "HS_ANCHOR_DELTA_FUSED_ATTN=${HS_ANCHOR_DELTA_FUSED_ATTN:-1}"
        "HS_ANCHOR_DELTA_SCORE_BACKEND=${HS_ANCHOR_DELTA_SCORE_BACKEND:-torch}"
        "HS_ANCHOR_DELTA_SCORE_HEAD_GROUP=${score_hg}"
        "HS_ANCHOR_DELTA_VALUE_FUSED=${HS_ANCHOR_DELTA_VALUE_FUSED:-0}"
        "HS_ANCHOR_DELTA_VALUE_BACKEND=${HS_ANCHOR_DELTA_VALUE_BACKEND:-reference}"
        "HS_ANCHOR_DELTA_VALUE_HEAD_GROUP=${value_hg}"
        "HS_ANCHOR_DELTA_VALUE_COMPARE=${HS_ANCHOR_DELTA_VALUE_COMPARE:-0}"
        "HS_ANCHOR_DELTA_VALUE_STRICT=${HS_ANCHOR_DELTA_VALUE_STRICT:-0}"
        "HS_ANCHOR_DELTA_VALUE_KERNEL_ATOL=${HS_ANCHOR_DELTA_VALUE_KERNEL_ATOL:-2e-3}"
        "HS_ANCHOR_DELTA_VALUE_KERNEL_REL_L2_TOL=${HS_ANCHOR_DELTA_VALUE_KERNEL_REL_L2_TOL:-5e-4}"
        "HS_ANCHOR_DELTA_USE_VALUE_V1=${HS_ANCHOR_DELTA_USE_VALUE_V1:-0}"
        "HS_ANCHOR_DELTA_COMPARE=${HS_ANCHOR_DELTA_COMPARE:-0}"
        "HS_ANCHOR_DELTA_COMPARE_KERNEL=${HS_ANCHOR_DELTA_COMPARE_KERNEL:-${HS_ANCHOR_DELTA_COMPARE:-0}}"
        "HS_ANCHOR_DELTA_COMPARE_MODEL=${HS_ANCHOR_DELTA_COMPARE_MODEL:-${HS_ANCHOR_DELTA_COMPARE:-0}}"
        "HS_ANCHOR_DELTA_COMPARE_KV=${HS_ANCHOR_DELTA_COMPARE_KV:-0}"
        "HS_ANCHOR_DELTA_KERNEL_ATOL=${HS_ANCHOR_DELTA_KERNEL_ATOL:-2e-3}"
        "HS_ANCHOR_DELTA_KERNEL_RTOL=${HS_ANCHOR_DELTA_KERNEL_RTOL:-1e-4}"
        "HS_ANCHOR_DELTA_SCORE_ATOL=${HS_ANCHOR_DELTA_SCORE_ATOL:-1e-1}"
        "HS_ANCHOR_DELTA_SCORE_REL_L2_TOL=${HS_ANCHOR_DELTA_SCORE_REL_L2_TOL:-1e-3}"
        "HS_ANCHOR_DELTA_OUTPUT_ATOL=${HS_ANCHOR_DELTA_OUTPUT_ATOL:-1.25e-1}"
        "HS_ANCHOR_DELTA_OUTPUT_REL_L2_TOL=${HS_ANCHOR_DELTA_OUTPUT_REL_L2_TOL:-1.5e-2}"
        "HS_ANCHOR_DELTA_DEBUG_COMPARE=${HS_ANCHOR_DELTA_DEBUG_COMPARE:-0}"
        "HS_ANCHOR_DELTA_STRICT=${HS_ANCHOR_DELTA_STRICT:-0}"
        "HS_ANCHOR_DELTA_ROPE_COMPARE=${HS_ANCHOR_DELTA_ROPE_COMPARE:-0}"
        "HS_AD_EXACT_PREFIX=${HS_AD_EXACT_PREFIX:-4}"
        "HS_AD_ANCHOR_INTERVAL=${HS_AD_ANCHOR_INTERVAL:-4}"
        "HS_AD_EXACT_LAYERS=${HS_AD_EXACT_LAYERS:-}"
        "HS_AD_EXACT_LAST_LAYERS=${HS_AD_EXACT_LAST_LAYERS:-0}"
        "HS_AD_TOKEN_BLOCK_SIZE=${HS_AD_TOKEN_BLOCK_SIZE:-64}"
        "HS_AD_DIM_BLOCK_SIZE=${HS_AD_DIM_BLOCK_SIZE:-64}"
        "PYTHONPATH=${PYTHONPATH_BASE}"
    )
}

COMMON_BLOCK_ARGS=(
    --model "${MODEL}"
    --loops "${LOOPS}"
    --cpu-offload
    --pin-memory 1
    --quant_bits "${QUANT_BITS:-4}"
    --quant_group_size "${QUANT_GROUP_SIZE:-64}"
    --hs-offload
    --hs-codec-name block_asym_int2_inner64_dense_outlier_int4_inner64_token_top1_fp16_rescue
    --hs-outlier-k "${HS_OUTLIER_K}"
    --hs-store-device cuda
    --hs-decode-path fused-kernel
    --resident-kv
    --resident-kv-pattern '\.self_attn\.(k_proj|v_proj)\.weight$'
    --hs-compressed-staging
    --prompt-mode "${PROMPT_MODE}"
)

COMMON_BLOCK_REBUILD_ARGS=(
    --model "${MODEL}"
    --loops "${LOOPS}"
    --cpu-offload
    --pin-memory 1
    --quant_bits "${QUANT_BITS:-4}"
    --quant_group_size "${QUANT_GROUP_SIZE:-64}"
    --hs-offload
    --hs-codec-name block_asym_int2_inner64_dense_outlier_int4_inner64_token_top1_fp16_rescue
    --hs-outlier-k "${HS_OUTLIER_K}"
    --hs-store-device cuda
    --hs-decode-path rebuild
    --resident-kv
    --resident-kv-pattern '\.self_attn\.(k_proj|v_proj)\.weight$'
    --hs-compressed-staging
    --prompt-mode "${PROMPT_MODE}"
)

COMMON_ANCHOR_DELTA_ARGS=(
    --model "${MODEL}"
    --loops "${LOOPS}"
    --cpu-offload
    --pin-memory 1
    --quant_bits "${QUANT_BITS:-4}"
    --quant_group_size "${QUANT_GROUP_SIZE:-64}"
    --hs-offload
    --hs-codec-name anchor_delta_int4
    --hs-store-device cuda
    --hs-decode-path fused-kernel
    --resident-kv
    --resident-kv-pattern '\.self_attn\.(k_proj|v_proj)\.weight$'
    --hs-compressed-staging
    --prompt-mode "${PROMPT_MODE}"
)


if [[ "${CPU_Q}" == "1" ]]; then
    COMMON_BLOCK_ARGS+=(
        --cpu-q
        --cpu-q-compute-dtype fp16
        --cpu-q-kernel ggml_q4_0
        --cpu-q-pattern '\.self_attn\.q_proj\.weight$'
        --cpu-q-strict-int4
    )
    COMMON_ANCHOR_DELTA_ARGS+=(
        --cpu-q
        --cpu-q-compute-dtype fp16
        --cpu-q-kernel ggml_q4_0
        --cpu-q-pattern '\.self_attn\.q_proj\.weight$'
        --cpu-q-strict-int4
    )
    COMMON_BLOCK_REBUILD_ARGS+=(
        --cpu-q
        --cpu-q-compute-dtype fp16
        --cpu-q-kernel ggml_q4_0
        --cpu-q-pattern '\.self_attn\.q_proj\.weight$'
        --cpu-q-strict-int4
    )
    if [[ "${CPU_Q_ASYNC}" == "1" ]]; then
        COMMON_BLOCK_ARGS+=(--cpu-q-async --cpu-q-async-slots "${CPU_Q_ASYNC_SLOTS}")
        COMMON_BLOCK_REBUILD_ARGS+=(--cpu-q-async --cpu-q-async-slots "${CPU_Q_ASYNC_SLOTS}")
        COMMON_ANCHOR_DELTA_ARGS+=(--cpu-q-async --cpu-q-async-slots "${CPU_Q_ASYNC_SLOTS}")
    fi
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
    --quant_bits "${QUANT_BITS:-4}"
    --quant_group_size "${QUANT_GROUP_SIZE:-64}"
    --kv-offload
    --kv-offload-attn-device cuda
)

LAST_ARTIFACT_DIR=""
LAST_OFFLOAD_DIR=""
LAST_LOG_PATH=""

run_cmd() {
    local name="$1"
    local port="$2"
    local env_array_name="$3"
    local args_array_name="$4"
    local artifact_group="${5:-}"
    local art
    local off

    if [[ -n "${artifact_group}" ]]; then
        art="${BASE_ART}/${artifact_group}/${name}"
        off="${BASE_OFFLOAD}/${artifact_group}/${name}"
    else
        art="${BASE_ART}/${name}"
        off="${BASE_OFFLOAD}/${name}"
    fi
    local log="${art}/run.log"

    local -n env_ref="${env_array_name}"
    local -n args_ref="${args_array_name}"

    LAST_ARTIFACT_DIR="${art}"
    LAST_OFFLOAD_DIR="${off}"
    LAST_LOG_PATH="${log}"

    rm -rf "${art}" "${off}"
    mkdir -p "${art}" "${off}"

    echo "======================================================================"
    echo "[RUN] ${name}"
    echo "artifacts: ${art}"
    echo "offload:   ${off}"
    echo "log:       ${log}"
    echo "mode:      ${MODE}"
    echo "model_tag: ${MODEL_TAG}"
    echo "loops:     ${LOOPS}"
    echo "======================================================================"

    (
        set -x
        env "${env_ref[@]}"         deepspeed --include localhost:1 --master_port "${port}" --no_local_rank             "${SCRIPT}"             "${args_ref[@]}"             --artifacts-dir "${art}"             --offload-dir "${off}"
    ) 2>&1 | tee "${log}"
}

validate_formal_artifact() {
    local art="$1"
    if [[ "${VALIDATE_HS_PROFILE:-1}" == "1" ]]; then
        echo "[VALIDATE] ${art}"
        "${PYTHON_BIN}" "${VALIDATOR}" "${art}"
    else
        echo "[VALIDATE] skipped for ${art} because VALIDATE_HS_PROFILE=${VALIDATE_HS_PROFILE:-1}"
    fi
}

run_fused_cases() {
    local artifact_group="$1"
    local validate_after_run="$2"
    local run_index=0

    for prompt_len in ${PROMPT_SWEEP:-512}; do
        for gen_len in ${GEN_SWEEP:-64}; do
            for batch in ${BATCHES:-1 2 4 8 16 32}; do
                local_hg="$(best_head_group_for_batch "${batch}")"
                local_cpuqasync=0
                if [[ "${CPU_Q}" == "1" && "${CPU_Q_ASYNC}" == "1" ]]; then
                    local_cpuqasync="${CPU_Q_ASYNC}"
                fi
                name="case1_block_best_hg${local_hg}_cpuq${CPU_Q}_cpuqasync${local_cpuqasync}_b${batch}_p${prompt_len}_g${gen_len}"
                port=$((29700 + run_index))
                run_index=$((run_index + 1))
                make_block_env "${batch}"
                CASE_ARGS=("${COMMON_BLOCK_ARGS[@]}" --batch-size "${batch}" --prompt-len "${prompt_len}" --gen-len "${gen_len}")
                run_cmd "${name}" "${port}" COMMON_BLOCK_ENV CASE_ARGS "${artifact_group}"
                if [[ "${validate_after_run}" == "1" ]]; then
                    validate_formal_artifact "${LAST_ARTIFACT_DIR}"
                fi
            done
        done
    done
}

run_rebuild_cases() {
    local artifact_group="$1"
    local run_index=0

    for prompt_len in ${PROMPT_SWEEP:-512}; do
        for gen_len in ${GEN_SWEEP:-64}; do
            for batch in ${BATCHES:-1 2 4 8 16 32}; do
                local_hg="$(best_head_group_for_batch "${batch}")"
                local_cpuqasync=0
                if [[ "${CPU_Q}" == "1" && "${CPU_Q_ASYNC}" == "1" ]]; then
                    local_cpuqasync="${CPU_Q_ASYNC}"
                fi
                name="case2_rebuild_hg${local_hg}_cpuq${CPU_Q}_cpuqasync${local_cpuqasync}_b${batch}_p${prompt_len}_g${gen_len}"
                port=$((30100 + run_index))
                run_index=$((run_index + 1))
                make_block_rebuild_env "${batch}"
                CASE_ARGS=("${COMMON_BLOCK_REBUILD_ARGS[@]}" --batch-size "${batch}" --prompt-len "${prompt_len}" --gen-len "${gen_len}")
                run_cmd "${name}" "${port}" COMMON_BLOCK_REBUILD_ENV CASE_ARGS "${artifact_group}"
            done
        done
    done
}

run_anchor_delta_cases() {
    local artifact_group="$1"
    local validate_after_run="$2"
    local run_index=0

    for prompt_len in ${PROMPT_SWEEP:-512}; do
        for gen_len in ${GEN_SWEEP:-64}; do
            for batch in ${BATCHES:-1 2 4 8 16 32}; do
                local_score_hg="${HS_ANCHOR_DELTA_SCORE_HEAD_GROUP:-4}"
                local_value_hg="${HS_ANCHOR_DELTA_VALUE_HEAD_GROUP:-4}"
                local_value_v1="${HS_ANCHOR_DELTA_USE_VALUE_V1:-0}"
                name="case_anchor_delta_scorehg${local_score_hg}_valuehg${local_value_hg}_v1${local_value_v1}_b${batch}_p${prompt_len}_g${gen_len}"
                port=$((30900 + run_index))
                run_index=$((run_index + 1))
                make_anchor_delta_env "${batch}"
                CASE_ARGS=("${COMMON_ANCHOR_DELTA_ARGS[@]}" --batch-size "${batch}" --prompt-len "${prompt_len}" --gen-len "${gen_len}")
                run_cmd "${name}" "${port}" COMMON_ANCHOR_DELTA_ENV CASE_ARGS "${artifact_group}"
                if [[ "${validate_after_run}" == "1" ]]; then
                    validate_formal_artifact "${LAST_ARTIFACT_DIR}"
                fi
            done
        done
    done
}

run_kv_cases() {
    local artifact_group="$1"
    local run_index=0

    for prompt_len in ${PROMPT_SWEEP:-512}; do
        for gen_len in ${GEN_SWEEP:-64}; do
            for batch in ${BATCHES:-1 2 4 8 16 32}; do
                name="case3_kv_offload_b${batch}_p${prompt_len}_g${gen_len}"
                port=$((30500 + run_index))
                run_index=$((run_index + 1))
                CASE_ARGS=("${COMMON_KV_ARGS[@]}" --batch-size "${batch}" --prompt-len "${prompt_len}" --gen-len "${gen_len}")
                run_cmd "${name}" "${port}" COMMON_KV_ENV CASE_ARGS "${artifact_group}"
            done
        done
    done
}

case "${MODE}" in
    llama-smoke)
        run_fused_cases "fused_kernel" "0"
        ;;
    llama-formal)
        run_fused_cases "fused_kernel" "1"
        if [[ "${RUN_BASELINES}" == "1" ]]; then
            run_rebuild_cases "rebuild"
            run_kv_cases "kv_offload"
        fi
        ;;
    llama-ablation)
        run_fused_cases "fused_kernel" "1"
        run_rebuild_cases "rebuild"
        run_kv_cases "kv_offload"
        ;;
    anchor-delta-smoke)
        run_anchor_delta_cases "anchor_delta_smoke" "0"
        ;;
    anchor-delta-batch)
        run_anchor_delta_cases "anchor_delta_batch" "0"
        ;;
    anchor-delta-opt|anchor-delta-llama)
        run_anchor_delta_cases "anchor_delta" "1"
        if [[ "${RUN_BASELINES}" == "1" ]]; then
            run_rebuild_cases "rebuild"
            run_kv_cases "kv_offload"
        fi
        ;;
    *)
        run_fused_cases "" "0"
        ;;
esac

echo "======================================================================"
echo "All runs completed."
echo "Results saved under:"
echo "${BASE_ART}"
echo "======================================================================"
