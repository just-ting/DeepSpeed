#!/usr/bin/env bash
set -euo pipefail

# Tiny LLaMA HS-offload BlockW4A2 rebuild smoke.
# This intentionally uses --hs-decode-path rebuild; RoPE fused-kernel routing is guarded separately.

MODEL="${MODEL:-/home/share/models/Llama-2-7b-hf}"
SCRIPT="${SCRIPT:-third-party/DeepSpeed/deepspeed/runtime/test/zero_inference/run_hs_offload_model.py}"
PYTHONPATH_BASE="${PYTHONPATH_BASE:-/home/jt/hs-offload-inference/third-party/DeepSpeed:/home/jt/hs-offload-inference/third-party/transformers/src:/home/jt/hs-offload-inference/research/hs_offload/cpp_extensions/ggml_q4_cpu:/home/jt/hs-offload-inference/research/hs_offload/cpp_extensions/q4_cpu}"

model_tag_from_path() {
    local raw
    raw="$(basename "${1%/}")"
    printf "%s" "${raw//[^A-Za-z0-9._-]/_}"
}

MODEL_TAG="${MODEL_TAG:-$(model_tag_from_path "${MODEL}")}"
BASE_ART="${BASE_ART:-/home/jt/hs-offload-inference/third-party/DeepSpeed/deepspeed/runtime/test/zero_inference/artifact/${MODEL_TAG}/block_codec_llama_rebuild_smoke}"
BASE_OFFLOAD="${BASE_OFFLOAD:-${BASE_ART}/offload}"

BATCH_SIZE="${BATCH_SIZE:-1}"
PROMPT_LEN="${PROMPT_LEN:-16}"
GEN_LEN="${GEN_LEN:-2}"
LOOPS="${LOOPS:-1}"
MASTER_PORT="${MASTER_PORT:-29631}"
PROFILE="${HS_PROFILE:-1}"
CPU_Q_ASYNC="${CPU_Q_ASYNC:-0}"
CPU_Q_ASYNC_SLOTS="${CPU_Q_ASYNC_SLOTS:-2}"
HS_OUTLIER_K="${HS_OUTLIER_K:-10}"

ART="${BASE_ART}/rebuild_b${BATCH_SIZE}_p${PROMPT_LEN}_g${GEN_LEN}"
OFFLOAD="${BASE_OFFLOAD}/rebuild_b${BATCH_SIZE}_p${PROMPT_LEN}_g${GEN_LEN}"
LOG="${ART}/run.log"
mkdir -p "${ART}" "${OFFLOAD}"

ENV_VARS=(
    "HS_PROFILE=${PROFILE}"
    "HS_BLOCK_W4A2_COMPARE=0"
    "HS_BLOCK_W4A2_STRICT=0"
    "HS_BLOCK_W4A2_VERBOSE=${HS_BLOCK_W4A2_VERBOSE:-0}"
    "PYTHONPATH=${PYTHONPATH_BASE}"
)

ARGS=(
    --model "${MODEL}"
    --loops "${LOOPS}"
    --batch-size "${BATCH_SIZE}"
    --prompt-len "${PROMPT_LEN}"
    --gen-len "${GEN_LEN}"
    --cpu-offload
    --pin-memory 1
    --quant_bits 4
    --quant_group_size 64
    --hs-offload
    --hs-codec-name block_asym_int2_inner64_dense_outlier_int4_inner64_token_top1_fp16_rescue
    --hs-outlier-k "${HS_OUTLIER_K}"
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
    ARGS+=(--cpu-q-async --cpu-q-async-slots "${CPU_Q_ASYNC_SLOTS}")
fi

echo "======================================================================"
echo "[RUN] LLaMA BlockW4A2 rebuild smoke"
echo "model:     ${MODEL}"
echo "artifacts: ${ART}"
echo "offload:   ${OFFLOAD}"
echo "log:       ${LOG}"
echo "======================================================================"

(
    set -x
    env "${ENV_VARS[@]}" \
    deepspeed --num_gpus 1 --master_port "${MASTER_PORT}" --no_local_rank \
        "${SCRIPT}" \
        "${ARGS[@]}" \
        --artifacts-dir "${ART}" \
        --offload-dir "${OFFLOAD}"
) 2>&1 | tee "${LOG}"
