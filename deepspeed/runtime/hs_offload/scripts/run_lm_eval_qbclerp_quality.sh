#!/usr/bin/env bash
set -euo pipefail

# QBCLERP generation-quality evaluation through lm-eval's hs-offload-hf model.
# HS_QBCLERP_COMPARE=1 records reconstruction error plus adjacent-layer
# fp16/reconstructed cosine fields under qbclerp_adjacent_layer_*.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DEEPSPEED_ROOT="$(cd -- "${SCRIPT_DIR}/../../../.." && pwd)"
SUPERPROJECT_ROOT="$(git -C "${DEEPSPEED_ROOT}" rev-parse --show-superproject-working-tree 2>/dev/null || true)"
ASHCACHE_ROOT="${ASHCACHE_ROOT:-${SUPERPROJECT_ROOT:-$(cd -- "${DEEPSPEED_ROOT}/../.." && pwd)}}"
MODEL_ROOT="${HS_MODEL_ROOT:-${ASH_MODEL_ROOT:-/home/share/models}}"

MODELS_STR="${HS_MODELS:-Llama-2-7b-hf}"
TASKS="${HS_TASKS:-coqa,gsm8k,truthfulqa_gen}"
LIMIT="${HS_LIMIT:-100}"
CASES_STR="${HS_EVAL_CASES:-qbclerp_s3_p4_gs32 qbclerp_s4_p4_gs32 qbclerp_s7_p4_gs32}"
BASE_OUTPUT_DIR="${HS_BASE_OUTPUT_DIR:-${ASHCACHE_ROOT}/runs/accuracy}"
OUTPUT_SUBDIR="${HS_OUTPUT_SUBDIR:-qbclerp_generation_quality}"
WEIGHT_QUANT_BITS="${HS_WEIGHT_QUANT_BITS:-4}"
WEIGHT_GROUP_SIZE="${HS_WEIGHT_GROUP_SIZE:-64}"
QBCLERP_STRIDE="${HS_QBCLERP_STRIDE:-3}"
QBCLERP_PREFIX_LAYERS="${HS_QBCLERP_PREFIX_LAYERS:-4}"
QBCLERP_QUANT_GROUP_SIZE="${HS_QBCLERP_QUANT_GROUP_SIZE:-32}"
QBCLERP_BLOCK_TOKENS="${HS_QBCLERP_BLOCK_TOKENS:-64}"
QBCLERP_COMPARE="${HS_QBCLERP_COMPARE:-0}"
QBCLERP_RUNTIME_REL_L2="${HS_QBCLERP_RUNTIME_REL_L2:-${HS_QBCLERP_RUNTIME_CURVATURE:-0}}"
QBCLERP_RUNTIME_N="${HS_QBCLERP_RUNTIME_N:-5}"
QBCLERP_RUNTIME_BUDGET_PCT="${HS_QBCLERP_RUNTIME_BUDGET_PCT:-70}"
QBCLERP_RUNTIME_OUTLIER_PCT="${HS_QBCLERP_RUNTIME_OUTLIER_PCT:-99}"
QBCLERP_RUNTIME_FORCE_PREFIX="${HS_QBCLERP_RUNTIME_FORCE_PREFIX:-0}"
QBCLERP_RUNTIME_SAMPLE_TOKENS="${HS_QBCLERP_RUNTIME_SAMPLE_TOKENS:-0}"
QBCLERP_CALIBRATION_SAMPLE_TOKENS="${HS_QBCLERP_CALIBRATION_SAMPLE_TOKENS:-0}"
# rebuild's own full hidden restore never reads the compressed view, so these
# default off to match hs_decode_path=rebuild's requirements in
# run_qbclerp_batch_sweep.sh (HS_COMPRESSED_STAGINGS/HS_DECODE_PREFETCH_OVERLAPS/
# HS_ASYNC_HIDDEN_OFFLOADS all default 0 there).
COMPRESSED_STAGING="${HS_COMPRESSED_STAGING:-False}"
DECODE_PREFETCH_OVERLAP="${HS_DECODE_PREFETCH_OVERLAP:-False}"
ASYNC_HIDDEN_OFFLOAD="${HS_ASYNC_HIDDEN_OFFLOAD:-False}"
BATCH_SIZE="${HS_BATCH_SIZE:-1}"
DS_BATCH_SIZE="${HS_DS_BATCH_SIZE:-1}"
HS_DEVICE="${HS_DEVICE:-cuda}"
HS_MAX_GEN_LEN="${HS_MAX_GEN_LEN:-}"
CPU_OFFLOAD="${HS_CPU_OFFLOAD:-0}"
PIN_MEMORY="${HS_PIN_MEMORY:-0}"
CONDA_ENV="${HS_CONDA_ENV:-deepspeed_v1}"
MASTER_PORT_BASE="${HS_MASTER_PORT_BASE:-29920}"
LOCAL_RANK="${HS_LOCAL_RANK:-0}"
PYTHONPATH_VALUE="${ASHCACHE_ROOT}/third-party/DeepSpeed:${ASHCACHE_ROOT}/third-party/transformers/src:${ASHCACHE_ROOT}/third-party/lm-evaluation-harness${PYTHONPATH:+:${PYTHONPATH}}"

read -r -a MODELS <<< "${MODELS_STR}"
read -r -a CASES <<< "${CASES_STR}"
limit_args=()
if [[ -n "${LIMIT}" && "${LIMIT}" != "none" && "${LIMIT}" != "full" ]]; then
    limit_args=(--limit "${LIMIT}")
fi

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

optional_model_args() {
    local model_name="$1"
    [[ -n "${HS_MAX_GEN_LEN}" ]] && printf ',hs_max_gen_len=%s' "${HS_MAX_GEN_LEN}"
    if model_needs_cpu_offload "${model_name}"; then
        printf ',cpu_offload=True,pin_memory=1'
    elif [[ "${CPU_OFFLOAD}" == "1" ]]; then
        printf ',cpu_offload=True,pin_memory=%s' "${PIN_MEMORY}"
    fi
}

qbclerp_args() {
    local common="$1" stride="$2" prefix_layers="$3" quant_group_size="$4"
    printf '%s,hs_codec_name=qbclerp,hs_decode_path=rebuild,hs_qbclerp_stride=%s,hs_qbclerp_prefix_layers=%s,hs_qbclerp_quant_group_size=%s,hs_qbclerp_block_tokens=%s' \
        "${common}" "${stride}" "${prefix_layers}" "${quant_group_size}" "${QBCLERP_BLOCK_TOKENS}"
}

case_model_args() {
    local model_name="$1" case_name="$2"
    local model_path="${MODEL_ROOT}/${model_name}"
    local common="pretrained=${model_path},hs_offload=True,hs_device=${HS_DEVICE},dtype=float16,ds_batch_size=${DS_BATCH_SIZE},quant_bits=${WEIGHT_QUANT_BITS},quant_group_size=${WEIGHT_GROUP_SIZE},hs_compressed_staging=${COMPRESSED_STAGING},hs_decode_hidden_prefetch_overlap=${DECODE_PREFETCH_OVERLAP},hs_async_hidden_offload=${ASYNC_HIDDEN_OFFLOAD},hs_async_compression=False$(optional_model_args "${model_name}")"
    case "${case_name}" in
        fp16_rebuild)
            printf '%s,hs_codec_name=fp16,hs_decode_path=rebuild' "${common}"
            ;;
        qbclerp_env)
            qbclerp_args "${common}" "${QBCLERP_STRIDE}" "${QBCLERP_PREFIX_LAYERS}" "${QBCLERP_QUANT_GROUP_SIZE}"
            ;;
        qbclerp_rc_n*_gs*|qbclerp_rl2_n*_gs*)
            if [[ "${case_name}" =~ ^qbclerp_r(c|l2)_n([0-9]+)_gs([0-9]+)$ ]]; then
                # Runtime rel-L2 mode overrides stride/prefix at encode time,
                # so only the quant group size is meaningful in model_args here.
                qbclerp_args "${common}" "${QBCLERP_STRIDE}" "${QBCLERP_PREFIX_LAYERS}" "${BASH_REMATCH[3]}"
            else
                echo "Malformed QBCLERP runtime rel-L2 case: ${case_name}" >&2
                return 2
            fi
            ;;
        qbclerp_s*_p*_gs*)
            if [[ "${case_name}" =~ ^qbclerp_s([0-9]+)_p([0-9]+)_gs([0-9]+)$ ]]; then
                qbclerp_args "${common}" "${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}" "${BASH_REMATCH[3]}"
            else
                echo "Malformed QBCLERP case: ${case_name}" >&2
                return 2
            fi
            ;;
        *)
            echo "Unknown HS_EVAL_CASE=${case_name}; expected fp16_rebuild, qbclerp_env, qbclerp_s<stride>_p<prefix>_gs<group>, qbclerp_rl2_n<N>_gs<group>, or legacy qbclerp_rc_n<N>_gs<group>." >&2
            return 2
            ;;
    esac
}

case_runtime_env() {
    local case_name="$1"
    runtime_env=(
        "HS_QBCLERP_RUNTIME_REL_L2=${QBCLERP_RUNTIME_REL_L2}"
        "HS_QBCLERP_RUNTIME_CURVATURE=${QBCLERP_RUNTIME_REL_L2}"
        "HS_QBCLERP_RUNTIME_N=${QBCLERP_RUNTIME_N}"
        "HS_QBCLERP_RUNTIME_BUDGET_PCT=${QBCLERP_RUNTIME_BUDGET_PCT}"
        "HS_QBCLERP_RUNTIME_OUTLIER_PCT=${QBCLERP_RUNTIME_OUTLIER_PCT}"
        "HS_QBCLERP_RUNTIME_FORCE_PREFIX=${QBCLERP_RUNTIME_FORCE_PREFIX}"
        "HS_QBCLERP_RUNTIME_SAMPLE_TOKENS=${QBCLERP_RUNTIME_SAMPLE_TOKENS}"
        "HS_QBCLERP_CALIBRATION_SAMPLE_TOKENS=${QBCLERP_CALIBRATION_SAMPLE_TOKENS}"
    )
    case "${case_name}" in
        qbclerp_rc_n*_gs*|qbclerp_rl2_n*_gs*)
            if [[ "${case_name}" =~ ^qbclerp_r(c|l2)_n([0-9]+)_gs([0-9]+)$ ]]; then
                runtime_env=(
                    "HS_QBCLERP_RUNTIME_REL_L2=1"
                    "HS_QBCLERP_RUNTIME_CURVATURE=1"
                    "HS_QBCLERP_RUNTIME_N=${BASH_REMATCH[2]}"
                    "HS_QBCLERP_RUNTIME_BUDGET_PCT=${QBCLERP_RUNTIME_BUDGET_PCT}"
                    "HS_QBCLERP_RUNTIME_OUTLIER_PCT=${QBCLERP_RUNTIME_OUTLIER_PCT}"
                    "HS_QBCLERP_RUNTIME_FORCE_PREFIX=${QBCLERP_RUNTIME_FORCE_PREFIX}"
                    "HS_QBCLERP_RUNTIME_SAMPLE_TOKENS=${QBCLERP_RUNTIME_SAMPLE_TOKENS}"
                    "HS_QBCLERP_CALIBRATION_SAMPLE_TOKENS=${QBCLERP_CALIBRATION_SAMPLE_TOKENS}"
                )
            else
                echo "Malformed QBCLERP runtime rel-L2 case: ${case_name}" >&2
                return 2
            fi
            ;;
    esac
}

summarize_profile() {
    local profile_path="$1"
    python3 - "${profile_path}" <<'PY' || true
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
if not p.exists():
    print(f"[QBCLERP PROFILE] missing: {p}")
    raise SystemExit(0)
d = json.loads(p.read_text())
found = {}
def walk(x):
    if isinstance(x, dict):
        for k, v in x.items():
            if isinstance(k, str) and (k.startswith("qbclerp_") or k.startswith("adapter.hs_qbclerp_")):
                found[k] = v
            walk(v)
    elif isinstance(x, list):
        for v in x:
            walk(v)
walk(d)
print(f"[QBCLERP PROFILE] {p}")
for k in sorted(found):
    print(f"  {k}={found[k]}")
PY
}

run_index=0
for model_name in "${MODELS[@]}"; do
    for case_name in "${CASES[@]}"; do
        out_dir="${BASE_OUTPUT_DIR}/${model_name}/${OUTPUT_SUBDIR}/${case_name}"
        mkdir -p "${out_dir}"
        profile_out="${out_dir}/hs_profile_${model_name}_${case_name}_limit${LIMIT}.json"
        rm -f "${profile_out}"
        output_path="${out_dir}/lm_eval_outputs_${model_name}_${case_name}_limit${LIMIT}"
        log_file="${out_dir}/lm_eval_${model_name}_${case_name}_$(date +%Y%m%d_%H%M%S).log"
        model_args="$(case_model_args "${model_name}" "${case_name}")"
        case_runtime_env "${case_name}"
        master_port=$((MASTER_PORT_BASE + run_index))
        run_index=$((run_index + 1))

        {
            echo "============================================================"
            echo "Model: ${model_name}"
            echo "Case : ${case_name}"
            echo "Tasks: ${TASKS}"
            echo "Limit: ${LIMIT}"
            echo "Model args: ${model_args}"
            echo "Runtime env: ${runtime_env[*]}"
            echo "Calibration sample tokens: ${QBCLERP_CALIBRATION_SAMPLE_TOKENS}"
            echo "============================================================"
            env HS_PROFILE=1 "HS_PROFILE_OUTPUT=${profile_out}" \
                "HS_QBCLERP_COMPARE=${QBCLERP_COMPARE}" \
                "${runtime_env[@]}" \
                HS_COMPRESSED_ONLY_RESTORE=0 HS_ASH_FUSED_ATTN=0 \
                HS_ANCHOR_DELTA_FUSED_ATTN=0 HS_BLOCK_W4A2_FUSED_ATTN=0 \
                HS_BLOCK_W4A2_ROPE_ATTN=0 PYTHONPATH="${PYTHONPATH_VALUE}" \
                /usr/bin/time -p conda run -n "${CONDA_ENV}" deepspeed \
                --master_port "${master_port}" --include localhost:"${LOCAL_RANK}" --no_local_rank --module lm_eval \
                --model hs-offload-hf --model_args "${model_args}" \
                --tasks "${TASKS}" --device cuda:0 --batch_size "${BATCH_SIZE}" \
                "${limit_args[@]}" --log_samples --output_path "${output_path}"
            summarize_profile "${profile_out}"
            echo "[done] ${model_name} ${case_name}"
        } 2>&1 | tee -a "${log_file}"
        sleep 2
    done
done

echo "All QBCLERP generation-quality runs completed."
