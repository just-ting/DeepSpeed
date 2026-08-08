#!/usr/bin/env bash
set -euo pipefail

# QBI generation-quality evaluation through lm-eval's hs-offload-hf model.
# HS_QBI_COMPARE=1 emits reconstruction error plus adjacent-layer fp16/reconstructed
# cosine fields under qbi_adjacent_layer_*. Prefix layers 0-3 remain excluded
# from QBI total rel-L2 error, but are included in adjacent-layer cosine.
#
# Quick smoke:
#   HS_MODELS="Llama-2-7b-hf" HS_TASKS="piqa" HS_LIMIT=5 \
#   HS_EVAL_CASES="fp16_rebuild qbi_s4" \
#   HS_QBI_COMPARE=1 \
#   bash third-party/DeepSpeed/deepspeed/runtime/hs_offload/scripts/run_lm_eval_qbi_quality.sh
#
# Quality sweep (QBI shared-boundary anchor strides 2/4/8):
#   HS_MODELS="Llama-2-7b-hf" HS_TASKS="piqa,hellaswag,winogrande" HS_LIMIT=100 \
#   HS_EVAL_CASES="fp16_rebuild qbi_s2 qbi_s4 qbi_s8" \
#   HS_QBI_QUANT_GROUP_SIZE=64 HS_OUTPUT_SUBDIR=qbi_quality \
#   bash third-party/DeepSpeed/deepspeed/runtime/hs_offload/scripts/run_lm_eval_qbi_quality.sh
#
# Adaptive QBI, explicit exact INT4 layers (use ':' because model_args uses ','):
#   HS_EVAL_CASES="qbi_adaptive_s4" HS_QBI_EXACT_LAYERS="5:6:10" bash third-party/DeepSpeed/deepspeed/runtime/hs_offload/scripts/run_lm_eval_qbi_quality.sh
# For one layer, HS_QBI_EXACT_LAYER=5 is an alias of HS_QBI_EXACT_LAYERS="5".
#
# Adaptive QBI, layers selected by baseline-QBI per-layer total rel_l2:
#   HS_EVAL_CASES="qbi_adaptive_s4" HS_QBI_REL_L2_THRESHOLD=0.10 bash third-party/DeepSpeed/deepspeed/runtime/hs_offload/scripts/run_lm_eval_qbi_quality.sh
# Both variables may be set; the codec uses their union. HS_QBI_COMPARE=1 records
# baseline selection metrics and final per-layer QBI error fields.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DEEPSPEED_ROOT="$(cd -- "${SCRIPT_DIR}/../../../.." && pwd)"
SUPERPROJECT_ROOT="$(git -C "${DEEPSPEED_ROOT}" rev-parse --show-superproject-working-tree 2>/dev/null || true)"
ASHCACHE_ROOT="${ASHCACHE_ROOT:-${SUPERPROJECT_ROOT:-$(cd -- "${DEEPSPEED_ROOT}/../.." && pwd)}}"
MODEL_ROOT="${HS_MODEL_ROOT:-${ASH_MODEL_ROOT:-/home/share/models}}"

MODELS_STR="${HS_MODELS:-Llama-2-7b-hf}"
TASKS="${HS_TASKS:-piqa,hellaswag,winogrande}"
LIMIT="${HS_LIMIT:-100}"
CASES_STR="${HS_EVAL_CASES:-fp16_rebuild qbi_s4}"
BASE_OUTPUT_DIR="${HS_BASE_OUTPUT_DIR:-${ASHCACHE_ROOT}/runs/accuracy}"
OUTPUT_SUBDIR="${HS_OUTPUT_SUBDIR:-qbi_generation_quality}"
WEIGHT_QUANT_BITS="${HS_WEIGHT_QUANT_BITS:-4}"
WEIGHT_GROUP_SIZE="${HS_WEIGHT_GROUP_SIZE:-64}"
QBI_QUANT_GROUP_SIZE="${HS_QBI_QUANT_GROUP_SIZE:-64}"
QBI_EXACT_LAYERS="${HS_QBI_EXACT_LAYERS:-${HS_QBI_EXACT_LAYER:-}}"
QBI_REL_L2_THRESHOLD="${HS_QBI_REL_L2_THRESHOLD:-}"
# test QBI comparison mode: 1=compare QBI vs FP16, 0=run QBI only
QBI_COMPARE="${HS_QBI_COMPARE:-1}"
# decode_path=rebuild's own full hidden restore never reads the async-prefetched
# view, so these default off to match run_qbi_batch_sweep.sh (which only passes
# --hs-compressed-staging for rebuild) and run_qbclerp_batch_sweep.sh's
# HS_COMPRESSED_STAGINGS/HS_DECODE_PREFETCH_OVERLAPS/HS_ASYNC_HIDDEN_OFFLOADS
# defaults. Forcing prefetch-overlap+async-hidden-offload on together with
# rebuild (the old hardcoded True/True/True here) corrupts past_lens at certain
# anchor-tail layouts (e.g. qbi stride=3 on a 32-layer model) with a
# "[HSOffload] attention_mask shape does not match HS decode expectations" crash.
COMPRESSED_STAGING="${HS_COMPRESSED_STAGING:-True}"
DECODE_PREFETCH_OVERLAP="${HS_DECODE_PREFETCH_OVERLAP:-False}"
ASYNC_HIDDEN_OFFLOAD="${HS_ASYNC_HIDDEN_OFFLOAD:-False}"
BATCH_SIZE="${HS_BATCH_SIZE:-1}"
DS_BATCH_SIZE="${HS_DS_BATCH_SIZE:-1}"
HS_DEVICE="${HS_DEVICE:-cuda}"
HS_MAX_GEN_LEN="${HS_MAX_GEN_LEN:-}"
# CPU_OFFLOAD="${HS_CPU_OFFLOAD:-1}"
# PIN_MEMORY="${HS_PIN_MEMORY:-1}"
CPU_OFFLOAD="${HS_CPU_OFFLOAD:-0}"
PIN_MEMORY="${HS_PIN_MEMORY:-0}"
CONDA_ENV="${HS_CONDA_ENV:-deepspeed_v1}"
MASTER_PORT_BASE="${HS_MASTER_PORT_BASE:-29740}"
LOCAL_RANK="${HS_LOCAL_RANK:-0}"
PYTHONPATH_VALUE="${ASHCACHE_ROOT}/third-party/DeepSpeed:${ASHCACHE_ROOT}/third-party/transformers/src:${ASHCACHE_ROOT}/third-party/lm-evaluation-harness${PYTHONPATH:+:${PYTHONPATH}}"

read -r -a MODELS <<< "${MODELS_STR}"
read -r -a CASES <<< "${CASES_STR}"
limit_args=()
if [[ -n "${LIMIT}" && "${LIMIT}" != "none" && "${LIMIT}" != "full" ]]; then
    limit_args=(--limit "${LIMIT}")
fi

optional_model_args() {
    [[ -n "${HS_MAX_GEN_LEN}" ]] && printf ',hs_max_gen_len=%s' "${HS_MAX_GEN_LEN}"
    [[ "${CPU_OFFLOAD}" == "1" ]] && printf ',cpu_offload=True,pin_memory=%s' "${PIN_MEMORY}"
}

case_model_args() {
    local model_name="$1" case_name="$2"
    local model_path="${MODEL_ROOT}/${model_name}"
    local common="pretrained=${model_path},hs_offload=True,hs_device=${HS_DEVICE},dtype=float16,ds_batch_size=${DS_BATCH_SIZE},quant_bits=${WEIGHT_QUANT_BITS},quant_group_size=${WEIGHT_GROUP_SIZE},hs_compressed_staging=${COMPRESSED_STAGING},hs_decode_hidden_prefetch_overlap=${DECODE_PREFETCH_OVERLAP},hs_async_hidden_offload=${ASYNC_HIDDEN_OFFLOAD},hs_async_compression=False$(optional_model_args)"
    case "${case_name}" in
        fp16_rebuild)
            printf '%s,hs_codec_name=fp16,hs_decode_path=rebuild' "${common}"
            ;;
        qbi_adaptive_s*)
            local stride="${case_name#qbi_adaptive_s}"
            [[ "${stride}" =~ ^[0-9]+$ ]] && (( stride > 0 )) || {
                echo "Invalid adaptive QBI case: ${case_name}; expected qbi_adaptive_s<positive integer>." >&2
                return 2
            }
            local adaptive_args=""
            [[ -n "${QBI_EXACT_LAYERS}" ]] && adaptive_args+=",hs_qbi_exact_layers=${QBI_EXACT_LAYERS}"
            [[ -n "${QBI_REL_L2_THRESHOLD}" ]] && adaptive_args+=",hs_qbi_rel_l2_threshold=${QBI_REL_L2_THRESHOLD}"
            printf '%s,hs_codec_name=qbi_adaptive,hs_decode_path=rebuild,hs_qbi_stride=%s,hs_qbi_quant_group_size=%s%s' "${common}" "${stride}" "${QBI_QUANT_GROUP_SIZE}" "${adaptive_args}"
            ;;
        qbi_s*)
            local stride="${case_name#qbi_s}"
            [[ "${stride}" =~ ^[0-9]+$ ]] && (( stride > 0 )) || {
                echo "Invalid QBI case: ${case_name}; expected qbi_s<positive integer>." >&2
                return 2
            }
            printf '%s,hs_codec_name=qbi,hs_decode_path=rebuild,hs_qbi_stride=%s,hs_qbi_quant_group_size=%s' \
                "${common}" "${stride}" "${QBI_QUANT_GROUP_SIZE}"
            ;;
        *)
            echo "Unknown HS_EVAL_CASE=${case_name}; expected fp16_rebuild, qbi_s<N>, or qbi_adaptive_s<N>." >&2
            return 2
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
    print(f"[QBI PROFILE] missing: {p}")
    raise SystemExit(0)
d = json.loads(p.read_text())
found = {}
def walk(x):
    if isinstance(x, dict):
        for k, v in x.items():
            if isinstance(k, str) and (k.startswith("qbi_") or k.startswith("adapter.hs_qbi_")):
                found[k] = v
            walk(v)
    elif isinstance(x, list):
        for v in x:
            walk(v)
walk(d)
print(f"[QBI PROFILE] {p}")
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
        output_path="${out_dir}/lm_eval_outputs_${model_name}_${case_name}_limit${LIMIT}"
        log_file="${out_dir}/lm_eval_${model_name}_${case_name}_$(date +%Y%m%d_%H%M%S).log"
        model_args="$(case_model_args "${model_name}" "${case_name}")"
        master_port=$((MASTER_PORT_BASE + run_index))
        run_index=$((run_index + 1))

        {
            echo "============================================================"
            echo "Model: ${model_name}"
            echo "Case : ${case_name}"
            echo "Tasks: ${TASKS}"
            echo "Limit: ${LIMIT}"
            echo "Model args: ${model_args}"
            echo "============================================================"
            env HS_PROFILE=1 "HS_PROFILE_OUTPUT=${profile_out}" \
                "HS_QBI_COMPARE=${QBI_COMPARE}" \
                HS_COMPRESSED_ONLY_RESTORE=0 HS_ASH_FUSED_ATTN=0 \
                HS_ANCHOR_DELTA_FUSED_ATTN=0 HS_BLOCK_W4A2_FUSED_ATTN=0 \
                PYTHONPATH="${PYTHONPATH_VALUE}" \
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

echo "All QBI generation-quality runs completed."
