#!/usr/bin/env bash
set -euo pipefail

# QBC generation-quality evaluation through lm-eval's hs-offload-hf model.
# HS_QBC_COMPARE=1 records global qbc_total_* and per-layer qbc_layer_<id>_total_* fields.

MODELS_STR="${HS_MODELS:-Llama-2-7b-hf}"
TASKS="${HS_TASKS:-coqa,gsm8k,truthfulqa_gen}"
LIMIT="${HS_LIMIT:-100}"
CASES_STR="${HS_EVAL_CASES:-fp16_rebuild qbc_fp16_g4_single qbc_fp16_g6_single qbc_fp16_g8_single qbc_fp16_g8_two_s3 qbc_fp16_g8_two_s4 qbc_fp16_g8_mid_s3 qbc_fp16_g8_mid_s4 qbc_int4_g4_single qbc_int4_g6_single qbc_int4_g8_single qbc_int4_g8_two_s3 qbc_int4_g8_two_s4 qbc_int4_g8_mid_s3 qbc_int4_g8_mid_s4}"
BASE_OUTPUT_DIR="${HS_BASE_OUTPUT_DIR:-/home/jt/hs-offload-inference/paper_accuracy}"
OUTPUT_SUBDIR="${HS_OUTPUT_SUBDIR:-qbc_generation_quality}"
WEIGHT_QUANT_BITS="${HS_WEIGHT_QUANT_BITS:-4}"
WEIGHT_GROUP_SIZE="${HS_WEIGHT_GROUP_SIZE:-64}"
QBC_QUANT_GROUP_SIZE="${HS_QBC_QUANT_GROUP_SIZE:-64}"
QBC_PREFIX_LAYERS="${HS_QBC_PREFIX_LAYERS:-0}"
QBC_INT4_BACKEND="${HS_QBC_INT4_BACKEND:-deepspeed_group_asym}"
QBC_COMPARE="${HS_QBC_COMPARE:-1}"
BATCH_SIZE="${HS_BATCH_SIZE:-1}"
DS_BATCH_SIZE="${HS_DS_BATCH_SIZE:-1}"
HS_DEVICE="${HS_DEVICE:-cuda}"
HS_MAX_GEN_LEN="${HS_MAX_GEN_LEN:-}"
# CPU_OFFLOAD="${HS_CPU_OFFLOAD:-1}"
# PIN_MEMORY="${HS_PIN_MEMORY:-1}"
CPU_OFFLOAD="${HS_CPU_OFFLOAD:-0}"
PIN_MEMORY="${HS_PIN_MEMORY:-0}"
CONDA_ENV="${HS_CONDA_ENV:-deepspeed_v1}"
MASTER_PORT_BASE="${HS_MASTER_PORT_BASE:-29840}"
PYTHONPATH_VALUE="${PYTHONPATH:+${PYTHONPATH}:}/home/jt/hs-offload-inference/third-party/DeepSpeed:/home/jt/hs-offload-inference/third-party/transformers/src:/home/jt/hs-offload-inference/third-party/lm-evaluation-harness"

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

qbc_args() {
    local common="$1" codec="$2" group_size="$3" scheme="$4" split="$5"
    printf '%s,hs_codec_name=%s,hs_decode_path=rebuild,hs_qbc_group_size=%s,hs_qbc_scheme=%s,hs_qbc_split=%s,hs_qbc_quant_group_size=%s,hs_qbc_prefix_layers=%s,hs_qbc_int4_backend=%s' \
        "${common}" "${codec}" "${group_size}" "${scheme}" "${split}" "${QBC_QUANT_GROUP_SIZE}" "${QBC_PREFIX_LAYERS}" "${QBC_INT4_BACKEND}"
}

case_model_args() {
    local model_name="$1" case_name="$2"
    local model_path="/home/share/models/${model_name}"
    local common="pretrained=${model_path},hs_offload=True,hs_device=${HS_DEVICE},dtype=float16,ds_batch_size=${DS_BATCH_SIZE},quant_bits=${WEIGHT_QUANT_BITS},quant_group_size=${WEIGHT_GROUP_SIZE},hs_compressed_staging=True,hs_decode_hidden_prefetch_overlap=True,hs_async_hidden_offload=True,hs_async_compression=False$(optional_model_args)"
    case "${case_name}" in
        fp16_rebuild)
            printf '%s,hs_codec_name=fp16,hs_decode_path=rebuild' "${common}"
            ;;
        qbc_fp16_g4_single) qbc_args "${common}" qbc_fp16 4 single 0 ;;
        qbc_fp16_g6_single) qbc_args "${common}" qbc_fp16 6 single 0 ;;
        qbc_fp16_g8_single) qbc_args "${common}" qbc_fp16 8 single 0 ;;
        qbc_fp16_g8_two_s3) qbc_args "${common}" qbc_fp16 8 two_segment 3 ;;
        qbc_fp16_g8_two_s4) qbc_args "${common}" qbc_fp16 8 two_segment 4 ;;
        qbc_fp16_g8_mid_s3) qbc_args "${common}" qbc_fp16 8 middle_two_segment 3 ;;
        qbc_fp16_g8_mid_s4) qbc_args "${common}" qbc_fp16 8 middle_two_segment 4 ;;
        qbc_int4_g4_single) qbc_args "${common}" qbc_int4 4 single 0 ;;
        qbc_int4_g6_single) qbc_args "${common}" qbc_int4 6 single 0 ;;
        qbc_int4_g8_single) qbc_args "${common}" qbc_int4 8 single 0 ;;
        qbc_int4_g8_two_s3) qbc_args "${common}" qbc_int4 8 two_segment 3 ;;
        qbc_int4_g8_two_s4) qbc_args "${common}" qbc_int4 8 two_segment 4 ;;
        qbc_int4_g8_mid_s3) qbc_args "${common}" qbc_int4 8 middle_two_segment 3 ;;
        qbc_int4_g8_mid_s4) qbc_args "${common}" qbc_int4 8 middle_two_segment 4 ;;
        *)
            echo "Unknown HS_EVAL_CASE=${case_name}; expected fp16_rebuild or qbc_{fp16,int4}_*." >&2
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
    print(f"[QBC PROFILE] missing: {p}")
    raise SystemExit(0)
d = json.loads(p.read_text())
found = {}
def walk(x):
    if isinstance(x, dict):
        for k, v in x.items():
            if isinstance(k, str) and (k.startswith("qbc_") or k.startswith("adapter.hs_qbc_")):
                found[k] = v
            walk(v)
    elif isinstance(x, list):
        for v in x:
            walk(v)
walk(d)
print(f"[QBC PROFILE] {p}")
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
                "HS_QBC_COMPARE=${QBC_COMPARE}" \
                HS_COMPRESSED_ONLY_RESTORE=0 HS_ASH_FUSED_ATTN=0 \
                HS_ANCHOR_DELTA_FUSED_ATTN=0 HS_BLOCK_W4A2_FUSED_ATTN=0 \
                HS_BLOCK_W4A2_ROPE_ATTN=0 PYTHONPATH="${PYTHONPATH_VALUE}" \
                /usr/bin/time -p conda run -n "${CONDA_ENV}" deepspeed \
                --master_port "${master_port}" --include localhost:1 --no_local_rank --module lm_eval \
                --model hs-offload-hf --model_args "${model_args}" \
                --tasks "${TASKS}" --device cuda:0 --batch_size "${BATCH_SIZE}" \
                "${limit_args[@]}" --log_samples --output_path "${output_path}"
            summarize_profile "${profile_out}"
            echo "[done] ${model_name} ${case_name}"
        } 2>&1 | tee -a "${log_file}"
        sleep 2
    done
done

echo "All QBC generation-quality runs completed."
