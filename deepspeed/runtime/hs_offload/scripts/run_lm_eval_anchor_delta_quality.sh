#!/bin/bash
set -euo pipefail

# Paper-oriented generation-quality evaluation for HS anchor_delta_int4.
# Runs generation tasks so HF generate()/decode cache is exercised.
# Default comparison cases:
#   1) fp16_rebuild           : exact HS hidden-cache baseline (same weight quantization)
#   2) anchor_delta_rebuild   : anchor_delta_int4 codec quality, rebuild/materialize path
#   3) anchor_delta_fused     : anchor_delta_int4 fused score path quality
#   4) nlerp_p{0,2,4}_g{2,4,8}: multi_layer_nlerp rebuild quality sweep
#
# Adaptive shared hidden INT4 smoke:
#   HS_EVAL_CASES="fp16_rebuild ash_p4_b4_s2_k2" \
#   HS_TASKS="coqa" \
#   HS_LIMIT=5 \
#   HS_OUTPUT_SUBDIR=ash_static_smoke \
#   bash third-party/DeepSpeed/deepspeed/runtime/hs_offload/scripts/run_lm_eval_anchor_delta_quality.sh
#
# Adaptive shared hidden INT4 larger sweep:
#   HS_EVAL_CASES="fp16_rebuild \
#   ash_p1_b2_s1_k0 ash_p1_b2_s1_k1 ash_p1_b2_s1_k2 \
#   ash_p1_b4_s2_k0 ash_p1_b4_s2_k1 ash_p1_b4_s2_k2 \
#   ash_p1_b8_s4_k0 ash_p1_b8_s4_k1 ash_p1_b8_s4_k2 \
#   ash_p1_b16_s8_k0 ash_p1_b16_s8_k1 ash_p1_b16_s8_k2 \
#   ash_p2_b2_s1_k0 ash_p2_b2_s1_k1 ash_p2_b2_s1_k2 \
#   ash_p2_b4_s2_k0 ash_p2_b4_s2_k1 ash_p2_b4_s2_k2 \
#   ash_p2_b8_s4_k0 ash_p2_b8_s4_k1 ash_p2_b8_s4_k2 \
#   ash_p2_b16_s8_k0 ash_p2_b16_s8_k1 ash_p2_b16_s8_k2 \
#   ash_p4_b2_s1_k0 ash_p4_b2_s1_k1 ash_p4_b2_s1_k2 \
#   ash_p4_b4_s2_k0 ash_p4_b4_s2_k1 ash_p4_b4_s2_k2 \
#   ash_p4_b8_s4_k0 ash_p4_b8_s4_k1 ash_p4_b8_s4_k2 \
#   ash_p4_b16_s8_k0 ash_p4_b16_s8_k1 ash_p4_b16_s8_k2" \
#   HS_TASKS="coqa,gsm8k,truthfulqa_gen" \
#   HS_LIMIT=50 \
#   HS_OUTPUT_SUBDIR=adaptive_shared_hidden_quality \
#   bash third-party/DeepSpeed/deepspeed/runtime/hs_offload/scripts/run_lm_eval_anchor_delta_quality.sh

DEFAULT_MODELS="${HS_DEFAULT_MODELS:-opt-6.7b}"
MODELS_STR="${HS_MODELS:-$DEFAULT_MODELS}"
TASKS="${HS_TASKS:-coqa,gsm8k,truthfulqa_gen}"
LIMIT="${HS_LIMIT:-100}"
CASES_STR="${HS_EVAL_CASES:-fp16_rebuild anchor_delta_rebuild anchor_delta_fused nlerp_p0_g2 nlerp_p0_g4 nlerp_p0_g8 nlerp_p2_g2 nlerp_p2_g4 nlerp_p2_g8 nlerp_p4_g2 nlerp_p4_g4 nlerp_p4_g8}"

BASE_OUTPUT_DIR="${HS_BASE_OUTPUT_DIR:-/home/jt/hs-offload-inference/paper_accuracy}"
OUTPUT_SUBDIR="${HS_OUTPUT_SUBDIR:-anchor_delta_generation_quality}"
WEIGHT_QUANT_BITS="${HS_WEIGHT_QUANT_BITS:-4}"
WEIGHT_GROUP_SIZE="${HS_WEIGHT_GROUP_SIZE:-64}"
BATCH_SIZE="${HS_BATCH_SIZE:-1}"
DS_BATCH_SIZE="${HS_DS_BATCH_SIZE:-1}"
HS_DEVICE="${HS_DEVICE:-cpu}"
HS_MAX_GEN_LEN="${HS_MAX_GEN_LEN:-}"

# Match the anchor-delta codec settings used in smoke/correctness tests.
AD_EXACT_PREFIX="${HS_AD_EXACT_PREFIX:-4}"
AD_ANCHOR_INTERVAL="${HS_AD_ANCHOR_INTERVAL:-4}"
AD_TOKEN_BLOCK_SIZE="${HS_AD_TOKEN_BLOCK_SIZE:-64}"
AD_DIM_BLOCK_SIZE="${HS_AD_DIM_BLOCK_SIZE:-64}"

# Model semantic compare is lossy and may be expensive. Keep it non-fatal by default.
AD_COMPARE_MODEL="${HS_ANCHOR_DELTA_COMPARE_MODEL:-1}"
AD_COMPARE_KERNEL="${HS_ANCHOR_DELTA_COMPARE_KERNEL:-1}"
AD_COMPARE_KV="${HS_ANCHOR_DELTA_COMPARE_KV:-1}"
AD_STRICT="${HS_ANCHOR_DELTA_STRICT:-0}"
AD_SCORE_BACKEND="${HS_ANCHOR_DELTA_SCORE_BACKEND:-cuda}"
AD_OUTPUT_REL_L2_TOL="${HS_ANCHOR_DELTA_OUTPUT_REL_L2_TOL:-1.5e-2}"
AD_OUTPUT_ATOL="${HS_ANCHOR_DELTA_OUTPUT_ATOL:-1.25e-1}"
AD_SCORE_REL_L2_TOL="${HS_ANCHOR_DELTA_SCORE_REL_L2_TOL:-1e-3}"
AD_DEBUG_COMPARE="${HS_ANCHOR_DELTA_DEBUG_COMPARE:-0}"

ASH_STATIC_COMPARE="${HS_ASH_STATIC_COMPARE:-0}"
ASH_STATIC_STRICT="${HS_ASH_STATIC_STRICT:-0}"
ASH_STATIC_COMPARE_ATOL="${HS_ASH_STATIC_COMPARE_ATOL:-0.0}"
ASH_STATIC_COMPARE_REL_L2_TOL="${HS_ASH_STATIC_COMPARE_REL_L2_TOL:-0.0}"

# Use CPU parameter offload by default for reproducibility/memory headroom.
CPU_OFFLOAD="${HS_CPU_OFFLOAD:-1}"
PIN_MEMORY="${HS_PIN_MEMORY:-1}"

PYTHONPATH_VALUE="${PYTHONPATH:+${PYTHONPATH}:}/home/jt/hs-offload-inference/third-party/DeepSpeed:/home/jt/hs-offload-inference/third-party/transformers/src:/home/jt/hs-offload-inference/third-party/lm-evaluation-harness"
CONDA_ENV="${HS_CONDA_ENV:-deepspeed_v1}"
MASTER_PORT_BASE="${HS_MASTER_PORT_BASE:-29640}"

read -r -a MODELS <<< "${MODELS_STR}"
read -r -a CASES <<< "${CASES_STR}"

limit_args=()
if [ -n "${LIMIT}" ] && [ "${LIMIT}" != "none" ] && [ "${LIMIT}" != "full" ]; then
    limit_args=(--limit "${LIMIT}")
fi

model_needs_cpu_offload_arg() {
    if [ "${CPU_OFFLOAD}" = "1" ]; then
        printf ',cpu_offload=True,pin_memory=%s' "${PIN_MEMORY}"
    fi
}

hs_max_gen_len_arg() {
    if [ -n "${HS_MAX_GEN_LEN}" ]; then
        printf ',hs_max_gen_len=%s' "${HS_MAX_GEN_LEN}"
    fi
}

case_model_args() {
    local model_name="$1"
    local case_name="$2"
    local model_path="/home/share/models/${model_name}"
    local common="pretrained=${model_path},hs_offload=True,hs_device=${HS_DEVICE},dtype=float16,ds_batch_size=${DS_BATCH_SIZE},quant_bits=${WEIGHT_QUANT_BITS},quant_group_size=${WEIGHT_GROUP_SIZE},hs_compressed_staging=True,hs_decode_hidden_prefetch_overlap=True,hs_async_hidden_offload=True,hs_async_compression=False$(hs_max_gen_len_arg)$(model_needs_cpu_offload_arg)"

    if [[ "${case_name}" =~ ^ash_p([0-9]+)_b([0-9]+)_s([0-9]+)_k([0-9]+)(_prefixfp16)?(_dirfp16)?$ ]]; then
        local prefix="${BASH_REMATCH[1]}"
        local base_group="${BASH_REMATCH[2]}"
        local split_group="${BASH_REMATCH[3]}"
        local split_topk="${BASH_REMATCH[4]}"
        local prefix_fp16=0
        local direction_fp16=0
        if [ -n "${BASH_REMATCH[5]}" ]; then
            prefix_fp16=1
        fi
        if [ -n "${BASH_REMATCH[6]}" ]; then
            direction_fp16=1
        fi
        printf '%s,hs_codec_name=adaptive_shared_hidden_int4,hs_decode_path=rebuild,hs_ash_prefix_layers=%s,hs_ash_base_group_size=%s,hs_ash_split_group_size=%s,hs_ash_split_topk=%s,hs_ash_quant_group_size=64,hs_ash_prefix_fp16=%s,hs_ash_direction_fp16=%s' "${common}" "${prefix}" "${base_group}" "${split_group}" "${split_topk}" "${prefix_fp16}" "${direction_fp16}"
        return 0
    fi

    if [[ "${case_name}" =~ ^nlerp_p([0-9]+)_g([0-9]+)$ ]]; then
        local prefix="${BASH_REMATCH[1]}"
        local group="${BASH_REMATCH[2]}"
        printf '%s,hs_codec_name=multi_layer_nlerp,hs_decode_path=rebuild,hs_nlerp_prefix_layers=%s,hs_nlerp_layer_group_size=%s' "${common}" "${prefix}" "${group}"
        return 0
    fi

    case "${case_name}" in
        fp16_rebuild)
            printf '%s,hs_codec_name=fp16,hs_decode_path=rebuild' "${common}"
            ;;
        anchor_delta_rebuild)
            printf '%s,hs_codec_name=anchor_delta_int4,hs_decode_path=rebuild' "${common}"
            ;;
        anchor_delta_fused)
            printf '%s,hs_codec_name=anchor_delta_int4,hs_decode_path=fused-kernel' "${common}"
            ;;
        *)
            echo "Unknown HS_EVAL_CASE=${case_name}. ASH cases use ash_p<P>_b<B>_s<S>_k<K> with optional _prefixfp16 and _dirfp16 suffixes." >&2
            return 2
            ;;
    esac
}

case_env() {
    local case_name="$1"
    if [[ "${case_name}" =~ ^ash_p([0-9]+)_b([0-9]+)_s([0-9]+)_k([0-9]+)(_prefixfp16)?(_dirfp16)?$ ]]; then
        printf '%s\n' \
            "HS_COMPRESSED_ONLY_RESTORE=0" \
            "HS_ANCHOR_DELTA_FUSED_ATTN=0" \
            "HS_ANCHOR_DELTA_COMPARE=0" \
            "HS_ANCHOR_DELTA_COMPARE_KERNEL=0" \
            "HS_ANCHOR_DELTA_COMPARE_KV=0" \
            "HS_ANCHOR_DELTA_COMPARE_MODEL=0" \
            "HS_ANCHOR_DELTA_STRICT=0" \
            "HS_ASH_STATIC_COMPARE=${ASH_STATIC_COMPARE}" \
            "HS_ASH_STATIC_STRICT=${ASH_STATIC_STRICT}" \
            "HS_ASH_STATIC_COMPARE_ATOL=${ASH_STATIC_COMPARE_ATOL}" \
            "HS_ASH_STATIC_COMPARE_REL_L2_TOL=${ASH_STATIC_COMPARE_REL_L2_TOL}"
        return 0
    fi
    if [[ "${case_name}" =~ ^nlerp_p([0-9]+)_g([0-9]+)$ ]]; then
        printf '%s\n' \
            "HS_COMPRESSED_ONLY_RESTORE=0" \
            "HS_ANCHOR_DELTA_FUSED_ATTN=0" \
            "HS_ANCHOR_DELTA_COMPARE=0" \
            "HS_ANCHOR_DELTA_COMPARE_KERNEL=0" \
            "HS_ANCHOR_DELTA_COMPARE_KV=0" \
            "HS_ANCHOR_DELTA_COMPARE_MODEL=0" \
            "HS_ANCHOR_DELTA_STRICT=0"
        return 0
    fi
    case "${case_name}" in
        fp16_rebuild)
            printf '%s\n' \
                "HS_COMPRESSED_ONLY_RESTORE=0" \
                "HS_ANCHOR_DELTA_FUSED_ATTN=0" \
                "HS_ANCHOR_DELTA_COMPARE=0" \
                "HS_ANCHOR_DELTA_COMPARE_KERNEL=0" \
                "HS_ANCHOR_DELTA_COMPARE_KV=0" \
                "HS_ANCHOR_DELTA_COMPARE_MODEL=0" \
                "HS_ANCHOR_DELTA_STRICT=0"
            ;;
        anchor_delta_rebuild)
            printf '%s\n' \
                "HS_COMPRESSED_ONLY_RESTORE=1" \
                "HS_ANCHOR_DELTA_FUSED_ATTN=0" \
                "HS_ANCHOR_DELTA_COMPARE=0" \
                "HS_ANCHOR_DELTA_COMPARE_KERNEL=0" \
                "HS_ANCHOR_DELTA_COMPARE_KV=0" \
                "HS_ANCHOR_DELTA_COMPARE_MODEL=0" \
                "HS_ANCHOR_DELTA_STRICT=0" \
                "HS_AD_EXACT_PREFIX=${AD_EXACT_PREFIX}" \
                "HS_AD_ANCHOR_INTERVAL=${AD_ANCHOR_INTERVAL}" \
                "HS_AD_TOKEN_BLOCK_SIZE=${AD_TOKEN_BLOCK_SIZE}" \
                "HS_AD_DIM_BLOCK_SIZE=${AD_DIM_BLOCK_SIZE}"
            ;;
        anchor_delta_fused)
            printf '%s\n' \
                "HS_COMPRESSED_ONLY_RESTORE=1" \
                "HS_ANCHOR_DELTA_FUSED_ATTN=1" \
                "HS_ANCHOR_DELTA_SCORE_BACKEND=${AD_SCORE_BACKEND}" \
                "HS_ANCHOR_DELTA_COMPARE=1" \
                "HS_ANCHOR_DELTA_COMPARE_KERNEL=${AD_COMPARE_KERNEL}" \
                "HS_ANCHOR_DELTA_COMPARE_KV=${AD_COMPARE_KV}" \
                "HS_ANCHOR_DELTA_COMPARE_MODEL=${AD_COMPARE_MODEL}" \
                "HS_ANCHOR_DELTA_STRICT=${AD_STRICT}" \
                "HS_ANCHOR_DELTA_OUTPUT_REL_L2_TOL=${AD_OUTPUT_REL_L2_TOL}" \
                "HS_ANCHOR_DELTA_OUTPUT_ATOL=${AD_OUTPUT_ATOL}" \
                "HS_ANCHOR_DELTA_SCORE_REL_L2_TOL=${AD_SCORE_REL_L2_TOL}" \
                "HS_ANCHOR_DELTA_DEBUG_COMPARE=${AD_DEBUG_COMPARE}" \
                "HS_AD_EXACT_PREFIX=${AD_EXACT_PREFIX}" \
                "HS_AD_ANCHOR_INTERVAL=${AD_ANCHOR_INTERVAL}" \
                "HS_AD_TOKEN_BLOCK_SIZE=${AD_TOKEN_BLOCK_SIZE}" \
                "HS_AD_DIM_BLOCK_SIZE=${AD_DIM_BLOCK_SIZE}"
            ;;
    esac
}

summarize_profile() {
    local profile_path="$1"
    python3 - "$profile_path" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
if not p.exists():
    print(f"[profile-summary] missing: {p}")
    sys.exit(0)
try:
    data = json.loads(p.read_text())
except Exception as exc:
    print(f"[profile-summary] failed to parse {p}: {exc}")
    sys.exit(0)

# hs_runtime may be nested either directly or under decode_backend_stats depending on profiler dump version.
runtime = data.get("hs_runtime", {}) if isinstance(data, dict) else {}
stats = {}
def collect_prefixed(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and (
                k.startswith("anchor_delta")
                or k.startswith("decode_backend_anchor_delta")
                or k.startswith("ash_static")
            ):
                stats[k] = v
            collect_prefixed(v)
    elif isinstance(obj, list):
        for item in obj:
            collect_prefixed(item)

if isinstance(runtime, dict):
    stats.update(runtime.get("decode_backend_stats", {}) if isinstance(runtime.get("decode_backend_stats", {}), dict) else {})
collect_prefixed(data)

interesting = [
    "anchor_delta_route_calls",
    "anchor_delta_calls",
    "anchor_delta_score_cuda_calls",
    "anchor_delta_kernel_compare_count",
    "anchor_delta_kernel_compare_failures",
    "anchor_delta_internal_compare_count",
    "anchor_delta_internal_compare_failures",
    "anchor_delta_model_output_compare_count",
    "anchor_delta_model_output_compare_failures",
    "anchor_delta_model_output_compare_max_abs",
    "anchor_delta_model_output_compare_rel_l2",
    "anchor_delta_compressed_only_restore_count",
    "anchor_delta_materialize_from_compressed_count",
    "ash_static_blocks_encoded",
    "ash_static_prefix_blocks_encoded",
    "ash_static_normal_groups_encoded",
    "ash_static_split_groups_encoded",
    "ash_static_decode_layer_calls",
    "ash_static_decode_all_layers_calls",
    "ash_static_storage_bytes",
    "ash_static_input_hidden_bytes",
    "ash_static_compression_ratio",
    "ash_static_compare_count",
    "ash_static_compare_failures",
    "ash_static_compare_max_abs",
    "ash_static_compare_rel_l2",
]
print("[profile-summary]", p)
for k in interesting:
    if k in stats:
        print(f"  {k}={stats[k]}")
PY
}

for model_name in "${MODELS[@]}"; do
    for case_name in "${CASES[@]}"; do
        out_dir="${BASE_OUTPUT_DIR}/${model_name}/${OUTPUT_SUBDIR}/${case_name}"
        mkdir -p "${out_dir}"
        profile_out="${out_dir}/hs_profile_${model_name}_${case_name}_limit${LIMIT}.json"
        output_path="${out_dir}/lm_eval_outputs_${model_name}_${case_name}_limit${LIMIT}"
        log_file="${out_dir}/lm_eval_${model_name}_${case_name}_$(date +%Y%m%d_%H%M%S).log"
        model_args="$(case_model_args "${model_name}" "${case_name}")"
        mapfile -t extra_env < <(case_env "${case_name}")
        master_port=$((MASTER_PORT_BASE + RANDOM % 1000))

        {
            echo "============================================================"
            echo "Model: ${model_name}"
            echo "Case : ${case_name}"
            echo "Tasks: ${TASKS}"
            echo "Limit: ${LIMIT}"
            echo "Profile: ${profile_out}"
            echo "Output : ${output_path}"
            echo "Model args: ${model_args}"
            echo "Extra env: ${extra_env[*]}"
            echo "============================================================"

            env HS_PROFILE=1 HS_PROFILE_OUTPUT="${profile_out}" "${extra_env[@]}" \
                PYTHONPATH="${PYTHONPATH_VALUE}" \
                /usr/bin/time -p conda run -n "${CONDA_ENV}" deepspeed \
                --num_gpus 1 --master_port "${master_port}" --no_local_rank --module lm_eval \
                --model hs-offload-hf \
                --model_args "${model_args}" \
                --tasks "${TASKS}" --device cuda:0 --batch_size "${BATCH_SIZE}" "${limit_args[@]}" \
                --log_samples \
                --output_path "${output_path}"

            summarize_profile "${profile_out}"
            echo "[done] ${model_name} ${case_name}"
        } 2>&1 | tee -a "${log_file}"
        sleep 2
    done
done

echo "All HS generation-quality runs completed."
