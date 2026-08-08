#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../hs_offload/scripts/_ashcache_paths.sh
source "${SCRIPT_DIR}/../../hs_offload/scripts/_ashcache_paths.sh"

# QBI (Quantized Boundary Interpolation) batch sweep/smoke runner.
#
# Minimal QBI smoke:
#   QBI_CASES="qbi_rebuild" MODEL=/home/share/models/Llama-2-7b-hf \
#   BATCHES="1" PROMPT_SWEEP="8" GEN_SWEEP="1" LOOPS=1 \
#   ./third-party/DeepSpeed/deepspeed/runtime/test/zero_inference/run_qbi_batch_sweep.sh
#
# Compare FP16 and QBI for multiple batch/prompt sizes:
#   QBI_CASES="fp16_rebuild qbi_rebuild" \
#   BATCHES="1 2 4" PROMPT_SWEEP="128 512" GEN_SWEEP="16" \
#   HS_QBI_STRIDE=4 HS_QBI_QUANT_GROUP_SIZE=64 \
#   BASE_ART=third-party/DeepSpeed/deepspeed/runtime/test/zero_inference/artifact/qbi_sweep \
#   ./third-party/DeepSpeed/deepspeed/runtime/test/zero_inference/run_qbi_batch_sweep.sh
#
# Adaptive QBI example:
#   QBI_CASES="fp16_rebuild qbi_rebuild qbi_adaptive_rebuild" MODEL=/home/share/models/opt-6.7b BATCHES="1" PROMPT_SWEEP="128 512" GEN_SWEEP="16" HS_QBI_STRIDE=4 HS_QBI_QUANT_GROUP_SIZE=64 HS_QBI_REL_L2_THRESHOLD=0 BASE_ART=third-party/DeepSpeed/deepspeed/runtime/test/zero_inference/artifact/qbi_sweep_opt67b bash third-party/DeepSpeed/deepspeed/runtime/test/zero_inference/run_qbi_batch_sweep.sh
# HS_QBI_EXACT_LAYERS may be set together with the threshold; their layer selections are unioned.

MODEL="${MODEL:-/home/share/models/Llama-2-7b-hf}"
CASES="${QBI_CASES:-qbi_rebuild}"
LOOPS="${LOOPS:-1}"
BATCHES="${BATCHES:-1}"
PROMPT_SWEEP="${PROMPT_SWEEP:-8}"
GEN_SWEEP="${GEN_SWEEP:-1}"
BASE_ART="${BASE_ART:-third-party/DeepSpeed/deepspeed/runtime/test/zero_inference/artifact/qbi_sweep}"
OFFLOAD_BASE="${OFFLOAD_BASE:-${BASE_ART}/offload}"
QUANT_BITS="${QUANT_BITS:-4}"
QUANT_GROUP_SIZE="${QUANT_GROUP_SIZE:-64}"
HS_QBI_STRIDE="${HS_QBI_STRIDE:-${HS_QBI_GROUP_SIZE:-4}}"
HS_QBI_QUANT_GROUP_SIZE="${HS_QBI_QUANT_GROUP_SIZE:-64}"
HS_QBI_EXACT_LAYERS="${HS_QBI_EXACT_LAYERS:-}"
HS_QBI_REL_L2_THRESHOLD="${HS_QBI_REL_L2_THRESHOLD:-}"
GPU_INCLUDE="${GPU_INCLUDE:-localhost:0}"
MASTER_PORT_BASE="${MASTER_PORT_BASE:-31050}"
SCRIPT="${SCRIPT:-third-party/DeepSpeed/deepspeed/runtime/test/zero_inference/run_hs_offload_model.py}"
DEEPSPEED_BIN="${DEEPSPEED_BIN:-deepspeed}"
PROMPT_MODE="${PROMPT_MODE:-default}"
PYTHONPATH_VALUE="${PYTHONPATH_VALUE:-${ASH_PYTHONPATH}}"

ENABLE_CPU_Q="${ENABLE_CPU_Q:-1}"
ENABLE_RESIDENT_KV="${ENABLE_RESIDENT_KV:-1}"
CPU_OFFLOAD="${CPU_OFFLOAD:-1}"
PIN_MEMORY="${PIN_MEMORY:-1}"
CPU_Q_ASYNC_SLOTS="${CPU_Q_ASYNC_SLOTS:-2}"

mkdir -p "${BASE_ART}" "${OFFLOAD_BASE}"

profile_summary() {
    local path="$1/hs_profile.json"
    [[ -f "${path}" ]] || return 0
    python3 - "${path}" <<'PY' || true
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
d = json.loads(p.read_text())
if isinstance(d, dict) and isinstance(d.get("summary"), dict):
    d = d["summary"]
print(f"[QBI PROFILE] {p}")
for key in (
    "qbi_stride", "qbi_prefix_layers", "qbi_block_tokens", "qbi_quant_group_size",
    "qbi_anchor_layer_ids", "qbi_anchor_layer_ids_1idx",
    "qbi_anchor_count", "qbi_segment_count", "qbi_segment_specs",
    "qbi_blocks_encoded", "qbi_anchors_encoded",
    "qbi_prefix_anchors_encoded", "qbi_boundary_groups_encoded", "qbi_segments_encoded",
    "qbi_decode_layer_calls",
    "qbi_anchor_quant_compare_count", "qbi_anchor_quant_max_abs", "qbi_anchor_quant_rel_l2",
    "qbi_total_compare_count", "qbi_total_max_abs", "qbi_total_rel_l2",
    "qbi_storage_bytes", "qbi_tail_storage_bytes", "qbi_total_storage_bytes",
    "qbi_allocated_storage_bytes",
    "qbi_input_hidden_bytes", "qbi_compression_ratio", "qbi_cache_compression_ratio",
    "qbi_active_fp16_tail_bytes", "qbi_active_fp16_tail_tokens",
    "qbi_encoded_prefix_tokens",
    "qbi_adaptive_anchor_count", "qbi_adaptive_selected_exact_count",
    "qbi_adaptive_threshold_promoted_count",
    "qbi_adaptive_rel_l2_threshold",
):
    if key in d:
        print(f"  {key}={d[key]}")
PY
}

build_args() {
    local case_name="$1" batch="$2" prompt_len="$3" gen_len="$4"
    local artifacts_dir="$5" offload_dir="$6"
    ARGS=(
        --model "${MODEL}"
        --loops "${LOOPS}"
        --quant_bits "${QUANT_BITS}"
        --quant_group_size "${QUANT_GROUP_SIZE}"
        --hs-offload
        --hs-store-device cuda
        --hs-compressed-staging
        --hs-decode-path rebuild
        --prompt-mode "${PROMPT_MODE}"
        --batch-size "${batch}"
        --prompt-len "${prompt_len}"
        --gen-len "${gen_len}"
        --artifacts-dir "${artifacts_dir}"
        --offload-dir "${offload_dir}"
    )
    case "${case_name}" in
        fp16_rebuild)
            ARGS+=(--hs-codec-name fp16)
            ;;
        qbi_rebuild)
            ARGS+=(
                --hs-codec-name qbi
                --hs-qbi-stride "${HS_QBI_STRIDE}"
                --hs-qbi-quant-group-size "${HS_QBI_QUANT_GROUP_SIZE}"
            )
            ;;
        qbi_adaptive_rebuild)
            ARGS+=(
                --hs-codec-name qbi_adaptive
                --hs-qbi-stride "${HS_QBI_STRIDE}"
                --hs-qbi-quant-group-size "${HS_QBI_QUANT_GROUP_SIZE}"
            )
            if [[ -n "${HS_QBI_EXACT_LAYERS}" ]]; then
                ARGS+=(--hs-qbi-exact-layers "${HS_QBI_EXACT_LAYERS}")
            fi
            if [[ -n "${HS_QBI_REL_L2_THRESHOLD}" ]]; then
                ARGS+=(--hs-qbi-rel-l2-threshold "${HS_QBI_REL_L2_THRESHOLD}")
            fi
            ;;
        *)
            echo "Unsupported QBI case: ${case_name}. Expected fp16_rebuild, qbi_rebuild, or qbi_adaptive_rebuild." >&2
            exit 2
            ;;
    esac
    [[ "${CPU_OFFLOAD}" == "1" ]] && ARGS+=(--cpu-offload)
    [[ "${PIN_MEMORY}" == "1" ]] && ARGS+=(--pin-memory 1)
    if [[ "${ENABLE_RESIDENT_KV}" == "1" ]]; then
        ARGS+=(--resident-kv --resident-kv-pattern '\.self_attn\.(k_proj|v_proj)\.weight$')
    fi
    if [[ "${ENABLE_CPU_Q}" == "1" ]]; then
        ARGS+=(
            --cpu-q
            --cpu-q-compute-dtype fp16
            --cpu-q-kernel ggml_q4_0
            --cpu-q-pattern '\.self_attn\.q_proj\.weight$'
            --cpu-q-strict-int4
            --cpu-q-async
            --cpu-q-async-slots "${CPU_Q_ASYNC_SLOTS}"
        )
    fi
}

run_one() {
    local case_name="$1" batch="$2" prompt_len="$3" gen_len="$4" run_index="$5"
    local artifacts_dir="${BASE_ART}/${case_name}/b${batch}_p${prompt_len}_g${gen_len}"
    local offload_dir="${OFFLOAD_BASE}/${case_name}/b${batch}_p${prompt_len}_g${gen_len}"
    local master_port=$((MASTER_PORT_BASE + run_index))
    rm -rf "${artifacts_dir}" "${offload_dir}"
    mkdir -p "${artifacts_dir}" "${offload_dir}"
    build_args "${case_name}" "${batch}" "${prompt_len}" "${gen_len}" "${artifacts_dir}" "${offload_dir}"

    printf '%q ' env HS_PROFILE=1 "HS_PROFILE_OUTPUT=${artifacts_dir}/hs_profile.json" \
        "PYTHONPATH=${PYTHONPATH_VALUE}" "${DEEPSPEED_BIN}" --include "${GPU_INCLUDE}" \
        --master_port "${master_port}" --no_local_rank "${SCRIPT}" "${ARGS[@]}" \
        > "${artifacts_dir}/command.txt"
    printf '\n' >> "${artifacts_dir}/command.txt"

    echo "[QBI RUN] case=${case_name} batch=${batch} prompt=${prompt_len} gen=${gen_len} stride=${HS_QBI_STRIDE}"
    env HS_PROFILE=1 "HS_PROFILE_OUTPUT=${artifacts_dir}/hs_profile.json" \
        HS_COMPRESSED_ONLY_RESTORE=0 HS_ASH_FUSED_ATTN=0 HS_ANCHOR_DELTA_FUSED_ATTN=0 \
        HS_BLOCK_W4A2_FUSED_ATTN=0 "PYTHONPATH=${PYTHONPATH_VALUE}" \
        "${DEEPSPEED_BIN}" --include "${GPU_INCLUDE}" --master_port "${master_port}" \
        --no_local_rank "${SCRIPT}" "${ARGS[@]}" 2>&1 | tee "${artifacts_dir}/run.log"
    profile_summary "${artifacts_dir}"
}

run_index=0
for case_name in ${CASES}; do
    for prompt_len in ${PROMPT_SWEEP}; do
        for gen_len in ${GEN_SWEEP}; do
            for batch in ${BATCHES}; do
                run_one "${case_name}" "${batch}" "${prompt_len}" "${gen_len}" "${run_index}"
                run_index=$((run_index + 1))
            done
        done
    done
done
