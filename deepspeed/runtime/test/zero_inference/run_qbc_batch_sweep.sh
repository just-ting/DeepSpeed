#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../hs_offload/scripts/_ashcache_paths.sh
source "${SCRIPT_DIR}/../../hs_offload/scripts/_ashcache_paths.sh"

# QBC (Boundary LERP + update curvature) batch sweep/smoke runner.
#
# Minimal smoke:
#   QBC_CASES="fp16_rebuild qbc_fp16_g4_single" MODEL=/home/share/models/Llama-2-7b-hf \
#   BATCHES="1" PROMPT_SWEEP="8" GEN_SWEEP="1" LOOPS=1 \
#   bash third-party/DeepSpeed/deepspeed/runtime/test/zero_inference/run_qbc_batch_sweep.sh

MODEL="${MODEL:-/home/share/models/Llama-2-7b-hf}"
CASES="${QBC_CASES:-qbc_fp16_g4_single}"
LOOPS="${LOOPS:-1}"
BATCHES="${BATCHES:-1}"
PROMPT_SWEEP="${PROMPT_SWEEP:-8}"
GEN_SWEEP="${GEN_SWEEP:-1}"
BASE_ART="${BASE_ART:-third-party/DeepSpeed/deepspeed/runtime/test/zero_inference/artifact/qbc_sweep}"
OFFLOAD_BASE="${OFFLOAD_BASE:-${BASE_ART}/offload}"
QUANT_BITS="${QUANT_BITS:-4}"
QUANT_GROUP_SIZE="${QUANT_GROUP_SIZE:-64}"
HS_QBC_QUANT_GROUP_SIZE="${HS_QBC_QUANT_GROUP_SIZE:-64}"
HS_QBC_PREFIX_LAYERS="${HS_QBC_PREFIX_LAYERS:-0}"
HS_QBC_INT4_BACKEND="${HS_QBC_INT4_BACKEND:-deepspeed_group_asym}"
GPU_INCLUDE="${GPU_INCLUDE:-localhost:0}"
MASTER_PORT_BASE="${MASTER_PORT_BASE:-31150}"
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
print(f"[QBC PROFILE] {p}")
for key in (
    "qbc_storage_bytes",
    "qbc_input_hidden_bytes",
    "qbc_compression_ratio",
    "qbc_blocks_encoded",
    "qbc_cache_group_size",
    "qbc_cache_scheme",
    "qbc_cache_split",
    "qbc_int4_backend",
    "qbc_prefix_layers",
    "qbc_exact_prefix_count",
    "qbc_exact_prefix_layer_ids",
    "qbc_exact_prefix_layer_ids_1idx",
    "qbc_anchor_layer_ids",
    "qbc_anchor_layer_ids_1idx",
    "qbc_segment_count",
    "qbc_segment_specs",
    "qbc_anchor_count",
    "qbc_curvature_count",
    "qbc_decode_layer_calls",
    "qbc_total_compare_count",
    "qbc_total_rel_l2",
    "qbc_total_cosine",
    "qbc_anchor_quant_compare_count",
    "qbc_anchor_quant_rel_l2",
    "qbc_active_fp16_tail_bytes",
    "qbc_active_fp16_tail_tokens",
    "qbc_encoded_prefix_tokens",
):
    if key in d:
        print(f"  {key}={d[key]}")
PY
}

add_qbc_args() {
    local codec="$1" group_size="$2" scheme="$3" split="$4"
    ARGS+=(
        --hs-codec-name "${codec}"
        --hs-qbc-group-size "${group_size}"
        --hs-qbc-scheme "${scheme}"
        --hs-qbc-split "${split}"
        --hs-qbc-quant-group-size "${HS_QBC_QUANT_GROUP_SIZE}"
        --hs-qbc-prefix-layers "${HS_QBC_PREFIX_LAYERS}"
        --hs-qbc-int4-backend "${HS_QBC_INT4_BACKEND}"
    )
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
        qbc_fp16_g4_single) add_qbc_args qbc_fp16 4 single 0 ;;
        qbc_fp16_g6_single) add_qbc_args qbc_fp16 6 single 0 ;;
        qbc_fp16_g8_single) add_qbc_args qbc_fp16 8 single 0 ;;
        qbc_fp16_g8_two_s3) add_qbc_args qbc_fp16 8 two_segment 3 ;;
        qbc_fp16_g8_two_s4) add_qbc_args qbc_fp16 8 two_segment 4 ;;
        qbc_fp16_g8_mid_s3) add_qbc_args qbc_fp16 8 middle_two_segment 3 ;;
        qbc_fp16_g8_mid_s4) add_qbc_args qbc_fp16 8 middle_two_segment 4 ;;
        qbc_int4_g4_single) add_qbc_args qbc_int4 4 single 0 ;;
        qbc_int4_g6_single) add_qbc_args qbc_int4 6 single 0 ;;
        qbc_int4_g8_single) add_qbc_args qbc_int4 8 single 0 ;;
        qbc_int4_g8_two_s3) add_qbc_args qbc_int4 8 two_segment 3 ;;
        qbc_int4_g8_two_s4) add_qbc_args qbc_int4 8 two_segment 4 ;;
        qbc_int4_g8_mid_s3) add_qbc_args qbc_int4 8 middle_two_segment 3 ;;
        qbc_int4_g8_mid_s4) add_qbc_args qbc_int4 8 middle_two_segment 4 ;;
        *)
            echo "Unsupported QBC case: ${case_name}." >&2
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

    echo "[QBC RUN] case=${case_name} batch=${batch} prompt=${prompt_len} gen=${gen_len} qg=${HS_QBC_QUANT_GROUP_SIZE} prefix=${HS_QBC_PREFIX_LAYERS} int4_backend=${HS_QBC_INT4_BACKEND}"
    env HS_PROFILE=1 "HS_PROFILE_OUTPUT=${artifacts_dir}/hs_profile.json" \
        HS_COMPRESSED_ONLY_RESTORE=0 HS_ASH_FUSED_ATTN=0 HS_ANCHOR_DELTA_FUSED_ATTN=0 \
        HS_BLOCK_W4A2_FUSED_ATTN=0 HS_BLOCK_W4A2_ROPE_ATTN=0 "PYTHONPATH=${PYTHONPATH_VALUE}" \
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
