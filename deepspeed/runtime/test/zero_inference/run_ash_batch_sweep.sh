#!/usr/bin/env bash
set -euo pipefail

# ASH-only batch sweep/smoke runner.
#
# Minimal ASH fused smoke:
#   ASH_CASES="ash_fused_ref" \
#   MODEL=/home/share/models/Llama-2-7b-hf \
#   QUANT_BITS=4 \
#   LOOPS=1 \
#   BATCHES="1" \
#   PROMPT_SWEEP="8" \
#   GEN_SWEEP="1" \
#   BASE_ART=third-party/DeepSpeed/deepspeed/runtime/test/zero_inference/artifact/ash_kernel_smoke \
#   ./third-party/DeepSpeed/deepspeed/runtime/test/zero_inference/run_ash_batch_sweep.sh
#
# Compare fp16 / ASH rebuild / ASH fused:
#   ASH_CASES="fp16_rebuild ash_rebuild ash_fused_ref" \
#   PROMPT_SWEEP="8 16" \
#   GEN_SWEEP="1" \
#   BATCHES="1" \
#   ./third-party/DeepSpeed/deepspeed/runtime/test/zero_inference/run_ash_batch_sweep.sh
#
# Strict ASH fused mode:
#   ASH_CASES="ash_fused_ref" \
#   HS_ASH_FUSED_STRICT=1 \
#   HS_ASH_FUSED_COMPARE=1 \
#   ./third-party/DeepSpeed/deepspeed/runtime/test/zero_inference/run_ash_batch_sweep.sh

MODEL="${MODEL:-/home/share/models/Llama-2-7b-hf}"
MODEL_TAG="${MODEL_TAG:-$(basename "${MODEL%/}")}"
CASES="${ASH_CASES:-ash_fused_ref}"
LOOPS="${LOOPS:-1}"
BATCHES="${BATCHES:-1}"
PROMPT_SWEEP="${PROMPT_SWEEP:-8}"
GEN_SWEEP="${GEN_SWEEP:-1}"
BASE_ART="${BASE_ART:-third-party/DeepSpeed/deepspeed/runtime/test/zero_inference/artifact/ash_sweep}"
OFFLOAD_BASE="${OFFLOAD_BASE:-${BASE_ART}/offload}"
QUANT_BITS="${QUANT_BITS:-4}"
QUANT_GROUP_SIZE="${QUANT_GROUP_SIZE:-64}"
GPU_INCLUDE="${GPU_INCLUDE:-localhost:0}"
MASTER_PORT_BASE="${MASTER_PORT_BASE:-30950}"
PYTHONPATH_VALUE="${PYTHONPATH:-/home/jt/hs-offload-inference/third-party/DeepSpeed:/home/jt/hs-offload-inference/third-party/transformers/src:/home/jt/hs-offload-inference/research/hs_offload/cpp_extensions/ggml_q4_cpu:/home/jt/hs-offload-inference/research/hs_offload/cpp_extensions/q4_cpu}"
SCRIPT="${SCRIPT:-third-party/DeepSpeed/deepspeed/runtime/test/zero_inference/run_hs_offload_model.py}"
DEEPSPEED_BIN="${DEEPSPEED_BIN:-deepspeed}"
PROMPT_MODE="${PROMPT_MODE:-default}"
HS_PROFILE="${HS_PROFILE:-1}"

HS_ASH_PREFIX_LAYERS="${HS_ASH_PREFIX_LAYERS:-4}"
HS_ASH_BASE_GROUP_SIZE="${HS_ASH_BASE_GROUP_SIZE:-4}"
HS_ASH_SPLIT_GROUP_SIZE="${HS_ASH_SPLIT_GROUP_SIZE:-2}"
HS_ASH_SPLIT_TOPK="${HS_ASH_SPLIT_TOPK:-2}"
HS_ASH_QUANT_GROUP_SIZE="${HS_ASH_QUANT_GROUP_SIZE:-64}"

ENABLE_CPU_Q="${ENABLE_CPU_Q:-1}"
ENABLE_RESIDENT_KV="${ENABLE_RESIDENT_KV:-1}"
CPU_OFFLOAD="${CPU_OFFLOAD:-1}"
PIN_MEMORY="${PIN_MEMORY:-1}"
CPU_Q_ASYNC_SLOTS="${CPU_Q_ASYNC_SLOTS:-2}"

mkdir -p "${BASE_ART}" "${OFFLOAD_BASE}"

ash_policy_tag() {
    printf "p%s_b%s_s%s_k%s_qg%s" \
        "${HS_ASH_PREFIX_LAYERS}" \
        "${HS_ASH_BASE_GROUP_SIZE}" \
        "${HS_ASH_SPLIT_GROUP_SIZE}" \
        "${HS_ASH_SPLIT_TOPK}" \
        "${HS_ASH_QUANT_GROUP_SIZE}"
}

ash_clean_env() {
    ASH_ENV=(
        "HS_PROFILE=${HS_PROFILE}"
        "PYTHONPATH=${PYTHONPATH_VALUE}"
        "HS_COMPRESSED_ONLY_RESTORE=0"
        "HS_ANCHOR_DELTA_FUSED_ATTN=0"
        "HS_ANCHOR_DELTA_COMPARE=0"
        "HS_ANCHOR_DELTA_COMPARE_KERNEL=0"
        "HS_ANCHOR_DELTA_COMPARE_MODEL=0"
        "HS_ANCHOR_DELTA_COMPARE_KV=0"
        "HS_ANCHOR_DELTA_STRICT=0"
        "HS_BLOCK_W4A2_FUSED_ATTN=0"
        "HS_BLOCK_W4A2_ROPE_ATTN=0"
    )
}

case_env() {
    local case_name="$1"
    ash_clean_env
    case "${case_name}" in
        fp16_rebuild|ash_rebuild)
            ASH_ENV+=(
                "HS_ASH_FUSED_ATTN=0"
                "HS_ASH_FUSED_COMPARE=0"
                "HS_ASH_FUSED_STRICT=0"
                "HS_ASH_FUSED_VERBOSE=0"
            )
            ;;
        ash_fused_ref)
            ASH_ENV+=(
                "HS_ASH_FUSED_ATTN=1"
                "HS_ASH_FUSED_COMPARE=${HS_ASH_FUSED_COMPARE:-1}"
                "HS_ASH_FUSED_STRICT=${HS_ASH_FUSED_STRICT:-0}"
                "HS_ASH_FUSED_COMPARE_ATOL=${HS_ASH_FUSED_COMPARE_ATOL:-5e-2}"
                "HS_ASH_FUSED_COMPARE_REL_L2_TOL=${HS_ASH_FUSED_COMPARE_REL_L2_TOL:-5e-3}"
                "HS_ASH_FUSED_VERBOSE=${HS_ASH_FUSED_VERBOSE:-0}"
            )
            ;;
        *)
            echo "Unsupported ASH case: ${case_name}. Expected fp16_rebuild, ash_rebuild, ash_fused_ref." >&2
            exit 2
            ;;
    esac
}

base_args() {
    local batch="$1"
    local prompt_len="$2"
    local gen_len="$3"
    local artifacts_dir="$4"
    local offload_dir="$5"

    ARGS=(
        --model "${MODEL}"
        --loops "${LOOPS}"
        --quant_bits "${QUANT_BITS}"
        --quant_group_size "${QUANT_GROUP_SIZE}"
        --hs-offload
        --hs-store-device cuda
        --hs-compressed-staging
        --prompt-mode "${PROMPT_MODE}"
        --batch-size "${batch}"
        --prompt-len "${prompt_len}"
        --gen-len "${gen_len}"
        --artifacts-dir "${artifacts_dir}"
        --offload-dir "${offload_dir}"
    )

    if [[ "${CPU_OFFLOAD}" == "1" ]]; then
        ARGS+=(--cpu-offload)
    fi
    if [[ "${PIN_MEMORY}" == "1" ]]; then
        ARGS+=(--pin-memory 1)
    fi
    if [[ "${ENABLE_RESIDENT_KV}" == "1" ]]; then
        ARGS+=(
            --resident-kv
            --resident-kv-pattern '\.self_attn\.(k_proj|v_proj)\.weight$'
        )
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

case_args() {
    local case_name="$1"
    case "${case_name}" in
        fp16_rebuild)
            ARGS+=(
                --hs-codec-name fp16
                --hs-decode-path rebuild
            )
            ;;
        ash_rebuild)
            ARGS+=(
                --hs-codec-name adaptive_shared_hidden_int4
                --hs-decode-path rebuild
                --hs-ash-prefix-layers "${HS_ASH_PREFIX_LAYERS}"
                --hs-ash-base-group-size "${HS_ASH_BASE_GROUP_SIZE}"
                --hs-ash-split-group-size "${HS_ASH_SPLIT_GROUP_SIZE}"
                --hs-ash-split-topk "${HS_ASH_SPLIT_TOPK}"
                --hs-ash-quant-group-size "${HS_ASH_QUANT_GROUP_SIZE}"
            )
            ;;
        ash_fused_ref)
            ARGS+=(
                --hs-codec-name adaptive_shared_hidden_int4
                --hs-decode-path fused-kernel
                --hs-ash-prefix-layers "${HS_ASH_PREFIX_LAYERS}"
                --hs-ash-base-group-size "${HS_ASH_BASE_GROUP_SIZE}"
                --hs-ash-split-group-size "${HS_ASH_SPLIT_GROUP_SIZE}"
                --hs-ash-split-topk "${HS_ASH_SPLIT_TOPK}"
                --hs-ash-quant-group-size "${HS_ASH_QUANT_GROUP_SIZE}"
            )
            ;;
        *)
            echo "Unsupported ASH case: ${case_name}" >&2
            exit 2
            ;;
    esac
}

print_profile_summary() {
    local artifacts_dir="$1"
    local profile=""
    if [[ -f "${artifacts_dir}/hs_profile.json" ]]; then
        profile="${artifacts_dir}/hs_profile.json"
    elif [[ -f "${artifacts_dir}/profile.json" ]]; then
        profile="${artifacts_dir}/profile.json"
    else
        echo "[ASH PROFILE] warning: no hs_profile.json/profile.json under ${artifacts_dir}"
        return 0
    fi

    python3 - "${profile}" <<'PY' || true
import json
import sys
from pathlib import Path
path = Path(sys.argv[1])
keys = [
    "ash_fused_preflight_calls",
    "ash_fused_preflight_pass",
    "ash_fused_preflight_fail",
    "ash_fused_kernel_calls",
    "ash_fused_fallback_count",
    "ash_fused_compare_count",
    "ash_fused_compare_failures",
    "ash_fused_compare_max_abs",
    "ash_fused_compare_rel_l2",
    "ash_static_blocks_encoded",
    "ash_static_storage_bytes",
    "ash_static_compression_ratio",
]
try:
    data = json.loads(path.read_text())
except Exception as exc:
    print(f"[ASH PROFILE] warning: failed to read {path}: {exc}")
    raise SystemExit(0)
if isinstance(data, dict) and "summary" in data and isinstance(data["summary"], dict):
    data = data["summary"]
print(f"[ASH PROFILE] {path}")
for key in keys:
    if key in data:
        print(f"  {key}={data[key]}")
    else:
        decode_key = f"decode_backend_{key}"
        if decode_key in data:
            print(f"  {key}={data[decode_key]}")
        else:
            print(f"  warning: missing {key}")
PY
}

run_one() {
    local case_name="$1"
    local batch="$2"
    local prompt_len="$3"
    local gen_len="$4"
    local run_index="$5"
    local master_port=$((MASTER_PORT_BASE + run_index))
    local artifacts_dir="${BASE_ART}/${case_name}/b${batch}_p${prompt_len}_g${gen_len}"
    local offload_dir="${OFFLOAD_BASE}/${case_name}/b${batch}_p${prompt_len}_g${gen_len}"
    local log="${artifacts_dir}/run.log"
    local policy
    policy="$(ash_policy_tag)"

    rm -rf "${artifacts_dir}" "${offload_dir}"
    mkdir -p "${artifacts_dir}" "${offload_dir}"

    case_env "${case_name}"
    ASH_ENV+=("HS_PROFILE_OUTPUT=${artifacts_dir}/hs_profile.json")
    base_args "${batch}" "${prompt_len}" "${gen_len}" "${artifacts_dir}" "${offload_dir}"
    case_args "${case_name}"

    echo "======================================================================"
    echo "[ASH RUN] case=${case_name} batch=${batch} prompt=${prompt_len} gen=${gen_len}"
    echo "model=${MODEL}"
    echo "model_tag=${MODEL_TAG}"
    echo "quant_bits=${QUANT_BITS} quant_group_size=${QUANT_GROUP_SIZE}"
    echo "ash_policy=${policy}"
    echo "artifacts=${artifacts_dir}"
    echo "offload=${offload_dir}"
    echo "log=${log}"
    echo "gpu_include=${GPU_INCLUDE} master_port=${master_port}"
    echo "======================================================================"

    (
        set -x
        env "${ASH_ENV[@]}" \
            "${DEEPSPEED_BIN}" \
            --include "${GPU_INCLUDE}" \
            --master_port "${master_port}" \
            --no_local_rank \
            "${SCRIPT}" \
            "${ARGS[@]}"
    ) 2>&1 | tee "${log}"

    print_profile_summary "${artifacts_dir}"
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
