#!/usr/bin/env bash
set -euo pipefail

# QBCLERP latency/profiling sweep runner.
#
# Fast QBCLERP smoke latency:
#   HS_BENCH_MODES="qbclerp" \
#   HS_MODELS="Llama-2-7b-hf" \
#   HS_PROMPT_LENS="512" \
#   HS_GEN_LENS="16" \
#   HS_BATCH_SIZES="1" \
#   HS_WARMUP_ITERS=1 \
#   HS_BENCH_ITERS=1 \
#   HS_QBCLERP_STRIDES="3" \
#   HS_QBCLERP_PREFIX_LAYERS_LIST="4" \
#   HS_QBCLERP_QUANT_GROUP_SIZES="32" \
#   HS_DECODE_PATHS="rebuild" \
#   HS_COMPARE=1 \
#   bash third-party/DeepSpeed/deepspeed/runtime/test/zero_inference/run_qbclerp_batch_sweep.sh
#
# Enable runtime rel-L2 max anchor selection through env:
#   HS_QBCLERP_RUNTIME_REL_L2=1 \
#   HS_QBCLERP_RUNTIME_N=5 \
#   HS_QBCLERP_RUNTIME_FORCE_PREFIX=3 \
#   bash third-party/DeepSpeed/deepspeed/runtime/test/zero_inference/run_qbclerp_batch_sweep.sh
#
# Compare QBCLERP rebuild vs future fused kernel:
#   HS_BENCH_MODES="qbclerp" \
#   HS_MODELS="Llama-2-7b-hf" \
#   HS_PROMPT_LENS="1024 2048" \
#   HS_GEN_LENS="128" \
#   HS_BATCH_SIZES="1" \
#   HS_QBCLERP_STRIDES="3 7" \
#   HS_QBCLERP_PREFIX_LAYERS_LIST="4" \
#   HS_QBCLERP_QUANT_GROUP_SIZES="32" \
#   HS_DECODE_PATHS="rebuild fused_kv" \
#   HS_OUTPUT_SUBDIR="qbclerp_kernel_compare" \
#   bash third-party/DeepSpeed/deepspeed/runtime/test/zero_inference/run_qbclerp_batch_sweep.sh
#
# Compare QBCLERP against KV offload baselines:
#   HS_BENCH_MODES="qbclerp ds_kv_cpu_attn kv_gpu_attn" \
#   HS_MODELS="Llama-2-7b-hf opt-6.7b" \
#   HS_PROMPT_LENS="1024 2048" \
#   HS_GEN_LENS="128" \
#   HS_BATCH_SIZES="1" \
#   HS_QBCLERP_STRIDES="3" \
#   HS_QBCLERP_PREFIX_LAYERS_LIST="4" \
#   HS_QBCLERP_QUANT_GROUP_SIZES="32" \
#   HS_DECODE_PATHS="rebuild" \
#   HS_OUTPUT_SUBDIR="qbclerp_vs_kv_baselines" \
#   bash third-party/DeepSpeed/deepspeed/runtime/test/zero_inference/run_qbclerp_batch_sweep.sh

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DEEPSPEED_ROOT="$(cd -- "${SCRIPT_DIR}/../../../.." && pwd)"
SUPERPROJECT_ROOT="$(git -C "${DEEPSPEED_ROOT}" rev-parse --show-superproject-working-tree 2>/dev/null || true)"
ASHCACHE_ROOT="${ASHCACHE_ROOT:-${SUPERPROJECT_ROOT:-$(cd -- "${DEEPSPEED_ROOT}/../.." && pwd)}}"
MODEL_ROOT="${HS_MODEL_ROOT:-${ASH_MODEL_ROOT:-/home/share/models}}"

SCRIPT="${SCRIPT:-${ASHCACHE_ROOT}/third-party/DeepSpeed/deepspeed/runtime/test/zero_inference/run_hs_offload_model.py}"
DEEPSPEED_BIN="${DEEPSPEED_BIN:-deepspeed}"
HS_USE_CONDA="${HS_USE_CONDA:-1}"
HS_CONDA_ENV="${HS_CONDA_ENV:-deepspeed_v1}"
HS_LOCAL_RANK="${HS_LOCAL_RANK:-1}"
GPU_INCLUDE="${GPU_INCLUDE:-localhost:${HS_LOCAL_RANK}}"
HS_MASTER_PORT_BASE="${HS_MASTER_PORT_BASE:-30600}"
PYTHONPATH_VALUE="${ASHCACHE_ROOT}/third-party/DeepSpeed:${ASHCACHE_ROOT}/third-party/transformers/src:${ASHCACHE_ROOT}/third-party/lm-evaluation-harness:${ASHCACHE_ROOT}/research/hs_offload/cpp_extensions/ggml_q4_cpu:${ASHCACHE_ROOT}/research/hs_offload/cpp_extensions/q4_cpu${PYTHONPATH:+:${PYTHONPATH}}"

HS_BENCH_MODES="${HS_BENCH_MODES:-qbclerp}"
HS_MODELS="${HS_MODELS:-Llama-2-7b-hf opt-6.7b}"
HS_PROMPT_LENS="${HS_PROMPT_LENS:-32 64 128 256 1024 2048 4096 8192}"
HS_GEN_LENS="${HS_GEN_LENS:-128}"
HS_BATCH_SIZES="${HS_BATCH_SIZES:-1 2 4 8 16 32 64 128}"
HS_WARMUP_ITERS="${HS_WARMUP_ITERS:-2}"
HS_BENCH_ITERS="${HS_BENCH_ITERS:-3}"

if [[ -n "${HS_QBCLERP_GROUP_SIZES:-}" && -z "${HS_QBCLERP_STRIDES:-}" ]]; then
    HS_QBCLERP_STRIDES=""
    for group_size in ${HS_QBCLERP_GROUP_SIZES}; do
        if ! [[ "${group_size}" =~ ^[0-9]+$ ]] || (( group_size < 2 )); then
            echo "Invalid HS_QBCLERP_GROUP_SIZES entry: ${group_size}; expected integer >= 2." >&2
            exit 2
        fi
        HS_QBCLERP_STRIDES+="$((group_size - 1)) "
    done
else
    HS_QBCLERP_STRIDES="${HS_QBCLERP_STRIDES:-3}"
fi
HS_QBCLERP_PREFIX_LAYERS_LIST="${HS_QBCLERP_PREFIX_LAYERS_LIST:-4}"
HS_QBCLERP_QUANT_GROUP_SIZES="${HS_QBCLERP_QUANT_GROUP_SIZES:-32}"
HS_QBCLERP_BLOCK_TOKENS="${HS_QBCLERP_BLOCK_TOKENS:-64}"

HS_DECODE_PATHS="${HS_DECODE_PATHS:-rebuild}"
HS_PROFILE="${HS_PROFILE:-1}"
HS_COMPARE="${HS_COMPARE:-0}"
HS_QBCLERP_COMPARE="${HS_QBCLERP_COMPARE:-${HS_COMPARE}}"
HS_QBCLERP_TIMING="${HS_QBCLERP_TIMING:-0}"
HS_QBCLERP_RUNTIME_REL_L2="${HS_QBCLERP_RUNTIME_REL_L2:-${HS_QBCLERP_RUNTIME_CURVATURE:-0}}"
HS_QBCLERP_RUNTIME_N="${HS_QBCLERP_RUNTIME_N:-5}"
HS_QBCLERP_RUNTIME_BUDGET_PCT="${HS_QBCLERP_RUNTIME_BUDGET_PCT:-70}"
HS_QBCLERP_RUNTIME_OUTLIER_PCT="${HS_QBCLERP_RUNTIME_OUTLIER_PCT:-99}"
HS_QBCLERP_RUNTIME_FORCE_PREFIX="${HS_QBCLERP_RUNTIME_FORCE_PREFIX:-0}"
HS_QBCLERP_RUNTIME_SAMPLE_TOKENS="${HS_QBCLERP_RUNTIME_SAMPLE_TOKENS:-0}"
HS_QBCLERP_CALIBRATION_SAMPLE_TOKENS="${HS_QBCLERP_CALIBRATION_SAMPLE_TOKENS:-0}"
HS_NSYS="${HS_NSYS:-${NSYS:-0}}"
HS_NSYS_BIN="${HS_NSYS_BIN:-${NSYS_BIN:-/usr/local/cuda/bin/nsys}}"
HS_NSYS_TRACE="${HS_NSYS_TRACE:-cuda,nvtx,osrt}"
HS_NSYS_SAMPLE="${HS_NSYS_SAMPLE:-none}"
HS_NSYS_CPUCTXSW="${HS_NSYS_CPUCTXSW:-none}"
HS_PROFILE_LAST_DECODE_STEPS="${HS_PROFILE_LAST_DECODE_STEPS:-${PROFILE_LAST_DECODE_STEPS:-0}}"

HS_COMPRESSED_STAGINGS="${HS_COMPRESSED_STAGINGS:-0}"
HS_DECODE_PREFETCH_OVERLAPS="${HS_DECODE_PREFETCH_OVERLAPS:-0}"
HS_PAST_DECOMPRESS_SUBMIT="${HS_PAST_DECOMPRESS_SUBMIT:-layer_restore}"
HS_PAST_KV_SUBMIT="${HS_PAST_KV_SUBMIT:-layer_restore}"
HS_PAST_KV_NONRESIDENT="${HS_PAST_KV_NONRESIDENT:-0}"
HS_PAST_KV_NONRESIDENT_ASYNC_SUBMIT="${HS_PAST_KV_NONRESIDENT_ASYNC_SUBMIT:-1}"
HS_PAST_KV_NONRESIDENT_WORKERS="${HS_PAST_KV_NONRESIDENT_WORKERS:-1}"
HS_PAST_KV_NONRESIDENT_ENQUEUE_TIMEOUT_MS="${HS_PAST_KV_NONRESIDENT_ENQUEUE_TIMEOUT_MS:-0}"
HS_PAST_KV_RESTORE_ASYNC_SUBMIT="${HS_PAST_KV_RESTORE_ASYNC_SUBMIT:-0}"
HS_PAST_KV_RESTORE_WORKERS="${HS_PAST_KV_RESTORE_WORKERS:-1}"
HS_PAST_KV_RESTORE_ENQUEUE_TIMEOUT_MS="${HS_PAST_KV_RESTORE_ENQUEUE_TIMEOUT_MS:-0}"
HS_PAST_KV_CHUNK_TOKENS="${HS_PAST_KV_CHUNK_TOKENS:-0}"
HS_ASYNC_HIDDEN_OFFLOADS="${HS_ASYNC_HIDDEN_OFFLOADS:-0}"
HS_ASYNC_COMPRESSIONS="${HS_ASYNC_COMPRESSIONS:-0}"
HS_DEVICE="${HS_DEVICE:-cuda}"

HS_CPU_OFFLOADS="${HS_CPU_OFFLOADS:-1}"
HS_PIN_MEMORYS="${HS_PIN_MEMORYS:-1}"
HS_CPU_QS="${HS_CPU_QS:-${CPU_Q:-0}}"
HS_CPU_Q_ASYNCS="${HS_CPU_Q_ASYNCS:-${CPU_Q_ASYNC:-0}}"
HS_CPU_Q_ASYNC_SLOTS="${HS_CPU_Q_ASYNC_SLOTS:-${CPU_Q_ASYNC_SLOTS:-2}}"
HS_RESIDENT_KVS="${HS_RESIDENT_KVS:-${WKV_RESIDENT:-1}}"

HS_WEIGHT_QUANT_BITS="${HS_WEIGHT_QUANT_BITS:-4}"
HS_WEIGHT_GROUP_SIZE="${HS_WEIGHT_GROUP_SIZE:-64}"
PROMPT_MODE="${PROMPT_MODE:-default}"

HS_BASE_OUTPUT_DIR="${HS_BASE_OUTPUT_DIR:-${ASHCACHE_ROOT}/runs/latency}"
HS_OUTPUT_SUBDIR="${HS_OUTPUT_SUBDIR:-qbclerp_latency_sweep}"
HS_DRY_RUN="${HS_DRY_RUN:-0}"
HS_CONTINUE_ON_ERROR="${HS_CONTINUE_ON_ERROR:-0}"

FAILED_CASES=()
RUN_INDEX=0

is_uint() {
    [[ "${1}" =~ ^[0-9]+$ ]]
}

require_uint_ge() {
    local name="$1" value="$2" min_value="$3"
    if ! is_uint "${value}" || (( value < min_value )); then
        echo "Invalid ${name}=${value}; expected integer >= ${min_value}." >&2
        exit 2
    fi
}

require_bool() {
    local name="$1" value="$2"
    case "${value}" in
        0|1) ;;
        *)
            echo "Invalid ${name}=${value}; expected 0 or 1." >&2
            exit 2
            ;;
    esac
}

require_enum() {
    local name="$1" value="$2" valid_values="$3"
    for v in ${valid_values}; do
        if [[ "${value}" == "${v}" ]]; then
            return 0
        fi
    done
    echo "Invalid ${name}=${value}; expected one of: ${valid_values}." >&2
    exit 2
}

validate_decode_path() {
    case "$1" in
        rebuild|fused_kv|fused_attn|rebuild_vdelayed) ;;
        *)
            echo "Invalid decode path: $1; expected rebuild, fused_kv, fused_attn, or rebuild_vdelayed." >&2
            exit 2
            ;;
    esac
}

# Maps the sweep's external decode_path name to the --hs-decode-path value
# run_hs_offload_model.py / runtime.py expect. Echoes "" for anything not
# wired up for qbclerp dispatch (e.g. fused_kv), which callers treat as
# unsupported.
qbclerp_runner_decode_path() {
    case "$1" in
        rebuild) echo "rebuild" ;;
        fused_attn) echo "fused-kernel" ;;
        rebuild_vdelayed) echo "rebuild_vdelayed" ;;
        *) echo "" ;;
    esac
}

canonical_mode() {
    case "$1" in
        qbclerp) echo "qbclerp" ;;
        ds_kv_offload_cpu_attn|ds_kv_cpu_attn) echo "ds_kv_offload_cpu_attn" ;;
        kv_offload_gpu_attn) echo "kv_offload_gpu_attn" ;;
        kv_gpu_attn) echo "kv_gpu_attn" ;;
        *)
            echo "Invalid bench mode: $1; expected qbclerp, ds_kv_offload_cpu_attn, kv_offload_gpu_attn, or kv_gpu_attn." >&2
            exit 2
            ;;
    esac
}

model_path_for() {
    case "$1" in
        Llama-2-7b-hf|Llama-2-13b-hf|Llama-2-70b-hf|opt-6.7b|opt-30b)
            echo "${MODEL_ROOT}/$1"
            ;;
        *) echo "$1" ;;
    esac
}

model_tag_for() {
    local raw
    raw="$(basename "${1%/}")"
    printf "%s" "${raw//[^A-Za-z0-9._-]/_}"
}

tag_number_for_case() {
    local value="${1//./p}"
    printf "%s" "${value}"
}

qbclerp_runtime_case_suffix() {
    if (( HS_QBCLERP_CALIBRATION_SAMPLE_TOKENS > 0 )); then
        printf "_calrl2_n%s_bp%s_op%s_fp%s_st%s" \
            "$(tag_number_for_case "${HS_QBCLERP_RUNTIME_N}")" \
            "$(tag_number_for_case "${HS_QBCLERP_RUNTIME_BUDGET_PCT}")" \
            "$(tag_number_for_case "${HS_QBCLERP_RUNTIME_OUTLIER_PCT}")" \
            "$(tag_number_for_case "${HS_QBCLERP_RUNTIME_FORCE_PREFIX}")" \
            "$(tag_number_for_case "${HS_QBCLERP_CALIBRATION_SAMPLE_TOKENS}")"
        return 0
    fi
    if [[ "${HS_QBCLERP_RUNTIME_REL_L2}" != "1" ]]; then
        printf ""
        return 0
    fi
    printf "_rl2max_n%s_bp%s_op%s_fp%s_st%s" \
        "$(tag_number_for_case "${HS_QBCLERP_RUNTIME_N}")" \
        "$(tag_number_for_case "${HS_QBCLERP_RUNTIME_BUDGET_PCT}")" \
        "$(tag_number_for_case "${HS_QBCLERP_RUNTIME_OUTLIER_PCT}")" \
        "$(tag_number_for_case "${HS_QBCLERP_RUNTIME_FORCE_PREFIX}")" \
        "$(tag_number_for_case "${HS_QBCLERP_RUNTIME_SAMPLE_TOKENS}")"
}

append_hs_bool_flag() {
    local flag="$1" enabled="$2"
    if [[ "${enabled}" == "1" ]]; then
        ARGS+=("${flag}")
    else
        ARGS+=("--no-${flag#--}")
    fi
}

append_cpu_q_args() {
    local cpu_q="$1" cpu_q_async="$2"
    if [[ "${cpu_q}" == "1" ]]; then
        ARGS+=(
            --cpu-q
            --cpu-q-compute-dtype fp16
            --cpu-q-kernel ggml_q4_0
            --cpu-q-pattern '\.self_attn\.q_proj\.weight$'
            --cpu-q-strict-int4
        )
        if [[ "${cpu_q_async}" == "1" ]]; then
            ARGS+=(--cpu-q-async --cpu-q-async-slots "${HS_CPU_Q_ASYNC_SLOTS}")
        fi
    fi
}

append_weight_offload_args() {
    local cpu_offload="$1" pin_memory="$2"
    if [[ "${cpu_offload}" == "1" ]]; then
        ARGS+=(--cpu-offload)
        if [[ "${pin_memory}" == "1" ]]; then
            ARGS+=(--pin-memory 1)
        fi
    fi
}

append_resident_kv_args() {
    local resident_kv="$1"
    if [[ "${resident_kv}" == "1" ]]; then
        ARGS+=(
            --resident-kv
            --resident-kv-pattern '\.self_attn\.(k_proj|v_proj)\.weight$'
        )
    fi
}

build_base_args() {
    local model_path="$1" bench_iters="$2" batch_size="$3" prompt_len="$4" gen_len="$5"
    local case_output_dir="$6" offload_dir="$7"
    ARGS=(
        --model "${model_path}"
        --loops "${bench_iters}"
        --quant_bits "${HS_WEIGHT_QUANT_BITS}"
        --quant_group_size "${HS_WEIGHT_GROUP_SIZE}"
        --prompt-mode "${PROMPT_MODE}"
        --batch-size "${batch_size}"
        --prompt-len "${prompt_len}"
        --gen-len "${gen_len}"
        --artifacts-dir "${case_output_dir}"
        --offload-dir "${offload_dir}"
        --task-name qbclerp_latency_sweep
    )
    if (( HS_PROFILE_LAST_DECODE_STEPS > 0 )); then
        ARGS+=(--profile-last-decode-steps "${HS_PROFILE_LAST_DECODE_STEPS}")
    fi
}

build_launcher_cmd() {
    LAUNCHER=()
    if [[ "${HS_USE_CONDA}" == "1" ]]; then
        LAUNCHER+=(conda run -n "${HS_CONDA_ENV}")
    fi
    LAUNCHER+=(
        "${DEEPSPEED_BIN}"
        --include "${GPU_INCLUDE}"
        --master_port "${MASTER_PORT}"
        --no_local_rank
        "${SCRIPT}"
    )
}

build_env() {
    local raw_profile_path="$1"
    # compressed_only_restore/qbclerp_fused_strict/qbclerp_vdelayed_strict
    # default to "0" so existing call sites (rebuild, kv baselines) are
    # unaffected. fused_attn dispatch passes compressed_only_restore=1 (the
    # fused kernel needs a QBCLERPPastView, not a rematerialized hidden
    # state) and qbclerp_fused_strict=1. rebuild_vdelayed dispatch keeps
    # compressed_only_restore=0 (it hybridizes with rebuild's own full hidden
    # restore) but passes qbclerp_vdelayed_strict=1. Both *_strict flags make
    # any fallback-to-rebuild inside the runtime raise instead of silently
    # recording rebuild's numbers under the requested decode_path (see
    # _qbclerp_fused_route_fallback / _qbclerp_vdelayed_route_fallback in
    # runtime.py).
    local compressed_only_restore="${2:-0}"
    local qbclerp_fused_strict="${3:-0}"
    local qbclerp_vdelayed_strict="${4:-0}"
    local qbclerp_calibration_sample_tokens="${5:-${HS_QBCLERP_CALIBRATION_SAMPLE_TOKENS}}"
    RUN_ENV=(
        "HS_PROFILE=${HS_PROFILE}"
        "HS_PROFILE_OUTPUT=${raw_profile_path}"
        "HS_COMPARE=${HS_COMPARE}"
        "HS_QBCLERP_COMPARE=${HS_QBCLERP_COMPARE}"
        "HS_QBCLERP_TIMING=${HS_QBCLERP_TIMING}"
        "HS_QBCLERP_RUNTIME_REL_L2=${HS_QBCLERP_RUNTIME_REL_L2}"
        "HS_QBCLERP_RUNTIME_CURVATURE=${HS_QBCLERP_RUNTIME_REL_L2}"
        "HS_QBCLERP_RUNTIME_N=${HS_QBCLERP_RUNTIME_N}"
        "HS_QBCLERP_RUNTIME_BUDGET_PCT=${HS_QBCLERP_RUNTIME_BUDGET_PCT}"
        "HS_QBCLERP_RUNTIME_OUTLIER_PCT=${HS_QBCLERP_RUNTIME_OUTLIER_PCT}"
        "HS_QBCLERP_RUNTIME_FORCE_PREFIX=${HS_QBCLERP_RUNTIME_FORCE_PREFIX}"
        "HS_QBCLERP_RUNTIME_SAMPLE_TOKENS=${HS_QBCLERP_RUNTIME_SAMPLE_TOKENS}"
        "HS_QBCLERP_CALIBRATION_SAMPLE_TOKENS=${qbclerp_calibration_sample_tokens}"
        "HS_COMPRESSED_ONLY_RESTORE=${compressed_only_restore}"
        "HS_QBCLERP_FUSED_STRICT=${qbclerp_fused_strict}"
        "HS_QBCLERP_VDELAYED_STRICT=${qbclerp_vdelayed_strict}"
        "HS_PAST_DECOMPRESS_SUBMIT=${HS_PAST_DECOMPRESS_SUBMIT}"
        "HS_PAST_KV_SUBMIT=${HS_PAST_KV_SUBMIT}"
        "HS_PAST_KV_NONRESIDENT=${HS_PAST_KV_NONRESIDENT}"
        "HS_PAST_KV_NONRESIDENT_ASYNC_SUBMIT=${HS_PAST_KV_NONRESIDENT_ASYNC_SUBMIT}"
        "HS_PAST_KV_NONRESIDENT_WORKERS=${HS_PAST_KV_NONRESIDENT_WORKERS}"
        "HS_PAST_KV_NONRESIDENT_ENQUEUE_TIMEOUT_MS=${HS_PAST_KV_NONRESIDENT_ENQUEUE_TIMEOUT_MS}"
        "HS_PAST_KV_RESTORE_ASYNC_SUBMIT=${HS_PAST_KV_RESTORE_ASYNC_SUBMIT}"
        "HS_PAST_KV_RESTORE_WORKERS=${HS_PAST_KV_RESTORE_WORKERS}"
        "HS_PAST_KV_RESTORE_ENQUEUE_TIMEOUT_MS=${HS_PAST_KV_RESTORE_ENQUEUE_TIMEOUT_MS}"
        "HS_PAST_KV_CHUNK_TOKENS=${HS_PAST_KV_CHUNK_TOKENS}"
        "HS_ASH_FUSED_ATTN=0"
        "HS_ANCHOR_DELTA_FUSED_ATTN=0"
        "HS_BLOCK_W4A2_FUSED_ATTN=0"
        "HS_BLOCK_W4A2_ROPE_ATTN=0"
        "PYTHONPATH=${PYTHONPATH_VALUE}"
    )
    if [[ "${HS_NSYS}" == "1" ]]; then
        RUN_ENV+=(
            "DS_ZERO_NVTX=1"
            "DEEPSPEED_ZERO_NVTX=1"
            "HS_NVTX=1"
        )
    fi
}

shell_quote_cmd() {
    printf '%q ' "$@"
    printf '\n'
}

build_nsys_runner() {
    local trace_basename="$1"
    NSYS_RUNNER=()
    if [[ "${HS_NSYS}" == "1" ]]; then
        NSYS_RUNNER=(
            "${HS_NSYS_BIN}" profile
            --force-overwrite=true
            --trace="${HS_NSYS_TRACE}"
            --sample="${HS_NSYS_SAMPLE}"
            --cpuctxsw="${HS_NSYS_CPUCTXSW}"
            -o "${trace_basename}"
        )
        if (( HS_PROFILE_LAST_DECODE_STEPS > 0 )); then
            NSYS_RUNNER+=(--capture-range=cudaProfilerApi --capture-range-end=stop)
        fi
    fi
}

postprocess_nsys_trace() {
    local case_output_dir="$1"
    local trace_basename="${case_output_dir}/trace"
    local trace_rep="${trace_basename}.nsys-rep"
    local trace_sqlite="${case_output_dir}/trace.sqlite"
    local trace_summary="${case_output_dir}/trace_summary.json"
    local trace_summary_parser="research/parsers/extract_trace_sqlite_summary.py"

    if [[ "${HS_NSYS}" != "1" ]]; then
        return 0
    fi
    if [[ ! -f "${trace_rep}" ]]; then
        echo "[nsys][error] missing nsys report: ${trace_rep}" >&2
        return 90
    fi

    "${HS_NSYS_BIN}" export \
        --force-overwrite=true \
        --type sqlite \
        --output "${trace_sqlite}" \
        "${trace_rep}"

    if [[ ! -f "${trace_sqlite}" ]]; then
        echo "[nsys][error] missing sqlite export: ${trace_sqlite}" >&2
        return 91
    fi

    if [[ -f "${trace_summary_parser}" ]]; then
        python3 "${trace_summary_parser}" "${trace_sqlite}" --output "${trace_summary}"
        if [[ ! -f "${trace_summary}" ]]; then
            echo "[nsys][error] missing trace summary: ${trace_summary}" >&2
            return 92
        fi
    else
        echo "[nsys][warn] missing trace summary parser: ${trace_summary_parser}" >&2
    fi
}

write_case_metadata() {
    local metadata_path="$1"
    META_BENCH_MODE="${META_BENCH_MODE}" \
    META_MODEL="${META_MODEL}" \
    META_MODEL_PATH="${META_MODEL_PATH}" \
    META_CASE_NAME="${META_CASE_NAME}" \
    META_PROMPT_LEN="${META_PROMPT_LEN}" \
    META_GEN_LEN="${META_GEN_LEN}" \
    META_BATCH_SIZE="${META_BATCH_SIZE}" \
    META_WARMUP_ITERS="${META_WARMUP_ITERS}" \
    META_BENCH_ITERS="${META_BENCH_ITERS}" \
    META_REQUESTED_DECODE_PATH="${META_REQUESTED_DECODE_PATH}" \
    META_ACTUAL_DECODE_PATH="${META_ACTUAL_DECODE_PATH}" \
    META_FALLBACK_REASON="${META_FALLBACK_REASON:-}" \
    META_CPU_OFFLOAD="${META_CPU_OFFLOAD}" \
    META_PIN_MEMORY="${META_PIN_MEMORY}" \
    META_CPU_Q="${META_CPU_Q}" \
    META_CPU_Q_ASYNC="${META_CPU_Q_ASYNC}" \
    META_ASYNC_HIDDEN_OFFLOAD="${META_ASYNC_HIDDEN_OFFLOAD}" \
    META_ASYNC_COMPRESSION="${META_ASYNC_COMPRESSION}" \
    META_COMPRESSED_STAGING="${META_COMPRESSED_STAGING}" \
    META_DECODE_PREFETCH_OVERLAP="${META_DECODE_PREFETCH_OVERLAP}" \
    META_PAST_DECOMPRESS_SUBMIT="${META_PAST_DECOMPRESS_SUBMIT}" \
    META_PAST_KV_SUBMIT="${META_PAST_KV_SUBMIT}" \
    META_PAST_KV_NONRESIDENT="${META_PAST_KV_NONRESIDENT}" \
    META_PAST_KV_RESTORE_ASYNC_SUBMIT="${META_PAST_KV_RESTORE_ASYNC_SUBMIT}" \
    META_PAST_KV_RESTORE_WORKERS="${META_PAST_KV_RESTORE_WORKERS}" \
    META_PAST_KV_RESTORE_ENQUEUE_TIMEOUT_MS="${META_PAST_KV_RESTORE_ENQUEUE_TIMEOUT_MS}" \
    META_PAST_KV_CHUNK_TOKENS="${META_PAST_KV_CHUNK_TOKENS}" \
    META_RESIDENT_KV="${META_RESIDENT_KV}" \
    META_WEIGHT_QUANT_BITS="${META_WEIGHT_QUANT_BITS}" \
    META_WEIGHT_GROUP_SIZE="${META_WEIGHT_GROUP_SIZE}" \
    META_NSYS="${HS_NSYS}" \
    META_PROFILE_LAST_DECODE_STEPS="${HS_PROFILE_LAST_DECODE_STEPS}" \
    META_HS_CODEC_NAME="${META_HS_CODEC_NAME:-}" \
    META_QBCLERP_STRIDE="${META_QBCLERP_STRIDE:-}" \
    META_QBCLERP_PREFIX_LAYERS="${META_QBCLERP_PREFIX_LAYERS:-}" \
    META_QBCLERP_QUANT_GROUP_SIZE="${META_QBCLERP_QUANT_GROUP_SIZE:-}" \
    META_QBCLERP_BLOCK_TOKENS="${META_QBCLERP_BLOCK_TOKENS:-}" \
    META_QBCLERP_RUNTIME_REL_L2="${META_QBCLERP_RUNTIME_REL_L2:-0}" \
    META_QBCLERP_RUNTIME_N="${META_QBCLERP_RUNTIME_N:-}" \
    META_QBCLERP_RUNTIME_BUDGET_PCT="${META_QBCLERP_RUNTIME_BUDGET_PCT:-}" \
    META_QBCLERP_RUNTIME_OUTLIER_PCT="${META_QBCLERP_RUNTIME_OUTLIER_PCT:-}" \
    META_QBCLERP_RUNTIME_FORCE_PREFIX="${META_QBCLERP_RUNTIME_FORCE_PREFIX:-}" \
    META_QBCLERP_RUNTIME_SAMPLE_TOKENS="${META_QBCLERP_RUNTIME_SAMPLE_TOKENS:-}" \
    META_QBCLERP_CALIBRATION_SAMPLE_TOKENS="${META_QBCLERP_CALIBRATION_SAMPLE_TOKENS:-}" \
    META_MASTER_PORT="${META_MASTER_PORT}" \
    META_LOCAL_RANK="${META_LOCAL_RANK}" \
    python3 - "${metadata_path}" <<'PY'
import json
import os
import sys
from pathlib import Path

def as_bool(name):
    return str(os.environ.get(name, "0")).lower() in ("1", "true", "yes", "on")

def as_int(name):
    value = os.environ.get(name, "")
    if value == "":
        return None
    return int(value)

def as_float(name):
    value = os.environ.get(name, "")
    if value == "":
        return None
    return float(value)

metadata = {
    "bench_mode": os.environ["META_BENCH_MODE"],
    "model": os.environ["META_MODEL"],
    "model_path": os.environ["META_MODEL_PATH"],
    "case_name": os.environ["META_CASE_NAME"],
    "prompt_len": as_int("META_PROMPT_LEN"),
    "gen_len": as_int("META_GEN_LEN"),
    "batch_size": as_int("META_BATCH_SIZE"),
    "warmup_iters": as_int("META_WARMUP_ITERS"),
    "bench_iters": as_int("META_BENCH_ITERS"),
    "requested_decode_path": os.environ["META_REQUESTED_DECODE_PATH"],
    "actual_decode_path": os.environ["META_ACTUAL_DECODE_PATH"],
    "fallback_reason": os.environ.get("META_FALLBACK_REASON") or None,
    "cpu_offload": as_bool("META_CPU_OFFLOAD"),
    "pin_memory": as_bool("META_PIN_MEMORY"),
    "cpu_q": as_bool("META_CPU_Q"),
    "cpu_q_async": as_bool("META_CPU_Q_ASYNC"),
    "async_hidden_offload": as_bool("META_ASYNC_HIDDEN_OFFLOAD"),
    "async_compression": as_bool("META_ASYNC_COMPRESSION"),
    "compressed_staging": as_bool("META_COMPRESSED_STAGING"),
    "decode_prefetch_overlap": as_bool("META_DECODE_PREFETCH_OVERLAP"),
    "past_decompress_submit": os.environ.get("META_PAST_DECOMPRESS_SUBMIT", "none"),
    "past_kv_submit": os.environ.get("META_PAST_KV_SUBMIT", "none"),
    "past_kv_nonresident": as_bool("META_PAST_KV_NONRESIDENT"),
    "past_kv_restore_async_submit": as_bool("META_PAST_KV_RESTORE_ASYNC_SUBMIT"),
    "past_kv_restore_workers": as_int("META_PAST_KV_RESTORE_WORKERS"),
    "past_kv_restore_enqueue_timeout_ms": as_int("META_PAST_KV_RESTORE_ENQUEUE_TIMEOUT_MS"),
    "past_kv_chunk_tokens": as_int("META_PAST_KV_CHUNK_TOKENS"),
    "wkv_resident": as_bool("META_RESIDENT_KV"),
    "weight_quant_bits": as_int("META_WEIGHT_QUANT_BITS"),
    "weight_group_size": as_int("META_WEIGHT_GROUP_SIZE"),
    "nsys": as_bool("META_NSYS"),
    "profile_last_decode_steps": as_int("META_PROFILE_LAST_DECODE_STEPS"),
    "master_port": as_int("META_MASTER_PORT"),
    "local_rank": as_int("META_LOCAL_RANK"),
}

codec_name = os.environ.get("META_HS_CODEC_NAME") or None
if codec_name:
    metadata["hs_codec_name"] = codec_name
    metadata["qbclerp_stride"] = as_int("META_QBCLERP_STRIDE")
    metadata["qbclerp_prefix_layers"] = as_int("META_QBCLERP_PREFIX_LAYERS")
    metadata["qbclerp_quant_group_size"] = as_int("META_QBCLERP_QUANT_GROUP_SIZE")
    metadata["qbclerp_block_tokens"] = as_int("META_QBCLERP_BLOCK_TOKENS")
    metadata["qbclerp_runtime_rel_l2"] = as_bool("META_QBCLERP_RUNTIME_REL_L2")
    metadata["qbclerp_runtime_n"] = as_float("META_QBCLERP_RUNTIME_N")
    metadata["qbclerp_runtime_budget_pct"] = as_float("META_QBCLERP_RUNTIME_BUDGET_PCT")
    metadata["qbclerp_runtime_outlier_pct"] = as_float("META_QBCLERP_RUNTIME_OUTLIER_PCT")
    metadata["qbclerp_runtime_force_prefix"] = as_int("META_QBCLERP_RUNTIME_FORCE_PREFIX")
    metadata["qbclerp_runtime_sample_tokens"] = as_int("META_QBCLERP_RUNTIME_SAMPLE_TOKENS")
    metadata["qbclerp_calibration_sample_tokens"] = as_int("META_QBCLERP_CALIBRATION_SAMPLE_TOKENS")

Path(sys.argv[1]).write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
PY
}

merge_profile_metadata() {
    local raw_profile_path="$1"
    local final_profile_path="$2"
    local metadata_path="$3"
    local metrics_path="$4"
    local success="$5"
    python3 - "${raw_profile_path}" "${final_profile_path}" "${metadata_path}" "${metrics_path}" "${success}" <<'PY'
import json
import sys
from pathlib import Path

raw_path = Path(sys.argv[1])
final_path = Path(sys.argv[2])
metadata_path = Path(sys.argv[3])
metrics_path = Path(sys.argv[4])
success = sys.argv[5] == "1"

def read_json(path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None

payload = read_json(raw_path)
if not isinstance(payload, dict):
    payload = {"values": {}}
values = payload.setdefault("values", {})
if not isinstance(values, dict):
    values = {}
    payload["values"] = values

metadata = read_json(metadata_path) or {}
values.update(metadata)
values["success"] = bool(success)

metrics = read_json(metrics_path)
if isinstance(metrics, dict):
    values.setdefault("latency_prefill_ms_mean", metrics.get("prefill_latency_ms"))
    values.setdefault("latency_prefill_ms_p50", metrics.get("prefill_latency_ms"))
    values.setdefault("latency_prefill_ms_p95", metrics.get("prefill_latency_ms"))
    decode_per_token = metrics.get("tpot_ms")
    if decode_per_token is None:
        decode_ms = metrics.get("decode_latency_ms")
        generated = metrics.get("actual_generated_len")
        if decode_ms is not None and generated:
            decode_per_token = float(decode_ms) / max(int(generated) - 1, 1)
    values.setdefault("latency_decode_ms_per_token_mean", decode_per_token)
    values.setdefault("latency_decode_ms_per_token_p50", decode_per_token)
    values.setdefault("latency_decode_ms_per_token_p95", decode_per_token)
    values.setdefault("latency_total_ms_mean", metrics.get("e2e_latency_ms"))
    values.setdefault("latency_total_ms_p50", metrics.get("e2e_latency_ms"))
    values.setdefault("latency_total_ms_p95", metrics.get("e2e_latency_ms"))
    values.setdefault("tokens_per_second_mean", metrics.get("tokens_per_s"))
    gpu_peak_mb = metrics.get("gpu_peak_mem_mb")
    if gpu_peak_mb is not None:
        values.setdefault("gpu_peak_memory_bytes", int(float(gpu_peak_mb) * 1024 * 1024))
values.setdefault("cpu_peak_memory_bytes", None)

hs_runtime = values.get("hs_runtime")
if isinstance(hs_runtime, dict):
    for key in (
        "qbclerp_stride",
        "qbclerp_prefix_layers",
        "qbclerp_block_tokens",
        "qbclerp_quant_group_size",
        "qbclerp_anchor_layer_ids",
        "qbclerp_anchor_layer_ids_1idx",
        "qbclerp_anchor_count",
        "qbclerp_segment_count",
        "qbclerp_curvature_count",
        "qbclerp_segment_specs",
        "qbclerp_full_blocks",
        "qbclerp_tail_tokens",
        "qbclerp_anchor_storage_bytes",
        "qbclerp_curvature_storage_bytes",
        "qbclerp_tail_storage_bytes",
        "qbclerp_total_storage_bytes",
        "qbclerp_input_hidden_bytes",
        "qbclerp_compression_ratio",
        "qbclerp_cache_compression_ratio",
        "qbclerp_total_rel_l2",
        "qbclerp_anchor_quant_rel_l2",
        "qbclerp_layer_rel_l2_mean",
        "qbclerp_layer_rel_l2_max",
        "qbclerp_encode_time_ms",
        "qbclerp_compress_time_ms",
        "qbclerp_anchor_quant_time_ms",
        "qbclerp_curvature_quant_time_ms",
        "qbclerp_decode_time_ms",
        "qbclerp_scratch_peak_bytes",
        "qbclerp_cache_live_bytes",
        "qbclerp_cache_allocated_bytes",
        "qbclerp_stored_tensor_blocks",
        "qbclerp_fused_route_calls",
        "qbclerp_fused_kernel_calls",
        "qbclerp_fused_fallback_count",
        "qbclerp_fused_late_failures",
        "qbclerp_vdelayed_route_calls",
        "qbclerp_vdelayed_kernel_calls",
        "qbclerp_vdelayed_fallback_count",
        "qbclerp_vdelayed_late_failures",
        "qbclerp_vdelayed_v_projection_calls",
        "past_kv_prefetch_enabled",
        "past_kv_prefetch_chunk_tokens",
        "past_kv_prefetch_submit_count",
        "past_kv_prefetch_hit_count",
        "past_kv_prefetch_fallback_count",
        "past_kv_prefetch_skip_count",
        "past_kv_prefetch_error_count",
        "past_kv_prefetch_wait_time_s",
        "past_kv_prefetch_project_time_s",
    ):
        if key in hs_runtime:
            values.setdefault(key, hs_runtime[key])

# Step 3 no-silent-fallback gate: don't trust the pre-run provisional
# actual_decode_path (set equal to the request before the process even ran).
# Re-derive it from the runtime's own decode-backend counters and fail the
# case outright if a fused_attn/rebuild_vdelayed request didn't actually
# reach its own kernel cleanly.
requested_path = values.get("requested_decode_path")
if requested_path == "fused_attn":
    fused_kernel_calls = float(values.get("qbclerp_fused_kernel_calls", 0) or 0)
    fused_fallback_count = float(values.get("qbclerp_fused_fallback_count", 0) or 0)
    if success and fused_kernel_calls > 0 and fused_fallback_count == 0:
        verified_actual = "fused_attn"
    elif fused_fallback_count > 0:
        verified_actual = "rebuild"
    else:
        verified_actual = "unknown"
    values["actual_decode_path"] = verified_actual
    if verified_actual != "fused_attn":
        values["success"] = False
        reason = (
            f"requested fused_attn but verified actual={verified_actual} "
            f"(qbclerp_fused_kernel_calls={fused_kernel_calls}, "
            f"qbclerp_fused_fallback_count={fused_fallback_count}, process_success={success})"
        )
        values["fallback_reason"] = values.get("fallback_reason") or reason
        print(f"[FUSED-VERIFY-FAIL] {reason}", file=sys.stderr)
elif requested_path == "rebuild_vdelayed":
    vdelayed_kernel_calls = float(values.get("qbclerp_vdelayed_kernel_calls", 0) or 0)
    vdelayed_fallback_count = float(values.get("qbclerp_vdelayed_fallback_count", 0) or 0)
    v_projection_calls = float(values.get("qbclerp_vdelayed_v_projection_calls", 0) or 0)
    if success and vdelayed_kernel_calls > 0 and vdelayed_fallback_count == 0 and v_projection_calls == 0:
        verified_actual = "rebuild_vdelayed"
    elif vdelayed_fallback_count > 0 or v_projection_calls > 0:
        verified_actual = "rebuild"
    else:
        verified_actual = "unknown"
    values["actual_decode_path"] = verified_actual
    if verified_actual != "rebuild_vdelayed":
        values["success"] = False
        reason = (
            f"requested rebuild_vdelayed but verified actual={verified_actual} "
            f"(qbclerp_vdelayed_kernel_calls={vdelayed_kernel_calls}, "
            f"qbclerp_vdelayed_fallback_count={vdelayed_fallback_count}, "
            f"qbclerp_vdelayed_v_projection_calls={v_projection_calls}, process_success={success})"
        )
        values["fallback_reason"] = values.get("fallback_reason") or reason
        print(f"[VDELAYED-VERIFY-FAIL] {reason}", file=sys.stderr)

final_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

if requested_path in ("fused_attn", "rebuild_vdelayed") and values.get("actual_decode_path") != requested_path:
    sys.exit(1)
PY
}

print_case_banner() {
    local bench_mode="$1" model="$2" case_name="$3" prompt_len="$4" gen_len="$5" batch_size="$6"
    local decode_path="$7" cpu_offload="$8" pin_memory="$9" cpu_q="${10}"
    local async_hidden_offload="${11}" async_compression="${12}" compressed_staging="${13}"
    local prefetch_overlap="${14}" master_port="${15}" case_output_dir="${16}"

    echo "============================================================"
    echo "QBCLERP latency sweep"
    echo "Mode       : ${bench_mode}"
    echo "Model      : ${model}"
    echo "Case       : ${case_name}"
    echo "Prompt len : ${prompt_len}"
    echo "Gen len    : ${gen_len}"
    echo "Batch size : ${batch_size}"
    echo "Decode path: ${decode_path}"
    echo "CPU offload: ${cpu_offload}, pin_memory=${pin_memory}, cpu_q=${cpu_q}"
    echo "Async      : hidden_offload=${async_hidden_offload}, compression=${async_compression}"
    echo "Staging    : compressed=${compressed_staging}, prefetch_overlap=${prefetch_overlap}, past_decompress_submit=${HS_PAST_DECOMPRESS_SUBMIT}, past_kv_submit=${HS_PAST_KV_SUBMIT}, past_kv_nonresident=${HS_PAST_KV_NONRESIDENT}, past_kv_nonresident_async_submit=${HS_PAST_KV_NONRESIDENT_ASYNC_SUBMIT}, past_kv_nonresident_workers=${HS_PAST_KV_NONRESIDENT_WORKERS}, past_kv_nonresident_enqueue_timeout_ms=${HS_PAST_KV_NONRESIDENT_ENQUEUE_TIMEOUT_MS}, past_kv_restore_async_submit=${HS_PAST_KV_RESTORE_ASYNC_SUBMIT}, past_kv_restore_workers=${HS_PAST_KV_RESTORE_WORKERS}, past_kv_restore_enqueue_timeout_ms=${HS_PAST_KV_RESTORE_ENQUEUE_TIMEOUT_MS}, past_kv_chunk_tokens=${HS_PAST_KV_CHUNK_TOKENS}"
    echo "Profile    : ${HS_PROFILE}, compare=${HS_COMPARE}, qbclerp_timing=${HS_QBCLERP_TIMING}"
    echo "Runtime    : qbclerp_rel_l2_max=${HS_QBCLERP_RUNTIME_REL_L2}, N=${HS_QBCLERP_RUNTIME_N}, budget_pct=${HS_QBCLERP_RUNTIME_BUDGET_PCT}, outlier_pct=${HS_QBCLERP_RUNTIME_OUTLIER_PCT}, force_prefix=${HS_QBCLERP_RUNTIME_FORCE_PREFIX}, sample_tokens=${HS_QBCLERP_RUNTIME_SAMPLE_TOKENS}, calibration_sample_tokens=${HS_QBCLERP_CALIBRATION_SAMPLE_TOKENS}"
    echo "Nsys       : ${HS_NSYS}, last_decode_steps=${HS_PROFILE_LAST_DECODE_STEPS}"
    echo "Port       : ${master_port}, local_rank=${HS_LOCAL_RANK}"
    echo "Output     : ${case_output_dir}"
    echo "============================================================"
}

run_command_for_case() {
    local case_name="$1" case_output_dir="$2" raw_profile_path="$3" metadata_path="$4"
    local final_profile_path="$5" metrics_path="$6"
    shift 6
    local cmd=("$@")
    local trace_basename="${case_output_dir}/trace"
    local stdout_log="${case_output_dir}/stdout.log"
    local stderr_log="${case_output_dir}/stderr.log"
    local command_path="${case_output_dir}/run_command.txt"
    local executed_command_path="${case_output_dir}/executed_command.txt"
    local exec_cmd=("${cmd[@]}")

    build_nsys_runner "${trace_basename}"
    if [[ "${#NSYS_RUNNER[@]}" -gt 0 ]]; then
        exec_cmd=("${NSYS_RUNNER[@]}" "${cmd[@]}")
    fi

    if [[ "${HS_DRY_RUN}" == "1" ]]; then
        echo "[DRY RUN] case_name=${case_name}"
        echo "[DRY RUN] case_output_dir=${case_output_dir}"
        echo "[DRY RUN] master_port=${MASTER_PORT}"
        echo "[DRY RUN] command:"
        shell_quote_cmd "${exec_cmd[@]}"
        echo
        return 0
    fi

    mkdir -p "${case_output_dir}"
    shell_quote_cmd "${cmd[@]}" > "${command_path}"
    shell_quote_cmd "${exec_cmd[@]}" > "${executed_command_path}"

    local run_rc=0
    if "${exec_cmd[@]}" > "${stdout_log}" 2> "${stderr_log}"; then
        run_rc=0
    else
        run_rc=$?
    fi
    if [[ "${run_rc}" == "0" && "${HS_NSYS}" == "1" ]]; then
        local post_rc=0
        postprocess_nsys_trace "${case_output_dir}" >> "${stdout_log}" 2>> "${stderr_log}" || post_rc=$?
        if [[ "${post_rc}" != "0" ]]; then
            run_rc="${post_rc}"
        fi
    fi
    merge_profile_metadata "${raw_profile_path}" "${final_profile_path}" "${metadata_path}" "${metrics_path}" "$([[ "${run_rc}" == "0" ]] && echo 1 || echo 0)"
    local merge_rc=$?
    if [[ "${run_rc}" == "0" && "${merge_rc}" != "0" ]]; then
        echo "[ERROR] ${case_name}: process exited 0 but decode_path verification failed (see [FUSED-VERIFY-FAIL] above / ${final_profile_path})." >&2
        run_rc="${merge_rc}"
    fi
    return "${run_rc}"
}

prepare_case_files() {
    if [[ "${HS_DRY_RUN}" == "1" ]]; then
        return 0
    fi
    mkdir -p "${CASE_OUTPUT_DIR}" "${OFFLOAD_DIR}"
    write_case_metadata "${METADATA_PATH}"
}

run_qbclerp_case() {
    local model="$1" model_path="$2" model_tag="$3" prompt_len="$4" gen_len="$5" batch_size="$6"
    local decode_path="$7" cpu_offload="$8" pin_memory="$9" cpu_q="${10}" cpu_q_async="${11}"
    local resident_kv="${12}" compressed_staging="${13}" prefetch_overlap="${14}"
    local async_hidden_offload="${15}" async_compression="${16}" stride="${17}" prefix_layers="${18}" hidden_gs="${19}"

    local bench_mode="qbclerp"
    local qbclerp_runner_path
    qbclerp_runner_path="$(qbclerp_runner_decode_path "${decode_path}")"

    # fused_attn requires the compressed-only restore view; rebuild_vdelayed
    # hybridizes with rebuild's own full hidden restore and never builds (or
    # needs) the compressed view at all. Auto-force the value each path
    # actually needs, but treat an explicit conflicting value as a genuine
    # user conflict and stop the whole sweep rather than silently overriding
    # it.
    if [[ "${decode_path}" == "fused_attn" ]]; then
        if [[ "${compressed_staging}" == "0" ]]; then
            echo "ERROR: decode_path=fused_attn requires compressed_staging=1 (the qbclerp fused kernel consumes the compressed QBCLERPPastView; it cannot run off a rebuilt/uncompressed restore). Got compressed_staging=0. Remove 0 from HS_COMPRESSED_STAGINGS when sweeping fused_attn, or drop fused_attn from HS_DECODE_PATHS." >&2
            exit 3
        fi
        compressed_staging=1
    elif [[ "${decode_path}" == "rebuild_vdelayed" ]]; then
        if [[ "${compressed_staging}" == "1" ]]; then
            echo "ERROR: decode_path=rebuild_vdelayed requires compressed_staging=0 (it hybridizes with rebuild's own full hidden restore and never reads the compressed view). Got compressed_staging=1. Remove 1 from HS_COMPRESSED_STAGINGS when sweeping rebuild_vdelayed, or drop rebuild_vdelayed from HS_DECODE_PATHS." >&2
            exit 3
        fi
        compressed_staging=0
    fi

    local runtime_suffix
    runtime_suffix="$(qbclerp_runtime_case_suffix)"
    local case_name="qbclerp_s${stride}_p${prefix_layers}_gs${hidden_gs}${runtime_suffix}_pl${prompt_len}_gl${gen_len}_bs${batch_size}_dp${decode_path}_co${cpu_offload}_pin${pin_memory}_cq${cpu_q}_cqa${cpu_q_async}_wkv${resident_kv}_cs${compressed_staging}_pf${prefetch_overlap}_pds${HS_PAST_DECOMPRESS_SUBMIT}_pks${HS_PAST_KV_SUBMIT}_pknr${HS_PAST_KV_NONRESIDENT}_pknra${HS_PAST_KV_NONRESIDENT_ASYNC_SUBMIT}_pknrw${HS_PAST_KV_NONRESIDENT_WORKERS}_pknto${HS_PAST_KV_NONRESIDENT_ENQUEUE_TIMEOUT_MS}_pkvra${HS_PAST_KV_RESTORE_ASYNC_SUBMIT}_pkvrw${HS_PAST_KV_RESTORE_WORKERS}_pkvrto${HS_PAST_KV_RESTORE_ENQUEUE_TIMEOUT_MS}_pkvc${HS_PAST_KV_CHUNK_TOKENS}_aho${async_hidden_offload}_ac${async_compression}"
    CASE_OUTPUT_DIR="${HS_BASE_OUTPUT_DIR}/${HS_OUTPUT_SUBDIR}/${model_tag}/${case_name}"
    OFFLOAD_DIR="${CASE_OUTPUT_DIR}/offload"
    RAW_PROFILE_PATH="${CASE_OUTPUT_DIR}/hs_profile.json"
    FINAL_PROFILE_PATH="${CASE_OUTPUT_DIR}/profile.json"
    METRICS_PATH="${CASE_OUTPUT_DIR}/metrics.json"
    METADATA_PATH="${CASE_OUTPUT_DIR}/case_metadata.json"
    MASTER_PORT=$((HS_MASTER_PORT_BASE + RUN_INDEX))

    print_case_banner "${bench_mode}" "${model}" "${case_name}" "${prompt_len}" "${gen_len}" "${batch_size}" \
        "${decode_path}" "${cpu_offload}" "${pin_memory}" "${cpu_q}" "${async_hidden_offload}" \
        "${async_compression}" "${compressed_staging}" "${prefetch_overlap}" "${MASTER_PORT}" "${CASE_OUTPUT_DIR}"

    if [[ -z "${qbclerp_runner_path}" ]]; then
        echo "unsupported decode path: ${decode_path}" >&2
        if [[ "${HS_DRY_RUN}" == "1" ]]; then
            echo "[DRY RUN] case_name=${case_name}"
            echo "[DRY RUN] case_output_dir=${CASE_OUTPUT_DIR}"
            echo "[DRY RUN] master_port=${MASTER_PORT}"
            echo "[DRY RUN] command: unsupported decode path: ${decode_path}"
            echo
            return 0
        fi
        mkdir -p "${CASE_OUTPUT_DIR}"
        META_BENCH_MODE="${bench_mode}" META_MODEL="${model}" META_MODEL_PATH="${model_path}" \
            META_CASE_NAME="${case_name}" META_PROMPT_LEN="${prompt_len}" META_GEN_LEN="${gen_len}" \
            META_BATCH_SIZE="${batch_size}" META_WARMUP_ITERS="${HS_WARMUP_ITERS}" META_BENCH_ITERS="${HS_BENCH_ITERS}" \
            META_REQUESTED_DECODE_PATH="${decode_path}" META_ACTUAL_DECODE_PATH="unsupported" \
            META_FALLBACK_REASON="unsupported decode path: ${decode_path}" META_CPU_OFFLOAD="${cpu_offload}" \
            META_PIN_MEMORY="${pin_memory}" META_CPU_Q="${cpu_q}" META_CPU_Q_ASYNC="${cpu_q_async}" \
            META_ASYNC_HIDDEN_OFFLOAD="${async_hidden_offload}" META_ASYNC_COMPRESSION="${async_compression}" \
            META_COMPRESSED_STAGING="${compressed_staging}" META_DECODE_PREFETCH_OVERLAP="${prefetch_overlap}" \
            META_PAST_DECOMPRESS_SUBMIT="${HS_PAST_DECOMPRESS_SUBMIT}" META_PAST_KV_SUBMIT="${HS_PAST_KV_SUBMIT}" META_PAST_KV_NONRESIDENT="${HS_PAST_KV_NONRESIDENT}" \
            META_PAST_KV_NONRESIDENT_ASYNC_SUBMIT="${HS_PAST_KV_NONRESIDENT_ASYNC_SUBMIT}" META_PAST_KV_NONRESIDENT_WORKERS="${HS_PAST_KV_NONRESIDENT_WORKERS}" \
            META_PAST_KV_NONRESIDENT_ENQUEUE_TIMEOUT_MS="${HS_PAST_KV_NONRESIDENT_ENQUEUE_TIMEOUT_MS}" \
            META_PAST_KV_RESTORE_ASYNC_SUBMIT="${HS_PAST_KV_RESTORE_ASYNC_SUBMIT}" META_PAST_KV_RESTORE_WORKERS="${HS_PAST_KV_RESTORE_WORKERS}" \
            META_PAST_KV_RESTORE_ENQUEUE_TIMEOUT_MS="${HS_PAST_KV_RESTORE_ENQUEUE_TIMEOUT_MS}" META_PAST_KV_CHUNK_TOKENS="${HS_PAST_KV_CHUNK_TOKENS}" \
            META_RESIDENT_KV="${resident_kv}" META_WEIGHT_QUANT_BITS="${HS_WEIGHT_QUANT_BITS}" \
            META_WEIGHT_GROUP_SIZE="${HS_WEIGHT_GROUP_SIZE}" META_HS_CODEC_NAME="qbclerp" \
            META_QBCLERP_STRIDE="${stride}" META_QBCLERP_PREFIX_LAYERS="${prefix_layers}" \
            META_QBCLERP_QUANT_GROUP_SIZE="${hidden_gs}" META_QBCLERP_BLOCK_TOKENS="${HS_QBCLERP_BLOCK_TOKENS}" \
            META_QBCLERP_RUNTIME_REL_L2="${HS_QBCLERP_RUNTIME_REL_L2}" META_QBCLERP_RUNTIME_N="${HS_QBCLERP_RUNTIME_N}" \
            META_QBCLERP_RUNTIME_BUDGET_PCT="${HS_QBCLERP_RUNTIME_BUDGET_PCT}" META_QBCLERP_RUNTIME_OUTLIER_PCT="${HS_QBCLERP_RUNTIME_OUTLIER_PCT}" \
            META_QBCLERP_RUNTIME_FORCE_PREFIX="${HS_QBCLERP_RUNTIME_FORCE_PREFIX}" \
            META_QBCLERP_RUNTIME_SAMPLE_TOKENS="${HS_QBCLERP_RUNTIME_SAMPLE_TOKENS}" \
            META_QBCLERP_CALIBRATION_SAMPLE_TOKENS="${HS_QBCLERP_CALIBRATION_SAMPLE_TOKENS}" \
            META_MASTER_PORT="${MASTER_PORT}" META_LOCAL_RANK="${HS_LOCAL_RANK}" write_case_metadata "${METADATA_PATH}"
        merge_profile_metadata "${RAW_PROFILE_PATH}" "${FINAL_PROFILE_PATH}" "${METADATA_PATH}" "${METRICS_PATH}" 0
        return 2
    fi

    META_BENCH_MODE="${bench_mode}"
    META_MODEL="${model}"
    META_MODEL_PATH="${model_path}"
    META_CASE_NAME="${case_name}"
    META_PROMPT_LEN="${prompt_len}"
    META_GEN_LEN="${gen_len}"
    META_BATCH_SIZE="${batch_size}"
    META_WARMUP_ITERS="${HS_WARMUP_ITERS}"
    META_BENCH_ITERS="${HS_BENCH_ITERS}"
    META_REQUESTED_DECODE_PATH="${decode_path}"
    META_ACTUAL_DECODE_PATH="${decode_path}"
    META_FALLBACK_REASON=""
    META_CPU_OFFLOAD="${cpu_offload}"
    META_PIN_MEMORY="${pin_memory}"
    META_CPU_Q="${cpu_q}"
    META_CPU_Q_ASYNC="${cpu_q_async}"
    META_ASYNC_HIDDEN_OFFLOAD="${async_hidden_offload}"
    META_ASYNC_COMPRESSION="${async_compression}"
    META_COMPRESSED_STAGING="${compressed_staging}"
    META_DECODE_PREFETCH_OVERLAP="${prefetch_overlap}"
    META_PAST_DECOMPRESS_SUBMIT="${HS_PAST_DECOMPRESS_SUBMIT}"
    META_PAST_KV_SUBMIT="${HS_PAST_KV_SUBMIT}"
    META_PAST_KV_NONRESIDENT="${HS_PAST_KV_NONRESIDENT}"
    META_PAST_KV_NONRESIDENT_ASYNC_SUBMIT="${HS_PAST_KV_NONRESIDENT_ASYNC_SUBMIT}"
    META_PAST_KV_NONRESIDENT_WORKERS="${HS_PAST_KV_NONRESIDENT_WORKERS}"
    META_PAST_KV_NONRESIDENT_ENQUEUE_TIMEOUT_MS="${HS_PAST_KV_NONRESIDENT_ENQUEUE_TIMEOUT_MS}"
    META_PAST_KV_RESTORE_ASYNC_SUBMIT="${HS_PAST_KV_RESTORE_ASYNC_SUBMIT}"
    META_PAST_KV_RESTORE_WORKERS="${HS_PAST_KV_RESTORE_WORKERS}"
    META_PAST_KV_RESTORE_ENQUEUE_TIMEOUT_MS="${HS_PAST_KV_RESTORE_ENQUEUE_TIMEOUT_MS}"
    META_PAST_KV_CHUNK_TOKENS="${HS_PAST_KV_CHUNK_TOKENS}"
    META_RESIDENT_KV="${resident_kv}"
    META_WEIGHT_QUANT_BITS="${HS_WEIGHT_QUANT_BITS}"
    META_WEIGHT_GROUP_SIZE="${HS_WEIGHT_GROUP_SIZE}"
    META_HS_CODEC_NAME="qbclerp"
    META_QBCLERP_STRIDE="${stride}"
    META_QBCLERP_PREFIX_LAYERS="${prefix_layers}"
    META_QBCLERP_QUANT_GROUP_SIZE="${hidden_gs}"
    META_QBCLERP_BLOCK_TOKENS="${HS_QBCLERP_BLOCK_TOKENS}"
    META_QBCLERP_RUNTIME_REL_L2="${HS_QBCLERP_RUNTIME_REL_L2}"
    META_QBCLERP_RUNTIME_N="${HS_QBCLERP_RUNTIME_N}"
    META_QBCLERP_RUNTIME_BUDGET_PCT="${HS_QBCLERP_RUNTIME_BUDGET_PCT}"
    META_QBCLERP_RUNTIME_OUTLIER_PCT="${HS_QBCLERP_RUNTIME_OUTLIER_PCT}"
    META_QBCLERP_RUNTIME_FORCE_PREFIX="${HS_QBCLERP_RUNTIME_FORCE_PREFIX}"
    META_QBCLERP_RUNTIME_SAMPLE_TOKENS="${HS_QBCLERP_RUNTIME_SAMPLE_TOKENS}"
    META_QBCLERP_CALIBRATION_SAMPLE_TOKENS="${HS_QBCLERP_CALIBRATION_SAMPLE_TOKENS}"
    META_MASTER_PORT="${MASTER_PORT}"
    META_LOCAL_RANK="${HS_LOCAL_RANK}"
    prepare_case_files

    local compressed_only_restore_flag=0
    local qbclerp_fused_strict_flag=0
    local qbclerp_vdelayed_strict_flag=0
    if [[ "${decode_path}" == "fused_attn" ]]; then
        compressed_only_restore_flag=1
        qbclerp_fused_strict_flag=1
    elif [[ "${decode_path}" == "rebuild_vdelayed" ]]; then
        qbclerp_vdelayed_strict_flag=1
    fi
    build_env "${RAW_PROFILE_PATH}" "${compressed_only_restore_flag}" "${qbclerp_fused_strict_flag}" "${qbclerp_vdelayed_strict_flag}"
    build_base_args "${model_path}" "${HS_BENCH_ITERS}" "${batch_size}" "${prompt_len}" "${gen_len}" "${CASE_OUTPUT_DIR}" "${OFFLOAD_DIR}"
    ARGS+=(
        --method-name "${bench_mode}"
        --codec-name qbclerp
        --case-key "${case_name}"
        --hs-offload
        --hs-store-device "${HS_DEVICE}"
        --hs-codec-name qbclerp
        --hs-decode-path "${qbclerp_runner_path}"
        --hs-qbclerp-stride "${stride}"
        --hs-qbclerp-prefix-layers "${prefix_layers}"
        --hs-qbclerp-quant-group-size "${hidden_gs}"
        --hs-qbclerp-block-tokens "${HS_QBCLERP_BLOCK_TOKENS}"
    )
    append_hs_bool_flag --hs-compressed-staging "${compressed_staging}"
    append_hs_bool_flag --hs-hidden-prefetch-overlap "${prefetch_overlap}"
    append_hs_bool_flag --hs-async-hidden-offload "${async_hidden_offload}"
    append_hs_bool_flag --hs-async-hidden-compression "${async_compression}"
    append_weight_offload_args "${cpu_offload}" "${pin_memory}"
    append_resident_kv_args "${resident_kv}"
    append_cpu_q_args "${cpu_q}" "${cpu_q_async}"
    build_launcher_cmd
    CMD=(env "${RUN_ENV[@]}" "${LAUNCHER[@]}" "${ARGS[@]}")
    run_command_for_case "${case_name}" "${CASE_OUTPUT_DIR}" "${RAW_PROFILE_PATH}" "${METADATA_PATH}" "${FINAL_PROFILE_PATH}" "${METRICS_PATH}" "${CMD[@]}"
}

run_ds_kv_cpu_attn_case() {
    run_kv_baseline_case "ds_kv_offload_cpu_attn" "$@"
}

run_kv_gpu_attn_case() {
    run_kv_baseline_case "kv_offload_gpu_attn" "$@"
}

run_kv_gpu_resident_case() {
    run_kv_baseline_case "kv_gpu_attn" "$@"
}

run_kv_baseline_case() {
    local bench_mode="$1" model="$2" model_path="$3" model_tag="$4" prompt_len="$5" gen_len="$6" batch_size="$7"
    local cpu_offload="$8" pin_memory="$9" cpu_q="${10}" cpu_q_async="${11}" resident_kv="${12}"
    local decode_path="n/a"
    local case_name
    case "${bench_mode}" in
        ds_kv_offload_cpu_attn)
            case_name="ds_kv_offload_cpu_attn_pl${prompt_len}_gl${gen_len}_bs${batch_size}_co${cpu_offload}_pin${pin_memory}_cq${cpu_q}_cqa${cpu_q_async}_wkv${resident_kv}"
            ;;
        kv_offload_gpu_attn)
            case_name="kv_offload_gpu_attn_pl${prompt_len}_gl${gen_len}_bs${batch_size}_co${cpu_offload}_pin${pin_memory}_cq${cpu_q}_cqa${cpu_q_async}_wkv${resident_kv}"
            ;;
        kv_gpu_attn)
            case_name="kv_gpu_attn_pl${prompt_len}_gl${gen_len}_bs${batch_size}_co${cpu_offload}_pin${pin_memory}_cq${cpu_q}_cqa${cpu_q_async}_wkv${resident_kv}"
            ;;
        *)
            echo "Internal error: unsupported baseline mode ${bench_mode}" >&2
            return 2
            ;;
    esac

    CASE_OUTPUT_DIR="${HS_BASE_OUTPUT_DIR}/${HS_OUTPUT_SUBDIR}/${model_tag}/${case_name}"
    OFFLOAD_DIR="${CASE_OUTPUT_DIR}/offload"
    RAW_PROFILE_PATH="${CASE_OUTPUT_DIR}/profile.json"
    FINAL_PROFILE_PATH="${CASE_OUTPUT_DIR}/profile.json"
    METRICS_PATH="${CASE_OUTPUT_DIR}/metrics.json"
    METADATA_PATH="${CASE_OUTPUT_DIR}/case_metadata.json"
    MASTER_PORT=$((HS_MASTER_PORT_BASE + RUN_INDEX))

    echo "[INFO] ${bench_mode} ignores HS_DECODE_PATHS and uses the runner KV path."
    print_case_banner "${bench_mode}" "${model}" "${case_name}" "${prompt_len}" "${gen_len}" "${batch_size}" \
        "${decode_path}" "${cpu_offload}" "${pin_memory}" "${cpu_q}" "0" "0" "0" "0" "${MASTER_PORT}" "${CASE_OUTPUT_DIR}"

    META_BENCH_MODE="${bench_mode}"
    META_MODEL="${model}"
    META_MODEL_PATH="${model_path}"
    META_CASE_NAME="${case_name}"
    META_PROMPT_LEN="${prompt_len}"
    META_GEN_LEN="${gen_len}"
    META_BATCH_SIZE="${batch_size}"
    META_WARMUP_ITERS="${HS_WARMUP_ITERS}"
    META_BENCH_ITERS="${HS_BENCH_ITERS}"
    META_REQUESTED_DECODE_PATH="${decode_path}"
    META_ACTUAL_DECODE_PATH="${decode_path}"
    META_FALLBACK_REASON=""
    META_CPU_OFFLOAD="${cpu_offload}"
    META_PIN_MEMORY="${pin_memory}"
    META_CPU_Q="${cpu_q}"
    META_CPU_Q_ASYNC="${cpu_q_async}"
    META_ASYNC_HIDDEN_OFFLOAD="0"
    META_ASYNC_COMPRESSION="0"
    META_COMPRESSED_STAGING="0"
    META_DECODE_PREFETCH_OVERLAP="0"
    META_PAST_DECOMPRESS_SUBMIT="none"
    META_PAST_KV_SUBMIT="none"
    META_PAST_KV_NONRESIDENT="0"
    META_PAST_KV_RESTORE_ASYNC_SUBMIT="0"
    META_PAST_KV_RESTORE_WORKERS="1"
    META_PAST_KV_RESTORE_ENQUEUE_TIMEOUT_MS="0"
    META_PAST_KV_CHUNK_TOKENS="0"
    META_RESIDENT_KV="${resident_kv}"
    META_WEIGHT_QUANT_BITS="${HS_WEIGHT_QUANT_BITS}"
    META_WEIGHT_GROUP_SIZE="${HS_WEIGHT_GROUP_SIZE}"
    META_HS_CODEC_NAME=""
    META_MASTER_PORT="${MASTER_PORT}"
    META_LOCAL_RANK="${HS_LOCAL_RANK}"
    prepare_case_files

    build_env "${RAW_PROFILE_PATH}" 0 0 0 0
    build_base_args "${model_path}" "${HS_BENCH_ITERS}" "${batch_size}" "${prompt_len}" "${gen_len}" "${CASE_OUTPUT_DIR}" "${OFFLOAD_DIR}"
    ARGS+=(
        --method-name "${bench_mode}"
        --codec-name none
        --case-key "${case_name}"
    )
    case "${bench_mode}" in
        ds_kv_offload_cpu_attn)
            ARGS+=(--kv-offload --kv-offload-attn-device cpu)
            ;;
        kv_offload_gpu_attn)
            ARGS+=(--kv-offload --kv-offload-attn-device cuda)
            ;;
        kv_gpu_attn)
            ;;
    esac
    append_weight_offload_args "${cpu_offload}" "${pin_memory}"
    append_resident_kv_args "${resident_kv}"
    append_cpu_q_args "${cpu_q}" "${cpu_q_async}"
    build_launcher_cmd
    CMD=(env "${RUN_ENV[@]}" "${LAUNCHER[@]}" "${ARGS[@]}")
    run_command_for_case "${case_name}" "${CASE_OUTPUT_DIR}" "${RAW_PROFILE_PATH}" "${METADATA_PATH}" "${FINAL_PROFILE_PATH}" "${METRICS_PATH}" "${CMD[@]}"
}

run_or_record() {
    local case_name="$1"
    shift
    if [[ "${HS_CONTINUE_ON_ERROR}" == "1" ]]; then
        if ! "$@"; then
            FAILED_CASES+=("${case_name}")
            echo "[ERROR] failed: ${case_name}" >&2
        fi
    else
        "$@"
    fi
}

require_uint_ge HS_MASTER_PORT_BASE "${HS_MASTER_PORT_BASE}" 1
require_uint_ge HS_LOCAL_RANK "${HS_LOCAL_RANK}" 0
require_uint_ge HS_WARMUP_ITERS "${HS_WARMUP_ITERS}" 0
require_uint_ge HS_BENCH_ITERS "${HS_BENCH_ITERS}" 1
require_uint_ge HS_QBCLERP_BLOCK_TOKENS "${HS_QBCLERP_BLOCK_TOKENS}" 1
require_uint_ge HS_WEIGHT_QUANT_BITS "${HS_WEIGHT_QUANT_BITS}" 1
require_uint_ge HS_WEIGHT_GROUP_SIZE "${HS_WEIGHT_GROUP_SIZE}" 1
require_uint_ge HS_CPU_Q_ASYNC_SLOTS "${HS_CPU_Q_ASYNC_SLOTS}" 1
require_uint_ge HS_PROFILE_LAST_DECODE_STEPS "${HS_PROFILE_LAST_DECODE_STEPS}" 0
require_bool HS_PROFILE "${HS_PROFILE}"
require_bool HS_NSYS "${HS_NSYS}"
require_bool HS_COMPARE "${HS_COMPARE}"
require_bool HS_QBCLERP_COMPARE "${HS_QBCLERP_COMPARE}"
require_bool HS_QBCLERP_TIMING "${HS_QBCLERP_TIMING}"
require_bool HS_QBCLERP_RUNTIME_REL_L2 "${HS_QBCLERP_RUNTIME_REL_L2}"
require_uint_ge HS_QBCLERP_RUNTIME_N "${HS_QBCLERP_RUNTIME_N}" 1
require_uint_ge HS_QBCLERP_RUNTIME_BUDGET_PCT "${HS_QBCLERP_RUNTIME_BUDGET_PCT}" 0
require_uint_ge HS_QBCLERP_RUNTIME_OUTLIER_PCT "${HS_QBCLERP_RUNTIME_OUTLIER_PCT}" 0
require_uint_ge HS_QBCLERP_RUNTIME_FORCE_PREFIX "${HS_QBCLERP_RUNTIME_FORCE_PREFIX}" 0
require_uint_ge HS_QBCLERP_RUNTIME_SAMPLE_TOKENS "${HS_QBCLERP_RUNTIME_SAMPLE_TOKENS}" 0
require_uint_ge HS_QBCLERP_CALIBRATION_SAMPLE_TOKENS "${HS_QBCLERP_CALIBRATION_SAMPLE_TOKENS}" 0
require_bool HS_DRY_RUN "${HS_DRY_RUN}"
require_bool HS_CONTINUE_ON_ERROR "${HS_CONTINUE_ON_ERROR}"
if [[ "${HS_NSYS}" == "1" && "${HS_DRY_RUN}" == "0" && ! -x "${HS_NSYS_BIN}" ]]; then
    echo "Invalid HS_NSYS_BIN=${HS_NSYS_BIN}; expected executable nsys when HS_NSYS=1." >&2
    exit 2
fi
if [[ "${HS_DEVICE}" != "cuda" && "${HS_DEVICE}" != "cpu" ]]; then
    echo "Invalid HS_DEVICE=${HS_DEVICE}; expected cuda or cpu." >&2
    exit 2
fi

for value in ${HS_PROMPT_LENS}; do require_uint_ge HS_PROMPT_LENS "${value}" 1; done
for value in ${HS_GEN_LENS}; do
    require_uint_ge HS_GEN_LENS "${value}" 1
    if (( HS_PROFILE_LAST_DECODE_STEPS > value )); then
        echo "Invalid HS_PROFILE_LAST_DECODE_STEPS=${HS_PROFILE_LAST_DECODE_STEPS}; exceeds HS_GEN_LENS entry ${value}." >&2
        exit 2
    fi
done
for value in ${HS_BATCH_SIZES}; do require_uint_ge HS_BATCH_SIZES "${value}" 1; done
for value in ${HS_QBCLERP_STRIDES}; do require_uint_ge HS_QBCLERP_STRIDES "${value}" 1; done
for value in ${HS_QBCLERP_PREFIX_LAYERS_LIST}; do require_uint_ge HS_QBCLERP_PREFIX_LAYERS_LIST "${value}" 0; done
for value in ${HS_QBCLERP_QUANT_GROUP_SIZES}; do require_uint_ge HS_QBCLERP_QUANT_GROUP_SIZES "${value}" 1; done
for value in ${HS_COMPRESSED_STAGINGS}; do require_bool HS_COMPRESSED_STAGINGS "${value}"; done
for value in ${HS_DECODE_PREFETCH_OVERLAPS}; do require_bool HS_DECODE_PREFETCH_OVERLAPS "${value}"; done
require_enum HS_PAST_DECOMPRESS_SUBMIT "${HS_PAST_DECOMPRESS_SUBMIT}" "layer_restore gate_proj none"
require_enum HS_PAST_KV_SUBMIT "${HS_PAST_KV_SUBMIT}" "layer_restore down_proj none"
require_bool HS_PAST_KV_NONRESIDENT "${HS_PAST_KV_NONRESIDENT}"
require_bool HS_PAST_KV_NONRESIDENT_ASYNC_SUBMIT "${HS_PAST_KV_NONRESIDENT_ASYNC_SUBMIT}"
require_uint_ge HS_PAST_KV_NONRESIDENT_WORKERS "${HS_PAST_KV_NONRESIDENT_WORKERS}" 1
require_uint_ge HS_PAST_KV_NONRESIDENT_ENQUEUE_TIMEOUT_MS "${HS_PAST_KV_NONRESIDENT_ENQUEUE_TIMEOUT_MS}" 0
require_bool HS_PAST_KV_RESTORE_ASYNC_SUBMIT "${HS_PAST_KV_RESTORE_ASYNC_SUBMIT}"
require_uint_ge HS_PAST_KV_RESTORE_WORKERS "${HS_PAST_KV_RESTORE_WORKERS}" 1
require_uint_ge HS_PAST_KV_RESTORE_ENQUEUE_TIMEOUT_MS "${HS_PAST_KV_RESTORE_ENQUEUE_TIMEOUT_MS}" 0
require_uint_ge HS_PAST_KV_CHUNK_TOKENS "${HS_PAST_KV_CHUNK_TOKENS}" 0
for value in ${HS_ASYNC_HIDDEN_OFFLOADS}; do require_bool HS_ASYNC_HIDDEN_OFFLOADS "${value}"; done
for value in ${HS_ASYNC_COMPRESSIONS}; do require_bool HS_ASYNC_COMPRESSIONS "${value}"; done
for value in ${HS_CPU_OFFLOADS}; do require_bool HS_CPU_OFFLOADS "${value}"; done
for value in ${HS_PIN_MEMORYS}; do require_bool HS_PIN_MEMORYS "${value}"; done
for value in ${HS_CPU_QS}; do require_bool HS_CPU_QS "${value}"; done
for value in ${HS_CPU_Q_ASYNCS}; do require_bool HS_CPU_Q_ASYNCS "${value}"; done
for value in ${HS_RESIDENT_KVS}; do require_bool HS_RESIDENT_KVS "${value}"; done
for value in ${HS_DECODE_PATHS}; do validate_decode_path "${value}"; done
for mode in ${HS_BENCH_MODES}; do canonical_mode "${mode}" >/dev/null; done

for raw_mode in ${HS_BENCH_MODES}; do
    bench_mode="$(canonical_mode "${raw_mode}")"
    for model in ${HS_MODELS}; do
        model_path="$(model_path_for "${model}")"
        model_tag="$(model_tag_for "${model_path}")"
        for prompt_len in ${HS_PROMPT_LENS}; do
            for gen_len in ${HS_GEN_LENS}; do
                for batch_size in ${HS_BATCH_SIZES}; do
                    for cpu_offload in ${HS_CPU_OFFLOADS}; do
                        pin_values="${HS_PIN_MEMORYS}"
                        if [[ "${cpu_offload}" == "0" ]]; then
                            pin_values="0"
                        fi
                        for pin_memory in ${pin_values}; do
                            for cpu_q in ${HS_CPU_QS}; do
                                cpu_q_async_values="${HS_CPU_Q_ASYNCS}"
                                if [[ "${cpu_q}" == "0" ]]; then
                                    cpu_q_async_values="0"
                                fi
                                for cpu_q_async in ${cpu_q_async_values}; do
                                    for resident_kv in ${HS_RESIDENT_KVS}; do
                                        case "${bench_mode}" in
                                            qbclerp)
                                                for decode_path in ${HS_DECODE_PATHS}; do
                                                    for compressed_staging in ${HS_COMPRESSED_STAGINGS}; do
                                                        for prefetch_overlap in ${HS_DECODE_PREFETCH_OVERLAPS}; do
                                                            for async_hidden_offload in ${HS_ASYNC_HIDDEN_OFFLOADS}; do
                                                                for async_compression in ${HS_ASYNC_COMPRESSIONS}; do
                                                                    for stride in ${HS_QBCLERP_STRIDES}; do
                                                                        for prefix_layers in ${HS_QBCLERP_PREFIX_LAYERS_LIST}; do
                                                                            for hidden_gs in ${HS_QBCLERP_QUANT_GROUP_SIZES}; do
                                                                                runtime_suffix="$(qbclerp_runtime_case_suffix)"
                                                                                case_name="qbclerp_s${stride}_p${prefix_layers}_gs${hidden_gs}${runtime_suffix}_pl${prompt_len}_gl${gen_len}_bs${batch_size}_dp${decode_path}_co${cpu_offload}_pin${pin_memory}_cq${cpu_q}_cqa${cpu_q_async}_wkv${resident_kv}_cs${compressed_staging}_pf${prefetch_overlap}_pds${HS_PAST_DECOMPRESS_SUBMIT}_pks${HS_PAST_KV_SUBMIT}_pknr${HS_PAST_KV_NONRESIDENT}_pknra${HS_PAST_KV_NONRESIDENT_ASYNC_SUBMIT}_pknrw${HS_PAST_KV_NONRESIDENT_WORKERS}_pknto${HS_PAST_KV_NONRESIDENT_ENQUEUE_TIMEOUT_MS}_pkvra${HS_PAST_KV_RESTORE_ASYNC_SUBMIT}_pkvrw${HS_PAST_KV_RESTORE_WORKERS}_pkvrto${HS_PAST_KV_RESTORE_ENQUEUE_TIMEOUT_MS}_pkvc${HS_PAST_KV_CHUNK_TOKENS}_aho${async_hidden_offload}_ac${async_compression}"
                                                                                run_or_record "${case_name}" run_qbclerp_case \
                                                                                    "${model}" "${model_path}" "${model_tag}" "${prompt_len}" "${gen_len}" "${batch_size}" \
                                                                                    "${decode_path}" "${cpu_offload}" "${pin_memory}" "${cpu_q}" "${cpu_q_async}" \
                                                                                    "${resident_kv}" "${compressed_staging}" "${prefetch_overlap}" \
                                                                                    "${async_hidden_offload}" "${async_compression}" "${stride}" "${prefix_layers}" "${hidden_gs}"
                                                                                RUN_INDEX=$((RUN_INDEX + 1))
                                                                            done
                                                                        done
                                                                    done
                                                                done
                                                            done
                                                        done
                                                    done
                                                done
                                                ;;
                                            ds_kv_offload_cpu_attn)
                                                case_name="ds_kv_offload_cpu_attn_pl${prompt_len}_gl${gen_len}_bs${batch_size}_co${cpu_offload}_pin${pin_memory}_cq${cpu_q}_cqa${cpu_q_async}_wkv${resident_kv}"
                                                run_or_record "${case_name}" run_ds_kv_cpu_attn_case \
                                                    "${model}" "${model_path}" "${model_tag}" "${prompt_len}" "${gen_len}" "${batch_size}" \
                                                    "${cpu_offload}" "${pin_memory}" "${cpu_q}" "${cpu_q_async}" "${resident_kv}"
                                                RUN_INDEX=$((RUN_INDEX + 1))
                                                ;;
                                            kv_offload_gpu_attn)
                                                case_name="kv_offload_gpu_attn_pl${prompt_len}_gl${gen_len}_bs${batch_size}_co${cpu_offload}_pin${pin_memory}_cq${cpu_q}_cqa${cpu_q_async}_wkv${resident_kv}"
                                                run_or_record "${case_name}" run_kv_gpu_attn_case \
                                                    "${model}" "${model_path}" "${model_tag}" "${prompt_len}" "${gen_len}" "${batch_size}" \
                                                    "${cpu_offload}" "${pin_memory}" "${cpu_q}" "${cpu_q_async}" "${resident_kv}"
                                                RUN_INDEX=$((RUN_INDEX + 1))
                                                ;;
                                            kv_gpu_attn)
                                                case_name="kv_gpu_attn_pl${prompt_len}_gl${gen_len}_bs${batch_size}_co${cpu_offload}_pin${pin_memory}_cq${cpu_q}_cqa${cpu_q_async}_wkv${resident_kv}"
                                                run_or_record "${case_name}" run_kv_gpu_resident_case \
                                                    "${model}" "${model_path}" "${model_tag}" "${prompt_len}" "${gen_len}" "${batch_size}" \
                                                    "${cpu_offload}" "${pin_memory}" "${cpu_q}" "${cpu_q_async}" "${resident_kv}"
                                                RUN_INDEX=$((RUN_INDEX + 1))
                                                ;;
                                        esac
                                    done
                                done
                            done
                        done
                    done
                done
            done
        done
    done
done

if (( ${#FAILED_CASES[@]} > 0 )); then
    echo "Failed cases:"
    printf '  %s\n' "${FAILED_CASES[@]}"
    exit 1
fi
