#!/bin/bash

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_ashcache_paths.sh
source "${SCRIPT_DIR}/_ashcache_paths.sh"

MODEL_NAME="Llama-2-7b-hf"

export PYTHONPATH="${ASH_PYTHONPATH}"
export MODEL="${ASH_MODEL_ROOT}/${MODEL_NAME}"
export OUT="${ASH_RUN_ROOT}/legacy/test_hs_weight_trace/${MODEL_NAME}"
export NVME_DIR="${OUT}/tmp/ds_nvme_offload"

mkdir -p "$OUT" "$NVME_DIR"
LOG_FILE="$OUT/run_weight_trace_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "Output directory: $OUT"
echo "NVMe cache directory: $NVME_DIR"
echo "Log file: $LOG_FILE"
echo "---------------------------------------"

# Fix: WARNING: CPU IP/backtrace sampling not supported, disabling.
# sudo sysctl -w kernel.perf_event_paranoid=1

# Test: NVME Offload (With HS)
echo "Starting test: NVME Offload (With HS FP16) ..."
rm -rf "$NVME_DIR"/*
DS_ZERO_NVTX=1 HS_NVTX=1 HS_PROFILE=1 HS_PROFILE_OUTPUT="$OUT/nvme_hs_profile.json" \
/usr/local/cuda/bin/nsys profile --force-overwrite=true --trace=cuda,nvtx,osrt -o "$OUT/nvme_hs" \
conda run -n deepspeed_v1 deepspeed --num_gpus 1 --master_port 29616 --no_local_rank --module lm_eval \
--model hs-offload-hf \
--model_args "pretrained=$MODEL,hs_offload=True,hs_device=cpu,hs_codec_name=asym_int2_outlier,dtype=float16,ds_batch_size=1,disk_offload=True,offload_dir=$NVME_DIR,pin_memory=1" \
--tasks coqa --device cuda:0 --batch_size 1 --limit 5
rm -rf "$NVME_DIR"/*
echo "Done!"
