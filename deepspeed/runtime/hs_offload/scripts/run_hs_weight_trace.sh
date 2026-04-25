#!/bin/bash

MODEL_NAME="Llama-2-7b-hf"

export PYTHONPATH=/home/jt/inference_acrhitecture/third-party/DeepSpeed:/home/jt/inference_acrhitecture/third-party/transformers/src:/home/jt/inference_acrhitecture/third-party/lm-evaluation-harness
export MODEL=/home/share/models/${MODEL_NAME}
export OUT=/home/jt/inference_acrhitecture/third-party/DeepSpeed/deepspeed/runtime/hs_offload/scripts/test/test_hs_weight_trace/${MODEL_NAME}
export NVME_DIR=/home/jt/inference_acrhitecture/third-party/DeepSpeed/deepspeed/runtime/hs_offload/scripts/test/test_hs_weight_trace/${MODEL_NAME}/tmp/ds_nvme_offload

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
--model_args "pretrained=$MODEL,hs_offload=True,hs_device=cpu,hs_codec_name=asym_int2_outlier,short_context_exact_threshold=16,dtype=float16,ds_batch_size=1,disk_offload=True,offload_dir=$NVME_DIR,pin_memory=1" \
--tasks coqa --device cuda:0 --batch_size 1 --limit 5
rm -rf "$NVME_DIR"/*
echo "Done!"