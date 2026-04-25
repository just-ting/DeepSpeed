#!/bin/bash

MODEL_NAME="Llama-2-70b-hf"

export PYTHONPATH=/home/jt/inference_acrhitecture/third-party/DeepSpeed:/home/jt/inference_acrhitecture/third-party/transformers/src:/home/jt/inference_acrhitecture/third-party/lm-evaluation-harness
export MODEL=/home/share/models/${MODEL_NAME}
export OUT=/home/jt/inference_acrhitecture/third-party/DeepSpeed/deepspeed/runtime/hs_offload/scripts/test/test_weight_trace/${MODEL_NAME}
export NVME_DIR=/home/jt/inference_acrhitecture/third-party/DeepSpeed/deepspeed/runtime/hs_offload/scripts/test/test_weight_trace/${MODEL_NAME}/tmp/ds_nvme_offload

mkdir -p "$OUT" "$NVME_DIR"

LOG_FILE="$OUT/run_weight_trace_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "Output directory: $OUT"
echo "NVMe cache directory: $NVME_DIR"
echo "---------------------------------------"

# Fix: WARNING: CPU IP/backtrace sampling not supported, disabling.
# sudo sysctl -w kernel.perf_event_paranoid=1

# # Test 1: CPU Offload (No HS)
# echo "[1/2] Starting test: CPU Offload (No HS) ..."
# DS_ZERO_NVTX=1 /usr/local/cuda/bin/nsys profile --force-overwrite=true --trace=cuda,nvtx,osrt -o "$OUT/cpu_no_hs" \
# conda run -n deepspeed_v1 deepspeed --num_gpus 1 --master_port 29614 --no_local_rank --module lm_eval \
# --model hs-offload-hf \
# --model_args "pretrained=$MODEL,hs_offload=False,dtype=float16,ds_batch_size=1,cpu_offload=True,pin_memory=1" \
# --tasks coqa --device cuda:0 --batch_size 1 --limit 5

# echo "[1/2] Done! Sleeping for 5 seconds to ensure GPU/Port resources are released..."
# sleep 5
# echo "------------------------------------------------------------"

# # Test 2: NVME Offload (No HS)
# echo "[2/2] Starting test: NVME Offload (No HS) ..."
# rm -rf "$NVME_DIR"/*
# DS_ZERO_NVTX=1 /usr/local/cuda/bin/nsys profile --force-overwrite=true --trace=cuda,nvtx,osrt -o "$OUT/nvme_no_hs" \
# conda run -n deepspeed_v1 deepspeed --num_gpus 1 --master_port 29615 --no_local_rank --module lm_eval \
# --model hs-offload-hf \
# --model_args "pretrained=$MODEL,hs_offload=False,dtype=float16,ds_batch_size=1,disk_offload=True,offload_dir=$NVME_DIR,pin_memory=1" \
# --tasks coqa --device cuda:0 --batch_size 1 --limit 5
# rm -rf "$NVME_DIR"/*
# echo "[2/2] Done!"
# echo "All profiling tasks completed. Please check $OUT for Nsight Systems trace files (*.nsys-rep)."


# Llama-2-70b-hf
# Test 1: NVME Offload (No HS)
# echo "[1/2] Starting test: NVME Offload (No HS) ..."
# rm -rf "$NVME_DIR"/*
# DS_ZERO_NVTX=1 /usr/local/cuda/bin/nsys profile --force-overwrite=true --trace=cuda,nvtx,osrt -o "$OUT/nvme_no_hs" \
# conda run -n deepspeed_v1 deepspeed --num_gpus 1 --master_port 29615 --no_local_rank --module lm_eval \
# --model hs-offload-hf \
# --model_args "pretrained=$MODEL,hs_offload=False,dtype=float16,ds_batch_size=1,disk_offload=True,offload_dir=$NVME_DIR,pin_memory=1" \
# --tasks coqa --device cuda:0 --batch_size 1 --limit 5
# rm -rf "$NVME_DIR"/*
# echo "[1/2] Done! Sleeping for 5 seconds to ensure GPU/Port resources are released..."
# sleep 5
# echo "------------------------------------------------------------"

# Test 2: NVME Offload with INT8 (No HS)
echo "[2/2] Starting test: NVME Offload with INT8 (No HS) ..."
rm -rf "$NVME_DIR"/*
DS_ZERO_NVTX=1 /usr/local/cuda/bin/nsys profile --force-overwrite=true --trace=cuda,nvtx,osrt -o "$OUT/nvme_INT8_no_hs" \
conda run -n deepspeed_v1 deepspeed --num_gpus 1 --master_port 29615 --no_local_rank --module lm_eval \
--model hs-offload-hf \
--model_args "pretrained=$MODEL,hs_offload=False,dtype=float16,ds_batch_size=1,disk_offload=True,offload_dir=$NVME_DIR,pin_memory=1,quant_bits=8,quant_group_size=64" \
--tasks coqa --device cuda:0 --batch_size 1 --limit 5
rm -rf "$NVME_DIR"/*
echo "[2/2] Done!"
echo "All profiling tasks completed. Please check $OUT for Nsight Systems trace files (*.nsys-rep)."