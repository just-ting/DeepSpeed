#!/bin/bash

MODELS=("Llama-2-7b-hf" "Llama-2-13b-hf")

if [ "$#" -eq 0 ]; then
    CODECS=(
        "fp16" "int8" "int4" "residual_int8" "residual_int4"
        "ds_int8" "ds_int4" "ds_residual_int8" "ds_residual_int4"
        "ds_outlier_int4" "ds_residual_outlier_int4" "outlier_int2"
        "outlier_int1" "ds_sym_int8" "ds_sym_int4" "sym_int2"
        "asym_int2" "sym_int2_outlier" "asym_int2_outlier" "sign"
        "sign_outlier" "sym_int2_outlier_last4_int8" "asym_int2_outlier_last4_fp16"
    )
else
    CODECS=("$@")
fi

OUTLIER_K="${HS_OUTLIER_K:-$OUTLIER_K}"

for MODEL_NAME in "${MODELS[@]}"; do
    echo "==================================="
    echo "Processing Model: ${MODEL_NAME}"
    echo "==================================="

    BASE_DIR="/home/jt/hs-offload-inference/third-party/DeepSpeed/deepspeed/runtime/hs_offload/scripts/test/test_codecs_performance/${MODEL_NAME}/INT8"
    NVME_DIR="/home/jt/hs-offload-inference/third-party/DeepSpeed/deepspeed/runtime/hs_offload/scripts/test/test_codecs_performance/${MODEL_NAME}/tmp/ds_nvme_offload"
    
    mkdir -p "${BASE_DIR}"
    mkdir -p "${NVME_DIR}"

    for CODEC_NAME in "${CODECS[@]}"; do
        LOG_FILE="${BASE_DIR}/${MODEL_NAME}_${CODEC_NAME}_$(date +%Y%m%d_%H%M%S).log"
        {
            echo "------------------------------------------------------------"
            echo "Start lm_eval test | Model: ${MODEL_NAME} | Codec: ${CODEC_NAME}"
            echo "------------------------------------------------------------"

            PROFILE_OUT="${BASE_DIR}/hs_profile_${CODEC_NAME}_coqa_limit5.json"
            OUTPUT_PATH="${BASE_DIR}/hs_profile_${CODEC_NAME}_coqa_limit5_outputs"

            # MODEL_ARGS="pretrained=/home/share/models/${MODEL_NAME},hs_offload=True,hs_device=cpu,hs_codec_name=${CODEC_NAME},short_context_exact_threshold=16,dtype=float16,ds_batch_size=1,cpu_offload=True,pin_memory=1,quant_bits=8,quant_group_size=64"
            MODEL_ARGS="pretrained=/home/share/models/${MODEL_NAME},hs_offload=True,hs_device=cpu,hs_codec_name=${CODEC_NAME},short_context_exact_threshold=16,dtype=float16,ds_batch_size=1,cpu_offload=True,pin_memory=1"

            if [ -n "${OUTLIER_K}" ]; then
                MODEL_ARGS="${MODEL_ARGS},hs_outlier_k=${OUTLIER_K}"
                echo "Using HS outlier_k: ${OUTLIER_K}"
            fi

            env HS_PROFILE=1 HS_PROFILE_OUTPUT="${PROFILE_OUT}" \
            PYTHONPATH="/home/jt/hs-offload-inference/third-party/DeepSpeed:/home/jt/hs-offload-inference/third-party/transformers/src:/home/jt/hs-offload-inference/third-party/lm-evaluation-harness" \
            /usr/bin/time -p conda run -n deepspeed_v1 deepspeed \
            --num_gpus 1 --master_port 29614 --no_local_rank --module lm_eval \
            --model hs-offload-hf \
            --model_args "${MODEL_ARGS}" \
            --tasks coqa --device cuda:0 --batch_size 1 --limit 5 \
            --log_samples \
            --output_path "${OUTPUT_PATH}"

            echo "[${MODEL_NAME} - ${CODEC_NAME}] Done."
        
        } 2>&1 | tee -a "$LOG_FILE"
        sleep 2
    done
done

echo "All tasks completed."
