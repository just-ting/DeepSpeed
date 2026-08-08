# Run stride = 3,5,7 × prefix_layers = 1,2,3,4 × quant_group_size = 32,64
```bash=
CASES="$(for s in 3 5 7; do
  for p in 1 2 3 4; do
    for gs in 32 64; do
      printf 'qbclerp_s%s_p%s_gs%s ' "$s" "$p" "$gs"
    done
  done
done)"

HS_MODELS="Llama-2-7b-hf opt-6.7b" \
HS_TASKS="coqa,gsm8k,truthfulqa_gen" \
HS_LIMIT=100 \
HS_QBCLERP_COMPARE=1 \
HS_EVAL_CASES="${CASES}" \
HS_QBCLERP_COMPARE="0" \
HS_OUTPUT_SUBDIR="qbclerp_limit100" \
bash third-party/DeepSpeed/deepspeed/runtime/hs_offload/scripts/run_lm_eval_qbclerp_quality.sh
```

# Test cosine similarity (fp16 hidden state, compressed hidden state)
```
CASES="$(for s in 3; do
  for p in 1 2 3 4; do
    for gs in 32; do
      printf 'qbclerp_s%s_p%s_gs%s ' "$s" "$p" "$gs"
    done
  done
done)"

HS_MODELS="Llama-2-7b-hf" \
HS_TASKS="coqa" \
HS_LIMIT=100 \
HS_QBCLERP_COMPARE=1 \
HS_EVAL_CASES="${CASES}" \
HS_QBCLERP_COMPARE="0" \
HS_OUTPUT_SUBDIR="qbclerp_limit100" \
bash third-party/DeepSpeed/deepspeed/runtime/hs_offload/scripts/run_lm_eval_qbclerp_quality.sh
```
```
CASES="$(for s in 3; do
  for p in 1 2 3 4; do
    for gs in 32; do
      printf 'qbclerp_s%s_p%s_gs%s ' "$s" "$p" "$gs"
    done
  done
done)"

HS_MODELS="Llama-2-7b-hf" \
HS_TASKS="gsm8k" \
HS_LIMIT=100 \
HS_QBCLERP_COMPARE=1 \
HS_EVAL_CASES="${CASES}" \
HS_QBCLERP_COMPARE="0" \
HS_OUTPUT_SUBDIR="qbclerp_limit100" \
bash third-party/DeepSpeed/deepspeed/runtime/hs_offload/scripts/run_lm_eval_qbclerp_quality.sh
```
```
CASES="$(for s in 3; do
  for p in 1 2 3 4; do
    for gs in 32; do
      printf 'qbclerp_s%s_p%s_gs%s ' "$s" "$p" "$gs"
    done
  done
done)"

HS_MODELS="Llama-2-7b-hf" \
HS_TASKS="truthfulqa_gen" \
HS_LIMIT=100 \
HS_QBCLERP_COMPARE=1 \
HS_EVAL_CASES="${CASES}" \
HS_QBCLERP_COMPARE="0" \
HS_OUTPUT_SUBDIR="qbclerp_limit100" \
bash third-party/DeepSpeed/deepspeed/runtime/hs_offload/scripts/run_lm_eval_qbclerp_quality.sh
```