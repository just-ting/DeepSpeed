# AshCache experiment runners

This directory contains the AshCache latency and baseline model runners.

Files:

- `run_hs_offload_model.py`: DeepSpeed runner for AshCache and the three KV baselines.
- `run_qbclerp_batch_sweep.sh`: QBCLERP latency sweep and baseline comparison.
- `run_hf_baseline_model.py`, `run_hf_baseline_batch_sweep.sh`: Hugging Face baseline.
- `prompt_smoke.py`: mixed-length and early-EOS smoke inputs.
- `test_qbclerp_schedule.py`: CPU-only QBCLERP schedule tests.
- `timer.py`, `utils.py`: shared runner utilities.

The AshCache runner accepts `fp16`, `qbi`, `qbi_adaptive`, and `qbclerp`. Decode
uses the `rebuild` path.

Use the repository-level `experiments/instructions.sh` for the exact paper
commands. For a command-only validation without loading a model, set
`HS_DRY_RUN=1` when invoking `run_qbclerp_batch_sweep.sh`.
