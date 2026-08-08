#!/usr/bin/env bash

# Shared repository-local paths for AshCache experiment scripts.
ASH_PATHS_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export ASH_DEEPSPEED_ROOT="${ASH_DEEPSPEED_ROOT:-$(cd -- "${ASH_PATHS_DIR}/../../../.." && pwd)}"
export ASH_REPO_ROOT="${ASH_REPO_ROOT:-$(cd -- "${ASH_DEEPSPEED_ROOT}/../.." && pwd)}"
export ASH_MODEL_ROOT="${ASH_MODEL_ROOT:-/home/share/models}"
export ASH_RUN_ROOT="${ASH_RUN_ROOT:-${ASH_REPO_ROOT}/runs}"
export ASH_PYTHONPATH="${ASH_DEEPSPEED_ROOT}:${ASH_REPO_ROOT}/third-party/transformers/src:${ASH_REPO_ROOT}/third-party/lm-evaluation-harness:${ASH_REPO_ROOT}/research/hs_offload/cpp_extensions/ggml_q4_cpu:${ASH_REPO_ROOT}/research/hs_offload/cpp_extensions/q4_cpu${PYTHONPATH:+:${PYTHONPATH}}"

cd "${ASH_REPO_ROOT}"
