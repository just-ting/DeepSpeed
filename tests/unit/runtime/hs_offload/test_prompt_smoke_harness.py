"""Tests for the zero-inference prompt smoke harness.

Usage:
    PYTHONPATH=third-party/DeepSpeed:third-party/transformers/src \
    python -m pytest third-party/DeepSpeed/tests/unit/runtime/hs_offload/test_prompt_smoke_harness.py -q

Example:
    python -m pytest \
      third-party/DeepSpeed/tests/unit/runtime/hs_offload/test_prompt_smoke_harness.py \
      -q
"""

from __future__ import annotations

import pytest
import torch

from deepspeed.runtime.test.zero_inference.prompt_smoke import (
    ForceBatchEosAfterStep,
    build_smoke_prompts,
    validate_smoke_prompt_lengths,
)


def test_mixed_length_prompt_harness_produces_varied_rows():
    prompts, force_after = build_smoke_prompts("mixed_length", 4)
    assert len(prompts) == 4
    assert len(set(prompts)) >= 2
    assert force_after == [None, None, None, None]


def test_early_eos_prompt_harness_marks_forced_rows():
    prompts, force_after = build_smoke_prompts("early_eos", 4)
    assert len(prompts) == 4
    assert force_after == [1, None, 1, None]


def test_validate_smoke_prompt_lengths_requires_mixed_lengths():
    with pytest.raises(RuntimeError, match="mixed-length batch"):
        validate_smoke_prompt_lengths("mixed_length", torch.tensor([8, 8], dtype=torch.long))

    validate_smoke_prompt_lengths("mixed_length", torch.tensor([8, 12], dtype=torch.long))


def test_force_batch_eos_after_step_forces_only_selected_rows():
    processor = ForceBatchEosAfterStep(eos_token_id=2, force_after_steps=[1, None])
    scores = torch.zeros((2, 4), dtype=torch.float32)

    untouched = processor(torch.zeros((2, 1), dtype=torch.long), scores.clone())
    forced = processor(torch.zeros((2, 1), dtype=torch.long), scores.clone())

    assert torch.equal(untouched, scores)
    assert forced[0, 2] == 0
    assert torch.all(forced[0, torch.tensor([0, 1, 3])] < -1e30)
    assert torch.equal(forced[1], scores[1])
