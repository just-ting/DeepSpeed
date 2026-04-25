"""Tests for HS decode trace capture testing utilities.

Usage:
    PYTHONPATH=third-party/DeepSpeed:third-party/transformers/src \
    python -m pytest third-party/DeepSpeed/tests/unit/runtime/hs_offload/test_trace_capture_utils.py -q

Example:
    python -m pytest \
      third-party/DeepSpeed/tests/unit/runtime/hs_offload/test_trace_capture_utils.py \
      -q
"""

from __future__ import annotations

import json

import torch

from deepspeed.runtime.hs_offload.testing.trace_capture import (
    DecodeTraceRecorder,
    find_first_trace_divergence,
    write_decode_trace_bundle,
)


def _build_matching_recorder():
    recorder = DecodeTraceRecorder(max_decode_steps=2)
    recorder.record_tensor(4, 0, "attn_output", torch.tensor([1.0, 2.0]), "decode")
    recorder.record_tensor(4, 0, "k_past", torch.tensor([[1.0, 0.0]]), "decode")
    return recorder


def test_find_first_trace_divergence_returns_none_for_exact_match():
    rebuild_trace = _build_matching_recorder().snapshot()
    fused_trace = _build_matching_recorder().snapshot()

    assert find_first_trace_divergence(rebuild_trace, fused_trace, atol=0.1) is None


def test_find_first_trace_divergence_detects_missing_step_key():
    rebuild_trace = _build_matching_recorder().snapshot()
    fused_trace = {}

    first_divergence = find_first_trace_divergence(rebuild_trace, fused_trace, atol=0.1)

    assert first_divergence["kind"] == "missing_step"
    assert first_divergence["debug_key"] == (4, 0)
    assert first_divergence["missing_side"] == "fused"
    assert first_divergence["tensor_name"] is None


def test_find_first_trace_divergence_detects_missing_tensor_key():
    rebuild = DecodeTraceRecorder(max_decode_steps=2)
    fused = DecodeTraceRecorder(max_decode_steps=2)
    rebuild.record_tensor(4, 0, "attn_output", torch.tensor([1.0, 2.0]), "decode")
    rebuild.record_tensor(4, 0, "k_past", torch.tensor([[1.0, 0.0]]), "decode")
    fused.record_tensor(4, 0, "attn_output", torch.tensor([1.0, 2.0]), "decode")

    first_divergence = find_first_trace_divergence(rebuild.snapshot(), fused.snapshot(), atol=0.1)

    assert first_divergence["kind"] == "missing_tensor"
    assert first_divergence["debug_key"] == (4, 0)
    assert first_divergence["missing_side"] == "fused"
    assert first_divergence["tensor_name"] == "k_past"


def test_find_first_trace_divergence_detects_tensor_value_mismatch(tmp_path):
    rebuild = DecodeTraceRecorder(max_decode_steps=2)
    fused = DecodeTraceRecorder(max_decode_steps=2)

    rebuild.record_tensor(4, 0, "attn_output", torch.tensor([1.0, 2.0]), "decode")
    fused.record_tensor(4, 0, "attn_output", torch.tensor([1.0, 2.5]), "decode")

    rebuild_trace = rebuild.snapshot()
    fused_trace = fused.snapshot()
    first_divergence = find_first_trace_divergence(rebuild_trace, fused_trace, atol=0.1)

    assert first_divergence["kind"] == "value_mismatch"
    assert first_divergence["debug_key"] == (4, 0)
    assert first_divergence["tensor_name"] == "attn_output"
    assert first_divergence["max_abs_diff"] == 0.5
    assert first_divergence["exceeds_parity_atol"] is True

    write_decode_trace_bundle(
        str(tmp_path),
        rebuild_trace=rebuild_trace,
        fused_trace=fused_trace,
        rebuild_stats={"short_exact_decode_calls": 1},
        fused_stats={"triton_kernel_decode_calls": 1},
    )

    backend_stats = json.loads((tmp_path / "backend_stats.json").read_text())
    assert backend_stats["rebuild"]["short_exact_decode_calls"] == 1
    assert backend_stats["fused"]["triton_kernel_decode_calls"] == 1
