"""Tests for the HS runtime decode observer hook.

Usage:
    PYTHONPATH=third-party/DeepSpeed:third-party/transformers/src \
    python -m pytest third-party/DeepSpeed/tests/unit/runtime/hs_offload/test_runtime_decode_observer.py -q

Example:
    python -m pytest \
      third-party/DeepSpeed/tests/unit/runtime/hs_offload/test_runtime_decode_observer.py \
      -q
"""

from __future__ import annotations

import torch

from deepspeed.runtime.hs_offload.runtime import HSOffloadRuntime
from deepspeed.runtime.hs_offload.testing.trace_capture import DecodeTraceRecorder


def test_runtime_decode_observer_records_decode_and_post_model_tensors(hs_test_config):
    runtime = HSOffloadRuntime(hs_test_config)
    observer = DecodeTraceRecorder(max_decode_steps=2)

    runtime.set_decode_observer(observer)
    runtime.mode = "decode"
    runtime.decode_past_len = 4
    runtime.observe_decode_tensor(0, "attn_output", torch.tensor([1.0, 2.0]))
    runtime._last_completed_decode_past_len = 4
    runtime.observe_post_model_tensor("model_logits", torch.tensor([[3.0, 4.0]]))

    trace = observer.snapshot()
    assert (4, 0) in trace
    assert (4, -1) in trace
    assert torch.equal(trace[(4, 0)]["attn_output"], torch.tensor([1.0, 2.0]))
    assert torch.equal(trace[(4, -1)]["model_logits"], torch.tensor([[3.0, 4.0]]))


def test_runtime_reset_clears_logged_route_state_and_resets_observer(hs_test_config):
    runtime = HSOffloadRuntime(hs_test_config)
    observer = DecodeTraceRecorder(max_decode_steps=2)

    runtime.set_decode_observer(observer)
    runtime._triton_decode_logged = True
    runtime._short_decode_logged = True
    runtime._batched_decode_rebuild_logged = True
    runtime._last_completed_decode_past_len = 9
    runtime.mode = "decode"
    runtime.decode_past_len = 4
    runtime.observe_decode_tensor(0, "attn_output", torch.tensor([1.0, 2.0]))

    runtime.reset()

    assert runtime._triton_decode_logged is False
    assert runtime._short_decode_logged is False
    assert runtime._batched_decode_rebuild_logged is False
    assert runtime._last_completed_decode_past_len == 0
    assert observer.snapshot() == {}
