"""Tests for HS decode backend policy selection and route stats.

Usage:
    PYTHONPATH=third-party/DeepSpeed:third-party/transformers/src \
    python -m pytest third-party/DeepSpeed/tests/unit/runtime/hs_offload/test_hs_decode_routes_policy.py -q

Example:
    python -m pytest \
      third-party/DeepSpeed/tests/unit/runtime/hs_offload/test_hs_decode_routes_policy.py \
      -k policy -q
"""

from __future__ import annotations

import pytest
import torch

from deepspeed.runtime.hs_offload.runtime import HSOffloadRuntime


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="HS route tests require CUDA.")


def test_decode_backend_policy_modes(hs_test_config):
    runtime = HSOffloadRuntime(hs_test_config)

    default_policy = runtime.decode_backend_policy()
    assert default_policy["mode"] == "auto"
    assert isinstance(default_policy["short_context_exact_threshold"], int)
    assert default_policy["short_context_exact_threshold"] > 0

    runtime.set_decode_backend_policy(mode="short_exact", short_context_exact_threshold=7)
    assert runtime.decode_backend_policy()["mode"] == "short_exact"
    assert runtime.decode_backend_policy()["short_context_exact_threshold"] == 7

    runtime.set_decode_backend_policy(mode="triton")
    assert runtime.decode_backend_policy()["mode"] == "triton"

    runtime.set_decode_backend_policy(mode="rebuild")
    assert runtime.decode_backend_policy()["mode"] == "rebuild"

    with pytest.raises(ValueError, match="Unknown decode backend policy mode"):
        runtime.set_decode_backend_policy(mode="unsupported")


def test_select_decode_backend_route_matrix(hs_test_config):
    runtime = HSOffloadRuntime(hs_test_config)
    runtime.triton_decode_enabled = True
    runtime.short_context_exact_threshold = 16

    short_past = torch.tensor([8], device="cuda", dtype=torch.long)
    long_past = torch.tensor([32], device="cuda", dtype=torch.long)
    batched_long_past = torch.tensor([32, 32], device="cuda", dtype=torch.long)

    runtime.set_decode_backend_policy("auto")
    assert runtime._select_decode_backend(1, short_past, output_attentions=False) == "short_exact"
    assert runtime._select_decode_backend(1, long_past, output_attentions=False) == "triton"
    assert runtime._select_decode_backend(1, long_past, output_attentions=True) == "rebuild"

    runtime.allow_batched_triton_decode = False
    assert runtime._select_decode_backend(2, batched_long_past, output_attentions=False) == "rebuild"

    runtime.allow_batched_triton_decode = True
    assert runtime._select_decode_backend(2, batched_long_past, output_attentions=False) == "triton"

    runtime.set_decode_backend_policy("short_exact")
    assert runtime._select_decode_backend(2, batched_long_past, output_attentions=False) == "short_exact"

    runtime.set_decode_backend_policy("triton")
    assert runtime._select_decode_backend(2, batched_long_past, output_attentions=False) == "triton"

    runtime.set_decode_backend_policy("rebuild")
    assert runtime._select_decode_backend(1, long_past, output_attentions=False) == "rebuild"


def test_decode_backend_stats_reset(hs_test_config):
    runtime = HSOffloadRuntime(hs_test_config)
    stats = runtime.decode_backend_stats()
    assert stats == {
        "fused_decode_calls": 0,
        "triton_kernel_decode_calls": 0,
        "batched_fused_decode_calls": 0,
        "rebuild_decode_calls": 0,
        "short_exact_decode_calls": 0,
    }

    runtime._decode_backend_stats["fused_decode_calls"] = 3
    runtime._decode_backend_stats["short_exact_decode_calls"] = 2
    runtime.reset_decode_backend_stats()
    assert runtime.decode_backend_stats()["fused_decode_calls"] == 0
    assert runtime.decode_backend_stats()["short_exact_decode_calls"] == 0
