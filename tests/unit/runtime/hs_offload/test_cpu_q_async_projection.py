"""Milestone 1 tests for async CPU-Q projection tickets."""

from __future__ import annotations

import pytest
import torch

from deepspeed.runtime.test.zero_inference.run_model_cpu_q_projection import CPUQProjection


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CPU-Q async tests require CUDA.")


def test_cpu_q_projection_async_ticket_roundtrip():
    torch.manual_seed(0)

    projection = CPUQProjection(
        weight_cpu=torch.randn(12, 16, dtype=torch.float32),
        bias_cpu=torch.randn(12, dtype=torch.float32),
        compute_dtype=torch.float32,
        name="model.layers.0.self_attn.q_proj.weight",
        kernel="fp32",
        async_enabled=True,
        async_slots=2,
    )

    hidden_0 = torch.randn(2, 1, 16, device="cuda", dtype=torch.float16)
    hidden_1 = torch.randn(2, 1, 16, device="cuda", dtype=torch.float16)

    expected_0 = projection(hidden_0)
    ticket_0 = projection.submit_async(hidden_0)
    actual_0 = ticket_0.wait()
    torch.testing.assert_close(actual_0, expected_0, atol=1e-3, rtol=1e-3)
    _ = actual_0.sum()
    ticket_0.release()

    ticket_1 = projection.submit_async(hidden_1)
    actual_1 = ticket_1.wait()
    expected_1 = projection(hidden_1)
    torch.testing.assert_close(actual_1, expected_1, atol=1e-3, rtol=1e-3)
    _ = actual_1.sum()
    ticket_1.release()

    torch.cuda.synchronize()

    stats = projection.async_profile_summary()
    assert stats["async_enabled"] is True
    assert stats["async_submit_calls"] == 2.0
    assert stats["async_wait_calls"] == 2.0
    assert stats["async_release_calls"] == 2.0
    assert stats["async_complete_calls"] == 2.0
    assert stats["async_sync_path_calls"] == 0.0
    assert stats["async_slots"] == 2.0
    assert stats["async_inflight_peak"] >= 1.0
