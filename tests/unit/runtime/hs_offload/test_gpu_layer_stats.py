"""Tests for HS decode GPU layer stats recorder."""

from __future__ import annotations

import pytest

from deepspeed.runtime.hs_offload.gpu_layer_stats import DecodeGPULayerStatsRecorder, GPUSample
from deepspeed.runtime.hs_offload.runtime import HSOffloadRuntime


def test_decode_gpu_layer_stats_recorder_aggregates_avg_and_max(monkeypatch):
    samples = [
        GPUSample(alloc_bytes=100, reserved_bytes=200, total_bytes=1000, gpu_util=40.0, memory_util=60.0),
        GPUSample(alloc_bytes=300, reserved_bytes=400, total_bytes=1000, gpu_util=70.0, memory_util=80.0),
        GPUSample(alloc_bytes=200, reserved_bytes=500, total_bytes=1000, gpu_util=50.0, memory_util=90.0),
    ]
    sample_iter = iter(samples)
    recorder = DecodeGPULayerStatsRecorder(
        sample_interval_ms=1000.0,
        sample_provider=lambda: next(sample_iter),
        device_index=0,
    )
    monkeypatch.setattr(recorder, "_ensure_sampler_started", lambda: None)

    recorder.begin_layer(decode_token_idx=1, decode_past_len=32, layer_idx=0)
    recorder._record_active_layer_sample()
    recorder.end_layer(decode_token_idx=1, decode_past_len=32, layer_idx=0)

    summary = recorder.summary()
    layer_stats = summary["tokens"]["1"]["layers"]["0"]
    assert summary["sample_interval_ms"] == pytest.approx(1000.0)
    assert layer_stats["sample_count"] == 3
    assert layer_stats["alloc_bytes_avg"] == pytest.approx(200.0)
    assert layer_stats["alloc_bytes_max"] == pytest.approx(300.0)
    assert layer_stats["reserved_bytes_avg"] == pytest.approx((200.0 + 400.0 + 500.0) / 3.0)
    assert layer_stats["reserved_bytes_max"] == pytest.approx(500.0)
    assert layer_stats["alloc_pct_avg"] == pytest.approx(20.0)
    assert layer_stats["alloc_pct_max"] == pytest.approx(30.0)
    assert layer_stats["reserved_pct_avg"] == pytest.approx((20.0 + 40.0 + 50.0) / 3.0)
    assert layer_stats["reserved_pct_max"] == pytest.approx(50.0)
    assert layer_stats["gpu_util_avg"] == pytest.approx((40.0 + 70.0 + 50.0) / 3.0)
    assert layer_stats["gpu_util_max"] == pytest.approx(70.0)
    assert layer_stats["memory_util_avg"] == pytest.approx((60.0 + 80.0 + 90.0) / 3.0)
    assert layer_stats["memory_util_max"] == pytest.approx(90.0)

    recorder.close()


def test_runtime_gpu_stats_observer_receives_decode_layer_bounds(hs_test_config):
    class _Observer:
        def __init__(self):
            self.reset_calls = 0
            self.events = []

        def reset(self):
            self.reset_calls += 1

        def begin_layer(self, decode_token_idx, decode_past_len, layer_idx):
            self.events.append(("begin", int(decode_token_idx), int(decode_past_len), int(layer_idx)))

        def end_layer(self, decode_token_idx, decode_past_len, layer_idx):
            self.events.append(("end", int(decode_token_idx), int(decode_past_len), int(layer_idx)))

    runtime = HSOffloadRuntime(hs_test_config)
    observer = _Observer()

    runtime.set_gpu_stats_observer(observer)
    assert observer.reset_calls == 1

    runtime.mode = "decode"
    runtime.decode_past_len = 48
    runtime._decode_forward_index_in_generation = 2
    runtime.begin_decode_layer_observation(3)
    runtime.end_decode_layer_observation(3)

    assert observer.events == [
        ("begin", 2, 48, 3),
        ("end", 2, 48, 3),
    ]

    runtime.reset()
    assert observer.reset_calls == 2
