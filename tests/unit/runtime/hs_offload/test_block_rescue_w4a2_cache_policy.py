from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

import deepspeed.runtime.hs_offload.runtime as hs_runtime_mod
from deepspeed.runtime.hs_offload.block_rescue_w4a2 import BLOCK_RESCUE_W4A2_CODEC_NAME
from deepspeed.runtime.hs_offload.runtime import HSOffloadRuntime


def _make_runtime_for_cache_tests(max_entries: int = 128, num_layers: int = 32) -> HSOffloadRuntime:
    runtime = HSOffloadRuntime.__new__(HSOffloadRuntime)
    runtime.config = SimpleNamespace(
        block_size=64,
        hidden_dim=256,
        codec_name=BLOCK_RESCUE_W4A2_CODEC_NAME,
        quant_group_size=64,
    )
    runtime.store = SimpleNamespace(
        num_layers=int(num_layers),
        block_size=64,
        hidden_dim=256,
        codec_name=BLOCK_RESCUE_W4A2_CODEC_NAME,
        outlier_k=10,
        codec=SimpleNamespace(group_size=64, outlier_k=10),
    )
    runtime._block_rescue_w4a2_metadata_cache = OrderedDict()
    runtime._block_rescue_w4a2_native_staging_cache = OrderedDict()
    runtime._block_rescue_w4a2_native_staging_recent_layers = OrderedDict()
    runtime._block_rescue_w4a2_native_staging_window_active_keys = set()
    runtime._block_rescue_w4a2_native_staging_scope_keys = set()
    runtime._block_rescue_w4a2_native_staging_prefetch_streams = {}
    runtime._block_rescue_w4a2_metadata_cache_epoch = 0
    runtime._block_rescue_w4a2_metadata_cache_configured_max_entries = int(max_entries)
    runtime._block_rescue_w4a2_metadata_cache_max_entries = int(max_entries)
    runtime._block_rescue_w4a2_native_staging_cache_live_bytes = 0
    runtime._block_rescue_w4a2_native_staging_scope_depth = 0
    runtime._block_rescue_w4a2_native_staging_use_counter = 0
    runtime._block_rescue_w4a2_metadata_time_s = 0.0
    runtime._block_rescue_w4a2_metadata_lookup_time_s = 0.0
    runtime._block_rescue_w4a2_metadata_build_time_s = 0.0
    runtime._block_rescue_w4a2_native_staging_lookup_time_s = 0.0
    runtime._block_rescue_w4a2_descriptor_time_s = 0.0
    runtime._block_rescue_w4a2_metadata_cache_hit = 0
    runtime._block_rescue_w4a2_metadata_cache_miss = 0
    runtime._block_rescue_w4a2_metadata_build_calls = 0
    runtime._block_rescue_w4a2_metadata_reuse_calls = 0
    runtime._block_rescue_w4a2_native_staging_build_calls = 0
    runtime._block_rescue_w4a2_native_staging_reuse_calls = 0
    runtime._block_rescue_w4a2_native_staging_bytes_total = 0
    runtime._block_rescue_w4a2_native_staging_cache_hit = 0
    runtime._block_rescue_w4a2_native_staging_cache_miss = 0
    runtime._block_rescue_w4a2_native_staging_cache_evict = 0
    runtime._block_rescue_w4a2_native_staging_prefetch_attempts = 0
    runtime._block_rescue_w4a2_native_staging_prefetch_hits = 0
    runtime._block_rescue_w4a2_native_staging_prefetch_misses = 0
    runtime._block_rescue_w4a2_native_staging_prefetch_scheduled = 0
    runtime._block_rescue_w4a2_native_staging_prefetch_no_metadata = 0
    runtime._block_rescue_w4a2_native_staging_prefetch_already_ready = 0
    runtime._block_rescue_w4a2_native_staging_prefetch_already_inflight = 0
    runtime._block_rescue_w4a2_native_staging_prefetch_completed = 0
    runtime._block_rescue_w4a2_native_staging_prefetch_hit_ready = 0
    runtime._block_rescue_w4a2_native_staging_prefetch_hit_inflight = 0
    runtime._block_rescue_w4a2_native_staging_prefetch_wait_count = 0
    runtime._block_rescue_w4a2_native_staging_prefetch_stream_scheduled_bytes = 0
    runtime._block_rescue_w4a2_native_staging_prefetch_skip_no_layer = 0
    runtime._block_rescue_w4a2_native_staging_prefetch_skip_no_chunks = 0
    runtime._block_rescue_w4a2_native_staging_prefetch_failures = 0
    runtime._block_rescue_w4a2_native_staging_window_evicted_entries = 0
    runtime._block_rescue_w4a2_native_staging_prefetch_time_s = 0.0
    runtime._block_rescue_w4a2_native_staging_event_pairs = []
    runtime._block_rescue_w4a2_native_staging_prefetch_wait_event_pairs = []
    runtime._block_rescue_w4a2_metadata_num_chunks_total = 0
    runtime._block_rescue_w4a2_metadata_payload_bytes_total = 0
    return runtime


def _make_compressed_past(batch_size: int, layer_idx: int = 0):
    chunks_by_batch = []
    for batch_idx in range(int(batch_size)):
        payload = torch.full((8,), batch_idx + layer_idx + 1, dtype=torch.uint8)
        chunks_by_batch.append(
            [
                SimpleNamespace(
                    payload=payload,
                    actual_bytes=int(payload.numel()),
                    token_start=0,
                    token_len=64,
                    global_block_id=int((layer_idx + 1) * 1000 + batch_idx),
                    source_layer_idx=int(layer_idx),
                    requested_layer_idx=int(layer_idx),
                    chunk_kind="encoded",
                )
            ]
        )
    return SimpleNamespace(
        codec_name=BLOCK_RESCUE_W4A2_CODEC_NAME,
        chunks_by_batch=chunks_by_batch,
        hidden_dim=256,
        block_size=64,
        outlier_k=10,
        layer_idx=int(layer_idx),
        group_size=64,
    )


class _PrefetchStore:
    def __init__(self, *, batch_size: int, num_layers: int):
        self.num_layers = int(num_layers)
        self.block_size = 64
        self.hidden_dim = 256
        self.codec_name = BLOCK_RESCUE_W4A2_CODEC_NAME
        self.outlier_k = 10
        self.codec = SimpleNamespace(group_size=64, outlier_k=10)
        self._layers = {}
        for layer_idx in range(int(num_layers)):
            compressed_past = _make_compressed_past(batch_size=batch_size, layer_idx=layer_idx)
            logical_chunks = []
            for batch_idx, batch_chunks in enumerate(compressed_past.chunks_by_batch):
                logical_chunks.append(
                    [
                        SimpleNamespace(
                            payload=chunk.payload,
                            actual_bytes=chunk.actual_bytes,
                            batch_idx=int(batch_idx),
                            global_block_id=int(chunk.global_block_id),
                            source_layer_idx=int(layer_idx),
                            chunk_kind="encoded",
                            ready_event=None,
                        )
                        for chunk in batch_chunks
                    ]
                )
            self._layers[layer_idx] = SimpleNamespace(
                layer_idx=int(layer_idx),
                encoded_chunks_by_batch=logical_chunks,
            )

    def has_layer(self, layer_idx: int) -> bool:
        return int(layer_idx) in self._layers

    def get_past_hiddens(self, layer_idx: int):
        return self._layers.get(int(layer_idx))

    def _resolve_logical_chunk(self, layer_idx: int, chunk):
        del layer_idx
        return chunk


def _install_fake_builders(monkeypatch, *, staging_nbytes: int = 64):
    build_counter = {"count": 0}
    staging_counter = {"count": 0}

    def _fake_build_batch_metadata(*, batch_chunks, hidden_dim, chunk_tokens, outlier_k, device, rescue_k):
        del hidden_dim, chunk_tokens, outlier_k, device, rescue_k
        build_counter["count"] += 1
        encoded_len = max(int(chunk.token_start) + int(chunk.token_len) for chunk in batch_chunks)
        return SimpleNamespace(
            payloads=torch.empty((len(batch_chunks), 1), dtype=torch.uint8),
            payload_lengths=torch.ones((len(batch_chunks),), dtype=torch.int32),
            token_chunk_indices=torch.zeros((encoded_len,), dtype=torch.int32),
            token_local_indices=torch.arange(encoded_len, dtype=torch.int32),
            rescue_indices_offsets=torch.empty((0,), dtype=torch.int32),
            rescue_values_offsets=torch.empty((0,), dtype=torch.int32),
            int4_scale_offsets=torch.empty((0,), dtype=torch.int32),
            int4_min_offsets=torch.empty((0,), dtype=torch.int32),
            int4_payload_offsets=torch.empty((0,), dtype=torch.int32),
            int2_scale_offsets=torch.empty((0,), dtype=torch.int32),
            int2_min_offsets=torch.empty((0,), dtype=torch.int32),
            int2_payload_offsets=torch.empty((0,), dtype=torch.int32),
            int4_block_ordinals=torch.empty((0,), dtype=torch.int32),
            int2_block_ordinals=torch.empty((0,), dtype=torch.int32),
            hidden_dim=256,
            chunk_tokens=64,
            outlier_k=10,
            encoded_len=int(encoded_len),
            native_staging=None,
            cache_signature=None,
        )

    def _fake_ensure_native_staging(metadata):
        if getattr(metadata, "native_staging", None) is not None:
            return metadata.native_staging
        staging_counter["count"] += 1
        metadata.native_staging = SimpleNamespace(
            tag=f"staging-{staging_counter['count']}",
            nbytes=int(staging_nbytes),
        )
        return metadata.native_staging

    monkeypatch.setattr(hs_runtime_mod, "build_block_rescue_w4a2_batch_metadata", _fake_build_batch_metadata)
    monkeypatch.setattr(hs_runtime_mod, "ensure_block_rescue_w4a2_native_staging", _fake_ensure_native_staging)
    monkeypatch.setattr(
        hs_runtime_mod,
        "block_rescue_w4a2_native_staging_nbytes",
        lambda staging: int(getattr(staging, "nbytes", 0)),
    )
    return build_counter, staging_counter


class _FakeCudaEvent:
    def __init__(self, *args, **kwargs):
        del args, kwargs
        self.recorded_on = None
        self.waited_by = []

    def record(self, stream=None):
        self.recorded_on = stream

    def synchronize(self):
        return None

    def elapsed_time(self, other):
        del other
        return 0.0


class _FakeCudaStream:
    def __init__(self, name: str):
        self.name = str(name)
        self.waited_events = []

    def wait_event(self, event):
        self.waited_events.append(event)
        if hasattr(event, "waited_by"):
            event.waited_by.append(self.name)


class _FakeCudaContext:
    def __init__(self, state, stream):
        self._state = state
        self._stream = stream
        self._prev = None

    def __enter__(self):
        self._prev = self._state["current"]
        self._state["current"] = self._stream
        return self._stream

    def __exit__(self, exc_type, exc, tb):
        del exc_type, exc, tb
        self._state["current"] = self._prev
        return False


def _install_fake_cuda(monkeypatch):
    state = {
        "compute": _FakeCudaStream("compute"),
        "prefetch": _FakeCudaStream("prefetch"),
    }
    state["current"] = state["compute"]

    monkeypatch.setattr(hs_runtime_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(hs_runtime_mod.torch.cuda, "Event", _FakeCudaEvent)
    monkeypatch.setattr(hs_runtime_mod.torch.cuda, "current_stream", lambda device=None: state["current"])
    monkeypatch.setattr(hs_runtime_mod.torch.cuda, "stream", lambda stream: _FakeCudaContext(state, stream))
    return state


@pytest.fixture(autouse=True)
def _disable_hs_profile(monkeypatch):
    monkeypatch.setenv("HS_PROFILE", "0")


def test_block_rescue_metadata_cache_auto_entries_prevents_bs8_thrashing(monkeypatch):
    monkeypatch.setenv("HS_BLOCK_RESCUE_W4A2_METADATA_CACHE", "1")
    monkeypatch.setenv("HS_BLOCK_RESCUE_W4A2_METADATA_CACHE_AUTO_ENTRIES", "1")
    monkeypatch.setenv("HS_BLOCK_RESCUE_W4A2_METADATA_CACHE_MAX_ENTRIES", "128")
    runtime = _make_runtime_for_cache_tests(max_entries=128, num_layers=32)
    build_counter, _ = _install_fake_builders(monkeypatch)

    compressed_past_a = _make_compressed_past(batch_size=8, layer_idx=0)
    metadata_first = [
        runtime._get_or_build_block_rescue_w4a2_batch_metadata(compressed_past_a, batch_idx, torch.device("cpu"))
        for batch_idx in range(8)
    ]
    compressed_past_b = _make_compressed_past(batch_size=8, layer_idx=0)
    metadata_second = [
        runtime._get_or_build_block_rescue_w4a2_batch_metadata(compressed_past_b, batch_idx, torch.device("cpu"))
        for batch_idx in range(8)
    ]

    assert runtime._block_rescue_w4a2_metadata_cache_max_entries == 256
    assert build_counter["count"] == 8
    assert runtime._block_rescue_w4a2_metadata_cache_miss == 8
    assert runtime._block_rescue_w4a2_metadata_cache_hit == 8
    assert all(meta_b is meta_a for meta_a, meta_b in zip(metadata_first, metadata_second))


def test_block_rescue_native_staging_cache_full_reuses_across_metadata_hits(monkeypatch):
    monkeypatch.setenv("HS_BLOCK_RESCUE_W4A2_METADATA_CACHE", "1")
    monkeypatch.setenv("HS_BLOCK_RESCUE_W4A2_NATIVE_STAGING_CACHE_MODE", "full")
    runtime = _make_runtime_for_cache_tests(max_entries=128, num_layers=32)
    _, staging_counter = _install_fake_builders(monkeypatch)

    meta_a = runtime._get_or_build_block_rescue_w4a2_batch_metadata(
        _make_compressed_past(batch_size=1, layer_idx=0),
        0,
        torch.device("cpu"),
    )
    runtime._begin_block_rescue_w4a2_native_staging_scope()
    staging_a = runtime._get_or_build_block_rescue_w4a2_native_staging(meta_a)
    runtime._end_block_rescue_w4a2_native_staging_scope(current_layer_idx=0)

    meta_b = runtime._get_or_build_block_rescue_w4a2_batch_metadata(
        _make_compressed_past(batch_size=1, layer_idx=0),
        0,
        torch.device("cpu"),
    )
    runtime._begin_block_rescue_w4a2_native_staging_scope()
    staging_b = runtime._get_or_build_block_rescue_w4a2_native_staging(meta_b)
    runtime._end_block_rescue_w4a2_native_staging_scope(current_layer_idx=0)

    assert meta_b is meta_a
    assert staging_b is staging_a
    assert staging_counter["count"] == 1
    assert runtime._block_rescue_w4a2_native_staging_cache_hit == 1
    assert runtime._block_rescue_w4a2_native_staging_cache_miss == 1
    assert runtime._block_rescue_w4a2_native_staging_cache_live_entries() == 1


def test_block_rescue_native_staging_cache_ephemeral_keeps_score_value_reuse_only(monkeypatch):
    monkeypatch.setenv("HS_BLOCK_RESCUE_W4A2_METADATA_CACHE", "1")
    monkeypatch.setenv("HS_BLOCK_RESCUE_W4A2_NATIVE_STAGING_CACHE_MODE", "ephemeral")
    runtime = _make_runtime_for_cache_tests(max_entries=128, num_layers=32)
    _, staging_counter = _install_fake_builders(monkeypatch)

    compressed_past = _make_compressed_past(batch_size=1, layer_idx=0)
    metadata = runtime._get_or_build_block_rescue_w4a2_batch_metadata(compressed_past, 0, torch.device("cpu"))

    runtime._begin_block_rescue_w4a2_native_staging_scope()
    staging_first = runtime._get_or_build_block_rescue_w4a2_native_staging(metadata)
    staging_second = runtime._get_or_build_block_rescue_w4a2_native_staging(metadata)
    runtime._end_block_rescue_w4a2_native_staging_scope(current_layer_idx=0)

    assert staging_second is staging_first
    assert staging_counter["count"] == 1
    assert runtime._block_rescue_w4a2_native_staging_cache_hit == 1
    assert runtime._block_rescue_w4a2_native_staging_cache_miss == 1
    assert runtime._block_rescue_w4a2_native_staging_cache_live_entries() == 0
    assert metadata.native_staging is None

    metadata_again = runtime._get_or_build_block_rescue_w4a2_batch_metadata(
        _make_compressed_past(batch_size=1, layer_idx=0),
        0,
        torch.device("cpu"),
    )
    runtime._begin_block_rescue_w4a2_native_staging_scope()
    staging_third = runtime._get_or_build_block_rescue_w4a2_native_staging(metadata_again)
    runtime._end_block_rescue_w4a2_native_staging_scope(current_layer_idx=0)

    assert metadata_again is metadata
    assert staging_third is not staging_first
    assert staging_counter["count"] == 2


def test_block_rescue_native_staging_window_prefetch_reuses_future_layers(monkeypatch):
    monkeypatch.setenv("HS_BLOCK_RESCUE_W4A2_METADATA_CACHE", "1")
    monkeypatch.setenv("HS_BLOCK_RESCUE_W4A2_NATIVE_STAGING_CACHE_MODE", "window")
    monkeypatch.setenv("HS_BLOCK_RESCUE_W4A2_NATIVE_STAGING_WINDOW_LAYERS", "2")

    runtime_window = _make_runtime_for_cache_tests(max_entries=128, num_layers=4)
    runtime_window.store = _PrefetchStore(batch_size=2, num_layers=4)
    build_counter, staging_counter = _install_fake_builders(monkeypatch)
    fake_cuda = _install_fake_cuda(monkeypatch)
    monkeypatch.setattr(
        runtime_window,
        "_get_block_rescue_w4a2_native_staging_prefetch_stream",
        lambda device: fake_cuda["prefetch"],
    )

    runtime_window._schedule_block_rescue_w4a2_native_staging_prefetch(
        current_layer_idx=0,
        device=torch.device("cpu"),
    )

    assert build_counter["count"] == 4
    assert staging_counter["count"] == 4
    assert runtime_window._block_rescue_w4a2_native_staging_prefetch_attempts == 4
    assert runtime_window._block_rescue_w4a2_native_staging_prefetch_hits == 0
    assert runtime_window._block_rescue_w4a2_native_staging_prefetch_misses == 4
    assert runtime_window._block_rescue_w4a2_native_staging_prefetch_scheduled == 4
    assert runtime_window._block_rescue_w4a2_native_staging_prefetch_stream_scheduled_bytes == 256
    assert runtime_window._block_rescue_w4a2_native_staging_cache_live_entries() == 4
    assert runtime_window._block_rescue_w4a2_native_staging_window_active_entries() == 4
    assert runtime_window._block_rescue_w4a2_native_staging_window_prefetched_entries() == 4
    prefetched_layer1_record = next(
        record
        for record in runtime_window._block_rescue_w4a2_native_staging_cache.values()
        if int(record.layer_idx) == 1 and int(record.batch_idx) == 0
    )
    assert prefetched_layer1_record.in_flight is True

    metadata_future = runtime_window._get_or_build_block_rescue_w4a2_batch_metadata(
        _make_compressed_past(batch_size=2, layer_idx=1),
        0,
        torch.device("cpu"),
    )
    staging_future = runtime_window._get_or_build_block_rescue_w4a2_native_staging(metadata_future)

    assert metadata_future.cache_signature in runtime_window._block_rescue_w4a2_native_staging_cache
    assert staging_future.tag == "staging-1"
    assert staging_counter["count"] == 4
    assert runtime_window._block_rescue_w4a2_native_staging_cache_hit >= 1
    assert runtime_window._block_rescue_w4a2_native_staging_prefetch_hit_inflight == 1
    assert runtime_window._block_rescue_w4a2_native_staging_prefetch_wait_count == 1
    assert runtime_window._block_rescue_w4a2_native_staging_prefetch_completed == 1
    assert fake_cuda["compute"].waited_events
    record_future = runtime_window._block_rescue_w4a2_native_staging_cache[metadata_future.cache_signature]
    assert record_future.in_flight is False

    runtime_window._schedule_block_rescue_w4a2_native_staging_prefetch(
        current_layer_idx=1,
        device=torch.device("cpu"),
    )
    runtime_window._enforce_block_rescue_w4a2_native_staging_cache_policy(current_layer_idx=1)

    assert runtime_window._block_rescue_w4a2_native_staging_prefetch_attempts == 8
    assert runtime_window._block_rescue_w4a2_native_staging_prefetch_hits == 2
    assert runtime_window._block_rescue_w4a2_native_staging_prefetch_misses == 6
    assert runtime_window._block_rescue_w4a2_native_staging_prefetch_already_ready == 0
    assert runtime_window._block_rescue_w4a2_native_staging_prefetch_already_inflight == 2
    assert runtime_window._block_rescue_w4a2_native_staging_prefetch_scheduled == 6
    assert runtime_window._block_rescue_w4a2_native_staging_cache_live_entries() == 4
    assert runtime_window._block_rescue_w4a2_native_staging_window_active_entries() == 4
    assert runtime_window._block_rescue_w4a2_native_staging_window_evicted_entries >= 2


def test_block_rescue_native_staging_window_prefetch_missing_future_layer_falls_back(monkeypatch):
    monkeypatch.setenv("HS_BLOCK_RESCUE_W4A2_METADATA_CACHE", "1")
    monkeypatch.setenv("HS_BLOCK_RESCUE_W4A2_NATIVE_STAGING_CACHE_MODE", "window")
    monkeypatch.setenv("HS_BLOCK_RESCUE_W4A2_NATIVE_STAGING_WINDOW_LAYERS", "2")

    runtime_window = _make_runtime_for_cache_tests(max_entries=128, num_layers=2)
    runtime_window.store = SimpleNamespace(
        num_layers=2,
        block_size=64,
        hidden_dim=256,
        codec_name=BLOCK_RESCUE_W4A2_CODEC_NAME,
        outlier_k=10,
        codec=SimpleNamespace(group_size=64, outlier_k=10),
        has_layer=lambda layer_idx: int(layer_idx) == 0,
        get_past_hiddens=lambda layer_idx: None,
    )
    build_counter, staging_counter = _install_fake_builders(monkeypatch)
    fake_cuda = _install_fake_cuda(monkeypatch)
    monkeypatch.setattr(
        runtime_window,
        "_get_block_rescue_w4a2_native_staging_prefetch_stream",
        lambda device: fake_cuda["prefetch"],
    )

    runtime_window._schedule_block_rescue_w4a2_native_staging_prefetch(
        current_layer_idx=0,
        device=torch.device("cpu"),
    )

    assert runtime_window._block_rescue_w4a2_native_staging_prefetch_attempts == 0
    assert runtime_window._block_rescue_w4a2_native_staging_prefetch_no_metadata == 1
    assert runtime_window._block_rescue_w4a2_native_staging_prefetch_skip_no_layer == 1

    metadata = runtime_window._get_or_build_block_rescue_w4a2_batch_metadata(
        _make_compressed_past(batch_size=1, layer_idx=0),
        0,
        torch.device("cpu"),
    )
    runtime_window._begin_block_rescue_w4a2_native_staging_scope()
    staging = runtime_window._get_or_build_block_rescue_w4a2_native_staging(metadata)
    runtime_window._end_block_rescue_w4a2_native_staging_scope(current_layer_idx=0)

    assert build_counter["count"] == 1
    assert staging_counter["count"] == 1
    assert staging is metadata.native_staging or staging is not None


def test_block_rescue_native_staging_cache_budget(monkeypatch):
    monkeypatch.setenv("HS_BLOCK_RESCUE_W4A2_METADATA_CACHE", "1")
    monkeypatch.setenv("HS_BLOCK_RESCUE_W4A2_NATIVE_STAGING_CACHE_MODE", "budget")
    monkeypatch.setenv("HS_BLOCK_RESCUE_W4A2_NATIVE_STAGING_CACHE_MAX_BYTES", "120")

    runtime_budget = _make_runtime_for_cache_tests(max_entries=128, num_layers=32)
    _, staging_counter_budget = _install_fake_builders(monkeypatch, staging_nbytes=80)

    for layer_idx in (0, 1):
        metadata = runtime_budget._get_or_build_block_rescue_w4a2_batch_metadata(
            _make_compressed_past(batch_size=1, layer_idx=layer_idx),
            0,
            torch.device("cpu"),
        )
        runtime_budget._begin_block_rescue_w4a2_native_staging_scope()
        runtime_budget._get_or_build_block_rescue_w4a2_native_staging(metadata)
        runtime_budget._end_block_rescue_w4a2_native_staging_scope(current_layer_idx=layer_idx)

    assert staging_counter_budget["count"] == 2
    assert runtime_budget._block_rescue_w4a2_native_staging_cache_live_bytes <= 120
    assert runtime_budget._block_rescue_w4a2_native_staging_cache_live_entries() == 1
    assert runtime_budget._block_rescue_w4a2_native_staging_cache_evict >= 1
