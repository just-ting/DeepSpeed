"""Tests for the HS hidden-store padded timeline contract.

Usage:
    PYTHONPATH=third-party/DeepSpeed:third-party/transformers/src \
    python -m pytest third-party/DeepSpeed/tests/unit/runtime/hs_offload/test_hs_store_padded_timeline.py -q

Example:
    python -m pytest \
      third-party/DeepSpeed/tests/unit/runtime/hs_offload/test_hs_store_padded_timeline.py \
      -q
"""

from __future__ import annotations

import pytest
import torch
from deepspeed.runtime.hs_offload.config import HSOffloadConfig
from deepspeed.runtime.hs_offload.hidden_store import CPUHiddenStore
from deepspeed.runtime.hs_offload.staging import GPUStageManager


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="HS hidden-store tests require CUDA.")


def _make_store_test_config(async_store: bool, async_compression: bool):
    return HSOffloadConfig(
        enabled=True,
        max_gen_len=64,
        store_dtype=torch.float16,
        device="cpu",
        block_size=1,
        codec_name="fp16",
        hidden_dim=16,
        stage_slots=2,
        async_store=bool(async_store),
        async_compression=bool(async_compression),
        decode_hidden_prefetch_overlap=True,
        use_triton_decode=True,
        triton_chunk_size=32,
    )


def test_hidden_store_tracks_padded_timeline_window(hs_test_config):
    store = CPUHiddenStore(hs_test_config)

    prefill_hidden = torch.randn(2, 6, hs_test_config.hidden_dim, device="cuda", dtype=torch.float16)
    decode_hidden = torch.randn(2, 1, hs_test_config.hidden_dim, device="cuda", dtype=torch.float16)

    store.append_prefill(0, prefill_hidden)
    store.append_prefill(1, prefill_hidden)

    assert store.seq_len() == 6
    assert torch.equal(store.seq_lens(), torch.tensor([6, 6], dtype=torch.long))

    layer0_past = store.get_past_hiddens(0)
    assert torch.equal(layer0_past.past_lens.cpu(), torch.tensor([6, 6], dtype=torch.long))

    store.append_decode_token(0, decode_hidden)
    assert store.seq_len() == 7
    assert torch.equal(store.seq_lens(), torch.tensor([7, 7], dtype=torch.long))

    layer1_past = store.get_past_hiddens(1)
    assert torch.equal(layer1_past.past_lens.cpu(), torch.tensor([6, 6], dtype=torch.long))

    store.append_decode_token(0, decode_hidden)
    assert store.seq_len() == 8
    with pytest.raises(RuntimeError, match="padded timeline"):
        store.get_past_hiddens(1)


def test_hidden_store_seq_lens_are_per_sample(hs_test_config):
    store = CPUHiddenStore(hs_test_config)
    prefill_hidden = torch.randn(2, 5, hs_test_config.hidden_dim, device="cuda", dtype=torch.float16)
    store.append_prefill(0, prefill_hidden)

    decode_hidden = torch.randn(2, 1, hs_test_config.hidden_dim, device="cuda", dtype=torch.float16)
    store.append_decode_token(0, decode_hidden)

    seq_lens = store.seq_lens()
    assert seq_lens is not None
    assert seq_lens.tolist() == [6, 6]
    assert store.seq_len() == 6


def test_hidden_store_uses_configured_num_layers_for_codec():
    hs_test_config = _make_store_test_config(async_store=False, async_compression=False)
    hs_test_config.num_layers = 13

    store = CPUHiddenStore(hs_test_config)

    assert store.num_layers == 13
    assert store.codec.num_layers == 13


def test_hidden_store_sync_offload_flush_has_no_ready_event():
    hs_test_config = _make_store_test_config(async_store=False, async_compression=False)
    store = CPUHiddenStore(hs_test_config)
    prefill_hidden = torch.empty(1, 0, hs_test_config.hidden_dim, device="cuda", dtype=torch.float16)
    decode_hidden = torch.randn(1, 1, hs_test_config.hidden_dim, device="cuda", dtype=torch.float16)

    store.append_prefill(0, prefill_hidden)
    store.append_decode_token(0, decode_hidden)

    assert len(store.store[0]) == 1
    assert store.store[0][0].ready_event is None


def test_hidden_store_async_offload_flush_has_ready_event():
    hs_test_config = _make_store_test_config(async_store=True, async_compression=False)
    store = CPUHiddenStore(hs_test_config)
    prefill_hidden = torch.empty(1, 0, hs_test_config.hidden_dim, device="cuda", dtype=torch.float16)
    decode_hidden = torch.randn(1, 1, hs_test_config.hidden_dim, device="cuda", dtype=torch.float16)

    store.append_prefill(0, prefill_hidden)
    store.append_decode_token(0, decode_hidden)

    assert len(store.store[0]) == 1
    assert store.store[0][0].ready_event is not None


def test_hidden_store_async_compression_preserves_flushed_blocks_after_active_block_reuse():
    hs_test_config = _make_store_test_config(async_store=True, async_compression=True)
    store = CPUHiddenStore(hs_test_config)
    staging = GPUStageManager(hs_test_config)

    prefill_hidden = torch.empty(1, 0, hs_test_config.hidden_dim, device="cuda", dtype=torch.float16)
    token0 = torch.randn(1, 1, hs_test_config.hidden_dim, device="cuda", dtype=torch.float16)
    token1 = torch.randn(1, 1, hs_test_config.hidden_dim, device="cuda", dtype=torch.float16)

    store.append_prefill(0, prefill_hidden)
    store.append_decode_token(0, token0)
    first_chunk = store.store[0][0]
    assert first_chunk.ready_event is not None

    store.append_decode_token(0, token1)
    past_hiddens = store.get_past_hiddens(0)
    restored = staging.async_restore_and_decode(past_hiddens, store.codec)
    staging.sync_compute_stream(restored.slot_idx)

    expected = torch.cat([token0, token1], dim=1)
    assert torch.allclose(restored.restored_hidden[:, :2], expected, atol=0.0, rtol=0.0)


def test_hidden_store_layer_alias_reuses_previous_layer_block_storage():
    hs_test_config = _make_store_test_config(async_store=False, async_compression=False)
    hs_test_config.block_size = 2
    hs_test_config.hidden_dim = 8
    hs_test_config.layer_alias_enabled = True
    hs_test_config.layer_alias_threshold = 0.999

    store = CPUHiddenStore(hs_test_config)
    staging = GPUStageManager(hs_test_config)

    prefill_hidden = torch.randn(1, 4, hs_test_config.hidden_dim, device="cuda", dtype=torch.float16)
    aliased_hidden = prefill_hidden.clone()

    store.append_prefill(0, prefill_hidden)
    store.append_prefill(1, aliased_hidden)

    assert len(store.store[0]) == 2
    assert len(store.store[1]) == 2
    assert all(not chunk.is_alias for chunk in store.store[0])
    assert all(chunk.is_alias for chunk in store.store[1])

    expected_bytes = sum(chunk.actual_bytes for chunk in store.store[0])
    assert store.cpu_encoded_bytes() == expected_bytes

    compression_summary = store.compression_summary()
    assert compression_summary["compressed_block_count"] == 2.0
    assert compression_summary["logical_block_count"] == 4.0
    assert compression_summary["aliased_block_count"] == 2.0
    assert compression_summary["physical_stored_layer_count"] == 1.0
    assert compression_summary["aliased_only_layer_count"] == 1.0

    past_hiddens = store.get_past_hiddens(1)
    restored = staging.async_restore_and_decode(past_hiddens, store.codec)
    staging.sync_compute_stream(restored.slot_idx)

    assert torch.allclose(restored.restored_hidden[:, :4], prefill_hidden, atol=0.0, rtol=0.0)

    alias_summary = store.layer_alias_summary()
    assert alias_summary["enabled"] is True
    assert alias_summary["physical_stored_layers"] == [0]
    assert alias_summary["aliased_layers"] == [1]
