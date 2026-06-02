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
from deepspeed.runtime.hs_offload.block_w4a2 import (
    BLOCK_W4A2_CODEC_NAME,
    estimate_block_w4a2_chunk_payload_bytes,
)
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
        triton_chunk_size=32,
    )


def _make_block_w4a2_store_test_config(
    *,
    max_gen_len: int = 64,
    hidden_dim: int = 4096,
    quant_group_size: int = 64,
    outlier_k: int = 10,
    num_layers: int = 2,
) -> HSOffloadConfig:
    return HSOffloadConfig(
        enabled=True,
        max_gen_len=max_gen_len,
        store_dtype=torch.float16,
        device="cuda",
        block_size=64,
        codec_name=BLOCK_W4A2_CODEC_NAME,
        outlier_k=outlier_k,
        quant_group_size=quant_group_size,
        hidden_dim=hidden_dim,
        stage_slots=2,
        async_store=False,
        async_compression=False,
        decode_hidden_prefetch_overlap=True,
        triton_chunk_size=32,
        num_layers=num_layers,
    )


def _manual_block_w4a2_full_chunk_payload_bytes(
    *,
    hidden_dim: int,
    token_block_size: int,
    dim_block_size: int,
    hot_blocks_per_token_block: int,
    rescue_k: int,
    chunk_tokens: int = 64,
) -> int:
    num_token_blocks = chunk_tokens // token_block_size
    num_dim_blocks = hidden_dim // dim_block_size
    num_total_blocks = num_token_blocks * num_dim_blocks
    num_hot_blocks = num_token_blocks * hot_blocks_per_token_block
    num_cold_blocks = num_total_blocks - num_hot_blocks
    return int(
        chunk_tokens * rescue_k * 2
        + chunk_tokens * rescue_k * 2
        + num_token_blocks * num_dim_blocks
        + num_hot_blocks * token_block_size * 2
        + num_hot_blocks * token_block_size * 2
        + num_hot_blocks * token_block_size * dim_block_size // 2
        + num_cold_blocks * token_block_size * 2
        + num_cold_blocks * token_block_size * 2
        + num_cold_blocks * token_block_size * dim_block_size // 4
    )


def _expected_block_w4a2_compact_state(
    *,
    prompt_len: int,
    gen_len: int,
    batch_size: int,
    num_layers: int,
    chunk_payload_bytes: int,
    chunk_tokens: int = 64,
) -> dict[str, int]:
    decode_steps = max(int(gen_len) - 1, 0)
    prefill_chunks = int(prompt_len) // int(chunk_tokens)
    initial_tail = int(prompt_len) % int(chunk_tokens)
    decode_flush_chunks = (initial_tail + decode_steps) // int(chunk_tokens)
    final_tail = (initial_tail + decode_steps) % int(chunk_tokens)
    chunks_per_layer_batch = prefill_chunks + decode_flush_chunks
    scale = int(batch_size) * int(num_layers)
    return {
        "decode_steps": decode_steps,
        "prefill_chunks": prefill_chunks,
        "initial_tail": initial_tail,
        "decode_flush_chunks": decode_flush_chunks,
        "final_tail": final_tail,
        "chunks_per_layer_batch": chunks_per_layer_batch,
        "expected_arena_bytes": scale * chunks_per_layer_batch * int(chunk_payload_bytes),
        "expected_compact_chunks_total": scale * chunks_per_layer_batch,
        "expected_decode_flush_chunks_total": scale * decode_flush_chunks,
        "expected_active_tail_tokens_total": scale * final_tail,
    }


def _run_block_w4a2_prefill_decode_case(
    *,
    prompt_len: int,
    gen_len: int,
    batch_size: int = 1,
    num_layers: int = 2,
    hidden_dim: int = 4096,
    quant_group_size: int = 64,
    outlier_k: int = 10,
) -> tuple[CPUHiddenStore, dict[str, int]]:
    hs_test_config = _make_block_w4a2_store_test_config(
        max_gen_len=int(prompt_len + gen_len),
        hidden_dim=hidden_dim,
        quant_group_size=quant_group_size,
        outlier_k=outlier_k,
        num_layers=num_layers,
    )
    store = CPUHiddenStore(hs_test_config)
    chunk_payload_bytes = estimate_block_w4a2_chunk_payload_bytes(
        chunk_tokens=64,
        hidden_dim=hidden_dim,
        token_block_size=64,
        dim_block_size=quant_group_size,
        hot_blocks_per_token_block=outlier_k,
        rescue_k=1,
        token_len=64,
    )
    expected = _expected_block_w4a2_compact_state(
        prompt_len=prompt_len,
        gen_len=gen_len,
        batch_size=batch_size,
        num_layers=num_layers,
        chunk_payload_bytes=chunk_payload_bytes,
    )

    prefill_hidden = torch.randn(batch_size, prompt_len, hidden_dim, device="cuda", dtype=torch.float16)
    for layer_idx in range(num_layers):
        store.append_prefill(layer_idx, prefill_hidden.clone())

    for _ in range(expected["decode_steps"]):
        decode_hidden = torch.randn(batch_size, 1, hidden_dim, device="cuda", dtype=torch.float16)
        for layer_idx in range(num_layers):
            store.append_decode_token(layer_idx, decode_hidden.clone())

    return store, expected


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


def test_staging_compressed_only_restore_skips_full_hidden_materialization():
    hs_test_config = _make_store_test_config(async_store=False, async_compression=False)
    hs_test_config.block_size = 2
    store = CPUHiddenStore(hs_test_config)
    staging = GPUStageManager(hs_test_config)

    prefill_hidden = torch.randn(1, 2, hs_test_config.hidden_dim, device="cuda", dtype=torch.float16)
    decode_hidden = torch.randn(1, 1, hs_test_config.hidden_dim, device="cuda", dtype=torch.float16)

    store.append_prefill(0, prefill_hidden)
    store.append_decode_token(0, decode_hidden)

    past_hiddens = store.get_past_hiddens(0)
    restored = staging.async_restore_and_decode(past_hiddens, store.codec, decode_hidden=False)
    staging.sync_compute_stream(restored.slot_idx)

    assert restored.restored_hidden is None
    assert restored.compressed_past is not None
    assert restored.compressed_past.encoded_chunk_count == 1
    assert restored.compressed_past.active_tail_lens.tolist() == [1]
    assert torch.allclose(
        restored.compressed_past.active_tail_gpu[:, :1],
        decode_hidden,
        atol=0.0,
        rtol=0.0,
    )

    profile = staging.decompression_profile()
    assert profile["compressed_only_restore_count"] == 1.0
    assert profile["full_hidden_restore_count"] == 0.0
    assert profile["full_hidden_decode_block_count"] == 0.0
    assert profile["compressed_payload_h2d_bytes"] > 0.0
    assert profile["active_tail_copy_bytes"] > 0.0


def test_staging_compressed_only_restore_builds_cached_metadata_for_each_batch():
    hs_test_config = _make_store_test_config(async_store=False, async_compression=False)
    hs_test_config.block_size = 2
    hs_test_config.hidden_dim = 8
    store = CPUHiddenStore(hs_test_config)
    staging = GPUStageManager(hs_test_config)

    prefill_hidden = torch.randn(2, 2, hs_test_config.hidden_dim, device="cuda", dtype=torch.float16)
    decode_hidden = torch.randn(2, 1, hs_test_config.hidden_dim, device="cuda", dtype=torch.float16)

    store.append_prefill(0, prefill_hidden)
    store.append_decode_token(0, decode_hidden)

    past_hiddens = store.get_past_hiddens(0)
    restored = staging.async_restore_and_decode(past_hiddens, store.codec, decode_hidden=False)
    staging.sync_compute_stream(restored.slot_idx)

    compressed_past = restored.compressed_past
    assert compressed_past is not None
    assert compressed_past.payloads_by_batch is not None
    assert compressed_past.token_starts_by_batch is not None
    assert compressed_past.token_lens_by_batch is not None
    assert compressed_past.encoded_lens_by_batch == [2, 2]

    for batch_idx in range(2):
        payloads = compressed_past.payloads_by_batch[batch_idx]
        token_starts = compressed_past.token_starts_by_batch[batch_idx]
        token_lens = compressed_past.token_lens_by_batch[batch_idx]
        assert payloads.is_contiguous()
        assert payloads.device.type == "cuda"
        assert int(payloads.size(0)) == 1
        assert token_starts.dtype == torch.int32
        assert token_lens.dtype == torch.int32
        assert token_starts.device.type == "cuda"
        assert token_lens.device.type == "cuda"
        assert token_starts.tolist() == [0]
        assert token_lens.tolist() == [2]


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


def test_block_w4a2_chunk_payload_estimator_matches_current_codec_layout():
    expected = estimate_block_w4a2_chunk_payload_bytes(
        chunk_tokens=64,
        hidden_dim=4096,
        token_block_size=64,
        dim_block_size=64,
        hot_blocks_per_token_block=10,
        rescue_k=1,
    )
    assert expected == 92480
    with pytest.raises(ValueError, match="only supports full encoded chunks"):
        estimate_block_w4a2_chunk_payload_bytes(
            chunk_tokens=64,
            hidden_dim=4096,
            token_block_size=64,
            dim_block_size=64,
            hot_blocks_per_token_block=10,
            rescue_k=1,
            token_len=32,
        )


@pytest.mark.parametrize(
    "hidden_dim,outlier_k,expected_bytes",
    [
        (4096, 10, 92480),
        (2048, 10, 51488),
        (4096, 4, 86336),
        (4096, 16, 98624),
    ],
)
def test_block_w4a2_chunk_payload_formula_manual_variants(hidden_dim, outlier_k, expected_bytes):
    manual = _manual_block_w4a2_full_chunk_payload_bytes(
        hidden_dim=hidden_dim,
        token_block_size=64,
        dim_block_size=64,
        hot_blocks_per_token_block=outlier_k,
        rescue_k=1,
    )
    estimated = estimate_block_w4a2_chunk_payload_bytes(
        chunk_tokens=64,
        hidden_dim=hidden_dim,
        token_block_size=64,
        dim_block_size=64,
        hot_blocks_per_token_block=outlier_k,
        rescue_k=1,
        token_len=64,
    )

    assert manual == expected_bytes
    assert estimated == expected_bytes


def test_block_w4a2_chunk_payload_formula_invalid_variants_fail_fast():
    with pytest.raises(ValueError, match="hot_blocks_per_token_block cannot exceed"):
        estimate_block_w4a2_chunk_payload_bytes(
            chunk_tokens=64,
            hidden_dim=4096,
            token_block_size=64,
            dim_block_size=64,
            hot_blocks_per_token_block=65,
            rescue_k=1,
            token_len=64,
        )

    with pytest.raises(ValueError, match="hidden_dim=4100 must be divisible"):
        estimate_block_w4a2_chunk_payload_bytes(
            chunk_tokens=64,
            hidden_dim=4100,
            token_block_size=64,
            dim_block_size=64,
            hot_blocks_per_token_block=10,
            rescue_k=1,
            token_len=64,
        )

    with pytest.raises(ValueError, match="only supports dim_block_size=64"):
        estimate_block_w4a2_chunk_payload_bytes(
            chunk_tokens=64,
            hidden_dim=4096,
            token_block_size=64,
            dim_block_size=32,
            hot_blocks_per_token_block=10,
            rescue_k=1,
            token_len=64,
        )


@pytest.mark.parametrize(
    "hidden_dim,quant_group_size,outlier_k,expected_bytes",
    [
        (4096, 64, 10, 92480),
        (2048, 64, 10, 51488),
        (4096, 64, 4, 86336),
        (4096, 64, 16, 98624),
    ],
)
def test_block_w4a2_chunk_payload_formula_matches_actual_full_chunk_variants(
    hidden_dim,
    quant_group_size,
    outlier_k,
    expected_bytes,
):
    hs_test_config = _make_block_w4a2_store_test_config(
        hidden_dim=hidden_dim,
        quant_group_size=quant_group_size,
        outlier_k=outlier_k,
    )
    store = CPUHiddenStore(hs_test_config)

    chunk_hidden = torch.randn(64, hs_test_config.hidden_dim, device="cuda", dtype=torch.float16)
    encoded = store.codec.encode(chunk_hidden, 0, 0)
    estimated = estimate_block_w4a2_chunk_payload_bytes(
        chunk_tokens=64,
        hidden_dim=hs_test_config.hidden_dim,
        token_block_size=64,
        dim_block_size=quant_group_size,
        hot_blocks_per_token_block=outlier_k,
        rescue_k=1,
        token_len=64,
    )

    assert estimated == expected_bytes
    assert int(encoded.actual_bytes) == expected_bytes


def test_block_w4a2_chunk_payload_formula_unsupported_group_size_fails_fast():
    hs_test_config = _make_block_w4a2_store_test_config(quant_group_size=32)
    store = CPUHiddenStore(hs_test_config)
    chunk_hidden = torch.randn(64, hs_test_config.hidden_dim, device="cuda", dtype=torch.float16)
    encoded = store.codec.encode(chunk_hidden, 0, 0)

    assert int(encoded.actual_bytes) == 87424
    with pytest.raises(ValueError, match="only supports dim_block_size=64"):
        estimate_block_w4a2_chunk_payload_bytes(
            chunk_tokens=64,
            hidden_dim=hs_test_config.hidden_dim,
            token_block_size=64,
            dim_block_size=32,
            hot_blocks_per_token_block=10,
            rescue_k=1,
            token_len=64,
        )


def test_block_w4a2_partial_chunk_stays_in_active_tail_until_full():
    hs_test_config = _make_block_w4a2_store_test_config()
    store = CPUHiddenStore(hs_test_config)

    chunk_hidden = torch.randn(32, hs_test_config.hidden_dim, device="cuda", dtype=torch.float16)
    with pytest.raises(RuntimeError):
        store.codec.encode(chunk_hidden, 0, 0)

    prefill_hidden = torch.randn(1, 513, hs_test_config.hidden_dim, device="cuda", dtype=torch.float16)
    store.append_prefill(0, prefill_hidden)

    expected_chunk_bytes = estimate_block_w4a2_chunk_payload_bytes(
        chunk_tokens=64,
        hidden_dim=hs_test_config.hidden_dim,
        token_block_size=64,
        dim_block_size=64,
        hot_blocks_per_token_block=10,
        rescue_k=1,
        token_len=64,
    )
    expected_total_bytes = 8 * expected_chunk_bytes

    assert int(store.encoded_block_counts[0][0].item()) == 8
    assert int(store.active_block_lens[0][0].item()) == 1
    assert store.seq_len() == 513
    assert store.hidden_store_payload_arena_live_bytes() == expected_total_bytes
    assert store.hidden_store_payload_arena_capacity_bytes() == expected_total_bytes
    assert store.hidden_store_payload_arena_slack_bytes() == 0
    assert store.hidden_store_payload_arena_slack_ratio() == 1.0
    assert store._hidden_store_payload_arena_exact_alloc_count == 1
    assert store._hidden_store_payload_arena_exact_alloc_bytes == expected_total_bytes
    assert store._hidden_store_payload_arena_formula_estimate_count == 8
    assert store._hidden_store_payload_arena_formula_estimated_bytes == expected_total_bytes
    assert store._hidden_store_payload_arena_formula_validation_failures == 0
    assert store._hidden_store_payload_arena_growth_count == 0
    assert store.hidden_store_compact_chunks_total() == 8
    assert store.hidden_store_active_tail_tokens_total() == 1
    assert store._hidden_store_decode_flush_chunks_total == 0

    record = store._cuda_payload_arenas[(0, 0)]
    assert len(record["expected_lengths"]) == 8
    assert all(int(length) == expected_chunk_bytes for length in record["expected_lengths"])
    assert int(record.get("used_bytes", 0)) == expected_total_bytes
    assert int(record.get("capacity_bytes", 0)) == expected_total_bytes


@pytest.mark.parametrize(
    "prompt_len,gen_len,expected_chunks_per_layer_batch,expected_decode_flush_chunks,expected_final_tail",
    [
        (513, 64, 9, 1, 0),
        (500, 64, 8, 1, 51),
        (513, 1, 8, 0, 1),
        (512, 64, 8, 0, 63),
        (512, 65, 9, 1, 0),
        (512, 129, 10, 2, 0),
    ],
)
def test_block_w4a2_exact_allocation_prompt_tail_and_decode_flush(
    prompt_len,
    gen_len,
    expected_chunks_per_layer_batch,
    expected_decode_flush_chunks,
    expected_final_tail,
):
    store, expected = _run_block_w4a2_prefill_decode_case(prompt_len=prompt_len, gen_len=gen_len)

    assert expected["chunks_per_layer_batch"] == expected_chunks_per_layer_batch
    assert expected["decode_flush_chunks"] == expected_decode_flush_chunks
    assert expected["final_tail"] == expected_final_tail
    assert store.hidden_store_payload_arena_live_bytes() == expected["expected_arena_bytes"]
    assert store.hidden_store_payload_arena_capacity_bytes() == expected["expected_arena_bytes"]
    assert store.hidden_store_payload_arena_slack_bytes() == 0
    assert store.hidden_store_payload_arena_slack_ratio() == 1.0
    assert store._hidden_store_payload_arena_exact_alloc_count == 2
    assert store._hidden_store_payload_arena_exact_alloc_bytes == expected["expected_arena_bytes"]
    assert store._hidden_store_payload_arena_formula_estimate_count == expected["expected_compact_chunks_total"]
    assert store._hidden_store_payload_arena_formula_estimated_bytes == expected["expected_arena_bytes"]
    assert store._hidden_store_payload_arena_formula_validation_failures == 0
    assert store._hidden_store_payload_arena_growth_count == 0
    assert store.hidden_store_compact_chunks_total() == expected["expected_compact_chunks_total"]
    assert store.hidden_store_active_tail_tokens_total() == expected["expected_active_tail_tokens_total"]
    assert store._hidden_store_decode_flush_chunks_total == expected["expected_decode_flush_chunks_total"]

    compression_summary = store.compression_summary()
    assert compression_summary["hidden_store_payload_arena_live_bytes"] == float(expected["expected_arena_bytes"])
    assert compression_summary["hidden_store_payload_arena_capacity_bytes"] == float(expected["expected_arena_bytes"])
    assert compression_summary["hidden_store_payload_arena_slack_ratio"] == 1.0
    assert compression_summary["hidden_store_payload_arena_growth_count"] == 0.0
    assert compression_summary["hidden_store_payload_arena_formula_validation_failures"] == 0.0
    assert compression_summary["hidden_store_compact_chunks_total"] == float(expected["expected_compact_chunks_total"])
    assert compression_summary["hidden_store_active_tail_tokens_total"] == float(expected["expected_active_tail_tokens_total"])
    assert compression_summary["hidden_store_decode_flush_chunks_total"] == float(expected["expected_decode_flush_chunks_total"])


def test_cuda_payload_arena_block_w4a2_exact_allocation_preserves_chunk_views_and_reorder():
    hs_test_config = _make_block_w4a2_store_test_config()
    store = CPUHiddenStore(hs_test_config)

    prefill_hidden = torch.randn(2, 128, hs_test_config.hidden_dim, device="cuda", dtype=torch.float16)
    store.append_prefill(0, prefill_hidden)
    store.append_prefill(1, prefill_hidden.clone())

    expected_chunk_bytes = estimate_block_w4a2_chunk_payload_bytes(
        chunk_tokens=64,
        hidden_dim=hs_test_config.hidden_dim,
        token_block_size=64,
        dim_block_size=64,
        hot_blocks_per_token_block=10,
        rescue_k=1,
    )
    expected_total_bytes = 2 * 2 * 2 * expected_chunk_bytes

    assert store.hidden_store_payload_arena_live_bytes() == expected_total_bytes
    assert store.hidden_store_payload_arena_capacity_bytes() == expected_total_bytes
    assert store.hidden_store_payload_arena_slack_bytes() == 0
    assert store.hidden_store_payload_arena_slack_ratio() == 1.0
    assert store._hidden_store_payload_arena_exact_alloc_count == 4
    assert store._hidden_store_payload_arena_exact_alloc_bytes == expected_total_bytes
    assert store._hidden_store_payload_arena_formula_estimate_count == 8
    assert store._hidden_store_payload_arena_formula_estimated_bytes == expected_total_bytes
    assert store._hidden_store_payload_arena_formula_validation_failures == 0
    assert store._hidden_store_payload_arena_growth_count == 0
    assert store.hidden_store_compact_chunks_total() == 8
    assert store.hidden_store_active_tail_tokens_total() == 0
    assert store._hidden_store_decode_flush_chunks_total == 0

    for (layer_idx, batch_idx), record in store._cuda_payload_arenas.items():
        arena = record["arena"]
        owner_key = record["owner_key"]
        expected_lengths = tuple(record.get("expected_lengths", ()))
        assert len(expected_lengths) == 2
        assert all(length == expected_chunk_bytes for length in expected_lengths)
        assert int(record.get("next_chunk_idx", 0)) == len(expected_lengths)
        assert int(record.get("used_bytes", 0)) == int(record.get("capacity_bytes", 0))
        for chunk in record["chunks"]:
            assert chunk.payload_arena is arena
            assert chunk.payload_owner_key == owner_key
            assert chunk.payload.untyped_storage().data_ptr() == arena.untyped_storage().data_ptr()
            assert chunk.payload.storage_offset() == chunk.payload_offset
            assert chunk.actual_bytes == expected_chunk_bytes
        past = store.get_past_hiddens(layer_idx)
        assert past is not None
        assert len(past.encoded_chunks_by_batch[batch_idx]) > 0

    compression_summary = store.compression_summary()
    assert compression_summary["hidden_store_payload_arena_live_bytes"] == float(expected_total_bytes)
    assert compression_summary["hidden_store_payload_arena_capacity_bytes"] == float(expected_total_bytes)
    assert compression_summary["hidden_store_payload_arena_slack_bytes"] == 0.0
    assert compression_summary["hidden_store_payload_arena_slack_ratio"] == 1.0
    assert compression_summary["hidden_store_payload_arena_exact_alloc_count"] == 4.0
    assert compression_summary["hidden_store_payload_arena_exact_alloc_bytes"] == float(expected_total_bytes)
    assert compression_summary["hidden_store_payload_arena_formula_estimate_count"] == 8.0
    assert compression_summary["hidden_store_payload_arena_formula_estimated_bytes"] == float(expected_total_bytes)
    assert compression_summary["hidden_store_payload_arena_formula_validation_failures"] == 0.0
    assert compression_summary["hidden_store_payload_arena_growth_count"] == 0.0
    assert compression_summary["hidden_store_compact_chunks_total"] == 8.0
    assert compression_summary["hidden_store_active_tail_tokens_total"] == 0.0
    assert compression_summary["hidden_store_decode_flush_chunks_total"] == 0.0

    store.reorder_state(torch.tensor([1, 0], device="cuda", dtype=torch.long))
    assert store.hidden_store_payload_arena_capacity_bytes() == expected_total_bytes
    assert store.hidden_store_payload_arena_live_bytes() == expected_total_bytes
    assert store.hidden_store_payload_arena_slack_bytes() == 0
    for record in store._cuda_payload_arenas.values():
        arena = record["arena"]
        owner_key = record["owner_key"]
        assert int(record.get("used_bytes", 0)) == int(record.get("capacity_bytes", 0))
        for chunk in record["chunks"]:
            assert chunk.payload_arena is arena
            assert chunk.payload_owner_key == owner_key
            assert chunk.payload.untyped_storage().data_ptr() == arena.untyped_storage().data_ptr()
            assert chunk.payload.storage_offset() == chunk.payload_offset
