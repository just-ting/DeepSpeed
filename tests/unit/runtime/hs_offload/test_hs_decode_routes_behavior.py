"""Route behavior tests for shared-control-plane HS decode.

Usage:
    PYTHONPATH=third-party/DeepSpeed:third-party/transformers/src \
    python -m pytest third-party/DeepSpeed/tests/unit/runtime/hs_offload/test_hs_decode_routes_behavior.py -q

Example:
    python -m pytest \
      third-party/DeepSpeed/tests/unit/runtime/hs_offload/test_hs_decode_routes_behavior.py \
      -k triton -q
"""

from __future__ import annotations

import sys
from types import MethodType, SimpleNamespace

import pytest
import torch

import deepspeed.runtime.hs_offload.runtime as hs_runtime_mod
from deepspeed.runtime.hs_offload.codecs import GroupedAsymINT2OutlierCodec, load_grouped_asym_int2_cuda_module
from deepspeed.runtime.hs_offload.runtime import (
    HSAttentionRecomputeState,
    HSDecodeRequest,
    HSOffloadRuntime,
    HSRestoreTicket,
)
from deepspeed.runtime.hs_offload.staging import CompressedPastView, StagedCompressedChunk, StagedRestore


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="HS route behavior tests require CUDA.")


def _make_decode_inputs(batch_size: int, past_len: int, hidden_dim: int = 16, num_heads: int = 4, num_kv_heads: int = 2):
    head_dim = hidden_dim // num_heads
    query_states = torch.randn(batch_size, num_heads, 1, head_dim, device="cuda", dtype=torch.float16)
    key_states = torch.randn(batch_size, num_kv_heads, 1, head_dim, device="cuda", dtype=torch.float16)
    value_states = torch.randn(batch_size, num_kv_heads, 1, head_dim, device="cuda", dtype=torch.float16)
    position_ids = torch.full((batch_size, 1), past_len, device="cuda", dtype=torch.long)
    attention_mask = torch.zeros((batch_size, 1, 1, past_len + 1), device="cuda", dtype=torch.float16)
    restored_hidden = torch.randn(batch_size, past_len, hidden_dim, device="cuda", dtype=torch.float16)
    return query_states, key_states, value_states, position_ids, attention_mask, restored_hidden


def _install_route_recorders(runtime: HSOffloadRuntime, call_log):
    def _impl(self, **kwargs):
        call_log.append("rebuild")
        query_states = kwargs["query_states"]
        attn_output = kwargs.get("attn_output")
        if attn_output is None:
            attn_output = torch.zeros_like(query_states)
        return HSAttentionRecomputeState(attn_output=attn_output, kv_seq_len=kwargs["attention_mask"].shape[-1])

    runtime._prepare_decode_attention_rebuild = MethodType(_impl, runtime)


def _make_cached_compressed_past(
    hidden_dim: int,
    with_cache: bool = True,
    batch_chunk_specs: list[list[tuple[int, int]]] | None = None,
) -> CompressedPastView:
    payload_width = 8

    def _chunk(batch_idx: int, token_start: int, token_len: int, seed: int) -> StagedCompressedChunk:
        payload = torch.arange(seed, seed + payload_width, device="cuda", dtype=torch.uint8)
        return StagedCompressedChunk(
            batch_idx=batch_idx,
            token_start=token_start,
            token_len=token_len,
            payload=payload,
            actual_bytes=int(payload.numel()),
            global_block_id=seed,
        )

    if batch_chunk_specs is None:
        batch_chunk_specs = [
            [(0, 2)],
            [(0, 2), (2, 2)],
        ]

    chunks_by_batch = []
    next_seed = 1
    for batch_idx, batch_specs in enumerate(batch_chunk_specs):
        batch_chunks = []
        for token_start, token_len in batch_specs:
            batch_chunks.append(_chunk(batch_idx, int(token_start), int(token_len), next_seed))
            next_seed += 10
        chunks_by_batch.append(batch_chunks)

    payloads_by_batch = None
    token_starts_by_batch = None
    token_lens_by_batch = None
    encoded_lens_by_batch = None
    if with_cache:
        payloads_by_batch = []
        token_starts_by_batch = []
        token_lens_by_batch = []
        encoded_lens_by_batch = []
        for batch_chunks in chunks_by_batch:
            if batch_chunks:
                payloads_by_batch.append(
                    torch.stack([chunk.payload.contiguous() for chunk in batch_chunks], dim=0).contiguous()
                )
                token_starts = torch.tensor(
                    [int(chunk.token_start) for chunk in batch_chunks],
                    device="cuda",
                    dtype=torch.int32,
                )
                token_lens = torch.tensor(
                    [int(chunk.token_len) for chunk in batch_chunks],
                    device="cuda",
                    dtype=torch.int32,
                )
                encoded_len = int((token_starts + token_lens).max().item())
            else:
                payloads_by_batch.append(torch.empty((0, payload_width), device="cuda", dtype=torch.uint8))
                token_starts = torch.empty((0,), device="cuda", dtype=torch.int32)
                token_lens = torch.empty((0,), device="cuda", dtype=torch.int32)
                encoded_len = 0
            token_starts_by_batch.append(token_starts)
            token_lens_by_batch.append(token_lens)
            encoded_lens_by_batch.append(encoded_len)

    past_lens = [
        max((int(chunk.token_start) + int(chunk.token_len) for chunk in batch_chunks), default=0)
        for batch_chunks in chunks_by_batch
    ]

    return CompressedPastView(
        layer_idx=0,
        chunks_by_batch=chunks_by_batch,
        active_tail_gpu=None,
        active_tail_lens=None,
        past_lens=torch.tensor(past_lens, device="cuda", dtype=torch.long),
        codec_name="grouped_asym_int2_outlier",
        block_size=2,
        hidden_dim=hidden_dim,
        group_size=128,
        outlier_k=0,
        payloads_by_batch=payloads_by_batch,
        token_starts_by_batch=token_starts_by_batch,
        token_lens_by_batch=token_lens_by_batch,
        encoded_lens_by_batch=encoded_lens_by_batch,
    )


def _install_fake_grouped_ext(
    monkeypatch,
    calls,
    *,
    include_groupdot: bool = True,
    include_groupdot_reordered: bool | None = None,
    include_groupdot_reordered_dp4a: bool | None = None,
    groupdot_offset: float = 0.0,
):
    if include_groupdot_reordered is None:
        include_groupdot_reordered = include_groupdot
    if include_groupdot_reordered_dp4a is None:
        include_groupdot_reordered_dp4a = include_groupdot_reordered

    def _fake_m4_scores(token_starts, token_lens, num_heads, encoded_len, device, offset=0.0):
        base = float(sum(int(v) for v in token_starts) + 10 * sum(int(v) for v in token_lens)) + float(offset)
        return torch.full((int(num_heads), int(encoded_len)), base, device=device, dtype=torch.float32)

    def score_ds_int4_wk_asym(
        payloads,
        token_starts,
        token_lens,
        token_positions,
        q_rope,
        wk_q_packed,
        wk_scale,
        wk_min,
        cos_2d,
        sin_2d,
        encoded_len,
        hidden_dim,
        group_size,
        outlier_k,
        num_heads,
        num_kv_heads,
        head_dim,
        wk_group_size,
        score_scale,
    ):
        del wk_q_packed, wk_scale, wk_min, cos_2d, sin_2d, hidden_dim, group_size, outlier_k, num_kv_heads, head_dim, wk_group_size, score_scale
        starts = token_starts.detach().cpu().tolist()
        lens = token_lens.detach().cpu().tolist()
        calls.setdefault("m4", []).append(
            {
                "payload_rows": int(payloads.size(0)),
                "token_starts": starts,
                "token_lens": lens,
                "token_positions_len": int(token_positions.numel()),
            }
        )
        return _fake_m4_scores(starts, lens, num_heads, encoded_len, q_rope.device)

    def score_ds_int4_wk_asym_batched(
        payloads,
        token_starts,
        token_lens,
        token_positions,
        q_rope,
        wk_q_packed,
        wk_scale,
        wk_min,
        cos_2d,
        sin_2d,
        encoded_len,
        hidden_dim,
        group_size,
        outlier_k,
        num_heads,
        num_kv_heads,
        head_dim,
        wk_group_size,
        score_scale,
    ):
        del wk_q_packed, wk_scale, wk_min, cos_2d, sin_2d, hidden_dim, group_size, outlier_k, num_kv_heads, head_dim, wk_group_size, score_scale
        starts = token_starts.detach().cpu().tolist()
        lens = token_lens.detach().cpu().tolist()
        calls.setdefault("m4_batched", []).append(
            {
                "batch_size": int(payloads.size(0)),
                "payload_rows": int(payloads.size(1)),
                "token_starts": starts,
                "token_lens": lens,
                "token_positions_shape": tuple(token_positions.shape),
            }
        )
        batch_scores = [
            _fake_m4_scores(starts_b, lens_b, num_heads, encoded_len, q_rope.device)
            for starts_b, lens_b in zip(starts, lens)
        ]
        return torch.stack(batch_scores, dim=0).contiguous()

    def score_ds_int4_wk_asym_batched_groupdot(
        payloads,
        token_starts,
        token_lens,
        token_positions,
        q_rope,
        wk_q_packed,
        wk_scale,
        wk_min,
        wk_qsum,
        cos_2d,
        sin_2d,
        encoded_len,
        hidden_dim,
        group_size,
        outlier_k,
        num_heads,
        num_kv_heads,
        head_dim,
        wk_group_size,
        score_scale,
    ):
        del wk_q_packed, wk_scale, wk_min, wk_qsum, cos_2d, sin_2d, hidden_dim, group_size, outlier_k, num_kv_heads, head_dim, wk_group_size, score_scale
        starts = token_starts.detach().cpu().tolist()
        lens = token_lens.detach().cpu().tolist()
        calls.setdefault("m4_groupdot", []).append(
            {
                "batch_size": int(payloads.size(0)),
                "payload_rows": int(payloads.size(1)),
                "token_starts": starts,
                "token_lens": lens,
                "token_positions_shape": tuple(token_positions.shape),
            }
        )
        batch_scores = [
            _fake_m4_scores(starts_b, lens_b, num_heads, encoded_len, q_rope.device, offset=groupdot_offset)
            for starts_b, lens_b in zip(starts, lens)
        ]
        return torch.stack(batch_scores, dim=0).contiguous()

    def score_ds_int4_wk_asym_batched_groupdot_reordered(
        payloads,
        token_starts,
        token_lens,
        token_positions,
        q_rope,
        wk_q_packed_reordered,
        wk_scale_reordered,
        wk_min_reordered,
        wk_qsum_reordered,
        cos_2d,
        sin_2d,
        encoded_len,
        hidden_dim,
        group_size,
        outlier_k,
        num_heads,
        num_kv_heads,
        head_dim,
        wk_group_size,
        score_scale,
    ):
        del wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered, cos_2d, sin_2d, hidden_dim, group_size, outlier_k, num_kv_heads, head_dim, wk_group_size, score_scale
        starts = token_starts.detach().cpu().tolist()
        lens = token_lens.detach().cpu().tolist()
        calls.setdefault("m4_groupdot_reordered", []).append(
            {
                "batch_size": int(payloads.size(0)),
                "payload_rows": int(payloads.size(1)),
                "token_starts": starts,
                "token_lens": lens,
                "token_positions_shape": tuple(token_positions.shape),
            }
        )
        batch_scores = [
            _fake_m4_scores(starts_b, lens_b, num_heads, encoded_len, q_rope.device, offset=groupdot_offset)
            for starts_b, lens_b in zip(starts, lens)
        ]
        return torch.stack(batch_scores, dim=0).contiguous()

    def score_ds_int4_wk_asym_batched_groupdot_reordered_dp4a(
        payloads,
        token_starts,
        token_lens,
        token_positions,
        q_rope,
        wk_q_packed_reordered,
        wk_scale_reordered,
        wk_min_reordered,
        wk_qsum_reordered,
        cos_2d,
        sin_2d,
        encoded_len,
        hidden_dim,
        group_size,
        outlier_k,
        num_heads,
        num_kv_heads,
        head_dim,
        wk_group_size,
        score_scale,
    ):
        del wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered, cos_2d, sin_2d, hidden_dim, group_size, outlier_k, num_kv_heads, head_dim, wk_group_size, score_scale
        starts = token_starts.detach().cpu().tolist()
        lens = token_lens.detach().cpu().tolist()
        calls.setdefault("m4_groupdot_reordered_dp4a", []).append(
            {
                "batch_size": int(payloads.size(0)),
                "payload_rows": int(payloads.size(1)),
                "token_starts": starts,
                "token_lens": lens,
                "token_positions_shape": tuple(token_positions.shape),
            }
        )
        batch_scores = [
            _fake_m4_scores(starts_b, lens_b, num_heads, encoded_len, q_rope.device, offset=groupdot_offset)
            for starts_b, lens_b in zip(starts, lens)
        ]
        return torch.stack(batch_scores, dim=0).contiguous()

    def weighted_hidden_sum(
        payloads,
        token_starts,
        token_lens,
        alpha,
        encoded_len,
        hidden_dim,
        group_size,
        outlier_k,
    ):
        del group_size, outlier_k
        calls.setdefault("m5", []).append(
            {
                "payload_rows": int(payloads.size(0)),
                "token_starts": token_starts.detach().cpu().tolist(),
                "token_lens": token_lens.detach().cpu().tolist(),
                "alpha_width": int(alpha.size(-1)),
            }
        )
        return torch.zeros((int(alpha.size(0)), int(hidden_dim)), device=alpha.device, dtype=torch.float32)

    fake_ext = SimpleNamespace(
        score_ds_int4_wk_asym=score_ds_int4_wk_asym,
        score_ds_int4_wk_asym_batched=score_ds_int4_wk_asym_batched,
        weighted_hidden_sum=weighted_hidden_sum,
    )
    if include_groupdot:
        fake_ext.score_ds_int4_wk_asym_batched_groupdot = score_ds_int4_wk_asym_batched_groupdot
    if include_groupdot_reordered:
        fake_ext.score_ds_int4_wk_asym_batched_groupdot_reordered = score_ds_int4_wk_asym_batched_groupdot_reordered
    if include_groupdot_reordered_dp4a:
        fake_ext.score_ds_int4_wk_asym_batched_groupdot_reordered_dp4a = score_ds_int4_wk_asym_batched_groupdot_reordered_dp4a

    monkeypatch.setattr(hs_runtime_mod, "load_grouped_asym_int2_cuda_module", lambda: fake_ext)
    monkeypatch.setitem(sys.modules, "_grouped_asym_int2_outlier_cuda", fake_ext)


def _pack_ds_uint4_even_odd(q_codes: torch.Tensor) -> torch.Tensor:
    q_codes = q_codes.to(torch.uint8) & 0x0F
    return (((q_codes[:, 0::2] & 0x0F) << 4) | (q_codes[:, 1::2] & 0x0F)).contiguous()


def _build_actual_groupdot_ext_inputs(
    batch_size: int,
    *,
    hidden_dim: int = 128,
    chunk_tokens: int = 2,
    num_heads: int = 2,
    num_key_value_heads: int = 2,
    head_dim: int = 8,
):
    seed = 1234 + 17 * int(batch_size) + 19 * int(hidden_dim) + 23 * int(num_heads) + 29 * int(num_key_value_heads) + 31 * int(head_dim)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    codec = GroupedAsymINT2OutlierCodec(
        hidden_dim=hidden_dim,
        chunk_tokens=chunk_tokens,
        num_layers=1,
        outlier_k=0,
        group_size=128,
    )
    payloads = []
    for batch_idx in range(batch_size):
        hidden = torch.randn(chunk_tokens, hidden_dim, device="cuda", dtype=torch.float16)
        payloads.append(codec.encode(hidden, layer_idx=0, global_block_id=batch_idx).payload.contiguous())

    payloads = torch.stack(payloads, dim=0).unsqueeze(1).contiguous()
    token_starts = torch.zeros((batch_size, 1), device="cuda", dtype=torch.int32)
    token_lens = torch.full((batch_size, 1), chunk_tokens, device="cuda", dtype=torch.int32)
    token_positions = torch.arange(chunk_tokens, device="cuda", dtype=torch.long).unsqueeze(0).repeat(batch_size, 1)
    q_rope = torch.randn(batch_size, num_heads, head_dim, device="cuda", dtype=torch.float16)

    out_dim = num_key_value_heads * head_dim
    wk_q_codes = torch.arange(out_dim * hidden_dim, device="cuda", dtype=torch.int64).remainder(16).to(torch.uint8).view(out_dim, hidden_dim)
    wk_q_packed = _pack_ds_uint4_even_odd(wk_q_codes)
    num_groups = hidden_dim // 128
    wk_scale = (torch.rand(out_dim, num_groups, device="cuda", dtype=torch.float16) + 0.5).contiguous()
    wk_min = (torch.randn(out_dim, num_groups, device="cuda", dtype=torch.float16) * 0.1).contiguous()
    wk_groups = wk_q_packed.view(out_dim, num_groups, 64)
    wk_qsum = (
        torch.bitwise_right_shift(wk_groups, 4).to(torch.int32).sum(dim=-1, dtype=torch.int32)
        + torch.bitwise_and(wk_groups, 0x0F).to(torch.int32).sum(dim=-1, dtype=torch.int32)
    ).contiguous()
    wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered = HSOffloadRuntime._m4_build_reordered_wk_descriptor(
        wk_q_packed=wk_q_packed,
        wk_scale=wk_scale,
        wk_min=wk_min,
        wk_qsum=wk_qsum,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        wk_group_size=128,
    )
    cos_2d = torch.randn(chunk_tokens, head_dim, device="cuda", dtype=torch.float16)
    sin_2d = torch.randn(chunk_tokens, head_dim, device="cuda", dtype=torch.float16)
    return {
        "payloads": payloads,
        "token_starts": token_starts,
        "token_lens": token_lens,
        "token_positions": token_positions,
        "q_rope": q_rope,
        "wk_q_packed": wk_q_packed,
        "wk_scale": wk_scale,
        "wk_min": wk_min,
        "wk_qsum": wk_qsum,
        "wk_q_packed_reordered": wk_q_packed_reordered,
        "wk_scale_reordered": wk_scale_reordered,
        "wk_min_reordered": wk_min_reordered,
        "wk_qsum_reordered": wk_qsum_reordered,
        "cos_2d": cos_2d,
        "sin_2d": sin_2d,
        "encoded_len": chunk_tokens,
        "hidden_dim": hidden_dim,
        "num_heads": num_heads,
        "num_key_value_heads": num_key_value_heads,
        "head_dim": head_dim,
    }


def _make_test_wk_descriptor(
    *,
    device,
    num_key_value_heads: int,
    head_dim: int,
    hidden_dim: int = 128,
    wk_group_size: int = 128,
    include_reordered: bool = True,
    invalid_reordered_shape: bool = False,
):
    out_dim = int(num_key_value_heads) * int(head_dim)
    num_groups = int(hidden_dim) // int(wk_group_size)
    wk_q_packed = (
        torch.arange(out_dim * (hidden_dim // 2), device=device, dtype=torch.int64).remainder(251).to(torch.uint8)
        .view(out_dim, hidden_dim // 2)
        .contiguous()
    )
    wk_scale = torch.ones((out_dim, num_groups), device=device, dtype=torch.float16).contiguous()
    wk_min = torch.zeros((out_dim, num_groups), device=device, dtype=torch.float16).contiguous()
    wk_qsum = torch.full((out_dim, num_groups), 8, device=device, dtype=torch.int32).contiguous()
    if not include_reordered:
        return (wk_q_packed, wk_scale, wk_min, wk_group_size, wk_qsum)
    wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered = HSOffloadRuntime._m4_build_reordered_wk_descriptor(
        wk_q_packed=wk_q_packed,
        wk_scale=wk_scale,
        wk_min=wk_min,
        wk_qsum=wk_qsum,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        wk_group_size=wk_group_size,
    )
    if invalid_reordered_shape:
        wk_scale_reordered = wk_scale_reordered[..., :-1].contiguous()
    return (
        wk_q_packed,
        wk_scale,
        wk_min,
        wk_group_size,
        wk_qsum,
        wk_q_packed_reordered,
        wk_scale_reordered,
        wk_min_reordered,
        wk_qsum_reordered,
    )


def test_m4_build_reordered_wk_descriptor_matches_original_mapping():
    num_key_value_heads = 2
    head_dim = 4
    hidden_dim = 256
    wk_group_size = 128
    out_dim = num_key_value_heads * head_dim
    num_groups = hidden_dim // wk_group_size
    group_bytes = wk_group_size // 2
    wk_q_packed = (
        torch.arange(out_dim * (hidden_dim // 2), device="cuda", dtype=torch.int64).remainder(251).to(torch.uint8)
        .view(out_dim, hidden_dim // 2)
        .contiguous()
    )
    wk_scale = torch.arange(out_dim * num_groups, device="cuda", dtype=torch.float16).view(out_dim, num_groups).contiguous()
    wk_min = (wk_scale + 1).contiguous()
    wk_qsum = torch.arange(out_dim * num_groups, device="cuda", dtype=torch.int32).view(out_dim, num_groups).contiguous()

    wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered = HSOffloadRuntime._m4_build_reordered_wk_descriptor(
        wk_q_packed=wk_q_packed,
        wk_scale=wk_scale,
        wk_min=wk_min,
        wk_qsum=wk_qsum,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        wk_group_size=wk_group_size,
    )

    for kv_head in range(num_key_value_heads):
        for g in range(num_groups):
            for byte_idx in range(group_bytes):
                for d in range(head_dim):
                    old_row = kv_head * head_dim + d
                    old_byte = g * group_bytes + byte_idx
                    assert int(wk_q_packed_reordered[kv_head, g, byte_idx, d].item()) == int(wk_q_packed[old_row, old_byte].item())
            for d in range(head_dim):
                old_row = kv_head * head_dim + d
                assert float(wk_scale_reordered[kv_head, g, d].item()) == float(wk_scale[old_row, g].item())
                assert float(wk_min_reordered[kv_head, g, d].item()) == float(wk_min[old_row, g].item())
                assert int(wk_qsum_reordered[kv_head, g, d].item()) == int(wk_qsum[old_row, g].item())



@pytest.mark.parametrize(
    "batch_size,past_len,output_attentions",
    [
        (1, 8, False),
        (1, 32, False),
        (1, 32, True),
        (2, 32, False),
    ],
)
def test_prepare_decode_attention_uses_rebuild_dispatch(
    hs_test_config,
    fake_attn_module,
    rope_apply_fn,
    batch_size,
    past_len,
    output_attentions,
):
    runtime = HSOffloadRuntime(hs_test_config)
    runtime.decode_past_len = past_len
    runtime.position_ids_history = (
        torch.arange(past_len + 1, device="cuda", dtype=torch.long).unsqueeze(0).repeat(batch_size, 1)
    )
    runtime.store._seq_lens = torch.full((batch_size,), past_len, dtype=torch.long)
    runtime.store._seq_len = past_len

    query_states, key_states, value_states, position_ids, attention_mask, restored_hidden = _make_decode_inputs(
        batch_size=batch_size,
        past_len=past_len,
    )
    restore_ticket = HSRestoreTicket(
        layer_idx=int(fake_attn_module.layer_idx),
        step=int(past_len),
        staged_restore=StagedRestore(
            layer_idx=int(fake_attn_module.layer_idx),
            slot_idx=0,
            restored_hidden=restored_hidden,
            past_lens=torch.full((batch_size,), past_len, device="cuda", dtype=torch.long),
        ),
    )
    runtime.submit_restore_ticket = lambda layer_idx: restore_ticket

    def _wait_restore_ticket(ticket):
        ticket.synchronized = True
        ticket.consumed = True
        return ticket.staged_restore

    runtime.wait_restore_ticket = _wait_restore_ticket

    call_log = []
    _install_route_recorders(runtime, call_log)

    result = runtime.prepare_decode_attention(
        attn_module=fake_attn_module,
        query_states=query_states,
        key_states=key_states,
        value_states=value_states,
        position_ids=position_ids,
        attention_mask=attention_mask,
        rope_apply_fn=rope_apply_fn,
        output_attentions=output_attentions,
    )

    assert isinstance(result, HSAttentionRecomputeState)
    assert call_log == ["rebuild"]


def test_runtime_rejects_compressed_only_restore_outside_fused_kernel(hs_test_config, monkeypatch):
    hs_test_config.decode_path = "rebuild"
    monkeypatch.setenv("HS_COMPRESSED_ONLY_RESTORE", "1")
    monkeypatch.setenv("HS_M5B_ENCODED_VALUE_ATTN", "1")
    monkeypatch.setenv("HS_M5C_DS_INT4_WV_PROJ", "1")

    with pytest.raises(RuntimeError, match="fused-kernel"):
        HSOffloadRuntime(hs_test_config)


def test_issue_prefetch_uses_compressed_only_restore(hs_test_config, monkeypatch):
    hs_test_config.decode_path = "fused-kernel"
    monkeypatch.setenv("HS_COMPRESSED_ONLY_RESTORE", "1")
    monkeypatch.setenv("HS_M5B_ENCODED_VALUE_ATTN", "1")
    monkeypatch.setenv("HS_M5C_DS_INT4_WV_PROJ", "1")

    runtime = HSOffloadRuntime(hs_test_config)
    sentinel_past = object()
    runtime.store.has_layer = lambda layer_idx: True
    runtime.store.get_past_hiddens = lambda layer_idx: sentinel_past
    runtime.store.codec = object()

    calls = []

    def fake_restore(past_hiddens, codec, decode_hidden=True):
        calls.append((past_hiddens, codec, decode_hidden))
        return StagedRestore(
            layer_idx=0,
            slot_idx=0,
            restored_hidden=None,
            past_lens=torch.zeros(1, device="cuda", dtype=torch.long),
        )

    runtime.staging.async_restore_and_decode = fake_restore

    runtime._issue_prefetch(0)

    assert calls == [(sentinel_past, runtime.store.codec, False)]


def test_build_decode_context_allows_missing_restored_hidden_in_compressed_only_mode(
    hs_test_config,
    fake_attn_module,
    monkeypatch,
):
    hs_test_config.decode_path = "fused-kernel"
    monkeypatch.setenv("HS_COMPRESSED_ONLY_RESTORE", "1")
    monkeypatch.setenv("HS_M5B_ENCODED_VALUE_ATTN", "1")
    monkeypatch.setenv("HS_M5C_DS_INT4_WV_PROJ", "1")

    runtime = HSOffloadRuntime(hs_test_config)
    past_len = hs_test_config.block_size
    runtime.decode_past_len = past_len
    runtime.position_ids_history = torch.arange(past_len + 1, device="cuda", dtype=torch.long).unsqueeze(0)
    runtime.store._seq_lens = torch.full((1,), past_len, dtype=torch.long)
    runtime.store._seq_len = past_len

    compressed_past = CompressedPastView(
        layer_idx=int(fake_attn_module.layer_idx),
        chunks_by_batch=[[]],
        active_tail_gpu=torch.randn(1, past_len, hs_test_config.hidden_dim, device="cuda", dtype=torch.float16),
        active_tail_lens=torch.tensor([past_len], device="cuda", dtype=torch.long),
        past_lens=torch.tensor([past_len], device="cuda", dtype=torch.long),
        codec_name="grouped_asym_int2_outlier",
        block_size=hs_test_config.block_size,
        hidden_dim=hs_test_config.hidden_dim,
        group_size=128,
        outlier_k=0,
    )
    restored = StagedRestore(
        layer_idx=int(fake_attn_module.layer_idx),
        slot_idx=0,
        restored_hidden=None,
        past_lens=torch.tensor([past_len], device="cuda", dtype=torch.long),
        compressed_past=compressed_past,
    )
    decode_request = HSDecodeRequest(
        bsz=1,
        q_len=1,
        position_ids=torch.tensor([[past_len]], device="cuda", dtype=torch.long),
        attention_mask=torch.zeros((1, 1, 1, past_len + 1), device="cuda", dtype=torch.float16),
        output_attentions=False,
    )

    context = runtime._build_decode_context_from_restore(
        attn_module=fake_attn_module,
        decode_request=decode_request,
        restored=restored,
    )

    assert context.h_gpu_past is None
    assert context.compressed_past is compressed_past
    assert context.restored_past_len == past_len

def test_runtime_m4_uses_cached_metadata_before_fallback(hs_test_config, fake_attn_module, monkeypatch):
    hs_test_config.hidden_dim = 128
    runtime = HSOffloadRuntime(hs_test_config)
    runtime.position_ids_history = torch.arange(5, device="cuda", dtype=torch.long).unsqueeze(0).repeat(2, 1)

    calls = {}
    _install_fake_grouped_ext(monkeypatch, calls, include_groupdot=False)
    runtime._m4_get_deepspeed_wk_asym_descriptor_from_deconcat = lambda attn_module, device: (
        torch.ones((1,), device=device, dtype=torch.int32),
        torch.ones((1,), device=device, dtype=torch.float16),
        torch.zeros((1,), device=device, dtype=torch.float16),
        128,
    )

    build_calls = []
    orig_builder = runtime._build_payload_metadata_from_chunks

    def tracked_builder(chunks, device, error_prefix):
        build_calls.append(error_prefix)
        return orig_builder(chunks, device=device, error_prefix=error_prefix)

    runtime._build_payload_metadata_from_chunks = tracked_builder

    compressed_past = _make_cached_compressed_past(hidden_dim=hs_test_config.hidden_dim, with_cache=True)
    query_states = torch.randn(2, fake_attn_module.num_heads, 1, fake_attn_module.head_dim, device="cuda", dtype=torch.float16)
    cos_2d = torch.ones((4, fake_attn_module.head_dim), device="cuda", dtype=torch.float16)
    sin_2d = torch.zeros_like(cos_2d)

    scores, encoded_len = runtime._m4_run_compressed_score_kernel_ds_int4_wk_asym(
        attn_module=fake_attn_module,
        compressed_past=compressed_past,
        query_states=query_states,
        cos_2d=cos_2d,
        sin_2d=sin_2d,
        batch_idx=1,
    )

    assert tuple(scores.shape) == (fake_attn_module.num_heads, 4)
    assert encoded_len == 4
    assert build_calls == []
    assert calls["m4"][-1] == {
        "payload_rows": 2,
        "token_starts": [0, 2],
        "token_lens": [2, 2],
        "token_positions_len": 4,
    }

    compressed_past = _make_cached_compressed_past(hidden_dim=hs_test_config.hidden_dim, with_cache=False)
    scores, encoded_len = runtime._m4_run_compressed_score_kernel_ds_int4_wk_asym(
        attn_module=fake_attn_module,
        compressed_past=compressed_past,
        query_states=query_states,
        cos_2d=cos_2d,
        sin_2d=sin_2d,
        batch_idx=1,
    )

    assert tuple(scores.shape) == (fake_attn_module.num_heads, 4)
    assert encoded_len == 4
    assert build_calls == ["[M4C]"]


def test_runtime_m5_uses_cached_metadata_before_fallback(hs_test_config, fake_attn_module, monkeypatch):
    runtime = HSOffloadRuntime(hs_test_config)
    calls = {}
    _install_fake_grouped_ext(monkeypatch, calls, include_groupdot_reordered_dp4a=False)

    build_calls = []
    orig_builder = runtime._build_payload_metadata_from_chunks

    def tracked_builder(chunks, device, error_prefix):
        build_calls.append(error_prefix)
        return orig_builder(chunks, device=device, error_prefix=error_prefix)

    runtime._build_payload_metadata_from_chunks = tracked_builder

    attn_weights = torch.randn(2, fake_attn_module.num_heads, 1, 5, device="cuda", dtype=torch.float16)
    compressed_past = _make_cached_compressed_past(hidden_dim=hs_test_config.hidden_dim, with_cache=True)

    z_hidden, encoded_len = runtime._m5_weighted_hidden_sum_kernel(
        compressed_past=compressed_past,
        attn_weights=attn_weights,
        batch_idx=0,
    )

    assert tuple(z_hidden.shape) == (fake_attn_module.num_heads, hs_test_config.hidden_dim)
    assert encoded_len == 2
    assert build_calls == []
    assert calls["m5"][-1] == {
        "payload_rows": 1,
        "token_starts": [0],
        "token_lens": [2],
        "alpha_width": 2,
    }

    compressed_past = _make_cached_compressed_past(hidden_dim=hs_test_config.hidden_dim, with_cache=False)
    z_hidden, encoded_len = runtime._m5_weighted_hidden_sum_kernel(
        compressed_past=compressed_past,
        attn_weights=attn_weights,
        batch_idx=1,
    )

    assert tuple(z_hidden.shape) == (fake_attn_module.num_heads, hs_test_config.hidden_dim)
    assert encoded_len == 4
    assert build_calls == ["[M5WeightedHidden]"]


@pytest.mark.parametrize("batch_size", [1, 2, 4])
def test_runtime_m4_batched_kernel_matches_expected_shape_and_single_batch_equivalence(
    hs_test_config,
    fake_attn_module,
    monkeypatch,
    batch_size,
):
    hs_test_config.hidden_dim = 128
    runtime = HSOffloadRuntime(hs_test_config)
    runtime.position_ids_history = torch.arange(5, device="cuda", dtype=torch.long).unsqueeze(0).repeat(batch_size, 1)

    calls = {}
    _install_fake_grouped_ext(monkeypatch, calls)
    runtime._m4_get_deepspeed_wk_asym_descriptor_from_deconcat = lambda attn_module, device: (
        torch.ones((1,), device=device, dtype=torch.int32),
        torch.ones((1,), device=device, dtype=torch.float16),
        torch.zeros((1,), device=device, dtype=torch.float16),
        128,
    )

    compressed_past = _make_cached_compressed_past(
        hidden_dim=hs_test_config.hidden_dim,
        with_cache=True,
        batch_chunk_specs=[[(0, 2), (2, 2)] for _ in range(batch_size)],
    )
    query_states = torch.randn(
        batch_size,
        fake_attn_module.num_heads,
        1,
        fake_attn_module.head_dim,
        device="cuda",
        dtype=torch.float16,
    )
    cos_2d = torch.ones((4, fake_attn_module.head_dim), device="cuda", dtype=torch.float16)
    sin_2d = torch.zeros_like(cos_2d)

    batched_scores, encoded_len = runtime._m4_run_compressed_score_kernel_ds_int4_wk_asym_batched(
        attn_module=fake_attn_module,
        compressed_past=compressed_past,
        query_states=query_states,
        cos_2d=cos_2d,
        sin_2d=sin_2d,
    )

    assert batched_scores is not None
    assert tuple(batched_scores.shape) == (batch_size, fake_attn_module.num_heads, 4)
    assert encoded_len == 4
    assert len(calls.get("m4_batched", [])) == 1

    if batch_size == 1:
        single_scores, single_len = runtime._m4_run_compressed_score_kernel_ds_int4_wk_asym(
            attn_module=fake_attn_module,
            compressed_past=compressed_past,
            query_states=query_states,
            cos_2d=cos_2d,
            sin_2d=sin_2d,
            batch_idx=0,
        )
        assert single_len == encoded_len
        assert torch.equal(batched_scores[0], single_scores)


@pytest.mark.parametrize("batch_size", [2, 4])
def test_runtime_m4_collect_uses_single_batched_launch_for_uniform_encoded_len(
    hs_test_config,
    fake_attn_module,
    monkeypatch,
    batch_size,
):
    hs_test_config.hidden_dim = 128
    runtime = HSOffloadRuntime(hs_test_config)
    runtime.position_ids_history = torch.arange(5, device="cuda", dtype=torch.long).unsqueeze(0).repeat(batch_size, 1)

    calls = {}
    _install_fake_grouped_ext(monkeypatch, calls, include_groupdot=False)
    runtime._m4_get_deepspeed_wk_asym_descriptor_from_deconcat = lambda attn_module, device: (
        torch.ones((1,), device=device, dtype=torch.int32),
        torch.ones((1,), device=device, dtype=torch.float16),
        torch.zeros((1,), device=device, dtype=torch.float16),
        128,
    )

    compressed_past = _make_cached_compressed_past(
        hidden_dim=hs_test_config.hidden_dim,
        with_cache=True,
        batch_chunk_specs=[[(0, 2), (2, 2)] for _ in range(batch_size)],
    )
    query_states = torch.randn(
        batch_size,
        fake_attn_module.num_heads,
        1,
        fake_attn_module.head_dim,
        device="cuda",
        dtype=torch.float16,
    )
    cos_2d = torch.ones((4, fake_attn_module.head_dim), device="cuda", dtype=torch.float16)
    sin_2d = torch.zeros_like(cos_2d)

    scores, encoded_len = runtime._m4_collect_scores_ds_int4_wk_asym(
        attn_module=fake_attn_module,
        compressed_past=compressed_past,
        query_states=query_states,
        cos_2d=cos_2d,
        sin_2d=sin_2d,
    )

    assert tuple(scores.shape) == (batch_size, fake_attn_module.num_heads, 4)
    assert encoded_len == 4
    assert len(calls.get("m4_batched", [])) == 1
    assert len(calls.get("m4", [])) == 0
    assert runtime._m4_batched_calls == 1
    assert runtime._m4_per_batch_fallback_calls == 0


@pytest.mark.parametrize("batch_size", [2, 4])
def test_runtime_m4_collect_prefers_groupdot_for_uniform_encoded_len(
    hs_test_config,
    fake_attn_module,
    monkeypatch,
    batch_size,
):
    hs_test_config.hidden_dim = 128
    runtime = HSOffloadRuntime(hs_test_config)
    runtime.position_ids_history = torch.arange(5, device="cuda", dtype=torch.long).unsqueeze(0).repeat(batch_size, 1)

    calls = {}
    _install_fake_grouped_ext(monkeypatch, calls, include_groupdot_reordered=False)
    runtime._m4_get_deepspeed_wk_asym_descriptor_from_deconcat = lambda attn_module, device: _make_test_wk_descriptor(
        device=device,
        num_key_value_heads=fake_attn_module.num_key_value_heads,
        head_dim=fake_attn_module.head_dim,
        include_reordered=False,
    )

    compressed_past = _make_cached_compressed_past(
        hidden_dim=hs_test_config.hidden_dim,
        with_cache=True,
        batch_chunk_specs=[[(0, 2), (2, 2)] for _ in range(batch_size)],
    )
    query_states = torch.randn(
        batch_size,
        fake_attn_module.num_heads,
        1,
        fake_attn_module.head_dim,
        device="cuda",
        dtype=torch.float16,
    )
    cos_2d = torch.ones((4, fake_attn_module.head_dim), device="cuda", dtype=torch.float16)
    sin_2d = torch.zeros_like(cos_2d)

    scores, encoded_len = runtime._m4_collect_scores_ds_int4_wk_asym(
        attn_module=fake_attn_module,
        compressed_past=compressed_past,
        query_states=query_states,
        cos_2d=cos_2d,
        sin_2d=sin_2d,
    )

    assert tuple(scores.shape) == (batch_size, fake_attn_module.num_heads, 4)
    assert encoded_len == 4
    assert len(calls.get("m4_groupdot", [])) == 1
    assert len(calls.get("m4_groupdot_reordered", [])) == 0
    assert len(calls.get("m4_batched", [])) == 0
    assert len(calls.get("m4", [])) == 0
    assert runtime._m4_groupdot_calls == 1
    assert runtime._m4_groupdot_reordered_calls == 0
    assert runtime._m4_batched_float_calls == 0
    assert runtime._m4_per_batch_fallback_calls == 0


def test_runtime_m4_groupdot_compare_records_diff_values(
    hs_test_config,
    fake_attn_module,
    monkeypatch,
):
    hs_test_config.hidden_dim = 128
    runtime = HSOffloadRuntime(hs_test_config)
    runtime.position_ids_history = torch.arange(5, device="cuda", dtype=torch.long).unsqueeze(0).repeat(2, 1)

    calls = {}
    _install_fake_grouped_ext(monkeypatch, calls, groupdot_offset=0.25)
    monkeypatch.setenv("HS_M4_GROUPDOT_COMPARE", "1")
    runtime._m4_get_deepspeed_wk_asym_descriptor_from_deconcat = lambda attn_module, device: _make_test_wk_descriptor(
        device=device,
        num_key_value_heads=fake_attn_module.num_key_value_heads,
        head_dim=fake_attn_module.head_dim,
        include_reordered=True,
    )

    compressed_past = _make_cached_compressed_past(
        hidden_dim=hs_test_config.hidden_dim,
        with_cache=True,
        batch_chunk_specs=[[(0, 2), (2, 2)] for _ in range(2)],
    )
    query_states = torch.randn(2, fake_attn_module.num_heads, 1, fake_attn_module.head_dim, device="cuda", dtype=torch.float16)
    cos_2d = torch.ones((4, fake_attn_module.head_dim), device="cuda", dtype=torch.float16)
    sin_2d = torch.zeros_like(cos_2d)

    scores, encoded_len = runtime._m4_collect_scores_ds_int4_wk_asym(
        attn_module=fake_attn_module,
        compressed_past=compressed_past,
        query_states=query_states,
        cos_2d=cos_2d,
        sin_2d=sin_2d,
    )

    assert tuple(scores.shape) == (2, fake_attn_module.num_heads, 4)
    assert encoded_len == 4
    assert len(calls.get("m4_groupdot_reordered_dp4a", [])) == 1
    assert runtime._m4_groupdot_reordered_calls == 1
    assert runtime._m4_groupdot_dp4a_calls == 1
    assert runtime._m4_groupdot_compare_count == 1
    assert runtime._m4_groupdot_score_max_abs > 0.0
    assert runtime._m4_groupdot_score_mean_abs_total > 0.0


def test_runtime_m4_collect_falls_back_to_batched_float_when_groupdot_ext_missing(
    hs_test_config,
    fake_attn_module,
    monkeypatch,
):
    hs_test_config.hidden_dim = 128
    runtime = HSOffloadRuntime(hs_test_config)
    runtime.position_ids_history = torch.arange(5, device="cuda", dtype=torch.long).unsqueeze(0).repeat(2, 1)

    calls = {}
    _install_fake_grouped_ext(monkeypatch, calls, include_groupdot=False, include_groupdot_reordered=False)
    runtime._m4_get_deepspeed_wk_asym_descriptor_from_deconcat = lambda attn_module, device: _make_test_wk_descriptor(
        device=device,
        num_key_value_heads=fake_attn_module.num_key_value_heads,
        head_dim=fake_attn_module.head_dim,
        include_reordered=False,
    )

    compressed_past = _make_cached_compressed_past(
        hidden_dim=hs_test_config.hidden_dim,
        with_cache=True,
        batch_chunk_specs=[[(0, 2), (2, 2)] for _ in range(2)],
    )
    query_states = torch.randn(2, fake_attn_module.num_heads, 1, fake_attn_module.head_dim, device="cuda", dtype=torch.float16)
    cos_2d = torch.ones((4, fake_attn_module.head_dim), device="cuda", dtype=torch.float16)
    sin_2d = torch.zeros_like(cos_2d)

    scores, encoded_len = runtime._m4_collect_scores_ds_int4_wk_asym(
        attn_module=fake_attn_module,
        compressed_past=compressed_past,
        query_states=query_states,
        cos_2d=cos_2d,
        sin_2d=sin_2d,
    )

    assert tuple(scores.shape) == (2, fake_attn_module.num_heads, 4)
    assert encoded_len == 4
    assert runtime._m4_groupdot_reordered_guard_fail_no_ext == 1
    assert runtime._m4_groupdot_guard_fail_no_ext == 1
    assert runtime._m4_groupdot_calls == 0
    assert runtime._m4_batched_float_calls == 1
    assert len(calls.get("m4_groupdot_reordered", [])) == 0
    assert len(calls.get("m4_groupdot", [])) == 0
    assert len(calls.get("m4_batched", [])) == 1



def test_runtime_m4_collect_prefers_reordered_dp4a_groupdot_for_uniform_encoded_len(
    hs_test_config,
    fake_attn_module,
    monkeypatch,
):
    hs_test_config.hidden_dim = 128
    runtime = HSOffloadRuntime(hs_test_config)
    runtime.position_ids_history = torch.arange(5, device="cuda", dtype=torch.long).unsqueeze(0).repeat(2, 1)

    calls = {}
    _install_fake_grouped_ext(monkeypatch, calls)
    runtime._m4_get_deepspeed_wk_asym_descriptor_from_deconcat = lambda attn_module, device: _make_test_wk_descriptor(
        device=device,
        num_key_value_heads=fake_attn_module.num_key_value_heads,
        head_dim=fake_attn_module.head_dim,
        include_reordered=True,
    )

    compressed_past = _make_cached_compressed_past(
        hidden_dim=hs_test_config.hidden_dim,
        with_cache=True,
        batch_chunk_specs=[[(0, 2), (2, 2)] for _ in range(2)],
    )
    query_states = torch.randn(2, fake_attn_module.num_heads, 1, fake_attn_module.head_dim, device="cuda", dtype=torch.float16)
    cos_2d = torch.ones((4, fake_attn_module.head_dim), device="cuda", dtype=torch.float16)
    sin_2d = torch.zeros_like(cos_2d)

    scores, encoded_len = runtime._m4_collect_scores_ds_int4_wk_asym(
        attn_module=fake_attn_module,
        compressed_past=compressed_past,
        query_states=query_states,
        cos_2d=cos_2d,
        sin_2d=sin_2d,
    )

    assert tuple(scores.shape) == (2, fake_attn_module.num_heads, 4)
    assert encoded_len == 4
    assert len(calls.get("m4_groupdot_reordered_dp4a", [])) == 1
    assert len(calls.get("m4_groupdot_reordered", [])) == 0
    assert len(calls.get("m4_groupdot", [])) == 0
    assert runtime._m4_groupdot_calls == 1
    assert runtime._m4_groupdot_reordered_calls == 1
    assert runtime._m4_groupdot_dp4a_calls == 1
    assert runtime._m4_per_batch_fallback_calls == 0


def test_runtime_m4_collect_falls_back_to_reordered_scalar_when_dp4a_ext_missing(
    hs_test_config,
    fake_attn_module,
    monkeypatch,
):
    hs_test_config.hidden_dim = 128
    runtime = HSOffloadRuntime(hs_test_config)
    runtime.position_ids_history = torch.arange(5, device="cuda", dtype=torch.long).unsqueeze(0).repeat(2, 1)

    calls = {}
    _install_fake_grouped_ext(monkeypatch, calls, include_groupdot_reordered_dp4a=False)
    runtime._m4_get_deepspeed_wk_asym_descriptor_from_deconcat = lambda attn_module, device: _make_test_wk_descriptor(
        device=device,
        num_key_value_heads=fake_attn_module.num_key_value_heads,
        head_dim=fake_attn_module.head_dim,
        include_reordered=True,
    )

    compressed_past = _make_cached_compressed_past(
        hidden_dim=hs_test_config.hidden_dim,
        with_cache=True,
        batch_chunk_specs=[[(0, 2), (2, 2)] for _ in range(2)],
    )
    query_states = torch.randn(2, fake_attn_module.num_heads, 1, fake_attn_module.head_dim, device="cuda", dtype=torch.float16)
    cos_2d = torch.ones((4, fake_attn_module.head_dim), device="cuda", dtype=torch.float16)
    sin_2d = torch.zeros_like(cos_2d)

    scores, encoded_len = runtime._m4_collect_scores_ds_int4_wk_asym(
        attn_module=fake_attn_module,
        compressed_past=compressed_past,
        query_states=query_states,
        cos_2d=cos_2d,
        sin_2d=sin_2d,
    )

    assert tuple(scores.shape) == (2, fake_attn_module.num_heads, 4)
    assert encoded_len == 4
    assert runtime._m4_groupdot_dp4a_guard_fail_no_ext == 1
    assert len(calls.get("m4_groupdot_reordered_dp4a", [])) == 0
    assert len(calls.get("m4_groupdot_reordered", [])) == 1
    assert runtime._m4_groupdot_calls == 1
    assert runtime._m4_groupdot_reordered_calls == 1
    assert runtime._m4_groupdot_dp4a_calls == 0


def test_runtime_m4_collect_falls_back_to_reordered_scalar_when_dp4a_shape_guard_fails(
    hs_test_config,
    fake_attn_module,
    monkeypatch,
):
    hs_test_config.hidden_dim = 128
    runtime = HSOffloadRuntime(hs_test_config)
    runtime.position_ids_history = torch.arange(5, device="cuda", dtype=torch.long).unsqueeze(0).repeat(2, 1)

    calls = {}
    _install_fake_grouped_ext(monkeypatch, calls)
    runtime._m4_get_deepspeed_wk_asym_descriptor_from_deconcat = lambda attn_module, device: _make_test_wk_descriptor(
        device=device,
        num_key_value_heads=fake_attn_module.num_key_value_heads,
        head_dim=fake_attn_module.head_dim,
        include_reordered=True,
    )
    runtime._m4_validate_groupdot_reordered_dp4a_prepared_inputs = lambda prepared_inputs, attn_module: False

    compressed_past = _make_cached_compressed_past(
        hidden_dim=hs_test_config.hidden_dim,
        with_cache=True,
        batch_chunk_specs=[[(0, 2), (2, 2)] for _ in range(2)],
    )
    query_states = torch.randn(2, fake_attn_module.num_heads, 1, fake_attn_module.head_dim, device="cuda", dtype=torch.float16)
    cos_2d = torch.ones((4, fake_attn_module.head_dim), device="cuda", dtype=torch.float16)
    sin_2d = torch.zeros_like(cos_2d)

    scores, encoded_len = runtime._m4_collect_scores_ds_int4_wk_asym(
        attn_module=fake_attn_module,
        compressed_past=compressed_past,
        query_states=query_states,
        cos_2d=cos_2d,
        sin_2d=sin_2d,
    )

    assert tuple(scores.shape) == (2, fake_attn_module.num_heads, 4)
    assert encoded_len == 4
    assert runtime._m4_groupdot_dp4a_guard_fail_shape == 1
    assert len(calls.get("m4_groupdot_reordered_dp4a", [])) == 0
    assert len(calls.get("m4_groupdot_reordered", [])) == 1
    assert runtime._m4_groupdot_calls == 1
    assert runtime._m4_groupdot_reordered_calls == 1
    assert runtime._m4_groupdot_dp4a_calls == 0

def test_runtime_m4_collect_prefers_reordered_groupdot_for_uniform_encoded_len(
    hs_test_config,
    fake_attn_module,
    monkeypatch,
):
    hs_test_config.hidden_dim = 128
    runtime = HSOffloadRuntime(hs_test_config)
    runtime.position_ids_history = torch.arange(5, device="cuda", dtype=torch.long).unsqueeze(0).repeat(2, 1)

    calls = {}
    _install_fake_grouped_ext(monkeypatch, calls, include_groupdot_reordered_dp4a=False)
    runtime._m4_get_deepspeed_wk_asym_descriptor_from_deconcat = lambda attn_module, device: _make_test_wk_descriptor(
        device=device,
        num_key_value_heads=fake_attn_module.num_key_value_heads,
        head_dim=fake_attn_module.head_dim,
        include_reordered=True,
    )

    compressed_past = _make_cached_compressed_past(
        hidden_dim=hs_test_config.hidden_dim,
        with_cache=True,
        batch_chunk_specs=[[(0, 2), (2, 2)] for _ in range(2)],
    )
    query_states = torch.randn(2, fake_attn_module.num_heads, 1, fake_attn_module.head_dim, device="cuda", dtype=torch.float16)
    cos_2d = torch.ones((4, fake_attn_module.head_dim), device="cuda", dtype=torch.float16)
    sin_2d = torch.zeros_like(cos_2d)

    scores, encoded_len = runtime._m4_collect_scores_ds_int4_wk_asym(
        attn_module=fake_attn_module,
        compressed_past=compressed_past,
        query_states=query_states,
        cos_2d=cos_2d,
        sin_2d=sin_2d,
    )

    assert tuple(scores.shape) == (2, fake_attn_module.num_heads, 4)
    assert encoded_len == 4
    assert len(calls.get("m4_groupdot_reordered", [])) == 1
    assert len(calls.get("m4_groupdot", [])) == 0
    assert runtime._m4_groupdot_calls == 1
    assert runtime._m4_groupdot_reordered_calls == 1
    assert runtime._m4_per_batch_fallback_calls == 0


def test_runtime_m4_collect_falls_back_to_old_groupdot_when_reordered_ext_missing(
    hs_test_config,
    fake_attn_module,
    monkeypatch,
):
    hs_test_config.hidden_dim = 128
    runtime = HSOffloadRuntime(hs_test_config)
    runtime.position_ids_history = torch.arange(5, device="cuda", dtype=torch.long).unsqueeze(0).repeat(2, 1)

    calls = {}
    _install_fake_grouped_ext(monkeypatch, calls, include_groupdot=True, include_groupdot_reordered=False)
    runtime._m4_get_deepspeed_wk_asym_descriptor_from_deconcat = lambda attn_module, device: _make_test_wk_descriptor(
        device=device,
        num_key_value_heads=fake_attn_module.num_key_value_heads,
        head_dim=fake_attn_module.head_dim,
        include_reordered=True,
    )

    compressed_past = _make_cached_compressed_past(
        hidden_dim=hs_test_config.hidden_dim,
        with_cache=True,
        batch_chunk_specs=[[(0, 2), (2, 2)] for _ in range(2)],
    )
    query_states = torch.randn(2, fake_attn_module.num_heads, 1, fake_attn_module.head_dim, device="cuda", dtype=torch.float16)
    cos_2d = torch.ones((4, fake_attn_module.head_dim), device="cuda", dtype=torch.float16)
    sin_2d = torch.zeros_like(cos_2d)

    scores, encoded_len = runtime._m4_collect_scores_ds_int4_wk_asym(
        attn_module=fake_attn_module,
        compressed_past=compressed_past,
        query_states=query_states,
        cos_2d=cos_2d,
        sin_2d=sin_2d,
    )

    assert tuple(scores.shape) == (2, fake_attn_module.num_heads, 4)
    assert encoded_len == 4
    assert runtime._m4_groupdot_reordered_guard_fail_no_ext == 1
    assert len(calls.get("m4_groupdot_reordered", [])) == 0
    assert len(calls.get("m4_groupdot", [])) == 1
    assert runtime._m4_groupdot_calls == 1
    assert runtime._m4_groupdot_reordered_calls == 0


def test_runtime_m4_collect_falls_back_to_old_groupdot_when_reordered_descriptor_shape_is_invalid(
    hs_test_config,
    fake_attn_module,
    monkeypatch,
):
    hs_test_config.hidden_dim = 128
    runtime = HSOffloadRuntime(hs_test_config)
    runtime.position_ids_history = torch.arange(5, device="cuda", dtype=torch.long).unsqueeze(0).repeat(2, 1)

    calls = {}
    _install_fake_grouped_ext(monkeypatch, calls)
    runtime._m4_get_deepspeed_wk_asym_descriptor_from_deconcat = lambda attn_module, device: _make_test_wk_descriptor(
        device=device,
        num_key_value_heads=fake_attn_module.num_key_value_heads,
        head_dim=fake_attn_module.head_dim,
        include_reordered=True,
        invalid_reordered_shape=True,
    )

    compressed_past = _make_cached_compressed_past(
        hidden_dim=hs_test_config.hidden_dim,
        with_cache=True,
        batch_chunk_specs=[[(0, 2), (2, 2)] for _ in range(2)],
    )
    query_states = torch.randn(2, fake_attn_module.num_heads, 1, fake_attn_module.head_dim, device="cuda", dtype=torch.float16)
    cos_2d = torch.ones((4, fake_attn_module.head_dim), device="cuda", dtype=torch.float16)
    sin_2d = torch.zeros_like(cos_2d)

    scores, encoded_len = runtime._m4_collect_scores_ds_int4_wk_asym(
        attn_module=fake_attn_module,
        compressed_past=compressed_past,
        query_states=query_states,
        cos_2d=cos_2d,
        sin_2d=sin_2d,
    )

    assert tuple(scores.shape) == (2, fake_attn_module.num_heads, 4)
    assert encoded_len == 4
    assert runtime._m4_groupdot_reordered_guard_fail_shape == 1
    assert len(calls.get("m4_groupdot_reordered", [])) == 0
    assert len(calls.get("m4_groupdot", [])) == 1
    assert runtime._m4_groupdot_calls == 1
    assert runtime._m4_groupdot_reordered_calls == 0


def test_runtime_m4_collect_falls_back_for_non_uniform_encoded_len(
    hs_test_config,
    fake_attn_module,
    monkeypatch,
):
    hs_test_config.hidden_dim = 128
    runtime = HSOffloadRuntime(hs_test_config)
    runtime.position_ids_history = torch.arange(5, device="cuda", dtype=torch.long).unsqueeze(0).repeat(2, 1)

    calls = {}
    _install_fake_grouped_ext(monkeypatch, calls)
    runtime._m4_get_deepspeed_wk_asym_descriptor_from_deconcat = lambda attn_module, device: (
        torch.ones((1,), device=device, dtype=torch.int32),
        torch.ones((1,), device=device, dtype=torch.float16),
        torch.zeros((1,), device=device, dtype=torch.float16),
        128,
    )

    compressed_past = _make_cached_compressed_past(
        hidden_dim=hs_test_config.hidden_dim,
        with_cache=True,
        batch_chunk_specs=[[(0, 2), (2, 0)], [(0, 2), (2, 2)]],
    )
    query_states = torch.randn(2, fake_attn_module.num_heads, 1, fake_attn_module.head_dim, device="cuda", dtype=torch.float16)
    cos_2d = torch.ones((4, fake_attn_module.head_dim), device="cuda", dtype=torch.float16)
    sin_2d = torch.zeros_like(cos_2d)

    assert runtime._m4_run_compressed_score_kernel_ds_int4_wk_asym_batched(
        attn_module=fake_attn_module,
        compressed_past=compressed_past,
        query_states=query_states,
        cos_2d=cos_2d,
        sin_2d=sin_2d,
    ) is None

    with pytest.raises(RuntimeError, match="non-uniform encoded lengths"):
        runtime._m4_collect_scores_ds_int4_wk_asym(
            attn_module=fake_attn_module,
            compressed_past=compressed_past,
            query_states=query_states,
            cos_2d=cos_2d,
            sin_2d=sin_2d,
        )

    assert len(calls.get("m4_batched", [])) == 0
    assert len(calls.get("m4_groupdot", [])) == 0
    assert len(calls.get("m4", [])) == 2
    assert runtime._m4_batched_calls == 0
    assert runtime._m4_groupdot_guard_fail_nonuniform_encoded_len == 1
    assert runtime._m4_per_batch_fallback_calls == 1


@pytest.mark.parametrize(
    "batch_size,num_heads,num_key_value_heads,hidden_dim,head_dim",
    [
        (1, 2, 2, 128, 8),
        (4, 2, 2, 128, 8),
        (1, 4, 2, 128, 8),
        (1, 2, 2, 4096, 128),
    ],
)
def test_actual_m4_groupdot_reordered_dp4a_extension_matches_groupdot_and_batched_float(
    batch_size,
    num_heads,
    num_key_value_heads,
    hidden_dim,
    head_dim,
):
    ext = load_grouped_asym_int2_cuda_module()
    if not hasattr(ext, "score_ds_int4_wk_asym_batched_groupdot"):
        pytest.skip("groupdot extension symbol is unavailable")
    if not hasattr(ext, "score_ds_int4_wk_asym_batched_groupdot_reordered"):
        pytest.skip("reordered groupdot extension symbol is unavailable")
    if not hasattr(ext, "score_ds_int4_wk_asym_batched_groupdot_reordered_dp4a"):
        pytest.skip("reordered dp4a groupdot extension symbol is unavailable")

    inputs = _build_actual_groupdot_ext_inputs(
        batch_size=batch_size,
        hidden_dim=hidden_dim,
        num_heads=num_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
    )
    num_groups = int(inputs["hidden_dim"]) // 128
    packed_offset = int(inputs["encoded_len"]) * num_groups * 4
    act_packed = inputs["payloads"][..., packed_offset:]
    act_q2_codes = torch.stack(
        [
            torch.bitwise_right_shift(act_packed, 6),
            torch.bitwise_and(torch.bitwise_right_shift(act_packed, 4), 0x03),
            torch.bitwise_and(torch.bitwise_right_shift(act_packed, 2), 0x03),
            torch.bitwise_and(act_packed, 0x03),
        ],
        dim=-1,
    ).reshape(-1)
    wk_q_codes = torch.cat(
        [
            torch.bitwise_right_shift(inputs["wk_q_packed"], 4).reshape(-1),
            torch.bitwise_and(inputs["wk_q_packed"], 0x0F).reshape(-1),
        ],
        dim=0,
    )
    assert sorted(torch.unique(act_q2_codes).cpu().tolist()) == [0, 1, 2, 3]
    assert sorted(torch.unique(wk_q_codes).cpu().tolist()) == list(range(16))

    softmax_scale = float(1.0 / (inputs["head_dim"] ** 0.5))
    float_scores = ext.score_ds_int4_wk_asym_batched(
        inputs["payloads"],
        inputs["token_starts"],
        inputs["token_lens"],
        inputs["token_positions"],
        inputs["q_rope"],
        inputs["wk_q_packed"],
        inputs["wk_scale"],
        inputs["wk_min"],
        inputs["cos_2d"],
        inputs["sin_2d"],
        int(inputs["encoded_len"]),
        int(inputs["hidden_dim"]),
        128,
        0,
        int(inputs["num_heads"]),
        int(inputs["num_key_value_heads"]),
        int(inputs["head_dim"]),
        128,
        softmax_scale,
    )
    groupdot_scores = ext.score_ds_int4_wk_asym_batched_groupdot(
        inputs["payloads"],
        inputs["token_starts"],
        inputs["token_lens"],
        inputs["token_positions"],
        inputs["q_rope"],
        inputs["wk_q_packed"],
        inputs["wk_scale"],
        inputs["wk_min"],
        inputs["wk_qsum"],
        inputs["cos_2d"],
        inputs["sin_2d"],
        int(inputs["encoded_len"]),
        int(inputs["hidden_dim"]),
        128,
        0,
        int(inputs["num_heads"]),
        int(inputs["num_key_value_heads"]),
        int(inputs["head_dim"]),
        128,
        softmax_scale,
    )
    reordered_scores = ext.score_ds_int4_wk_asym_batched_groupdot_reordered(
        inputs["payloads"],
        inputs["token_starts"],
        inputs["token_lens"],
        inputs["token_positions"],
        inputs["q_rope"],
        inputs["wk_q_packed_reordered"],
        inputs["wk_scale_reordered"],
        inputs["wk_min_reordered"],
        inputs["wk_qsum_reordered"],
        inputs["cos_2d"],
        inputs["sin_2d"],
        int(inputs["encoded_len"]),
        int(inputs["hidden_dim"]),
        128,
        0,
        int(inputs["num_heads"]),
        int(inputs["num_key_value_heads"]),
        int(inputs["head_dim"]),
        128,
        softmax_scale,
    )
    reordered_dp4a_scores = ext.score_ds_int4_wk_asym_batched_groupdot_reordered_dp4a(
        inputs["payloads"],
        inputs["token_starts"],
        inputs["token_lens"],
        inputs["token_positions"],
        inputs["q_rope"],
        inputs["wk_q_packed_reordered"],
        inputs["wk_scale_reordered"],
        inputs["wk_min_reordered"],
        inputs["wk_qsum_reordered"],
        inputs["cos_2d"],
        inputs["sin_2d"],
        int(inputs["encoded_len"]),
        int(inputs["hidden_dim"]),
        128,
        0,
        int(inputs["num_heads"]),
        int(inputs["num_key_value_heads"]),
        int(inputs["head_dim"]),
        128,
        softmax_scale,
    )

    diff_dp4a_vs_scalar = (reordered_dp4a_scores - reordered_scores).abs()
    diff_dp4a_vs_groupdot = (reordered_dp4a_scores - groupdot_scores).abs()
    diff_dp4a_vs_float = (reordered_dp4a_scores - float_scores).abs()
    max_abs_dp4a_vs_scalar = float(diff_dp4a_vs_scalar.max().item())
    mean_abs_dp4a_vs_scalar = float(diff_dp4a_vs_scalar.mean().item())
    max_abs_dp4a_vs_groupdot = float(diff_dp4a_vs_groupdot.max().item())
    mean_abs_dp4a_vs_groupdot = float(diff_dp4a_vs_groupdot.mean().item())
    max_abs_dp4a_vs_float = float(diff_dp4a_vs_float.max().item())
    mean_abs_dp4a_vs_float = float(diff_dp4a_vs_float.mean().item())
    assert tuple(reordered_dp4a_scores.shape) == (batch_size, inputs["num_heads"], inputs["encoded_len"])
    assert max_abs_dp4a_vs_scalar <= 1e-3
    assert mean_abs_dp4a_vs_scalar <= 1e-3
    assert max_abs_dp4a_vs_groupdot <= 1e-3
    assert mean_abs_dp4a_vs_groupdot <= 1e-3
    assert max_abs_dp4a_vs_float <= 2e-3
    assert mean_abs_dp4a_vs_float <= 2e-3
    assert torch.allclose(reordered_dp4a_scores, reordered_scores, atol=1e-3, rtol=1e-3)
    assert torch.allclose(reordered_dp4a_scores, groupdot_scores, atol=1e-3, rtol=1e-3)
    assert torch.allclose(reordered_dp4a_scores, float_scores, atol=2e-3, rtol=1e-3)


def test_profiler_summary_exposes_new_fused_timing_metrics(hs_test_config):
    runtime = HSOffloadRuntime(hs_test_config)
    summary = runtime.profiler_summary()

    for key in (
        "m4_payload_stack_time_s",
        "m4_kernel_time_s",
        "m4_batched_kernel_time_s",
        "m4_batched_calls",
        "m4_batched_float_kernel_time_s",
        "m4_batched_float_calls",
        "m4_groupdot_kernel_time_s",
        "m4_groupdot_calls",
        "m4_groupdot_reordered_kernel_time_s",
        "m4_groupdot_reordered_calls",
        "m4_groupdot_dp4a_kernel_time_s",
        "m4_groupdot_dp4a_calls",
        "m4_groupdot_compare_count",
        "m4_groupdot_score_max_abs",
        "m4_groupdot_score_mean_abs",
        "m4_groupdot_guard_fail_no_ext",
        "m4_groupdot_guard_fail_outlier_k",
        "m4_groupdot_guard_fail_hidden_group_size",
        "m4_groupdot_guard_fail_wk_group_size",
        "m4_groupdot_guard_fail_hidden_dim",
        "m4_groupdot_guard_fail_nonuniform_encoded_len",
        "m4_groupdot_guard_fail_shape",
        "m4_groupdot_reordered_guard_fail_no_ext",
        "m4_groupdot_reordered_guard_fail_shape",
        "m4_groupdot_dp4a_guard_fail_no_ext",
        "m4_groupdot_dp4a_guard_fail_shape",
        "m4_per_batch_fallback_calls",
        "m5_payload_stack_time_s",
        "m5_weighted_sum_kernel_time_s",
        "m5c_descriptor_time_s",
        "m5c_kernel_time_s",
        "tail_kv_projection_time_s",
        "tail_current_matmul_time_s",
        "softmax_time_s",
        "decode_backend_decode_attention_entry_calls",
        "decode_backend_full_kv_rebuild_fallback_calls",
    ):
        assert key in summary

