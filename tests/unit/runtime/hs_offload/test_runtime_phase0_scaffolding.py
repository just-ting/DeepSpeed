"""Phase 0 scaffolding tests for HS decode overlap orchestration.

Usage:
    PYTHONPATH=third-party/DeepSpeed:third-party/transformers/src \
    python -m pytest third-party/DeepSpeed/tests/unit/runtime/hs_offload/test_runtime_phase0_scaffolding.py -q
"""

from __future__ import annotations

import pytest
import torch

from deepspeed.runtime.hs_offload.runtime import (
    HSDecodeContext,
    HSDecodeRequest,
    HSDecodeStepState,
    HSOffloadRuntime,
    HSRestoreTicket,
    HSWorkTicket,
)
from deepspeed.runtime.hs_offload.staging import StagedRestore


class _CountingRotaryEmbedding(torch.nn.Module):
    def __init__(self, dim: int = 4, max_position_embeddings: int = 16, base: float = 10000.0):
        super().__init__()
        self.dim = int(dim)
        self.max_position_embeddings = int(max_position_embeddings)
        self.base = float(base)
        inv_freq = 1.0 / (
            self.base ** (torch.arange(0, self.dim, 2, dtype=torch.float32) / float(self.dim))
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.max_seq_len_cached = self.max_position_embeddings
        positions = torch.arange(self.max_seq_len_cached, dtype=self.inv_freq.dtype)
        freqs = torch.einsum("i,j->ij", positions, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)
        self.calls = 0

    def forward(self, x, seq_len=None):
        del x
        self.calls += 1
        if seq_len is None:
            raise ValueError("seq_len must be provided.")
        return (
            self.cos_cached[:, :, :seq_len, ...],
            self.sin_cached[:, :, :seq_len, ...],
        )


def test_work_ticket_is_lazy_and_single_shot():
    call_count = 0

    def _producer():
        nonlocal call_count
        call_count += 1
        return {"value": 7}

    ticket = HSWorkTicket(kind="unit_test", layer_idx=3, producer=_producer)

    assert ticket.launched is False
    assert ticket.consumed is False
    assert ticket.launch() == {"value": 7}
    assert call_count == 1
    assert ticket.launched is True
    assert ticket.consumed is False

    assert ticket.consume() == {"value": 7}
    assert call_count == 1
    assert ticket.consumed is True


def test_get_step_rope_uses_rotary_buffers_without_module_forward(hs_test_config):
    runtime = HSOffloadRuntime(hs_test_config)
    rotary_emb = _CountingRotaryEmbedding(dim=4, max_position_embeddings=16)

    cos, sin = runtime.get_step_rope(
        rotary_emb,
        kv_seq_len=6,
        device=torch.device("cpu"),
        dtype=torch.float16,
    )

    assert rotary_emb.calls == 0
    assert tuple(cos.shape) == (6, 4)
    assert tuple(sin.shape) == (6, 4)
    assert cos.dtype == torch.float16
    assert sin.dtype == torch.float16


def test_begin_decode_step_respects_hidden_prefetch_overlap_toggle(hs_test_config, monkeypatch):
    monkeypatch.setenv("HS_PAST_DECOMPRESS_SUBMIT", "layer_restore")
    runtime = HSOffloadRuntime(hs_test_config)
    prefetched_layers = []
    runtime._issue_prefetch = lambda layer_idx: prefetched_layers.append(int(layer_idx))

    runtime.decode_hidden_prefetch_overlap = False
    runtime.begin_decode_step(step=7)
    assert prefetched_layers == []

    runtime.decode_hidden_prefetch_overlap = True
    runtime.begin_decode_step(step=8)
    assert prefetched_layers == [0]


def test_profiler_summary_exposes_configured_num_layers(hs_test_config):
    hs_test_config.num_layers = 17
    runtime = HSOffloadRuntime(hs_test_config)

    summary = runtime.profiler_summary()

    assert summary["num_layers"] == 17.0


def test_wait_restore_ticket_respects_hidden_prefetch_overlap_toggle(hs_test_config, monkeypatch):
    monkeypatch.setenv("HS_PAST_DECOMPRESS_SUBMIT", "layer_restore")
    runtime = HSOffloadRuntime(hs_test_config)
    runtime.staging.sync_compute_stream = lambda slot_idx: None

    prefetched_layers = []
    runtime._issue_prefetch = lambda layer_idx: prefetched_layers.append(int(layer_idx))

    restore_ticket = HSRestoreTicket(
        layer_idx=3,
        step=11,
        staged_restore=StagedRestore(
            layer_idx=3,
            slot_idx=0,
            restored_hidden=torch.empty(1, 0, hs_test_config.hidden_dim),
            past_lens=torch.zeros(1, dtype=torch.long),
        ),
    )

    runtime.decode_hidden_prefetch_overlap = False
    runtime.wait_restore_ticket(restore_ticket)
    assert prefetched_layers == []

    restore_ticket.synchronized = False
    restore_ticket.consumed = False
    runtime.decode_hidden_prefetch_overlap = True
    runtime.wait_restore_ticket(restore_ticket)
    assert prefetched_layers == [4]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Phase 0 HS runtime scaffolding test requires CUDA.")
def test_submit_consume_decode_layer_work_roundtrip(hs_test_config, fake_attn_module):
    runtime = HSOffloadRuntime(hs_test_config)
    batch_size = 1
    past_len = 4

    runtime.mode = "decode"
    runtime.decode_past_len = past_len
    runtime.position_ids_history = (
        torch.arange(past_len + 1, device="cuda", dtype=torch.long).unsqueeze(0).repeat(batch_size, 1)
    )
    position_ids = torch.full((batch_size, 1), past_len, device="cuda", dtype=torch.long)
    cache_seqlens = torch.full((batch_size,), past_len, device="cuda", dtype=torch.long)
    runtime._decode_step_state = HSDecodeStepState(
        bsz=batch_size,
        q_len=1,
        past_key_values_length=past_len,
        cache_seqlens=cache_seqlens,
        cache_position=position_ids.clone(),
        position_ids_history=runtime.position_ids_history,
    )
    runtime.store._seq_lens = torch.full((batch_size,), past_len, dtype=torch.long)
    runtime.store._seq_len = past_len

    restored_hidden = torch.randn(batch_size, past_len, hs_test_config.hidden_dim, device="cuda", dtype=torch.float16)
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

    attention_mask = torch.zeros((batch_size, 1, 1, past_len + 1), device="cuda", dtype=torch.float16)

    layer_work = runtime.submit_decode_layer_work(
        attn_module=fake_attn_module,
        bsz=batch_size,
        q_len=1,
        position_ids=position_ids,
        attention_mask=attention_mask,
        output_attentions=False,
    )

    assert isinstance(layer_work.decode_request, HSDecodeRequest)
    assert layer_work.step == past_len
    assert layer_work.layer_idx == int(fake_attn_module.layer_idx)
    assert layer_work.weight_ticket is not None and layer_work.weight_ticket.launched is True
    assert layer_work.store_ticket is not None and layer_work.store_ticket.launched is True
    assert runtime._submitted_decode_layer_work_count == 1

    context = runtime.consume_decode_layer_work(layer_work, fake_attn_module)

    assert context.restored_past_len == past_len
    assert tuple(context.h_gpu_past.shape) == (batch_size, past_len, hs_test_config.hidden_dim)
    assert torch.equal(context.past_lens, torch.full((batch_size,), past_len, device="cuda", dtype=torch.long))
    assert layer_work.context_ready is True
    assert layer_work.consumed is False
    assert runtime._consumed_decode_layer_work_count == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Milestone 1 HS runtime overlap test requires CUDA.")
def test_finish_decode_attention_defers_query_wait_until_after_kv_rebuild(hs_test_config, fake_attn_module, rope_apply_fn):
    runtime = HSOffloadRuntime(hs_test_config)
    batch_size = 1
    past_len = 4
    q_len = 1
    fake_attn_module.rotary_emb.dim = fake_attn_module.head_dim

    runtime.mode = "decode"
    runtime.decode_past_len = past_len
    runtime.position_ids_history = (
        torch.arange(past_len + q_len, device="cuda", dtype=torch.long).unsqueeze(0).repeat(batch_size, 1)
    )

    context = HSDecodeContext(
        h_gpu_past=torch.randn(batch_size, past_len, hs_test_config.hidden_dim, device="cuda", dtype=torch.float16),
        past_lens=torch.full((batch_size,), past_len, device="cuda", dtype=torch.long),
        restored_past_len=past_len,
    )

    wait_log = []

    class _DeferredQueryTicket:
        def __init__(self, tensor):
            self.tensor = tensor

        def wait(self):
            wait_log.append("query_wait")
            return self.tensor

    query_ticket = _DeferredQueryTicket(
        torch.randn(
            batch_size,
            q_len,
            fake_attn_module.num_heads * fake_attn_module.head_dim,
            device="cuda",
            dtype=torch.float16,
        )
    )

    key_states = torch.randn(
        batch_size,
        fake_attn_module.num_key_value_heads,
        q_len,
        fake_attn_module.head_dim,
        device="cuda",
        dtype=torch.float16,
    )
    value_states = torch.randn_like(key_states)
    position_ids = torch.full((batch_size, q_len), past_len, device="cuda", dtype=torch.long)
    attention_mask = torch.zeros((batch_size, 1, q_len, past_len + q_len), device="cuda", dtype=torch.float16)

    def _project_past_kv_fn(h_states):
        assert wait_log == []
        batch_size_local, chunk_len, _ = h_states.shape
        out_shape = (
            batch_size_local,
            chunk_len,
            fake_attn_module.num_key_value_heads * fake_attn_module.head_dim,
        )
        return (
            torch.zeros(out_shape, device=h_states.device, dtype=h_states.dtype),
            torch.zeros(out_shape, device=h_states.device, dtype=h_states.dtype),
        )

    state = runtime.finish_decode_attention(
        context=context,
        attn_module=fake_attn_module,
        query_states=None,
        query_states_ticket=query_ticket,
        wait_query_fn=lambda ticket: ticket.wait(),
        key_states=key_states,
        value_states=value_states,
        position_ids=position_ids,
        attention_mask=attention_mask,
        rope_apply_fn=rope_apply_fn,
        output_attentions=False,
        project_past_kv_fn=_project_past_kv_fn,
        compute_dtype=torch.float16,
    )

    assert wait_log == ["query_wait"]
    assert state.query_states is not None
    assert tuple(state.query_states.shape) == (
        batch_size,
        fake_attn_module.num_heads,
        q_len,
        fake_attn_module.head_dim,
    )
