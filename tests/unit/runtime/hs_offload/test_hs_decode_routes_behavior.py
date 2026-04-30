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

from types import MethodType

import pytest
import torch

from deepspeed.runtime.hs_offload.runtime import (
    HSAttentionRecomputeState,
    HSOffloadRuntime,
    HSRestoreTicket,
)
from deepspeed.runtime.hs_offload.staging import StagedRestore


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
    def _route(name):
        def _impl(self, **kwargs):
            call_log.append(name)
            query_states = kwargs["query_states"]
            attn_output = kwargs.get("attn_output")
            if attn_output is None:
                attn_output = torch.zeros_like(query_states)
            return HSAttentionRecomputeState(attn_output=attn_output, kv_seq_len=kwargs["attention_mask"].shape[-1])

        return MethodType(_impl, runtime)

    runtime._prepare_decode_attention_short_exact = _route("short_exact")
    runtime._prepare_decode_attention_fused = _route("triton")
    runtime._prepare_decode_attention_rebuild = _route("rebuild")


@pytest.mark.parametrize(
    "policy_mode,batch_size,past_len,allow_batched,output_attentions,expected_route",
    [
        ("auto", 1, 8, False, False, "short_exact"),
        ("auto", 1, 32, False, False, "triton"),
        ("auto", 1, 32, False, True, "rebuild"),
        ("auto", 2, 32, False, False, "rebuild"),
        ("auto", 2, 32, True, False, "triton"),
        ("rebuild", 1, 32, True, False, "rebuild"),
        ("short_exact", 2, 32, True, False, "short_exact"),
    ],
)
def test_prepare_decode_attention_route_dispatch(
    hs_test_config,
    fake_attn_module,
    rope_apply_fn,
    policy_mode,
    batch_size,
    past_len,
    allow_batched,
    output_attentions,
    expected_route,
):
    runtime = HSOffloadRuntime(hs_test_config)
    runtime.set_decode_backend_policy(policy_mode, short_context_exact_threshold=16)
    runtime.triton_decode_enabled = True
    runtime.allow_batched_triton_decode = allow_batched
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
    assert call_log == [expected_route]
