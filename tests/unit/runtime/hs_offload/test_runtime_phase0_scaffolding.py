"""Phase 0 scaffolding tests for HS decode overlap orchestration.

Usage:
    PYTHONPATH=third-party/DeepSpeed:third-party/transformers/src \
    python -m pytest third-party/DeepSpeed/tests/unit/runtime/hs_offload/test_runtime_phase0_scaffolding.py -q
"""

from __future__ import annotations

import pytest
import torch

from deepspeed.runtime.hs_offload.runtime import (
    HSDecodeRequest,
    HSOffloadRuntime,
    HSRestoreTicket,
    HSWorkTicket,
)
from deepspeed.runtime.hs_offload.staging import StagedRestore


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

    position_ids = torch.full((batch_size, 1), past_len, device="cuda", dtype=torch.long)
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
