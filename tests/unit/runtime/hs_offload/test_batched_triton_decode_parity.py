"""Parity smoke tests for the production batched Triton decode path.

Usage:
    PYTHONPATH=third-party/DeepSpeed:third-party/transformers/src \
    python -m pytest third-party/DeepSpeed/tests/unit/runtime/hs_offload/test_batched_triton_decode_parity.py -q

Example:
    python -m pytest \
      third-party/DeepSpeed/tests/unit/runtime/hs_offload/test_batched_triton_decode_parity.py \
      -q
"""

from __future__ import annotations

import pytest
import torch

from deepspeed.runtime.hs_offload.testing.replay_attention import reference_hidden_decode_attention_batched
from deepspeed.runtime.hs_offload.triton_decode import decode_attention_fused_batched


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Batched Triton parity tests require CUDA.")


def _make_long_context_inputs(batch_size: int = 2, past_len: int = 32, hidden_dim: int = 16, num_heads: int = 4, num_kv_heads: int = 2):
    head_dim = hidden_dim // num_heads
    scale = 0.05
    query_states = scale * torch.randn(batch_size, num_heads, 1, head_dim, device="cuda", dtype=torch.float16)
    key_states = scale * torch.randn(batch_size, num_kv_heads, 1, head_dim, device="cuda", dtype=torch.float16)
    value_states = scale * torch.randn(batch_size, num_kv_heads, 1, head_dim, device="cuda", dtype=torch.float16)
    hidden_states_past = scale * torch.randn(batch_size, past_len, hidden_dim, device="cuda", dtype=torch.float16)
    past_lens = torch.full((batch_size,), past_len, device="cuda", dtype=torch.long)
    position_ids_history = torch.arange(past_len, device="cuda", dtype=torch.long).unsqueeze(0).repeat(batch_size, 1)
    attention_mask = torch.zeros((batch_size, 1, 1, past_len + 1), device="cuda", dtype=torch.float16)
    W_k = scale * torch.randn(hidden_dim, num_kv_heads * head_dim, device="cuda", dtype=torch.float16)
    W_v = scale * torch.randn(hidden_dim, num_kv_heads * head_dim, device="cuda", dtype=torch.float16)
    cos_2d = torch.ones((past_len + 1, head_dim), device="cuda", dtype=torch.float16)
    sin_2d = torch.zeros_like(cos_2d)
    return {
        "query_states": query_states,
        "key_states": key_states,
        "value_states": value_states,
        "hidden_states_past": hidden_states_past,
        "past_lens": past_lens,
        "position_ids_history": position_ids_history,
        "attention_mask": attention_mask,
        "W_k": W_k,
        "W_v": W_v,
        "cos_2d": cos_2d,
        "sin_2d": sin_2d,
    }


def test_batched_triton_decode_matches_reference_on_long_context():
    torch.manual_seed(0)
    inputs = _make_long_context_inputs(batch_size=2, past_len=32)

    reference = reference_hidden_decode_attention_batched(**inputs)
    triton_output = decode_attention_fused_batched(chunk_size=16, **inputs)

    max_abs_diff = float(torch.max(torch.abs(reference.float() - triton_output.float())).item())
    assert max_abs_diff <= 1e-4
