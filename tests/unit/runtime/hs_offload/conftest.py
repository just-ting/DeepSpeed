"""Shared fixtures for HS offload runtime tests.

Usage:
    Pytest will auto-discover this file for tests under
    `tests/unit/runtime/hs_offload/`.

Example:
    PYTHONPATH=third-party/DeepSpeed:third-party/transformers/src \
    python -m pytest third-party/DeepSpeed/tests/unit/runtime/hs_offload -q
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from deepspeed.runtime.hs_offload.config import HSOffloadConfig


def make_test_config(
    hidden_dim: int = 16,
    max_gen_len: int = 64,
    block_size: int = 4,
    codec_name: str = "fp16",
    stage_slots: int = 2,
    async_store: bool = True,
    async_compression: bool = False,
    decode_hidden_prefetch_overlap: bool = True,
):
    return HSOffloadConfig(
        enabled=True,
        max_gen_len=max_gen_len,
        store_dtype=torch.float16,
        device="cpu",
        block_size=block_size,
        codec_name=codec_name,
        hidden_dim=hidden_dim,
        stage_slots=stage_slots,
        async_store=async_store,
        async_compression=async_compression,
        decode_hidden_prefetch_overlap=decode_hidden_prefetch_overlap,
        triton_chunk_size=32,
    )


class IdentityRotaryEmbedding:
    def __call__(self, x, seq_len=None):
        if seq_len is None:
            raise ValueError("seq_len must be provided for IdentityRotaryEmbedding.")
        cos = torch.ones((1, 1, seq_len, x.shape[-1]), device=x.device, dtype=x.dtype)
        sin = torch.zeros_like(cos)
        return cos, sin


class FakeAttentionModule(torch.nn.Module):
    def __init__(self, hidden_dim: int = 16, num_heads: int = 4, num_key_value_heads: int = 2, layer_idx: int = 0):
        super().__init__()
        self.hidden_size = hidden_dim
        self.num_heads = num_heads
        self.num_key_value_heads = num_key_value_heads
        self.num_key_value_groups = num_heads // num_key_value_heads
        self.head_dim = hidden_dim // num_heads
        self.layer_idx = layer_idx
        self.config = SimpleNamespace(model_type="llama")
        self.q_proj = torch.nn.Linear(hidden_dim, num_heads * self.head_dim, bias=False).cuda().half()
        self.k_proj = torch.nn.Linear(hidden_dim, num_key_value_heads * self.head_dim, bias=False).cuda().half()
        self.v_proj = torch.nn.Linear(hidden_dim, num_key_value_heads * self.head_dim, bias=False).cuda().half()
        self.rotary_emb = IdentityRotaryEmbedding()


def identity_rope_apply_fn(query_states, key_states, cos, sin, position_ids):
    del cos, sin, position_ids
    return query_states, key_states


@pytest.fixture
def hs_test_config():
    return make_test_config()


@pytest.fixture
def fake_attn_module():
    return FakeAttentionModule()


@pytest.fixture
def rope_apply_fn():
    return identity_rope_apply_fn
