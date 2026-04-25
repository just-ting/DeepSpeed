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

from deepspeed.runtime.hs_offload.hidden_store import CPUHiddenStore


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="HS hidden-store tests require CUDA.")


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
