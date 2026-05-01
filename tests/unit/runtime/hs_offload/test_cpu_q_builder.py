from __future__ import annotations

import torch
from torch import nn

from deepspeed.runtime.test.zero_inference.run_model_cpu_q_projection import (
    _attach_hs_zero_trace_adapter,
    CPUQBuilder,
    CPUQProjection,
)


class _ToySelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(8, 8, bias=True)


class _ToyLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = _ToySelfAttention()


class _ToyInnerModel(nn.Module):
    def __init__(self, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([_ToyLayer() for _ in range(num_layers)])


class _ToyRootModel(nn.Module):
    def __init__(self, num_layers: int = 2):
        super().__init__()
        self.model = _ToyInnerModel(num_layers=num_layers)

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None):
        del attention_mask, position_ids, past_key_values
        return input_ids


class _FakeCoordinator:
    pass


class _FakeParameterOffload:
    def __init__(self, coordinator):
        self.coordinator = coordinator

    def get_param_coordinator(self):
        return self.coordinator


class _FakeOptimizer:
    def __init__(self, coordinator):
        self.coordinator = coordinator

    def get_param_coordinator(self):
        return self.coordinator

    def hs_set_forward_start_hook(self, hook):
        self._hs_forward_start_hook = hook
        return hook


class _FakeEngine:
    def __init__(self, model, coordinator):
        self.module = model
        self.optimizer = _FakeOptimizer(coordinator)


def test_cpu_q_builder_attaches_decode_cpu_q_sidecars():
    torch.manual_seed(0)
    model = _ToyRootModel(num_layers=2)
    original_q_proj = model.model.layers[0].self_attn.q_proj
    hidden_states = torch.randn(2, 1, 8, dtype=torch.float32)

    builder = CPUQBuilder(
        model,
        compute_dtype=torch.float32,
        store_dtype=torch.float32,
        cpu_q_kernel="fp32",
    )
    info = builder.finalize_and_attach_cpu_q(model)

    attn = model.model.layers[0].self_attn
    assert attn.q_proj is original_q_proj
    assert isinstance(attn.q_proj_cpu, CPUQProjection)
    assert getattr(attn, "_hs_cpu_q_projection", False) is True
    assert info["param_count"] == 2
    assert info["wq_cpu_bytes"] > 0
    assert info["wq_cpu_build_ms"] >= 0.0

    expected = original_q_proj(hidden_states)
    actual = attn.q_proj_cpu(hidden_states)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

def test_decode_cpu_q_attaches_hs_zero_trace_adapter():
    model = _ToyRootModel(num_layers=1)
    coordinator = _FakeCoordinator()
    engine = _FakeEngine(model, coordinator)
    adapter = _attach_hs_zero_trace_adapter(engine, enabled=True)
    duplicate = _attach_hs_zero_trace_adapter(engine, enabled=True)

    assert adapter is not None
    assert duplicate is adapter
    assert getattr(model, "_hs_zero_trace_adapter_handle", None) is not None
    assert getattr(model, "_hs_zero_trace_adapter", None) is adapter
    assert getattr(engine, "_hs_zero_trace_adapter", None) is adapter
    assert getattr(engine.optimizer, "_hs_forward_start_hook", None) is not None
