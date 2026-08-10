from __future__ import annotations

import collections
import threading
import types

import pytest
import torch
from torch import nn

import deepspeed.runtime.zero.partitioned_param_coordinator as coordinator_module
from deepspeed.runtime.hs_offload.zero_trace_adapter import (
    HSZeroTraceAdapter,
    attach_hs_zero_trace_adapter,
)
from deepspeed.accelerator import get_accelerator
from deepspeed.runtime.swap_tensor.partitioned_param_swapper import PartitionedParamStatus
from deepspeed.runtime.zero.offload_config import OffloadDeviceEnum
from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
from deepspeed.runtime.zero.partitioned_param_coordinator import (
    HSCompleteTrace,
    HSParamTraceEntry,
    PartitionedParameterCoordinator,
    ZeRoTraceMode,
)


class _ToySelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(8, 8, bias=False)
        self.k_proj = nn.Linear(8, 8, bias=False)
        self.v_proj = nn.Linear(8, 8, bias=False)
        self.rotary_emb = _ToyRotaryEmbedding()
        self.o_proj = nn.Linear(8, 8, bias=False)
        self.hs_offload = False
        self.hs_runtime = None


class _ToyRotaryEmbedding(nn.Module):
    def forward(self, x, seq_len=None):
        if seq_len is None:
            raise ValueError("seq_len must be provided.")
        cos = torch.ones((1, 1, seq_len, x.shape[-1]), dtype=x.dtype, device=x.device)
        sin = torch.zeros_like(cos)
        return cos, sin


class _ToyLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = _ToySelfAttention()
        self.mlp = nn.Linear(8, 8, bias=False)


class _ToyInnerModel(nn.Module):
    def __init__(self, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([_ToyLayer() for _ in range(num_layers)])


class _ToyRootModel(nn.Module):
    def __init__(self, num_layers: int = 1):
        super().__init__()
        self.model = _ToyInnerModel(num_layers=num_layers)

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None):
        del attention_mask, position_ids, past_key_values
        return input_ids


def _mark_module_ids(model):
    for module_id, module in enumerate(model.modules()):
        module.ds_id = int(module_id)
        module.ds_external_parameters = lambda: []


def _mark_param_ids(model):
    for param_id, (_, param) in enumerate(model.named_parameters(), start=1):
        param.ds_id = int(param_id)
        param.ds_numel = int(param.numel())
        param.ds_shape = tuple(param.shape)
        param.ds_persist = False
        param.ds_status = ZeroParamStatus.NOT_AVAILABLE
        param.ds_active_sub_modules = set()
        param.is_external_param = False
        param.nvme_swapper = None
        param.ds_secondary_tensor = None
        param.ds_tensor = types.SimpleNamespace(
            final_location=OffloadDeviceEnum.none,
            status=PartitionedParamStatus.AVAILABLE,
        )
        param.partition_numel = types.MethodType(lambda self: self.ds_numel, param)


def _build_trace_from_modules(modules) -> HSCompleteTrace:
    normalized_modules = tuple(modules)
    param_entries = []
    for step_id, module in enumerate(normalized_modules):
        for _, param in sorted(module.named_parameters(recurse=False), key=lambda pair: pair[1].ds_id):
            param_entries.append(
                HSParamTraceEntry(
                    param=param,
                    step_id_last_used_at=int(step_id),
                )
            )
    return HSCompleteTrace(
        submodule_order=normalized_modules,
        param_order=tuple(param_entries),
    )


class _FakeCoordinator:
    def __init__(self, current_trace: HSCompleteTrace, build_error: Exception | None = None):
        self.current_trace = current_trace
        self.complete = True
        self.invalid = False
        self.build_error = build_error
        self.export_calls = 0
        self.build_calls = []
        self.install_calls = []
        self.invalidations = 0

    def is_complete_trace(self):
        return self.complete and not self.invalid

    def is_invalid_trace(self):
        return self.invalid

    def hs_export_complete_trace(self):
        if not self.is_complete_trace():
            raise RuntimeError("trace is not complete")
        self.export_calls += 1
        return self.current_trace

    def hs_build_complete_trace_from_module_order(self, submodule_order):
        if self.build_error is not None:
            raise self.build_error
        normalized_modules = tuple(submodule_order)
        self.build_calls.append(normalized_modules)
        return _build_trace_from_modules(normalized_modules)

    def hs_install_complete_trace(self, trace):
        self.current_trace = trace
        self.complete = True
        self.invalid = False
        self.install_calls.append(trace)

    def hs_invalidate_trace(self):
        if self.invalid:
            return False
        self.invalid = True
        self.complete = False
        self.invalidations += 1
        return True


class _FakeParameterOffload:
    def __init__(self, coordinator):
        self.coordinator = coordinator

    def get_param_coordinator(self):
        return self.coordinator


class _FakeOptimizer:
    def __init__(self, coordinator):
        self.parameter_offload = _FakeParameterOffload(coordinator)


class _FakeDirectCoordinatorOptimizer:
    def __init__(self, coordinator):
        self.coordinator = coordinator

    def get_param_coordinator(self):
        return self.coordinator


class _FakeNativeHookDirectCoordinatorOptimizer(_FakeDirectCoordinatorOptimizer):
    def __init__(self, coordinator):
        super().__init__(coordinator)
        self._hs_forward_start_hook = None

    def hs_set_forward_start_hook(self, hook):
        self._hs_forward_start_hook = hook
        return hook


class _FakeEngine:
    def __init__(self, model, coordinator):
        self.module = model
        self.optimizer = _FakeOptimizer(coordinator)


class _FakeDirectCoordinatorEngine:
    def __init__(self, model, coordinator):
        self.module = model
        self.optimizer = _FakeDirectCoordinatorOptimizer(coordinator)


class _FakeNativeHookDirectCoordinatorEngine:
    def __init__(self, model, coordinator):
        self.module = model
        self.optimizer = _FakeNativeHookDirectCoordinatorOptimizer(coordinator)


def _run_zero_inference_forward(engine, **kwargs):
    engine.optimizer._hs_forward_start_hook(engine.module, (), kwargs)
    return engine.module(**kwargs)


def _make_prefill_trace_model():
    model = _ToyRootModel(num_layers=1)
    _mark_module_ids(model)
    _mark_param_ids(model)
    layer = model.model.layers[0]
    attn = layer.self_attn
    attn._hs_cpu_q_projection = True
    attn.q_proj_cpu = object()
    module_order = (
        attn.q_proj,
        attn.k_proj,
        attn.v_proj,
        attn.o_proj,
        layer.mlp,
    )
    return model, _build_trace_from_modules(module_order)


def _make_prefill_trace_model_with_rotary():
    model = _ToyRootModel(num_layers=1)
    _mark_module_ids(model)
    _mark_param_ids(model)
    layer = model.model.layers[0]
    attn = layer.self_attn
    attn.hs_offload = True
    attn.hs_runtime = object()
    module_order = (
        attn.q_proj,
        attn.k_proj,
        attn.v_proj,
        attn.rotary_emb,
        attn.o_proj,
        layer.mlp,
    )
    return model, _build_trace_from_modules(module_order)


def _mark_params_available(*params):
    for param in params:
        param.ds_persist = True
        param.ds_status = ZeroParamStatus.AVAILABLE


class _FakeProfiler:
    def reset_events(self):
        return None

    def log_events(self):
        return None

    def start_event(self, *args, **kwargs):
        del args, kwargs
        return None

    def stop_event(self, *args, **kwargs):
        del args, kwargs
        return None


def _make_fetch_recording_coordinator():
    coordinator_module.print_rank_0 = lambda *args, **kwargs: None
    coordinator = PartitionedParameterCoordinator.__new__(PartitionedParameterCoordinator)
    coordinator._PartitionedParameterCoordinator__trace_mode = ZeRoTraceMode.INVALID
    coordinator._PartitionedParameterCoordinator__submodule_order = []
    coordinator._PartitionedParameterCoordinator__param_order = []
    coordinator._PartitionedParameterCoordinator__most_recent_step_id_param_fetched_for = collections.defaultdict(
        lambda: int(-1e10)
    )
    coordinator._PartitionedParameterCoordinator__step_id_module_fetched_for = collections.defaultdict(
        lambda: collections.deque()
    )
    coordinator._PartitionedParameterCoordinator__param_queue = None
    coordinator._PartitionedParameterCoordinator__prefetch_bucket_sz = 1024
    coordinator._PartitionedParameterCoordinator__prefetch_nvme = False
    coordinator._PartitionedParameterCoordinator__allgather_stream = get_accelerator().current_stream()
    coordinator._PartitionedParameterCoordinator__inflight_param_registry = {}
    coordinator._PartitionedParameterCoordinator__n_available_params = 0
    coordinator._PartitionedParameterCoordinator__max_n_available_params = 1024
    coordinator._PartitionedParameterCoordinator__max_reuse_dist_in_numel = 1024
    coordinator._PartitionedParameterCoordinator__ongoing_fetch_events = collections.deque()
    coordinator._PartitionedParameterCoordinator__max_ongoing_fetch_events = 2
    coordinator._PartitionedParameterCoordinator__profiler = _FakeProfiler()
    coordinator._PartitionedParameterCoordinator__log_trace_cache_warnings = False
    coordinator.fast_sharding_for_leaf_module = False
    coordinator._PartitionedParameterCoordinator__ongoing_fetch_leaf_module_events = collections.defaultdict(
        threading.Event
    )
    coordinator._PartitionedParameterCoordinator__leaf_module_lock = threading.Lock()
    coordinator._PartitionedParameterCoordinator__hs_param_fetch_lock = threading.RLock()
    coordinator._PartitionedParameterCoordinator__leased_param_owner_counts = collections.defaultdict(
        collections.Counter
    )
    coordinator._PartitionedParameterCoordinator__lease_pending_releases = {}
    coordinator.recorded_all_gather_calls = []

    def _recording_all_gather(self, params, forward):
        ordered = tuple(sorted(params, key=lambda param: param.ds_id))
        self.recorded_all_gather_calls.append(
            {
                "forward": bool(forward),
                "param_ids": tuple(param.ds_id for param in ordered),
            }
        )
        for param in ordered:
            param.ds_status = ZeroParamStatus.AVAILABLE

    coordinator._PartitionedParameterCoordinator__all_gather_params = types.MethodType(  # type: ignore[attr-defined]
        _recording_all_gather,
        coordinator,
    )
    return coordinator


def test_hs_zero_trace_adapter_collects_decode_omitted_q_proj_modules():
    model, prefill_trace = _make_prefill_trace_model()
    coordinator = _FakeCoordinator(prefill_trace)
    engine = _FakeNativeHookDirectCoordinatorEngine(model, coordinator)

    adapter = HSZeroTraceAdapter(engine)
    omitted_modules = adapter._hs_collect_decode_omitted_modules()

    assert omitted_modules == {model.model.layers[0].self_attn.q_proj}


def test_hs_zero_trace_adapter_rejects_training_style_zero_owner():
    model, prefill_trace = _make_prefill_trace_model()
    coordinator = _FakeCoordinator(prefill_trace)
    engine = _FakeEngine(model, coordinator)

    with pytest.raises(RuntimeError, match="Training-style ZeRO optimizer wrappers are not supported"):
        attach_hs_zero_trace_adapter(engine, enabled=True)


def test_hs_zero_trace_adapter_rejects_missing_native_forward_start_hook():
    model, prefill_trace = _make_prefill_trace_model()
    coordinator = _FakeCoordinator(prefill_trace)
    engine = _FakeDirectCoordinatorEngine(model, coordinator)

    with pytest.raises(RuntimeError, match="hs_set_forward_start_hook"):
        attach_hs_zero_trace_adapter(engine, enabled=True)


def test_hs_zero_trace_adapter_prefers_native_zero_offload_start_hook_when_available():
    model, prefill_trace = _make_prefill_trace_model()
    coordinator = _FakeCoordinator(prefill_trace)
    engine = _FakeNativeHookDirectCoordinatorEngine(model, coordinator)
    input_ids = torch.ones(1, 1, dtype=torch.long)
    past_key_values = [(torch.empty(1, 1, 0, 0), torch.empty(1, 1, 0, 0))]

    adapter = attach_hs_zero_trace_adapter(engine, enabled=True)
    assert adapter.attach_mode == "zero_offload_forward_start_hook"
    assert engine.optimizer._hs_forward_start_hook.__self__ is adapter
    assert engine.optimizer._hs_forward_start_hook.__func__ is adapter._hs_trace_adaptation_hook.__func__
    assert len(model._forward_pre_hooks) == 0

    engine.optimizer._hs_forward_start_hook(model, (input_ids,), {})
    engine.optimizer._hs_forward_start_hook(model, (input_ids,), {"past_key_values": past_key_values})

    assert coordinator.invalidations == 0
    assert len(coordinator.install_calls) == 1
    assert adapter.last_phase == "decode"


def test_hs_zero_trace_adapter_builds_decode_trace_without_q_proj():
    model, prefill_trace = _make_prefill_trace_model()
    coordinator = _FakeCoordinator(prefill_trace)
    engine = _FakeNativeHookDirectCoordinatorEngine(model, coordinator)

    adapter = HSZeroTraceAdapter(engine)
    decode_trace = adapter._hs_build_decode_complete_trace()
    layer = model.model.layers[0]
    attn = layer.self_attn

    assert decode_trace.submodule_order == (
        attn.k_proj,
        attn.v_proj,
        attn.o_proj,
        layer.mlp,
    )
    assert attn.q_proj not in decode_trace.submodule_order
    assert [entry.param.ds_id for entry in decode_trace.param_order] == [2, 3, 4, 5]


def test_hs_zero_trace_adapter_builds_decode_trace_without_q_proj_and_rotary_emb():
    model, prefill_trace = _make_prefill_trace_model_with_rotary()
    coordinator = _FakeCoordinator(prefill_trace)
    engine = _FakeNativeHookDirectCoordinatorEngine(model, coordinator)

    layer = model.model.layers[0]
    attn = layer.self_attn
    attn._hs_cpu_q_projection = True
    attn.q_proj_cpu = object()

    adapter = HSZeroTraceAdapter(engine)
    decode_trace = adapter._hs_build_decode_complete_trace()

    assert decode_trace.submodule_order == (
        attn.k_proj,
        attn.v_proj,
        attn.o_proj,
        layer.mlp,
    )
    assert attn.q_proj not in decode_trace.submodule_order
    assert attn.rotary_emb not in decode_trace.submodule_order
    assert [entry.param.ds_id for entry in decode_trace.param_order] == [2, 3, 4, 5]


def test_hs_zero_trace_adapter_keeps_first_decode_step_on_complete_trace():
    model, prefill_trace = _make_prefill_trace_model()
    coordinator = _FakeCoordinator(prefill_trace)
    engine = _FakeNativeHookDirectCoordinatorEngine(model, coordinator)

    adapter = attach_hs_zero_trace_adapter(engine, enabled=True)
    input_ids = torch.ones(1, 1, dtype=torch.long)
    past_key_values = [(torch.empty(1, 1, 0, 0), torch.empty(1, 1, 0, 0))]

    _run_zero_inference_forward(engine, input_ids=input_ids)
    _run_zero_inference_forward(engine, input_ids=input_ids, past_key_values=past_key_values)

    assert adapter is engine._hs_zero_trace_adapter
    assert getattr(model, "_hs_zero_trace_adapter_handle", None) is not None
    assert coordinator.invalidations == 0
    assert len(coordinator.install_calls) == 1
    assert coordinator.current_trace.submodule_order == coordinator.install_calls[0].submodule_order
    assert model.model.layers[0].self_attn.q_proj not in coordinator.current_trace.submodule_order
    assert adapter.last_phase == "decode"
    assert adapter.adaptation_count == 1


def test_hs_zero_trace_adapter_restores_prefill_trace_after_decode_phase():
    model, prefill_trace = _make_prefill_trace_model()
    coordinator = _FakeCoordinator(prefill_trace)
    engine = _FakeNativeHookDirectCoordinatorEngine(model, coordinator)

    adapter = attach_hs_zero_trace_adapter(engine, enabled=True)
    input_ids = torch.ones(1, 1, dtype=torch.long)
    past_key_values = [(torch.empty(1, 1, 0, 0), torch.empty(1, 1, 0, 0))]

    _run_zero_inference_forward(engine, input_ids=input_ids)
    _run_zero_inference_forward(engine, input_ids=input_ids, past_key_values=past_key_values)
    _run_zero_inference_forward(engine, input_ids=input_ids)

    assert len(coordinator.install_calls) == 2
    assert coordinator.install_calls[0].submodule_order != prefill_trace.submodule_order
    assert coordinator.install_calls[1].submodule_order == prefill_trace.submodule_order
    assert coordinator.current_trace.submodule_order == prefill_trace.submodule_order
    assert adapter.last_phase == "prefill"


def test_hs_zero_trace_adapter_falls_back_to_invalidation_on_adaptation_error():
    model, prefill_trace = _make_prefill_trace_model()
    coordinator = _FakeCoordinator(prefill_trace, build_error=RuntimeError("boom"))
    engine = _FakeNativeHookDirectCoordinatorEngine(model, coordinator)

    attach_hs_zero_trace_adapter(engine, enabled=True)
    input_ids = torch.ones(1, 1, dtype=torch.long)
    past_key_values = [(torch.empty(1, 1, 0, 0), torch.empty(1, 1, 0, 0))]

    _run_zero_inference_forward(engine, input_ids=input_ids)
    _run_zero_inference_forward(engine, input_ids=input_ids, past_key_values=past_key_values)

    adapter = engine._hs_zero_trace_adapter
    assert coordinator.invalidations == 1
    assert coordinator.invalid is True
    assert len(coordinator.install_calls) == 0
    assert adapter.fallback_invalidation_count == 1


def test_hs_zero_trace_adapter_first_decode_prefetch_skips_resident_kv_and_targets_o_proj_mlp():
    model, prefill_trace = _make_prefill_trace_model()
    coordinator = _make_fetch_recording_coordinator()
    coordinator.hs_install_complete_trace(prefill_trace)
    engine = _FakeNativeHookDirectCoordinatorEngine(model, coordinator)
    layer = model.model.layers[0]
    _mark_params_available(
        layer.self_attn.k_proj.weight,
        layer.self_attn.v_proj.weight,
    )

    attach_hs_zero_trace_adapter(engine, enabled=True)
    input_ids = torch.ones(1, 1, dtype=torch.long)
    past_key_values = [(torch.empty(1, 1, 0, 0), torch.empty(1, 1, 0, 0))]

    _run_zero_inference_forward(engine, input_ids=input_ids)
    _run_zero_inference_forward(engine, input_ids=input_ids, past_key_values=past_key_values)

    k_proj = layer.self_attn.k_proj
    coordinator.fetch_sub_module(k_proj, forward=True)
    profile = engine._hs_zero_trace_adapter.profile_summary()

    assert coordinator.is_complete_trace() is True
    assert len(coordinator.recorded_all_gather_calls) == 1
    assert coordinator.recorded_all_gather_calls[0]["param_ids"] == (4, 5)
    assert layer.self_attn.q_proj.weight.ds_status == ZeroParamStatus.NOT_AVAILABLE
    assert layer.self_attn.o_proj.weight.ds_status == ZeroParamStatus.AVAILABLE
    assert layer.mlp.weight.ds_status == ZeroParamStatus.AVAILABLE
    assert profile["first_decode_adaptation"]["seen"] is True
    assert profile["first_decode_adaptation"]["complete_trace"] is True
    assert profile["first_decode_prefetch"]["seen"] is True
    assert profile["first_decode_prefetch"]["complete_trace"] is True
    assert profile["first_decode_prefetch"]["current_submodule_name"].endswith("model.layers.0.self_attn.k_proj")
    assert profile["first_decode_prefetch"]["param_ids"] == [4, 5]
    assert profile["first_decode_prefetch"]["contains_q_proj"] is False
    assert profile["first_decode_prefetch"]["contains_k_proj"] is False
    assert profile["first_decode_prefetch"]["contains_v_proj"] is False
    assert profile["first_decode_prefetch"]["contains_o_proj"] is True
    assert profile["first_decode_prefetch"]["contains_mlp"] is True
    assert profile["decode_prefetch_events_by_forward"]["1"][0]["param_ids"] == [4, 5]
    assert profile["decode_first_relevant_prefetch_by_forward"]["1"]["seen"] is True
    assert profile["decode_first_relevant_prefetch_by_forward"]["1"]["param_ids"] == [4, 5]
