from __future__ import annotations

import collections
import threading
import types
from collections import deque

import pytest
import torch
from torch import nn

from deepspeed.runtime.test.zero_inference.run_hs_offload_model import DecodeResidencyController
from deepspeed.runtime.zero.partitioned_param_coordinator import (
    HSCompleteTrace,
    PartitionedParameterCoordinator,
    ZeRoTraceMode,
)
from deepspeed.runtime.swap_tensor.partitioned_param_swapper import PartitionedParamStatus
from deepspeed.runtime.zero.offload_config import OffloadDeviceEnum
from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus


class _ToyProj(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(8, 8, dtype=torch.float32))


class _ToySelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.k_proj = _ToyProj()
        self.v_proj = _ToyProj()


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


class _Holder:
    def __init__(self):
        self.persistent_parameters = []


class _FakeEngine:
    def __init__(self, model):
        self.module = model
        self.optimizer = _Holder()
        self.optimizer.parameter_offload = _Holder()


def _mark_zero_params(model):
    next_id = 1
    for _, param in model.named_parameters():
        param.ds_id = next_id
        param.ds_numel = int(param.numel())
        param.ds_persist = False
        param.ds_status = ZeroParamStatus.NOT_AVAILABLE
        param.ds_active_sub_modules = set()
        param.is_external_param = False
        next_id += 1


def _mark_module_ids(model):
    for module_id, module in enumerate(model.modules()):
        module.ds_id = int(module_id)
        module.ds_external_parameters = lambda: []


def _resident_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class _FakeSwapper:
    def __init__(self, available_buffers: int):
        self.available_buffers = int(available_buffers)
        self.swap_in_calls = []
        self.release_calls = []

    def available_swap_in_buffers(self):
        return self.available_buffers

    def remove_partition_and_release_buffers(self, params):
        self.release_calls.append([int(param.ds_id) for param in params])
        for param in params:
            param.ds_tensor.status = PartitionedParamStatus.NOT_AVAILABLE

    def swap_in(self, params, async_op=True):
        del async_op
        self.swap_in_calls.append([int(param.ds_id) for param in params])


def _attach_fake_nvme_state(model, available_buffers: int):
    swapper = _FakeSwapper(available_buffers=available_buffers)

    def _all_gather(self, params):
        swapped = [param for param in params if param.ds_tensor.status == PartitionedParamStatus.NOT_AVAILABLE]
        if swapped:
            assert len(swapped) <= swapper.available_swap_in_buffers()
            swapper.swap_in_calls.append([int(param.ds_id) for param in swapped])
        for param in params:
            param.ds_status = ZeroParamStatus.AVAILABLE
            param.ds_tensor.status = PartitionedParamStatus.AVAILABLE
            param.data = param.data.to(_resident_device())

    for _, param in model.named_parameters():
        param.ds_tensor = types.SimpleNamespace(
            final_location=OffloadDeviceEnum.nvme,
            status=PartitionedParamStatus.NOT_AVAILABLE,
        )
        param.nvme_swapper = swapper
        param.all_gather = types.MethodType(_all_gather, param)

    return swapper


def test_decode_residency_controller_arms_all_layers_at_init():
    torch.manual_seed(0)
    model = _ToyRootModel(num_layers=2)
    _mark_zero_params(model)
    engine = _FakeEngine(model)

    controller = DecodeResidencyController(engine)
    summary = controller.summary()

    assert summary["prefill_kv_keep_attempted_layers"] == 2
    assert summary["prefill_kv_keep_committed_layers"] == 2
    assert summary["prefill_kv_keep_attempted_layer_indices"] == [0, 1]
    assert summary["prefill_kv_keep_committed_layer_indices"] == [0, 1]
    assert summary["prefill_kv_keep_live_bytes"] > 0
    assert summary["decode_keep_fallback_layers"] == 0
    assert summary["decode_keep_transition_ms"] == 0.0
    assert controller.maybe_keep_prefill_kv(0) is True

    layer0 = model.model.layers[0].self_attn
    layer1 = model.model.layers[1].self_attn
    assert layer0.k_proj.weight.ds_persist is True
    assert layer0.v_proj.weight.ds_persist is True
    assert layer1.k_proj.weight.ds_persist is True
    assert layer1.v_proj.weight.ds_persist is True

    assert len(engine.optimizer.persistent_parameters) == 4
    assert len(engine.optimizer.parameter_offload.persistent_parameters) == 4


def test_decode_residency_controller_prepare_decode_layout_once_is_idempotent():
    model = _ToyRootModel(num_layers=1)
    _mark_zero_params(model)
    _attach_fake_nvme_state(model, available_buffers=2)
    engine = _FakeEngine(model)
    controller = DecodeResidencyController(engine)

    assert controller.prepare_decode_layout_once() is True
    assert controller.prepare_decode_layout_once() is False
    assert controller.summary()["decode_keep_transition_ms"] >= 0.0


def test_decode_residency_controller_fallback_batches_by_nvme_buffer_budget():
    model = _ToyRootModel(num_layers=3)
    _mark_zero_params(model)
    swapper = _attach_fake_nvme_state(model, available_buffers=2)
    engine = _FakeEngine(model)
    controller = DecodeResidencyController(engine)

    assert controller.prepare_decode_layout_once() is True
    summary = controller.summary()

    assert summary["prefill_kv_keep_attempted_layers"] == 3
    assert summary["prefill_kv_keep_committed_layers"] == 3
    assert summary["decode_keep_fallback_layers"] == 3
    assert summary["decode_keep_fallback_layer_indices"] == [0, 1, 2]
    assert summary["decode_keep_transition_ms"] >= 0.0
    assert len(swapper.swap_in_calls) == 3
    assert all(len(batch) <= 2 for batch in swapper.swap_in_calls)
    assert len(swapper.release_calls) == 3

    for _, param in model.named_parameters():
        assert param.ds_persist is True
        assert getattr(param, "_hs_resident_kv", False) is True


def test_decode_residency_controller_fallback_skips_prefill_kept_layers():
    model = _ToyRootModel(num_layers=2)
    _mark_zero_params(model)
    swapper = _attach_fake_nvme_state(model, available_buffers=4)
    engine = _FakeEngine(model)
    controller = DecodeResidencyController(engine)

    layer0 = model.model.layers[0].self_attn
    layer0.k_proj.weight.ds_status = ZeroParamStatus.AVAILABLE
    layer0.v_proj.weight.ds_status = ZeroParamStatus.AVAILABLE
    layer0.k_proj.weight.ds_tensor.status = PartitionedParamStatus.AVAILABLE
    layer0.v_proj.weight.ds_tensor.status = PartitionedParamStatus.AVAILABLE
    layer0.k_proj.weight.data = layer0.k_proj.weight.data.to(_resident_device())
    layer0.v_proj.weight.data = layer0.v_proj.weight.data.to(_resident_device())
    controller.maybe_keep_prefill_kv(0)

    assert controller.prepare_decode_layout_once() is True
    summary = controller.summary()

    assert summary["prefill_kv_keep_attempted_layers"] == 2
    assert summary["prefill_kv_keep_committed_layers"] == 2
    assert summary["decode_keep_fallback_layers"] == 1
    assert summary["decode_keep_fallback_layer_indices"] == [1]
    assert len(swapper.swap_in_calls) == 1
    assert len(swapper.swap_in_calls[0]) == 2


def test_decode_residency_controller_keep_releases_prefetched_nvme_buffers():
    model = _ToyRootModel(num_layers=1)
    _mark_zero_params(model)
    swapper = _attach_fake_nvme_state(model, available_buffers=4)
    layer0 = model.model.layers[0].self_attn
    layer0.k_proj.weight.ds_status = ZeroParamStatus.AVAILABLE
    layer0.v_proj.weight.ds_status = ZeroParamStatus.AVAILABLE
    layer0.k_proj.weight.ds_tensor.status = PartitionedParamStatus.AVAILABLE
    layer0.v_proj.weight.ds_tensor.status = PartitionedParamStatus.AVAILABLE
    layer0.k_proj.weight.data = layer0.k_proj.weight.data.to(_resident_device())
    layer0.v_proj.weight.data = layer0.v_proj.weight.data.to(_resident_device())
    engine = _FakeEngine(model)
    controller = DecodeResidencyController(engine)

    assert controller.maybe_keep_prefill_kv(0) is True
    assert swapper.release_calls == [[1, 2]]
    assert layer0.k_proj.weight.ds_tensor.status == PartitionedParamStatus.NOT_AVAILABLE
    assert layer0.v_proj.weight.ds_tensor.status == PartitionedParamStatus.NOT_AVAILABLE


class _FakePrefetchParam:
    def __init__(self, ds_id: int, ds_numel: int, ds_status, partition_status, swapper):
        self.ds_id = int(ds_id)
        self.ds_numel = int(ds_numel)
        self.ds_status = ds_status
        self.nvme_swapper = swapper
        self.ds_tensor = types.SimpleNamespace(status=partition_status)


def test_zero_nvme_prefetch_skips_full_params_that_are_already_available():
    coordinator = PartitionedParameterCoordinator.__new__(PartitionedParameterCoordinator)
    coordinator._PartitionedParameterCoordinator__trace_mode = ZeRoTraceMode.COMPLETE
    coordinator._PartitionedParameterCoordinator__inflight_param_registry = {}

    swapper = _FakeSwapper(available_buffers=4)
    already_live = _FakePrefetchParam(
        ds_id=1,
        ds_numel=16,
        ds_status=ZeroParamStatus.AVAILABLE,
        partition_status=PartitionedParamStatus.NOT_AVAILABLE,
        swapper=swapper,
    )
    needs_prefetch = _FakePrefetchParam(
        ds_id=2,
        ds_numel=16,
        ds_status=ZeroParamStatus.NOT_AVAILABLE,
        partition_status=PartitionedParamStatus.NOT_AVAILABLE,
        swapper=swapper,
    )
    param_in_trace = PartitionedParameterCoordinator._PartitionedParameterCoordinator__ParamInTrace
    coordinator._PartitionedParameterCoordinator__param_queue = deque(
        [
            param_in_trace(param=already_live, step_id_last_used_at=0),
            param_in_trace(param=needs_prefetch, step_id_last_used_at=1),
        ]
    )

    coordinator._PartitionedParameterCoordinator__prefetch_nvme_param_partitions()

    assert swapper.swap_in_calls == [[2]]


class _FakeProfiler:
    def __init__(self):
        self.reset_calls = 0

    def reset_events(self):
        self.reset_calls += 1

    def log_events(self):
        return None


def _make_partial_coordinator():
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
    coordinator._PartitionedParameterCoordinator__prefetch_bucket_sz = 0
    coordinator._PartitionedParameterCoordinator__prefetch_nvme = False
    coordinator._PartitionedParameterCoordinator__allgather_stream = None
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
    return coordinator


def test_hs_export_complete_trace_requires_complete_mode():
    coordinator = _make_partial_coordinator()

    with pytest.raises(RuntimeError, match="requires a COMPLETE trace"):
        coordinator.hs_export_complete_trace()


def test_hs_build_complete_trace_from_module_order_reindexes_step_ids():
    model = _ToyRootModel(num_layers=2)
    _mark_zero_params(model)
    _mark_module_ids(model)
    coordinator = _make_partial_coordinator()

    trace = coordinator.hs_build_complete_trace_from_module_order(
        (
            model.model.layers[1].self_attn.k_proj,
            model.model.layers[1].self_attn.v_proj,
            model.model.layers[0].self_attn.k_proj,
            model.model.layers[0].self_attn.v_proj,
        )
    )

    assert isinstance(trace, HSCompleteTrace)
    assert trace.submodule_order == (
        model.model.layers[1].self_attn.k_proj,
        model.model.layers[1].self_attn.v_proj,
        model.model.layers[0].self_attn.k_proj,
        model.model.layers[0].self_attn.v_proj,
    )
    assert [entry.param.ds_id for entry in trace.param_order] == [3, 4, 1, 2]
    assert [entry.step_id_last_used_at for entry in trace.param_order] == [0, 1, 2, 3]


def test_hs_install_complete_trace_resets_runtime_state():
    model = _ToyRootModel(num_layers=1)
    _mark_zero_params(model)
    _mark_module_ids(model)
    coordinator = _make_partial_coordinator()
    coordinator._PartitionedParameterCoordinator__ongoing_fetch_events = collections.deque([object()])
    coordinator._PartitionedParameterCoordinator__ongoing_fetch_leaf_module_events[7] = threading.Event()
    coordinator._PartitionedParameterCoordinator__leased_param_owner_counts[model.model.layers[0].self_attn.k_proj.weight][
        0
    ] += 1
    coordinator._PartitionedParameterCoordinator__lease_pending_releases["stale"] = True
    coordinator._PartitionedParameterCoordinator__n_available_params = 99
    coordinator._PartitionedParameterCoordinator__step_id = 13

    trace = coordinator.hs_build_complete_trace_from_module_order((model.model.layers[0].self_attn.k_proj,))
    coordinator.hs_install_complete_trace(trace)

    assert coordinator.is_complete_trace() is True
    assert tuple(coordinator._PartitionedParameterCoordinator__submodule_order) == trace.submodule_order
    assert len(coordinator._PartitionedParameterCoordinator__param_queue) == len(trace.param_order)
    assert coordinator._PartitionedParameterCoordinator__step_id == 0
    assert coordinator._PartitionedParameterCoordinator__n_available_params == 0
    assert len(coordinator._PartitionedParameterCoordinator__ongoing_fetch_events) == 0
    assert len(coordinator._PartitionedParameterCoordinator__ongoing_fetch_leaf_module_events) == 0
    assert len(coordinator._PartitionedParameterCoordinator__leased_param_owner_counts) == 0
    assert coordinator._PartitionedParameterCoordinator__lease_pending_releases == {}
    assert coordinator._PartitionedParameterCoordinator__profiler.reset_calls == 1


def test_hs_install_complete_trace_clears_release_plan_cache():
    model = _ToyRootModel(num_layers=1)
    _mark_zero_params(model)
    _mark_module_ids(model)
    coordinator = _make_partial_coordinator()
    submodule = model.model.layers[0].self_attn.k_proj
    trace = coordinator.hs_build_complete_trace_from_module_order((submodule,))

    coordinator._PartitionedParameterCoordinator__trace_mode = ZeRoTraceMode.COMPLETE
    coordinator._PartitionedParameterCoordinator__submodule_order = trace.submodule_order
    coordinator._PartitionedParameterCoordinator__param_order = tuple(
        PartitionedParameterCoordinator._PartitionedParameterCoordinator__ParamInTrace(
            param=entry.param,
            step_id_last_used_at=entry.step_id_last_used_at,
        )
        for entry in trace.param_order
    )
    coordinator._PartitionedParameterCoordinator__params_to_release(submodule, 0)
    assert coordinator._PartitionedParameterCoordinator__params_to_release.cache_info().currsize == 1

    coordinator.hs_install_complete_trace(trace)

    assert coordinator._PartitionedParameterCoordinator__params_to_release.cache_info().currsize == 0
