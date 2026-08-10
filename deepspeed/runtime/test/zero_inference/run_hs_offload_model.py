"""
Run OPT with huggingface or deepspeed.

Reference:
https://github.com/FMInference/FlexGen/blob/main/benchmark/hf_ds/hf_opt.py
"""
import argparse
import atexit
import gc
import json
import os
import re
import shlex
import sys
import threading
import time
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
import deepspeed
from deepspeed.accelerator import get_accelerator
import deepspeed.comm as dist
from accelerate import init_empty_weights
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM, BloomForCausalLM, OPTForCausalLM, LlamaForCausalLM
from transformers.generation.logits_process import LogitsProcessorList
from transformers.deepspeed import HfDeepSpeedConfig
from deepspeed.runtime.test.zero_inference.timer import timers
from deepspeed.runtime.test.zero_inference.prompt_smoke import ForceBatchEosAfterStep, build_smoke_prompts, validate_smoke_prompt_lengths
from deepspeed.runtime.test.zero_inference.utils import GB, add_model_hooks, cache_bytes, get_filename, get_quant_config, hidden_bytes, meta_to_cpu, model_bytes, write_benchmark_log
from deepspeed.runtime.hs_offload import profiler as hs_profiler
from deepspeed.runtime.hs_offload.modeling_utils import get_decoder_stack, get_layer_self_attn, infer_decoder_layer_idx_from_param_name, iter_decoder_layers, resolve_decoder_stack
from deepspeed.runtime.hs_offload.profiler import enabled as hs_profile_enabled
from deepspeed.runtime.hs_offload.profiler import nvtx_range as _hs_nvtx_range
from deepspeed.runtime.hs_offload.zero_trace_adapter import attach_hs_zero_trace_adapter
try:
    from deepspeed.runtime.hs_offload import weight_io_profiler as wio_profiler
except Exception:
    wio_profiler = None

def semantic_nvtx_range(name: str):
    return _hs_nvtx_range(name)

def semantic_nvtx_mark(name: str) -> None:
    if torch.cuda.is_available():
        torch.cuda.nvtx.mark(str(name))

def _wio_enabled() -> bool:
    return wio_profiler is not None and wio_profiler.enabled()

def _wio_case_csv_path(artifact_root: Path=None) -> str:
    if artifact_root is None:
        return None
    return str(Path(artifact_root) / 'weight_io_profile.csv')
_GPU_RESERVE_TENSOR = None

def reserve_gpu_memory(gb: float):
    """Artificially reserve GPU memory to create controlled memory pressure."""
    if gb is None or float(gb) <= 0.0:
        return (None, {'enabled': False, 'requested_gb': float(gb or 0.0)})
    if not torch.cuda.is_available():
        return (None, {'enabled': False, 'requested_gb': float(gb), 'reason': 'cuda_not_available'})
    device = torch.device('cuda', torch.cuda.current_device())
    torch.cuda.synchronize(device)
    free_before, total = torch.cuda.mem_get_info(device)
    reserve_bytes = int(float(gb) * 1024 ** 3)
    safety_bytes = 512 * 1024 ** 2
    if reserve_bytes > max(0, free_before - safety_bytes):
        raise RuntimeError(f'[GPUReserve] requested {reserve_bytes / 1024 ** 3:.2f} GiB, but only {free_before / 1024 ** 3:.2f} GiB free with {safety_bytes / 1024 ** 3:.2f} GiB safety margin.')
    numel = reserve_bytes // torch.tensor([], dtype=torch.float16).element_size()
    reserve = torch.empty(numel, dtype=torch.float16, device=device)
    reserve.zero_()
    torch.cuda.synchronize(device)
    free_after, _ = torch.cuda.mem_get_info(device)
    info = {'enabled': True, 'requested_gb': float(gb), 'requested_bytes': int(reserve_bytes), 'free_before_bytes': int(free_before), 'free_after_bytes': int(free_after), 'total_bytes': int(total), 'reserved_tensor_numel': int(numel), 'dtype': 'float16', 'device': str(device)}
    print(f'[GPUReserve] requested={float(gb):.2f} GiB, free_before={free_before / 1024 ** 3:.2f} GiB, free_after={free_after / 1024 ** 3:.2f} GiB, total={total / 1024 ** 3:.2f} GiB', flush=True)
    return (reserve, info)
_CPU_Q_ASYNC_EXECUTOR = None
_CPU_Q_ASYNC_EXECUTOR_LOCK = threading.Lock()

def _get_cpu_q_async_workers() -> int:
    raw = os.environ.get('HS_CPU_Q_ASYNC_WORKERS', '1').strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 1

def _get_cpu_q_async_executor() -> ThreadPoolExecutor:
    global _CPU_Q_ASYNC_EXECUTOR
    with _CPU_Q_ASYNC_EXECUTOR_LOCK:
        if _CPU_Q_ASYNC_EXECUTOR is None:
            _CPU_Q_ASYNC_EXECUTOR = ThreadPoolExecutor(max_workers=_get_cpu_q_async_workers(), thread_name_prefix='hs-cpu-q')
        return _CPU_Q_ASYNC_EXECUTOR

def _shutdown_cpu_q_async_executor() -> None:
    global _CPU_Q_ASYNC_EXECUTOR
    with _CPU_Q_ASYNC_EXECUTOR_LOCK:
        executor = _CPU_Q_ASYNC_EXECUTOR
        _CPU_Q_ASYNC_EXECUTOR = None
    if executor is not None:
        executor.shutdown(wait=True, cancel_futures=False)
atexit.register(_shutdown_cpu_q_async_executor)

@dataclass
class _CPUQAsyncSlot:
    slot_idx: int
    hidden_cpu: torch.Tensor = None
    output_cpu: torch.Tensor = None
    output_gpu: torch.Tensor = None
    d2h_event: torch.cuda.Event = None
    h2d_event: torch.cuda.Event = None
    release_event: torch.cuda.Event = None
    in_use: bool = False
    pending_release: bool = False

class CPUQAsyncTicket:

    def __init__(self, owner, slot: _CPUQAsyncSlot, batch_size: int, q_len: int, prefix: str, future):
        self.owner = owner
        self.slot = slot
        self.batch_size = int(batch_size)
        self.q_len = int(q_len)
        self.prefix = prefix
        self.future = future
        self.result_tensor = None
        self.completed = False
        self.released = False

    def wait(self) -> torch.Tensor:
        if self.completed:
            return self.result_tensor
        wait_started_at = time.perf_counter()
        with semantic_nvtx_range(f'{self.prefix}_WAIT'):
            self.result_tensor = self.future.result()
        wait_elapsed_s = time.perf_counter() - wait_started_at
        self.completed = True
        self.owner._record_async_wait(wait_elapsed_s)
        hs_profiler.add_counter('cpu_q_async_wait_count', 1.0)
        hs_profiler.add_duration('cpu_q_async_wait', wait_elapsed_s)
        return self.result_tensor

    def release(self, stream: torch.cuda.Stream=None) -> None:
        if self.released:
            return
        if not self.completed:
            self.wait()
        self.owner._release_async_slot(self.slot, stream=stream)
        self.released = True

class CPUQImmediateTicket:

    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor

    def wait(self) -> torch.Tensor:
        return self.tensor

    def release(self, stream: torch.cuda.Stream=None) -> None:
        del stream

def maybe_mkdir(path_str):
    if not path_str:
        return None
    path = Path(path_str).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path

def configure_hs_decode_path(args, model_type=None):
    path = str(args.hs_decode_path).strip().lower()
    if path != 'rebuild':
        raise ValueError('AshCache paper release supports --hs-decode-path rebuild only.')
    args.hs_decode_path = path
    os.environ['HS_DECODE_PATH'] = path
    os.environ['HS_DECODE_PATH_VERBOSE'] = '1' if bool(args.hs_decode_path_verbose) else '0'

def write_json(path_str, payload):
    path = Path(path_str)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding='utf-8')

def write_text(path_str, content):
    path = Path(path_str)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding='utf-8')

def _read_proc_cmdline(proc_path):
    try:
        raw_cmdline = Path(proc_path).read_bytes()
    except OSError:
        return []
    return [part.decode('utf-8', errors='replace') for part in raw_cmdline.split(b'\x00') if part]

def build_invocation_artifact():
    worker_cmdline = _read_proc_cmdline('/proc/self/cmdline')
    if not worker_cmdline:
        worker_cmdline = [sys.executable, *sys.argv]
    parent_cmdline = _read_proc_cmdline(f'/proc/{os.getppid()}/cmdline')
    lines = [f'cd {shlex.quote(os.getcwd())}', shlex.join(worker_cmdline)]
    if parent_cmdline and parent_cmdline != worker_cmdline:
        lines.extend(['', f'# parent_pid={os.getppid()}', shlex.join(parent_cmdline)])
    lines.append('')
    return '\n'.join(lines)

def maybe_float(value):
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

def mean_or_none(values):
    if not values:
        return None
    return float(sum(values) / len(values))

def build_hs_overlap_profile(cpu_q_async: bool, hidden_prefetch_overlap: bool, async_hidden_offload: bool, async_hidden_compression: bool):
    enabled_features = []
    if cpu_q_async:
        enabled_features.append('cpu_q_async')
    if hidden_prefetch_overlap:
        enabled_features.append('hidden_prefetch_overlap')
    if async_hidden_offload:
        enabled_features.append('async_hidden_offload')
    if async_hidden_compression:
        enabled_features.append('async_hidden_compression')
    if not enabled_features:
        variant_id = 'base'
        variant_label = 'Base'
    else:
        variant_id = 'base_' + '_'.join(enabled_features)
        variant_label = 'Base + ' + ' + '.join(enabled_features)
    return {'variant_id': variant_id, 'variant_label': variant_label, 'enabled_features': enabled_features, 'flags': {'cpu_q_async': bool(cpu_q_async), 'hidden_prefetch_overlap': bool(hidden_prefetch_overlap), 'async_hidden_offload': bool(async_hidden_offload), 'async_hidden_compression': bool(async_hidden_compression)}}

def build_generated_text_report(full_texts, generated_texts, effective_prompt_lens):
    lines = []
    for idx, (full_text, generated_text, prompt_len) in enumerate(zip(full_texts, generated_texts, effective_prompt_lens)):
        lines.extend([f'[sample {idx}]', f'effective_prompt_len={int(prompt_len)}', 'full_text:', full_text, 'generated_text:', generated_text, ''])
    return '\n'.join(lines).rstrip() + '\n'

def base_profile_payload():
    payload = {'sections': {}, 'counters': {}, 'values': {}}
    from deepspeed.runtime.hs_offload import profiler as hs_profiler
    if hs_profiler.enabled():
        payload = hs_profiler.get_profiler().summary()
    payload.setdefault('sections', {})
    payload.setdefault('counters', {})
    payload.setdefault('values', {})
    return payload

def get_runtime_profile_summary(runtime):
    if runtime is None:
        return None
    return runtime.profiler_summary()

def get_zero_trace_adapter_profile_summary(ds_engine):
    if ds_engine is None:
        return None
    adapter = getattr(ds_engine, '_hs_zero_trace_adapter', None)
    if adapter is None:
        root_model = getattr(ds_engine, 'module', None)
        adapter = getattr(root_model, '_hs_zero_trace_adapter', None) if root_model is not None else None
    if adapter is None or not hasattr(adapter, 'profile_summary'):
        return None
    return adapter.profile_summary()

def _get_zero_trace_forward_events(profile_summary, key: str, forward_idx: int):
    if not isinstance(profile_summary, dict):
        return []
    payload = profile_summary.get(key, {})
    if not isinstance(payload, dict):
        return []
    events = payload.get(str(forward_idx), payload.get(forward_idx, []))
    return events if isinstance(events, list) else []

def _get_zero_trace_forward_event(profile_summary, key: str, forward_idx: int):
    if not isinstance(profile_summary, dict):
        return {}
    payload = profile_summary.get(key, {})
    if not isinstance(payload, dict):
        return {}
    event = payload.get(str(forward_idx), payload.get(forward_idx, {}))
    return event if isinstance(event, dict) else {}

def print_zero_trace_decode_prefetch_summary(profile_summary):
    if not isinstance(profile_summary, dict):
        return
    print('[HSZeroTraceAdapter] decode prefetch summary', flush=True)
    for forward_idx in (1, 2):
        prefetch_events = _get_zero_trace_forward_events(profile_summary, 'decode_prefetch_events_by_forward', forward_idx)
        relevant_prefetch = _get_zero_trace_forward_event(profile_summary, 'decode_first_relevant_prefetch_by_forward', forward_idx)
        relevant_fetch = _get_zero_trace_forward_event(profile_summary, 'decode_first_relevant_fetch_by_forward', forward_idx)
        if not prefetch_events:
            print(f'[HSZeroTraceAdapter] decode_token_{forward_idx}: no prefetch events captured', flush=True)
            continue
        print(f'[HSZeroTraceAdapter] decode_token_{forward_idx}: captured {len(prefetch_events)} prefetch events', flush=True)
        for event_idx, event in enumerate(prefetch_events):
            param_names = event.get('param_names', [])
            print(f'  prefetch[{event_idx}] step={event.get('step_id')} offset_ms={event.get('offset_ms')} module={event.get('current_submodule_name')} params={param_names}', flush=True)
        if relevant_prefetch.get('seen'):
            print(f'  first_relevant_prefetch step={relevant_prefetch.get('step_id')} offset_ms={relevant_prefetch.get('offset_ms')} params={relevant_prefetch.get('param_names', [])}', flush=True)
        else:
            print('  first_relevant_prefetch: not observed', flush=True)
        if relevant_fetch.get('seen'):
            print(f'  first_relevant_fetch step={relevant_fetch.get('step_id')} offset_ms={relevant_fetch.get('offset_ms')} params={relevant_fetch.get('param_names', [])}', flush=True)
        else:
            print('  first_relevant_fetch: not observed', flush=True)

def _bytes_to_mb(value) -> float:
    return float(value) / (1024.0 * 1024.0)

def print_decode_gpu_layer_stats_summary(stats_summary, print_tokens: int=2):
    if not isinstance(stats_summary, dict):
        return
    tokens = stats_summary.get('tokens', {})
    if not isinstance(tokens, dict) or not tokens:
        print('[HSGPUStats] no decode GPU layer stats captured', flush=True)
        return
    sample_interval_ms = stats_summary.get('sample_interval_ms')
    device_index = stats_summary.get('device_index')
    print(f'[HSGPUStats] decode layer stats sample_interval_ms={sample_interval_ms} device_index={device_index}', flush=True)
    token_indices = sorted((int(token_idx) for token_idx in tokens.keys()))[:max(int(print_tokens), 0)]
    for token_idx in token_indices:
        token_payload = tokens.get(str(token_idx), {})
        if not isinstance(token_payload, dict):
            continue
        decode_past_len = token_payload.get('decode_past_len')
        print(f'[HSGPUStats] decode_token_{token_idx} decode_past_len={decode_past_len}', flush=True)
        layers = token_payload.get('layers', {})
        for layer_idx in sorted((int(layer_idx) for layer_idx in layers.keys())):
            layer_payload = layers.get(str(layer_idx), {})
            if not isinstance(layer_payload, dict):
                continue
            print(f'  L{layer_idx:02d} alloc_avg={_bytes_to_mb(layer_payload.get('alloc_bytes_avg', 0.0)):.2f}MB alloc_max={_bytes_to_mb(layer_payload.get('alloc_bytes_max', 0.0)):.2f}MB reserved_avg={_bytes_to_mb(layer_payload.get('reserved_bytes_avg', 0.0)):.2f}MB reserved_max={_bytes_to_mb(layer_payload.get('reserved_bytes_max', 0.0)):.2f}MB gpu_util_avg={float(layer_payload.get('gpu_util_avg', 0.0)):.2f}% gpu_util_max={float(layer_payload.get('gpu_util_max', 0.0)):.2f}% mem_util_avg={float(layer_payload.get('memory_util_avg', 0.0)):.2f}% mem_util_max={float(layer_payload.get('memory_util_max', 0.0)):.2f}% samples={int(layer_payload.get('sample_count', 0))}', flush=True)

def get_nvme_swapper(model):
    from deepspeed.inference.quantization.utils import get_AsyncPartitionedParameterSwapper
    return get_AsyncPartitionedParameterSwapper(model)

def _append_unique_persistent_parameters(owner, params):
    if owner is None or not hasattr(owner, 'persistent_parameters'):
        return
    current = list(getattr(owner, 'persistent_parameters') or [])
    seen = {id(p) for p in current}
    for p in params:
        if id(p) not in seen:
            current.append(p)
            seen.add(id(p))
    setattr(owner, 'persistent_parameters', current)

def _release_nvme_partitions_for_resident_params(params):
    try:
        from deepspeed.runtime.zero.offload_config import OffloadDeviceEnum
        from deepspeed.runtime.swap_tensor.partitioned_param_swapper import PartitionedParamStatus
    except Exception:
        return
    nvme_params = []
    for p in params:
        ds_tensor = getattr(p, 'ds_tensor', None)
        if getattr(ds_tensor, 'final_location', None) == OffloadDeviceEnum.nvme and getattr(p, 'nvme_swapper', None) is not None and (getattr(ds_tensor, 'status', None) == PartitionedParamStatus.AVAILABLE):
            nvme_params.append(p)
    if nvme_params:
        nvme_params[0].nvme_swapper.remove_partition_and_release_buffers(nvme_params)

def _zero_param_status_matches(status, expected_name: str) -> bool:
    if status is None:
        return False
    name = getattr(status, 'name', None)
    if name is not None:
        return name == expected_name
    return str(status).endswith(expected_name)

def _zero_param_requires_nvme_swap_in(param) -> bool:
    try:
        from deepspeed.runtime.zero.offload_config import OffloadDeviceEnum
        from deepspeed.runtime.swap_tensor.partitioned_param_swapper import PartitionedParamStatus
    except Exception:
        return False
    ds_tensor = getattr(param, 'ds_tensor', None)
    return ds_tensor is not None and getattr(ds_tensor, 'final_location', None) == OffloadDeviceEnum.nvme and (getattr(param, 'nvme_swapper', None) is not None) and (getattr(ds_tensor, 'status', None) == PartitionedParamStatus.NOT_AVAILABLE)

def _is_zero_param_available_on_cuda(param) -> bool:
    data = getattr(param, 'data', None)
    device = getattr(data, 'device', None)
    expected_device_type = 'cuda' if torch.cuda.is_available() else getattr(device, 'type', None)
    return bool(getattr(param, 'ds_persist', False)) and _zero_param_status_matches(getattr(param, 'ds_status', None), 'AVAILABLE') and (getattr(device, 'type', None) == expected_device_type)

def _iter_zero_param_all_gather_batches(params):
    unique_params = []
    seen = set()
    for param in params:
        key = id(param)
        if key in seen:
            continue
        unique_params.append(param)
        seen.add(key)
    ordered_params = sorted(unique_params, key=lambda p: int(getattr(p, 'ds_id', -1)))
    batches = []
    current_batch = []
    current_swapper = None
    current_swap_budget = 0
    current_swap_count = 0
    for param in ordered_params:
        requires_nvme_swap_in = _zero_param_requires_nvme_swap_in(param)
        param_swapper = getattr(param, 'nvme_swapper', None) if requires_nvme_swap_in else None
        param_swap_budget = max(1, int(param_swapper.available_swap_in_buffers())) if requires_nvme_swap_in else 0
        must_flush = False
        if requires_nvme_swap_in:
            if current_swapper is not None and param_swapper is not current_swapper:
                must_flush = True
            elif current_swap_count >= current_swap_budget:
                must_flush = True
        if must_flush and current_batch:
            batches.append(current_batch)
            current_batch = []
            current_swapper = None
            current_swap_budget = 0
            current_swap_count = 0
        current_batch.append(param)
        if requires_nvme_swap_in:
            if current_swapper is None:
                current_swapper = param_swapper
                current_swap_budget = param_swap_budget
            current_swap_count += 1
    if current_batch:
        batches.append(current_batch)
    return batches

def _materialize_zero_params_in_batches(params):
    for batch in _iter_zero_param_all_gather_batches(params):
        if not batch:
            continue
        with torch.no_grad():
            batch[0].all_gather(batch)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        _release_nvme_partitions_for_resident_params(batch)

class DecodeResidencyController:
    """Arms decode-time K/V residency during prefill and tracks adaptation state."""

    def __init__(self, ds_engine, pattern='\\.self_attn\\.(k_proj|v_proj)\\.weight$', debug=False):
        self.ds_engine = ds_engine
        self.pattern = pattern
        self.debug = bool(debug)
        self.prefill_kv_keep_attempted_layer_indices = []
        self.prefill_kv_keep_committed_layer_indices = []
        self.prefill_kv_keep_live_bytes = 0
        self.decode_keep_fallback_layer_indices = []
        self.decode_keep_transition_ms = 0.0
        self._decode_layout_prepared = False
        regex = re.compile(pattern)
        named = list(ds_engine.module.named_parameters())
        selected = [(name, p) for name, p in named if regex.search(name)]
        if not selected:
            sample_names = [name for name, _ in named[:20]]
            raise RuntimeError(f'--resident-kv did not match any parameters with pattern={pattern!r}. First parameter names: {sample_names}')
        non_zero = [name for name, p in selected if not hasattr(p, 'ds_id')]
        if non_zero:
            raise RuntimeError(f'--resident-kv must run after deepspeed.initialize() with ZeRO-3. Matched non-ZeRO params: {non_zero[:8]}')
        self.layer_to_entries = {}
        self.param_names = []
        self.param_numel = 0
        self.approx_live_bytes = 0
        for name, param in selected:
            layer_idx = infer_decoder_layer_idx_from_param_name(name)
            if layer_idx < 0:
                raise RuntimeError(f'[DecodeResidencyController] Could not infer layer index from resident K/V parameter name {name!r}.')
            self.layer_to_entries.setdefault(layer_idx, []).append((name, param))
            self.param_names.append(name)
            numel = int(getattr(param, 'ds_numel', param.numel()))
            self.param_numel += numel
            self.approx_live_bytes += numel * max(int(param.element_size()), 1)
        self.layer_count = len(self.layer_to_entries)
        self.optimizer = getattr(ds_engine, 'optimizer', None)
        self.parameter_offload = getattr(self.optimizer, 'parameter_offload', None)
        for layer_idx in sorted(self.layer_to_entries):
            self._arm_layer_prefill_keep(layer_idx)

    def _layer_params(self, layer_idx: int):
        return [param for _, param in self.layer_to_entries.get(int(layer_idx), [])]

    def _mark_layer_decode_resident(self, layer_idx: int) -> bool:
        entries = self.layer_to_entries.get(int(layer_idx))
        if not entries:
            return False
        params = [param for _, param in entries]
        for name, param in entries:
            param.ds_persist = True
            param._hs_resident_kv = True
            param._hs_resident_kv_name = name
        _append_unique_persistent_parameters(self.optimizer, params)
        _append_unique_persistent_parameters(self.parameter_offload, params)
        _release_nvme_partitions_for_resident_params(params)
        return True

    def _arm_layer_prefill_keep(self, layer_idx: int) -> bool:
        entries = self.layer_to_entries.get(int(layer_idx))
        if not entries:
            return False
        if int(layer_idx) in self.prefill_kv_keep_committed_layer_indices:
            return True
        params = [param for _, param in entries]
        self._mark_layer_decode_resident(int(layer_idx))
        if int(layer_idx) not in self.prefill_kv_keep_attempted_layer_indices:
            self.prefill_kv_keep_attempted_layer_indices.append(int(layer_idx))
        if int(layer_idx) not in self.prefill_kv_keep_committed_layer_indices:
            self.prefill_kv_keep_committed_layer_indices.append(int(layer_idx))
            self.prefill_kv_keep_live_bytes += sum((int(getattr(param, 'ds_numel', param.numel())) * max(int(param.element_size()), 1) for param in params))
        if self.debug:
            print(f'[DecodeResidencyController] layer={int(layer_idx)} armed decode K/V keep for {[name for name, _ in entries]}', flush=True)
        return True

    def _layer_needs_decode_fallback(self, layer_idx: int) -> bool:
        params = self._layer_params(layer_idx)
        if not params:
            return False
        return any((not _is_zero_param_available_on_cuda(param) for param in params))

    def maybe_keep_prefill_kv(self, layer_idx: int) -> bool:
        return self._arm_layer_prefill_keep(int(layer_idx))

    def prepare_decode_layout_once(self):
        if self._decode_layout_prepared:
            return False
        started_at = time.perf_counter()
        self.decode_keep_fallback_layer_indices = []
        fallback_params = []
        for layer_idx in sorted(self.layer_to_entries):
            if not self._layer_needs_decode_fallback(layer_idx):
                continue
            self._mark_layer_decode_resident(layer_idx)
            fallback_params.extend(self._layer_params(layer_idx))
            self.decode_keep_fallback_layer_indices.append(int(layer_idx))
        if fallback_params:
            _materialize_zero_params_in_batches(fallback_params)
        self.decode_keep_transition_ms += float((time.perf_counter() - started_at) * 1000.0)
        self._decode_layout_prepared = True
        return True

    def summary(self):
        return {'enabled': True, 'mode': 'prefill_keep_decode_adaptation', 'pattern': self.pattern, 'layer_count': int(self.layer_count), 'param_count': len(self.param_names), 'param_names': list(self.param_names), 'param_numel': int(self.param_numel), 'approx_live_bytes': int(self.approx_live_bytes), 'prefill_kv_keep_attempted_layers': int(len(self.prefill_kv_keep_attempted_layer_indices)), 'prefill_kv_keep_attempted_layer_indices': list(self.prefill_kv_keep_attempted_layer_indices), 'prefill_kv_keep_committed_layers': int(len(self.prefill_kv_keep_committed_layer_indices)), 'prefill_kv_keep_committed_layer_indices': list(self.prefill_kv_keep_committed_layer_indices), 'prefill_kv_keep_live_bytes': int(self.prefill_kv_keep_live_bytes), 'decode_keep_fallback_layers': int(len(self.decode_keep_fallback_layer_indices)), 'decode_keep_fallback_layer_indices': list(self.decode_keep_fallback_layer_indices), 'decode_keep_transition_ms': float(self.decode_keep_transition_ms)}

def make_zero_kv_resident(ds_engine, pattern='\\.self_attn\\.(k_proj|v_proj)\\.weight$', debug=False):
    """
    Keep decoder K/V projection weights resident under ZeRO-3 inference.
    Default pattern matches:
      model.layers.N.self_attn.k_proj.weight
      model.layers.N.self_attn.v_proj.weight
    and also model.decoder.layers.N.self_attn.{k_proj,v_proj}.weight.
    """
    regex = re.compile(pattern)
    named = list(ds_engine.module.named_parameters())
    selected = [(name, p) for name, p in named if regex.search(name)]
    if not selected:
        sample_names = [name for name, _ in named[:20]]
        raise RuntimeError(f'--resident-kv did not match any parameters with pattern={pattern!r}. First parameter names: {sample_names}')
    non_zero = [name for name, p in selected if not hasattr(p, 'ds_id')]
    if non_zero:
        raise RuntimeError(f'--resident-kv must run after deepspeed.initialize() with ZeRO-3. Matched non-ZeRO params: {non_zero[:8]}')
    params = sorted([p for _, p in selected], key=lambda p: int(getattr(p, 'ds_id', -1)))
    for name, p in selected:
        p.ds_persist = True
        p._hs_resident_kv = True
        p._hs_resident_kv_name = name
    optimizer = getattr(ds_engine, 'optimizer', None)
    parameter_offload = getattr(optimizer, 'parameter_offload', None)
    _append_unique_persistent_parameters(optimizer, params)
    _append_unique_persistent_parameters(parameter_offload, params)
    with torch.no_grad():
        params[0].all_gather(params)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    _release_nvme_partitions_for_resident_params(params)
    total_numel = sum((int(getattr(p, 'ds_numel', p.numel())) for p in params))
    total_live_bytes = sum((int(getattr(p, 'ds_numel', p.numel())) * max(int(p.element_size()), 1) for p in params))
    info = {'enabled': True, 'pattern': pattern, 'param_count': len(selected), 'param_names': [name for name, _ in selected], 'param_numel': total_numel, 'approx_live_bytes': total_live_bytes}
    print(f'[ResidentKV] matched {len(selected)} params, numel={total_numel:,}, approx_live_bytes={total_live_bytes / 1024 ** 2:.2f} MiB', flush=True)
    if debug:
        for name, p in selected:
            print('[ResidentKV]', name, 'ds_id=', getattr(p, 'ds_id', None), 'ds_status=', getattr(p, 'ds_status', None), 'ds_persist=', getattr(p, 'ds_persist', None), 'device=', getattr(getattr(p, 'data', None), 'device', None), 'shape=', tuple(p.shape), 'weight_quantized=', getattr(p, 'weight_quantized', False), flush=True)
    return info

def verify_resident_kv_after_generate(model):
    bad = []
    good = 0
    for name, p in model.named_parameters():
        if getattr(p, '_hs_resident_kv', False):
            ok = getattr(p, 'ds_persist', False) and str(getattr(p, 'ds_status', '')) == 'ZeroParamStatus.AVAILABLE' and (p.data.device.type == 'cuda')
            if ok:
                good += 1
            else:
                bad.append({'name': name, 'ds_status': str(getattr(p, 'ds_status', None)), 'ds_persist': bool(getattr(p, 'ds_persist', False)), 'device': str(p.data.device)})
    try:
        owner, _, _ = resolve_decoder_stack(model)
        controller = getattr(owner, '_hs_decode_residency_controller', None)
    except RuntimeError:
        controller = None
    summary = controller.summary() if controller is not None else {}
    print(f'[ResidentKV:post-generate] good={good}, bad={len(bad)}, prefill_kv_keep_attempted_layers={summary.get('prefill_kv_keep_attempted_layers', 0)}, prefill_kv_keep_committed_layers={summary.get('prefill_kv_keep_committed_layers', 0)}, decode_keep_fallback_layers={summary.get('decode_keep_fallback_layers', 0)}', flush=True)
    return {'good': good, 'bad': len(bad), 'bad_params': bad[:16], **summary}

def patch_zero_parameter_container_for_late_module(module):
    """
    DeepSpeed ZeRO-3 replaces module._parameters with ZeROOrderedDict during
    initialize(). Modules attached after deepspeed.initialize() still have plain
    dict _parameters, which breaks DeepSpeedEngine._forward_prologue.

    CPUQProjection has no nn.Parameter, but its _parameters container still must
    support _in_forward.
    """
    try:
        from deepspeed.runtime.zero.parameter_offload import ZeROOrderedDict
    except Exception as exc:
        raise RuntimeError('Failed to import ZeROOrderedDict for late-added CPUQProjection.') from exc
    for submodule in module.modules():
        if isinstance(getattr(submodule, '_parameters', None), ZeROOrderedDict):
            continue
        old_params = submodule._parameters
        new_params = ZeROOrderedDict(parent_module=submodule)
        for key, param in old_params.items():
            new_params[key] = param
        submodule._original_parameters = old_params
        submodule._parameters = new_params

def _infer_layer_idx_from_q_proj_name(name: str) -> int:
    return infer_decoder_layer_idx_from_param_name(name)

class CPUQProjection(nn.Module):
    """
    q_proj replacement:
      - owns no nn.Parameter, so ZeRO-3 will not fetch W_Q
      - keeps W_Q on CPU
      - moves only current hidden token to CPU and projected Q back to GPU
    """

    def __init__(self, weight_cpu: torch.Tensor, bias_cpu: torch.Tensor=None, compute_dtype: torch.dtype=torch.float32, name: str='', kernel: str='fp32', strict_int4: bool=False, async_enabled: bool=False, async_slots: int=2):
        super().__init__()
        self.name = name
        self.compute_dtype = compute_dtype
        self.kernel = kernel
        self.out_features = int(weight_cpu.shape[0])
        self.in_features = int(weight_cpu.shape[1])
        self.strict_int4 = bool(strict_int4)
        self.q4_forward_vectors = 0
        self.fp32_fallback_vectors = 0
        if kernel == 'q4_0':
            import q4_cpu
            self.q4_cpu = q4_cpu
            weight_fp32 = weight_cpu.detach().to('cpu', dtype=torch.float32).contiguous()
            qret = q4_cpu.quantize_q4_0(weight_fp32)
            if isinstance(qret, (tuple, list)):
                if len(qret) != 2:
                    raise RuntimeError(f'q4_cpu.quantize_q4_0() should return (qweight, qscales), got len={len(qret)}')
                qweight, qscales = qret
                self.register_buffer('q_weight', qweight.contiguous(), persistent=False)
                self.register_buffer('q_scales', qscales.contiguous(), persistent=False)
            else:
                self.register_buffer('q_weight', qret.contiguous(), persistent=False)
                self.q_scales = None
            if strict_int4:
                self.weight_cpu = None
            else:
                self.register_buffer('weight_cpu', weight_fp32, persistent=False)
            del weight_fp32
        elif kernel == 'ggml_q4_0':
            import ggml_q4_cpu
            self.q4_cpu = ggml_q4_cpu
            weight_fp32 = weight_cpu.detach().to('cpu', dtype=torch.float32).contiguous()
            qret = ggml_q4_cpu.quantize_q4_0(weight_fp32)
            if isinstance(qret, (tuple, list)):
                if len(qret) != 2:
                    raise RuntimeError(f'ggml_q4_cpu.quantize_q4_0() should return (qweight, qscales), got len={len(qret)}')
                qweight, qscales = qret
                self.register_buffer('q_weight', qweight.contiguous(), persistent=False)
                self.register_buffer('q_scales', qscales.contiguous(), persistent=False)
            else:
                self.register_buffer('q_weight', qret.contiguous(), persistent=False)
                self.q_scales = None
            if strict_int4:
                self.weight_cpu = None
            else:
                self.register_buffer('weight_cpu', weight_fp32, persistent=False)
            del weight_fp32
        else:
            self.q4_cpu = None
            self.q_scales = None
            self.q_weight = None
            self.register_buffer('weight_cpu', weight_cpu.detach().to('cpu', dtype=compute_dtype).contiguous(), persistent=False)
        if bias_cpu is not None:
            bias_dtype = torch.float32 if kernel in ('q4_0', 'ggml_q4_0') else compute_dtype
            self.register_buffer('bias_cpu', bias_cpu.detach().to('cpu', dtype=bias_dtype).contiguous(), persistent=False)
        else:
            self.bias_cpu = None
        self._hs_cpu_q_projection = True
        self.forward_calls = 0
        self.forward_tokens = 0
        self.q4_forward_calls = 0
        self.fp32_fallback_calls = 0
        self.layer_idx = _infer_layer_idx_from_q_proj_name(name)
        self.async_enabled = bool(async_enabled)
        self.async_slots = max(1, int(async_slots))
        self.async_submit_calls = 0
        self.async_submit_tokens = 0
        self.async_wait_calls = 0
        self.async_release_calls = 0
        self.async_complete_calls = 0
        self.async_sync_path_calls = 0
        self.async_slot_wait_calls = 0
        self.async_wait_total_s = 0.0
        self.async_linear_total_s = 0.0
        self.async_total_total_s = 0.0
        self.async_slot_wait_total_s = 0.0
        self.async_inflight_peak = 0
        self._async_inflight = 0
        self._async_state_lock = threading.Lock()
        self._async_copy_stream = None
        self._async_copy_stream_device = None
        self._async_slots_state = [_CPUQAsyncSlot(slot_idx=i) for i in range(self.async_slots)]
        self._async_d2h_event_pairs = []
        self._async_h2d_event_pairs = []

    @staticmethod
    def _timing_pair():
        if not hs_profile_enabled():
            return None
        return (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))

    @staticmethod
    def _record_start(pair, stream):
        if pair is not None:
            pair[0].record(stream)

    @staticmethod
    def _record_end(pair, stream, sink):
        if pair is not None:
            pair[1].record(stream)
            sink.append(pair)

    @staticmethod
    def _event_pairs_time_seconds(event_pairs) -> float:
        total_ms = 0.0
        for start_event, end_event in event_pairs:
            end_event.synchronize()
            total_ms += float(start_event.elapsed_time(end_event))
        return total_ms / 1000.0

    def _prefix(self) -> str:
        if self.layer_idx >= 0:
            return f'Q_PROJ_CPU_L{self.layer_idx}'
        return 'Q_PROJ_CPU'

    def _target_dtype(self) -> torch.dtype:
        if self.kernel in ('q4_0', 'ggml_q4_0'):
            return torch.float32
        return self.compute_dtype

    def _record_forward_invocation(self, hidden_states: torch.Tensor) -> None:
        self.forward_calls += 1
        self.forward_tokens += int(hidden_states.shape[0] * hidden_states.shape[1])

    def _record_async_wait(self, wait_elapsed_s: float) -> None:
        with self._async_state_lock:
            self.async_wait_calls += 1
            self.async_wait_total_s += float(wait_elapsed_s)

    def _record_async_slot_wait(self, slot_wait_s: float) -> None:
        with self._async_state_lock:
            self.async_slot_wait_calls += 1
            self.async_slot_wait_total_s += float(slot_wait_s)

    def _record_async_worker_complete(self, total_s: float, linear_s: float) -> None:
        with self._async_state_lock:
            self.async_complete_calls += 1
            self.async_total_total_s += float(total_s)
            self.async_linear_total_s += float(linear_s)

    def _ensure_async_copy_stream(self, device: torch.device) -> torch.cuda.Stream:
        device_key = (device.type, device.index if device.index is not None else 0)
        if self._async_copy_stream is None or self._async_copy_stream_device != device_key:
            with torch.cuda.device(device):
                self._async_copy_stream = torch.cuda.Stream(device=device)
            self._async_copy_stream_device = device_key
        return self._async_copy_stream

    def _can_submit_async(self, hidden_states: torch.Tensor) -> bool:
        return self.async_enabled and torch.cuda.is_available() and hidden_states.is_cuda and (hidden_states.dim() == 3) and (int(hidden_states.shape[1]) == 1)

    def _ensure_async_slot_buffers(self, slot: _CPUQAsyncSlot, batch_size: int, q_len: int, target_dtype: torch.dtype, out_device: torch.device, out_dtype: torch.dtype) -> None:
        hidden_shape = (int(batch_size), int(q_len), self.in_features)
        output_shape = (int(batch_size), int(q_len), self.out_features)
        if slot.hidden_cpu is None or tuple(slot.hidden_cpu.shape) != hidden_shape or slot.hidden_cpu.dtype != target_dtype or (not slot.hidden_cpu.is_pinned()):
            slot.hidden_cpu = torch.empty(hidden_shape, dtype=target_dtype, device='cpu', pin_memory=True)
        if slot.output_cpu is None or tuple(slot.output_cpu.shape) != output_shape or slot.output_cpu.dtype != target_dtype or (not slot.output_cpu.is_pinned()):
            slot.output_cpu = torch.empty(output_shape, dtype=target_dtype, device='cpu', pin_memory=True)
        if slot.output_gpu is None or tuple(slot.output_gpu.shape) != output_shape or slot.output_gpu.dtype != out_dtype or (slot.output_gpu.device != out_device):
            slot.output_gpu = torch.empty(output_shape, dtype=out_dtype, device=out_device)
        if slot.d2h_event is None:
            slot.d2h_event = torch.cuda.Event()
        if slot.h2d_event is None:
            slot.h2d_event = torch.cuda.Event()

    def _try_acquire_async_slot_locked(self):
        for slot in self._async_slots_state:
            if slot.in_use:
                continue
            if slot.release_event is not None:
                if slot.release_event.query():
                    slot.release_event = None
                    slot.pending_release = False
                else:
                    continue
            slot.in_use = True
            slot.pending_release = False
            self._async_inflight += 1
            self.async_inflight_peak = max(self.async_inflight_peak, self._async_inflight)
            return slot
        return None

    def _acquire_async_slot(self, prefix: str):
        with self._async_state_lock:
            slot = self._try_acquire_async_slot_locked()
            blocking_event = None
            blocking_slot = None
            if slot is None and self._async_slots_state:
                blocking_slot = self._async_slots_state[0]
                blocking_event = blocking_slot.release_event
                if blocking_event is None:
                    raise RuntimeError('[CPUQProjection] All async slots are still live and no release event was recorded. This indicates a missing ticket release on the decode critical path.')
        if slot is not None:
            return slot
        wait_started_at = time.perf_counter()
        with semantic_nvtx_range(f'{prefix}_SLOT_WAIT'):
            blocking_event.synchronize()
        wait_elapsed_s = time.perf_counter() - wait_started_at
        self._record_async_slot_wait(wait_elapsed_s)
        hs_profiler.add_counter('cpu_q_async_slot_wait_count', 1.0)
        hs_profiler.add_duration('cpu_q_async_slot_wait', wait_elapsed_s)
        with self._async_state_lock:
            if blocking_slot is None:
                raise RuntimeError('[CPUQProjection] Async slot wait completed without a target slot.')
            blocking_slot.release_event = None
            blocking_slot.pending_release = False
            blocking_slot.in_use = True
            self._async_inflight += 1
            self.async_inflight_peak = max(self.async_inflight_peak, self._async_inflight)
            return blocking_slot

    def _release_async_slot(self, slot: _CPUQAsyncSlot, stream: torch.cuda.Stream=None) -> None:
        if slot.output_gpu is not None and slot.output_gpu.is_cuda:
            if stream is None:
                stream = torch.cuda.current_stream(device=slot.output_gpu.device)
            release_event = torch.cuda.Event()
            release_event.record(stream)
        else:
            release_event = None
        with self._async_state_lock:
            slot.release_event = release_event
            slot.pending_release = release_event is not None
            slot.in_use = False
            self._async_inflight = max(0, self._async_inflight - 1)
            self.async_release_calls += 1
        hs_profiler.add_counter('cpu_q_async_release_count', 1.0)

    def _project_hidden_cpu(self, hidden_cpu: torch.Tensor) -> torch.Tensor:
        if self.kernel == 'q4_0' and hidden_cpu.dim() == 3 and (hidden_cpu.shape[1] == 1):
            batch_size = int(hidden_cpu.shape[0])
            x = hidden_cpu[:, 0, :].contiguous()
            self.q4_forward_calls += 1
            self.q4_forward_vectors += batch_size
            q_cpu = self.q4_cpu.q4_0_gemv_batched(self.q_weight, self.q_scales, x)
            q_cpu = q_cpu.view(batch_size, 1, self.out_features)
            if self.bias_cpu is not None:
                q_cpu = q_cpu + self.bias_cpu.view(1, 1, -1)
            return q_cpu
        if self.kernel == 'ggml_q4_0' and hidden_cpu.dim() == 3 and (hidden_cpu.shape[1] == 1):
            batch_size = int(hidden_cpu.shape[0])
            x = hidden_cpu[:, 0, :].contiguous()
            self.q4_forward_calls += 1
            self.q4_forward_vectors += batch_size
            q_cpu = self.q4_cpu.q4_0_gemv_batched(self.q_weight, x)
            q_cpu = q_cpu.view(batch_size, 1, self.out_features)
            if self.bias_cpu is not None:
                q_cpu = q_cpu + self.bias_cpu.view(1, 1, -1)
            return q_cpu
        self.fp32_fallback_calls += 1
        self.fp32_fallback_vectors += int(hidden_cpu.shape[0] * hidden_cpu.shape[1])
        if self.kernel in ('q4_0', 'ggml_q4_0') and self.strict_int4:
            raise RuntimeError(f'[CPUQProjection] INT4-only mode hit unsupported fallback path: kernel={self.kernel}, hidden_cpu.shape={tuple(hidden_cpu.shape)}. Current INT4 GEMV supports batched decode only: batch>=1, q_len=1. Run the decode CPU-Q path with q_len=1, or implement q_len>1 INT4 GEMM.')
        return F.linear(hidden_cpu, self.weight_cpu, self.bias_cpu)

    def _forward_sync_impl(self, hidden_states: torch.Tensor) -> torch.Tensor:
        out_device = hidden_states.device
        out_dtype = hidden_states.dtype
        prefix = self._prefix()
        target_dtype = self._target_dtype()
        with semantic_nvtx_range(f'{prefix}_D2H'):
            hidden_cpu = hidden_states.detach().to('cpu', dtype=target_dtype).contiguous()
        with semantic_nvtx_range(f'{prefix}_LINEAR'):
            q_cpu = self._project_hidden_cpu(hidden_cpu)
        with semantic_nvtx_range(f'{prefix}_H2D'):
            return q_cpu.to(device=out_device, dtype=out_dtype)

    def _run_async_projection(self, slot: _CPUQAsyncSlot, batch_size: int, q_len: int, prefix: str) -> torch.Tensor:
        worker_started_at = time.perf_counter()
        slot.d2h_event.synchronize()
        linear_started_at = time.perf_counter()
        with semantic_nvtx_range(f'{prefix}_LINEAR'):
            q_cpu = self._project_hidden_cpu(slot.hidden_cpu[:batch_size, :q_len, :])
        linear_elapsed_s = time.perf_counter() - linear_started_at
        slot.output_cpu[:batch_size, :q_len, :].copy_(q_cpu, non_blocking=False)
        copy_stream = self._ensure_async_copy_stream(slot.output_gpu.device)
        h2d_events = self._timing_pair()
        with torch.cuda.device(slot.output_gpu.device), torch.cuda.stream(copy_stream), semantic_nvtx_range(f'{prefix}_H2D'):
            self._record_start(h2d_events, copy_stream)
            slot.output_gpu[:batch_size, :q_len, :].copy_(slot.output_cpu[:batch_size, :q_len, :], non_blocking=True)
            slot.h2d_event.record(copy_stream)
            self._record_end(h2d_events, copy_stream, self._async_h2d_event_pairs)
        slot.h2d_event.synchronize()
        total_elapsed_s = time.perf_counter() - worker_started_at
        self._record_async_worker_complete(total_elapsed_s, linear_elapsed_s)
        hs_profiler.add_counter('cpu_q_async_complete_count', 1.0)
        hs_profiler.add_duration('cpu_q_async_linear', linear_elapsed_s)
        hs_profiler.add_duration('cpu_q_async_total', total_elapsed_s)
        return slot.output_gpu[:batch_size, :q_len, :]

    def submit_async(self, hidden_states: torch.Tensor):
        self._record_forward_invocation(hidden_states)
        if not self._can_submit_async(hidden_states):
            with self._async_state_lock:
                self.async_sync_path_calls += 1
            hs_profiler.add_counter('cpu_q_async_sync_path_count', 1.0)
            return CPUQImmediateTicket(self._forward_sync_impl(hidden_states))
        batch_size = int(hidden_states.shape[0])
        q_len = int(hidden_states.shape[1])
        prefix = self._prefix()
        target_dtype = self._target_dtype()
        out_device = hidden_states.device
        out_dtype = hidden_states.dtype
        slot = self._acquire_async_slot(prefix)
        self._ensure_async_slot_buffers(slot=slot, batch_size=batch_size, q_len=q_len, target_dtype=target_dtype, out_device=out_device, out_dtype=out_dtype)
        copy_stream = self._ensure_async_copy_stream(out_device)
        d2h_events = self._timing_pair()
        current_stream = torch.cuda.current_stream(device=out_device)
        copy_stream.wait_stream(current_stream)
        with torch.cuda.device(out_device), torch.cuda.stream(copy_stream), semantic_nvtx_range(f'{prefix}_D2H'):
            self._record_start(d2h_events, copy_stream)
            slot.hidden_cpu[:batch_size, :q_len, :].copy_(hidden_states.detach().to(dtype=target_dtype), non_blocking=True)
            slot.d2h_event.record(copy_stream)
            self._record_end(d2h_events, copy_stream, self._async_d2h_event_pairs)
        future = _get_cpu_q_async_executor().submit(self._run_async_projection, slot, batch_size, q_len, prefix)
        with self._async_state_lock:
            self.async_submit_calls += 1
            self.async_submit_tokens += int(batch_size * q_len)
        hs_profiler.add_counter('cpu_q_async_submit_count', 1.0)
        return CPUQAsyncTicket(owner=self, slot=slot, batch_size=batch_size, q_len=q_len, prefix=prefix, future=future)

    def async_profile_summary(self) -> dict:
        return {'async_enabled': bool(self.async_enabled), 'async_slots': float(self.async_slots), 'async_submit_calls': float(self.async_submit_calls), 'async_submit_tokens': float(self.async_submit_tokens), 'async_wait_calls': float(self.async_wait_calls), 'async_release_calls': float(self.async_release_calls), 'async_complete_calls': float(self.async_complete_calls), 'async_sync_path_calls': float(self.async_sync_path_calls), 'async_slot_wait_calls': float(self.async_slot_wait_calls), 'async_wait_total_s': float(self.async_wait_total_s), 'async_linear_total_s': float(self.async_linear_total_s), 'async_total_total_s': float(self.async_total_total_s), 'async_slot_wait_total_s': float(self.async_slot_wait_total_s), 'async_inflight_peak': float(self.async_inflight_peak), 'async_d2h_time_s': self._event_pairs_time_seconds(self._async_d2h_event_pairs), 'async_h2d_time_s': self._event_pairs_time_seconds(self._async_h2d_event_pairs)}

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        self._record_forward_invocation(hidden_states)
        return self._forward_sync_impl(hidden_states)

def _get_submodule_by_path(root, module_path: str):
    cur = root
    for part in module_path.split('.'):
        if part.isdigit():
            cur = cur[int(part)]
        else:
            cur = getattr(cur, part)
    return cur

def _materialize_zero_weight_to_cpu(attn_module, param, dtype=torch.float16):
    """
    param must be AVAILABLE/full when this is called.
    Reuse attention module quantized-weight materializer when present.
    """
    if hasattr(attn_module, '_hs_materialize_projection_weight'):
        live_weight = attn_module._hs_materialize_projection_weight(param)
    else:
        live_weight = param.data
    return live_weight.detach().to('cpu', dtype=dtype).contiguous()

@dataclass
class _CPUQBlueprint:
    name: str
    module_path: str
    weight_cpu: torch.Tensor
    bias_cpu: torch.Tensor | None = None

class CPUQBuilder:
    """Builds decode CPU q_proj sidecars from pre-DeepSpeed HF q_proj weights."""

    def __init__(self, model, pattern='\\.self_attn\\.q_proj\\.weight$', compute_dtype=torch.float32, store_dtype=torch.float16, debug=False, cpu_q_kernel='fp32', cpu_q_strict_int4=False, cpu_q_async=False, cpu_q_async_slots=2):
        self.pattern = pattern
        self.compute_dtype = compute_dtype
        self.store_dtype = store_dtype
        self.debug = bool(debug)
        self.cpu_q_kernel = cpu_q_kernel
        self.cpu_q_strict_int4 = bool(cpu_q_strict_int4)
        self.cpu_q_async = bool(cpu_q_async)
        self.cpu_q_async_slots = int(cpu_q_async_slots)
        self.blueprints = []
        self.param_names = []
        self.param_numel = 0
        self.wq_cpu_bytes = 0
        build_started_at = time.perf_counter()
        regex = re.compile(pattern)
        named = list(model.named_parameters())
        selected = [(name, p) for name, p in named if regex.search(name)]
        if not selected:
            sample_names = [name for name, _ in named[:20]]
            raise RuntimeError(f'--cpu-q did not match any parameters with pattern={pattern!r}. First parameter names: {sample_names}')
        with torch.no_grad():
            for name, _ in selected:
                module_path = name.rsplit('.', 2)[0]
                attn_module = _get_submodule_by_path(model, module_path)
                q_proj = getattr(attn_module, 'q_proj', None)
                if q_proj is None or not hasattr(q_proj, 'weight'):
                    raise RuntimeError(f'[CPUQBuilder] Expected {module_path}.q_proj to have a weight before DeepSpeed initialize().')
                params_to_gather = [q_proj.weight]
                if getattr(q_proj, 'bias', None) is not None:
                    params_to_gather.append(q_proj.bias)
                gather_ctx = nullcontext()
                if any((hasattr(param, 'ds_id') for param in params_to_gather)):
                    gather_ctx = deepspeed.zero.GatheredParameters(params_to_gather, modifier_rank=None)
                with gather_ctx:
                    weight_cpu = _materialize_zero_weight_to_cpu(attn_module, q_proj.weight, dtype=store_dtype)
                    bias_cpu = None
                    if getattr(q_proj, 'bias', None) is not None:
                        bias_cpu = q_proj.bias.detach().to('cpu', dtype=store_dtype).contiguous()
                self.blueprints.append(_CPUQBlueprint(name=name, module_path=module_path, weight_cpu=weight_cpu, bias_cpu=bias_cpu))
                self.param_names.append(name)
                self.param_numel += int(weight_cpu.numel())
                self.wq_cpu_bytes += int(weight_cpu.numel() * weight_cpu.element_size())
                if bias_cpu is not None:
                    self.wq_cpu_bytes += int(bias_cpu.numel() * bias_cpu.element_size())
        self.wq_cpu_build_ms = float((time.perf_counter() - build_started_at) * 1000.0)

    def finalize_and_attach_cpu_q(self, model):
        total_q4_weight_bytes = 0
        total_q4_scale_bytes = 0
        total_fp32_ref_bytes = 0
        attached = []
        with torch.no_grad():
            for blueprint in self.blueprints:
                attn_module = _get_submodule_by_path(model, blueprint.module_path)
                cpu_q_proj = CPUQProjection(weight_cpu=blueprint.weight_cpu, bias_cpu=blueprint.bias_cpu, compute_dtype=self.compute_dtype, name=blueprint.name, kernel=self.cpu_q_kernel, strict_int4=self.cpu_q_strict_int4, async_enabled=self.cpu_q_async, async_slots=self.cpu_q_async_slots)
                patch_zero_parameter_container_for_late_module(cpu_q_proj)
                if hasattr(cpu_q_proj, 'q_weight') and cpu_q_proj.q_weight is not None:
                    total_q4_weight_bytes += int(cpu_q_proj.q_weight.numel() * cpu_q_proj.q_weight.element_size())
                if hasattr(cpu_q_proj, 'q_scales') and cpu_q_proj.q_scales is not None:
                    total_q4_scale_bytes += int(cpu_q_proj.q_scales.numel() * cpu_q_proj.q_scales.element_size())
                if hasattr(cpu_q_proj, 'weight_cpu') and cpu_q_proj.weight_cpu is not None:
                    total_fp32_ref_bytes += int(cpu_q_proj.weight_cpu.numel() * cpu_q_proj.weight_cpu.element_size())
                setattr(attn_module, 'q_proj_cpu', cpu_q_proj)
                attn_module._hs_cpu_q_projection = True
                attn_module._hs_cpu_q_projection_name = blueprint.name
                attached.append(blueprint.name)
        info = {'enabled': True, 'pattern': self.pattern, 'param_count': len(attached), 'param_names': attached, 'param_numel': self.param_numel, 'wq_cpu_bytes': self.wq_cpu_bytes, 'wq_cpu_build_ms': self.wq_cpu_build_ms, 'cpu_weight_bytes': self.wq_cpu_bytes, 'compute_dtype': str(self.compute_dtype), 'store_dtype': str(self.store_dtype), 'kernel': self.cpu_q_kernel, 'q4_weight_bytes': total_q4_weight_bytes, 'q4_scale_bytes': total_q4_scale_bytes, 'fp32_ref_bytes': total_fp32_ref_bytes, 'async_enabled': bool(self.cpu_q_async), 'async_slots': int(self.cpu_q_async_slots)}
        print(f'[CPUQ] attached {len(attached)} q_proj modules, kernel={self.cpu_q_kernel}, async={self.cpu_q_async}, numel={self.param_numel:,}, wq_cpu_bytes={self.wq_cpu_bytes / 1024 ** 2:.2f} MiB, wq_cpu_build_ms={self.wq_cpu_build_ms:.3f}, compute_dtype={self.compute_dtype}', flush=True)
        if self.debug:
            for name in attached:
                print(f'[CPUQBuilder] {name}', flush=True)
        return info

def _attach_decode_residency_controller(model, controller):
    owner, _, _ = resolve_decoder_stack(model)
    owner._hs_decode_residency_controller = controller
    for _, layer in iter_decoder_layers(model):
        attn = get_layer_self_attn(layer)
        attn._hs_decode_residency_controller = controller

def _attach_hs_zero_trace_adapter(ds_engine, enabled: bool, debug: bool=False):
    return attach_hs_zero_trace_adapter(ds_engine, enabled=enabled, debug=debug)

def verify_cpu_q_after_generate(model):
    good = 0
    bad = []
    total_forward_calls = 0
    total_forward_tokens = 0
    total_q4_forward_calls = 0
    total_fp32_fallback_calls = 0
    total_q4_forward_vectors = 0
    total_fp32_fallback_vectors = 0
    total_fp32_ref_bytes = 0
    total_q4_weight_bytes = 0
    total_q4_scale_bytes = 0
    total_async_submit_calls = 0
    total_async_submit_tokens = 0
    total_async_wait_calls = 0
    total_async_release_calls = 0
    total_async_complete_calls = 0
    total_async_sync_path_calls = 0
    total_async_slot_wait_calls = 0
    total_async_wait_s = 0.0
    total_async_linear_s = 0.0
    total_async_total_s = 0.0
    total_async_slot_wait_s = 0.0
    total_async_d2h_s = 0.0
    total_async_h2d_s = 0.0
    total_async_inflight_peak = 0
    layers_with_fp32_ref = []
    layers_with_int4_weight = []
    layers_missing_int4_weight = []
    layers_strict_int4 = []
    layers_non_strict_int4 = []
    layers_async_enabled = []
    q_weight_devices = set()
    q_scale_devices = set()
    fp32_ref_devices = set()
    kernel_counts = {}
    for layer_idx, layer in iter_decoder_layers(model):
        attn = get_layer_self_attn(layer)
        q_proj_cpu = getattr(attn, 'q_proj_cpu', None)
        q_proj = getattr(attn, 'q_proj', None)
        if q_proj_cpu is not None:
            total_forward_calls += int(getattr(q_proj_cpu, 'forward_calls', 0))
            total_forward_tokens += int(getattr(q_proj_cpu, 'forward_tokens', 0))
            total_q4_forward_calls += int(getattr(q_proj_cpu, 'q4_forward_calls', 0))
            total_fp32_fallback_calls += int(getattr(q_proj_cpu, 'fp32_fallback_calls', 0))
            total_q4_forward_vectors += int(getattr(q_proj_cpu, 'q4_forward_vectors', 0))
            total_fp32_fallback_vectors += int(getattr(q_proj_cpu, 'fp32_fallback_vectors', 0))
        kernel = getattr(q_proj_cpu, 'kernel', None)
        strict_int4 = bool(getattr(q_proj_cpu, 'strict_int4', False))
        is_int4_kernel = kernel in ('q4_0', 'ggml_q4_0')
        if kernel is not None:
            kernel_counts[kernel] = kernel_counts.get(kernel, 0) + 1
        q_weight = getattr(q_proj_cpu, 'q_weight', None)
        q_scales = getattr(q_proj_cpu, 'q_scales', None)
        fp32_ref = getattr(q_proj_cpu, 'weight_cpu', None)
        async_profile = q_proj_cpu.async_profile_summary() if q_proj_cpu is not None and hasattr(q_proj_cpu, 'async_profile_summary') else {}
        has_int4_weight = torch.is_tensor(q_weight) and q_weight.device.type == 'cpu'
        has_q_scales = torch.is_tensor(q_scales) and q_scales.device.type == 'cpu'
        has_fp32_ref = torch.is_tensor(fp32_ref)
        if has_int4_weight:
            layers_with_int4_weight.append(layer_idx)
            q_weight_devices.add(str(q_weight.device))
            total_q4_weight_bytes += int(q_weight.numel() * q_weight.element_size())
        elif is_int4_kernel:
            layers_missing_int4_weight.append(layer_idx)
        if has_q_scales:
            q_scale_devices.add(str(q_scales.device))
            total_q4_scale_bytes += int(q_scales.numel() * q_scales.element_size())
        if has_fp32_ref:
            layers_with_fp32_ref.append(layer_idx)
            fp32_ref_devices.add(str(fp32_ref.device))
            total_fp32_ref_bytes += int(fp32_ref.numel() * fp32_ref.element_size())
        if is_int4_kernel and strict_int4:
            layers_strict_int4.append(layer_idx)
        elif is_int4_kernel:
            layers_non_strict_int4.append(layer_idx)
        if bool(async_profile.get('async_enabled', False)):
            layers_async_enabled.append(layer_idx)
        total_async_submit_calls += int(async_profile.get('async_submit_calls', 0))
        total_async_submit_tokens += int(async_profile.get('async_submit_tokens', 0))
        total_async_wait_calls += int(async_profile.get('async_wait_calls', 0))
        total_async_release_calls += int(async_profile.get('async_release_calls', 0))
        total_async_complete_calls += int(async_profile.get('async_complete_calls', 0))
        total_async_sync_path_calls += int(async_profile.get('async_sync_path_calls', 0))
        total_async_slot_wait_calls += int(async_profile.get('async_slot_wait_calls', 0))
        total_async_wait_s += float(async_profile.get('async_wait_total_s', 0.0))
        total_async_linear_s += float(async_profile.get('async_linear_total_s', 0.0))
        total_async_total_s += float(async_profile.get('async_total_total_s', 0.0))
        total_async_slot_wait_s += float(async_profile.get('async_slot_wait_total_s', 0.0))
        total_async_d2h_s += float(async_profile.get('async_d2h_time_s', 0.0))
        total_async_h2d_s += float(async_profile.get('async_h2d_time_s', 0.0))
        total_async_inflight_peak = max(total_async_inflight_peak, int(async_profile.get('async_inflight_peak', 0)))
        q_proj_cpu_param_count = len(list(q_proj_cpu.parameters(recurse=True))) if q_proj_cpu is not None else None
        base_ok = q_proj_cpu is not None and getattr(q_proj_cpu, '_hs_cpu_q_projection', False) and (q_proj_cpu_param_count == 0) and (q_proj is not None) and hasattr(q_proj, 'weight')
        if is_int4_kernel:
            if strict_int4:
                ok = base_ok and has_int4_weight and (not has_fp32_ref)
            else:
                ok = base_ok and has_int4_weight
        else:
            ok = base_ok and has_fp32_ref
        if ok:
            good += 1
        else:
            bad.append({'layer': layer_idx, 'kernel': kernel, 'strict_int4': strict_int4, 'q_proj_type': type(q_proj).__name__ if q_proj is not None else None, 'q_proj_cpu_type': type(q_proj_cpu).__name__ if q_proj_cpu is not None else None, 'q_proj_cpu_param_count': q_proj_cpu_param_count, 'q_proj_has_weight': hasattr(q_proj, 'weight') if q_proj is not None else False, 'has_int4_weight': has_int4_weight, 'has_q_scales': has_q_scales, 'has_fp32_ref': has_fp32_ref, 'q_weight_device': str(getattr(q_weight, 'device', None)), 'q_scales_device': str(getattr(q_scales, 'device', None)), 'fp32_ref_device': str(getattr(fp32_ref, 'device', None)), 'q_weight_shape': tuple(q_weight.shape) if torch.is_tensor(q_weight) else None, 'q_scales_shape': tuple(q_scales.shape) if torch.is_tensor(q_scales) else None, 'fp32_ref_shape': tuple(fp32_ref.shape) if torch.is_tensor(fp32_ref) else None, 'forward_calls': int(getattr(q_proj_cpu, 'forward_calls', 0)) if q_proj_cpu is not None else 0, 'forward_tokens': int(getattr(q_proj_cpu, 'forward_tokens', 0)) if q_proj_cpu is not None else 0, 'q4_forward_calls': int(getattr(q_proj_cpu, 'q4_forward_calls', 0)) if q_proj_cpu is not None else 0, 'q4_forward_vectors': int(getattr(q_proj_cpu, 'q4_forward_vectors', 0)) if q_proj_cpu is not None else 0, 'fp32_fallback_calls': int(getattr(q_proj_cpu, 'fp32_fallback_calls', 0)) if q_proj_cpu is not None else 0, 'fp32_fallback_vectors': int(getattr(q_proj_cpu, 'fp32_fallback_vectors', 0)) if q_proj_cpu is not None else 0})
    strict_int4_ok = len(layers_strict_int4) > 0 and total_q4_weight_bytes > 0 and (total_fp32_ref_bytes == 0) and (total_q4_forward_calls > 0) and (total_q4_forward_vectors > 0) and (total_fp32_fallback_calls == 0) and (total_fp32_fallback_vectors == 0) and (len(bad) == 0)
    print(f'[CPUQ:post-generate] good={good}, bad={len(bad)}, total_forward_calls={total_forward_calls}, total_forward_tokens={total_forward_tokens}, total_q4_forward_calls={total_q4_forward_calls}, total_q4_forward_vectors={total_q4_forward_vectors}, total_fp32_fallback_calls={total_fp32_fallback_calls}, total_fp32_fallback_vectors={total_fp32_fallback_vectors}, total_fp32_ref_bytes={total_fp32_ref_bytes}, total_q4_weight_bytes={total_q4_weight_bytes}, total_q4_scale_bytes={total_q4_scale_bytes}, total_async_submit_calls={total_async_submit_calls}, total_async_wait_calls={total_async_wait_calls}, total_async_release_calls={total_async_release_calls}, total_async_sync_path_calls={total_async_sync_path_calls}, total_async_slot_wait_calls={total_async_slot_wait_calls}, strict_int4_ok={strict_int4_ok}', flush=True)
    if layers_with_fp32_ref:
        print(f'[CPUQ:fp32-ref-leftover] layers={layers_with_fp32_ref[:16]} count={len(layers_with_fp32_ref)}', flush=True)
    if layers_missing_int4_weight:
        print(f'[CPUQ:missing-int4-weight] layers={layers_missing_int4_weight[:16]} count={len(layers_missing_int4_weight)}', flush=True)
    return {'good': good, 'bad': len(bad), 'bad_modules': bad[:16], 'total_forward_calls': total_forward_calls, 'total_forward_tokens': total_forward_tokens, 'total_q4_forward_calls': total_q4_forward_calls, 'total_q4_forward_vectors': total_q4_forward_vectors, 'total_fp32_fallback_calls': total_fp32_fallback_calls, 'total_fp32_fallback_vectors': total_fp32_fallback_vectors, 'total_fp32_ref_bytes': total_fp32_ref_bytes, 'total_q4_weight_bytes': total_q4_weight_bytes, 'total_q4_scale_bytes': total_q4_scale_bytes, 'layers_with_fp32_ref': layers_with_fp32_ref, 'layers_with_int4_weight': layers_with_int4_weight, 'layers_missing_int4_weight': layers_missing_int4_weight, 'layers_strict_int4': layers_strict_int4, 'layers_non_strict_int4': layers_non_strict_int4, 'layers_async_enabled': layers_async_enabled, 'q_weight_devices': sorted(q_weight_devices), 'q_scale_devices': sorted(q_scale_devices), 'fp32_ref_devices': sorted(fp32_ref_devices), 'kernel_counts': kernel_counts, 'total_async_submit_calls': total_async_submit_calls, 'total_async_submit_tokens': total_async_submit_tokens, 'total_async_wait_calls': total_async_wait_calls, 'total_async_release_calls': total_async_release_calls, 'total_async_complete_calls': total_async_complete_calls, 'total_async_sync_path_calls': total_async_sync_path_calls, 'total_async_slot_wait_calls': total_async_slot_wait_calls, 'total_async_wait_s': total_async_wait_s, 'total_async_linear_s': total_async_linear_s, 'total_async_total_s': total_async_total_s, 'total_async_slot_wait_s': total_async_slot_wait_s, 'total_async_d2h_s': total_async_d2h_s, 'total_async_h2d_s': total_async_h2d_s, 'total_async_inflight_peak': total_async_inflight_peak, 'strict_int4_ok': strict_int4_ok}

def get_tokenizer(model_name, config):
    if config.model_type == 'opt':
        tokenizer = AutoTokenizer.from_pretrained(model_name.replace('175b', '66b'), padding_side='left')
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        tokenizer.padding_side = 'left'
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer

def get_model_config(model_name):
    if '175b' in model_name:
        config = AutoConfig.from_pretrained('facebook/opt-66b')
        config.hidden_size = 12288
        config.word_embed_proj_dim = 12288
        config.ffn_dim = 12288 * 4
        config.num_attention_heads = 96
        config.num_hidden_layers = 96
    else:
        config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    if 'bloom' in model_name:
        config.model_type = 'bloom'
    return config

def get_ds_model(model_name, cpu_offload, disk_offload, offload_dir, dummy_weights, bits, group_size, batch_size, pin_memory, use_gds, zero_weight_budget_gb=0.0, zero_prefetch_fraction=0.5, zero_runtime_margin_gb=2.0, resident_kv=False, resident_kv_pattern='\\.self_attn\\.(k_proj|v_proj)\\.weight$', resident_kv_debug=False, cpu_q=False, cpu_q_pattern='\\.self_attn\\.q_proj\\.weight$', cpu_q_debug=False, cpu_q_compute_dtype='fp32', cpu_q_kernel='fp32', cpu_q_strict_int4=False, cpu_q_async=False, cpu_q_async_slots=2):
    config = get_model_config(model_name)
    hidden_size = config.hidden_size
    deepspeed.init_distributed('nccl')

    def _gb_to_bytes(x):
        return int(float(x) * 1024 ** 3)
    param_accounting_bytes = 2
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        free_bytes, total_bytes = torch.cuda.mem_get_info()
    else:
        free_bytes, total_bytes = (0, 0)
    if float(zero_weight_budget_gb) > 0.0:
        requested_budget_bytes = _gb_to_bytes(zero_weight_budget_gb)
    else:
        requested_budget_bytes = 0
    if requested_budget_bytes > 0:
        safety_bytes = _gb_to_bytes(zero_runtime_margin_gb)
        if free_bytes > 0:
            max_safe_budget_bytes = max(0, free_bytes - safety_bytes)
            effective_budget_bytes = min(requested_budget_bytes, max_safe_budget_bytes)
        else:
            effective_budget_bytes = requested_budget_bytes
        zero_max_live_parameters = max(1, int(effective_budget_bytes // param_accounting_bytes))
        zero_prefetch_bucket_size = max(1, int(zero_max_live_parameters * float(zero_prefetch_fraction)))
        zero_budget_info = {'enabled': True, 'requested_budget_gb': float(zero_weight_budget_gb), 'effective_budget_gb': float(effective_budget_bytes / 1024 ** 3), 'runtime_margin_gb': float(zero_runtime_margin_gb), 'prefetch_fraction': float(zero_prefetch_fraction), 'stage3_max_live_parameters': int(zero_max_live_parameters), 'stage3_prefetch_bucket_size': int(zero_prefetch_bucket_size), 'cuda_free_before_ds_bytes': int(free_bytes), 'cuda_total_bytes': int(total_bytes), 'param_accounting_bytes': int(param_accounting_bytes)}
    else:
        zero_max_live_parameters = int(2 * hidden_size * hidden_size)
        zero_prefetch_bucket_size = int(2 * hidden_size * hidden_size)
        zero_budget_info = {'enabled': False, 'requested_budget_gb': 0.0, 'stage3_max_live_parameters': int(zero_max_live_parameters), 'stage3_prefetch_bucket_size': int(zero_prefetch_bucket_size)}
    print(f'[ZeROWeightBudget] enabled={zero_budget_info['enabled']} requested={float(zero_weight_budget_gb):.2f} GiB max_live={zero_max_live_parameters} prefetch_bucket={zero_prefetch_bucket_size}', flush=True)
    if getattr(config, 'torch_dtype', None) is None:
        dtype = torch.float16
    else:
        dtype = config.torch_dtype
    ds_config = {'fp16': {'enabled': dtype == torch.float16}, 'bf16': {'enabled': dtype == torch.bfloat16}, 'zero_optimization': {'stage': 3, 'stage3_prefetch_bucket_size': int(zero_prefetch_bucket_size), 'stage3_param_persistence_threshold': hidden_size, 'stage3_max_live_parameters': int(zero_max_live_parameters), 'log_trace_cache_warnings': bool(cpu_q_debug)}, 'steps_per_print': 2000, 'train_batch_size': batch_size, 'wall_clock_breakdown': False}
    if bits not in (4, 8, 16):
        raise ValueError(f'Unsupported quant_bits={bits}; expected one of 4, 8, or 16.')
    if bits != 16:
        quant_config = get_quant_config(config, bits=bits, group_size=group_size)
        ds_config.update(quant_config)
    if cpu_offload:
        ds_config['zero_optimization']['offload_param'] = dict(device='cpu', pin_memory=pin_memory)
    if disk_offload:
        if config.model_type == 'bloom':
            buffer_count = 3 if use_gds else 5
            buffer_size = 8 * GB if use_gds else 9 * GB
        elif config.model_type == 'mixtral':
            buffer_count = 10
            buffer_size = 1 * GB
        else:
            buffer_count = 5
            buffer_size = 2 * GB
        ds_config['zero_optimization']['offload_param'] = dict(device='nvme', pin_memory=pin_memory, nvme_path=offload_dir, buffer_count=buffer_count, buffer_size=buffer_size)
        ds_config['aio'] = {'block_size': 1048576 * 16, 'queue_depth': 64, 'thread_count': 8, 'use_gds': use_gds, 'single_submit': False, 'overlap_events': True}
    dschf = HfDeepSpeedConfig(ds_config)
    get_accelerator().empty_cache()
    gc.collect()
    if config.model_type in ['bloom', 'bloom-7b1']:
        model = BloomForCausalLM.from_pretrained(dummy_weights or model_name, torch_dtype=dtype)
    elif config.model_type == 'opt':
        model = OPTForCausalLM.from_pretrained(dummy_weights or model_name, torch_dtype=dtype)
    elif config.model_type == 'llama':
        model = LlamaForCausalLM.from_pretrained(dummy_weights or model_name, torch_dtype=dtype)
    elif config.model_type == 'mixtral':
        model = AutoModelForCausalLM.from_pretrained(dummy_weights or model_name, torch_dtype=dtype)
    else:
        raise ValueError(f'Unexpected model type: {config.model_type}')
    model = model.eval()
    cpu_q_builder = None
    if cpu_q:
        dtype_map = {'fp32': torch.float32, 'fp16': torch.float16, 'bf16': torch.bfloat16}
        q_cpu_dtype = dtype_map[cpu_q_compute_dtype]
        cpu_q_builder = CPUQBuilder(model, pattern=cpu_q_pattern, compute_dtype=q_cpu_dtype, store_dtype=q_cpu_dtype, debug=cpu_q_debug, cpu_q_kernel=cpu_q_kernel, cpu_q_strict_int4=cpu_q_strict_int4, cpu_q_async=cpu_q_async, cpu_q_async_slots=cpu_q_async_slots)
    ds_engine = deepspeed.initialize(model=model, config_params=ds_config)[0]
    ds_engine.module.eval()
    model = ds_engine.module
    ds_engine._zero_weight_budget_info = zero_budget_info
    if _wio_enabled():
        wio_profiler.register_named_parameters(ds_engine.module.named_parameters())
    resident_kv_info = {'enabled': False}
    if resident_kv:
        decode_residency_controller = DecodeResidencyController(ds_engine, pattern=resident_kv_pattern, debug=resident_kv_debug)
        _attach_decode_residency_controller(ds_engine.module, decode_residency_controller)
        ds_engine._decode_residency_controller = decode_residency_controller
        resident_kv_info = decode_residency_controller.summary()
        print(f'[ResidentKV] controller armed for {resident_kv_info['layer_count']} layers, param_count={resident_kv_info['param_count']}, approx_live_bytes={resident_kv_info['approx_live_bytes'] / 1024 ** 2:.2f} MiB', flush=True)
    cpu_q_info = {'enabled': False}
    if cpu_q_builder is not None:
        cpu_q_info = cpu_q_builder.finalize_and_attach_cpu_q(ds_engine.module)
        zero_trace_adapter = _attach_hs_zero_trace_adapter(ds_engine, enabled=True, debug=cpu_q_debug)
        cpu_q_info['zero_trace_adapter_attached'] = bool(zero_trace_adapter is not None)
    ds_engine._resident_kv_info = resident_kv_info
    ds_engine._cpu_q_info = cpu_q_info
    print(f'model.config = {model.config}')
    return (ds_engine, model)

def run_generation(model_name, batch_size, prompt_len, gen_len, cpu_offload, disk_offload, offload_dir, num_nodes, num_gpus_per_node, dummy, output_file, verbose, kv_offload, quant_bits, quant_group_size, pin_kv_cache, async_kv_offload, kv_offload_attn_device, pin_memory, use_gds, loops, zero_weight_budget_gb=0.0, zero_prefetch_fraction=0.5, zero_runtime_margin_gb=2.0, hs_offload=False, hs_max_gen_len=None, hs_codec_name='fp16', hs_qbi_exact_layers=None, hs_qbi_rel_l2_threshold=None, hs_qbi_stride=4, hs_qbi_quant_group_size=64, hs_qbclerp_stride=3, hs_qbclerp_prefix_layers=4, hs_qbclerp_quant_group_size=32, hs_qbclerp_block_tokens=64, hs_hidden_prefetch_overlap=True, hs_async_hidden_offload=True, hs_async_hidden_compression=False, hs_store_device='cpu', hs_decode_path='rebuild', hs_decode_path_verbose=False, prompt_mode='default', local_rank=None, artifacts_dir=None, task_name='run_model', method_name=None, codec_name=None, git_commit=None, case_key=None, decode_gpu_stats=False, decode_gpu_stats_sample_ms=2.0, decode_gpu_stats_print_tokens=2, profile_last_decode_steps=0, resident_kv=False, resident_kv_pattern='\\.self_attn\\.(k_proj|v_proj)\\.weight$', resident_kv_debug=False, cpu_q=False, cpu_q_pattern='\\.self_attn\\.q_proj\\.weight$', cpu_q_debug=False, cpu_q_compute_dtype='fp32', cpu_q_kernel='fp32', cpu_q_strict_int4=False, cpu_q_async=False, cpu_q_async_slots=2, gpu_reserve_gb=0.0):
    config = get_model_config(model_name)
    tokenizer = get_tokenizer(model_name, config)
    artifact_root = maybe_mkdir(artifacts_dir)
    if dummy:
        filename = os.path.join(offload_dir, f'{model_name.replace('/', '-')}-hf-weights/')
        if not os.path.exists(filename):
            print('create dummy weights')
            with init_empty_weights():
                if config.model_type == 'opt':
                    model = OPTForCausalLM(config)
                elif config.model_type in ['bloom', 'bloom-7b1']:
                    model = BloomForCausalLM(config)
                elif config.model_type == 'llama':
                    model = LlamaForCausalLM(config)
                elif config.model_type == 'mixtral':
                    model = AutoModelForCausalLM(config)
                else:
                    raise ValueError(f'Unexpected model type: {config.model_type}')
            model.save_pretrained(filename, state_dict=meta_to_cpu(model.state_dict(), torch.float16))
        dummy_weights = filename
    else:
        dummy_weights = None
    print('load model', flush=True)
    with torch.no_grad():
        ds_engine, model = get_ds_model(model_name, cpu_offload, disk_offload, offload_dir, dummy_weights, quant_bits, quant_group_size, batch_size, bool(pin_memory), bool(use_gds), zero_weight_budget_gb, zero_prefetch_fraction, zero_runtime_margin_gb, bool(resident_kv), resident_kv_pattern, bool(resident_kv_debug), bool(cpu_q), cpu_q_pattern, bool(cpu_q_debug), cpu_q_compute_dtype, cpu_q_kernel=cpu_q_kernel, cpu_q_strict_int4=cpu_q_strict_int4, cpu_q_async=cpu_q_async, cpu_q_async_slots=cpu_q_async_slots)
    nvme_swapper = get_nvme_swapper(model)
    resident_kv_info = getattr(ds_engine, '_resident_kv_info', {'enabled': False})
    cpu_q_info = getattr(ds_engine, '_cpu_q_info', {'enabled': False})
    hs_overlap_profile = build_hs_overlap_profile(cpu_q_async=bool(cpu_q_async), hidden_prefetch_overlap=bool(hs_hidden_prefetch_overlap), async_hidden_offload=bool(hs_async_hidden_offload), async_hidden_compression=bool(hs_async_hidden_compression))
    effective_hs_max_gen_len = hs_max_gen_len
    if hs_offload and effective_hs_max_gen_len is None:
        effective_hs_max_gen_len = int(prompt_len + gen_len)
    if hs_offload:
        from deepspeed.runtime.hs_offload.config import HSOffloadConfig
        hs_codec_name = str(hs_codec_name).strip().lower()
        if hs_codec_name not in {'fp16', 'qbi', 'qbi_adaptive', 'qbclerp'}:
            raise ValueError(
                '--hs-codec-name must be one of: fp16, qbi, qbi_adaptive, qbclerp.'
            )
        hs_config = HSOffloadConfig(
            enabled=True,
            max_gen_len=int(effective_hs_max_gen_len),
            device=hs_store_device,
            codec_name=hs_codec_name,
            qbi_stride=int(hs_qbi_stride),
            hs_qbi_stride=int(hs_qbi_stride),
            qbi_quant_group_size=int(hs_qbi_quant_group_size),
            qbi_exact_layers=hs_qbi_exact_layers,
            qbi_rel_l2_threshold=hs_qbi_rel_l2_threshold,
            hs_qbclerp_stride=int(hs_qbclerp_stride),
            hs_qbclerp_prefix_layers=int(hs_qbclerp_prefix_layers),
            hs_qbclerp_quant_group_size=int(hs_qbclerp_quant_group_size),
            hs_qbclerp_block_tokens=int(hs_qbclerp_block_tokens),
            async_store=bool(hs_async_hidden_offload),
            async_compression=bool(hs_async_hidden_compression),
            decode_hidden_prefetch_overlap=bool(hs_hidden_prefetch_overlap),
            decode_path=str(hs_decode_path),
        )
        ds_engine.set_hidden_state_offload(enabled=True, config=hs_config)
        runtime = ds_engine.hs_runtime
    else:
        runtime = getattr(ds_engine, 'hs_runtime', None)
    local_batch_size = batch_size // dist.get_world_size()
    prompts, force_after_steps = build_smoke_prompts(prompt_mode, local_batch_size)

    def _batch_encode(prompts):
        if prompt_mode == 'default':
            input_tokens = tokenizer.batch_encode_plus(prompts, return_tensors='pt', padding='max_length', max_length=prompt_len, truncation=True)
        else:
            input_tokens = tokenizer.batch_encode_plus(prompts, return_tensors='pt', padding=True, max_length=prompt_len, truncation=True)
        for t in input_tokens:
            if torch.is_tensor(input_tokens[t]):
                input_tokens[t] = input_tokens[t].to(torch.cuda.current_device())
        return input_tokens
    input_tokens = _batch_encode(prompts)
    effective_prompt_lens = input_tokens.attention_mask.sum(dim=-1).to(dtype=torch.long)
    validate_smoke_prompt_lengths(prompt_mode, effective_prompt_lens)
    padded_prompt_len = int(input_tokens.input_ids.shape[1])
    if kv_offload:
        model.set_kv_cache_offload(True, gen_len, pin_kv_cache, async_kv_offload, attn_device=kv_offload_attn_device)
    global _GPU_RESERVE_TENSOR
    _GPU_RESERVE_TENSOR, gpu_reserve_info = reserve_gpu_memory(float(gpu_reserve_gb))
    add_model_hooks(model)

    def set_model_stage(model, stage):
        model.stage = stage
    rank = dist.get_rank() if dist.is_initialized() else 0
    is_rank0 = rank == 0
    if _wio_enabled():
        layout_id = case_key or method_name or ('hs' if hs_offload else 'kv')
        if artifact_root is not None:
            wio_profiler.set_context(case_dir=str(artifact_root))
        wio_profiler.set_context(rank=int(rank), case_id=case_key or task_name, model=model_name, layout_id=layout_id, batch_size=int(batch_size), prompt_len=int(prompt_len), gen_len=int(gen_len))
    profile_last_decode_steps = int(profile_last_decode_steps)
    if profile_last_decode_steps < 0:
        raise ValueError(f'profile_last_decode_steps must be non-negative, got {profile_last_decode_steps}')
    if profile_last_decode_steps > gen_len:
        raise ValueError(f'profile_last_decode_steps={profile_last_decode_steps} exceeds gen_len={gen_len}')
    model._profile_last_decode_steps = profile_last_decode_steps
    decode_gpu_stats_recorder = None
    if hs_offload and bool(decode_gpu_stats) and (runtime is not None):
        from deepspeed.runtime.hs_offload.gpu_layer_stats import DecodeGPULayerStatsRecorder
        decode_gpu_stats_recorder = DecodeGPULayerStatsRecorder(sample_interval_ms=float(decode_gpu_stats_sample_ms))
        runtime.set_gpu_stats_observer(decode_gpu_stats_recorder)

    def build_generate_kwargs():
        generate_kwargs = dict(max_new_tokens=gen_len, do_sample=False, num_beams=1, use_cache=True)
        if prompt_mode == 'early_eos':
            generate_kwargs['logits_processor'] = LogitsProcessorList([ForceBatchEosAfterStep(tokenizer.eos_token_id, force_after_steps)])
        return generate_kwargs

    def run_generate_once(return_dict_in_generate=False, output_scores=False):
        set_model_stage(model, 'prefill')
        with torch.no_grad():
            return model.generate(**input_tokens, **build_generate_kwargs(), return_dict_in_generate=return_dict_in_generate, output_scores=output_scores)
    calibration_info = {'enabled': False}

    def _restore_env_value(name: str, value):
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value

    def _slice_batch_encoding(batch, sample_len: int):
        sliced = {}
        for key, value in batch.items():
            if torch.is_tensor(value) and value.dim() >= 2:
                sliced[key] = value[:, :sample_len].contiguous()
            else:
                sliced[key] = value
        return sliced

    def run_qbclerp_sample_calibration():
        nonlocal calibration_info
        sample_tokens = int(os.environ.get('HS_QBCLERP_CALIBRATION_SAMPLE_TOKENS', '0') or '0')
        if sample_tokens <= 0:
            return
        if not hs_offload or str(hs_codec_name).lower() != 'qbclerp' or runtime is None:
            raise ValueError('HS_QBCLERP_CALIBRATION_SAMPLE_TOKENS requires hs_offload with hs_codec_name=qbclerp.')
        sample_len = min(int(sample_tokens), int(padded_prompt_len))
        if sample_len <= 0:
            raise ValueError(f'HS_QBCLERP_CALIBRATION_SAMPLE_TOKENS={sample_tokens} produced empty sample for padded_prompt_len={padded_prompt_len}.')
        env_names = ('HS_QBCLERP_CUSTOM_ANCHORS', 'HS_QBCLERP_RUNTIME_REL_L2', 'HS_QBCLERP_RUNTIME_CURVATURE', 'HS_QBCLERP_RUNTIME_SAMPLE_TOKENS')
        saved_env = {name: os.environ.get(name) for name in env_names}
        calibration_input_tokens = _slice_batch_encoding(input_tokens, sample_len)
        start_time = time.perf_counter()
        try:
            os.environ.pop('HS_QBCLERP_CUSTOM_ANCHORS', None)
            os.environ['HS_QBCLERP_RUNTIME_REL_L2'] = '1'
            os.environ['HS_QBCLERP_RUNTIME_CURVATURE'] = '1'
            os.environ['HS_QBCLERP_RUNTIME_SAMPLE_TOKENS'] = str(sample_len)
            set_model_stage(model, 'prefill')
            with torch.no_grad():
                _ = model(**calibration_input_tokens, use_cache=True, return_dict=True)
            if torch.cuda.is_available():
                get_accelerator().synchronize()
            cache = getattr(runtime.store, 'qbclerp_cache', None)
            if cache is None:
                raise RuntimeError('[QBCLERPCalibration] Calibration did not create a QBCLERP cache.')
            anchors = [int(x) for x in getattr(cache, 'anchor_layer_ids', [])]
            if not anchors:
                raise RuntimeError('[QBCLERPCalibration] Calibration produced an empty anchor schedule.')
            anchor_text = ','.join((str(x) for x in anchors))
            try:
                from deepspeed.runtime.hs_offload.qbclerp import qbclerp_segment_specs
                segment_specs = qbclerp_segment_specs(getattr(cache, 'segments', []))
            except Exception:
                segment_specs = None
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            calibration_info = {'enabled': True, 'requested_sample_tokens': int(sample_tokens), 'effective_sample_tokens': int(sample_len), 'runtime_n': float(os.environ.get('HS_QBCLERP_RUNTIME_N', '5')), 'runtime_budget_pct': float(os.environ.get('HS_QBCLERP_RUNTIME_BUDGET_PCT', '70')), 'runtime_outlier_pct': float(os.environ.get('HS_QBCLERP_RUNTIME_OUTLIER_PCT', '99')), 'runtime_force_prefix': int(os.environ.get('HS_QBCLERP_RUNTIME_FORCE_PREFIX', '0')), 'anchor_count': int(len(anchors)), 'anchor_layer_ids': anchor_text, 'segment_specs': segment_specs, 'applied_custom_anchors': True, 'runtime_rel_l2_disabled_for_benchmark': True, 'elapsed_ms': float(elapsed_ms)}
            if is_rank0:
                print(f'[QBCLERPCalibration] sample_tokens={sample_len}, anchors={anchor_text}, elapsed_ms={elapsed_ms:.3f}', flush=True)
            runtime.reset()
            if torch.cuda.is_available():
                get_accelerator().empty_cache()
                get_accelerator().synchronize()
            for name, value in saved_env.items():
                _restore_env_value(name, value)
            os.environ['HS_QBCLERP_RUNTIME_REL_L2'] = '0'
            os.environ['HS_QBCLERP_RUNTIME_CURVATURE'] = '0'
            os.environ['HS_QBCLERP_CUSTOM_ANCHORS'] = anchor_text
        except Exception:
            try:
                runtime.reset()
            finally:
                for name, value in saved_env.items():
                    _restore_env_value(name, value)
            raise
    run_qbclerp_sample_calibration()
    print(f'benchmark, prompt_len = {padded_prompt_len}, execute_gen_len = {gen_len}, input_ids.shape = {input_tokens.input_ids.shape}', flush=True)
    prefill_timings = []
    per_loop_token_latency_ms = []
    timer = timers('generate-forward')
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(torch.cuda.current_device())
    for loop_idx in range(loops):
        timer.start(sync_func=get_accelerator().synchronize)
        output_ids = run_generate_once()
        prefill_timings.append(model.__duration__)
        per_loop_token_latency_ms.append(list(getattr(model, '_last_token_latency_ms', [])))
        timer.stop(sync_func=get_accelerator().synchronize)
    costs = timers('generate-forward').costs
    decode_residency_controller = getattr(ds_engine, '_decode_residency_controller', None)
    if decode_residency_controller is not None:
        resident_kv_info = decode_residency_controller.summary()
    resident_kv_post_generate = None
    if resident_kv:
        resident_kv_post_generate = verify_resident_kv_after_generate(model)
    cpu_q_post_generate = None
    if cpu_q:
        cpu_q_post_generate = verify_cpu_q_after_generate(model)
    zero_trace_adapter_profile = get_zero_trace_adapter_profile_summary(ds_engine)
    decode_gpu_layer_stats = decode_gpu_stats_recorder.summary() if decode_gpu_stats_recorder is not None else None
    if not is_rank0:
        if runtime is not None and decode_gpu_stats_recorder is not None:
            runtime.clear_gpu_stats_observer()
            decode_gpu_stats_recorder.close()
        if _wio_enabled():
            wio_profiler.flush_csv(path=_wio_case_csv_path(artifact_root))
        return

    def remove_model_hooks(module):
        if hasattr(module, '__start_time_hook_handle__'):
            module.__start_time_hook_handle__.remove()
            del module.__start_time_hook_handle__
        if hasattr(module, '__end_time_hook_handle__'):
            module.__end_time_hook_handle__.remove()
            del module.__end_time_hook_handle__
        if hasattr(module, 'stage'):
            del module.stage
        if hasattr(module, '__duration__'):
            del module.__duration__
    print(f'Summary:')
    print(f'costs = {costs}, prefill_timings = {prefill_timings}')
    if zero_trace_adapter_profile is not None:
        print_zero_trace_decode_prefetch_summary(zero_trace_adapter_profile)
    if decode_gpu_layer_stats is not None:
        print_decode_gpu_layer_stats_summary(decode_gpu_layer_stats, print_tokens=int(decode_gpu_stats_print_tokens))
    total_latency = costs[-1]
    prefill_latency = prefill_timings[-1]
    remove_model_hooks(model)
    token_latency_ms = per_loop_token_latency_ms[-1] if per_loop_token_latency_ms else []
    ttft_ms = maybe_float(token_latency_ms[0]) if token_latency_ms else None
    tpot_ms = mean_or_none(token_latency_ms[1:]) if len(token_latency_ms) > 1 else None
    actual_generated_len = max(int(output_ids.shape[1]) - padded_prompt_len, 0)
    prefill_throughput = batch_size * padded_prompt_len / prefill_latency
    decode_latency = total_latency - prefill_latency
    decode_generated_tokens = max(actual_generated_len - 1, 0)
    decode_throughput = batch_size * decode_generated_tokens / max(decode_latency, 1e-10)
    num_generated_tokens = batch_size * actual_generated_len
    total_throughput = num_generated_tokens / total_latency
    gpu_peak_mem = get_accelerator().max_memory_allocated(torch.device('cuda'))
    gpu_peak_reserved = torch.cuda.max_memory_reserved() if torch.cuda.is_available() else 0
    gpu_current_allocated = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
    gpu_current_reserved = torch.cuda.memory_reserved() if torch.cuda.is_available() else 0
    if torch.cuda.is_available():
        gpu_free_end, gpu_total_end = torch.cuda.mem_get_info()
    else:
        gpu_free_end, gpu_total_end = (0, 0)
    out_str = ''
    effective_prompt_lens_list = [int(x) for x in effective_prompt_lens.detach().cpu().tolist()]
    prompt_token_ids = input_tokens.input_ids.detach().cpu().tolist()
    sequence_token_ids = output_ids.detach().cpu().tolist()
    generated_token_ids = output_ids[:, padded_prompt_len:].detach().cpu().tolist()
    full_texts = tokenizer.batch_decode(output_ids, skip_special_tokens=True)
    generated_texts = tokenizer.batch_decode(output_ids[:, padded_prompt_len:], skip_special_tokens=True)
    if os.environ.get('HS_DEBUG_PRINT_TOKEN_IDS', '0') == '1':
        print(f'[DebugTokenIDs] generated_token_ids={generated_token_ids}', flush=True)
        print(f'[DebugTokenIDs] generated_texts={generated_texts!r}', flush=True)
    if verbose >= 2:
        show_str = 'Outputs:\n' + 70 * '-' + '\n'
        for i in [0, (len(full_texts) - 1) // 2, len(full_texts) - 1]:
            show_str += f'{i}: {full_texts[i]}\n'
            show_str += 70 * '-' + '\n'
        print(show_str)
        input_lens = [len(x) for x in input_tokens.input_ids]
        output_lens = [len(x) for x in output_ids]
        assert all((x == padded_prompt_len for x in input_lens))
        assert all((padded_prompt_len <= x <= padded_prompt_len + gen_len for x in output_lens))
    if output_file == 'auto':
        filename = get_filename(model_name, batch_size, padded_prompt_len, actual_generated_len, cpu_offload, disk_offload, num_nodes, num_gpus_per_node, kv_offload, quant_bits != 16) + '.log'
    else:
        filename = output_file
    if hs_offload:
        cache_size = 0
        hidden_size = 0
        staging = ds_engine.hs_runtime.staging
        if hasattr(staging, 'slots'):
            for slot in staging.slots:
                hidden_size += slot.buffer.numel() * slot.buffer.element_size()
    else:
        cache_size = cache_bytes(config, batch_size, padded_prompt_len + actual_generated_len)
        hidden_size = hidden_bytes(config, batch_size, padded_prompt_len + actual_generated_len)
    log_str = write_benchmark_log(filename, model_bytes(config), cache_size, hidden_size, gpu_peak_mem, prefill_latency, prefill_throughput, decode_latency, decode_throughput, total_latency, total_throughput)
    if verbose >= 1:
        print(log_str)
    if hs_offload and hasattr(ds_engine, 'hs_runtime') and (ds_engine.hs_runtime is not None):
        cpu_encoded_bytes = 0
        gpu_active_bytes = 0
        cpu_store = ds_engine.hs_runtime.store
        staging = ds_engine.hs_runtime.staging
        num_layers = config.num_hidden_layers
        for layer_idx, chunks in cpu_store.store.items():
            for chunk in chunks:
                cpu_encoded_bytes += chunk.actual_bytes
        for layer_idx, active_block_gpu in cpu_store.active_blocks_gpu.items():
            if active_block_gpu is not None:
                gpu_active_bytes += active_block_gpu.numel() * active_block_gpu.element_size()
        theoretical_hidden_bytes = hidden_bytes(config, batch_size, padded_prompt_len + actual_generated_len) * config.num_hidden_layers
        actual_total_bytes = cpu_encoded_bytes + gpu_active_bytes
        compression_ratio = theoretical_hidden_bytes / max(actual_total_bytes, 1)
        cpu_mb = cpu_encoded_bytes / (1024 * 1024)
        gpu_mb = gpu_active_bytes / (1024 * 1024)
        total_mb = actual_total_bytes / (1024 * 1024)
        theoretical_mb = theoretical_hidden_bytes / (1024 * 1024)
        print('----------------------------------------------------------------------')
        print(f'[HSOffload Profiler]')
        print(f'Theoretical FP16 hidden : {theoretical_mb:.2f} MB')
        print(f'CPU Encoded Blocks Size : {cpu_mb:.2f} MB')
        print(f'GPU Active Blocks Size  : {gpu_mb:.2f} MB')
        print(f'Total Hidden Store Size : {total_mb:.2f} MB')
        print(f'Compression Ratio: {compression_ratio:.2f}x')
        print('----------------------------------------------------------------------')
    profile_values = base_profile_payload()
    profile_runtime_summary = get_runtime_profile_summary(runtime)
    profile_payload = profile_values
    profile_payload['values'].update({'adapter.pretrained': model_name, 'adapter.hs_codec_name': hs_codec_name, 'adapter.quant_bits': int(quant_bits), 'adapter.hs_qbi_stride': int(hs_qbi_stride), 'adapter.hs_qbi_quant_group_size': int(hs_qbi_quant_group_size), 'adapter.hs_qbclerp_stride': int(hs_qbclerp_stride), 'adapter.hs_qbclerp_prefix_layers': int(hs_qbclerp_prefix_layers), 'adapter.hs_qbclerp_quant_group_size': int(hs_qbclerp_quant_group_size), 'adapter.hs_qbclerp_block_tokens': int(hs_qbclerp_block_tokens), 'adapter.quant_group_size': int(quant_group_size), 'adapter.kv_offload': bool(kv_offload), 'adapter.pin_kv_cache': bool(pin_kv_cache), 'adapter.async_kv_offload': bool(async_kv_offload), 'adapter.kv_offload_attn_device': str(kv_offload_attn_device), 'resident_kv': resident_kv_info, 'cpu_q': cpu_q_info, 'hs_overlap': hs_overlap_profile, 'zero_trace_adapter': zero_trace_adapter_profile, 'decode_gpu_layer_stats': decode_gpu_layer_stats, 'qbclerp_sample_calibration': calibration_info, 'run_model': {'task': task_name, 'method': method_name or ('hs' if hs_offload else 'kv'), 'model': model_name, 'codec': codec_name or (hs_codec_name if hs_offload else 'none'), 'git_commit': git_commit, 'case_key': case_key, 'prompt_mode': prompt_mode, 'batch_size': int(batch_size), 'prompt_len': int(prompt_len), 'ctx_len': int(prompt_len), 'padded_prompt_len': int(padded_prompt_len), 'effective_prompt_lens': effective_prompt_lens_list, 'gen_len': int(gen_len), 'actual_generated_len': int(actual_generated_len), 'generated_tokens': int(num_generated_tokens), 'success': True, 'cpu_offload': bool(cpu_offload), 'disk_offload': bool(disk_offload), 'offload_dir': offload_dir, 'loops': int(loops), 'profile_last_decode_steps': int(profile_last_decode_steps), 'decode_gpu_stats': bool(decode_gpu_stats), 'decode_gpu_stats_sample_ms': float(decode_gpu_stats_sample_ms), 'decode_gpu_stats_print_tokens': int(decode_gpu_stats_print_tokens), 'resident_kv': bool(resident_kv), 'cpu_q': bool(cpu_q), 'cpu_q_async': bool(cpu_q_async), 'cpu_q_async_slots': int(cpu_q_async_slots), 'hs_hidden_prefetch_overlap': bool(hs_hidden_prefetch_overlap), 'hs_async_hidden_offload': bool(hs_async_hidden_offload), 'hs_async_hidden_compression': bool(hs_async_hidden_compression), 'hs_store_device': hs_store_device}})
    if str(hs_codec_name).lower() != 'qbclerp':
        for profile_key in list(profile_payload['values'].keys()):
            if str(profile_key).startswith('adapter.hs_qbclerp_'):
                profile_payload['values'].pop(profile_key, None)
    hs_num_layers = None
    if profile_runtime_summary is not None:
        runtime_num_layers = profile_runtime_summary.get('num_layers')
        if runtime_num_layers is not None:
            hs_num_layers = int(runtime_num_layers)
    if hs_offload:
        profile_payload['values']['hs_config'] = {'enabled': True, 'max_gen_len': int(effective_hs_max_gen_len), 'device': hs_store_device, 'codec_name': hs_codec_name, 'qbi_stride': int(hs_qbi_stride), 'hs_qbi_stride': int(hs_qbi_stride), 'qbi_quant_group_size': int(hs_qbi_quant_group_size), 'qbi_exact_layers': hs_qbi_exact_layers, 'qbi_rel_l2_threshold': hs_qbi_rel_l2_threshold, 'hs_qbclerp_stride': int(hs_qbclerp_stride), 'hs_qbclerp_prefix_layers': int(hs_qbclerp_prefix_layers), 'hs_qbclerp_quant_group_size': int(hs_qbclerp_quant_group_size), 'hs_qbclerp_block_tokens': int(hs_qbclerp_block_tokens), 'num_layers': hs_num_layers, 'cpu_q_kernel': cpu_q_kernel, 'cpu_q_strict_int4': bool(cpu_q_strict_int4), 'cpu_q_async': bool(cpu_q_async), 'cpu_q_async_slots': int(cpu_q_async_slots), 'hidden_prefetch_overlap': bool(hs_hidden_prefetch_overlap), 'async_hidden_offload': bool(hs_async_hidden_offload), 'async_hidden_compression': bool(hs_async_hidden_compression)}
    if profile_runtime_summary is not None:
        profile_payload['values']['hs_runtime'] = profile_runtime_summary
    metrics_payload = {'success': True, 'task': task_name, 'method': method_name or ('hs' if hs_offload else 'kv'), 'model': model_name, 'codec': codec_name or (hs_codec_name if hs_offload else 'none'), 'git_commit': git_commit, 'case_key': case_key, 'prompt_mode': prompt_mode, 'batch_size': int(batch_size), 'ctx_len': int(prompt_len), 'prompt_len': int(prompt_len), 'padded_prompt_len': int(padded_prompt_len), 'effective_prompt_lens': effective_prompt_lens_list, 'gen_len': int(gen_len), 'actual_generated_len': int(actual_generated_len), 'generated_tokens': int(num_generated_tokens), 'gpu_reserve_gb': float(gpu_reserve_gb), 'gpu_reserve': gpu_reserve_info, 'gpu_peak_reserved_mb': float(gpu_peak_reserved / (1024.0 * 1024.0)), 'gpu_current_allocated_mb': float(gpu_current_allocated / (1024.0 * 1024.0)), 'gpu_current_reserved_mb': float(gpu_current_reserved / (1024.0 * 1024.0)), 'gpu_free_end_mb': float(gpu_free_end / (1024.0 * 1024.0)), 'gpu_total_mb': float(gpu_total_end / (1024.0 * 1024.0)), 'zero_weight_budget': getattr(ds_engine, '_zero_weight_budget_info', None), 'loops': int(loops), 'profile_last_decode_steps': int(profile_last_decode_steps), 'e2e_latency_ms': float(total_latency * 1000.0), 'prefill_latency_ms': float(prefill_latency * 1000.0), 'decode_latency_ms': float(decode_latency * 1000.0), 'ttft_ms': ttft_ms, 'tpot_ms': tpot_ms, 'token_latency_ms': token_latency_ms, 'token_latency_ms_per_loop': per_loop_token_latency_ms, 'tokens_per_s': float(total_throughput), 'prefill_tokens_per_s': float(prefill_throughput), 'decode_tokens_per_s': float(decode_throughput), 'gpu_peak_mem_mb': float(gpu_peak_mem / (1024.0 * 1024.0)), 'cpu_offload': bool(cpu_offload), 'disk_offload': bool(disk_offload), 'kv_offload': bool(kv_offload), 'hs_offload': bool(hs_offload), 'pin_kv_cache': bool(pin_kv_cache), 'async_kv_offload': bool(async_kv_offload), 'adapter.kv_offload_attn_device': str(kv_offload_attn_device), 'quant_bits': int(quant_bits), 'quant_group_size': int(quant_group_size), 'resident_kv': bool(resident_kv), 'resident_kv_info': resident_kv_info, 'resident_kv_post_generate': resident_kv_post_generate, 'cpu_q': bool(cpu_q), 'cpu_q_async': bool(cpu_q_async), 'cpu_q_async_slots': int(cpu_q_async_slots), 'cpu_q_info': cpu_q_info, 'cpu_q_post_generate': cpu_q_post_generate, 'hs_overlap': hs_overlap_profile, 'zero_trace_adapter': zero_trace_adapter_profile, 'decode_gpu_layer_stats': decode_gpu_layer_stats, 'qbclerp_sample_calibration': calibration_info, 'hs_num_layers': hs_num_layers}
    if profile_runtime_summary is not None:
        metrics_payload['hs_runtime'] = profile_runtime_summary
    if nvme_swapper is not None:
        metrics_payload['nvme_read_bytes'] = float(getattr(nvme_swapper, 'nvme_read_bytes', 0.0))
        metrics_payload['nvme_read_aligned_bytes'] = float(getattr(nvme_swapper, 'nvme_read_aligned_bytes', 0.0))
    profile_payload['values']['run_model_metrics'] = metrics_payload
    if nvme_swapper is not None:
        profile_payload['values']['zero_weight_offload'] = {'nvme_read_bytes': float(getattr(nvme_swapper, 'nvme_read_bytes', 0.0)), 'nvme_read_aligned_bytes': float(getattr(nvme_swapper, 'nvme_read_aligned_bytes', 0.0))}
    if artifact_root is not None:
        command_path = artifact_root / 'command.txt'
        generated_text_path = artifact_root / 'generated_text.txt'
        generated_token_ids_path = artifact_root / 'generated_token_ids.json'
        metrics_path = artifact_root / 'metrics.json'
        profile_filename = 'hs_profile.json' if hs_offload else 'profile.json'
        profile_path = artifact_root / profile_filename
        write_text(command_path, build_invocation_artifact())
        write_text(generated_text_path, build_generated_text_report(full_texts, generated_texts, effective_prompt_lens_list))
        write_json(generated_token_ids_path, {'task': task_name, 'method': method_name or ('hs' if hs_offload else 'kv'), 'model': model_name, 'codec': codec_name or (hs_codec_name if hs_offload else 'none'), 'prompt_mode': prompt_mode, 'padded_prompt_len': int(padded_prompt_len), 'effective_prompt_lens': effective_prompt_lens_list, 'prompt_token_ids': prompt_token_ids, 'sequence_token_ids': sequence_token_ids, 'generated_token_ids': generated_token_ids})
        write_json(metrics_path, metrics_payload)
        write_json(profile_path, profile_payload)
    if runtime is not None and decode_gpu_stats_recorder is not None:
        runtime.clear_gpu_stats_observer()
        decode_gpu_stats_recorder.close()
    if _wio_enabled():
        wio_profiler.flush_csv(path=_wio_case_csv_path(artifact_root))
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='facebook/opt-1.3b', help='model name or path; currently only supports OPT and BLOOM models')
    parser.add_argument('--dummy', action='store_true', help='Use dummy weights for benchmark purposes.')
    parser.add_argument('--loops', type=int, default=3, help='Number of token generation iterations')
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--prompt-len', type=int, default=512, help='prompt length')
    parser.add_argument('--gen-len', type=int, default=32, help='number of tokens to generate')
    parser.add_argument('--local_rank', type=int, help='local rank for distributed inference')
    parser.add_argument('--pin-memory', type=int, default=0, help='whether to pinned CPU memory for ZeRO offloading')
    parser.add_argument('--cpu-offload', action='store_true', help='Use cpu offload.')
    parser.add_argument('--disk-offload', action='store_true', help='Use disk offload.')
    parser.add_argument('--offload-dir', type=str, default='~/offload_dir', help='Directory to store offloaded cache.')
    parser.add_argument('--kv-offload', action='store_true', help='Use kv cache cpu offloading.')
    parser.add_argument('--kv-offload-attn-device', type=str, default='cpu', choices=['cpu', 'cuda'], help='For --kv-offload decode, choose where attention is computed. cpu = original behavior; cuda = copy the CPU KV cache slice back to GPU and run attention on GPU.')
    parser.add_argument('--log-file', type=str, default='auto', help='log file name')
    parser.add_argument('--verbose', type=int, default=2, help='verbose level')
    parser.add_argument('--quant_bits', type=int, default=16, help='model weight quantization bits; one of 4, 8, or 16')
    parser.add_argument('--quant_group_size', type=int, default=64, help='model weight quantization group size')
    parser.add_argument('--pin_kv_cache', action='store_true', help='Allocate kv cache in pinned memory for offloading.')
    parser.add_argument('--async_kv_offload', action='store_true', help='Using non_blocking copy for kv cache offloading.')
    parser.add_argument('--use_gds', action='store_true', help='Use NVIDIA GPU DirectStorage to transfer between NVMe and GPU.')
    parser.add_argument('--hs-offload', action='store_true', help='Enable hidden-state offload prototype.')
    parser.add_argument('--zero-weight-budget-gb', type=float, default=0.0, help='If > 0, use this many GiB as the target ZeRO-3 GPU live-weight budget by setting stage3_max_live_parameters. Default 0 keeps original policy.')
    parser.add_argument('--zero-prefetch-fraction', type=float, default=0.5, help='stage3_prefetch_bucket_size = zero_prefetch_fraction * stage3_max_live_parameters when --zero-weight-budget-gb > 0.')
    parser.add_argument('--zero-runtime-margin-gb', type=float, default=2.0, help='Runtime/safety GPU memory margin reserved when clamping --zero-weight-budget-gb against currently free CUDA memory.')
    parser.add_argument('--gpu-reserve-gb', type=float, default=0.0, help='Artificially reserve this many GiB of GPU memory after model/ZeRO setup and before generation, to test memory pressure effects on prefetch/offload.')
    parser.add_argument('--hs-max-gen-len', type=int, default=None, help='Max staged past-hidden sequence length for HS offload. Default = prompt_len + gen_len.')
    parser.add_argument('--hs-codec-name', type=str, default='fp16', choices=['fp16', 'qbi', 'qbi_adaptive', 'qbclerp'], help='AshCache hidden-state codec.')
    parser.add_argument('--hs-qbi-stride', type=int, default=4, help='QBI shared-boundary anchor stride. Prefix layers are fixed to 0,1,2,3.')
    parser.add_argument('--hs-qbi-group-size', dest='hs_qbi_stride', type=int, default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    parser.add_argument('--hs-qbi-quant-group-size', type=int, default=64, help='QBI asymmetric INT4 quantization group size along hidden_dim.')
    parser.add_argument('--hs-qbclerp-stride', type=int, default=3, help='QBCLERP anchor stride for continue-from-last-prefix-anchor scheduling.')
    parser.add_argument('--hs-qbclerp-prefix-layers', type=int, default=4, help='Number of leading QBCLERP layers to store as exact INT4 anchors.')
    parser.add_argument('--hs-qbclerp-quant-group-size', type=int, default=32, help='QBCLERP group-wise asymmetric INT4 quantization group size along hidden_dim.')
    parser.add_argument('--hs-qbclerp-block-tokens', type=int, default=64, help='QBCLERP temporal block size. Full blocks are INT4-compressed; tails remain fp16.')
    parser.add_argument('--hs-qbi-exact-layer', '--hs-qbi-exact-layers', dest='hs_qbi_exact_layers', type=str, default=None, help="qbi_adaptive exact INT4 layer or layer list, e.g. '5' or '5,6,10'.")
    parser.add_argument('--hs-qbi-rel-l2-threshold', type=float, default=None, help='qbi_adaptive promotes baseline-QBI layers whose prefill total rel_l2 exceeds this value.')
    parser.add_argument('--hs-hidden-prefetch-overlap', action=argparse.BooleanOptionalAction, default=True, help='Enable decode layer i+1 hidden prefetch overlap (Base disables this, cpu_q_async adds it back in the progressive ladder).')
    parser.add_argument('--hs-async-hidden-offload', action=argparse.BooleanOptionalAction, default=True, help='Keep hidden block D2H offload asynchronous when a block flush is produced.')
    parser.add_argument('--hs-async-hidden-compression', action=argparse.BooleanOptionalAction, default=False, help='Move decode-time hidden block compression onto the background store stream. Requires async hidden offload.')
    parser.add_argument('--hs-store-device', type=str, default='cpu', choices=['cpu', 'cuda'], help="Where completed encoded hidden-state blocks live. 'cpu' keeps the original HS offload path; 'cuda' keeps encoded chunks resident on GPU and skips hidden D2H/H2D.")
    parser.add_argument('--hs-decode-path', type=str, default='rebuild', choices=['rebuild'], help='AshCache paper release uses rebuild decode.')
    parser.add_argument('--hs-decode-path-verbose', action='store_true', help='Enable verbose per-layer HS decode-path prints.')
    parser.add_argument('--prompt-mode', type=str, default='default', choices=['default', 'long_default', 'mixed_length', 'early_eos'], help='Prompt harness mode. Use long_default for unpadded long smoke prompts; mixed_length / early_eos exercise left-padded batch behavior.')
    parser.add_argument('--artifacts-dir', type=str, default=None, help='Directory for structured output artifacts.')
    parser.add_argument('--task-name', type=str, default='run_model', help='Logical task label for metrics/profile output.')
    parser.add_argument('--method-name', type=str, default=None, help='Method label such as kv or hs.')
    parser.add_argument('--codec-name', type=str, default=None, help='Codec label written to structured output.')
    parser.add_argument('--git-commit', type=str, default=None, help='Composite git commit string captured by the wrapper.')
    parser.add_argument('--case-key', type=str, default=None, help='Compact case identifier written to structured output.')
    parser.add_argument('--decode-gpu-stats', action='store_true', help='Capture per-decode-token, per-layer GPU memory/utilization samples during HS decode.')
    parser.add_argument('--decode-gpu-stats-sample-ms', type=float, default=2.0, help='Background sampling interval in milliseconds for decode GPU layer stats.')
    parser.add_argument('--decode-gpu-stats-print-tokens', type=int, default=2, help='Print this many decode tokens of per-layer GPU stats after generation.')
    parser.add_argument('--profile-last-decode-steps', type=int, default=0, help='If > 0, enable cudaProfilerApi capture only for the last N decode steps.')
    parser.add_argument('--resident-kv', action='store_true', help='Keep decoder self_attn.k_proj/v_proj weights resident on GPU under ZeRO-3.')
    parser.add_argument('--resident-kv-pattern', type=str, default='\\.self_attn\\.(k_proj|v_proj)\\.weight$', help='Regex for parameters to keep resident. Default matches decoder k_proj/v_proj weights.')
    parser.add_argument('--resident-kv-debug', action='store_true', help='Print every matched resident K/V parameter and ZeRO status.')
    parser.add_argument('--cpu-q', action='store_true', help='Keep decoder self_attn.q_proj weight on CPU and run Q projection on CPU.')
    parser.add_argument('--cpu-q-pattern', type=str, default='\\.self_attn\\.q_proj\\.weight$', help='Regex for q_proj weights to replace with CPU projection.')
    parser.add_argument('--cpu-q-debug', action='store_true', help='Print every replaced CPU Q parameter/module.')
    parser.add_argument('--cpu-q-compute-dtype', type=str, default='fp16', choices=['fp32', 'fp16', 'bf16'], help='CPU dtype used by CPU Q projection. fp32 is safest; fp16/bf16 may be faster if supported.')
    parser.add_argument('--cpu-q-kernel', type=str, default='fp32', choices=['fp32', 'q4_0', 'ggml_q4_0'], help='CPU Q projection kernel: fp32 reference or q4_0 packed GEMV.')
    parser.add_argument('--cpu-q-strict-int4', action='store_true', help='For q4_0/ggml_q4_0 CPU Q projection, do not keep fp32 fallback weight and raise if fallback path is hit.')
    parser.add_argument('--cpu-q-async', action='store_true', help='Enable Milestone 1 async CPU-Q overlap for decode: D2H, CPU GEMV, and H2D run in the background ticket path.')
    parser.add_argument('--cpu-q-async-slots', type=int, default=2, help='Number of per-layer async CPU-Q ring-buffer slots used for decode overlap.')
    args = parser.parse_args()
    if args.hs_offload and args.kv_offload:
        raise ValueError('--hs-offload and standard --kv-offload cannot be enabled at the same time.')
    if args.prompt_mode in {'mixed_length', 'early_eos'} and args.batch_size < 2:
        raise ValueError(f'--prompt-mode {args.prompt_mode} requires --batch-size >= 2.')
    if args.decode_gpu_stats and (not args.hs_offload):
        raise ValueError('--decode-gpu-stats currently requires --hs-offload.')
    if args.decode_gpu_stats_sample_ms <= 0.0:
        raise ValueError('--decode-gpu-stats-sample-ms must be positive.')
    if args.decode_gpu_stats_print_tokens < 0:
        raise ValueError('--decode-gpu-stats-print-tokens must be non-negative.')
    if args.hs_async_hidden_compression and (not args.hs_async_hidden_offload):
        raise ValueError('--hs-async-hidden-compression requires --hs-async-hidden-offload.')
    if args.hs_qbi_stride <= 0:
        raise ValueError('--hs-qbi-stride must be positive.')
    if args.hs_qbi_rel_l2_threshold is not None and args.hs_qbi_rel_l2_threshold < 0.0:
        raise ValueError('--hs-qbi-rel-l2-threshold must be non-negative.')
    if args.hs_qbi_quant_group_size <= 0:
        raise ValueError('--hs-qbi-quant-group-size must be positive.')
    if args.hs_qbclerp_stride < 1:
        raise ValueError('--hs-qbclerp-stride must be >= 1.')
    if args.hs_qbclerp_prefix_layers < 0:
        raise ValueError('--hs-qbclerp-prefix-layers must be non-negative.')
    if args.hs_qbclerp_quant_group_size <= 0:
        raise ValueError('--hs-qbclerp-quant-group-size must be positive.')
    if args.hs_qbclerp_block_tokens <= 0:
        raise ValueError('--hs-qbclerp-block-tokens must be positive.')
    if args.hs_store_device == 'cuda' and (not torch.cuda.is_available()):
        raise RuntimeError('--hs-store-device cuda requires CUDA.')
    if args.gpu_reserve_gb < 0.0:
        raise ValueError('--gpu-reserve-gb must be non-negative.')
    config = get_model_config(args.model)
    configure_hs_decode_path(args, model_type=getattr(config, 'model_type', None))
    deepspeed.init_distributed()
    num_gpus_per_node = get_accelerator().device_count()
    num_nodes = dist.get_world_size() // num_gpus_per_node
    run_generation(args.model, args.batch_size, args.prompt_len, args.gen_len, args.cpu_offload, args.disk_offload, os.path.abspath(os.path.expanduser(args.offload_dir)), num_nodes, num_gpus_per_node, args.dummy, args.log_file, args.verbose, args.kv_offload, args.quant_bits, args.quant_group_size, args.pin_kv_cache, args.async_kv_offload, args.kv_offload_attn_device, args.pin_memory, args.use_gds, args.loops, args.zero_weight_budget_gb, args.zero_prefetch_fraction, args.zero_runtime_margin_gb, args.hs_offload, args.hs_max_gen_len, args.hs_codec_name, args.hs_qbi_exact_layers, args.hs_qbi_rel_l2_threshold, args.hs_qbi_stride, args.hs_qbi_quant_group_size, args.hs_qbclerp_stride, args.hs_qbclerp_prefix_layers, args.hs_qbclerp_quant_group_size, args.hs_qbclerp_block_tokens, args.hs_hidden_prefetch_overlap, args.hs_async_hidden_offload, args.hs_async_hidden_compression, args.hs_store_device, args.hs_decode_path, args.hs_decode_path_verbose, args.prompt_mode, args.local_rank, args.artifacts_dir, args.task_name, args.method_name, args.codec_name, args.git_commit, args.case_key, args.decode_gpu_stats, args.decode_gpu_stats_sample_ms, args.decode_gpu_stats_print_tokens, args.profile_last_decode_steps, args.resident_kv, args.resident_kv_pattern, args.resident_kv_debug, args.cpu_q, args.cpu_q_pattern, args.cpu_q_debug, args.cpu_q_compute_dtype, args.cpu_q_kernel, args.cpu_q_strict_int4, args.cpu_q_async, args.cpu_q_async_slots, args.gpu_reserve_gb)
