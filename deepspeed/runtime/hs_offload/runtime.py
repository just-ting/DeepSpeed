
"""AshCache hidden-state offload runtime used by the paper experiments.

Only the rebuild decode path is part of the release. Hidden states may be stored
with FP16, QBI, QBI-adaptive, or QBCLERP and restored asynchronously.
"""

import os
import queue
import threading
import time
import weakref
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Tuple

import torch
from deepspeed.utils import logger

from .hidden_store import HSHiddenStore
from .kv_rebuilder import KVRebuilder
from .qbclerp import QBCLERP_CODEC_NAME
from .staging import GPUStageManager, StagedRestore
from . import profiler as hs_profiler
from .profiler import enabled as hs_profile_enabled
from .profiler import nvtx_range


@dataclass
class HSAttentionRecomputeState:
    query_states: Optional[torch.Tensor] = None
    key_states: Optional[torch.Tensor] = None
    value_states: Optional[torch.Tensor] = None
    kv_seq_len: int = 0


@dataclass
class HSDecodeContext:
    h_gpu_past: Optional[torch.Tensor]
    past_lens: torch.Tensor
    restored_past_len: int


@dataclass
class HSDecodeStepState:
    bsz: int
    q_len: int
    past_key_values_length: int
    cache_seqlens: torch.Tensor
    cache_position: torch.Tensor
    position_ids_history: torch.Tensor
    cache_seqlens_cpu: torch.Tensor = field(init=False)

    def __post_init__(self):
        self.cache_seqlens_cpu = torch.full(
            (int(self.bsz),), int(self.past_key_values_length), dtype=torch.long
        )

    @property
    def kv_seq_len(self) -> int:
        return int(self.past_key_values_length) + int(self.q_len)


@dataclass
class HSDecodeRequest:
    bsz: int
    q_len: int
    position_ids: torch.Tensor
    attention_mask: Optional[torch.Tensor]
    output_attentions: bool = False
    cache_seqlens: Optional[torch.Tensor] = None
    cache_position: Optional[torch.Tensor] = None
    past_key_values_length: Optional[int] = None


@dataclass
class HSWorkTicket:
    kind: str
    layer_idx: int
    producer: Optional[Callable[[], Any]] = None
    payload: Any = None
    launched: bool = False
    consumed: bool = False

    @classmethod
    def ready(cls, kind: str, layer_idx: int, payload: Any = None):
        return cls(kind=kind, layer_idx=int(layer_idx), payload=payload, launched=True)

    def launch(self):
        if not self.launched and self.producer is not None:
            self.payload = self.producer()
            self.launched = True
        return self.payload

    def consume(self):
        payload = self.launch()
        self.consumed = True
        return payload


@dataclass
class HSRestoreTicket:
    layer_idx: int
    step: int
    staged_restore: StagedRestore
    synchronized: bool = False
    consumed: bool = False


@dataclass
class PastKVPrefetchTicket:
    layer_idx: int
    step: int
    key_states: Optional[torch.Tensor] = None
    value_states: Optional[torch.Tensor] = None
    ready_event: Optional[torch.cuda.Event] = None
    producer_event: Optional[torch.cuda.Event] = None
    hidden_ticket: Optional[Any] = None
    lease: Optional[Any] = None
    error: Optional[BaseException] = None
    consumed: bool = False
    projection_enqueued: bool = False
    host_enqueue_done: Optional[Any] = None
    async_submit_future: Optional[Any] = None
    restore_async_future: Optional[Any] = None
    restore_async_enqueued: bool = False
    materialized_kv: Optional[Any] = None
    lease_release_scheduled: bool = False
    cancelled: bool = False
    past_lens: Optional[torch.Tensor] = None
    restored_past_len: int = 0
    positional_policy: str = "none"
    stores_rotated_k: bool = False
    stream: Optional[Any] = None
    pending_projection_kwargs: Optional[dict] = None


@dataclass
class LayerOverlapTicket:
    step: int
    layer_idx: int
    decode_request: HSDecodeRequest
    restore_ticket: Optional[HSRestoreTicket] = None
    past_kv_ticket: Optional[PastKVPrefetchTicket] = None
    cpu_q_ticket: Optional[HSWorkTicket] = None
    current_kv_ticket: Optional[HSWorkTicket] = None
    weight_ticket: Optional[HSWorkTicket] = None
    store_ticket: Optional[HSWorkTicket] = None
    lease_active: bool = False
    context_ready: bool = False
    consumed: bool = False


class HSOffloadRuntime:

    def __init__(self, config):
        self.config = config
        self.store = HSHiddenStore(config)
        self.staging = GPUStageManager(config)
        self.rebuilder = KVRebuilder(config)
        self.triton_chunk_size = int(getattr(config, "triton_chunk_size", 128))
        self.decode_hidden_prefetch_overlap = bool(getattr(config, "decode_hidden_prefetch_overlap", True))
        self.async_hidden_offload = bool(getattr(config, "async_store", True))
        self.async_hidden_compression = bool(getattr(config, "async_compression", False))
        self.decode_path = str(getattr(config, "decode_path", "rebuild") or "rebuild").strip().lower()
        if self.decode_path != "rebuild":
            raise ValueError(
                "[HSOffload] AshCache paper release supports hs_decode_path='rebuild' only; "
                f"got {self.decode_path!r}."
            )
        self._decode_observer = None
        self._gpu_stats_observer = None
        self._last_completed_decode_past_len = 0
        self.mode = "disabled"
        self.decode_past_len = 0
        self.position_ids_history = None
        self._decode_step_state = None
        self.prefetched_restores: Dict[int, StagedRestore] = {}
        self._layer0_next_step_restore: Optional[StagedRestore] = None
        self._decode_restore_tickets: Dict[Tuple[int, int], HSRestoreTicket] = {}
        self._decode_restore_ticket_lock = threading.RLock()
        self.past_kv_prefetch_stream = torch.cuda.Stream()
        self._hs_event_pool = deque()
        self._hs_event_pool_max_size = 128
        self._past_kv_prefetch_tickets: Dict[Tuple[int, int], PastKVPrefetchTicket] = {}
        self._past_kv_prefetch_project_event_pairs = []
        self._past_kv_prefetch_wait_event_pairs = []
        self._nonresident_wkv_executor = None
        self._nonresident_wkv_executor_workers = 0
        self._nonresident_wkv_executor_lock = threading.Lock()
        self._past_kv_restore_executor = None
        self._past_kv_restore_executor_workers = 0
        self._past_kv_restore_executor_lock = threading.Lock()
        self._past_kv_release_queue = queue.Queue()
        self._past_kv_release_worker = None
        self._past_kv_release_worker_lock = threading.Lock()
        self._rope_cache_key = None
        self._rope_cache = None
        self._llama_rope_decode_context_logged = False
        self._prefill_forward_event_pairs = []
        self._decode_forward_event_pairs = []
        self._active_forward_event = None
        self._prefill_forward_count = 0
        self._decode_forward_count = 0
        self._decode_forward_index_in_generation = 0
        self._submitted_decode_layer_work_count = 0
        self._consumed_decode_layer_work_count = 0
        self.reset_decode_backend_stats()

    def reset_decode_backend_stats(self):
        counters = (
            "decode_attention_entry_calls", "rebuild_decode_calls", "full_kv_rebuild_fallback_calls",
            "past_kv_prefetch_submit_count", "past_kv_prefetch_hit_count",
            "past_kv_prefetch_fallback_count", "past_kv_prefetch_skip_count",
            "past_kv_prefetch_error_count", "past_kv_restore_async_submit_count",
            "past_kv_restore_worker_job_count", "past_kv_restore_worker_issue_restore_count",
            "past_kv_restore_worker_reuse_restore_count",
            "past_kv_restore_worker_attach_resident_count",
            "past_kv_restore_worker_attach_nonresident_count",
            "past_kv_restore_worker_error_count", "past_kv_restore_enqueue_wait_count",
            "past_kv_restore_enqueue_timeout_count", "past_kv_restore_async_queue_depth_peak",
            "resident_past_kv_continuation_attach_count", "resident_past_kv_restore_reuse_count",
            "resident_past_kv_projection_enqueue_count", "resident_past_kv_ready_count",
            "resident_past_kv_fallback_count",
            "nonresident_past_kv_weight_prefetch_submit_count",
            "nonresident_past_kv_continuation_attach_count",
            "nonresident_past_kv_projection_enqueue_count", "nonresident_past_kv_ready_count",
            "nonresident_past_kv_fallback_count", "wkv_prefetch_available_fastpath_count",
            "wkv_prefetch_inflight_reuse_count", "wkv_prefetch_not_available_fetch_count",
            "wkv_prefetch_host_wait_submit_count",
        )
        self._decode_backend_stats = {name: 0 for name in counters}
        for name in (
            "past_kv_restore_async_submit_time_s", "past_kv_restore_worker_issue_time_s",
            "wkv_prefetch_submit_duration", "nonres_enqueue_wait_wkv_thread_duration",
        ):
            self._decode_backend_stats[name] = 0.0

    def decode_backend_stats(self):
        return dict(self._decode_backend_stats)

    @staticmethod
    def _timing_pair():
        if not hs_profile_enabled():
            return None
        return torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    @staticmethod
    def _event_pairs_time_seconds(event_pairs) -> float:
        total_ms = 0.0
        for start_event, end_event in event_pairs:
            end_event.synchronize()
            total_ms += float(start_event.elapsed_time(end_event))
        return total_ms / 1000.0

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
    def _duration_start():
        if not hs_profile_enabled():
            return None
        return time.perf_counter()

    def _accumulate_duration(self, attr_name: str, start_time):
        if start_time is not None:
            setattr(self, attr_name, getattr(self, attr_name) + (time.perf_counter() - start_time))

    def _run_profiled_cuda_call(self, sink, fn):
        pair = self._timing_pair()
        stream = torch.cuda.current_stream()
        self._record_start(pair, stream)
        native_staging_scope_active = False
        try:
            return fn()
        finally:
            self._record_end(pair, stream, sink)

    def _run_profiled_cuda_call_multi(self, sinks, fn):
        pair = self._timing_pair()
        stream = torch.cuda.current_stream()
        self._record_start(pair, stream)
        try:
            return fn()
        finally:
            if pair is not None:
                pair[1].record(stream)
                for sink in sinks:
                    sink.append(pair)

    @staticmethod
    def _env_flag_enabled(name: str) -> bool:
        return os.environ.get(name, "0") == "1"

    @property
    def current_step(self) -> int:
        return self.decode_past_len

    @current_step.setter
    def current_step(self, value: int):
        self.decode_past_len = int(value)

    def _set_mode(self, mode: str, decode_past_len: int = 0):
        self.mode = mode
        self.decode_past_len = int(decode_past_len) if mode == "decode" else 0
        if mode != "decode":
            self._decode_step_state = None

    def _require_decode_step_state(self) -> HSDecodeStepState:
        state = getattr(self, "_decode_step_state", None)
        if state is None:
            raise RuntimeError("[HSOffload] decode step state is missing.")
        return state

    def _clear_prefetched_restores(self):
        with self._decode_restore_ticket_lock:
            self.prefetched_restores.clear()
            if hasattr(self, "_decode_restore_tickets"):
                self._decode_restore_tickets.clear()

    def _acquire_pooled_event(self) -> torch.cuda.Event:
        pool = self._hs_event_pool
        if pool:
            return pool.popleft()
        return torch.cuda.Event()

    def _try_recycle_event(self, event: Optional[torch.cuda.Event]) -> None:
        if event is None:
            return
        # Only recycle once the event is confirmed fired (a cheap, non-blocking
        # check): re-recording an event that some other stream might still be
        # waiting on would silently move the point that wait resolves against,
        # which is a real correctness hazard, not just a missed optimization. If
        # the event hasn't fired yet, just let it be garbage collected as before --
        # recycling is a best-effort saving, never a requirement.
        try:
            if not event.query():
                return
        except Exception:
            return
        if len(self._hs_event_pool) < self._hs_event_pool_max_size:
            self._hs_event_pool.append(event)

    def _release_past_kv_ticket_resources(self, ticket: Optional[PastKVPrefetchTicket]) -> None:
        if ticket is None:
            return
        if bool(getattr(ticket, "lease_release_scheduled", False)):
            return
        self._try_recycle_event(getattr(ticket, "producer_event", None))
        self._try_recycle_event(getattr(ticket, "ready_event", None))
        ticket.producer_event = None
        ticket.ready_event = None
        lease = getattr(ticket, "lease", None)
        if hasattr(lease, "release"):
            try:
                lease.release()
            finally:
                ticket.lease = None
        ticket.materialized_kv = None

    def _past_kv_release_worker_loop(self) -> None:
        while True:
            item = self._past_kv_release_queue.get()
            try:
                if item is None:
                    return
                ticket, ready_event, lease, materialized_kv = item
                try:
                    ready_event.synchronize()
                finally:
                    if hasattr(lease, "release"):
                        lease.release()
                    # Keep materialized Wk/Wv alive through this local until the
                    # ready event completes, then clear the ticket references.
                    _ = materialized_kv
                    ticket.lease = None
                    ticket.materialized_kv = None
            finally:
                self._past_kv_release_queue.task_done()

    def _ensure_past_kv_release_worker(self) -> None:
        with self._past_kv_release_worker_lock:
            worker = self._past_kv_release_worker
            if worker is not None and worker.is_alive():
                return
            self._past_kv_release_worker = threading.Thread(
                target=self._past_kv_release_worker_loop,
                name="hs-past-kv-release",
                daemon=True,
            )
            self._past_kv_release_worker.start()

    def _schedule_past_kv_ticket_release_after_ready(self, ticket: Optional[PastKVPrefetchTicket]) -> None:
        if ticket is None or bool(getattr(ticket, "lease_release_scheduled", False)):
            return
        ready_event = getattr(ticket, "ready_event", None)
        lease = getattr(ticket, "lease", None)
        materialized_kv = getattr(ticket, "materialized_kv", None)
        if ready_event is None or (lease is None and materialized_kv is None):
            return
        ticket.lease_release_scheduled = True
        self._ensure_past_kv_release_worker()
        self._past_kv_release_queue.put((ticket, ready_event, lease, materialized_kv))

    def _wait_past_kv_ticket_host_enqueue(self, ticket: Optional[PastKVPrefetchTicket]) -> None:
        enqueue_done = getattr(ticket, "host_enqueue_done", None) if ticket is not None else None
        if enqueue_done is not None:
            enqueue_done.wait()

    def _clear_past_kv_prefetch_tickets(self, synchronize: bool = False):
        tickets = list(self._past_kv_prefetch_tickets.values())
        if synchronize:
            for ticket in tickets:
                self._wait_past_kv_ticket_host_enqueue(ticket)
            if getattr(self, "past_kv_prefetch_stream", None) is not None:
                self.past_kv_prefetch_stream.synchronize()
            if getattr(self, "_past_kv_release_queue", None) is not None:
                self._past_kv_release_queue.join()
        for ticket in tickets:
            self._release_past_kv_ticket_resources(ticket)
        self._past_kv_prefetch_tickets.clear()

    def _past_kv_prefetch_key(self, layer_idx: int, step: Optional[int] = None) -> Tuple[int, int]:
        if step is None:
            step = int(self.decode_past_len)
        return int(step), int(layer_idx)

    def _restore_ticket_key(self, layer_idx: int, step: Optional[int] = None) -> Tuple[int, int]:
        return self._past_kv_prefetch_key(layer_idx, step)

    def _peek_restore_ticket(self, layer_idx: int) -> Optional[HSRestoreTicket]:
        with self._decode_restore_ticket_lock:
            ticket = self._decode_restore_tickets.get(self._restore_ticket_key(layer_idx))
            if ticket is None or ticket.consumed:
                return None
            if int(ticket.step) != int(self.decode_past_len) or int(ticket.layer_idx) != int(layer_idx):
                return None
            return ticket

    def _peek_past_kv_prefetch_ticket(self, layer_idx: int) -> Optional[PastKVPrefetchTicket]:
        ticket = self._past_kv_prefetch_tickets.get(self._past_kv_prefetch_key(layer_idx))
        if ticket is None or ticket.consumed:
            return None
        if int(ticket.step) != int(self.decode_past_len) or int(ticket.layer_idx) != int(layer_idx):
            return None
        return ticket

    @property
    def _past_decompress_submit(self) -> str:
        """When to issue the next layer's hidden-state decompression.

        - ``"layer_restore"`` – immediately after the current layer's restore sync
          (inside ``wait_restore_ticket``); gives the most lead time.
        - ``"gate_proj"``     – right before the current layer's gate_proj kernel
          starts (the default); uses the gate_proj weight-fetch stall as overlap
          window.
        - ``"none"``          – disabled (no prefetch overlap at all).
        """
        if not self.decode_hidden_prefetch_overlap:
            return "none"
        val = os.environ.get("HS_PAST_DECOMPRESS_SUBMIT", "gate_proj")
        if val not in ("layer_restore", "gate_proj"):
            raise ValueError(
                f"[HSOffload] Invalid HS_PAST_DECOMPRESS_SUBMIT={val!r}. "
                "Expected 'layer_restore' or 'gate_proj'."
            )
        return val

    @property
    def _past_kv_submit(self) -> str:
        """When to submit the next layer's KV projection.

        - ``"layer_restore"`` – immediately after the current layer's restore sync,
          alongside the decompress (Mode A: full overlap window, no MLP hooks).
        - ``"down_proj"``     – right before the current layer's down_proj kernel
          starts (the default); splits work across both weight-fetch stalls.
        - ``"none"``          – disabled.
        """
        if not self.decode_hidden_prefetch_overlap:
            return "none"
        val = os.environ.get("HS_PAST_KV_SUBMIT", "down_proj")
        if val not in ("layer_restore", "down_proj"):
            raise ValueError(
                f"[HSOffload] Invalid HS_PAST_KV_SUBMIT={val!r}. "
                "Expected 'layer_restore' or 'down_proj'."
            )
        return val

    def _past_kv_nonresident_requested(self) -> bool:
        return self._env_flag_enabled("HS_PAST_KV_NONRESIDENT")

    @staticmethod
    def _env_flag_enabled_default(name: str, default: bool = False) -> bool:
        raw = os.environ.get(name, "1" if default else "0")
        return str(raw).strip().lower() in {"1", "true", "yes", "on"}

    def _nonresident_wkv_async_submit_enabled(self) -> bool:
        return self._env_flag_enabled_default("HS_PAST_KV_NONRESIDENT_ASYNC_SUBMIT", True)

    @staticmethod
    def _nonresident_wkv_worker_count() -> int:
        try:
            return max(1, int(os.environ.get("HS_PAST_KV_NONRESIDENT_WORKERS", "1")))
        except (TypeError, ValueError):
            return 1

    @staticmethod
    def _nonresident_enqueue_timeout_ms() -> int:
        try:
            return max(0, int(os.environ.get("HS_PAST_KV_NONRESIDENT_ENQUEUE_TIMEOUT_MS", "0")))
        except (TypeError, ValueError):
            return 0

    def _past_kv_restore_async_submit_enabled(self) -> bool:
        return self._past_kv_submit != "none" and self._env_flag_enabled_default(
            "HS_PAST_KV_RESTORE_ASYNC_SUBMIT", False
        )

    @staticmethod
    def _past_kv_restore_worker_count() -> int:
        try:
            return max(1, int(os.environ.get("HS_PAST_KV_RESTORE_WORKERS", "1")))
        except (TypeError, ValueError):
            return 1

    @staticmethod
    def _past_kv_restore_enqueue_timeout_ms() -> int:
        try:
            return max(0, int(os.environ.get("HS_PAST_KV_RESTORE_ENQUEUE_TIMEOUT_MS", "0")))
        except (TypeError, ValueError):
            return 0

    def _get_past_kv_restore_executor(self) -> ThreadPoolExecutor:
        workers = self._past_kv_restore_worker_count()
        with self._past_kv_restore_executor_lock:
            if self._past_kv_restore_executor is None or int(self._past_kv_restore_executor_workers) != workers:
                old_executor = self._past_kv_restore_executor
                self._past_kv_restore_executor = ThreadPoolExecutor(
                    max_workers=workers,
                    thread_name_prefix="hs-restore",
                )
                self._past_kv_restore_executor_workers = workers
                if old_executor is not None:
                    old_executor.shutdown(wait=False)
            return self._past_kv_restore_executor

    def _shutdown_past_kv_restore_executor(self, wait: bool = True) -> None:
        with self._past_kv_restore_executor_lock:
            executor = self._past_kv_restore_executor
            self._past_kv_restore_executor = None
            self._past_kv_restore_executor_workers = 0
        if executor is not None:
            executor.shutdown(wait=wait)

    def _past_kv_restore_queue_depth(self) -> int:
        executor = getattr(self, "_past_kv_restore_executor", None)
        work_queue = getattr(executor, "_work_queue", None)
        if work_queue is None:
            return 0
        try:
            return int(work_queue.qsize())
        except Exception:
            return 0

    def _get_nonresident_wkv_executor(self) -> ThreadPoolExecutor:
        workers = self._nonresident_wkv_worker_count()
        with self._nonresident_wkv_executor_lock:
            if self._nonresident_wkv_executor is None or int(self._nonresident_wkv_executor_workers) != workers:
                old_executor = self._nonresident_wkv_executor
                self._nonresident_wkv_executor = ThreadPoolExecutor(
                    max_workers=workers,
                    thread_name_prefix="hs-wkv",
                )
                self._nonresident_wkv_executor_workers = workers
                if old_executor is not None:
                    old_executor.shutdown(wait=False)
            return self._nonresident_wkv_executor

    def _shutdown_nonresident_wkv_executor(self, wait: bool = True) -> None:
        with self._nonresident_wkv_executor_lock:
            executor = self._nonresident_wkv_executor
            self._nonresident_wkv_executor = None
            self._nonresident_wkv_executor_workers = 0
        if executor is not None:
            executor.shutdown(wait=wait)

    def _past_kv_chunk_tokens(self) -> int:
        raw_value = os.environ.get("HS_PAST_KV_CHUNK_TOKENS", "0")
        try:
            chunk_tokens = int(raw_value)
        except (TypeError, ValueError):
            chunk_tokens = 0
        return max(0, chunk_tokens)

    def _past_kv_validate_context_enabled(self) -> bool:
        return self._env_flag_enabled("HS_PAST_KV_VALIDATE_CONTEXT")

    @staticmethod
    def _zero_status_available(param) -> bool:
        status = getattr(param, "ds_status", None)
        if status is None:
            return True
        return "AVAILABLE" in str(status)

    @classmethod
    def _phase1_projection_param_live(cls, param, *, require_resident: bool = False) -> bool:
        if param is None:
            return True
        data = getattr(param, "data", None)
        if data is None or not torch.is_tensor(data):
            return False
        if getattr(data.device, "type", None) != "cuda":
            return False
        if int(data.numel()) <= 0:
            return False
        if hasattr(param, "ds_id"):
            if require_resident and not bool(getattr(param, "_hs_resident_kv", False)):
                return False
            return cls._zero_status_available(param)
        return True

    def _phase1_past_kv_weights_live(self, attn_module) -> bool:
        for proj_name in ("k_proj", "v_proj"):
            proj = getattr(attn_module, proj_name, None)
            if proj is None:
                return False
            if not self._phase1_projection_param_live(getattr(proj, "weight", None), require_resident=True):
                return False
            if not self._phase1_projection_param_live(getattr(proj, "bias", None), require_resident=False):
                return False
        return True

    def _past_kv_weights_fetchable(self, attn_module) -> bool:
        submit = getattr(attn_module, "_hs_submit_kv_weight_prefetch", None)
        if not callable(submit):
            return False
        for proj_name in ("k_proj", "v_proj"):
            proj = getattr(attn_module, proj_name, None)
            if proj is None or getattr(proj, "weight", None) is None:
                return False
        return True

    def _past_kv_prefetch_eligible(self, attn_module, *, q_len: int, project_past_kv_fn=None) -> bool:
        if self.mode != "decode":
            return False
        if self._past_kv_submit == "none":
            return False
        if self.store.codec_name != QBCLERP_CODEC_NAME:
            return False
        if int(q_len) != 1:
            return False
        if getattr(attn_module, "layer_idx", None) is None:
            return False
        return True

    def decode_backend_stats(self):
        return dict(self._decode_backend_stats)

    def set_decode_observer(self, observer):
        self._decode_observer = observer
        if observer is not None and hasattr(observer, "reset"):
            observer.reset()

    def clear_decode_observer(self):
        self._decode_observer = None

    def set_gpu_stats_observer(self, observer):
        self._gpu_stats_observer = observer
        if observer is not None and hasattr(observer, "reset"):
            observer.reset()

    def clear_gpu_stats_observer(self):
        self._gpu_stats_observer = None

    def begin_decode_layer_observation(self, layer_idx: int):
        if self._gpu_stats_observer is None or self.mode != "decode":
            return
        self._gpu_stats_observer.begin_layer(
            decode_token_idx=int(self._decode_forward_index_in_generation),
            decode_past_len=int(self.decode_past_len),
            layer_idx=int(layer_idx),
        )

    def end_decode_layer_observation(self, layer_idx: int):
        if self._gpu_stats_observer is None or self.mode != "decode":
            return
        self._gpu_stats_observer.end_layer(
            decode_token_idx=int(self._decode_forward_index_in_generation),
            decode_past_len=int(self.decode_past_len),
            layer_idx=int(layer_idx),
        )

    def observe_decode_tensor(self, layer_idx: int, tensor_name: str, tensor: Optional[torch.Tensor]):
        if self._decode_observer is None:
            return
        self._decode_observer.record_tensor(
            decode_past_len=int(self.decode_past_len),
            layer_idx=int(layer_idx),
            tensor_name=tensor_name,
            tensor=tensor,
            mode=self.mode,
        )

    def observe_post_model_tensor(self, tensor_name: str, tensor: Optional[torch.Tensor]):
        if self._decode_observer is None:
            return
        self._decode_observer.record_post_model_tensor(
            decode_past_len=int(getattr(self, "_last_completed_decode_past_len", 0)),
            tensor_name=tensor_name,
            tensor=tensor,
        )

    def begin_prefill(self):
        self.reset()
        self._set_mode("prefill")
        logger.info("[HSOffload] Begin Prefill Phase")

    def end_prefill(self):
        self._set_mode("disabled")
        logger.info(
            f"[HSOffload] End Prefill Phase. Initial seq_len: {self.store.seq_len()}"
        )

    def begin_decode_step(self, step: int):
        self._set_mode("decode", decode_past_len=step)
        # Grab any layer-0 decompression pre-submitted at the end of the previous
        # step (from the last layer's gate_proj window) before clearing the cache.
        next_step_l0 = self._layer0_next_step_restore
        self._clear_prefetched_restores()
        self._layer0_next_step_restore = None
        if next_step_l0 is not None:
            self.prefetched_restores[0] = next_step_l0
        elif self._past_decompress_submit == "layer_restore":
            self._issue_prefetch(layer_idx=0)

    def end_decode_step(self):
        self._last_completed_decode_past_len = int(self.decode_past_len)
        self._set_mode("disabled")
        self._clear_prefetched_restores()

    def on_model_forward_start(self, position_ids: torch.Tensor, past_key_values_length: int, is_decoding_stage: bool):
        if position_ids is None:
            raise ValueError("[HSOffload] position_ids must be available when HS offload is enabled.")

        if hs_profile_enabled():
            start_event, end_event = self._timing_pair()
            start_event.record(torch.cuda.current_stream())
            self._active_forward_event = (
                "decode" if is_decoding_stage else "prefill",
                start_event,
                end_event,
            )

        position_ids = position_ids.detach().clone()
        if is_decoding_stage:
            if position_ids.dim() != 2:
                raise ValueError(
                    "[HSOffload] decode position_ids must be rank-2, "
                    f"got shape {tuple(position_ids.shape)}."
                )
            self._decode_forward_count += 1
            self._decode_forward_index_in_generation += 1
            if self.position_ids_history is None:
                self.position_ids_history = position_ids
            else:
                self.position_ids_history = torch.cat([self.position_ids_history, position_ids], dim=1)
            bsz, q_len = position_ids.shape
            cache_seqlens = torch.full(
                (bsz,),
                int(past_key_values_length),
                dtype=torch.long,
                device=position_ids.device,
            )
            cache_position = position_ids.detach().clone()
            # Fused attention consumes a logical pre-update cache_seqlens snapshot.
            # The hidden-store seq_lens is a physical append cursor and may be ahead
            # within the same decode step after earlier layers append the current token.
            self._decode_step_state = HSDecodeStepState(
                bsz=int(bsz),
                q_len=int(q_len),
                past_key_values_length=int(past_key_values_length),
                cache_seqlens=cache_seqlens,
                cache_position=cache_position,
                position_ids_history=self.position_ids_history,
            )
            self.begin_decode_step(past_key_values_length)
        else:
            self._prefill_forward_count += 1
            self.begin_prefill()
            self.position_ids_history = position_ids

    def on_model_forward_end(self, is_decoding_stage: bool):
        if self._active_forward_event is not None:
            phase, start_event, end_event = self._active_forward_event
            end_event.record(torch.cuda.current_stream())
            if phase == "decode":
                self._decode_forward_event_pairs.append((start_event, end_event))
            else:
                self._prefill_forward_event_pairs.append((start_event, end_event))
            self._active_forward_event = None
        if is_decoding_stage:
            self.end_decode_step()
        else:
            self.end_prefill()

    def capture_prefill_hidden(self, layer_idx: int, h_norm: torch.Tensor):
        if self.mode != "prefill":
            return
        self.store.append_prefill(layer_idx, h_norm)

    def append_current_hidden(self, layer_idx: int, h_cur_norm: torch.Tensor):
        if self.mode != "decode":
            return
        self.store.append_decode_token(layer_idx, h_cur_norm)

    def _issue_prefetch(self, layer_idx: int):
        """
        Async prefetch hidden states of the layer.
        """
        layer_idx = int(layer_idx)
        if not self.store.has_layer(layer_idx):
            return None
        with self._decode_restore_ticket_lock:
            if self.mode == "decode":
                restore_ticket = self._peek_restore_ticket(layer_idx)
                if restore_ticket is not None:
                    return restore_ticket.staged_restore
            if layer_idx in self.prefetched_restores:
                return self.prefetched_restores[layer_idx]

            if self.mode == "decode":
                step_state = self._require_decode_step_state()
                # Pass the CPU mirror: get_past_hiddens only uses this for CPU-side
                # bookkeeping, and the GPU tensor would force a device sync here on
                # every layer (see HSDecodeStepState.cache_seqlens_cpu).
                layer_past_hiddens = self.store.get_past_hiddens(
                    layer_idx,
                    cache_seqlens=step_state.cache_seqlens_cpu,
                )
            else:
                layer_past_hiddens = self.store.get_past_hiddens(layer_idx)
            if layer_past_hiddens is None:
                return None

            with nvtx_range(f"HS_PREFETCH_SUBMIT_L{int(layer_idx)}"):
                prefetched = self.staging.async_restore_and_decode(
                    layer_past_hiddens,
                    self.store.codec,
                )
            self.prefetched_restores[layer_idx] = prefetched
            return prefetched

    def _issue_decompress_for_next_step(self, layer_idx: int) -> None:
        """Pre-submit decompression for the first layer of the *next* decode step.

        Called from the last decoder layer's gate_proj hook so that layer 0's
        hidden-state decompression is already in flight by the time the next
        token's forward pass starts.  Only layer_idx==0 is meaningful here;
        other indices are silently ignored.

        The resulting StagedRestore is stashed in ``_layer0_next_step_restore``
        so that ``_clear_prefetched_restores()`` in ``end_decode_step()`` does not
        discard it, and ``begin_decode_step()`` can inject it back into
        ``prefetched_restores[0]`` at the start of the next step.

        Important: we must request cache_seqlens + 1 rather than the current
        step's cache_seqlens.  By the time this function is called (last layer's
        gate_proj), layer 0 has already run and appended the current decode
        token via append_current_hidden(0, ...).  The next step will have
        past_len = current + 1, so the restore buffer must accommodate that
        extra active-block entry.  Using the unmodified cache_seqlens would
        produce a buffer that is one entry too short, causing a length-mismatch
        error in _build_decode_context_from_restore().
        """
        if int(layer_idx) != 0:
            return
        if self._layer0_next_step_restore is not None:
            return
        if not self.store.has_layer(0):
            return

        with self._decode_restore_ticket_lock:
            step_state = self._require_decode_step_state()
            # cache_seqlens + 1 to include the active-block token that layer 0
            # appended earlier in this step.
            next_seqlens = step_state.cache_seqlens_cpu + 1
            layer_past_hiddens = self.store.get_past_hiddens(
                0,
                cache_seqlens=next_seqlens,
            )
            if layer_past_hiddens is None:
                return

            with nvtx_range("HS_NEXT_STEP_L0_PREFETCH_SUBMIT"):
                restore = self.staging.async_restore_and_decode(
                    layer_past_hiddens,
                    self.store.codec,
                )
            self._layer0_next_step_restore = restore

    def submit_restore_ticket(self, layer_idx: int) -> HSRestoreTicket:
        """Capture the prefetched restore state without synchronizing it yet."""
        if self.mode != "decode":
            raise RuntimeError("[HSOffload] submit_restore_ticket() is only valid during decode.")

        layer_idx = int(layer_idx)
        with self._decode_restore_ticket_lock:
            cached = self._peek_restore_ticket(layer_idx)
            if cached is not None:
                return cached

            prefetched = self.prefetched_restores.pop(layer_idx, None)
            if prefetched is None:
                prefetched = self._issue_prefetch(layer_idx)
            if prefetched is None:
                raise RuntimeError(f"[HSOffload] Prefetched tensor for Layer {layer_idx} is missing.")
            if prefetched.layer_idx != layer_idx:
                raise RuntimeError(
                    f"[HSOffload] Prefetched layer mismatch. Requested {layer_idx}, got {prefetched.layer_idx}."
                )

            ticket = HSRestoreTicket(
                layer_idx=layer_idx,
                step=int(self.decode_past_len),
                staged_restore=prefetched,
            )
            self._decode_restore_tickets[self._restore_ticket_key(layer_idx, ticket.step)] = ticket
            return ticket

    def wait_restore_ticket(self, restore_ticket: HSRestoreTicket) -> StagedRestore:
        """Synchronize a restore ticket onto the current compute stream once."""
        if restore_ticket.layer_idx != int(restore_ticket.staged_restore.layer_idx):
            raise RuntimeError(
                "[HSOffload] Restore ticket layer mismatch: "
                f"ticket={restore_ticket.layer_idx}, staged={restore_ticket.staged_restore.layer_idx}."
            )

        if not restore_ticket.synchronized:
            staged_restore = restore_ticket.staged_restore
            with nvtx_range(
                f"HS_RESTORE_SYNC_L{int(restore_ticket.layer_idx)}_S{int(staged_restore.slot_idx)}"
            ):
                self.staging.sync_compute_stream(staged_restore.slot_idx)
            if self._past_decompress_submit == "layer_restore":
                self._issue_prefetch(restore_ticket.layer_idx + 1)
            restore_ticket.synchronized = True

        restore_ticket.consumed = True
        with self._decode_restore_ticket_lock:
            self._decode_restore_tickets.pop(
                self._restore_ticket_key(restore_ticket.layer_idx, restore_ticket.step),
                None,
            )
        return restore_ticket.staged_restore

    def submit_next_layer_past_kv_prefetch(
            self,
            layer_idx: int,
            attn_module,
            bsz: int,
            q_len: int,
            position_ids,
            attention_mask,
            project_past_kv_fn=None,
            rope_apply_fn=None,
            positional_policy="none",
            compute_dtype=None,
        ) -> Optional[PastKVPrefetchTicket]:
        layer_idx = int(layer_idx)
        if not self._past_kv_prefetch_eligible(
            attn_module,
            q_len=int(q_len),
            project_past_kv_fn=project_past_kv_fn,
        ):
            self._decode_backend_stats["past_kv_prefetch_skip_count"] += 1
            return None
        if not self.store.has_layer(layer_idx):
            self._decode_backend_stats["past_kv_prefetch_skip_count"] += 1
            return None

        positional_policy = self._resolve_positional_policy(attn_module, positional_policy)
        if positional_policy == "rope" and rope_apply_fn is None:
            self._decode_backend_stats["past_kv_prefetch_skip_count"] += 1
            return None

        key = self._past_kv_prefetch_key(layer_idx)
        try:
            resident_live = self._phase1_past_kv_weights_live(attn_module)
            nonresident_fetchable = self._past_kv_nonresident_requested() and self._past_kv_weights_fetchable(attn_module)
            if self._past_kv_restore_async_submit_enabled():
                if resident_live:
                    return self._submit_past_kv_prefetch_async_restore(
                        layer_idx=layer_idx,
                        attn_module=attn_module,
                        bsz=bsz,
                        q_len=q_len,
                        position_ids=position_ids,
                        attention_mask=attention_mask,
                        project_past_kv_fn=project_past_kv_fn,
                        rope_apply_fn=rope_apply_fn,
                        positional_policy=positional_policy,
                        compute_dtype=compute_dtype,
                        weight_path="resident",
                    )
                if nonresident_fetchable:
                    return self._submit_past_kv_prefetch_async_restore(
                        layer_idx=layer_idx,
                        attn_module=attn_module,
                        bsz=bsz,
                        q_len=q_len,
                        position_ids=position_ids,
                        attention_mask=attention_mask,
                        project_past_kv_fn=project_past_kv_fn,
                        rope_apply_fn=rope_apply_fn,
                        positional_policy=positional_policy,
                        compute_dtype=compute_dtype,
                        weight_path="nonresident",
                    )
            if resident_live:
                return self._submit_resident_past_kv_prefetch(
                    layer_idx=layer_idx,
                    attn_module=attn_module,
                    bsz=bsz,
                    q_len=q_len,
                    position_ids=position_ids,
                    attention_mask=attention_mask,
                    project_past_kv_fn=project_past_kv_fn,
                    rope_apply_fn=rope_apply_fn,
                    positional_policy=positional_policy,
                    compute_dtype=compute_dtype,
                )
            if nonresident_fetchable:
                return self._submit_nonresident_past_kv_prefetch(
                    layer_idx=layer_idx,
                    attn_module=attn_module,
                    bsz=bsz,
                    q_len=q_len,
                    position_ids=position_ids,
                    attention_mask=attention_mask,
                    project_past_kv_fn=project_past_kv_fn,
                    rope_apply_fn=rope_apply_fn,
                    positional_policy=positional_policy,
                    compute_dtype=compute_dtype,
                )
            self._decode_backend_stats["past_kv_prefetch_skip_count"] += 1
            return None
        except Exception as exc:
            ticket = self._past_kv_prefetch_tickets.get(key)
            if ticket is not None:
                ticket.error = exc
                self._release_past_kv_ticket_resources(ticket)
            self._past_kv_prefetch_tickets.pop(key, None)
            self._decode_backend_stats["past_kv_prefetch_error_count"] += 1
            if os.environ.get("HS_PAST_KV_PREFETCH_STRICT", "0") == "1":
                raise
            if os.environ.get("HS_DECODE_PATH_VERBOSE", "0") == "1":
                print(f"[HSOffload] past-KV prefetch disabled for layer {layer_idx}: {exc}", flush=True)
            return None

    def _submit_restore_ticket_for_past_kv(self, layer_idx: int) -> Tuple[HSRestoreTicket, bool]:
        layer_idx = int(layer_idx)
        with self._decode_restore_ticket_lock:
            cached = self._peek_restore_ticket(layer_idx)
            if cached is not None:
                return cached, True
            return self.submit_restore_ticket(layer_idx), False

    def _submit_resident_restore_ticket_for_past_kv(self, layer_idx: int) -> HSRestoreTicket:
        restore_ticket, reused = self._submit_restore_ticket_for_past_kv(layer_idx)
        if reused:
            with nvtx_range(f"HS_RESIDENT_PAST_KV_REUSE_RESTORE_L{int(layer_idx)}"):
                self._decode_backend_stats["resident_past_kv_restore_reuse_count"] += 1
                hs_profiler.add_counter("resident_past_kv_restore_reuse_count")
        return restore_ticket

    def _get_or_create_past_kv_ticket(
            self,
            *,
            layer_idx: int,
            step: int,
            ready_event: torch.cuda.Event,
            producer_event: torch.cuda.Event,
            restore_ticket: HSRestoreTicket,
            past_lens: torch.Tensor,
            restored_past_len: int,
            positional_policy: str,
            stores_rotated_k: bool,
            stream,
        ) -> Tuple[PastKVPrefetchTicket, bool]:
        key = self._past_kv_prefetch_key(layer_idx, step)
        existing = self._past_kv_prefetch_tickets.get(key)
        if existing is not None and not existing.consumed:
            return existing, False

        ticket = PastKVPrefetchTicket(
            layer_idx=int(layer_idx),
            step=int(step),
            ready_event=ready_event,
            producer_event=producer_event,
            hidden_ticket=restore_ticket,
            past_lens=past_lens,
            restored_past_len=int(restored_past_len),
            positional_policy=positional_policy,
            stores_rotated_k=bool(stores_rotated_k),
            stream=stream,
        )
        self._past_kv_prefetch_tickets[key] = ticket
        return ticket, True

    def _get_or_create_pending_past_kv_ticket(
            self,
            *,
            layer_idx: int,
            step: int,
            producer_event: Optional[torch.cuda.Event],
            positional_policy: str,
        ) -> Tuple[PastKVPrefetchTicket, bool]:
        key = self._past_kv_prefetch_key(layer_idx, step)
        existing = self._past_kv_prefetch_tickets.get(key)
        if existing is not None and not existing.consumed:
            return existing, False
        ticket = PastKVPrefetchTicket(
            layer_idx=int(layer_idx),
            step=int(step),
            producer_event=producer_event,
            positional_policy=positional_policy,
            stores_rotated_k=(positional_policy == "rope"),
            stream=self.past_kv_prefetch_stream,
            host_enqueue_done=threading.Event(),
            restore_async_enqueued=True,
        )
        self._past_kv_prefetch_tickets[key] = ticket
        return ticket, True

    def _submit_past_kv_prefetch_async_restore(
            self,
            *,
            layer_idx: int,
            attn_module,
            bsz: int,
            q_len: int,
            position_ids,
            attention_mask,
            project_past_kv_fn=None,
            rope_apply_fn=None,
            positional_policy="none",
            compute_dtype=None,
            weight_path: str,
        ) -> Optional[PastKVPrefetchTicket]:
        layer_idx = int(layer_idx)
        submit_start = time.perf_counter()
        with nvtx_range(f"HS_PAST_KV_PREFETCH_SUBMIT_L{layer_idx}"):
            with nvtx_range(f"HS_PAST_KV_RESTORE_ASYNC_SUBMIT_L{layer_idx}"):
                with nvtx_range(f"HS_PAST_KV_RESTORE_ASYNC_TICKET_L{layer_idx}"):
                    key = self._past_kv_prefetch_key(layer_idx)
                    existing = self._past_kv_prefetch_tickets.get(key)
                    if existing is not None and not existing.consumed:
                        return existing

                    step_state = self._require_decode_step_state()
                    decode_request = HSDecodeRequest(
                        bsz=int(bsz),
                        q_len=int(q_len),
                        position_ids=position_ids,
                        attention_mask=attention_mask,
                        output_attentions=False,
                        cache_seqlens=step_state.cache_seqlens,
                        cache_position=step_state.cache_position,
                        past_key_values_length=step_state.past_key_values_length,
                    )
                    current_stream = torch.cuda.current_stream()
                    producer_event = torch.cuda.Event()
                    producer_event.record(current_stream)
                    ticket, created = self._get_or_create_pending_past_kv_ticket(
                        layer_idx=layer_idx,
                        step=int(self.decode_past_len),
                        producer_event=producer_event,
                        positional_policy=positional_policy,
                    )
                    if not created:
                        return ticket

                with nvtx_range(f"HS_PAST_KV_RESTORE_ASYNC_QUEUE_L{layer_idx}"):
                    executor = self._get_past_kv_restore_executor()
                    ticket.restore_async_future = executor.submit(
                        self._past_kv_restore_submit_worker_job,
                        ticket=ticket,
                        layer_idx=layer_idx,
                        attn_ref=weakref.ref(attn_module),
                        decode_request=decode_request,
                        project_past_kv_fn=project_past_kv_fn,
                        rope_apply_fn=rope_apply_fn,
                        positional_policy=positional_policy,
                        compute_dtype=compute_dtype,
                        step_state=step_state,
                        q_len=int(q_len),
                        weight_path=str(weight_path),
                    )
                    queue_depth = self._past_kv_restore_queue_depth()
                    self._decode_backend_stats["past_kv_restore_async_queue_depth_peak"] = max(
                        int(self._decode_backend_stats.get("past_kv_restore_async_queue_depth_peak", 0)),
                        int(queue_depth),
                    )

        self._decode_backend_stats["past_kv_restore_async_submit_count"] += 1
        self._decode_backend_stats["past_kv_prefetch_submit_count"] += 1
        self._decode_backend_stats["past_kv_restore_async_submit_time_s"] += time.perf_counter() - submit_start
        hs_profiler.add_counter("past_kv_restore_async_submit_count")
        hs_profiler.add_counter("past_kv_prefetch_submit_count")
        return ticket

    def _past_kv_restore_submit_worker_job(
            self,
            *,
            ticket: PastKVPrefetchTicket,
            layer_idx: int,
            attn_ref,
            decode_request: HSDecodeRequest,
            project_past_kv_fn=None,
            rope_apply_fn=None,
            positional_policy="none",
            compute_dtype=None,
            step_state: HSDecodeStepState,
            q_len: int,
            weight_path: str,
        ) -> None:
        layer_idx = int(layer_idx)
        host_enqueue_done = getattr(ticket, "host_enqueue_done", None)
        if host_enqueue_done is None:
            host_enqueue_done = threading.Event()
            ticket.host_enqueue_done = host_enqueue_done
        wkv_ticket = None
        try:
            with nvtx_range(f"HS_RESTORE_WORKER_JOB_L{layer_idx}"):
                self._decode_backend_stats["past_kv_restore_worker_job_count"] += 1
                hs_profiler.add_counter("past_kv_restore_worker_job_count")
                if ticket.cancelled:
                    return
                attn_module = attn_ref() if callable(attn_ref) else None
                if attn_module is None:
                    raise RuntimeError(f"[HSOffload] attention module for async restore layer {layer_idx} is gone.")

                device_tensor = getattr(decode_request, "position_ids", None)
                if not (torch.is_tensor(device_tensor) and device_tensor.is_cuda):
                    device_tensor = getattr(decode_request, "cache_seqlens", None)
                if torch.is_tensor(device_tensor) and device_tensor.is_cuda:
                    torch.cuda.set_device(device_tensor.device)

                issue_start = time.perf_counter()
                with self._decode_restore_ticket_lock:
                    cached = self._peek_restore_ticket(layer_idx)
                    if cached is not None:
                        with nvtx_range(f"HS_RESTORE_WORKER_REUSE_RESTORE_L{layer_idx}"):
                            restore_ticket = cached
                            self._decode_backend_stats["past_kv_restore_worker_reuse_restore_count"] += 1
                            hs_profiler.add_counter("past_kv_restore_worker_reuse_restore_count")
                    else:
                        with nvtx_range(f"HS_RESTORE_WORKER_ISSUE_RESTORE_L{layer_idx}"):
                            restore_ticket = self.submit_restore_ticket(layer_idx)
                            self._decode_backend_stats["past_kv_restore_worker_issue_restore_count"] += 1
                            hs_profiler.add_counter("past_kv_restore_worker_issue_restore_count")
                self._decode_backend_stats["past_kv_restore_worker_issue_time_s"] += time.perf_counter() - issue_start

                if ticket.cancelled:
                    return

                with nvtx_range(f"HS_RESTORE_WORKER_BUILD_CONTEXT_L{layer_idx}"):
                    restored = restore_ticket.staged_restore
                    context = self._build_decode_context_from_restore(
                        attn_module=attn_module,
                        decode_request=decode_request,
                        restored=restored,
                    )
                    h_gpu_past = context.h_gpu_past
                    if h_gpu_past is None:
                        self._decode_backend_stats["past_kv_prefetch_skip_count"] += 1
                        return
                    if getattr(h_gpu_past, "is_cuda", False):
                        torch.cuda.set_device(h_gpu_past.device)
                    past_len = int(context.restored_past_len)
                    target_dtype = compute_dtype or h_gpu_past.dtype
                    ticket.ready_event = torch.cuda.Event()
                    ticket.hidden_ticket = restore_ticket
                    ticket.past_lens = context.past_lens
                    ticket.restored_past_len = past_len
                    ticket.positional_policy = positional_policy
                    ticket.stores_rotated_k = positional_policy == "rope"
                    ticket.stream = self.past_kv_prefetch_stream

                if ticket.cancelled:
                    return

                if weight_path == "resident":
                    with nvtx_range(f"HS_RESTORE_WORKER_ATTACH_RESIDENT_L{layer_idx}"):
                        self._decode_backend_stats["past_kv_restore_worker_attach_resident_count"] += 1
                        hs_profiler.add_counter("past_kv_restore_worker_attach_resident_count")
                        self._attach_resident_past_kv_projection_continuation(
                            ticket=ticket,
                            attn_module=attn_module,
                            h_gpu_past=h_gpu_past,
                            past_len=past_len,
                            target_dtype=target_dtype,
                            project_past_kv_fn=project_past_kv_fn,
                            rope_apply_fn=rope_apply_fn,
                            positional_policy=positional_policy,
                            step_state=step_state,
                            q_len=int(q_len),
                        )
                elif weight_path == "nonresident":
                    submit_wkv = getattr(attn_module, "_hs_submit_kv_weight_prefetch", None)
                    if not callable(submit_wkv):
                        raise RuntimeError("[HSOffload] non-resident async restore has no Wk/Wv submit function.")
                    with nvtx_range(f"HS_RESTORE_WORKER_ATTACH_NONRESIDENT_L{layer_idx}"):
                        self._decode_backend_stats["past_kv_restore_worker_attach_nonresident_count"] += 1
                        hs_profiler.add_counter("past_kv_restore_worker_attach_nonresident_count")
                        with nvtx_range(f"HS_RESTORE_WORKER_SUBMIT_WKV_L{layer_idx}"):
                            self._nonresident_wkv_submit_and_enqueue_job(
                                ticket=ticket,
                                attn_module=attn_module,
                                h_gpu_past=h_gpu_past,
                                past_len=past_len,
                                target_dtype=target_dtype,
                                project_past_kv_fn=project_past_kv_fn,
                                rope_apply_fn=rope_apply_fn,
                                positional_policy=positional_policy,
                                step_state=step_state,
                                q_len=int(q_len),
                                submit_wkv=submit_wkv,
                            )
                else:
                    raise RuntimeError(f"[HSOffload] unsupported async restore past-KV weight path: {weight_path!r}.")
        except BaseException as exc:
            ticket.error = exc
            self._decode_backend_stats["past_kv_restore_worker_error_count"] += 1
            hs_profiler.add_counter("past_kv_restore_worker_error_count")
            if wkv_ticket is not None:
                self._release_weight_prefetch_ticket(wkv_ticket)
            with nvtx_range(f"HS_RESTORE_WORKER_ERROR_L{layer_idx}"):
                pass
        finally:
            with nvtx_range(f"HS_RESTORE_WORKER_ENQUEUE_DONE_L{layer_idx}"):
                host_enqueue_done.set()

    def _submit_resident_past_kv_prefetch(
            self,
            *,
            layer_idx: int,
            attn_module,
            bsz: int,
            q_len: int,
            position_ids,
            attention_mask,
            project_past_kv_fn=None,
            rope_apply_fn=None,
            positional_policy="none",
            compute_dtype=None,
        ) -> Optional[PastKVPrefetchTicket]:
        layer_idx = int(layer_idx)
        key = self._past_kv_prefetch_key(layer_idx)

        with nvtx_range(f"HS_PAST_KV_PREFETCH_SUBMIT_L{layer_idx}"):
            with nvtx_range(f"HS_PAST_KV_SUBMIT_CPU_L{layer_idx}"):
                with nvtx_range(f"HS_PAST_KV_LOOKUP_TICKET_L{layer_idx}"):
                    existing = self._past_kv_prefetch_tickets.get(key)
                if existing is not None and not existing.consumed:
                    return existing

                step_state = self._require_decode_step_state()
                decode_request = HSDecodeRequest(
                    bsz=int(bsz),
                    q_len=int(q_len),
                    position_ids=position_ids,
                    attention_mask=attention_mask,
                    output_attentions=False,
                    cache_seqlens=step_state.cache_seqlens,
                    cache_position=step_state.cache_position,
                    past_key_values_length=step_state.past_key_values_length,
                )

                with nvtx_range(f"HS_PAST_KV_ISSUE_RESTORE_L{layer_idx}"):
                    restore_ticket = self._submit_resident_restore_ticket_for_past_kv(layer_idx)
                restored = restore_ticket.staged_restore
                context = self._build_decode_context_from_restore(
                    attn_module=attn_module,
                    decode_request=decode_request,
                    restored=restored,
                )
                h_gpu_past = context.h_gpu_past
                if h_gpu_past is None:
                    self._decode_backend_stats["past_kv_prefetch_skip_count"] += 1
                    return None

                past_len = int(context.restored_past_len)
                target_dtype = compute_dtype or h_gpu_past.dtype
                device = h_gpu_past.device
                with nvtx_range(f"HS_PAST_KV_CREATE_EVENTS_L{layer_idx}"):
                    current_stream = torch.cuda.current_stream(device=device)
                    producer_event = self._acquire_pooled_event()
                    producer_event.record(current_stream)
                    ready_event = self._acquire_pooled_event()

                ticket, created = self._get_or_create_past_kv_ticket(
                    layer_idx=layer_idx,
                    step=int(self.decode_past_len),
                    ready_event=ready_event,
                    producer_event=producer_event,
                    restore_ticket=restore_ticket,
                    past_lens=context.past_lens,
                    restored_past_len=past_len,
                    positional_policy=positional_policy,
                    stores_rotated_k=(positional_policy == "rope"),
                    stream=self.past_kv_prefetch_stream,
                )
                if not created:
                    return ticket

            self._attach_resident_past_kv_projection_continuation(
                ticket=ticket,
                attn_module=attn_module,
                h_gpu_past=h_gpu_past,
                past_len=past_len,
                target_dtype=target_dtype,
                project_past_kv_fn=project_past_kv_fn,
                rope_apply_fn=rope_apply_fn,
                positional_policy=positional_policy,
                step_state=step_state,
                q_len=int(q_len),
            )

        self._decode_backend_stats["past_kv_prefetch_submit_count"] += 1
        hs_profiler.add_counter("past_kv_prefetch_submit_count")
        return ticket

    def submit_next_layer_hidden_decompress(
            self,
            *,
            layer_idx: int,
            attn_module,
            bsz: int,
            q_len: int,
            position_ids,
            attention_mask,
            project_past_kv_fn=None,
            rope_apply_fn=None,
            positional_policy="none",
            compute_dtype=None,
        ) -> Optional[PastKVPrefetchTicket]:
        """Issue next layer's hidden-state decompression only, stashing the
        kv-projection stage's kwargs on the ticket for
        submit_next_layer_kv_projection() to consume later. Mirrors
        _submit_resident_past_kv_prefetch() up to (not including) the call to
        _attach_resident_past_kv_projection_continuation(), so the two stages can
        be submitted from different module boundaries (e.g. decompress before
        gate_proj, project before down_proj) instead of back-to-back at a single
        call site -- this lets the GPU work spread across more than one weight-fetch
        wait window instead of relying on down_proj's wait alone.
        """
        layer_idx = int(layer_idx)
        key = self._past_kv_prefetch_key(layer_idx)

        with nvtx_range(f"HS_NEXT_LAYER_DECOMPRESS_SUBMIT_L{layer_idx}"):
            with nvtx_range(f"HS_PAST_KV_LOOKUP_TICKET_L{layer_idx}"):
                existing = self._past_kv_prefetch_tickets.get(key)
            if existing is not None and not existing.consumed:
                return existing

            step_state = self._require_decode_step_state()
            decode_request = HSDecodeRequest(
                bsz=int(bsz),
                q_len=int(q_len),
                position_ids=position_ids,
                attention_mask=attention_mask,
                output_attentions=False,
                cache_seqlens=step_state.cache_seqlens,
                cache_position=step_state.cache_position,
                past_key_values_length=step_state.past_key_values_length,
            )

            with nvtx_range(f"HS_PAST_KV_ISSUE_RESTORE_L{layer_idx}"):
                restore_ticket = self._submit_resident_restore_ticket_for_past_kv(layer_idx)
            restored = restore_ticket.staged_restore
            context = self._build_decode_context_from_restore(
                attn_module=attn_module,
                decode_request=decode_request,
                restored=restored,
            )
            h_gpu_past = context.h_gpu_past
            if h_gpu_past is None:
                self._decode_backend_stats["past_kv_prefetch_skip_count"] += 1
                return None

            past_len = int(context.restored_past_len)
            target_dtype = compute_dtype or h_gpu_past.dtype
            device = h_gpu_past.device
            with nvtx_range(f"HS_PAST_KV_CREATE_EVENTS_L{layer_idx}"):
                current_stream = torch.cuda.current_stream(device=device)
                producer_event = self._acquire_pooled_event()
                producer_event.record(current_stream)
                ready_event = self._acquire_pooled_event()

            ticket, created = self._get_or_create_past_kv_ticket(
                layer_idx=layer_idx,
                step=int(self.decode_past_len),
                ready_event=ready_event,
                producer_event=producer_event,
                restore_ticket=restore_ticket,
                past_lens=context.past_lens,
                restored_past_len=past_len,
                positional_policy=positional_policy,
                stores_rotated_k=(positional_policy == "rope"),
                stream=self.past_kv_prefetch_stream,
            )
            if not created:
                return ticket

            ticket.pending_projection_kwargs = dict(
                attn_module=attn_module,
                h_gpu_past=h_gpu_past,
                past_len=past_len,
                target_dtype=target_dtype,
                project_past_kv_fn=project_past_kv_fn,
                rope_apply_fn=rope_apply_fn,
                positional_policy=positional_policy,
                step_state=step_state,
                q_len=int(q_len),
            )

        self._decode_backend_stats["past_kv_prefetch_submit_count"] += 1
        hs_profiler.add_counter("past_kv_prefetch_submit_count")
        return ticket

    def submit_next_layer_kv_projection(self, *, layer_idx: int) -> Optional[PastKVPrefetchTicket]:
        """Attach the kv-projection continuation for a ticket previously created by
        submit_next_layer_hidden_decompress(). No-ops if no pending ticket/kwargs
        are found (e.g. the decompress stage was skipped, or this ticket was
        already fully attached/consumed).
        """
        layer_idx = int(layer_idx)
        ticket = self._peek_past_kv_prefetch_ticket(layer_idx)
        if ticket is None or ticket.pending_projection_kwargs is None:
            return ticket
        kwargs = ticket.pending_projection_kwargs
        ticket.pending_projection_kwargs = None
        with nvtx_range(f"HS_NEXT_LAYER_PROJECT_SUBMIT_L{layer_idx}"):
            self._attach_resident_past_kv_projection_continuation(ticket=ticket, **kwargs)
        return ticket

    def _attach_resident_past_kv_projection_continuation(
            self,
            *,
            ticket: PastKVPrefetchTicket,
            attn_module,
            h_gpu_past: torch.Tensor,
            past_len: int,
            target_dtype,
            project_past_kv_fn=None,
            rope_apply_fn=None,
            positional_policy="none",
            step_state: HSDecodeStepState,
            q_len: int,
        ) -> PastKVPrefetchTicket:
        layer_idx = int(ticket.layer_idx)
        slot_idx = int(ticket.hidden_ticket.staged_restore.slot_idx)
        stream = self.past_kv_prefetch_stream
        restore_ready_event = self.staging.slots[slot_idx].ready_event

        with nvtx_range(f"HS_RESIDENT_PAST_KV_CONTINUATION_ATTACH_L{layer_idx}"):
            if ticket.projection_enqueued:
                return ticket
            ticket.stream = stream
            ticket.projection_enqueued = True
            self._decode_backend_stats["resident_past_kv_continuation_attach_count"] += 1
            hs_profiler.add_counter("resident_past_kv_continuation_attach_count")

        with torch.cuda.stream(stream):
            with nvtx_range(f"HS_PAST_KV_ENQUEUE_STREAM_WORK_L{layer_idx}"):
                if ticket.producer_event is not None:
                    stream.wait_event(ticket.producer_event)
            with nvtx_range(f"HS_PAST_KV_RESTORE_WAIT_ASYNC_L{layer_idx}"):
                with nvtx_range(f"HS_RESIDENT_PAST_KV_WAIT_RESTORE_L{layer_idx}"):
                    stream.wait_event(restore_ready_event)
            h_gpu_past.record_stream(stream)
            project_events = self._timing_pair()
            self._record_start(project_events, stream)
            with nvtx_range(f"HS_PAST_KV_PROJECT_ASYNC_L{layer_idx}"):
                with nvtx_range(f"HS_RESIDENT_PAST_KV_PROJECT_L{layer_idx}"):
                    k_past, v_past = self._enqueue_resident_past_kv_projection(
                        ticket=ticket,
                        attn_module=attn_module,
                        h_gpu_past=h_gpu_past,
                        past_len=past_len,
                        target_dtype=target_dtype,
                        project_past_kv_fn=project_past_kv_fn,
                        rope_apply_fn=rope_apply_fn,
                        positional_policy=positional_policy,
                        step_state=step_state,
                        q_len=int(q_len),
                    )
            self._record_end(project_events, stream, self._past_kv_prefetch_project_event_pairs)
            with nvtx_range(f"HS_PAST_KV_READY_L{layer_idx}"):
                with nvtx_range(f"HS_RESIDENT_PAST_KV_READY_L{layer_idx}"):
                    ticket.ready_event.record(stream)

        ticket.key_states = k_past
        ticket.value_states = v_past
        self.staging.mark_slot_consumer_event(slot_idx, ticket.ready_event)
        self._decode_backend_stats["resident_past_kv_projection_enqueue_count"] += 1
        self._decode_backend_stats["resident_past_kv_ready_count"] += 1
        hs_profiler.add_counter("resident_past_kv_projection_enqueue_count")
        hs_profiler.add_counter("resident_past_kv_ready_count")
        return ticket

    def _enqueue_resident_past_kv_projection(
            self,
            *,
            ticket: PastKVPrefetchTicket,
            attn_module,
            h_gpu_past: torch.Tensor,
            past_len: int,
            target_dtype,
            project_past_kv_fn=None,
            rope_apply_fn=None,
            positional_policy="none",
            step_state: HSDecodeStepState,
            q_len: int,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
        layer_idx = int(ticket.layer_idx)
        with nvtx_range(f"HS_PAST_KV_MATERIALIZE_W_L{layer_idx}"):
            materialized_kv = self._materialize_past_kv_projection_params(attn_module)
            ticket.lease = materialized_kv
        k_past, v_past = self._project_past_kv_for_decode(
            attn_module=attn_module,
            h_gpu_past=h_gpu_past,
            past_len=int(past_len),
            target_dtype=target_dtype,
            project_past_kv_fn=project_past_kv_fn,
            materialized_kv=materialized_kv,
            chunk_tokens=self._past_kv_chunk_tokens(),
            nvtx_layer_idx=layer_idx,
        )
        if positional_policy == "rope" and int(past_len) > 0:
            with nvtx_range(f"HS_PAST_KV_ROPE_ENQUEUE_L{layer_idx}"):
                if rope_apply_fn is None:
                    raise RuntimeError("[HSOffload] LLaMA past-KV prefetch requested RoPE but no rope_apply_fn was supplied.")
                if self.position_ids_history is None or self.position_ids_history.size(1) < int(past_len):
                    raise RuntimeError(
                        f"[HSOffload] position_ids_history is shorter than restored past_len: "
                        f"{0 if self.position_ids_history is None else self.position_ids_history.size(1)} < {int(past_len)}."
                    )
                rope_seq_len = max(int(step_state.kv_seq_len), int(past_len) + int(q_len))
                cos, sin, _, _ = self._get_cached_rope(
                    attn_module,
                    rope_seq_len,
                    v_past.device,
                    v_past.dtype,
                )
                past_position_ids = self.position_ids_history[:, :int(past_len)].to(device=k_past.device)
                # Resident past-KV continuation stores RoPE-rotated past K plus
                # past V. The current-token Q/K still follow the normal attention
                # path, and consume skips re-rotating this prefetched past K.
                _, k_past = rope_apply_fn(k_past, k_past, cos, sin, past_position_ids)
        return k_past, v_past

    def _submit_nonresident_past_kv_prefetch(
            self,
            *,
            layer_idx: int,
            attn_module,
            bsz: int,
            q_len: int,
            position_ids,
            attention_mask,
            project_past_kv_fn=None,
            rope_apply_fn=None,
            positional_policy="none",
            compute_dtype=None,
        ) -> Optional[PastKVPrefetchTicket]:
        layer_idx = int(layer_idx)
        key = self._past_kv_prefetch_key(layer_idx)

        with nvtx_range(f"HS_PAST_KV_PREFETCH_SUBMIT_L{layer_idx}"):
            with nvtx_range(f"HS_PAST_KV_SUBMIT_CPU_L{layer_idx}"):
                with nvtx_range(f"HS_PAST_KV_LOOKUP_TICKET_L{layer_idx}"):
                    existing = self._past_kv_prefetch_tickets.get(key)
                if existing is not None and not existing.consumed:
                    return existing

                step_state = self._require_decode_step_state()
                decode_request = HSDecodeRequest(
                    bsz=int(bsz),
                    q_len=int(q_len),
                    position_ids=position_ids,
                    attention_mask=attention_mask,
                    output_attentions=False,
                    cache_seqlens=step_state.cache_seqlens,
                    cache_position=step_state.cache_position,
                    past_key_values_length=step_state.past_key_values_length,
                )

                with nvtx_range(f"HS_PAST_KV_ISSUE_RESTORE_L{layer_idx}"):
                    restore_ticket = self._submit_resident_restore_ticket_for_past_kv(layer_idx)
                submit_wkv = getattr(attn_module, "_hs_submit_kv_weight_prefetch", None)
                if not callable(submit_wkv):
                    self._decode_backend_stats["past_kv_prefetch_skip_count"] += 1
                    return None

                restored = restore_ticket.staged_restore
                context = self._build_decode_context_from_restore(
                    attn_module=attn_module,
                    decode_request=decode_request,
                    restored=restored,
                )
                h_gpu_past = context.h_gpu_past
                if h_gpu_past is None:
                    self._decode_backend_stats["past_kv_prefetch_skip_count"] += 1
                    return None

                past_len = int(context.restored_past_len)
                target_dtype = compute_dtype or h_gpu_past.dtype
                device = h_gpu_past.device
                with nvtx_range(f"HS_PAST_KV_CREATE_EVENTS_L{layer_idx}"):
                    current_stream = torch.cuda.current_stream(device=device)
                    producer_event = self._acquire_pooled_event()
                    producer_event.record(current_stream)
                    ready_event = self._acquire_pooled_event()

                ticket, created = self._get_or_create_past_kv_ticket(
                    layer_idx=layer_idx,
                    step=int(self.decode_past_len),
                    ready_event=ready_event,
                    producer_event=producer_event,
                    restore_ticket=restore_ticket,
                    past_lens=context.past_lens,
                    restored_past_len=past_len,
                    positional_policy=positional_policy,
                    stores_rotated_k=(positional_policy == "rope"),
                    stream=self.past_kv_prefetch_stream,
                )
                if not created:
                    return ticket
                ticket.host_enqueue_done = threading.Event()

                job_kwargs = dict(
                    ticket=ticket,
                    attn_module=attn_module,
                    h_gpu_past=h_gpu_past,
                    past_len=past_len,
                    target_dtype=target_dtype,
                    project_past_kv_fn=project_past_kv_fn,
                    rope_apply_fn=rope_apply_fn,
                    positional_policy=positional_policy,
                    step_state=step_state,
                    q_len=int(q_len),
                    submit_wkv=submit_wkv,
                )
                if self._nonresident_wkv_async_submit_enabled():
                    with nvtx_range(f"HS_NONRESIDENT_WKV_WORKER_SUBMIT_L{layer_idx}"):
                        ticket.async_submit_future = self._get_nonresident_wkv_executor().submit(
                            self._nonresident_wkv_submit_and_enqueue_job,
                            **job_kwargs,
                        )
                else:
                    self._nonresident_wkv_submit_and_enqueue_job(**job_kwargs)

        self._decode_backend_stats["past_kv_prefetch_submit_count"] += 1
        hs_profiler.add_counter("past_kv_prefetch_submit_count")
        return ticket

    def _release_weight_prefetch_ticket(self, wkv_ticket) -> None:
        if hasattr(wkv_ticket, "release"):
            wkv_ticket.release()

    def _record_nonresident_wkv_submit_stats(self, wkv_ticket, elapsed_s: float) -> None:
        self._decode_backend_stats["nonresident_past_kv_weight_prefetch_submit_count"] += 1
        hs_profiler.add_counter("nonresident_past_kv_weight_prefetch_submit_count")
        submit_duration = float(getattr(wkv_ticket, "submit_duration_s", 0.0) or elapsed_s or 0.0)
        self._decode_backend_stats["wkv_prefetch_submit_duration"] += submit_duration
        if bool(getattr(wkv_ticket, "available_fastpath", False)):
            self._decode_backend_stats["wkv_prefetch_available_fastpath_count"] += 1
            hs_profiler.add_counter("wkv_prefetch_available_fastpath_count")
        if bool(getattr(wkv_ticket, "inflight_reuse", False)):
            self._decode_backend_stats["wkv_prefetch_inflight_reuse_count"] += 1
            hs_profiler.add_counter("wkv_prefetch_inflight_reuse_count")
        if bool(getattr(wkv_ticket, "not_available_fetch", False)):
            self._decode_backend_stats["wkv_prefetch_not_available_fetch_count"] += 1
            hs_profiler.add_counter("wkv_prefetch_not_available_fetch_count")
        host_wait_submits = int(getattr(wkv_ticket, "host_wait_submit_count", 0) or 0)
        if host_wait_submits:
            self._decode_backend_stats["wkv_prefetch_host_wait_submit_count"] += host_wait_submits
            hs_profiler.add_counter("wkv_prefetch_host_wait_submit_count", host_wait_submits)

    def _nonresident_wkv_submit_and_enqueue_job(
            self,
            *,
            ticket: PastKVPrefetchTicket,
            attn_module,
            h_gpu_past: torch.Tensor,
            past_len: int,
            target_dtype,
            project_past_kv_fn=None,
            rope_apply_fn=None,
            positional_policy="none",
            step_state: HSDecodeStepState,
            q_len: int,
            submit_wkv=None,
        ) -> None:
        layer_idx = int(ticket.layer_idx)
        wkv_ticket = None
        attached = False
        try:
            if ticket.cancelled:
                return
            if not callable(submit_wkv):
                raise RuntimeError("[HSOffload] non-resident past-KV prefetch has no Wk/Wv submit function.")
            if getattr(h_gpu_past, "is_cuda", False):
                torch.cuda.set_device(h_gpu_past.device)
            submit_start = time.perf_counter()
            with nvtx_range(f"HS_WKV_PREFETCH_SUBMIT_L{layer_idx}"):
                wkv_ticket = submit_wkv()
            submit_elapsed = time.perf_counter() - submit_start
            if wkv_ticket is None or getattr(wkv_ticket, "ready_event", None) is None:
                raise RuntimeError("[HSOffload] non-resident Wk/Wv prefetch did not return a ready-event ticket.")
            ticket.lease = wkv_ticket
            self._record_nonresident_wkv_submit_stats(wkv_ticket, submit_elapsed)
            attached = True
            self._attach_nonresident_past_kv_projection_continuation(
                ticket=ticket,
                attn_module=attn_module,
                h_gpu_past=h_gpu_past,
                past_len=past_len,
                target_dtype=target_dtype,
                project_past_kv_fn=project_past_kv_fn,
                rope_apply_fn=rope_apply_fn,
                positional_policy=positional_policy,
                step_state=step_state,
                q_len=int(q_len),
                wkv_ticket=wkv_ticket,
            )
        except BaseException as exc:
            ticket.error = exc
            if wkv_ticket is not None and not bool(getattr(ticket, "lease_release_scheduled", False)):
                self._release_weight_prefetch_ticket(wkv_ticket)
        finally:
            if not attached:
                enqueue_done = getattr(ticket, "host_enqueue_done", None)
                if enqueue_done is not None:
                    enqueue_done.set()

    def _attach_nonresident_past_kv_projection_continuation(
            self,
            *,
            ticket: PastKVPrefetchTicket,
            attn_module,
            h_gpu_past: torch.Tensor,
            past_len: int,
            target_dtype,
            project_past_kv_fn=None,
            rope_apply_fn=None,
            positional_policy="none",
            step_state: HSDecodeStepState,
            q_len: int,
            wkv_ticket=None,
        ) -> PastKVPrefetchTicket:
        layer_idx = int(ticket.layer_idx)
        slot_idx = int(ticket.hidden_ticket.staged_restore.slot_idx)
        stream = self.past_kv_prefetch_stream
        restore_ready_event = self.staging.slots[slot_idx].ready_event
        wkv_ready_event = getattr(wkv_ticket, "ready_event", None)
        host_enqueue_done = getattr(ticket, "host_enqueue_done", None)
        if host_enqueue_done is None:
            host_enqueue_done = threading.Event()
            ticket.host_enqueue_done = host_enqueue_done

        with nvtx_range(f"HS_NONRESIDENT_PAST_KV_CONTINUATION_ATTACH_L{layer_idx}"):
            if ticket.projection_enqueued:
                host_enqueue_done.set()
                return ticket
            ticket.lease = wkv_ticket
            ticket.stream = stream
            ticket.projection_enqueued = True
            self._decode_backend_stats["nonresident_past_kv_continuation_attach_count"] += 1
            hs_profiler.add_counter("nonresident_past_kv_continuation_attach_count")

        try:
            wait_start = time.perf_counter()
            with nvtx_range(f"HS_NONRES_ENQUEUE_WAIT_WKV_THREAD_L{layer_idx}"):
                if hasattr(wkv_ticket, "wait_host"):
                    wkv_ticket.wait_host()
            self._decode_backend_stats["nonres_enqueue_wait_wkv_thread_duration"] += time.perf_counter() - wait_start
            if getattr(wkv_ticket, "error", None) is not None:
                raise wkv_ticket.error
            if ticket.cancelled:
                self._release_weight_prefetch_ticket(wkv_ticket)
                ticket.lease = None
                return ticket

            with torch.cuda.stream(stream):
                with nvtx_range(f"HS_PAST_KV_ENQUEUE_STREAM_WORK_L{layer_idx}"):
                    with nvtx_range(f"HS_NONRES_ENQUEUE_STREAM_OPS_L{layer_idx}"):
                        with nvtx_range(f"HS_NONRES_ENQUEUE_WAIT_EVENTS_L{layer_idx}"):
                            if ticket.producer_event is not None:
                                stream.wait_event(ticket.producer_event)
                            with nvtx_range(f"HS_PAST_KV_RESTORE_WAIT_ASYNC_L{layer_idx}"):
                                with nvtx_range(f"HS_NONRESIDENT_PAST_KV_WAIT_RESTORE_L{layer_idx}"):
                                    stream.wait_event(restore_ready_event)
                            with nvtx_range(f"HS_NONRESIDENT_PAST_KV_WAIT_WKV_L{layer_idx}"):
                                if wkv_ready_event is not None:
                                    stream.wait_event(wkv_ready_event)
                        h_gpu_past.record_stream(stream)

                        project_events = self._timing_pair()
                        self._record_start(project_events, stream)
                        with nvtx_range(f"HS_PAST_KV_PROJECT_ASYNC_L{layer_idx}"):
                            with nvtx_range(f"HS_NONRES_ENQUEUE_PROJECTION_OPS_L{layer_idx}"):
                                with nvtx_range(f"HS_NONRESIDENT_PAST_KV_PROJECT_L{layer_idx}"):
                                    k_past, v_past = self._enqueue_nonresident_past_kv_projection(
                                        ticket=ticket,
                                        attn_module=attn_module,
                                        h_gpu_past=h_gpu_past,
                                        past_len=past_len,
                                        target_dtype=target_dtype,
                                        project_past_kv_fn=project_past_kv_fn,
                                        rope_apply_fn=rope_apply_fn,
                                        positional_policy=positional_policy,
                                        step_state=step_state,
                                        q_len=int(q_len),
                                    )
                        self._record_end(project_events, stream, self._past_kv_prefetch_project_event_pairs)
                        with nvtx_range(f"HS_PAST_KV_READY_L{layer_idx}"):
                            with nvtx_range(f"HS_NONRESIDENT_PAST_KV_READY_L{layer_idx}"):
                                ticket.ready_event.record(stream)

            ticket.key_states = k_past
            ticket.value_states = v_past
            self.staging.mark_slot_consumer_event(slot_idx, ticket.ready_event)
            self._schedule_past_kv_ticket_release_after_ready(ticket)
            self._decode_backend_stats["nonresident_past_kv_projection_enqueue_count"] += 1
            self._decode_backend_stats["nonresident_past_kv_ready_count"] += 1
            hs_profiler.add_counter("nonresident_past_kv_projection_enqueue_count")
            hs_profiler.add_counter("nonresident_past_kv_ready_count")
        except BaseException as exc:
            ticket.error = exc
            if wkv_ticket is not None and not bool(getattr(ticket, "lease_release_scheduled", False)):
                self._release_weight_prefetch_ticket(wkv_ticket)
                ticket.lease = None
        finally:
            host_enqueue_done.set()
        return ticket

    def _enqueue_nonresident_past_kv_projection(
            self,
            *,
            ticket: PastKVPrefetchTicket,
            attn_module,
            h_gpu_past: torch.Tensor,
            past_len: int,
            target_dtype,
            project_past_kv_fn=None,
            rope_apply_fn=None,
            positional_policy="none",
            step_state: HSDecodeStepState,
            q_len: int,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
        layer_idx = int(ticket.layer_idx)
        with nvtx_range(f"HS_NONRES_ENQUEUE_MATERIALIZE_W_L{layer_idx}"):
            with nvtx_range(f"HS_PAST_KV_MATERIALIZE_W_L{layer_idx}"):
                materialized_kv = self._materialize_past_kv_projection_params(attn_module)
        ticket.materialized_kv = materialized_kv
        k_past, v_past = self._project_past_kv_for_decode(
            attn_module=attn_module,
            h_gpu_past=h_gpu_past,
            past_len=int(past_len),
            target_dtype=target_dtype,
            project_past_kv_fn=project_past_kv_fn,
            materialized_kv=materialized_kv,
            chunk_tokens=self._past_kv_chunk_tokens(),
            nvtx_layer_idx=layer_idx,
        )
        if positional_policy == "rope" and int(past_len) > 0:
            with nvtx_range(f"HS_PAST_KV_ROPE_ENQUEUE_L{layer_idx}"):
                if rope_apply_fn is None:
                    raise RuntimeError("[HSOffload] LLaMA past-KV prefetch requested RoPE but no rope_apply_fn was supplied.")
                if self.position_ids_history is None or self.position_ids_history.size(1) < int(past_len):
                    raise RuntimeError(
                        f"[HSOffload] position_ids_history is shorter than restored past_len: "
                        f"{0 if self.position_ids_history is None else self.position_ids_history.size(1)} < {int(past_len)}."
                    )
                rope_seq_len = max(int(step_state.kv_seq_len), int(past_len) + int(q_len))
                cos, sin, _, _ = self._get_cached_rope(
                    attn_module,
                    rope_seq_len,
                    v_past.device,
                    v_past.dtype,
                )
                past_position_ids = self.position_ids_history[:, :int(past_len)].to(device=k_past.device)
                # Non-resident continuation also stores RoPE-rotated past K plus
                # past V. Consume follows the same rotated-ticket semantics as
                # the resident path.
                _, k_past = rope_apply_fn(k_past, k_past, cos, sin, past_position_ids)
        return k_past, v_past

    def consume_past_kv_prefetch(
            self,
            layer_idx: int,
            current_stream: Optional[torch.cuda.Stream] = None,
        ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        layer_idx = int(layer_idx)
        ticket = self._peek_past_kv_prefetch_ticket(layer_idx)
        if ticket is None:
            return None

        enqueue_done = getattr(ticket, "host_enqueue_done", None)
        if enqueue_done is not None and not enqueue_done.is_set():
            restore_async = bool(getattr(ticket, "restore_async_enqueued", False))
            wait_range = (
                f"HS_PAST_KV_WAIT_RESTORE_ENQUEUE_L{layer_idx}"
                if restore_async
                else f"HS_PAST_KV_WAIT_L{layer_idx}"
            )
            with nvtx_range(wait_range):
                if restore_async:
                    self._decode_backend_stats["past_kv_restore_enqueue_wait_count"] += 1
                    hs_profiler.add_counter("past_kv_restore_enqueue_wait_count")
                    timeout_ms = self._past_kv_restore_enqueue_timeout_ms()
                else:
                    timeout_ms = self._nonresident_enqueue_timeout_ms()
                if timeout_ms > 0:
                    completed = enqueue_done.wait(timeout_ms / 1000.0)
                    if not completed:
                        if restore_async:
                            with nvtx_range(f"HS_PAST_KV_RESTORE_ENQUEUE_TIMEOUT_L{layer_idx}"):
                                self._decode_backend_stats["past_kv_restore_enqueue_timeout_count"] += 1
                                hs_profiler.add_counter("past_kv_restore_enqueue_timeout_count")
                        # Preserve staging/lease lifetime safety: request worker-side
                        # cancellation, then wait for it to stop before falling back.
                        ticket.cancelled = True
                        enqueue_done.wait()
                else:
                    enqueue_done.wait()

        if ticket.error is not None:
            self._past_kv_prefetch_tickets.pop(self._past_kv_prefetch_key(layer_idx, ticket.step), None)
            self._release_past_kv_ticket_resources(ticket)
            self._decode_backend_stats["past_kv_prefetch_error_count"] += 1
            if os.environ.get("HS_PAST_KV_PREFETCH_STRICT", "0") == "1":
                raise ticket.error
            return None
        if ticket.key_states is None or ticket.value_states is None or ticket.ready_event is None:
            if bool(getattr(ticket, "cancelled", False)):
                self._past_kv_prefetch_tickets.pop(self._past_kv_prefetch_key(layer_idx, ticket.step), None)
                self._release_past_kv_ticket_resources(ticket)
            return None

        if current_stream is None:
            current_stream = torch.cuda.current_stream(device=ticket.key_states.device)
        with nvtx_range(f"HS_PAST_KV_WAIT_L{layer_idx}"):
            wait_events = self._timing_pair()
            self._record_start(wait_events, current_stream)
            current_stream.wait_event(ticket.ready_event)
            self._record_end(wait_events, current_stream, self._past_kv_prefetch_wait_event_pairs)

        with nvtx_range(f"HS_PAST_KV_READY_L{layer_idx}"):
            ticket.key_states.record_stream(current_stream)
            ticket.value_states.record_stream(current_stream)
        ticket.consumed = True
        self._past_kv_prefetch_tickets.pop(self._past_kv_prefetch_key(layer_idx, ticket.step), None)
        self._release_past_kv_ticket_resources(ticket)
        self._decode_backend_stats["past_kv_prefetch_hit_count"] += 1
        hs_profiler.add_counter("past_kv_prefetch_hit_count")
        return ticket.key_states, ticket.value_states

    def restore_past_hidden(self, layer_idx: int):
        """
        Decode-stage compatibility wrapper around the new restore ticket API.
        """
        if self.mode != "decode":
            return None
        restore_ticket = self.submit_restore_ticket(layer_idx)
        return self.wait_restore_ticket(restore_ticket)

    def _decode_kv_seq_len(self, bsz: int, q_len: int, attention_mask, past_lens: torch.Tensor) -> int:
        expected_kv_seq_len = int(past_lens.max().item()) + q_len
        if attention_mask is not None:
            if attention_mask.dim() != 4:
                raise ValueError(
                    f"[HSOffload] attention_mask must be rank-4 during decode, got shape {tuple(attention_mask.shape)}."
                )
            expected_shape = (bsz, 1, q_len, expected_kv_seq_len)
            if tuple(attention_mask.size()) != expected_shape:
                raise RuntimeError(
                    "[HSOffload] attention_mask shape does not match HS decode expectations: "
                    f"{tuple(attention_mask.size())} != {expected_shape}."
                )
            if int(attention_mask.size(-1)) != expected_kv_seq_len:
                raise RuntimeError(
                    "[HSOffload] attention_mask source length does not match restored decode length: "
                    f"{attention_mask.size(-1)} != {expected_kv_seq_len}."
                )
            return int(attention_mask.size(-1))
        return expected_kv_seq_len

    def _get_cached_rope(self, attn_module, rope_seq_len: int, device, dtype):
        cos_2d, sin_2d = self.get_step_rope(attn_module.rotary_emb, rope_seq_len, device, dtype)
        return cos_2d.unsqueeze(0).unsqueeze(0), sin_2d.unsqueeze(0).unsqueeze(0), cos_2d, sin_2d

    @staticmethod
    def _resolve_positional_policy(attn_module, positional_policy: Optional[str]) -> str:
        if positional_policy is None:
            positional_policy = getattr(attn_module, "hs_positional_policy", None)
        if positional_policy is None:
            positional_policy = "rope" if getattr(attn_module, "rotary_emb", None) is not None else "none"
        positional_policy = str(positional_policy).strip().lower()
        if positional_policy not in {"rope", "none"}:
            raise ValueError(f"[HSOffload] Unsupported positional policy: {positional_policy!r}.")
        return positional_policy

    @staticmethod
    def _repeat_kv_like_llama(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
        batch, num_key_value_heads, slen, head_dim = hidden_states.shape
        if n_rep == 1:
            return hidden_states
        hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)

    def _validate_llama_rope_decode_context(
            self,
            attn_module,
            positional_policy: str,
            position_ids,
            key_states: torch.Tensor,
        ) -> None:
        config = getattr(attn_module, "config", None)
        model_type = str(getattr(config, "model_type", "")).lower()
        is_llama = model_type == "llama" or (getattr(attn_module, "rotary_emb", None) is not None and hasattr(attn_module, "num_key_value_heads"))
        if not is_llama:
            return
        if model_type != "llama":
            raise RuntimeError(f"[HSOffload][LLaMA] Expected model_type='llama', got {model_type!r}.")
        if positional_policy != "rope":
            raise RuntimeError(
                "[HSOffload][LLaMA] hs_positional_policy must resolve to 'rope' during HS decode, "
                f"got {positional_policy!r}."
            )
        if position_ids is None:
            raise RuntimeError("[HSOffload][LLaMA] position_ids must be provided during RoPE HS decode.")
        num_heads = int(getattr(attn_module, "num_heads", 0))
        num_kv_heads = int(getattr(attn_module, "num_key_value_heads", 0))
        num_kv_groups = int(getattr(attn_module, "num_key_value_groups", 0))
        if num_kv_heads <= 0 or num_kv_groups <= 0:
            raise RuntimeError(
                "[HSOffload][LLaMA] num_key_value_heads and num_key_value_groups must be positive "
                f"(got {num_kv_heads}, {num_kv_groups})."
            )
        if num_heads % num_kv_heads != 0 or num_kv_groups != num_heads // num_kv_heads:
            raise RuntimeError(
                "[HSOffload][LLaMA] Invalid GQA layout: "
                f"num_heads={num_heads}, num_key_value_heads={num_kv_heads}, "
                f"num_key_value_groups={num_kv_groups}."
            )
        if int(key_states.size(1)) != num_kv_heads:
            raise RuntimeError(
                "[HSOffload][LLaMA] key_states num_key_value_heads mismatch: "
                f"{int(key_states.size(1))} != {num_kv_heads}."
            )
        if (
            not getattr(self, "_llama_rope_decode_context_logged", False)
            and os.environ.get("HS_DECODE_PATH_VERBOSE", "0") == "1"
        ):
            print(
                "[HSOffload][LLaMA] RoPE decode context: "
                f"model_type={model_type}, positional_policy={positional_policy}, "
                f"num_heads={num_heads}, num_key_value_heads={num_kv_heads}, "
                f"num_key_value_groups={num_kv_groups}, head_dim={int(getattr(attn_module, 'head_dim', 0))}, "
                f"q_len={int(key_states.size(2))}",
                flush=True,
            )
            self._llama_rope_decode_context_logged = True

    @staticmethod
    def _has_zero_projection_params(attn_module) -> bool:
        for proj_name in ("k_proj", "v_proj"):
            proj = getattr(attn_module, proj_name, None)
            param = getattr(proj, "weight", None)
            if hasattr(param, "ds_id"):
                return True
        return False

    def _materialize_past_kv_projection_params(self, attn_module):
        k_proj = getattr(attn_module, "k_proj", None)
        v_proj = getattr(attn_module, "v_proj", None)
        if k_proj is None or v_proj is None:
            raise RuntimeError("[HSOffload] attention module is missing k_proj/v_proj for past-KV projection.")
        k_weight = getattr(k_proj, "weight", None)
        v_weight = getattr(v_proj, "weight", None)
        if k_weight is None or v_weight is None:
            raise RuntimeError("[HSOffload] k_proj/v_proj weights are missing for past-KV projection.")
        materialize = getattr(attn_module, "_hs_materialize_projection_weight", None)
        if callable(materialize):
            k_weight = materialize(k_weight)
            v_weight = materialize(v_weight)
        else:
            if k_weight.dim() != 2 or v_weight.dim() != 2:
                raise RuntimeError(
                    "[HSOffload] Expected 2D live K/V projection weights during HS decode, "
                    f"got k={tuple(k_weight.size())}, v={tuple(v_weight.size())}."
                )
        return (
            k_weight,
            v_weight,
            getattr(k_proj, "bias", None),
            getattr(v_proj, "bias", None),
        )

    def _project_past_kv_with_callback(
            self,
            attn_module,
            h_gpu_past: torch.Tensor,
            past_len: int,
            target_dtype,
            project_past_kv_fn,
            chunk_tokens: int,
        ):
        batch_size = h_gpu_past.size(0)
        chunk_size = max(1, int(chunk_tokens or self.triton_chunk_size))
        k_chunks = []
        v_chunks = []
        for start_idx in range(0, past_len, chunk_size):
            end_idx = min(start_idx + chunk_size, past_len)
            h_chunk = h_gpu_past[:, start_idx:end_idx, :]
            if target_dtype is not None and h_chunk.dtype != target_dtype:
                h_chunk = h_chunk.to(dtype=target_dtype)
            k_chunk, v_chunk = project_past_kv_fn(h_chunk)
            chunk_len = end_idx - start_idx
            expected_shape = (batch_size, chunk_len, attn_module.num_key_value_heads * attn_module.head_dim)
            if tuple(k_chunk.size()) != expected_shape or tuple(v_chunk.size()) != expected_shape:
                raise RuntimeError(
                    "[HSOffload] Projected past K/V chunk shape mismatch: "
                    f"k={tuple(k_chunk.size())}, v={tuple(v_chunk.size())}, expected={expected_shape}."
                )
            k_chunks.append(
                k_chunk.view(batch_size, chunk_len, attn_module.num_key_value_heads, attn_module.head_dim).transpose(1, 2)
            )
            v_chunks.append(
                v_chunk.view(batch_size, chunk_len, attn_module.num_key_value_heads, attn_module.head_dim).transpose(1, 2)
            )
        return torch.cat(k_chunks, dim=2).contiguous(), torch.cat(v_chunks, dim=2).contiguous()

    def _project_past_kv_for_decode(
            self,
            attn_module,
            h_gpu_past: torch.Tensor,
            past_len: int,
            target_dtype,
            project_past_kv_fn=None,
            materialized_kv=None,
            chunk_tokens: Optional[int] = None,
            nvtx_layer_idx: Optional[int] = None,
        ):
            # Rebuild past K/V from the restored hidden-state cache.
        if h_gpu_past is None:
            raise RuntimeError(
                "[HSOffload] Full hidden restore is required to materialize past K/V, but restored_hidden is unavailable. "
                "The paper release supports the rebuild path only."
            )
        batch_size = h_gpu_past.size(0)
        device = h_gpu_past.device
        target_dtype = target_dtype or h_gpu_past.dtype
        layer_idx = int(nvtx_layer_idx if nvtx_layer_idx is not None else getattr(attn_module, "layer_idx", -1))
        if past_len == 0:
            empty_shape = (batch_size, attn_module.num_key_value_heads, 0, attn_module.head_dim)
            return (
                torch.empty(empty_shape, device=device, dtype=target_dtype),
                torch.empty(empty_shape, device=device, dtype=target_dtype),
            )

        h_gpu_past = h_gpu_past[:, :past_len, :]
        chunk_tokens = self._past_kv_chunk_tokens() if chunk_tokens is None else max(0, int(chunk_tokens))
        try:
            if materialized_kv is None:
                with nvtx_range(f"HS_PAST_KV_MATERIALIZE_W_L{layer_idx}"):
                    materialized_kv = self._materialize_past_kv_projection_params(attn_module)
            k_weight, v_weight, k_bias, v_bias = materialized_kv
        except Exception:
            if project_past_kv_fn is not None:
                return self._project_past_kv_with_callback(
                    attn_module=attn_module,
                    h_gpu_past=h_gpu_past,
                    past_len=past_len,
                    target_dtype=target_dtype,
                    project_past_kv_fn=project_past_kv_fn,
                    chunk_tokens=chunk_tokens,
                )
            if self._has_zero_projection_params(attn_module):
                raise RuntimeError(
                    "[HSOffload] HS decode attempted to rebuild past K/V without live materialized projection weights "
                    "while K/V projection parameters are ZeRO-partitioned."
                )
            return self.rebuilder.project_and_reshape_past_kv(
                attn_module,
                h_gpu_past,
                target_dtype=target_dtype,
            )

        def _check_linear_shape(name: str, tensor: torch.Tensor, token_count: int):
            expected_shape = (batch_size, token_count, attn_module.num_key_value_heads * attn_module.head_dim)
            if tuple(tensor.size()) != expected_shape:
                raise RuntimeError(
                    f"[HSOffload] Projected past {name} shape mismatch: "
                    f"{tuple(tensor.size())} != {expected_shape}."
                )

        if chunk_tokens == 0 or int(chunk_tokens) >= int(past_len):
            h = h_gpu_past
            if target_dtype is not None and h.dtype != target_dtype:
                h = h.to(dtype=target_dtype)
            with nvtx_range(f"HS_PAST_KV_PROJECT_LINEAR_L{layer_idx}"):
                k_linear = torch._C._nn.linear(h, k_weight, k_bias)
                v_linear = torch._C._nn.linear(h, v_weight, v_bias)
            with nvtx_range(f"HS_PAST_KV_RESHAPE_L{layer_idx}"):
                _check_linear_shape("K", k_linear, past_len)
                _check_linear_shape("V", v_linear, past_len)
                k_past = k_linear.view(
                    batch_size,
                    past_len,
                    attn_module.num_key_value_heads,
                    attn_module.head_dim,
                ).transpose(1, 2).contiguous()
                v_past = v_linear.view(
                    batch_size,
                    past_len,
                    attn_module.num_key_value_heads,
                    attn_module.head_dim,
                ).transpose(1, 2).contiguous()
            return k_past, v_past

        chunk_size = max(1, int(chunk_tokens))
        k_linear_chunks = []
        v_linear_chunks = []
        chunk_lens = []
        with nvtx_range(f"HS_PAST_KV_PROJECT_LINEAR_L{layer_idx}"):
            for start_idx in range(0, past_len, chunk_size):
                end_idx = min(start_idx + chunk_size, past_len)
                h_chunk = h_gpu_past[:, start_idx:end_idx, :]
                if target_dtype is not None and h_chunk.dtype != target_dtype:
                    h_chunk = h_chunk.to(dtype=target_dtype)
                k_linear_chunks.append(torch._C._nn.linear(h_chunk, k_weight, k_bias))
                v_linear_chunks.append(torch._C._nn.linear(h_chunk, v_weight, v_bias))
                chunk_lens.append(end_idx - start_idx)
        with nvtx_range(f"HS_PAST_KV_RESHAPE_L{layer_idx}"):
            k_chunks = []
            v_chunks = []
            for k_linear, v_linear, chunk_len in zip(k_linear_chunks, v_linear_chunks, chunk_lens):
                _check_linear_shape("K", k_linear, chunk_len)
                _check_linear_shape("V", v_linear, chunk_len)
                k_chunks.append(
                    k_linear.view(
                        batch_size,
                        chunk_len,
                        attn_module.num_key_value_heads,
                        attn_module.head_dim,
                    ).transpose(1, 2)
                )
                v_chunks.append(
                    v_linear.view(
                        batch_size,
                        chunk_len,
                        attn_module.num_key_value_heads,
                        attn_module.head_dim,
                    ).transpose(1, 2)
                )
            if len(k_chunks) == 1:
                return k_chunks[0].contiguous(), v_chunks[0].contiguous()
            return torch.cat(k_chunks, dim=2).contiguous(), torch.cat(v_chunks, dim=2).contiguous()

    def _reshape_decode_query_states(
            self,
            attn_module,
            key_states: torch.Tensor,
            query_states: torch.Tensor,
            error_prefix: str,
        ) -> torch.Tensor:
        bsz = int(key_states.size(0))
        q_len = int(key_states.size(2))
        expected_hidden = int(attn_module.num_heads * attn_module.head_dim)

        if query_states.dim() == 3:
            expected_shape = (bsz, q_len, expected_hidden)
            if tuple(query_states.size()) != expected_shape:
                raise RuntimeError(
                    f"[HSOffload] {error_prefix} shape mismatch before reshape: "
                    f"{tuple(query_states.size())} != {expected_shape}."
                )
            query_states = query_states.view(bsz, q_len, attn_module.num_heads, attn_module.head_dim).transpose(1, 2)
        elif query_states.dim() == 4:
            expected_shape = (bsz, attn_module.num_heads, q_len, attn_module.head_dim)
            if tuple(query_states.size()) != expected_shape:
                raise RuntimeError(
                    f"[HSOffload] {error_prefix} shape mismatch after reshape: "
                    f"{tuple(query_states.size())} != {expected_shape}."
                )
        else:
            raise RuntimeError(
                f"[HSOffload] {error_prefix} returned an unsupported tensor rank: "
                f"{query_states.dim()}."
            )

        return query_states.contiguous()

    def _resolve_decode_query_states(
            self,
            attn_module,
            key_states: torch.Tensor,
            query_states=None,
            query_states_ticket=None,
            wait_query_fn=None,
        ) -> torch.Tensor:
        if query_states is None:
            if query_states_ticket is None or wait_query_fn is None:
                raise RuntimeError(
                    "[HSOffload] Deferred decode query projection is missing its ticket or wait callback."
                )
            query_states = wait_query_fn(query_states_ticket)

        layer_idx = int(attn_module.layer_idx)
        query_states = self._reshape_decode_query_states(
            attn_module=attn_module,
            key_states=key_states,
            query_states=query_states,
            error_prefix="Deferred query projection",
        )

        self.observe_decode_tensor(layer_idx, "query_states_pre_rope", query_states)
        return query_states


    def _prepare_decode_attention_rebuild(
        self, attn_module, query_states, query_states_ticket, wait_query_fn,
        query_states_ref=None, query_states_ref_source="query_projection_reference",
        key_states=None, value_states=None, position_ids=None, attention_mask=None,
        past_lens=None, h_gpu_past=None, rope_apply_fn=None, positional_policy=None,
        project_past_kv_fn=None, compute_dtype=None, output_attentions=False,
    ):
        del query_states_ref, query_states_ref_source, output_attentions
        self._decode_backend_stats["decode_attention_entry_calls"] += 1
        self._decode_backend_stats["rebuild_decode_calls"] += 1
        positional_policy = self._resolve_positional_policy(attn_module, positional_policy)
        use_rope = positional_policy == "rope"
        if use_rope and rope_apply_fn is None:
            raise ValueError("[HSOffload] rope_apply_fn is required when positional_policy='rope'.")
        self._validate_llama_rope_decode_context(
            attn_module, positional_policy, position_ids, key_states
        )
        past_len = int(past_lens.max().item())
        kv_seq_len = self._decode_kv_seq_len(
            key_states.size(0), key_states.shape[2], attention_mask, past_lens
        )
        layer_idx = int(attn_module.layer_idx)
        if use_rope:
            rope_seq_len = int(self.position_ids_history.max().item()) + 1
            cos, sin, _, _ = self._get_cached_rope(
                attn_module, rope_seq_len, value_states.device, value_states.dtype
            )
        else:
            cos = sin = None
        query_states = self._resolve_decode_query_states(
            attn_module, key_states, query_states, query_states_ticket, wait_query_fn
        )
        if use_rope:
            query_states, key_states = rope_apply_fn(
                query_states, key_states, cos, sin, position_ids
            )
            self.observe_decode_tensor(layer_idx, "query_states_after_rope", query_states)
            self.observe_decode_tensor(layer_idx, "key_states_after_rope", key_states)
        prefetch_ticket = self._peek_past_kv_prefetch_ticket(layer_idx)
        prefetch_stores_rotated_k = bool(prefetch_ticket and prefetch_ticket.stores_rotated_k)
        prefetched = self.consume_past_kv_prefetch(layer_idx) if prefetch_ticket else None
        if prefetched is not None:
            k_past, v_past = prefetched
        else:
            self._decode_backend_stats["past_kv_prefetch_fallback_count"] += 1
            self._decode_backend_stats["full_kv_rebuild_fallback_calls"] += 1
            hs_profiler.add_counter("past_kv_prefetch_fallback_count")
            if self._past_kv_submit != "none" and self.store.codec_name == QBCLERP_CODEC_NAME:
                key = (
                    "nonresident_past_kv_fallback_count"
                    if self._past_kv_nonresident_requested()
                    else "resident_past_kv_fallback_count"
                )
                self._decode_backend_stats[key] += 1
                hs_profiler.add_counter(key)
            if h_gpu_past is None:
                raise RuntimeError("[HSOffload] rebuild decode requires restored hidden states.")
            with nvtx_range(f"HS_KV_ONLY_PROJ_L{layer_idx}"):
                k_past, v_past = self._project_past_kv_for_decode(
                    attn_module, h_gpu_past, past_len, compute_dtype or value_states.dtype,
                    project_past_kv_fn=project_past_kv_fn,
                )
        if use_rope and not prefetch_stores_rotated_k:
            if self.position_ids_history.size(1) < past_len:
                raise RuntimeError("[HSOffload] position_ids_history is shorter than past_len.")
            past_position_ids = self.position_ids_history[:, :past_len].to(query_states.device)
            _, k_past = rope_apply_fn(k_past, k_past, cos, sin, past_position_ids)
        self.observe_decode_tensor(layer_idx, "k_past", k_past)
        self.observe_decode_tensor(layer_idx, "v_past", v_past)
        return HSAttentionRecomputeState(
            query_states=query_states,
            key_states=torch.cat([k_past, key_states], dim=2),
            value_states=torch.cat([v_past, value_states], dim=2),
            kv_seq_len=kv_seq_len,
        )

    def submit_decode_layer_work(
        self, attn_module, bsz: int, q_len: int, position_ids, attention_mask,
        output_attentions=False,
    ) -> LayerOverlapTicket:
        if q_len != 1:
            raise NotImplementedError("[HSOffload] decode supports q_len=1 only.")
        if position_ids is None or position_ids.dim() != 2 or tuple(position_ids.size()) != (bsz, q_len):
            raise ValueError("[HSOffload] invalid decode position_ids.")
        if getattr(attn_module, "layer_idx", None) is None:
            raise ValueError("[HSOffload] attention module is missing layer_idx.")
        step = self._require_decode_step_state()
        if (int(step.bsz), int(step.q_len)) != (int(bsz), int(q_len)):
            raise RuntimeError("[HSOffload] decode request does not match the current step.")
        layer_idx = int(attn_module.layer_idx)
        past_kv_ticket = self._peek_past_kv_prefetch_ticket(layer_idx)
        restore_ticket = None if past_kv_ticket is not None else self.submit_restore_ticket(layer_idx)
        self._submitted_decode_layer_work_count += 1
        return LayerOverlapTicket(
            step=int(self.decode_past_len), layer_idx=layer_idx,
            decode_request=HSDecodeRequest(
                bsz=int(bsz), q_len=int(q_len), position_ids=position_ids,
                attention_mask=attention_mask, output_attentions=bool(output_attentions),
                cache_seqlens=step.cache_seqlens, cache_position=step.cache_position,
                past_key_values_length=step.past_key_values_length,
            ),
            restore_ticket=restore_ticket, past_kv_ticket=past_kv_ticket,
            weight_ticket=HSWorkTicket.ready("weight_prefetch", layer_idx),
            store_ticket=HSWorkTicket.ready("hidden_store", layer_idx),
        )

    def _validate_decode_request(self, request, past_lens, restored_past_len):
        bsz, q_len = int(request.bsz), int(request.q_len)
        if past_lens.numel() != bsz:
            raise ValueError("[HSOffload] restored past_lens batch mismatch.")
        if self.position_ids_history is None or self.position_ids_history.size(0) != bsz:
            raise RuntimeError("[HSOffload] position_ids_history is missing or invalid.")
        expected = int(request.past_key_values_length)
        if int(restored_past_len) != expected:
            raise RuntimeError("[HSOffload] restored past length does not match decode state.")
        if self.position_ids_history.size(1) != expected + q_len:
            raise RuntimeError("[HSOffload] position history length does not match decode state.")
        self._decode_kv_seq_len(bsz, q_len, request.attention_mask, past_lens)

    def _build_decode_context_from_past_kv_prefetch(self, attn_module, decode_request, ticket):
        if ticket.past_lens is None:
            raise RuntimeError("[HSOffload] past-KV ticket is missing past_lens.")
        self._validate_decode_request(
            decode_request, ticket.past_lens, int(ticket.restored_past_len)
        )
        self.observe_decode_tensor(int(attn_module.layer_idx), "h_gpu_past", None)
        return HSDecodeContext(None, ticket.past_lens, int(ticket.restored_past_len))

    def _build_decode_context_from_restore(self, attn_module, decode_request, restored):
        if restored is None or restored.restored_hidden is None:
            raise RuntimeError("[HSOffload] rebuild decode requires restored hidden states.")
        hidden = restored.restored_hidden
        if hidden.dim() != 3 or hidden.size(0) != int(decode_request.bsz):
            raise RuntimeError("[HSOffload] restored hidden tensor has an invalid shape.")
        past_len = int(decode_request.past_key_values_length)
        if hidden.size(1) < past_len:
            raise RuntimeError("[HSOffload] restored hidden buffer is shorter than past_len.")
        self._validate_decode_request(decode_request, restored.past_lens, past_len)
        layer_idx = int(attn_module.layer_idx)
        self.observe_decode_tensor(layer_idx, "past_lens", restored.past_lens)
        self.observe_decode_tensor(layer_idx, "h_gpu_past", hidden[:, :past_len, :])
        return HSDecodeContext(hidden, restored.past_lens, past_len)

    def consume_decode_layer_work(self, layer_work, attn_module):
        if layer_work.layer_idx != int(attn_module.layer_idx):
            raise RuntimeError("[HSOffload] layer work ticket mismatch.")
        if layer_work.past_kv_ticket is not None:
            context = self._build_decode_context_from_past_kv_prefetch(
                attn_module, layer_work.decode_request, layer_work.past_kv_ticket
            )
        else:
            if layer_work.restore_ticket is None:
                raise RuntimeError("[HSOffload] decode work has no restore source.")
            context = self._build_decode_context_from_restore(
                attn_module, layer_work.decode_request,
                self.wait_restore_ticket(layer_work.restore_ticket),
            )
        layer_work.context_ready = True
        self._consumed_decode_layer_work_count += 1
        return context

    def prepare_decode_context(
        self, attn_module, bsz, q_len, position_ids, attention_mask,
        output_attentions=False,
    ):
        work = self.submit_decode_layer_work(
            attn_module, bsz, q_len, position_ids, attention_mask, output_attentions
        )
        return self.consume_decode_layer_work(work, attn_module)

    def finish_decode_attention(
        self, context, attn_module, query_states, query_states_ticket, wait_query_fn,
        query_states_ref=None, query_states_ref_source="query_projection_reference",
        key_states=None, value_states=None, position_ids=None, attention_mask=None,
        rope_apply_fn=None, positional_policy=None, output_attentions=False,
        project_past_kv_fn=None, compute_dtype=None,
    ):
        layer_idx = int(attn_module.layer_idx)
        self.observe_decode_tensor(layer_idx, "key_states_pre_rope", key_states)
        self.observe_decode_tensor(layer_idx, "value_states", value_states)
        return self._prepare_decode_attention_rebuild(
            attn_module, query_states, query_states_ticket, wait_query_fn,
            query_states_ref, query_states_ref_source, key_states, value_states,
            position_ids, attention_mask, context.past_lens, context.h_gpu_past,
            rope_apply_fn, positional_policy, project_past_kv_fn, compute_dtype,
            output_attentions,
        )

    def prepare_decode_attention(
        self, attn_module, query_states, key_states, value_states, position_ids,
        attention_mask, rope_apply_fn, positional_policy=None, output_attentions=False,
    ):
        bsz, _, q_len, _ = query_states.shape
        context = self.prepare_decode_context(
            attn_module, bsz, q_len, position_ids, attention_mask, output_attentions
        )
        return self.finish_decode_attention(
            context, attn_module, query_states, None, None,
            key_states=key_states, value_states=value_states, position_ids=position_ids,
            attention_mask=attention_mask, rope_apply_fn=rope_apply_fn,
            positional_policy=positional_policy, output_attentions=output_attentions,
            compute_dtype=value_states.dtype,
        )

    def is_prefill(self):
        return self.mode == "prefill"

    def is_decode(self):
        return self.mode == "decode"

    def reset_profiler(self):
        self.store.reset_profiler()
        self.staging.reset_profiler()
        self._prefill_forward_event_pairs.clear()
        self._decode_forward_event_pairs.clear()
        self._past_kv_prefetch_project_event_pairs.clear()
        self._past_kv_prefetch_wait_event_pairs.clear()
        self._active_forward_event = None
        self._prefill_forward_count = self._decode_forward_count = 0
        self._decode_forward_index_in_generation = 0
        self._submitted_decode_layer_work_count = 0
        self._consumed_decode_layer_work_count = 0
        self.reset_decode_backend_stats()

    def profiler_summary(self):
        prefill_time = self._event_pairs_time_seconds(self._prefill_forward_event_pairs)
        decode_time = self._event_pairs_time_seconds(self._decode_forward_event_pairs)
        summary = {}
        summary.update(self.store.compression_profile())
        summary.update(self.staging.decompression_profile())
        summary.update({
            "num_layers": float(getattr(self.config, "num_layers", 0) or 0),
            "prefill_forward_gpu_time_s": prefill_time,
            "prefill_forward_count": float(self._prefill_forward_count),
            "prefill_forward_avg_gpu_time_s": prefill_time / max(self._prefill_forward_count, 1),
            "decode_forward_gpu_time_s": decode_time,
            "decode_forward_count": float(self._decode_forward_count),
            "decode_forward_avg_gpu_time_s": decode_time / max(self._decode_forward_count, 1),
            "decode_layer_work_submit_count": float(self._submitted_decode_layer_work_count),
            "decode_layer_work_consume_count": float(self._consumed_decode_layer_work_count),
            "past_kv_prefetch_project_time_s": self._event_pairs_time_seconds(
                self._past_kv_prefetch_project_event_pairs
            ),
            "past_kv_prefetch_wait_time_s": self._event_pairs_time_seconds(
                self._past_kv_prefetch_wait_event_pairs
            ),
        })
        for key, value in self._decode_backend_stats.items():
            summary[f"decode_backend_{key}"] = float(value)
        return summary

    def compression_summary(self):
        return self.store.compression_summary()

    def reorder_state(self, beam_idx):
        self.store.reorder_state(beam_idx)
        if self.position_ids_history is not None:
            index = beam_idx.to(self.position_ids_history.device, dtype=torch.long)
            self.position_ids_history = self.position_ids_history.index_select(0, index).clone()
        self._clear_prefetched_restores()
        self._clear_past_kv_prefetch_tickets(synchronize=True)
        self.staging.reset()
        if self.mode == "decode":
            self.decode_past_len = self.store.seq_len()

    def get_step_rope(self, rotary_emb, kv_seq_len, device, dtype):
        """
        Layer-level RoPE Cache
        """
        key = (
            type(rotary_emb).__name__,
            int(getattr(rotary_emb, "dim", 0)),
            float(getattr(rotary_emb, "base", 0.0)),
            float(getattr(rotary_emb, "scaling_factor", 1.0)),
            int(getattr(rotary_emb, "max_position_embeddings", 0)),
            int(kv_seq_len),
            str(device),
            str(dtype),
        )
        if self._rope_cache_key != key:
            self._rope_cache = self._hs_build_rope_cache_from_rotary_embedding(
                rotary_emb=rotary_emb,
                kv_seq_len=int(kv_seq_len),
                device=device,
                dtype=dtype,
            )
            self._rope_cache_key = key

        return self._rope_cache

    @staticmethod
    def _hs_build_rope_cache_from_rotary_embedding(rotary_emb, kv_seq_len: int, device, dtype):
        if kv_seq_len <= 0:
            raise ValueError(f"[HSOffload] kv_seq_len must be positive, got {kv_seq_len}.")

        cos_cached = getattr(rotary_emb, "cos_cached", None)
        sin_cached = getattr(rotary_emb, "sin_cached", None)
        max_seq_len_cached = int(getattr(rotary_emb, "max_seq_len_cached", 0) or 0)
        if cos_cached is not None and sin_cached is not None and kv_seq_len <= max_seq_len_cached:
            return (
                cos_cached[0, 0, :kv_seq_len, ...].to(device=device, dtype=dtype).contiguous(),
                sin_cached[0, 0, :kv_seq_len, ...].to(device=device, dtype=dtype).contiguous(),
            )

        dim = int(getattr(rotary_emb, "dim", 0) or 0)
        base = float(getattr(rotary_emb, "base", 10000.0))
        max_position_embeddings = int(getattr(rotary_emb, "max_position_embeddings", kv_seq_len) or kv_seq_len)
        scaling_factor = float(getattr(rotary_emb, "scaling_factor", 1.0))
        rotary_type = type(rotary_emb).__name__

        if dim > 0:
            if rotary_type == "LlamaDynamicNTKScalingRotaryEmbedding" and kv_seq_len > max_position_embeddings:
                base = base * (
                    (scaling_factor * kv_seq_len / max_position_embeddings) - (scaling_factor - 1.0)
                ) ** (dim / (dim - 2))

            inv_freq = 1.0 / (
                base ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / float(dim))
            )
            positions = torch.arange(kv_seq_len, device=device, dtype=inv_freq.dtype)
            if rotary_type == "LlamaLinearScalingRotaryEmbedding":
                positions = positions / scaling_factor
            freqs = torch.einsum("i,j->ij", positions, inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1)
            return emb.cos().to(dtype=dtype).contiguous(), emb.sin().to(dtype=dtype).contiguous()

        # Fallback for non-Llama rotary stubs used by tests or custom integrations.
        v_dummy = torch.empty(1, kv_seq_len, 1, getattr(rotary_emb, "dim", 1), device=device, dtype=dtype)
        cos, sin = rotary_emb(v_dummy, seq_len=kv_seq_len)
        return cos[0, 0, :, :].contiguous(), sin[0, 0, :, :].contiguous()


    def reset(self):
        self.store.reset()
        self._clear_past_kv_prefetch_tickets(synchronize=True)
        self._shutdown_past_kv_restore_executor(wait=True)
        self._shutdown_nonresident_wkv_executor(wait=True)
        self.staging.reset()
        self._set_mode("disabled")
        self.position_ids_history = None
        self._clear_prefetched_restores()
        self._rope_cache_key = None
        self._rope_cache = None
        self._llama_rope_decode_context_logged = False
        self._last_completed_decode_past_len = 0
        self._decode_forward_index_in_generation = 0
        self._submitted_decode_layer_work_count = 0
        self._consumed_decode_layer_work_count = 0
        self.reset_decode_backend_stats()
        if self._decode_observer is not None and hasattr(self._decode_observer, "reset"):
            self._decode_observer.reset()
        if self._gpu_stats_observer is not None and hasattr(self._gpu_stats_observer, "reset"):
            self._gpu_stats_observer.reset()
