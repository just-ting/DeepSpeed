import os
import math
import time
import threading
import queue
import weakref
from concurrent.futures import ThreadPoolExecutor
from collections import OrderedDict, deque
from contextlib import nullcontext
from types import SimpleNamespace
import torch
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Tuple
from deepspeed.utils import logger
from .block_w4a2 import (
    BLOCK_W4A2_CODEC_NAME as BLOCK_RESCUE_W4A2_CODEC_NAME,
    BLOCK_W4A2_RESCUE_K as BLOCK_RESCUE_W4A2_RESCUE_K,
    block_w4a2_descriptor_metadata_nbytes,
    debug_block_w4a2_hot_int4_integer_dot_compare,
    debug_block_w4a2_hot_int4_integer_dot_tensor_ab_compare,
    format_hot_int4_integer_dot_debug_summary,
    format_hot_int4_integer_dot_tensor_ab_summary,
    hot_int4_integer_dot_debug_enabled,
    hot_int4_integer_dot_tensor_ab_enabled,
    hot_int4_integer_dot_tensor_ab_backend,
    block_w4a2_native_staging_nbytes as block_rescue_w4a2_native_staging_nbytes,
    build_block_w4a2_batch_cache_signature as build_block_rescue_w4a2_batch_cache_signature,
    build_reordered_ds_int4_descriptor,
    build_block_w4a2_batch_metadata as build_block_rescue_w4a2_batch_metadata,
    ensure_block_w4a2_native_staging as ensure_block_rescue_w4a2_native_staging,
    load_block_w4a2_cuda_module as load_block_rescue_w4a2_cuda_module,
)
from .codecs import load_grouped_asym_int2_cuda_module
from .anchor_delta import (
    ANCHOR_DELTA_INT4_CODEC_NAME,
    anchor_delta_score_no_rope_reference,
    anchor_delta_value_p_delta_reference,
    build_opt_no_rope_hidden_coeff,
    opt_no_rope_scores_from_hidden_coeff,
    parse_payload_metadata as parse_anchor_delta_payload_metadata,
    tensor_error_metrics,
)
from .anchor_delta_cuda import load_anchor_delta_int4_cuda
from .qbi import QBI_ADAPTIVE_CODEC_NAME, QBI_CODEC_NAME
from .qbc import QBC_FP16_CODEC_NAME, QBC_INT4_CODEC_NAME
from .qbclerp import QBCLERP_CODEC_NAME
from .hidden_store import HSHiddenStore
from .staging import CompressedPastView, GPUStageManager, QBCLERPPastView, StagedRestore
from .kv_rebuilder import KVRebuilder
from . import profiler as hs_profiler
from .profiler import enabled as hs_profile_enabled
from .profiler import nvtx_range


@dataclass
class HSAttentionRecomputeState:
    query_states: Optional[torch.Tensor] = None
    key_states: Optional[torch.Tensor] = None
    value_states: Optional[torch.Tensor] = None
    kv_seq_len: int = 0
    attn_output: Optional[torch.Tensor] = None


@dataclass
class HSDecodeContext:
    h_gpu_past: Optional[torch.Tensor]
    past_lens: torch.Tensor
    restored_past_len: int
    compressed_past: Optional[Any] = None
    ash_static_layout: Optional[Any] = None


@dataclass
class HSDecodeStepState:
    bsz: int
    q_len: int
    past_key_values_length: int
    cache_seqlens: torch.Tensor
    cache_position: torch.Tensor
    position_ids_history: torch.Tensor
    # CPU mirror of `cache_seqlens`. Built directly from the already-CPU
    # bsz/past_key_values_length ints at step-state construction time, so reads of
    # it (e.g. get_past_hiddens' per-layer bookkeeping) never trigger a device sync.
    # cache_seqlens is uniform across the batch at construction (torch.full), so this
    # mirrors it exactly without ever touching the GPU tensor.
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
    # True means key_states already has the model's positional transform
    # applied. LLaMA Phase-1 prefetch stores rotated past K plus past V.
    stores_rotated_k: bool = False
    stream: Optional[Any] = None
    # Set by submit_next_layer_hidden_decompress() when the decompression and
    # kv-projection submission stages are split across two separate module
    # boundaries (see submit_next_layer_kv_projection()). Holds the kwargs
    # _attach_resident_past_kv_projection_continuation() needs, captured at
    # decompress time so the projection stage can be issued later without
    # recomputing them.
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


@dataclass
class BlockW4A2NativeStagingCacheRecord:
    cache_key: Any
    staging: Any
    nbytes: int
    layer_idx: int
    batch_idx: int = -1
    pinned_count: int = 0
    ready_event: Optional[torch.cuda.Event] = None
    stream: Optional[Any] = None
    in_flight: bool = False
    failed: bool = False
    prefetched: bool = False
    last_used_counter: int = 0
    metadata_refs: Optional[list] = None


BlockRescueW4A2NativeStagingCacheRecord = BlockW4A2NativeStagingCacheRecord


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
        self.compressed_only_restore_requested = self._env_flag_enabled("HS_COMPRESSED_ONLY_RESTORE")
        self.compressed_only_restore = self._resolve_compressed_only_restore_mode()
        if self.store.codec_name == "multi_layer_nlerp" and self.decode_path != "rebuild":
            raise RuntimeError(
                "[MultiLayerNLERP] multi_layer_nlerp only supports hs_decode_path='rebuild'; "
                f"got {self.decode_path!r}."
            )
        if self.store.codec_name == "adaptive_shared_hidden_int4" and self.decode_path not in {"rebuild", "fused-kernel"}:
            raise RuntimeError(
                "[AdaptiveSharedHiddenInt4] adaptive_shared_hidden_int4 supports "
                "hs_decode_path='rebuild' or 'fused-kernel'; "
                f"got {self.decode_path!r}."
            )
        self._compressed_staging_logged = False
        if self.store.codec_name in {QBI_CODEC_NAME, QBI_ADAPTIVE_CODEC_NAME} and self.decode_path != "rebuild":
            raise RuntimeError(
                "[QBI] qbi currently supports hs_decode_path='rebuild' only; "
                f"got {self.decode_path!r}."
            )
        if self.store.codec_name in {QBC_FP16_CODEC_NAME, QBC_INT4_CODEC_NAME}:
            if self.decode_path != "rebuild":
                raise RuntimeError(
                    "[QBC] qbc_fp16/qbc_int4 currently support hs_decode_path='rebuild' only; "
                    f"got {self.decode_path!r}."
                )
            logger.info(
                "[QBC] rebuild route selected: "
                f"codec={self.store.codec_name}, group_size={getattr(self.store.codec, 'group_size', 'n/a')}, "
                f"scheme={getattr(self.store.codec, 'scheme', 'n/a')}, "
                f"split={getattr(self.store.codec, 'split', 'n/a')}, "
                f"prefix_layers={getattr(self.store.codec, 'prefix_layers', 'n/a')}, "
                f"quant_group_size={getattr(self.store.codec, 'quant_group_size', 'n/a')}, "
                f"int4_backend={getattr(self.store.codec, 'int4_backend', 'n/a')}."
            )
        if self.store.codec_name == QBCLERP_CODEC_NAME:
            if self.decode_path not in {"rebuild", "fused-kernel", "rebuild_vdelayed"}:
                raise RuntimeError(
                    "[QBCLERP] qbclerp supports hs_decode_path='rebuild', 'fused-kernel', or "
                    f"'rebuild_vdelayed'; got {self.decode_path!r}."
                )
            logger.info(
                f"[QBCLERP] {self.decode_path} route selected: "
                f"stride={getattr(self.store.codec, 'stride', 'n/a')}, "
                f"prefix_layers={getattr(self.store.codec, 'prefix_layers', 'n/a')}, "
                f"quant_group_size={getattr(self.store.codec, 'quant_group_size', 'n/a')}, "
                f"block_tokens={getattr(self.store.codec, 'block_tokens', 'n/a')}."
            )
        self._anchor_delta_pytorch_fallback_logged = False
        self._decode_observer = None
        self._gpu_stats_observer = None
        self._last_completed_decode_past_len = 0
        self.reset_decode_backend_stats()
        
        # mode: "disabled", "prefill", "decode"
        self.mode = "disabled" 
        # decode_past_len / position_ids_history track the stored padded timeline
        # that shared-control-plane HF generate sees. This intentionally follows
        # HF-style EOS/pad continuation; it is not a packed effective-length
        # decode timeline.
        self.decode_past_len = 0
        self.position_ids_history = None # 記錄精準的 RoPE 位置
        self._decode_step_state = None

        self.prefetched_restores: Dict[int, StagedRestore] = {}
        self._layer0_next_step_restore: Optional[StagedRestore] = None
        self._decode_restore_tickets: Dict[Tuple[int, int], HSRestoreTicket] = {}
        self._decode_restore_ticket_lock = threading.RLock()
        self.past_kv_prefetch_stream = torch.cuda.Stream()
        # Reuse torch.cuda.Event() objects across decode steps instead of letting
        # every submit_next_layer_hidden_decompress() call create two fresh ones
        # (each a real cudaEventCreate/cudaEventDestroy driver round trip) that get
        # thrown away once the ticket is consumed. Mirrors the recycling pattern
        # DeepSpeed's own PartitionedParameterCoordinator uses for its
        # __ongoing_fetch_events deque.
        self._hs_event_pool: "deque[torch.cuda.Event]" = deque()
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

        self._m4_wk_int4_cache = {}
        self._block_rescue_w4a2_metadata_cache = OrderedDict()
        self._block_rescue_w4a2_native_staging_cache = OrderedDict()
        self._block_rescue_w4a2_native_staging_recent_layers = OrderedDict()
        self._block_rescue_w4a2_native_staging_window_active_keys = set()
        self._block_rescue_w4a2_native_staging_scope_keys = set()
        self._block_rescue_w4a2_native_staging_prefetch_streams = {}
        self._block_rescue_w4a2_metadata_cache_epoch = 0
        self._block_rescue_w4a2_metadata_cache_configured_max_entries = (
            self._block_rescue_w4a2_metadata_cache_max_entries_from_env()
        )
        self._block_rescue_w4a2_metadata_cache_max_entries = int(
            self._block_rescue_w4a2_metadata_cache_configured_max_entries
        )
        self._block_rescue_w4a2_native_staging_cache_live_bytes = 0
        self._block_rescue_w4a2_native_staging_scope_depth = 0
        self._block_rescue_w4a2_native_staging_use_counter = 0

        self._rope_cache_key = None
        self._rope_cache = None  # (cos_2d, sin_2d)
        self._llama_rope_decode_context_logged = False
        self._prefill_forward_event_pairs = []
        self._decode_forward_event_pairs = []
        self._active_forward_event = None
        self._prefill_forward_count = 0
        self._decode_forward_count = 0
        self._decode_forward_index_in_generation = 0
        self._submitted_decode_layer_work_count = 0
        self._consumed_decode_layer_work_count = 0
        self._m4_kernel_event_pairs = []
        self._m4_batched_kernel_event_pairs = []
        self._m4_groupdot_kernel_event_pairs = []
        self._m4_groupdot_reordered_kernel_event_pairs = []
        self._m4_groupdot_dp4a_kernel_event_pairs = []
        self._m5_weighted_sum_kernel_event_pairs = []
        self._m5c_kernel_event_pairs = []
        self._block_rescue_w4a2_score_kernel_event_pairs = []
        self._block_rescue_w4a2_score_head_tile_event_pairs = []
        self._block_rescue_w4a2_opt_batch_score_event_pairs = []
        self._block_rescue_w4a2_rope_batch_score_event_pairs = []
        self._block_rescue_w4a2_rope_coeff_reference_event_pairs = []
        self._block_rescue_w4a2_rope_coeff_head_tile_event_pairs = []
        self._block_rescue_w4a2_value_kernel_event_pairs = []
        self._block_rescue_w4a2_native_staging_event_pairs = []
        self._block_rescue_w4a2_native_staging_prefetch_wait_event_pairs = []
        self._block_rescue_w4a2_projection_kernel_event_pairs = []
        self._block_rescue_w4a2_softmax_event_pairs = []
        self._tail_kv_projection_event_pairs = []
        self._tail_current_matmul_event_pairs = []
        self._softmax_event_pairs = []
        self._m4_payload_stack_time_s = 0.0
        self._m5_payload_stack_time_s = 0.0
        self._m5c_descriptor_time_s = 0.0
        self._block_rescue_w4a2_metadata_time_s = 0.0
        self._block_rescue_w4a2_metadata_lookup_time_s = 0.0
        self._block_rescue_w4a2_metadata_build_time_s = 0.0
        self._block_rescue_w4a2_native_staging_lookup_time_s = 0.0
        self._block_rescue_w4a2_descriptor_time_s = 0.0
        self._block_rescue_w4a2_metadata_cache_hit = 0
        self._block_rescue_w4a2_metadata_cache_miss = 0
        self._block_rescue_w4a2_metadata_build_calls = 0
        self._block_rescue_w4a2_metadata_reuse_calls = 0
        self._block_rescue_w4a2_native_staging_build_calls = 0
        self._block_rescue_w4a2_native_staging_reuse_calls = 0
        self._block_rescue_w4a2_native_staging_bytes_total = 0
        self._block_rescue_w4a2_native_staging_cache_hit = 0
        self._block_rescue_w4a2_native_staging_cache_miss = 0
        self._block_rescue_w4a2_native_staging_cache_evict = 0
        self._block_rescue_w4a2_native_staging_prefetch_attempts = 0
        self._block_rescue_w4a2_native_staging_prefetch_hits = 0
        self._block_rescue_w4a2_native_staging_prefetch_misses = 0
        self._block_rescue_w4a2_native_staging_prefetch_scheduled = 0
        self._block_rescue_w4a2_native_staging_prefetch_no_metadata = 0
        self._block_rescue_w4a2_native_staging_prefetch_already_ready = 0
        self._block_rescue_w4a2_native_staging_prefetch_already_inflight = 0
        self._block_rescue_w4a2_native_staging_prefetch_completed = 0
        self._block_rescue_w4a2_native_staging_prefetch_hit_ready = 0
        self._block_rescue_w4a2_native_staging_prefetch_hit_inflight = 0
        self._block_rescue_w4a2_native_staging_prefetch_wait_count = 0
        self._block_rescue_w4a2_native_staging_prefetch_stream_scheduled_bytes = 0
        self._block_rescue_w4a2_native_staging_prefetch_skip_no_layer = 0
        self._block_rescue_w4a2_native_staging_prefetch_skip_no_chunks = 0
        self._block_rescue_w4a2_native_staging_prefetch_failures = 0
        self._block_rescue_w4a2_native_staging_window_evicted_entries = 0
        self._block_rescue_w4a2_native_staging_prefetch_time_s = 0.0
        self._block_rescue_w4a2_metadata_num_chunks_total = 0
        self._block_rescue_w4a2_metadata_payload_bytes_total = 0
        self._block_rescue_w4a2_score_calls = 0
        self._block_rescue_w4a2_score_head_tile_calls = 0
        self._block_rescue_w4a2_score_head_tile_hot_calls = 0
        self._block_rescue_w4a2_score_head_tile_cold_calls = 0
        self._block_rescue_w4a2_score_head_tile_rescue_old_calls = 0
        self._block_rescue_w4a2_score_head_tile_heads_per_cta = 0
        self._block_rescue_w4a2_score_head_tile_fallback_calls = 0
        self._block_rescue_w4a2_score_head_tile_compare_calls = 0
        self._block_rescue_w4a2_score_head_tile_compare_failures = 0
        self._block_rescue_w4a2_score_head_tile_global_temp_bytes = 0
        self._block_rescue_w4a2_opt_batch_score_calls = 0
        self._block_rescue_w4a2_opt_batch_score_fallback_calls = 0
        self._block_rescue_w4a2_opt_batch_score_bsz_sum = 0
        self._block_rescue_w4a2_value_calls = 0
        self._block_w4a2_rope_fused_score_calls = 0
        self._block_w4a2_rope_fused_value_calls = 0
        self._block_w4a2_rope_transient_calls = 0
        self._block_w4a2_rope_fallback_calls = 0
        self._block_w4a2_rope_fused_empty_encoded_prefix_calls = 0
        self._block_w4a2_rope_score_reference_qhead_calls = 0
        self._block_w4a2_rope_score_kvhead_tile_calls = 0
        self._block_w4a2_rope_score_rope_coeff_reference_calls = 0
        self._block_w4a2_rope_score_rope_coeff_reference_fallback_calls = 0
        self._block_w4a2_rope_score_rope_coeff_compare_calls = 0
        self._block_w4a2_rope_score_rope_coeff_compare_failures = 0
        self._block_w4a2_rope_score_rope_coeff_global_temp_bytes = 0
        self._block_w4a2_rope_score_rope_coeff_head_tile_calls = 0
        self._block_w4a2_rope_score_rope_packed_coeff_head_tile_calls = 0
        self._block_w4a2_rope_score_rope_packed_coeff_head_tile_v2_calls = 0
        self._block_w4a2_rope_score_rope_packed_coeff_head_tile_v2b_calls = 0
        self._block_w4a2_rope_score_rope_packed_coeff_head_tile_v2b_calls = 0
        self._block_w4a2_rope_batch_score_enabled_last = 0
        self._block_w4a2_rope_batch_score_calls = 0
        self._block_w4a2_rope_batch_score_fallback_calls = 0
        self._block_w4a2_rope_per_batch_score_calls = 0
        self._block_w4a2_rope_batch_score_bsz_sum = 0
        self._block_w4a2_rope_batch_score_payload_arena_temp_bytes = 0
        self._block_w4a2_rope_batch_score_zero_copy_last = 0
        self._block_w4a2_rope_batch_score_multi_arena_calls = 0
        self._block_w4a2_rope_batch_score_single_arena_calls = 0
        self._block_w4a2_rope_batch_score_multi_arena_last = 0
        self._block_w4a2_rope_batch_score_time_s = 0.0
        self._block_w4a2_rope_batch_score_body_time_s = 0.0
        self._block_w4a2_rope_batch_score_rescue_correction_time_s = 0.0
        self._block_w4a2_rope_batch_score_last_fallback_reason = "unset"
        self._block_w4a2_rope_score_rope_coeff_head_tile_fallback_calls = 0
        self._block_w4a2_rope_score_rope_coeff_head_tile_compare_calls = 0
        self._block_w4a2_rope_score_rope_coeff_head_tile_compare_failures = 0
        self._block_w4a2_rope_score_rope_coeff_head_tile_heads_per_cta = 0
        self._block_w4a2_rope_score_rope_coeff_head_tile_token_tile = 0
        self._block_w4a2_rope_score_rope_coeff_head_tile_global_temp_bytes = 0
        self._block_w4a2_rope_score_backend_last = "unset"
        self._block_w4a2_rope_reference_qhead_debug_logged = False
        self._block_w4a2_rope_coeff_algebra_validate_done = False
        self._block_w4a2_rope_layout_self_test_done = False
        self._block_w4a2_wk_layout_compare_done = False
        self._encoded_prefix_materialized = 0
        self._encoded_kv_materialized = 0
        self._block_rescue_w4a2_value_wv_backend_reference_calls = 0
        self._block_rescue_w4a2_value_wv_backend_parallel_calls = 0
        self._block_rescue_w4a2_value_weighted_backend_reference_calls = 0
        self._block_rescue_w4a2_value_weighted_backend_block_calls = 0
        self._block_rescue_w4a2_value_weighted_backend_block_optimized_calls = 0
        self._block_w4a2_compact_native_tile_enabled = 0
        self._block_w4a2_compact_native_tile_kernel_calls = 0
        self._block_w4a2_legacy_native_staging_kernel_calls = 0
        self._block_w4a2_weighted_hidden_block_cuda_calls = 0
        self._block_w4a2_weighted_hidden_block_optimized_legacy_staging_calls = 0
        self._block_w4a2_weighted_hidden_block_optimized_compact_native_tile_calls = 0
        self._block_w4a2_weighted_hidden_block_optimized_compact_native_tile_fallback_to_block_calls = 0
        self._block_w4a2_transient_native_staging_build_calls = 0
        self._block_w4a2_transient_native_staging_bytes_total = 0
        self._block_w4a2_transient_native_staging_time_s = 0.0
        self._block_w4a2_compact_native_tile_temp_bytes = 0
        self._block_w4a2_payload_offset_dtype_int32_calls = 0
        self._block_w4a2_payload_offset_dtype_int64_calls = 0
        self._block_w4a2_payload_offset_runtime_cast_count = 0
        ext = self._load_block_w4a2_cuda_ext()
        if ext is not None and hasattr(ext, "reset_debug_counters"):
            try:
                ext.reset_debug_counters()
            except Exception:
                pass
        self._block_rescue_w4a2_hot_backend_code_last = -1
        self._block_rescue_w4a2_hot_backend_atomic_calls = 0
        self._block_rescue_w4a2_hot_backend_dense_no_atomic_calls = 0
        self._block_rescue_w4a2_hot_backend_grouped_no_atomic_calls = 0
        self._block_rescue_w4a2_hot_grouped_stats_count = 0
        self._block_rescue_w4a2_hot_grouped_num_entries_total = 0
        self._block_rescue_w4a2_hot_grouped_active_dim_blocks_total = 0
        self._block_rescue_w4a2_hot_grouped_num_dim_blocks_total = 0
        self._block_rescue_w4a2_score_compare_count = 0
        self._block_rescue_w4a2_score_compare_max_abs = 0.0
        self._block_rescue_w4a2_score_compare_mean_abs_total = 0.0
        self._block_rescue_w4a2_score_hot_compare_count = 0
        self._block_rescue_w4a2_score_hot_compare_max_abs = 0.0
        self._block_rescue_w4a2_score_hot_compare_mean_abs_total = 0.0
        self._reset_block_rescue_w4a2_score_breakdown_stats()
        self._reset_block_rescue_w4a2_rope_score_breakdown_stats()
        self._reset_block_rescue_w4a2_value_breakdown_stats()
        self._m4_batched_calls = 0
        self._m4_batched_float_calls = 0
        self._m4_groupdot_calls = 0
        self._m4_groupdot_reordered_calls = 0
        self._m4_groupdot_dp4a_calls = 0
        self._m4_per_batch_fallback_calls = 0
        self._m4_groupdot_compare_count = 0
        self._m4_groupdot_score_max_abs = 0.0
        self._m4_groupdot_score_mean_abs_total = 0.0
        self._m4_groupdot_guard_fail_no_ext = 0
        self._m4_groupdot_guard_fail_outlier_k = 0
        self._m4_groupdot_guard_fail_hidden_group_size = 0
        self._m4_groupdot_guard_fail_wk_group_size = 0
        self._m4_groupdot_guard_fail_hidden_dim = 0
        self._m4_groupdot_guard_fail_nonuniform_encoded_len = 0
        self._m4_groupdot_guard_fail_shape = 0
        self._m4_groupdot_reordered_guard_fail_no_ext = 0
        self._m4_groupdot_reordered_guard_fail_shape = 0
        self._m4_groupdot_dp4a_guard_fail_no_ext = 0
        self._m4_groupdot_dp4a_guard_fail_shape = 0
        self._m4_grouped_score_backend_dequant_calls = 0
        self._m4_grouped_score_backend_coeff_int2_calls = 0
        self._m4_grouped_coeff_backend_reference_calls = 0
        self._m4_grouped_coeff_backend_body_split_calls = 0
        self._m4_grouped_coeff_backend_fast_k0_calls = 0
        self._reset_m4_grouped_coeff_breakdown_stats()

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

    @staticmethod
    def _grouped_asym_int2_score_backend_from_env() -> str:
        raw = os.environ.get("HS_GROUPED_ASYM_INT2_SCORE_BACKEND", "dequant")
        value = str(raw).strip().lower()
        return value if value in ("dequant", "coeff-int2") else "dequant"

    @staticmethod
    def _grouped_asym_int2_coeff_backend_from_env() -> str:
        raw = os.environ.get("HS_GROUPED_ASYM_INT2_COEFF_BACKEND", "reference")
        value = str(raw).strip().lower()
        return value if value in ("reference", "body-split", "fast-k0") else "reference"

    @staticmethod
    def _grouped_asym_int2_score_breakdown_enabled() -> bool:
        return os.environ.get("HS_GROUPED_ASYM_INT2_SCORE_BREAKDOWN", "0") == "1"

    def _resolve_compressed_only_restore_mode(self) -> bool:
        if not self.compressed_only_restore_requested:
            return False

        if not bool(getattr(self.config, "compressed_staging", True)):
            raise RuntimeError(
                "[HSOffload] HS_COMPRESSED_ONLY_RESTORE=1 requires hs-compressed-staging so compressed_past can be built."
            )

        if self.store.codec_name == "multi_layer_nlerp":
            raise RuntimeError(
                "[MultiLayerNLERP] HS_COMPRESSED_ONLY_RESTORE=1 is unsupported for multi_layer_nlerp; "
                "use hs_decode_path='rebuild' with HS_COMPRESSED_ONLY_RESTORE=0."
            )
        if self.store.codec_name == "adaptive_shared_hidden_int4":
            raise RuntimeError(
                "[AdaptiveSharedHiddenInt4] HS_COMPRESSED_ONLY_RESTORE=1 is unsupported for "
                "adaptive_shared_hidden_int4; use hs_decode_path='rebuild' with HS_COMPRESSED_ONLY_RESTORE=0."
            )

        if self.store.codec_name in {QBI_CODEC_NAME, QBI_ADAPTIVE_CODEC_NAME}:
            raise RuntimeError(
                "[QBI] HS_COMPRESSED_ONLY_RESTORE=1 is unsupported; "
                "use hs_decode_path='rebuild' with HS_COMPRESSED_ONLY_RESTORE=0."
            )
        if self.store.codec_name in {QBC_FP16_CODEC_NAME, QBC_INT4_CODEC_NAME}:
            raise RuntimeError(
                "[QBC] HS_COMPRESSED_ONLY_RESTORE=1 is unsupported; "
                "use hs_decode_path='rebuild' with HS_COMPRESSED_ONLY_RESTORE=0."
            )
        if self.store.codec_name == QBCLERP_CODEC_NAME:
            if self.decode_path != "fused-kernel":
                raise RuntimeError(
                    "[QBCLERP] HS_COMPRESSED_ONLY_RESTORE=1 requires hs_decode_path='fused-kernel' "
                    f"for qbclerp; got decode_path={self.decode_path!r}. Use HS_COMPRESSED_ONLY_RESTORE=0 "
                    "with hs_decode_path='rebuild'."
                )
            return True
        if self.store.codec_name == ANCHOR_DELTA_INT4_CODEC_NAME:
            if self.decode_path not in {"rebuild", "fused-kernel"}:
                raise RuntimeError(
                    "[AnchorDeltaInt4] HS_COMPRESSED_ONLY_RESTORE=1 supports hs_decode_path='rebuild' "
                    "or 'fused-kernel' for anchor_delta_int4; "
                    f"got decode_path={self.decode_path!r}."
                )
            return True

        if self.decode_path != "fused-kernel":
            raise RuntimeError(
                "[HSOffload] HS_COMPRESSED_ONLY_RESTORE=1 is only supported with hs_decode_path='fused-kernel'; "
                f"decode_path={self.decode_path!r} still requires restored_hidden."
            )

        if not self._env_flag_enabled("HS_M5B_ENCODED_VALUE_ATTN") or not self._env_flag_enabled("HS_M5C_DS_INT4_WV_PROJ"):
            raise RuntimeError(
                "[HSOffload] HS_COMPRESSED_ONLY_RESTORE=1 requires the fused encoded-value path "
                "with HS_M5B_ENCODED_VALUE_ATTN=1 and HS_M5C_DS_INT4_WV_PROJ=1."
            )

        return True

    @staticmethod
    def _m4_unpack_wk_asym_descriptor(desc):
        if desc is None:
            return None
        if isinstance(desc, (list, tuple)):
            if len(desc) == 4:
                wk_q_packed, wk_scale, wk_min, wk_group_size = desc
                return wk_q_packed, wk_scale, wk_min, wk_group_size, None, None, None, None, None
            if len(desc) == 5:
                wk_q_packed, wk_scale, wk_min, wk_group_size, wk_qsum = desc
                return wk_q_packed, wk_scale, wk_min, wk_group_size, wk_qsum, None, None, None, None
            if len(desc) == 9:
                return tuple(desc)
        raise RuntimeError(f"[M4C] Unexpected W_K descriptor format: {type(desc)!r}")

    @staticmethod
    def _m4_build_reordered_wk_descriptor(
        *,
        wk_q_packed: torch.Tensor,
        wk_scale: torch.Tensor,
        wk_min: torch.Tensor,
        wk_qsum: Optional[torch.Tensor],
        num_key_value_heads: int,
        head_dim: int,
        wk_group_size: int,
    ):
        if wk_q_packed is None or wk_scale is None or wk_min is None or wk_qsum is None:
            return None, None, None, None
        if int(num_key_value_heads) <= 0 or int(head_dim) <= 0 or int(wk_group_size) <= 0:
            return None, None, None, None
        if wk_q_packed.dim() != 2 or wk_scale.dim() != 2 or wk_min.dim() != 2 or wk_qsum.dim() != 2:
            return None, None, None, None

        out_dim = int(num_key_value_heads) * int(head_dim)
        if int(wk_q_packed.size(0)) != out_dim:
            return None, None, None, None
        if int(wk_scale.size(0)) != out_dim or int(wk_min.size(0)) != out_dim or int(wk_qsum.size(0)) != out_dim:
            return None, None, None, None

        num_groups = int(wk_scale.size(1))
        if num_groups <= 0:
            return None, None, None, None
        if int(wk_min.size(1)) != num_groups or int(wk_qsum.size(1)) != num_groups:
            return None, None, None, None

        group_bytes = int(wk_group_size) // 2
        if group_bytes <= 0 or int(wk_q_packed.size(1)) != num_groups * group_bytes:
            return None, None, None, None

        wk_q_packed_reordered = (
            wk_q_packed.contiguous()
            .view(int(num_key_value_heads), int(head_dim), num_groups, group_bytes)
            .permute(0, 2, 3, 1)
            .contiguous()
        )
        wk_scale_reordered = (
            wk_scale.contiguous()
            .view(int(num_key_value_heads), int(head_dim), num_groups)
            .permute(0, 2, 1)
            .contiguous()
        )
        wk_min_reordered = (
            wk_min.contiguous()
            .view(int(num_key_value_heads), int(head_dim), num_groups)
            .permute(0, 2, 1)
            .contiguous()
        )
        wk_qsum_reordered = (
            wk_qsum.contiguous()
            .view(int(num_key_value_heads), int(head_dim), num_groups)
            .permute(0, 2, 1)
            .contiguous()
        )
        return (
            wk_q_packed_reordered,
            wk_scale_reordered,
            wk_min_reordered,
            wk_qsum_reordered,
        )

    def _m4_record_groupdot_guard_fail(self, attr_name: str):
        if not attr_name.startswith("_"):
            attr_name = f"_{attr_name}"
        setattr(self, attr_name, getattr(self, attr_name) + 1)

    def _m4_record_groupdot_compare_metrics(self, diff: torch.Tensor):
        diff = diff.float()
        max_abs = float(diff.max().item()) if diff.numel() > 0 else 0.0
        mean_abs = float(diff.mean().item()) if diff.numel() > 0 else 0.0
        self._m4_groupdot_compare_count += 1
        self._m4_groupdot_score_max_abs = max(self._m4_groupdot_score_max_abs, max_abs)
        self._m4_groupdot_score_mean_abs_total += mean_abs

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
        if self.decode_path != "rebuild":
            return False
        if self.compressed_only_restore:
            return False
        if int(q_len) != 1:
            return False
        if getattr(attn_module, "layer_idx", None) is None:
            return False
        return True

    def reset_decode_backend_stats(self):
        self._decode_backend_stats = {
            "decode_attention_entry_calls": 0,
            "rebuild_decode_calls": 0,
            "full_kv_rebuild_fallback_calls": 0,
            "m3c_compressed_score_v_rebuild_calls": 0,
            "m3c_compressed_score_v_rebuild_no_rope_calls": 0,
            "m4_int4_wk_score_attn_calls": 0,
            "m5b_encoded_value_attn_calls": 0,
            "m5c_ds_int4_wv_proj_calls": 0,
            "anchor_delta_calls": 0,
            "anchor_delta_route_calls": 0,
            "anchor_delta_no_rope_calls": 0,
            "anchor_delta_rope_reference_calls": 0,
            "anchor_delta_value_rebuild_calls": 0,
            "anchor_delta_full_reference_calls": 0,
            "anchor_delta_pytorch_fallback_calls": 0,
            "anchor_delta_compressed_only_restore_count": 0,
            "anchor_delta_materialize_from_compressed_count": 0,
            "anchor_delta_materialize_from_compressed_time_s": 0.0,
            "anchor_delta_score_cuda_calls": 0,
            "anchor_delta_score_torch_calls": 0,
            "anchor_delta_score_anchor_torch_calls": 0,
            "anchor_delta_score_tail_torch_calls": 0,
            "anchor_delta_score_cuda_time_s": 0.0,
            "anchor_delta_score_torch_time_s": 0.0,
            "anchor_delta_score_anchor_torch_time_s": 0.0,
            "anchor_delta_score_tail_torch_time_s": 0.0,
            "anchor_delta_value_p_delta_cuda_calls": 0,
            "anchor_delta_value_p_delta_torch_calls": 0,
            "anchor_delta_value_p_delta_cuda_time_s": 0.0,
            "anchor_delta_value_p_delta_torch_time_s": 0.0,
            "anchor_delta_value_p_delta_compare_count": 0,
            "anchor_delta_value_p_delta_compare_failures": 0,
            "anchor_delta_value_p_delta_compare_max_abs": 0.0,
            "anchor_delta_value_p_delta_compare_mean_abs": 0.0,
            "anchor_delta_value_p_delta_compare_rel_l2": 0.0,
            "anchor_delta_rope_reference_time_s": 0.0,
            "anchor_delta_score_backend_last": 0,
            "anchor_delta_compare_count": 0,
            "anchor_delta_compare_failures": 0,
            "anchor_delta_kernel_compare_count": 0,
            "anchor_delta_kernel_compare_failures": 0,
            "anchor_delta_kernel_compare_max_abs": 0.0,
            "anchor_delta_kernel_compare_mean_abs": 0.0,
            "anchor_delta_kernel_compare_rel_l2": 0.0,
            "anchor_delta_model_score_compare_count": 0,
            "anchor_delta_model_score_compare_failures": 0,
            "anchor_delta_model_score_compare_max_abs": 0.0,
            "anchor_delta_model_score_compare_mean_abs": 0.0,
            "anchor_delta_model_score_compare_rel_l2": 0.0,
            "anchor_delta_model_output_compare_count": 0,
            "anchor_delta_model_output_compare_failures": 0,
            "anchor_delta_model_output_compare_max_abs": 0.0,
            "anchor_delta_model_output_compare_mean_abs": 0.0,
            "anchor_delta_model_output_compare_rel_l2": 0.0,
            "anchor_delta_internal_compare_count": 0,
            "anchor_delta_internal_compare_failures": 0,
            "anchor_delta_internal_compare_max_abs": 0.0,
            "anchor_delta_internal_compare_mean_abs": 0.0,
            "anchor_delta_internal_compare_rel_l2": 0.0,
            "anchor_delta_score_compare_count": 0,
            "anchor_delta_score_compare_failures": 0,
            "anchor_delta_score_compare_max_abs": 0.0,
            "anchor_delta_score_compare_mean_abs": 0.0,
            "anchor_delta_score_compare_rel_l2": 0.0,
            "ash_fused_route_calls": 0,
            "ash_fused_kernel_calls": 0,
            "ash_fused_preflight_calls": 0,
            "ash_fused_preflight_pass": 0,
            "ash_fused_preflight_fail": 0,
            "ash_fused_weight_materialize_calls": 0,
            "ash_fused_weight_materialize_failures": 0,
            "ash_fused_fallback_count": 0,
            "ash_fused_late_failures": 0,
            "ash_fused_compare_count": 0,
            "ash_fused_compare_failures": 0,
            "ash_fused_compare_max_abs": 0.0,
            "ash_fused_compare_rel_l2": 0.0,
            "ash_fused_seq_len_total": 0,
            "ash_fused_batch_size_total": 0,
            "qbclerp_fused_route_calls": 0,
            "qbclerp_fused_kernel_calls": 0,
            "qbclerp_fused_preflight_calls": 0,
            "qbclerp_fused_preflight_pass": 0,
            "qbclerp_fused_preflight_fail": 0,
            "qbclerp_fused_weight_materialize_calls": 0,
            "qbclerp_fused_weight_materialize_failures": 0,
            "qbclerp_fused_fallback_count": 0,
            "qbclerp_fused_late_failures": 0,
            "qbclerp_fused_compare_count": 0,
            "qbclerp_fused_compare_failures": 0,
            "qbclerp_fused_compare_max_abs": 0.0,
            "qbclerp_fused_compare_rel_l2": 0.0,
            "qbclerp_fused_seq_len_total": 0,
            "qbclerp_fused_batch_size_total": 0,
            "qbclerp_vdelayed_route_calls": 0,
            "qbclerp_vdelayed_kernel_calls": 0,
            "qbclerp_vdelayed_preflight_calls": 0,
            "qbclerp_vdelayed_preflight_pass": 0,
            "qbclerp_vdelayed_preflight_fail": 0,
            "qbclerp_vdelayed_weight_materialize_calls": 0,
            "qbclerp_vdelayed_weight_materialize_failures": 0,
            "qbclerp_vdelayed_fallback_count": 0,
            "qbclerp_vdelayed_late_failures": 0,
            "qbclerp_vdelayed_v_projection_calls": 0,
            "past_kv_prefetch_submit_count": 0,
            "past_kv_prefetch_hit_count": 0,
            "past_kv_prefetch_fallback_count": 0,
            "past_kv_prefetch_skip_count": 0,
            "past_kv_prefetch_error_count": 0,
            "past_kv_restore_async_submit_count": 0,
            "past_kv_restore_worker_job_count": 0,
            "past_kv_restore_worker_issue_restore_count": 0,
            "past_kv_restore_worker_reuse_restore_count": 0,
            "past_kv_restore_worker_attach_resident_count": 0,
            "past_kv_restore_worker_attach_nonresident_count": 0,
            "past_kv_restore_worker_error_count": 0,
            "past_kv_restore_enqueue_wait_count": 0,
            "past_kv_restore_enqueue_timeout_count": 0,
            "past_kv_restore_async_queue_depth_peak": 0,
            "past_kv_restore_async_submit_time_s": 0.0,
            "past_kv_restore_worker_issue_time_s": 0.0,
            "resident_past_kv_continuation_attach_count": 0,
            "resident_past_kv_restore_reuse_count": 0,
            "resident_past_kv_projection_enqueue_count": 0,
            "resident_past_kv_ready_count": 0,
            "resident_past_kv_fallback_count": 0,
            "nonresident_past_kv_weight_prefetch_submit_count": 0,
            "nonresident_past_kv_continuation_attach_count": 0,
            "nonresident_past_kv_projection_enqueue_count": 0,
            "nonresident_past_kv_ready_count": 0,
            "nonresident_past_kv_fallback_count": 0,
            "wkv_prefetch_available_fastpath_count": 0,
            "wkv_prefetch_inflight_reuse_count": 0,
            "wkv_prefetch_not_available_fetch_count": 0,
            "wkv_prefetch_host_wait_submit_count": 0,
            "wkv_prefetch_submit_duration": 0.0,
            "nonres_enqueue_wait_wkv_thread_duration": 0.0,
            "block_w4a2_calls": 0,
            "block_w4a2_compare_count": 0,
            "block_w4a2_fallback_count": 0,
            "block_w4a2_rope_fused_calls": 0,
            "block_w4a2_rope_transient_calls": 0,
            "block_w4a2_rope_fallback_calls": 0,
            "block_w4a2_rope_fused_empty_encoded_prefix_calls": 0,
            "block_w4a2_rope_score_reference_qhead_calls": 0,
            "block_w4a2_rope_score_kvhead_tile_calls": 0,
            "block_w4a2_rope_score_rope_coeff_head_tile_calls": 0,
            "block_w4a2_rope_score_rope_packed_coeff_head_tile_calls": 0,
            "block_w4a2_rope_score_rope_packed_coeff_head_tile_v2_calls": 0,
            "block_w4a2_rope_score_rope_packed_coeff_head_tile_v2b_calls": 0,
            "block_w4a2_rope_batch_score_calls": 0,
            "block_w4a2_rope_batch_score_fallback_calls": 0,
            "block_w4a2_rope_per_batch_score_calls": 0,
            "block_w4a2_rope_batch_score_bsz_sum": 0,
            "block_w4a2_rope_batch_score_payload_arena_temp_bytes": 0,
            "block_w4a2_rope_batch_score_multi_arena_calls": 0,
            "block_w4a2_rope_batch_score_single_arena_calls": 0,
            "block_w4a2_rope_score_rope_coeff_head_tile_fallback_calls": 0,
        }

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
        if not self._ash_fused_attn_requested():
            if next_step_l0 is not None:
                # Reuse the pre-submitted restore instead of issuing a new one.
                self.prefetched_restores[0] = next_step_l0
            elif self._past_decompress_submit == "layer_restore":
                # For gate_proj mode, layer 0 is either pre-submitted from the
                # previous step or submitted on-demand when its MLP hook fires.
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
                    decode_hidden=not self.compressed_only_restore,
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
                    decode_hidden=not self.compressed_only_restore,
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
        is_llama = model_type == "llama" or self._is_llama_rope_attention_module(attn_module)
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
            and (self._block_rescue_w4a2_verbose_enabled() or os.environ.get("HS_DECODE_PATH_VERBOSE", "0") == "1")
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
        # The only place past-token V gets projected, across every decode
        # path -- rebuild_vdelayed's whole point is to never reach this; if
        # it's requested and this counter is nonzero, that's a silent
        # fallback to full rebuild (see _maybe_prepare_decode_attention_qbclerp_vdelayed).
        self._decode_backend_stats["qbclerp_vdelayed_v_projection_calls"] += 1
        if h_gpu_past is None:
            raise RuntimeError(
                "[HSOffload] Full hidden restore is required to materialize past K/V, but restored_hidden is unavailable. "
                "Disable HS_COMPRESSED_ONLY_RESTORE or use the fused-kernel compressed path only."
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

    def _maybe_prepare_decode_attention_m3c_v_rebuild(
        self,
        attn_module,
        compressed_past,
        query_states,
        key_states,
        value_states,
        h_gpu_past,
        attention_mask,
        kv_seq_len,
        past_len,
        cos,
        sin,
        cos_2d,
        sin_2d,
        rope_apply_fn,
        positional_policy: str = "rope",
        project_past_kv_fn=None,
        compute_dtype=None,
        output_attentions=False,
    ):
        if positional_policy != "rope":
            raise NotImplementedError(
                "[HSOffload] Internal Stage-C routing error: rope-only decode path was called with "
                f"positional_policy={positional_policy!r}. "
                "Use the no-RoPE Stage-C path for OPT-family attention."
            )
        if os.environ.get("HS_M3C_COMPRESSED_SCORE_V_REBUILD", "0") != "1":
            return None

        if output_attentions:
            return None

        if compressed_past is None:
            return None

        if str(getattr(compressed_past, "codec_name", "")) != "grouped_asym_int2_outlier":
            return None

        if query_states.dim() != 4 or key_states.dim() != 4 or value_states.dim() != 4:
            return None

        if int(query_states.size(2)) != 1:
            return None

        layer_idx = int(attn_module.layer_idx)
        max_layer = int(os.environ.get("HS_M3C_COMPRESSED_SCORE_V_REBUILD_MAX_LAYER", "0"))
        if layer_idx > max_layer:
            return None

        try:
            bsz = int(query_states.size(0))
            use_m4_int4_wk_score = os.environ.get("HS_M4_INT4_WK_SCORE_ATTN", "0") == "1"
            descriptor_source = os.environ.get("HS_M4_WK_DESCRIPTOR_SOURCE", "synthetic").strip().lower()
            per_batch_scores = []
            encoded_lens = []
            scores_encoded = None

            if use_m4_int4_wk_score and descriptor_source == "deepspeed":
                scores_encoded, encoded_len = self._m4_collect_scores_ds_int4_wk_asym(
                    attn_module=attn_module,
                    compressed_past=compressed_past,
                    query_states=query_states,
                    cos_2d=cos_2d,
                    sin_2d=sin_2d,
                )
                if scores_encoded is None:
                    return None
                encoded_lens.append(int(encoded_len))

            else:
                for batch_idx in range(bsz):
                    score_ret = self._m3_run_compressed_score_kernel_fp16_wk(
                        attn_module=attn_module,
                        compressed_past=compressed_past,
                        query_states=query_states,
                        cos_2d=cos_2d,
                        sin_2d=sin_2d,
                        batch_idx=batch_idx,
                    )
                    if score_ret is None:
                        return None
                    scores_b, encoded_len_b = score_ret
                    per_batch_scores.append(scores_b)
                    encoded_lens.append(int(encoded_len_b))

            if not encoded_lens:
                return None
            if len(set(encoded_lens)) != 1:
                raise RuntimeError(
                    "[M3C] non-uniform encoded lengths across batch are not supported yet: "
                    f"{encoded_lens}"
                )
            encoded_len = int(encoded_lens[0])
            if scores_encoded is None:
                scores_encoded = torch.stack(per_batch_scores, dim=0).contiguous()
            else:
                scores_encoded = scores_encoded.contiguous()

            if encoded_len > past_len:
                raise RuntimeError(
                    f"[M3C] encoded_len exceeds past_len: {encoded_len} > {past_len}."
                )

            target_dtype = compute_dtype or value_states.dtype

            m5b_attn_enabled = (
                os.environ.get("HS_M5B_ENCODED_VALUE_ATTN", "0") == "1"
                and layer_idx <= int(os.environ.get("HS_M5B_ENCODED_VALUE_MAX_LAYER", "0"))
            )

            if m5b_attn_enabled:
                v_tail, k_tail = self._run_profiled_cuda_call(
                    self._tail_kv_projection_event_pairs,
                    lambda: self._m5_project_v_tail_and_k_tail(
                        attn_module=attn_module,
                        h_gpu_past=h_gpu_past,
                        past_len=past_len,
                        encoded_len=encoded_len,
                        target_dtype=target_dtype,
                        compressed_past=compressed_past,
                    ),
                )
                v_past = None
            else:
                v_past, k_tail = self._m3_project_v_past_and_k_tail(
                    attn_module=attn_module,
                    h_gpu_past=h_gpu_past,
                    past_len=past_len,
                    encoded_len=encoded_len,
                    target_dtype=target_dtype,
                )
                v_tail = None

            tail_len = past_len - encoded_len

            if tail_len > 0:
                tail_position_ids = self.position_ids_history[:, encoded_len:past_len].to(
                    query_states.device
                )
                _, k_tail = rope_apply_fn(k_tail, k_tail, cos, sin, tail_position_ids)

                k_tail_rep = self._repeat_kv_like_llama(
                    k_tail,
                    attn_module.num_key_value_groups,
                )

                scores_tail = torch.matmul(
                    query_states,
                    k_tail_rep.transpose(2, 3),
                )[:, :, 0, :].float() / math.sqrt(attn_module.head_dim)

                scores_past = torch.cat(
                    [scores_encoded.float(), scores_tail.float()],
                    dim=-1,
                )
            else:
                scores_past = scores_encoded.float()

            current_k = self._repeat_kv_like_llama(
                key_states,
                attn_module.num_key_value_groups,
            )

            scores_current = torch.matmul(
                query_states,
                current_k.transpose(2, 3),
            )[:, :, 0, :].float() / math.sqrt(attn_module.head_dim)

            scores_full_before_mask = torch.cat(
                [scores_past, scores_current],
                dim=-1,
            ).view(int(query_states.size(0)), attn_module.num_heads, 1, kv_seq_len)

            if attention_mask is not None:
                scores_full = scores_full_before_mask + attention_mask.float()
            else:
                scores_full = scores_full_before_mask

            attn_weights = self._run_profiled_cuda_call(
                self._softmax_event_pairs,
                lambda: torch.softmax(
                    scores_full,
                    dim=-1,
                    dtype=torch.float32,
                ),
            ).to(query_states.dtype)

            if m5b_attn_enabled:
                attn_output = self._m5b_try_encoded_value_attention_output(
                    attn_module=attn_module,
                    compressed_past=compressed_past,
                    attn_weights=attn_weights,
                    v_tail=v_tail,
                    value_states=value_states,
                    target_dtype=target_dtype,
                )

                if attn_output is None:
                    raise RuntimeError(
                        "[M5B] encoded value attention path was enabled but returned None."
                    )
            else:
                full_v = torch.cat([v_past, value_states], dim=2)
                full_v = self._repeat_kv_like_llama(
                    full_v,
                    attn_module.num_key_value_groups,
                )

                attn_output = torch.matmul(attn_weights, full_v)

            if os.environ.get("HS_M3C_COMPRESSED_SCORE_V_REBUILD_COMPARE", "1") == "1":
                # Correctness oracle only. This intentionally materializes full K/V.
                k_ref, v_ref = self._project_past_kv_for_decode(
                    attn_module=attn_module,
                    h_gpu_past=h_gpu_past,
                    past_len=past_len,
                    target_dtype=target_dtype,
                    project_past_kv_fn=project_past_kv_fn,
                )

                past_position_ids = self.position_ids_history[:, :past_len].to(
                    query_states.device
                )
                _, k_ref = rope_apply_fn(k_ref, k_ref, cos, sin, past_position_ids)

                full_k_ref = torch.cat([k_ref, key_states], dim=2)
                full_k_ref = self._repeat_kv_like_llama(
                    full_k_ref,
                    attn_module.num_key_value_groups,
                )

                scores_ref = torch.matmul(
                    query_states,
                    full_k_ref.transpose(2, 3),
                ).float() / math.sqrt(attn_module.head_dim)

                if attention_mask is not None:
                    scores_ref_masked = scores_ref + attention_mask.float()
                else:
                    scores_ref_masked = scores_ref

                full_v_ref = torch.cat([v_ref, value_states], dim=2)
                full_v_ref = self._repeat_kv_like_llama(
                    full_v_ref,
                    attn_module.num_key_value_groups,
                )

                attn_weights_ref = torch.softmax(
                    scores_ref_masked,
                    dim=-1,
                    dtype=torch.float32,
                ).to(query_states.dtype)

                attn_output_ref = torch.matmul(attn_weights_ref, full_v_ref)

                score_diff = (scores_full.float() - scores_ref_masked.float()).abs()
                output_diff = (attn_output.float() - attn_output_ref.float()).abs()

                score_max_abs = float(score_diff.max().item())
                score_mean_abs = float(score_diff.mean().item())
                output_max_abs = float(output_diff.max().item())
                output_mean_abs = float(output_diff.mean().item())

                if os.environ.get("HS_DECODE_PATH_VERBOSE", "0") == "1":
                    print(
                        "[M3CCompressedScoreVRebuild] "
                        f"layer={layer_idx}, "
                        f"past_len={past_len}, "
                        f"encoded_len={encoded_len}, "
                        f"tail_len={tail_len}, "
                        f"kv_seq_len={kv_seq_len}, "
                        f"attn_output_shape={tuple(attn_output.shape)}",
                        flush=True,
                    )

                if (
                    not math.isfinite(score_max_abs)
                    or not math.isfinite(score_mean_abs)
                    or not math.isfinite(output_max_abs)
                    or not math.isfinite(output_mean_abs)
                ):
                    raise RuntimeError(
                        "[M3CCompressedScoreVRebuild] non-finite compare result"
                    )

                atol = float(os.environ.get("HS_M3C_COMPRESSED_SCORE_V_REBUILD_ATOL", "5e-2"))
                if output_max_abs > atol:
                    print(
                        "[M3CCompressedScoreVRebuild] WARNING: output mismatch exceeds tolerance "
                        f"output_max_abs={output_max_abs:.6e}, atol={atol:.6e}",
                        flush=True,
                    )
                    if os.environ.get("HS_M3C_COMPRESSED_SCORE_V_REBUILD_STRICT", "0") == "1":
                        raise RuntimeError(
                            "[M3CCompressedScoreVRebuild] output mismatch exceeds tolerance"
                        )
            else:
                if os.environ.get("HS_DECODE_PATH_VERBOSE", "0") == "1":
                    print(
                        "[M3CCompressedScoreVRebuild] "
                        f"layer={layer_idx}, past_len={past_len}, encoded_len={encoded_len}, "
                        f"tail_len={tail_len}, kv_seq_len={kv_seq_len}, "
                        f"attn_output_shape={tuple(attn_output.shape)}",
                        flush=True,
                )

            self._decode_backend_stats["m3c_compressed_score_v_rebuild_calls"] += 1

            return HSAttentionRecomputeState(
                attn_output=attn_output,
                kv_seq_len=kv_seq_len,
            )

        except Exception as exc:
            print(
                "[M3CCompressedScoreVRebuild] ERROR: falling back to rebuild path: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
            if os.environ.get("HS_M3C_COMPRESSED_SCORE_V_REBUILD_STRICT", "0") == "1":
                raise
            return None


    @staticmethod
    def _anchor_delta_env_enabled(name: str, default: str = "0") -> bool:
        return str(os.environ.get(name, default)).strip().lower() not in ("", "0", "false", "no", "off")

    def _anchor_delta_materialize_hidden_from_compressed_past(
        self,
        compressed_past,
        past_len: int,
        device,
        target_dtype,
    ) -> torch.Tensor:
        if compressed_past is None or str(getattr(compressed_past, "codec_name", "")) != ANCHOR_DELTA_INT4_CODEC_NAME:
            raise RuntimeError(
                "[AnchorDeltaInt4] HS_COMPRESSED_ONLY_RESTORE=1 requires anchor-delta compressed_past; "
                "got missing or non-anchor_delta view."
            )
        if getattr(compressed_past, "anchor_delta", None) is None:
            raise RuntimeError(
                "[AnchorDeltaInt4] Anchor-delta compressed view is unavailable. "
                "Use --hs-compressed-staging with codec anchor_delta_int4."
            )

        start_s = time.perf_counter()
        codec = self.store.codec
        bsz = len(compressed_past.chunks_by_batch)
        hidden_dim = int(compressed_past.hidden_dim)
        target_dtype = target_dtype or torch.float16
        out = torch.empty((bsz, int(past_len), hidden_dim), device=device, dtype=target_dtype)
        if int(past_len) > 0:
            out.zero_()

        for batch_idx, batch_chunks in enumerate(compressed_past.chunks_by_batch):
            restored_until = 0
            for chunk in batch_chunks:
                meta = codec.payload_metadata(chunk.payload)
                if bool(meta.is_anchor):
                    decoded = codec.decode(
                        chunk.payload,
                        None,
                        int(meta.layer_idx),
                        int(chunk.global_block_id),
                    )
                else:
                    if getattr(chunk, "anchor_payload", None) is None:
                        raise RuntimeError(
                            "[AnchorDeltaInt4] Delta chunk is missing staged anchor_payload: "
                            f"layer={compressed_past.layer_idx}, batch={batch_idx}, block={chunk.global_block_id}."
                        )
                    anchor_hidden = codec.decode(
                        chunk.anchor_payload,
                        None,
                        int(chunk.anchor_layer_idx),
                        int(chunk.anchor_global_block_id),
                    )
                    decoded = codec.decode(
                        chunk.payload,
                        anchor_hidden,
                        int(meta.layer_idx),
                        int(chunk.global_block_id),
                    )
                token_start = int(chunk.token_start)
                token_len = int(decoded.size(0))
                out[batch_idx, token_start: token_start + token_len].copy_(
                    decoded.to(device=device, dtype=target_dtype),
                    non_blocking=True,
                )
                restored_until = max(restored_until, token_start + token_len)

            active_lens = getattr(compressed_past, "active_tail_lens", None)
            active_tail = getattr(compressed_past, "active_tail_gpu", None)
            active_len = int(active_lens[batch_idx].item()) if active_lens is not None else 0
            if active_len > 0:
                if active_tail is None:
                    raise RuntimeError(
                        f"[AnchorDeltaInt4] Active tail lens reports {active_len} tokens but active_tail_gpu is missing."
                    )
                out[batch_idx, restored_until: restored_until + active_len].copy_(
                    active_tail[batch_idx, :active_len].to(device=device, dtype=target_dtype),
                    non_blocking=True,
                )
                restored_until += active_len

            expected = int(compressed_past.past_lens[batch_idx].item())
            if restored_until != expected:
                raise RuntimeError(
                    "[AnchorDeltaInt4] Materialized hidden length mismatch: "
                    f"batch={batch_idx}, restored={restored_until}, expected={expected}."
                )

        if out.is_cuda:
            torch.cuda.synchronize(out.device)
        elapsed_s = time.perf_counter() - start_s
        self._decode_backend_stats["anchor_delta_materialize_from_compressed_count"] += 1
        self._decode_backend_stats["anchor_delta_materialize_from_compressed_time_s"] = (
            self._decode_backend_stats.get("anchor_delta_materialize_from_compressed_time_s", 0.0) + float(elapsed_s)
        )
        if self.compressed_only_restore:
            self._decode_backend_stats["anchor_delta_compressed_only_restore_count"] += 1
        return out

    @staticmethod
    def _anchor_delta_score_backend_from_env() -> str:
        raw = str(os.environ.get("HS_ANCHOR_DELTA_SCORE_BACKEND", "torch")).strip().lower()
        return raw if raw in {"cuda", "torch"} else "torch"

    @staticmethod
    def _anchor_delta_value_backend_from_env() -> str:
        raw = str(os.environ.get("HS_ANCHOR_DELTA_VALUE_BACKEND", "reference")).strip().lower()
        if raw in {"torch", "pytorch"}:
            return "reference"
        return raw if raw in {"cuda", "reference"} else "reference"

    @staticmethod
    def _anchor_delta_backend_code(backend: str) -> int:
        return {"torch": 1, "cuda": 2, "reference": 3}.get(str(backend), 0)

    @staticmethod
    def _anchor_delta_payload_delta_tensors(codec, payload: torch.Tensor):
        meta = codec.payload_metadata(payload)
        if bool(meta.is_anchor):
            raise RuntimeError("[AnchorDeltaInt4] Anchor payload has no delta tensors.")
        scale_start = int(meta.scale_offset)
        scale_end = scale_start + int(meta.scale_bytes)
        q4_start = int(meta.q4_offset)
        q4_end = q4_start + int(meta.q4_bytes)
        if scale_end > int(payload.numel()) or q4_end > int(payload.numel()):
            raise RuntimeError("[AnchorDeltaInt4] Delta payload offsets exceed payload size.")
        scales = payload[scale_start:scale_end].contiguous().view(torch.float16).reshape(
            int(meta.num_token_blocks),
            int(meta.num_dim_blocks),
        )
        packed = payload[q4_start:q4_end].contiguous().view(torch.uint8)
        return meta, packed, scales

    def _anchor_delta_bias_scores_no_rope(self, attn_module, query_b: torch.Tensor, dtype, device):
        bias = getattr(getattr(attn_module, "k_proj", None), "bias", None)
        if bias is None:
            return None
        bias = bias.to(device=device, dtype=torch.float32)
        return torch.sum(
            query_b.to(torch.float32) * bias.view(attn_module.num_heads, attn_module.head_dim),
            dim=-1,
        ).view(attn_module.num_heads, 1)

    def _anchor_delta_scores_no_rope_from_view(
        self,
        attn_module,
        compressed_past,
        query_states: torch.Tensor,
        past_len: int,
        target_dtype,
        compare_kernel: bool = False,
        compare_context: Optional[Dict[str, Any]] = None,
    ) -> torch.Tensor:
        codec = self.store.codec
        device = query_states.device
        bsz = int(query_states.size(0))
        num_heads = int(attn_module.num_heads)
        head_dim = int(attn_module.head_dim)
        hidden_dim = int(compressed_past.hidden_dim)
        scores = torch.empty((bsz, num_heads, int(past_len)), device=device, dtype=torch.float32)
        if int(past_len) > 0:
            scores.fill_(0.0)

        requested_backend = self._anchor_delta_score_backend_from_env()
        cuda_mod = None
        score_backend = requested_backend
        if requested_backend == "cuda":
            cuda_mod = load_anchor_delta_int4_cuda(verbose=True)
            if cuda_mod is None:
                score_backend = "torch"
                if not getattr(self, "_anchor_delta_cuda_unavailable_logged", False):
                    print(
                        "[AnchorDeltaInt4] HS_ANCHOR_DELTA_SCORE_BACKEND=cuda requested, "
                        "but CUDA extension is unavailable; falling back to torch score backend.",
                        flush=True,
                    )
                    self._anchor_delta_cuda_unavailable_logged = True
        self._decode_backend_stats["anchor_delta_score_backend_last"] = self._anchor_delta_backend_code(score_backend)

        wk = self._m3_materialize_projection_weight(
            attn_module=attn_module,
            proj_name="k_proj",
            device=device,
            dtype=target_dtype or query_states.dtype,
        ).to(torch.float32)
        bias = self._m3_materialize_projection_bias(
            attn_module=attn_module,
            proj_name="k_proj",
            device=device,
            dtype=target_dtype or query_states.dtype,
        )
        if bias is not None:
            bias = bias.to(torch.float32)

        for batch_idx, batch_chunks in enumerate(compressed_past.chunks_by_batch):
            query_b = query_states[batch_idx, :, 0, :].to(torch.float32)
            coeff = build_opt_no_rope_hidden_coeff(wk, query_b, num_heads, head_dim)
            bias_scores = self._anchor_delta_bias_scores_no_rope(
                attn_module,
                query_b,
                target_dtype,
                device,
            )
            restored_until = 0
            for chunk in batch_chunks:
                meta = codec.payload_metadata(chunk.payload)
                token_start = int(chunk.token_start)
                if bool(meta.is_anchor):
                    chunk_start_s = time.perf_counter()
                    hidden = codec.decode(chunk.payload, None, int(meta.layer_idx), int(chunk.global_block_id))
                    score_chunk = opt_no_rope_scores_from_hidden_coeff(hidden, coeff)
                    if bias_scores is not None:
                        score_chunk = score_chunk + bias_scores
                    if score_chunk.is_cuda:
                        torch.cuda.synchronize(score_chunk.device)
                    self._decode_backend_stats["anchor_delta_score_anchor_torch_calls"] += 1
                    self._decode_backend_stats["anchor_delta_score_anchor_torch_time_s"] += float(time.perf_counter() - chunk_start_s)
                else:
                    if getattr(chunk, "anchor_payload", None) is None:
                        raise RuntimeError(
                            "[AnchorDeltaInt4] Delta score chunk is missing staged anchor_payload: "
                            f"layer={compressed_past.layer_idx}, batch={batch_idx}, block={chunk.global_block_id}."
                        )
                    anchor_hidden = codec.decode(
                        chunk.anchor_payload,
                        None,
                        int(chunk.anchor_layer_idx),
                        int(chunk.anchor_global_block_id),
                    ).contiguous()
                    if score_backend == "cuda" and cuda_mod is not None:
                        chunk_start_s = time.perf_counter()
                        delta_meta, packed, scales = self._anchor_delta_payload_delta_tensors(codec, chunk.payload)
                        score_chunk = cuda_mod.anchor_delta_score_no_rope(
                            anchor_hidden.contiguous(),
                            packed.contiguous(),
                            scales.contiguous(),
                            coeff.contiguous(),
                            int(delta_meta.token_count),
                            int(delta_meta.hidden_dim),
                            int(delta_meta.token_block_size),
                            int(delta_meta.dim_block_size),
                        )
                        if bias_scores is not None:
                            score_chunk = score_chunk + bias_scores
                        if score_chunk.is_cuda:
                            torch.cuda.synchronize(score_chunk.device)
                        self._decode_backend_stats["anchor_delta_score_cuda_calls"] += 1
                        self._decode_backend_stats["anchor_delta_score_cuda_time_s"] += float(time.perf_counter() - chunk_start_s)
                        if compare_kernel:
                            delta_hidden_ref = codec.decode_delta(chunk.payload)
                            score_ref = anchor_delta_score_no_rope_reference(
                                anchor_hidden=anchor_hidden,
                                delta_hidden=delta_hidden_ref,
                                wk=wk,
                                query_states=query_b,
                                num_heads=num_heads,
                                head_dim=head_dim,
                                bias=bias,
                            )
                            kernel_context = {
                                **dict(compare_context or {}),
                                "batch_idx": int(batch_idx),
                                "chunk_is_anchor": False,
                                "chunk_layer_idx": int(delta_meta.layer_idx),
                                "ref_layer_idx": int(delta_meta.ref_layer_idx),
                                "token_start": int(token_start),
                                "token_len": int(delta_meta.token_count),
                                "global_block_id": int(chunk.global_block_id),
                                "score_backend": "cuda",
                            }
                            self._anchor_delta_compare_and_maybe_raise(
                                "kernel_score",
                                score_chunk,
                                score_ref,
                                oracle="kernel",
                                context=kernel_context,
                            )
                    else:
                        chunk_start_s = time.perf_counter()
                        delta_hidden = codec.decode_delta(chunk.payload)
                        score_chunk = anchor_delta_score_no_rope_reference(
                            anchor_hidden=anchor_hidden,
                            delta_hidden=delta_hidden,
                            wk=wk,
                            query_states=query_b,
                            num_heads=num_heads,
                            head_dim=head_dim,
                            bias=bias,
                        )
                        if score_chunk.is_cuda:
                            torch.cuda.synchronize(score_chunk.device)
                        self._decode_backend_stats["anchor_delta_score_torch_calls"] += 1
                        self._decode_backend_stats["anchor_delta_score_torch_time_s"] += float(time.perf_counter() - chunk_start_s)
                token_len = int(score_chunk.size(-1))
                scores[batch_idx, :, token_start: token_start + token_len] = score_chunk.to(device=device)
                restored_until = max(restored_until, token_start + token_len)

            active_lens = getattr(compressed_past, "active_tail_lens", None)
            active_tail = getattr(compressed_past, "active_tail_gpu", None)
            active_len = int(active_lens[batch_idx].item()) if active_lens is not None else 0
            if active_len > 0:
                if active_tail is None:
                    raise RuntimeError("[AnchorDeltaInt4] active_tail_gpu is missing for no-RoPE score path.")
                chunk_start_s = time.perf_counter()
                h_tail = active_tail[batch_idx:batch_idx + 1, :active_len].to(device=device, dtype=target_dtype)
                k_tail = torch._C._nn.linear(h_tail, wk.to(dtype=target_dtype), bias.to(dtype=target_dtype) if bias is not None else None)
                k_tail = k_tail.view(1, active_len, num_heads, head_dim).transpose(1, 2).contiguous()
                score_tail = torch.matmul(
                    query_states[batch_idx:batch_idx + 1],
                    k_tail.transpose(2, 3),
                )[0, :, 0, :].float()
                if score_tail.is_cuda:
                    torch.cuda.synchronize(score_tail.device)
                self._decode_backend_stats["anchor_delta_score_tail_torch_calls"] += 1
                self._decode_backend_stats["anchor_delta_score_tail_torch_time_s"] += float(time.perf_counter() - chunk_start_s)
                scores[batch_idx, :, restored_until: restored_until + active_len] = score_tail
                restored_until += active_len

            expected = int(compressed_past.past_lens[batch_idx].item())
            if restored_until != expected:
                raise RuntimeError(
                    "[AnchorDeltaInt4] Score token length mismatch: "
                    f"batch={batch_idx}, scored={restored_until}, expected={expected}."
                )
        return scores

    def _anchor_delta_value_p_delta_from_view(
        self,
        compressed_past,
        attn_probs: torch.Tensor,
        compare_value: bool = False,
        compare_context: Optional[Dict[str, Any]] = None,
    ) -> torch.Tensor:
        if attn_probs.dim() != 4:
            raise RuntimeError(
                "[AnchorDeltaInt4] value P@delta expects attn_probs [batch, heads, q_len, kv_seq_len], "
                f"got {tuple(attn_probs.shape)}."
            )
        codec = self.store.codec
        device = attn_probs.device
        bsz = int(attn_probs.size(0))
        num_heads = int(attn_probs.size(1))
        q_len = int(attn_probs.size(2))
        hidden_dim = int(compressed_past.hidden_dim)
        u_delta = torch.zeros((bsz, num_heads, q_len, hidden_dim), device=device, dtype=torch.float32)
        backend = self._anchor_delta_value_backend_from_env()
        cuda_mod = None
        if backend == "cuda":
            cuda_mod = load_anchor_delta_int4_cuda(verbose=True)
            if cuda_mod is None or not hasattr(cuda_mod, "anchor_delta_value_p_delta"):
                msg = (
                    "[AnchorDeltaInt4] HS_ANCHOR_DELTA_VALUE_BACKEND=cuda requested, "
                    "but CUDA extension value kernel is unavailable; falling back to reference P@delta."
                )
                if self._anchor_delta_env_enabled("HS_ANCHOR_DELTA_VALUE_STRICT", "0"):
                    raise RuntimeError(msg)
                if not getattr(self, "_anchor_delta_value_cuda_unavailable_logged", False):
                    print(msg, flush=True)
                    self._anchor_delta_value_cuda_unavailable_logged = True
                backend = "reference"

        for batch_idx, batch_chunks in enumerate(compressed_past.chunks_by_batch):
            if batch_idx >= bsz:
                raise RuntimeError(
                    "[AnchorDeltaInt4] value P@delta batch mismatch: "
                    f"compressed batch {batch_idx} >= attn_probs batch {bsz}."
                )
            for chunk in batch_chunks:
                meta = codec.payload_metadata(chunk.payload)
                if bool(meta.is_anchor):
                    continue
                token_start = int(chunk.token_start)
                token_len = int(meta.token_count)
                token_end = token_start + token_len
                if token_end > int(attn_probs.size(-1)):
                    raise RuntimeError(
                        "[AnchorDeltaInt4] value P@delta token slice exceeds attention length: "
                        f"batch={batch_idx}, start={token_start}, len={token_len}, attn_tokens={attn_probs.size(-1)}."
                    )
                attn_chunk = attn_probs[batch_idx: batch_idx + 1, :, :, token_start: token_end].contiguous()
                delta_meta, packed, scales = self._anchor_delta_payload_delta_tensors(codec, chunk.payload)
                if int(delta_meta.token_count) != token_len or int(delta_meta.hidden_dim) != hidden_dim:
                    raise RuntimeError(
                        "[AnchorDeltaInt4] value P@delta metadata mismatch: "
                        f"token_len={token_len}, meta_tokens={delta_meta.token_count}, "
                        f"hidden_dim={hidden_dim}, meta_hidden={delta_meta.hidden_dim}."
                    )

                if backend == "cuda" and cuda_mod is not None:
                    attn_cuda = attn_chunk
                    if attn_cuda.dtype not in (torch.float16, torch.float32):
                        attn_cuda = attn_cuda.to(torch.float32)
                    start_s = time.perf_counter()
                    u_chunk = cuda_mod.anchor_delta_value_p_delta(
                        attn_cuda.contiguous(),
                        packed.contiguous(),
                        scales.contiguous(),
                        int(delta_meta.token_count),
                        int(delta_meta.hidden_dim),
                        int(delta_meta.token_block_size),
                        int(delta_meta.dim_block_size),
                    )
                    if u_chunk.is_cuda:
                        torch.cuda.synchronize(u_chunk.device)
                    self._decode_backend_stats["anchor_delta_value_p_delta_cuda_calls"] += 1
                    self._decode_backend_stats["anchor_delta_value_p_delta_cuda_time_s"] += float(time.perf_counter() - start_s)
                    if compare_value:
                        ref_start_s = time.perf_counter()
                        delta_hidden_ref = codec.decode_delta(chunk.payload)
                        u_ref = anchor_delta_value_p_delta_reference(attn_chunk, delta_hidden_ref)
                        if u_ref.is_cuda:
                            torch.cuda.synchronize(u_ref.device)
                        self._decode_backend_stats["anchor_delta_value_p_delta_torch_calls"] += 1
                        self._decode_backend_stats["anchor_delta_value_p_delta_torch_time_s"] += float(time.perf_counter() - ref_start_s)
                        self._anchor_delta_compare_and_maybe_raise(
                            "value_p_delta",
                            u_chunk,
                            u_ref,
                            oracle="value_kernel",
                            context={
                                **dict(compare_context or {}),
                                "batch_idx": int(batch_idx),
                                "chunk_is_anchor": False,
                                "chunk_layer_idx": int(delta_meta.layer_idx),
                                "ref_layer_idx": int(delta_meta.ref_layer_idx),
                                "token_start": int(token_start),
                                "token_len": int(token_len),
                                "global_block_id": int(chunk.global_block_id),
                                "value_backend": "cuda",
                            },
                        )
                else:
                    start_s = time.perf_counter()
                    delta_hidden = codec.decode_delta(chunk.payload)
                    u_chunk = anchor_delta_value_p_delta_reference(attn_chunk, delta_hidden)
                    if u_chunk.is_cuda:
                        torch.cuda.synchronize(u_chunk.device)
                    self._decode_backend_stats["anchor_delta_value_p_delta_torch_calls"] += 1
                    self._decode_backend_stats["anchor_delta_value_p_delta_torch_time_s"] += float(time.perf_counter() - start_s)

                u_delta[batch_idx: batch_idx + 1] += u_chunk.to(device=device, dtype=torch.float32)
        return u_delta

    def _anchor_delta_value_output_no_rope_v1(
        self,
        attn_module,
        compressed_past,
        attn_probs: torch.Tensor,
        value_states: torch.Tensor,
        past_len: int,
        target_dtype,
        compare_value: bool = False,
        compare_context: Optional[Dict[str, Any]] = None,
    ) -> torch.Tensor:
        if attn_probs.dim() != 4:
            raise RuntimeError(f"[AnchorDeltaInt4] value v1 expects attn_probs rank 4, got {tuple(attn_probs.shape)}.")
        codec = self.store.codec
        device = attn_probs.device
        bsz = int(attn_probs.size(0))
        num_heads = int(attn_module.num_heads)
        q_len = int(attn_probs.size(2))
        hidden_dim = int(compressed_past.hidden_dim)
        head_dim = int(attn_module.head_dim)
        if int(attn_module.num_key_value_heads) != num_heads:
            raise RuntimeError("[AnchorDeltaInt4] value v1 currently supports OPT-style num_key_value_heads == num_heads only.")

        u_hidden = torch.zeros((bsz, num_heads, q_len, hidden_dim), device=device, dtype=torch.float32)
        u_hidden += self._anchor_delta_value_p_delta_from_view(
            compressed_past=compressed_past,
            attn_probs=attn_probs,
            compare_value=compare_value,
            compare_context=compare_context,
        )

        for batch_idx, batch_chunks in enumerate(compressed_past.chunks_by_batch):
            restored_until = 0
            for chunk in batch_chunks:
                meta = codec.payload_metadata(chunk.payload)
                token_start = int(chunk.token_start)
                token_len = int(meta.token_count)
                token_end = token_start + token_len
                attn_chunk = attn_probs[batch_idx: batch_idx + 1, :, :, token_start: token_end]
                if bool(meta.is_anchor):
                    hidden_base = codec.decode(chunk.payload, None, int(meta.layer_idx), int(chunk.global_block_id))
                else:
                    if getattr(chunk, "anchor_payload", None) is None:
                        raise RuntimeError(
                            "[AnchorDeltaInt4] value v1 delta chunk is missing staged anchor_payload: "
                            f"layer={compressed_past.layer_idx}, batch={batch_idx}, block={chunk.global_block_id}."
                        )
                    hidden_base = codec.decode(
                        chunk.anchor_payload,
                        None,
                        int(chunk.anchor_layer_idx),
                        int(chunk.anchor_global_block_id),
                    )
                u_hidden[batch_idx: batch_idx + 1] += torch.matmul(
                    attn_chunk.to(torch.float32),
                    hidden_base.to(device=device, dtype=torch.float32),
                )
                restored_until = max(restored_until, token_end)

            active_lens = getattr(compressed_past, "active_tail_lens", None)
            active_tail = getattr(compressed_past, "active_tail_gpu", None)
            active_len = int(active_lens[batch_idx].item()) if active_lens is not None else 0
            if active_len > 0:
                if active_tail is None:
                    raise RuntimeError("[AnchorDeltaInt4] value v1 active_tail_gpu is missing.")
                token_end = restored_until + active_len
                h_tail = active_tail[batch_idx: batch_idx + 1, :active_len].to(device=device, dtype=torch.float32)
                attn_tail = attn_probs[batch_idx: batch_idx + 1, :, :, restored_until: token_end].to(torch.float32)
                u_hidden[batch_idx: batch_idx + 1] += torch.matmul(attn_tail, h_tail[0])
                restored_until = token_end

            expected = int(compressed_past.past_lens[batch_idx].item())
            if restored_until != expected:
                raise RuntimeError(
                    "[AnchorDeltaInt4] value v1 token length mismatch: "
                    f"batch={batch_idx}, restored={restored_until}, expected={expected}."
                )

        wv = self._m3_materialize_projection_weight(
            attn_module=attn_module,
            proj_name="v_proj",
            device=device,
            dtype=target_dtype or value_states.dtype,
        ).to(torch.float32)
        if tuple(wv.shape) != (num_heads * head_dim, hidden_dim):
            raise RuntimeError(
                "[AnchorDeltaInt4] value v1 W_V shape mismatch: "
                f"got {tuple(wv.shape)}, expected {(num_heads * head_dim, hidden_dim)}."
            )
        wv_heads = wv.view(num_heads, head_dim, hidden_dim)
        out_past = torch.einsum("bhqd,hed->bhqe", u_hidden, wv_heads)
        vbias = self._m3_materialize_projection_bias(
            attn_module=attn_module,
            proj_name="v_proj",
            device=device,
            dtype=target_dtype or value_states.dtype,
        )
        if vbias is not None:
            bias_heads = vbias.to(torch.float32).view(num_heads, head_dim)
            prob_sum = attn_probs[:, :, :, :past_len].to(torch.float32).sum(dim=-1)
            out_past = out_past + prob_sum.unsqueeze(-1) * bias_heads.view(1, num_heads, 1, head_dim)

        attn_current = attn_probs[:, :, :, past_len:].to(torch.float32)
        if int(attn_current.size(-1)) != int(value_states.size(2)):
            raise RuntimeError(
                "[AnchorDeltaInt4] value v1 current-token length mismatch: "
                f"attn_current={attn_current.size(-1)}, value_states={value_states.size(2)}."
            )
        out_current = torch.matmul(attn_current, value_states.to(torch.float32))
        out = out_past + out_current
        return out.to(dtype=value_states.dtype)

    @staticmethod
    def _anchor_delta_rel_or_abs_fail(metrics: Dict[str, float], atol: float, rel_l2_tol: float) -> bool:
        return bool(float(metrics.get("max_abs", 0.0)) > float(atol) or float(metrics.get("rel_l2", 0.0)) > float(rel_l2_tol))

    @staticmethod
    def _anchor_delta_unravel_index(flat_idx: int, shape) -> tuple:
        if not shape:
            return ()
        idxs = []
        rem = int(flat_idx)
        for size in reversed(tuple(int(s) for s in shape)):
            if size <= 0:
                idxs.append(0)
            else:
                idxs.append(rem % size)
                rem //= size
        return tuple(reversed(idxs))

    def _anchor_delta_compare_metrics_and_diag(
        self,
        approx: torch.Tensor,
        ref: torch.Tensor,
        context: Optional[Dict[str, Any]] = None,
    ):
        context = dict(context or {})
        approx_f = approx.detach().to(torch.float32)
        ref_f = ref.detach().to(torch.float32)
        if tuple(approx_f.shape) != tuple(ref_f.shape):
            raise RuntimeError(
                "[AnchorDeltaInt4] Compare shape mismatch: "
                f"approx={tuple(approx_f.shape)}, ref={tuple(ref_f.shape)}, context={context}."
            )
        diff = (approx_f - ref_f).abs()
        metrics = tensor_error_metrics(approx_f, ref_f)
        if diff.numel() > 0:
            flat_idx = int(torch.argmax(diff.reshape(-1)).item())
            idx_tuple = self._anchor_delta_unravel_index(flat_idx, diff.shape)
            max_err = float(diff.reshape(-1)[flat_idx].item())
        else:
            flat_idx = 0
            idx_tuple = ()
            max_err = 0.0

        score_index = None
        label = str(context.get("label", ""))

        if approx_f.dim() == 4 and "score" in label:
            score_index = {
                "batch": int(idx_tuple[0]),
                "head": int(idx_tuple[1]),
                "query": int(idx_tuple[2]),
                "token": int(idx_tuple[3]),
            }
        elif approx_f.dim() == 4 and ("output" in label or "value" in label):
            score_index = {
                "batch": int(idx_tuple[0]),
                "head": int(idx_tuple[1]),
                "query": int(idx_tuple[2]),
                "dim": int(idx_tuple[3]),
            }
        elif approx_f.dim() == 3 and "score" in label:
            score_index = {
                "batch": int(idx_tuple[0]),
                "head": int(idx_tuple[1]),
                "token": int(idx_tuple[2]),
            }
        elif approx_f.dim() == 3 and "value" in label:
            score_index = {
                "head": int(idx_tuple[0]),
                "query": int(idx_tuple[1]),
                "dim": int(idx_tuple[2]),
            }
        elif approx_f.dim() == 2 and "score" in label:
            score_index = {
                "batch": int(context.get("batch_idx", -1)),
                "head": int(idx_tuple[0]),
                "token": int(idx_tuple[1]),
            }

        diag = {
            **context,
            "approx_dtype": str(approx.dtype),
            "ref_dtype": str(ref.dtype),
            "approx_shape": tuple(int(s) for s in approx.shape),
            "ref_shape": tuple(int(s) for s in ref.shape),
            "approx_max_abs_magnitude": float(approx_f.abs().max().item()) if approx_f.numel() else 0.0,
            "ref_max_abs_magnitude": float(ref_f.abs().max().item()) if ref_f.numel() else 0.0,
            "argmax_error_flat_index": int(flat_idx),
            "argmax_error_index": tuple(int(i) for i in idx_tuple),
            "argmax_error_value": float(max_err),
        }
        if score_index is not None:
            diag["score_index"] = score_index
        return metrics, diag

    def _anchor_delta_print_compare(
        self,
        label: str,
        oracle: str,
        metrics: Dict[str, float],
        diag: Dict[str, Any],
        failed: bool,
    ) -> None:
        print(
            f"[AnchorDeltaInt4] {oracle}:{label} compare: "
            f"max_abs={metrics['max_abs']:.6e}, mean_abs={metrics['mean_abs']:.6e}, "
            f"rel_l2={metrics['rel_l2']:.6e}, cosine={metrics['cosine']:.8f}",
            flush=True,
        )
        debug_enabled = self._anchor_delta_env_enabled("HS_ANCHOR_DELTA_DEBUG_COMPARE", "0")
        debug_limit = int(os.environ.get("HS_ANCHOR_DELTA_DEBUG_COMPARE_LIMIT", "8"))
        printed = int(getattr(self, "_anchor_delta_debug_compare_print_count", 0))
        if failed or (debug_enabled and printed < debug_limit):
            self._anchor_delta_debug_compare_print_count = printed + 1
            diag_parts = [
                f"layer_idx={diag.get('layer_idx')}",
                f"is_anchor_layer={diag.get('is_anchor_layer')}",
                f"chunk_is_anchor={diag.get('chunk_is_anchor')}",
                f"positional_policy={diag.get('positional_policy')}",
                f"score_backend={diag.get('score_backend')}",
                f"value_backend={diag.get('value_backend')}",
                f"past_len={diag.get('past_len')}",
                f"kv_seq_len={diag.get('kv_seq_len')}",
                f"approx_dtype={diag.get('approx_dtype')}",
                f"ref_dtype={diag.get('ref_dtype')}",
                f"approx_max_abs_magnitude={diag.get('approx_max_abs_magnitude'):.6e}",
                f"ref_max_abs_magnitude={diag.get('ref_max_abs_magnitude'):.6e}",
                f"argmax_error_flat_index={diag.get('argmax_error_flat_index')}",
                f"argmax_error_index={diag.get('argmax_error_index')}",
            ]
            if "score_index" in diag:
                diag_parts.append(f"score_index={diag.get('score_index')}")
            for key in ("batch_idx", "token_start", "token_len", "global_block_id", "chunk_layer_idx", "ref_layer_idx"):
                if key in diag:
                    diag_parts.append(f"{key}={diag.get(key)}")
            print("[AnchorDeltaInt4] compare diagnostics: " + ", ".join(diag_parts), flush=True)

    def _anchor_delta_record_compare_stats(self, prefix: str, metrics: Dict[str, float], failed: bool) -> None:
        count_key = f"{prefix}_compare_count"
        fail_key = f"{prefix}_compare_failures"
        max_key = f"{prefix}_compare_max_abs"
        mean_key = f"{prefix}_compare_mean_abs"
        rel_l2_key = f"{prefix}_compare_rel_l2"

        self._decode_backend_stats[count_key] = int(self._decode_backend_stats.get(count_key, 0)) + 1

        if failed:
            self._decode_backend_stats[fail_key] = int(self._decode_backend_stats.get(fail_key, 0)) + 1
        else:
            self._decode_backend_stats.setdefault(fail_key, 0)

        self._decode_backend_stats[max_key] = max(
            float(self._decode_backend_stats.get(max_key, 0.0)),
            float(metrics["max_abs"]),
        )
        self._decode_backend_stats[mean_key] = float(metrics["mean_abs"])
        self._decode_backend_stats[rel_l2_key] = float(metrics["rel_l2"])

    def _anchor_delta_compare_and_maybe_raise(
        self,
        label: str,
        approx: torch.Tensor,
        ref: torch.Tensor,
        *,
        oracle: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, float]:
        context = dict(context or {})
        context["label"] = label
        metrics, diag = self._anchor_delta_compare_metrics_and_diag(approx, ref, context=context)
        self._decode_backend_stats["anchor_delta_compare_count"] += 1

        strict = self._anchor_delta_env_enabled("HS_ANCHOR_DELTA_STRICT", "0")
        failed = False
        fatal = False
        failure_msg = ""

        if oracle == "kernel":
            atol = float(os.environ.get("HS_ANCHOR_DELTA_KERNEL_ATOL", "2e-3"))
            rtol = float(os.environ.get("HS_ANCHOR_DELTA_KERNEL_RTOL", "1e-4"))
            ref_mag = max(float(diag.get("ref_max_abs_magnitude", 0.0)), 1.0)
            threshold = atol + rtol * ref_mag
            failed = float(metrics["max_abs"]) > threshold
            fatal = failed and strict
            self._anchor_delta_record_compare_stats("anchor_delta_kernel", metrics, failed)
            failure_msg = (
                f"kernel formula compare exceeded tolerance: max_abs={metrics['max_abs']:.6e}, "
                f"threshold={threshold:.6e}, atol={atol:.6e}, rtol={rtol:.6e}"
            )
        elif oracle == "model_score":
            score_atol = float(os.environ.get("HS_ANCHOR_DELTA_SCORE_ATOL", "1e-1"))
            rel_l2_tol = float(os.environ.get("HS_ANCHOR_DELTA_SCORE_REL_L2_TOL", "1e-3"))

            # Raw score max_abs can differ because hidden-coeff score and rebuild-K score
            # use different FP16/FP32 accumulation orders. Do not fail on max_abs alone.
            # But rel_l2 exceeding tolerance is a semantic mismatch and should be fatal in strict mode.
            failed = float(metrics["rel_l2"]) > rel_l2_tol
            fatal = failed and strict

            if float(metrics["max_abs"]) > score_atol and not failed:
                diag["score_max_abs_warning_atol"] = score_atol

            self._anchor_delta_record_compare_stats("anchor_delta_model_score", metrics, failed)

            failure_msg = (
                f"model score rel_l2 exceeded tolerance: rel_l2={metrics['rel_l2']:.6e}, "
                f"score_rel_l2_tol={rel_l2_tol:.6e}, "
                f"raw_score_max_abs={metrics['max_abs']:.6e}, "
                f"score_atol_diagnostic={score_atol:.6e}"
            )
        elif oracle == "value_kernel":
            value_atol = float(os.environ.get("HS_ANCHOR_DELTA_VALUE_KERNEL_ATOL", "2e-3"))
            value_rel_l2_tol = float(os.environ.get("HS_ANCHOR_DELTA_VALUE_KERNEL_REL_L2_TOL", "5e-4"))
            failed = self._anchor_delta_rel_or_abs_fail(metrics, value_atol, value_rel_l2_tol)
            fatal = failed and self._anchor_delta_env_enabled("HS_ANCHOR_DELTA_VALUE_STRICT", "0")
            self._anchor_delta_record_compare_stats("anchor_delta_value_p_delta", metrics, failed)
            failure_msg = (
                f"value P@delta kernel compare exceeded tolerance: max_abs={metrics['max_abs']:.6e}, "
                f"rel_l2={metrics['rel_l2']:.6e}, value_atol={value_atol:.6e}, "
                f"value_rel_l2_tol={value_rel_l2_tol:.6e}"
            )
        elif oracle == "internal":
            atol = float(os.environ.get("HS_ANCHOR_DELTA_INTERNAL_ATOL", "1e-3"))
            rel_l2_tol = float(os.environ.get("HS_ANCHOR_DELTA_INTERNAL_REL_L2_TOL", "1e-4"))
            failed = self._anchor_delta_rel_or_abs_fail(metrics, atol, rel_l2_tol)
            fatal = failed and strict
            self._anchor_delta_record_compare_stats("anchor_delta_internal", metrics, failed)
            failure_msg = (
                f"internal sanity compare exceeded tolerance: max_abs={metrics['max_abs']:.6e}, "
                f"rel_l2={metrics['rel_l2']:.6e}, atol={atol:.6e}, rel_l2_tol={rel_l2_tol:.6e}"
            )
        elif oracle == "model_output":
            output_atol = float(os.environ.get("HS_ANCHOR_DELTA_OUTPUT_ATOL", "5e-3"))
            output_rel_l2_tol = float(os.environ.get("HS_ANCHOR_DELTA_OUTPUT_REL_L2_TOL", "1e-3"))
            failed = self._anchor_delta_rel_or_abs_fail(metrics, output_atol, output_rel_l2_tol)
            fatal = failed and strict
            self._anchor_delta_record_compare_stats("anchor_delta_model_output", metrics, failed)
            failure_msg = (
                f"model output compare exceeded tolerance: max_abs={metrics['max_abs']:.6e}, "
                f"rel_l2={metrics['rel_l2']:.6e}, output_atol={output_atol:.6e}, "
                f"output_rel_l2_tol={output_rel_l2_tol:.6e}"
            )
        else:
            failed = False
            fatal = False

        if failed:
            self._decode_backend_stats["anchor_delta_compare_failures"] += 1
        self._anchor_delta_print_compare(label, oracle, metrics, diag, failed=failed)
        if fatal:
            raise RuntimeError(f"[AnchorDeltaInt4] {failure_msg}; diagnostics={diag}")
        return metrics

    def _maybe_prepare_decode_attention_anchor_delta(
        self,
        attn_module,
        compressed_past,
        query_states,
        query_states_ticket,
        wait_query_fn,
        key_states,
        value_states,
        h_gpu_past,
        attention_mask,
        kv_seq_len,
        past_len,
        position_ids,
        positional_policy: str,
        rope_apply_fn,
        cos,
        sin,
        project_past_kv_fn=None,
        compute_dtype=None,
        output_attentions=False,
    ):
        if self.store.codec_name != ANCHOR_DELTA_INT4_CODEC_NAME:
            return None
        if not self._anchor_delta_env_enabled("HS_ANCHOR_DELTA_FUSED_ATTN", "0"):
            return None
        if output_attentions:
            if self.compressed_only_restore:
                raise RuntimeError("[AnchorDeltaInt4] output_attentions is not supported with compressed-only anchor-delta restore.")
            return None
        if compressed_past is None or str(getattr(compressed_past, "codec_name", "")) != ANCHOR_DELTA_INT4_CODEC_NAME:
            if self.compressed_only_restore:
                raise RuntimeError(
                    "[AnchorDeltaInt4] HS_COMPRESSED_ONLY_RESTORE=1 requires an anchor-delta compressed view "
                    "for the fused anchor-delta route."
                )
            return None

        try:
            layer_idx = int(attn_module.layer_idx)
            target_dtype = compute_dtype or value_states.dtype
            route_score_backend = self._anchor_delta_score_backend_from_env()
            route_value_backend = self._anchor_delta_value_backend_from_env()
            self._decode_backend_stats["anchor_delta_score_backend_last"] = self._anchor_delta_backend_code(
                route_score_backend
            )
            compare_default = "1" if self._anchor_delta_env_enabled("HS_ANCHOR_DELTA_COMPARE", "0") else "0"
            compare_kernel_enabled = self._anchor_delta_env_enabled(
                "HS_ANCHOR_DELTA_COMPARE_KERNEL",
                compare_default,
            )
            compare_model_enabled = self._anchor_delta_env_enabled(
                "HS_ANCHOR_DELTA_COMPARE_MODEL",
                compare_default,
            )
            compare_value_enabled = self._anchor_delta_env_enabled("HS_ANCHOR_DELTA_VALUE_COMPARE", "0")
            use_value_v1 = self._anchor_delta_env_enabled("HS_ANCHOR_DELTA_USE_VALUE_V1", "0")
            rope_compare_enabled = (
                positional_policy == "rope"
                and self._anchor_delta_env_enabled("HS_ANCHOR_DELTA_ROPE_COMPARE", "0")
            )

            # Value-v1 should not materialize the full reconstructed hidden cache on the
            # production path. We only need h_gpu_past for:
            #   1. RoPE/reference route,
            #   2. default rebuild/reference value path,
            #   3. model/rope debug compare.
            need_h_gpu_past = bool(
                positional_policy == "rope"
                or (positional_policy == "none" and not use_value_v1)
                or compare_model_enabled
                or rope_compare_enabled
            )
            is_anchor_layer = (
                bool(self.store.codec.is_anchor_layer(layer_idx))
                if hasattr(self.store.codec, "is_anchor_layer")
                else False
            )
            base_compare_context = {
                "layer_idx": int(layer_idx),
                "is_anchor_layer": bool(is_anchor_layer),
                "chunk_is_anchor": bool(is_anchor_layer),
                "positional_policy": str(positional_policy),
                "score_backend": str(route_score_backend),
                "value_backend": str(route_value_backend),
                "past_len": int(past_len),
                "kv_seq_len": int(kv_seq_len),
            }
            query_states = self._resolve_decode_query_states(
                attn_module=attn_module,
                key_states=key_states,
                query_states=query_states,
                query_states_ticket=query_states_ticket,
                wait_query_fn=wait_query_fn,
            )
            if not self._anchor_delta_pytorch_fallback_logged:
                print(
                    "[AnchorDeltaInt4] anchor/delta attention route active "
                    f"(score_backend={route_score_backend}; value_backend={route_value_backend}; "
                    f"use_value_v1={int(use_value_v1)}; "
                    "value_path=rebuild/reference unless HS_ANCHOR_DELTA_USE_VALUE_V1=1).",
                    flush=True,
                )
                self._anchor_delta_pytorch_fallback_logged = True

            if need_h_gpu_past:
                if h_gpu_past is None:
                    h_gpu_past = self._anchor_delta_materialize_hidden_from_compressed_past(
                        compressed_past=compressed_past,
                        past_len=past_len,
                        device=value_states.device,
                        target_dtype=target_dtype,
                    )
                else:
                    h_gpu_past = h_gpu_past[:, :past_len, :].to(
                        device=value_states.device,
                        dtype=target_dtype,
                    )
            else:
                # Important for HS_ANCHOR_DELTA_USE_VALUE_V1=1:
                # keep this None so accidental use of the rebuild value path fails loudly.
                h_gpu_past = None

            if positional_policy == "rope":
                rope_reference_start_s = time.perf_counter()
                query_states, key_states = rope_apply_fn(query_states, key_states, cos, sin, position_ids)
                k_past, v_past = self._project_past_kv_for_decode(
                    attn_module,
                    h_gpu_past,
                    past_len,
                    target_dtype,
                    project_past_kv_fn=project_past_kv_fn,
                )
                past_position_ids = self.position_ids_history[:, :past_len].to(query_states.device)
                _, k_past = rope_apply_fn(k_past, k_past, cos, sin, past_position_ids)
                full_k = torch.cat([k_past, key_states], dim=2)
                full_v = torch.cat([v_past, value_states], dim=2)
                full_k = self._repeat_kv_like_llama(full_k, attn_module.num_key_value_groups)
                full_v = self._repeat_kv_like_llama(full_v, attn_module.num_key_value_groups)
                scores_full = torch.matmul(query_states, full_k.transpose(2, 3)).float() / math.sqrt(attn_module.head_dim)
                if scores_full.is_cuda:
                    torch.cuda.synchronize(scores_full.device)
                self._decode_backend_stats["anchor_delta_rope_reference_calls"] += 1
                self._decode_backend_stats["anchor_delta_rope_reference_time_s"] += float(
                    time.perf_counter() - rope_reference_start_s
                )
            else:
                if int(attn_module.num_key_value_heads) != int(attn_module.num_heads):
                    return None
                scores_past = self._anchor_delta_scores_no_rope_from_view(
                    attn_module=attn_module,
                    compressed_past=compressed_past,
                    query_states=query_states,
                    past_len=past_len,
                    target_dtype=target_dtype,
                    compare_kernel=bool(compare_kernel_enabled),
                    compare_context=base_compare_context,
                )
                self._decode_backend_stats["anchor_delta_no_rope_calls"] += 1
                scores_current = torch.matmul(
                    query_states,
                    key_states.transpose(2, 3),
                )[:, :, 0, :].float()
                scores_full = torch.cat([scores_past, scores_current], dim=-1).view(
                    int(query_states.size(0)),
                    int(attn_module.num_heads),
                    1,
                    int(kv_seq_len),
                )
                v_past = None
                full_v = None

                if not use_value_v1:
                    if h_gpu_past is None:
                        raise RuntimeError("[AnchorDeltaInt4] rebuild value path requires h_gpu_past.")
                    v_past = self._m3_project_hidden_with_projection(
                        attn_module=attn_module,
                        hidden_states=h_gpu_past[:, :past_len, :],
                        proj_name="v_proj",
                        target_dtype=target_dtype,
                    )
                    full_v = torch.cat([v_past, value_states], dim=2)

            scores_before_mask = scores_full
            if attention_mask is not None:
                scores_full = scores_full + attention_mask.float()
            attn_weights = torch.softmax(scores_full, dim=-1, dtype=torch.float32).to(query_states.dtype)
            value_probe_enabled = bool(
                positional_policy == "none"
                and (route_value_backend == "cuda" or compare_value_enabled or use_value_v1)
            )
            if use_value_v1:
                if positional_policy != "none":
                    raise RuntimeError(
                        "[AnchorDeltaInt4] HS_ANCHOR_DELTA_USE_VALUE_V1=1 currently supports OPT/no-RoPE only."
                    )
                attn_output = self._anchor_delta_value_output_no_rope_v1(
                    attn_module=attn_module,
                    compressed_past=compressed_past,
                    attn_probs=attn_weights,
                    value_states=value_states,
                    past_len=past_len,
                    target_dtype=target_dtype,
                    compare_value=bool(compare_value_enabled),
                    compare_context=base_compare_context,
                )
            else:
                if full_v is None:
                    raise RuntimeError("[AnchorDeltaInt4] full_v is missing for rebuild/reference value path.")
                attn_output = torch.matmul(attn_weights, full_v)
                if value_probe_enabled:
                    _ = self._anchor_delta_value_p_delta_from_view(
                        compressed_past=compressed_past,
                        attn_probs=attn_weights,
                        compare_value=bool(compare_value_enabled),
                        compare_context=base_compare_context,
                    )

            if compare_model_enabled or rope_compare_enabled:
                if h_gpu_past is None:
                    h_gpu_past = self._anchor_delta_materialize_hidden_from_compressed_past(
                        compressed_past=compressed_past,
                        past_len=past_len,
                        device=value_states.device,
                        target_dtype=target_dtype,
                    )

                k_ref, v_ref = self._project_past_kv_for_decode(
                    attn_module,
                    h_gpu_past,
                    past_len,
                    target_dtype,
                    project_past_kv_fn=project_past_kv_fn,
                )
                sanity_kv_enabled = self._anchor_delta_env_enabled("HS_ANCHOR_DELTA_COMPARE_KV", "0")

                if sanity_kv_enabled and positional_policy == "none":
                    if v_past is None:
                        # In value-v1 mode the production route intentionally does not build
                        # v_past. Build it only for this debug sanity check.
                        v_past_debug = self._m3_project_hidden_with_projection(
                            attn_module=attn_module,
                            hidden_states=h_gpu_past[:, :past_len, :],
                            proj_name="v_proj",
                            target_dtype=target_dtype,
                        )
                    else:
                        v_past_debug = v_past

                    self._anchor_delta_compare_and_maybe_raise(
                        "past_v",
                        v_past_debug,
                        v_ref,
                        oracle="internal",
                        context={**base_compare_context, "label": "past_v"},
                    )
                key_ref = key_states
                query_ref = query_states
                if positional_policy == "rope":
                    past_position_ids = self.position_ids_history[:, :past_len].to(query_states.device)
                    _, k_ref = rope_apply_fn(k_ref, k_ref, cos, sin, past_position_ids)
                    full_k_ref = torch.cat([k_ref, key_ref], dim=2)
                    full_v_ref = torch.cat([v_ref, value_states], dim=2)
                    full_k_ref = self._repeat_kv_like_llama(full_k_ref, attn_module.num_key_value_groups)
                    full_v_ref = self._repeat_kv_like_llama(full_v_ref, attn_module.num_key_value_groups)
                    scores_ref_raw = torch.matmul(query_ref, full_k_ref.transpose(2, 3)).float() / math.sqrt(attn_module.head_dim)
                else:
                    full_k_ref = torch.cat([k_ref, key_ref], dim=2)
                    full_v_ref = torch.cat([v_ref, value_states], dim=2)
                    scores_ref_raw = torch.matmul(query_ref, full_k_ref.transpose(2, 3)).float()
                scores_ref = scores_ref_raw
                if attention_mask is not None:
                    scores_ref = scores_ref + attention_mask.float()
                attn_ref = torch.softmax(scores_ref, dim=-1, dtype=torch.float32).to(query_states.dtype)
                output_ref = torch.matmul(attn_ref, full_v_ref)
                self._anchor_delta_compare_and_maybe_raise(
                    "model_score",
                    scores_before_mask,
                    scores_ref_raw,
                    oracle="model_score",
                    context=base_compare_context,
                )
                self._anchor_delta_compare_and_maybe_raise(
                    "model_output",
                    attn_output,
                    output_ref,
                    oracle="model_output",
                    context=base_compare_context,
                )

            self._decode_backend_stats["anchor_delta_calls"] += 1
            self._decode_backend_stats["anchor_delta_route_calls"] += 1

            if use_value_v1:
                # Value v1 uses compressed-domain P@delta plus torch anchor/current terms.
                pass
            else:
                # Default value path still uses rebuilt/reference V. Score may still be CUDA.
                self._decode_backend_stats["anchor_delta_value_rebuild_calls"] += 1

            if positional_policy == "rope":
                # LLaMA route is currently full reference/torch RoPE.
                self._decode_backend_stats["anchor_delta_full_reference_calls"] += 1
                self._decode_backend_stats["anchor_delta_pytorch_fallback_calls"] += 1
            elif int(self._decode_backend_stats.get("anchor_delta_score_cuda_calls", 0)) == 0:
                # No-RoPE route without CUDA score backend.
                self._decode_backend_stats["anchor_delta_pytorch_fallback_calls"] += 1

            return HSAttentionRecomputeState(attn_output=attn_output, kv_seq_len=kv_seq_len)

        except Exception as exc:
            print(
                "[AnchorDeltaInt4] ERROR: anchor/delta route failed; falling back to rebuild path: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
            if self._anchor_delta_env_enabled("HS_ANCHOR_DELTA_STRICT", "0"):
                raise
            return None


    def _ash_fused_route_fallback(self, reason: str, *, h_gpu_past=None, ash_static_layout=None):
        self._decode_backend_stats["ash_fused_late_failures"] += 1
        self._decode_backend_stats["ash_fused_fallback_count"] += 1
        if self._ash_fused_strict_enabled():
            raise RuntimeError(f"[ASHFused] unsupported: {reason}")
        if h_gpu_past is None:
            if ash_static_layout is not None:
                raise RuntimeError(
                    "[ASHFused] ASH fused preflight passed but late fused preparation failed after no-restore; "
                    f"this is a preflight bug: {reason}"
                )
            raise RuntimeError(f"[ASHFused] fused attention route cannot fallback because restored_hidden is unavailable: {reason}")
        if self._ash_fused_verbose_enabled():
            print(f"[ASHFused] fallback to rebuild: {reason}", flush=True)
        return None

    def _maybe_prepare_decode_attention_ash_fused(
        self,
        attn_module,
        *,
        ash_static_layout,
        query_states,
        query_states_ticket,
        wait_query_fn,
        key_states,
        value_states,
        h_gpu_past,
        attention_mask,
        kv_seq_len: int,
        past_len: int,
        past_lens,
        position_ids,
        positional_policy: str,
        rope_apply_fn,
        cos,
        sin,
        cos_2d,
        sin_2d,
        compute_dtype=None,
        output_attentions=False,
    ):
        if not self._ash_fused_attn_requested():
            return None
        self._decode_backend_stats["ash_fused_route_calls"] += 1
        layer_idx = int(attn_module.layer_idx)
        if ash_static_layout is None:
            return self._ash_fused_route_fallback("ASH static layout missing from decode context", h_gpu_past=h_gpu_past, ash_static_layout=ash_static_layout)
        if output_attentions:
            return self._ash_fused_route_fallback("output_attentions=True is not supported", h_gpu_past=h_gpu_past, ash_static_layout=ash_static_layout)
        if positional_policy != "rope" or rope_apply_fn is None:
            return self._ash_fused_route_fallback("only LLaMA/RoPE decode is supported", h_gpu_past=h_gpu_past, ash_static_layout=ash_static_layout)
        if key_states is None or value_states is None:
            return self._ash_fused_route_fallback("current key/value states are missing", h_gpu_past=h_gpu_past, ash_static_layout=ash_static_layout)
        if key_states.dim() != 4 or int(key_states.size(2)) != 1:
            return self._ash_fused_route_fallback(
                f"only q_len=1 decode is supported, got key_states shape {tuple(key_states.shape)}",
                h_gpu_past=h_gpu_past,
                ash_static_layout=ash_static_layout,
            )
        mask_ok, mask_reason = self._ash_fused_attention_mask_supported(
            attention_mask,
            bsz=int(key_states.size(0)),
            q_len=int(key_states.size(2)),
            expected_kv_len=int(kv_seq_len),
        )
        if not mask_ok:
            return self._ash_fused_route_fallback(mask_reason, h_gpu_past=h_gpu_past, ash_static_layout=ash_static_layout)
        num_heads = int(getattr(attn_module, "num_heads", 0))
        num_key_value_heads = int(getattr(attn_module, "num_key_value_heads", 0))
        head_dim = int(getattr(attn_module, "head_dim", 0))
        if num_heads <= 0 or num_key_value_heads <= 0 or head_dim <= 0:
            return self._ash_fused_route_fallback("invalid attention head metadata", h_gpu_past=h_gpu_past, ash_static_layout=ash_static_layout)
        if num_heads % num_key_value_heads != 0:
            return self._ash_fused_route_fallback("num_heads must be divisible by num_key_value_heads", h_gpu_past=h_gpu_past, ash_static_layout=ash_static_layout)
        if head_dim > 256:
            return self._ash_fused_route_fallback("reference fused kernel currently supports head_dim <= 256", h_gpu_past=h_gpu_past, ash_static_layout=ash_static_layout)
        k_proj = getattr(attn_module, "k_proj", None)
        v_proj = getattr(attn_module, "v_proj", None)
        if getattr(k_proj, "bias", None) is not None or getattr(v_proj, "bias", None) is not None:
            return self._ash_fused_route_fallback("k_proj/v_proj bias is not supported by the reference fused kernel", h_gpu_past=h_gpu_past, ash_static_layout=ash_static_layout)
        k_weight, reason = self._ash_fused_materialize_projection_weight(
            attn_module,
            "k_proj",
            device=value_states.device,
            expected_hidden_dim=int(ash_static_layout.hidden_dim),
        )
        if reason:
            return self._ash_fused_route_fallback(f"k_proj materialization failed: {reason}", h_gpu_past=h_gpu_past, ash_static_layout=ash_static_layout)
        v_weight, reason = self._ash_fused_materialize_projection_weight(
            attn_module,
            "v_proj",
            device=value_states.device,
            expected_hidden_dim=int(ash_static_layout.hidden_dim),
        )
        if reason:
            return self._ash_fused_route_fallback(f"v_proj materialization failed: {reason}", h_gpu_past=h_gpu_past, ash_static_layout=ash_static_layout)
        if tuple(v_weight.shape) != tuple(k_weight.shape):
            return self._ash_fused_route_fallback("v_weight shape must match k_weight shape", h_gpu_past=h_gpu_past, ash_static_layout=ash_static_layout)
        if self.position_ids_history is None or self.position_ids_history.size(1) < past_len:
            return self._ash_fused_route_fallback("position_ids_history is missing or shorter than past_len", h_gpu_past=h_gpu_past, ash_static_layout=ash_static_layout)

        query_states = self._resolve_decode_query_states(
            attn_module=attn_module,
            key_states=key_states,
            query_states=query_states,
            query_states_ticket=query_states_ticket,
            wait_query_fn=wait_query_fn,
        )
        query_rope, current_key_rope = rope_apply_fn(query_states, key_states, cos, sin, position_ids)
        self.observe_decode_tensor(layer_idx, "query_states_after_rope", query_rope)
        self.observe_decode_tensor(layer_idx, "key_states_after_rope", current_key_rope)
        token_positions = self.position_ids_history[:, :past_len].to(device=query_rope.device, dtype=torch.long).contiguous()
        seq_lens = past_lens.to(device=query_rope.device, dtype=torch.long).contiguous()
        scale = 1.0 / math.sqrt(float(head_dim))

        try:
            from .ash_static_cuda import ash_fused_attn_ref
        except Exception as exc:
            return self._ash_fused_route_fallback(f"failed to import ASH fused CUDA wrapper: {exc}", h_gpu_past=h_gpu_past, ash_static_layout=ash_static_layout)

        with nvtx_range(f"ASH_FUSED_ATTN_REF_L{layer_idx}"):
            attn_output = ash_fused_attn_ref(
                ash_static_layout,
                layer_idx=layer_idx,
                query_states=query_rope,
                k_weight=k_weight,
                v_weight=v_weight,
                cos=cos_2d,
                sin=sin_2d,
                position_ids=position_ids,
                token_positions=token_positions,
                seq_lens=seq_lens,
                current_key_states=current_key_rope,
                current_value_states=value_states,
                attention_mask=attention_mask,
                num_heads=num_heads,
                num_key_value_heads=num_key_value_heads,
                head_dim=head_dim,
                scale=scale,
            )
        self._decode_backend_stats["ash_fused_kernel_calls"] += 1
        self._decode_backend_stats["ash_fused_seq_len_total"] += int(past_len)
        self._decode_backend_stats["ash_fused_batch_size_total"] += int(query_rope.size(0))

        if self._env_flag_enabled("HS_ASH_FUSED_COMPARE"):
            try:
                from .ash_static import ash_static_rebuild_attention_reference

                ref = ash_static_rebuild_attention_reference(
                    ash_static_layout,
                    layer_idx=layer_idx,
                    query_states=query_rope,
                    k_weight=k_weight,
                    v_weight=v_weight,
                    cos=cos_2d,
                    sin=sin_2d,
                    position_ids=position_ids,
                    token_positions=token_positions,
                    seq_lens=seq_lens,
                    current_key_states=current_key_rope,
                    current_value_states=value_states,
                    attention_mask=attention_mask,
                    num_heads=num_heads,
                    num_key_value_heads=num_key_value_heads,
                    head_dim=head_dim,
                    scale=scale,
                    use_cuda_decode=True,
                    output_dtype=attn_output.dtype,
                )
                metrics = tensor_error_metrics(attn_output, ref)
                max_abs = float(metrics.get("max_abs", 0.0))
                rel_l2 = float(metrics.get("rel_l2", 0.0))
                self._decode_backend_stats["ash_fused_compare_count"] += 1
                self._decode_backend_stats["ash_fused_compare_max_abs"] = max(
                    float(self._decode_backend_stats.get("ash_fused_compare_max_abs", 0.0)),
                    max_abs,
                )
                self._decode_backend_stats["ash_fused_compare_rel_l2"] = max(
                    float(self._decode_backend_stats.get("ash_fused_compare_rel_l2", 0.0)),
                    rel_l2,
                )
                atol = float(os.environ.get("HS_ASH_FUSED_COMPARE_ATOL", "5e-2"))
                rel_tol = float(os.environ.get("HS_ASH_FUSED_COMPARE_REL_L2_TOL", "5e-3"))
                failed = (max_abs > atol) or (rel_l2 > rel_tol) or (not math.isfinite(max_abs)) or (not math.isfinite(rel_l2))
                if failed:
                    self._decode_backend_stats["ash_fused_compare_failures"] += 1
                    msg = (
                        "[ASHFused] CUDA fused output mismatch vs static rebuild reference: "
                        f"layer={layer_idx}, max_abs={max_abs:.6e}, rel_l2={rel_l2:.6e}, "
                        f"atol={atol:.6e}, rel_l2_tol={rel_tol:.6e}"
                    )
                    if self._ash_fused_strict_enabled():
                        raise RuntimeError(msg)
                    if self._ash_fused_verbose_enabled():
                        print(msg, flush=True)
                elif self._ash_fused_verbose_enabled():
                    print(
                        "[ASHFused] compare ok "
                        f"layer={layer_idx}, max_abs={max_abs:.6e}, rel_l2={rel_l2:.6e}",
                        flush=True,
                    )
            except Exception:
                if self._ash_fused_strict_enabled():
                    raise
                self._decode_backend_stats["ash_fused_compare_failures"] += 1
                if self._ash_fused_verbose_enabled():
                    import traceback

                    traceback.print_exc()

        attn_output = attn_output.to(dtype=compute_dtype or value_states.dtype)
        self.observe_decode_tensor(layer_idx, "attn_output", attn_output)
        return HSAttentionRecomputeState(attn_output=attn_output, kv_seq_len=kv_seq_len)

    def _qbclerp_fused_route_fallback(self, reason: str, *, h_gpu_past=None, compressed_past=None):
        self._decode_backend_stats["qbclerp_fused_late_failures"] += 1
        self._decode_backend_stats["qbclerp_fused_fallback_count"] += 1
        if self._qbclerp_fused_strict_enabled():
            raise RuntimeError(f"[QBCLERPFused] unsupported: {reason}")
        if h_gpu_past is None:
            raise RuntimeError(
                "[QBCLERPFused] fused attention route cannot fallback because restored_hidden is "
                f"unavailable (compressed-only restore already committed): {reason}"
            )
        if self._qbclerp_fused_verbose_enabled():
            print(f"[QBCLERPFused] fallback to rebuild: {reason}", flush=True)
        return None

    def _maybe_prepare_decode_attention_qbclerp_fused(
        self,
        attn_module,
        *,
        compressed_past,
        query_states,
        query_states_ticket,
        wait_query_fn,
        key_states,
        value_states,
        h_gpu_past,
        attention_mask,
        kv_seq_len: int,
        past_len: int,
        past_lens,
        position_ids,
        positional_policy: str,
        rope_apply_fn,
        cos,
        sin,
        cos_2d,
        sin_2d,
        compute_dtype=None,
        output_attentions=False,
    ):
        """QBCLERP Phase 3c integration (§6 of QBCLERP_FUSE_PLAN.md): the K-dim
        tiled, warp-parallel, split-K fused kernel (Phase 3b.1) consumes the
        compressed-only restore's QBCLERPPastView (cache handle + this
        layer's uncompressed tail) instead of a materialized h_gpu_past --
        mirrors `_maybe_prepare_decode_attention_anchor_delta`'s
        compressed_past-consuming shape (not ASH's no-restore-ticket bypass:
        qbclerp's cache+tail are already exactly what `get_past_hiddens`
        hands to staging per layer, so the existing restore-ticket plumbing
        with `decode_hidden=False` is the natural fit -- see staging.py's
        `QBCLERPPastView` branch).

        The model's own k_proj/v_proj + RoPE have already run on the current
        decode token's hidden by the time this is called (`key_states`/
        `value_states` here are already projected) -- only the tail is raw,
        unprojected hidden needing the fused kernel's dequant+LERP+projection;
        the current token's contribution is folded in as one more split via
        `qbclerp_phase3b_attention_with_projected_current` (see its
        docstring for why, and qbclerp_phase3b_project_cuda's docstring in
        the .cu file for the kernel-side half of this).
        """
        if not self._qbclerp_fused_attn_requested():
            return None
        self._decode_backend_stats["qbclerp_fused_route_calls"] += 1
        layer_idx = int(attn_module.layer_idx)

        if not isinstance(compressed_past, QBCLERPPastView):
            if self.compressed_only_restore:
                raise RuntimeError(
                    "[QBCLERPFused] HS_COMPRESSED_ONLY_RESTORE=1 requires a qbclerp compressed view "
                    "for the fused qbclerp route."
                )
            return None
        if output_attentions:
            return self._qbclerp_fused_route_fallback("output_attentions=True is not supported", h_gpu_past=h_gpu_past, compressed_past=compressed_past)
        if positional_policy != "rope" or rope_apply_fn is None:
            return self._qbclerp_fused_route_fallback("only LLaMA/RoPE decode is supported", h_gpu_past=h_gpu_past, compressed_past=compressed_past)
        if key_states is None or value_states is None:
            return self._qbclerp_fused_route_fallback("current key/value states are missing", h_gpu_past=h_gpu_past, compressed_past=compressed_past)
        if key_states.dim() != 4 or int(key_states.size(2)) != 1:
            return self._qbclerp_fused_route_fallback(
                f"only q_len=1 decode is supported, got key_states shape {tuple(key_states.shape)}",
                h_gpu_past=h_gpu_past,
                compressed_past=compressed_past,
            )
        mask_ok, mask_reason = self._ash_fused_attention_mask_supported(
            attention_mask,
            bsz=int(key_states.size(0)),
            q_len=int(key_states.size(2)),
            expected_kv_len=int(kv_seq_len),
        )
        if not mask_ok:
            return self._qbclerp_fused_route_fallback(mask_reason, h_gpu_past=h_gpu_past, compressed_past=compressed_past)
        num_heads = int(getattr(attn_module, "num_heads", 0))
        num_key_value_heads = int(getattr(attn_module, "num_key_value_heads", 0))
        head_dim = int(getattr(attn_module, "head_dim", 0))
        if num_heads <= 0 or num_key_value_heads <= 0 or head_dim <= 0:
            return self._qbclerp_fused_route_fallback("invalid attention head metadata", h_gpu_past=h_gpu_past, compressed_past=compressed_past)
        if num_heads % num_key_value_heads != 0:
            return self._qbclerp_fused_route_fallback("num_heads must be divisible by num_key_value_heads", h_gpu_past=h_gpu_past, compressed_past=compressed_past)
        if head_dim % 16 != 0 or head_dim > 256:
            return self._qbclerp_fused_route_fallback("head_dim must be a multiple of 16 and <= 256 for the Phase 3b.1 kernel", h_gpu_past=h_gpu_past, compressed_past=compressed_past)
        kv_group_size = num_heads // num_key_value_heads
        if kv_group_size > 4:
            return self._qbclerp_fused_route_fallback("kv_group_size must be <= 4 (Phase 3b.1's one-warp-per-q_head design)", h_gpu_past=h_gpu_past, compressed_past=compressed_past)
        k_proj = getattr(attn_module, "k_proj", None)
        v_proj = getattr(attn_module, "v_proj", None)
        if getattr(k_proj, "bias", None) is not None or getattr(v_proj, "bias", None) is not None:
            return self._qbclerp_fused_route_fallback("k_proj/v_proj bias is not supported by the fused kernel", h_gpu_past=h_gpu_past, compressed_past=compressed_past)

        qbclerp_cache = compressed_past.qbclerp_cache
        k_weight, reason = self._ash_fused_materialize_projection_weight(
            attn_module,
            "k_proj",
            device=value_states.device,
            expected_hidden_dim=int(qbclerp_cache.hidden_dim),
        )
        if reason:
            return self._qbclerp_fused_route_fallback(f"k_proj materialization failed: {reason}", h_gpu_past=h_gpu_past, compressed_past=compressed_past)
        v_weight, reason = self._ash_fused_materialize_projection_weight(
            attn_module,
            "v_proj",
            device=value_states.device,
            expected_hidden_dim=int(qbclerp_cache.hidden_dim),
        )
        if reason:
            return self._qbclerp_fused_route_fallback(f"v_proj materialization failed: {reason}", h_gpu_past=h_gpu_past, compressed_past=compressed_past)
        if tuple(v_weight.shape) != tuple(k_weight.shape):
            return self._qbclerp_fused_route_fallback("v_weight shape must match k_weight shape", h_gpu_past=h_gpu_past, compressed_past=compressed_past)

        active_blocks_gpu = compressed_past.active_blocks_gpu
        active_block_lens = compressed_past.active_block_lens
        if active_blocks_gpu is None or active_block_lens is None:
            return self._qbclerp_fused_route_fallback("qbclerp active tail metadata is missing", h_gpu_past=h_gpu_past, compressed_past=compressed_past)

        query_states = self._resolve_decode_query_states(
            attn_module=attn_module,
            key_states=key_states,
            query_states=query_states,
            query_states_ticket=query_states_ticket,
            wait_query_fn=wait_query_fn,
        )
        if self.position_ids_history is None or self.position_ids_history.size(1) < past_len:
            return self._qbclerp_fused_route_fallback("position_ids_history is missing or shorter than past_len", h_gpu_past=h_gpu_past, compressed_past=compressed_past)

        query_rope, current_key_rope = rope_apply_fn(query_states, key_states, cos, sin, position_ids)
        self.observe_decode_tensor(layer_idx, "query_states_after_rope", query_rope)
        self.observe_decode_tensor(layer_idx, "key_states_after_rope", current_key_rope)
        # A real decode batch is commonly left-padded, so a past token's RoPE
        # position is its position_ids value, not its index in the past
        # sequence -- token_positions makes that explicit for the kernel
        # (mirrors ASH fused's exact same token_positions construction).
        token_positions = self.position_ids_history[:, :past_len].to(device=query_rope.device, dtype=torch.long).contiguous()
        scale = 1.0 / math.sqrt(float(head_dim))

        try:
            from .qbclerp_phase3b_cuda import qbclerp_phase3b_attention_with_projected_current
        except Exception as exc:
            return self._qbclerp_fused_route_fallback(f"failed to import qbclerp fused CUDA wrapper: {exc}", h_gpu_past=h_gpu_past, compressed_past=compressed_past)

        weight_k_gemm = k_weight.t().contiguous()
        weight_v_gemm = v_weight.t().contiguous()

        with nvtx_range(f"QBCLERP_FUSED_ATTN_L{layer_idx}"):
            attn_output = qbclerp_phase3b_attention_with_projected_current(
                qbclerp_cache,
                layer_idx=layer_idx,
                tail_hidden=active_blocks_gpu,
                tail_lens=active_block_lens,
                current_key_rope=current_key_rope,
                current_value=value_states,
                weight_k_gemm=weight_k_gemm,
                weight_v_gemm=weight_v_gemm,
                query_states=query_rope[:, :, 0, :],
                cos=cos_2d,
                sin=sin_2d,
                num_heads=num_heads,
                num_key_value_heads=num_key_value_heads,
                head_dim=head_dim,
                scale=scale,
                token_positions=token_positions,
            ).view(int(query_rope.size(0)), num_heads, 1, head_dim)
        self._decode_backend_stats["qbclerp_fused_kernel_calls"] += 1
        self._decode_backend_stats["qbclerp_fused_seq_len_total"] += int(past_len)
        self._decode_backend_stats["qbclerp_fused_batch_size_total"] += int(query_rope.size(0))

        attn_output = attn_output.to(dtype=compute_dtype or value_states.dtype)
        self.observe_decode_tensor(layer_idx, "attn_output", attn_output)
        return HSAttentionRecomputeState(attn_output=attn_output, kv_seq_len=kv_seq_len)

    def _qbclerp_vdelayed_route_fallback(self, reason: str, *, h_gpu_past=None):
        self._decode_backend_stats["qbclerp_vdelayed_late_failures"] += 1
        self._decode_backend_stats["qbclerp_vdelayed_fallback_count"] += 1
        if self._qbclerp_vdelayed_strict_enabled():
            raise RuntimeError(f"[QBCLERPVDelayed] unsupported: {reason}")
        if h_gpu_past is None:
            raise RuntimeError(
                "[QBCLERPVDelayed] rebuild_vdelayed route cannot fallback because h_gpu_past is "
                f"unavailable: {reason}"
            )
        if self._qbclerp_vdelayed_verbose_enabled():
            print(f"[QBCLERPVDelayed] fallback to rebuild: {reason}", flush=True)
        return None

    def _maybe_prepare_decode_attention_qbclerp_vdelayed(
        self,
        attn_module,
        *,
        query_states,
        query_states_ticket,
        wait_query_fn,
        key_states,
        value_states,
        h_gpu_past,
        attention_mask,
        kv_seq_len: int,
        past_len: int,
        past_lens,
        position_ids,
        positional_policy: str,
        rope_apply_fn,
        cos,
        sin,
        cos_2d,
        sin_2d,
        project_past_kv_fn=None,
        compute_dtype=None,
        output_attentions=False,
    ):
        """rebuild_vdelayed (a hybrid with plain *rebuild*, not a qbclerp-arena
        kernel like the fused-kernel route above): K stays on rebuild's
        existing cuBLAS k_proj projection + RoPE, completely unchanged; V
        projection through W_V never runs per past token at all -- it is
        deferred until after the online-softmax merge+normalize (one GEMV
        per q_head, T-independent), which is exact by associativity of
        matmul. Requires HS_COMPRESSED_ONLY_RESTORE=0 (compressed_staging=0):
        h_gpu_past must already be rebuild's normal full-hidden restore, not
        a compressed view -- see _resolve_compressed_only_restore_mode.
        """
        if not self._qbclerp_vdelayed_attn_requested():
            return None
        self._decode_backend_stats["qbclerp_vdelayed_route_calls"] += 1
        layer_idx = int(attn_module.layer_idx)

        if h_gpu_past is None:
            return self._qbclerp_vdelayed_route_fallback("h_gpu_past is unavailable", h_gpu_past=h_gpu_past)
        if output_attentions:
            return self._qbclerp_vdelayed_route_fallback("output_attentions=True is not supported", h_gpu_past=h_gpu_past)
        if positional_policy != "rope" or rope_apply_fn is None:
            return self._qbclerp_vdelayed_route_fallback("only LLaMA/RoPE decode is supported", h_gpu_past=h_gpu_past)
        if key_states is None or value_states is None:
            return self._qbclerp_vdelayed_route_fallback("current key/value states are missing", h_gpu_past=h_gpu_past)
        if key_states.dim() != 4 or int(key_states.size(2)) != 1:
            return self._qbclerp_vdelayed_route_fallback(
                f"only q_len=1 decode is supported, got key_states shape {tuple(key_states.shape)}",
                h_gpu_past=h_gpu_past,
            )
        mask_ok, mask_reason = self._ash_fused_attention_mask_supported(
            attention_mask,
            bsz=int(key_states.size(0)),
            q_len=int(key_states.size(2)),
            expected_kv_len=int(kv_seq_len),
        )
        if not mask_ok:
            return self._qbclerp_vdelayed_route_fallback(mask_reason, h_gpu_past=h_gpu_past)

        num_heads = int(getattr(attn_module, "num_heads", 0))
        num_key_value_heads = int(getattr(attn_module, "num_key_value_heads", 0))
        head_dim = int(getattr(attn_module, "head_dim", 0))
        if num_heads <= 0 or num_key_value_heads <= 0 or head_dim <= 0:
            return self._qbclerp_vdelayed_route_fallback("invalid attention head metadata", h_gpu_past=h_gpu_past)
        if num_heads % num_key_value_heads != 0:
            return self._qbclerp_vdelayed_route_fallback("num_heads must be divisible by num_key_value_heads", h_gpu_past=h_gpu_past)
        kv_group_size = num_heads // num_key_value_heads
        if kv_group_size > 4:
            return self._qbclerp_vdelayed_route_fallback("kv_group_size must be <= 4 (one-warp-per-q_head design)", h_gpu_past=h_gpu_past)
        if head_dim > 256:
            return self._qbclerp_vdelayed_route_fallback("head_dim must be <= 256", h_gpu_past=h_gpu_past)
        k_proj = getattr(attn_module, "k_proj", None)
        v_proj = getattr(attn_module, "v_proj", None)
        if getattr(k_proj, "bias", None) is not None or getattr(v_proj, "bias", None) is not None:
            return self._qbclerp_vdelayed_route_fallback("k_proj/v_proj bias is not supported by rebuild_vdelayed", h_gpu_past=h_gpu_past)

        self._decode_backend_stats["qbclerp_vdelayed_preflight_calls"] += 1
        k_weight, reason = self._ash_fused_materialize_projection_weight(
            attn_module, "k_proj", device=value_states.device,
        )
        if reason:
            self._decode_backend_stats["qbclerp_vdelayed_preflight_fail"] += 1
            return self._qbclerp_vdelayed_route_fallback(f"k_proj materialization failed: {reason}", h_gpu_past=h_gpu_past)
        hidden_dim = int(k_weight.shape[1])
        if hidden_dim % 32 != 0:
            self._decode_backend_stats["qbclerp_vdelayed_preflight_fail"] += 1
            return self._qbclerp_vdelayed_route_fallback(f"hidden_dim must be a multiple of 32, got {hidden_dim}", h_gpu_past=h_gpu_past)
        v_weight, reason = self._ash_fused_materialize_projection_weight(
            attn_module, "v_proj", device=value_states.device, expected_hidden_dim=hidden_dim,
        )
        if reason:
            self._decode_backend_stats["qbclerp_vdelayed_preflight_fail"] += 1
            return self._qbclerp_vdelayed_route_fallback(f"v_proj materialization failed: {reason}", h_gpu_past=h_gpu_past)
        if tuple(v_weight.shape) != tuple(k_weight.shape):
            self._decode_backend_stats["qbclerp_vdelayed_preflight_fail"] += 1
            return self._qbclerp_vdelayed_route_fallback("v_weight shape must match k_weight shape", h_gpu_past=h_gpu_past)
        self._decode_backend_stats["qbclerp_vdelayed_preflight_pass"] += 1

        if self.position_ids_history is None or self.position_ids_history.size(1) < past_len:
            return self._qbclerp_vdelayed_route_fallback("position_ids_history is missing or shorter than past_len", h_gpu_past=h_gpu_past)

        query_states = self._resolve_decode_query_states(
            attn_module=attn_module,
            key_states=key_states,
            query_states=query_states,
            query_states_ticket=query_states_ticket,
            wait_query_fn=wait_query_fn,
        )
        query_rope, current_key_rope = rope_apply_fn(query_states, key_states, cos, sin, position_ids)
        self.observe_decode_tensor(layer_idx, "query_states_after_rope", query_rope)
        self.observe_decode_tensor(layer_idx, "key_states_after_rope", current_key_rope)

        # K stays on rebuild's existing path exactly: project the past tail
        # through k_proj only -- v_proj never runs on a past token, the whole
        # point of this decode_path (see qbclerp_vdelayed_v_projection_calls,
        # incremented only inside _project_past_kv_for_decode, which this
        # branch never calls). RoPE uses each token's *real* position_ids
        # (left-padding-safe), exactly mirroring the plain rebuild fallback
        # below and the qbclerp_fused path above.
        #
        # h_gpu_past must stay alive through the attention kernel call below,
        # not just through this k-projection (unlike rebuild's own K/V
        # projection, which is rebuild's *last* use of h_gpu_past) -- holding
        # this local `h_past` reference for the rest of this function keeps
        # it alive on the Python side. The GPU-side hazard this matters for
        # (a staging slot being overwritten by a later restore while a
        # consumer kernel is still reading it) is already covered by
        # staging.py's `restore_stream.wait_stream(current_stream)` barrier,
        # which orders the *next* restore after everything already enqueued
        # on the current stream -- including this kernel, since it launches
        # on that same default stream like every other decode-attention path
        # here, not a separate one.
        h_past = h_gpu_past[:, :past_len, :]
        k_past_proj = torch.matmul(h_past.to(dtype=k_weight.dtype), k_weight.t())
        k_past_proj = k_past_proj.view(
            int(h_past.size(0)), past_len, num_key_value_heads, head_dim
        ).transpose(1, 2).contiguous()
        past_position_ids = self.position_ids_history[:, :past_len].to(device=query_rope.device)
        _, k_past_rope = rope_apply_fn(k_past_proj, k_past_proj, cos, sin, past_position_ids)

        mask_bias_past = None
        mask_bias_cur = None
        if attention_mask is not None:
            mask_bias_full = attention_mask[:, 0, 0, :].to(dtype=torch.float32)  # [B, kv_seq_len]
            mask_bias_past = mask_bias_full[:, :past_len].contiguous()
            mask_bias_cur = mask_bias_full[:, past_len].contiguous()

        weight_v_gemm = v_weight.t().contiguous()
        scale = 1.0 / math.sqrt(float(head_dim))

        try:
            from .qbclerp_vdelayed_cuda import qbclerp_vdelayed_attention_with_projected_current_value
        except Exception as exc:
            return self._qbclerp_vdelayed_route_fallback(f"failed to import rebuild_vdelayed CUDA wrapper: {exc}", h_gpu_past=h_gpu_past)

        with nvtx_range(f"QBCLERP_VDELAYED_ATTN_L{layer_idx}"):
            attn_output = qbclerp_vdelayed_attention_with_projected_current_value(
                h_past=h_past,
                k_past=k_past_rope,
                query_rope=query_rope[:, :, 0, :],
                current_key_rope=current_key_rope,
                current_value=value_states,
                weight_v_gemm=weight_v_gemm,
                num_heads=num_heads,
                num_key_value_heads=num_key_value_heads,
                head_dim=head_dim,
                hidden_dim=hidden_dim,
                scale=scale,
                mask_bias_past=mask_bias_past,
                mask_bias_cur=mask_bias_cur,
            ).view(int(query_rope.size(0)), num_heads, 1, head_dim)
        self._decode_backend_stats["qbclerp_vdelayed_kernel_calls"] += 1

        attn_output = attn_output.to(dtype=compute_dtype or value_states.dtype)
        self.observe_decode_tensor(layer_idx, "attn_output", attn_output)
        return HSAttentionRecomputeState(attn_output=attn_output, kv_seq_len=kv_seq_len)

    def _prepare_decode_attention_rebuild(
        self,
        attn_module,
        query_states,
        query_states_ticket,
        wait_query_fn,
        query_states_ref=None,
        query_states_ref_source="query_projection_reference",
        key_states=None,
        value_states=None,
        position_ids=None,
        attention_mask=None,
        past_lens=None,
        h_gpu_past=None,
        rope_apply_fn=None,
        positional_policy=None,
        project_past_kv_fn=None,
        compute_dtype=None,
        compressed_past=None,
        ash_static_layout=None,
        output_attentions=False,
    ):
        self._decode_backend_stats["decode_attention_entry_calls"] += 1
        self._decode_backend_stats["rebuild_decode_calls"] += 1
        positional_policy = self._resolve_positional_policy(attn_module, positional_policy)
        use_rope = positional_policy == "rope"
        if use_rope and rope_apply_fn is None:
            raise ValueError("[HSOffload] rope_apply_fn is required when positional_policy='rope'.")
        self._validate_llama_rope_decode_context(
            attn_module=attn_module,
            positional_policy=positional_policy,
            position_ids=position_ids,
            key_states=key_states,
        )

        past_len = int(past_lens.max().item())
        kv_seq_len = self._decode_kv_seq_len(
            key_states.size(0),
            key_states.shape[2],
            attention_mask,
            past_lens,
        )
        if use_rope:
            rope_seq_len = int(self.position_ids_history.max().item()) + 1
            cos, sin, cos_2d, sin_2d = self._get_cached_rope(
                attn_module,
                rope_seq_len,
                value_states.device,
                value_states.dtype,
            )
        else:
            cos = sin = cos_2d = sin_2d = None
        layer_idx = int(attn_module.layer_idx)
        query_states_source = (
            getattr(query_states_ticket, "kind", "query_projection_direct")
            if query_states_ticket is not None
            else "query_projection_direct"
        )


        ash_fused_state = self._maybe_prepare_decode_attention_ash_fused(
            attn_module=attn_module,
            ash_static_layout=ash_static_layout,
            query_states=query_states,
            query_states_ticket=query_states_ticket,
            wait_query_fn=wait_query_fn,
            key_states=key_states,
            value_states=value_states,
            h_gpu_past=h_gpu_past,
            attention_mask=attention_mask,
            kv_seq_len=kv_seq_len,
            past_len=past_len,
            past_lens=past_lens,
            position_ids=position_ids,
            positional_policy=positional_policy,
            rope_apply_fn=rope_apply_fn,
            cos=cos,
            sin=sin,
            cos_2d=cos_2d,
            sin_2d=sin_2d,
            compute_dtype=compute_dtype,
            output_attentions=output_attentions,
        )
        if ash_fused_state is not None:
            return ash_fused_state

        qbclerp_fused_state = self._maybe_prepare_decode_attention_qbclerp_fused(
            attn_module=attn_module,
            compressed_past=compressed_past,
            query_states=query_states,
            query_states_ticket=query_states_ticket,
            wait_query_fn=wait_query_fn,
            key_states=key_states,
            value_states=value_states,
            h_gpu_past=h_gpu_past,
            attention_mask=attention_mask,
            kv_seq_len=kv_seq_len,
            past_len=past_len,
            past_lens=past_lens,
            position_ids=position_ids,
            positional_policy=positional_policy,
            rope_apply_fn=rope_apply_fn,
            cos=cos,
            sin=sin,
            cos_2d=cos_2d,
            sin_2d=sin_2d,
            compute_dtype=compute_dtype,
            output_attentions=output_attentions,
        )
        if qbclerp_fused_state is not None:
            return qbclerp_fused_state

        qbclerp_vdelayed_state = self._maybe_prepare_decode_attention_qbclerp_vdelayed(
            attn_module=attn_module,
            query_states=query_states,
            query_states_ticket=query_states_ticket,
            wait_query_fn=wait_query_fn,
            key_states=key_states,
            value_states=value_states,
            h_gpu_past=h_gpu_past,
            attention_mask=attention_mask,
            kv_seq_len=kv_seq_len,
            past_len=past_len,
            past_lens=past_lens,
            position_ids=position_ids,
            positional_policy=positional_policy,
            rope_apply_fn=rope_apply_fn,
            cos=cos,
            sin=sin,
            cos_2d=cos_2d,
            sin_2d=sin_2d,
            project_past_kv_fn=project_past_kv_fn,
            compute_dtype=compute_dtype,
            output_attentions=output_attentions,
        )
        if qbclerp_vdelayed_state is not None:
            return qbclerp_vdelayed_state

        anchor_delta_state = self._maybe_prepare_decode_attention_anchor_delta(
            attn_module=attn_module,
            compressed_past=compressed_past,
            query_states=query_states,
            query_states_ticket=query_states_ticket,
            wait_query_fn=wait_query_fn,
            key_states=key_states,
            value_states=value_states,
            h_gpu_past=h_gpu_past,
            attention_mask=attention_mask,
            kv_seq_len=kv_seq_len,
            past_len=past_len,
            position_ids=position_ids,
            positional_policy=positional_policy,
            rope_apply_fn=rope_apply_fn,
            cos=cos,
            sin=sin,
            project_past_kv_fn=project_past_kv_fn,
            compute_dtype=compute_dtype,
            output_attentions=output_attentions,
        )
        if anchor_delta_state is not None:
            self.observe_decode_tensor(layer_idx, "attn_output", anchor_delta_state.attn_output)
            return anchor_delta_state

        # M3C needs q_rope/current k_rope before full K/V rebuild.
        m3c_enabled = os.environ.get("HS_M3C_COMPRESSED_SCORE_V_REBUILD", "0") == "1"
        if m3c_enabled:
            m3c_max_layer = int(os.environ.get("HS_M3C_COMPRESSED_SCORE_V_REBUILD_MAX_LAYER", "0"))
            m3c_enabled = layer_idx <= m3c_max_layer

        if m3c_enabled:
            query_states = self._resolve_decode_query_states(
                attn_module=attn_module,
                key_states=key_states,
                query_states=query_states,
                query_states_ticket=query_states_ticket,
                wait_query_fn=wait_query_fn,
            )
            if query_states_ref is not None:
                query_states_ref = self._reshape_decode_query_states(
                    attn_module=attn_module,
                    key_states=key_states,
                    query_states=query_states_ref,
                    error_prefix="Reference query projection",
                )
            block_rescue_state = self._maybe_prepare_decode_attention_block_rescue_w4a2(
                attn_module=attn_module,
                compressed_past=compressed_past,
                query_states=query_states,
                query_states_ref=query_states_ref,
                query_states_source=query_states_source,
                query_states_ref_source=query_states_ref_source,
                key_states=key_states,
                value_states=value_states,
                h_gpu_past=h_gpu_past,
                attention_mask=attention_mask,
                kv_seq_len=kv_seq_len,
                past_len=past_len,
                position_ids=position_ids,
                positional_policy=positional_policy,
                rope_apply_fn=rope_apply_fn,
                project_past_kv_fn=project_past_kv_fn,
                compute_dtype=compute_dtype,
                output_attentions=output_attentions,
            )
            if block_rescue_state is not None:
                self.observe_decode_tensor(layer_idx, "attn_output", block_rescue_state.attn_output)
                return block_rescue_state
            if use_rope:
                query_states, key_states = rope_apply_fn(query_states, key_states, cos, sin, position_ids)

                self.observe_decode_tensor(layer_idx, "query_states_after_rope", query_states)
                self.observe_decode_tensor(layer_idx, "key_states_after_rope", key_states)

                if self.position_ids_history.size(1) < past_len:
                    raise RuntimeError(
                        f"[HSOffload] position_ids_history is shorter than restored past_len: "
                        f"{self.position_ids_history.size(1)} < {past_len}."
                    )

                m3c_state = self._maybe_prepare_decode_attention_m3c_v_rebuild(
                    attn_module=attn_module,
                    compressed_past=compressed_past,
                    query_states=query_states,
                    key_states=key_states,
                    value_states=value_states,
                    h_gpu_past=h_gpu_past,
                    attention_mask=attention_mask,
                    kv_seq_len=kv_seq_len,
                    past_len=past_len,
                    cos=cos,
                    sin=sin,
                    cos_2d=cos_2d,
                    sin_2d=sin_2d,
                    rope_apply_fn=rope_apply_fn,
                    positional_policy=positional_policy,
                    project_past_kv_fn=project_past_kv_fn,
                    compute_dtype=compute_dtype,
                    output_attentions=output_attentions,
                )
            else:
                m3c_state = self._maybe_prepare_decode_attention_m3c_v_rebuild_no_rope(
                    attn_module=attn_module,
                    compressed_past=compressed_past,
                    query_states=query_states,
                    key_states=key_states,
                    value_states=value_states,
                    h_gpu_past=h_gpu_past,
                    attention_mask=attention_mask,
                    kv_seq_len=kv_seq_len,
                    past_len=past_len,
                    project_past_kv_fn=project_past_kv_fn,
                    compute_dtype=compute_dtype,
                    output_attentions=output_attentions,
                )

            if m3c_state is not None:
                self.observe_decode_tensor(layer_idx, "attn_output", m3c_state.attn_output)
                return m3c_state

            if os.environ.get("HS_M3C_NO_FALLBACK", "0") == "1":
                raise RuntimeError(
                    "[HSOffload] decode_path Stage-C no-fallback policy is active, "
                    "but compressed-score/int4/fused backend returned no result."
                )

            # Fallback below should avoid re-waiting the deferred query ticket.
            query_already_prepared = True
        else:
            query_already_prepared = False

        # ------------------------------------------------------------------
        # Original full K/V rebuild fallback path.
        # This block is intentionally placed AFTER the M3C attempt.
        # If M3C succeeds, we returned above and never materialize full K_past.
        # If M3C is disabled or falls back, we rebuild full K/V exactly as before.
        # ------------------------------------------------------------------
        prefetch_ticket = self._peek_past_kv_prefetch_ticket(layer_idx)
        prefetch_stores_rotated_k = bool(
            prefetch_ticket is not None and prefetch_ticket.stores_rotated_k
        )
        prefetched_past_kv = None
        if prefetch_ticket is not None:
            if not query_already_prepared:
                query_states = self._resolve_decode_query_states(
                    attn_module=attn_module,
                    key_states=key_states,
                    query_states=query_states,
                    query_states_ticket=query_states_ticket,
                    wait_query_fn=wait_query_fn,
                )

                if use_rope:
                    query_states, key_states = rope_apply_fn(
                        query_states,
                        key_states,
                        cos,
                        sin,
                        position_ids,
                    )

                    self.observe_decode_tensor(layer_idx, "query_states_after_rope", query_states)
                    self.observe_decode_tensor(layer_idx, "key_states_after_rope", key_states)
                query_already_prepared = True

            prefetched_past_kv = self.consume_past_kv_prefetch(layer_idx)

        if prefetched_past_kv is not None:
            k_past, v_past = prefetched_past_kv
        else:
            with nvtx_range(f"HS_PAST_KV_FALLBACK_L{layer_idx}"):
                self._decode_backend_stats["past_kv_prefetch_fallback_count"] += 1
                hs_profiler.add_counter("past_kv_prefetch_fallback_count")
                if self._past_kv_submit != "none" and self.store.codec_name == QBCLERP_CODEC_NAME:
                    if self._past_kv_nonresident_requested():
                        self._decode_backend_stats["nonresident_past_kv_fallback_count"] += 1
                        hs_profiler.add_counter("nonresident_past_kv_fallback_count")
                    else:
                        self._decode_backend_stats["resident_past_kv_fallback_count"] += 1
                        hs_profiler.add_counter("resident_past_kv_fallback_count")
                self._decode_backend_stats["full_kv_rebuild_fallback_calls"] += 1
                if h_gpu_past is None and self.store.codec_name == ANCHOR_DELTA_INT4_CODEC_NAME and self.compressed_only_restore:
                    h_gpu_past = self._anchor_delta_materialize_hidden_from_compressed_past(
                        compressed_past=compressed_past,
                        past_len=past_len,
                        device=value_states.device,
                        target_dtype=compute_dtype or value_states.dtype,
                    )
                if h_gpu_past is None:
                    raise RuntimeError(
                        "[HSOffload] Full hidden restore is unavailable in compressed-only mode, but the decode route fell back "
                        "to a path that still requires restored_hidden."
                    )
                with nvtx_range(f"HS_KV_ONLY_PROJ_L{layer_idx}"):
                    k_past, v_past = self._project_past_kv_for_decode(
                        attn_module,
                        h_gpu_past,
                        past_len,
                        compute_dtype or value_states.dtype,
                        project_past_kv_fn=project_past_kv_fn,
                    )

        if not query_already_prepared:
            query_states = self._resolve_decode_query_states(
                attn_module=attn_module,
                key_states=key_states,
                query_states=query_states,
                query_states_ticket=query_states_ticket,
                wait_query_fn=wait_query_fn,
            )

            if use_rope:
                query_states, key_states = rope_apply_fn(
                    query_states,
                    key_states,
                    cos,
                    sin,
                    position_ids,
                )

                self.observe_decode_tensor(layer_idx, "query_states_after_rope", query_states)
                self.observe_decode_tensor(layer_idx, "key_states_after_rope", key_states)

        if use_rope and not prefetch_stores_rotated_k:
            if self.position_ids_history.size(1) < past_len:
                raise RuntimeError(
                    f"[HSOffload] position_ids_history is shorter than restored past_len: "
                    f"{self.position_ids_history.size(1)} < {past_len}."
                )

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

    def _maybe_shadow_compressed_score_kernel(
        self,
        attn_module,
        compressed_past,
        query_states,
        k_past,
        cos_2d,
        sin_2d,
    ):
        if os.environ.get("HS_M3_SCORE_SHADOW", "0") != "1":
            return
        if self._m3_score_shadow_done:
            return
        if compressed_past is None:
            return
        if str(getattr(compressed_past, "codec_name", "")) != "grouped_asym_int2_outlier":
            return
        if query_states is None or k_past is None:
            return
        if query_states.dim() != 4 or k_past.dim() != 4:
            return
        if int(query_states.size(0)) != 1 or int(query_states.size(2)) != 1:
            return
        if int(k_past.size(0)) != 1:
            return

        layer_idx = int(attn_module.layer_idx)
        max_layer = int(os.environ.get("HS_M3_SCORE_SHADOW_MAX_LAYER", "0"))
        if layer_idx > max_layer:
            return

        try:
            ext = load_grouped_asym_int2_cuda_module()

            chunks = compressed_past.chunks_by_batch[0]
            if not chunks:
                return

            encoded_len = max(int(c.token_start) + int(c.token_len) for c in chunks)
            if encoded_len <= 0:
                return

            device = query_states.device

            payload_lens = [int(c.payload.numel()) for c in chunks]
            if len(set(payload_lens)) != 1:
                raise RuntimeError(
                    f"[M3ScoreShadow] Non-uniform payload sizes are not supported yet: {payload_lens}"
                )

            payloads = torch.stack(
                [c.payload.contiguous() for c in chunks],
                dim=0,
            ).contiguous()

            token_starts = torch.tensor(
                [int(c.token_start) for c in chunks],
                device=device,
                dtype=torch.int32,
            )
            token_lens = torch.tensor(
                [int(c.token_len) for c in chunks],
                device=device,
                dtype=torch.int32,
            )

            token_positions = self.position_ids_history[0, :encoded_len].to(
                device=device,
                dtype=torch.long,
            ).contiguous()

            q_rope = query_states[0, :, 0, :].to(torch.float16).contiguous()

            k_proj = getattr(attn_module, "k_proj", None)
            k_weight = getattr(k_proj, "weight", None)
            if k_weight is None:
                return

            # This is shadow-only. It may dequantize W_K once for checking.
            wk = attn_module._hs_materialize_projection_weight(k_weight)
            wk = wk.to(device=device, dtype=torch.float16).contiguous()

            cos_2d = cos_2d.to(device=device, dtype=torch.float16).contiguous()
            sin_2d = sin_2d.to(device=device, dtype=torch.float16).contiguous()

            scores_cuda = ext.score_fp16_wk(
                payloads,
                token_starts,
                token_lens,
                token_positions,
                q_rope,
                wk,
                cos_2d,
                sin_2d,
                int(encoded_len),
                int(compressed_past.hidden_dim),
                int(compressed_past.group_size),
                int(compressed_past.outlier_k),
                int(attn_module.num_heads),
                int(attn_module.num_key_value_heads),
                int(attn_module.head_dim),
                float(1.0 / math.sqrt(attn_module.head_dim)),
            )

            k_ref = k_past[:, :, :encoded_len, :]
            k_ref = self._repeat_kv_like_llama(k_ref, attn_module.num_key_value_groups)

            scores_ref = torch.matmul(
                query_states,
                k_ref.transpose(2, 3),
            )[0, :, 0, :].float() / math.sqrt(attn_module.head_dim)

            diff = (scores_cuda.float() - scores_ref.float()).abs()
            max_abs = float(diff.max().item())
            mean_abs = float(diff.mean().item())

            print(
                "[M3ScoreShadow] "
                f"layer={layer_idx}, "
                f"encoded_len={encoded_len}, "
                f"chunks={len(chunks)}, "
                f"max_abs={max_abs:.6e}, "
                f"mean_abs={mean_abs:.6e}, "
                f"scores_shape={tuple(scores_cuda.shape)}",
                flush=True,
            )

            atol = float(os.environ.get("HS_M3_SCORE_SHADOW_ATOL", "5e-2"))
            if max_abs > atol:
                print(
                    "[M3ScoreShadow] WARNING: score mismatch exceeds tolerance "
                    f"max_abs={max_abs:.6e}, atol={atol:.6e}",
                    flush=True,
                )

            self._m3_score_shadow_done = True

        except Exception as exc:
            if not self._m3_score_shadow_error_logged:
                print(
                    "[M3ScoreShadow] ERROR: compressed score shadow check failed: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
                self._m3_score_shadow_error_logged = True
            if os.environ.get("HS_M3_SCORE_SHADOW_STRICT", "0") == "1":
                raise
    
    def _m3_materialize_projection_weight(
        self,
        attn_module,
        proj_name: str,
        device,
        dtype,
    ) -> torch.Tensor:
        proj = getattr(attn_module, proj_name, None)
        if proj is None:
            raise RuntimeError(f"[M3C] attention module has no {proj_name}.")
        weight = getattr(proj, "weight", None)
        if weight is None:
            raise RuntimeError(f"[M3C] {proj_name}.weight is missing.")

        if hasattr(attn_module, "_hs_materialize_projection_weight"):
            weight = attn_module._hs_materialize_projection_weight(weight)
        else:
            if hasattr(weight, "ds_id"):
                raise RuntimeError(
                    f"[M3C] Cannot directly access ZeRO-partitioned {proj_name}.weight "
                    "without _hs_materialize_projection_weight."
                )

        return weight.to(device=device, dtype=dtype).contiguous()

    def _m3_materialize_projection_bias(
        self,
        attn_module,
        proj_name: str,
        device,
        dtype,
    ) -> Optional[torch.Tensor]:
        proj = getattr(attn_module, proj_name, None)
        if proj is None:
            raise RuntimeError(f"[M3C] attention module has no {proj_name}.")
        bias = getattr(proj, "bias", None)
        if bias is None:
            return None
        return bias.to(device=device, dtype=dtype).contiguous()

    def _m3_project_hidden_with_projection(
        self,
        attn_module,
        hidden_states: torch.Tensor,
        proj_name: str,
        target_dtype,
    ) -> torch.Tensor:
        if hidden_states.dim() != 3:
            raise RuntimeError(
                f"[M3C] hidden_states must be [batch, tokens, hidden], got {tuple(hidden_states.shape)}."
            )

        bsz = int(hidden_states.size(0))
        seq_len = int(hidden_states.size(1))
        hidden_dim = int(hidden_states.size(2))
        device = hidden_states.device
        target_dtype = target_dtype or hidden_states.dtype

        if seq_len == 0:
            return torch.empty(
                (bsz, attn_module.num_key_value_heads, 0, attn_module.head_dim),
                device=device,
                dtype=target_dtype,
            )

        weight = self._m3_materialize_projection_weight(
            attn_module=attn_module,
            proj_name=proj_name,
            device=device,
            dtype=target_dtype,
        )

        expected_out = int(attn_module.num_key_value_heads * attn_module.head_dim)
        if tuple(weight.shape) != (expected_out, hidden_dim):
            raise RuntimeError(
                f"[M3C] {proj_name}.weight shape mismatch: "
                f"{tuple(weight.shape)} != {(expected_out, hidden_dim)}."
            )

        bias = self._m3_materialize_projection_bias(
            attn_module=attn_module,
            proj_name=proj_name,
            device=device,
            dtype=target_dtype,
        )

        projected = torch._C._nn.linear(
            hidden_states.to(dtype=target_dtype),
            weight,
            bias,
        )

        return (
            projected
            .view(bsz, seq_len, attn_module.num_key_value_heads, attn_module.head_dim)
            .transpose(1, 2)
            .contiguous()
        )


    def _m3_project_v_past_and_k_tail(
        self,
        attn_module,
        h_gpu_past: torch.Tensor,
        past_len: int,
        encoded_len: int,
        target_dtype,
    ):
        if encoded_len < 0 or encoded_len > past_len:
            raise RuntimeError(
                f"[M3C] invalid encoded_len={encoded_len}, past_len={past_len}."
            )
        if h_gpu_past is None:
            raise RuntimeError(
                "[M3C] full hidden restore is required for V rebuild; compressed-only restore is not supported on this path."
            )

        h_past = h_gpu_past[:, :past_len, :]

        # Full V is still rebuilt in M3C.
        v_past = self._m3_project_hidden_with_projection(
            attn_module=attn_module,
            hidden_states=h_past,
            proj_name="v_proj",
            target_dtype=target_dtype,
        )

        # Only active-tail K is rebuilt. Encoded K is not materialized.
        if encoded_len < past_len:
            h_tail = h_gpu_past[:, encoded_len:past_len, :]
            k_tail = self._m3_project_hidden_with_projection(
                attn_module=attn_module,
                hidden_states=h_tail,
                proj_name="k_proj",
                target_dtype=target_dtype,
            )
        else:
            k_tail = torch.empty(
                (
                    h_gpu_past.size(0),
                    attn_module.num_key_value_heads,
                    0,
                    attn_module.head_dim,
                ),
                device=h_gpu_past.device,
                dtype=target_dtype or h_gpu_past.dtype,
            )

        return v_past, k_tail
    
    def _resolve_active_tail_hidden(
        self,
        h_gpu_past,
        compressed_past,
        past_len: int,
        encoded_len: int,
        stage_name: str,
    ) -> Optional[torch.Tensor]:
        tail_len = int(past_len - encoded_len)
        if tail_len <= 0:
            return None

        if h_gpu_past is not None:
            return h_gpu_past[:, encoded_len:past_len, :]

        if compressed_past is None:
            raise RuntimeError(
                f"[{stage_name}] compressed-only restore requires compressed_past when restored_hidden is unavailable."
            )

        active_tail_gpu = getattr(compressed_past, "active_tail_gpu", None)
        if active_tail_gpu is None:
            raise RuntimeError(
                f"[{stage_name}] compressed_past.active_tail_gpu is missing while tail_len={tail_len}."
            )

        active_tail_lens = getattr(compressed_past, "active_tail_lens", None)
        if active_tail_lens is None:
            raise RuntimeError(
                f"[{stage_name}] compressed_past.active_tail_lens is missing while tail_len={tail_len}."
            )

        if active_tail_lens.numel() != int(active_tail_gpu.size(0)):
            raise RuntimeError(
                f"[{stage_name}] active_tail_lens batch mismatch: {active_tail_lens.numel()} != {int(active_tail_gpu.size(0))}."
            )

        if not torch.all(active_tail_lens == tail_len):
            raise RuntimeError(
                f"[{stage_name}] active_tail_lens must equal tail_len={tail_len} during shared-control-plane decode, "
                f"got {active_tail_lens.tolist()}."
            )

        if int(active_tail_gpu.size(1)) < tail_len:
            raise RuntimeError(
                f"[{stage_name}] active_tail_gpu is shorter than tail_len: {int(active_tail_gpu.size(1))} < {tail_len}."
            )

        return active_tail_gpu[:, :tail_len, :]

    def _get_cached_compressed_batch_metadata(
        self,
        compressed_past,
        batch_idx: int,
        device,
    ):
        payloads_by_batch = getattr(compressed_past, "payloads_by_batch", None)
        token_starts_by_batch = getattr(compressed_past, "token_starts_by_batch", None)
        token_lens_by_batch = getattr(compressed_past, "token_lens_by_batch", None)
        encoded_lens_by_batch = getattr(compressed_past, "encoded_lens_by_batch", None)

        if (
            payloads_by_batch is None
            or token_starts_by_batch is None
            or token_lens_by_batch is None
            or encoded_lens_by_batch is None
        ):
            return None

        if (
            batch_idx < 0
            or batch_idx >= len(payloads_by_batch)
            or batch_idx >= len(token_starts_by_batch)
            or batch_idx >= len(token_lens_by_batch)
            or batch_idx >= len(encoded_lens_by_batch)
        ):
            return None

        encoded_len = int(encoded_lens_by_batch[batch_idx])
        if encoded_len <= 0:
            return None

        payloads = payloads_by_batch[batch_idx]
        token_starts = token_starts_by_batch[batch_idx]
        token_lens = token_lens_by_batch[batch_idx]
        if not isinstance(payloads, torch.Tensor):
            return None
        if not isinstance(token_starts, torch.Tensor) or not isinstance(token_lens, torch.Tensor):
            return None
        if payloads.numel() == 0 or token_starts.numel() == 0 or token_lens.numel() == 0:
            return None
        if payloads.device != device or token_starts.device != device or token_lens.device != device:
            return None
        if token_starts.dtype != torch.int32 or token_lens.dtype != torch.int32:
            return None
        if not payloads.is_contiguous():
            return None

        return payloads, token_starts, token_lens, encoded_len

    def _build_payload_metadata_from_chunks(
        self,
        chunks,
        device,
        error_prefix: str,
    ):
        if not chunks:
            return None

        encoded_len = max(int(chunk.token_start) + int(chunk.token_len) for chunk in chunks)
        if encoded_len <= 0:
            return None

        payload_lens = [int(chunk.payload.numel()) for chunk in chunks]
        if len(set(payload_lens)) != 1:
            raise RuntimeError(
                f"{error_prefix} non-uniform payload sizes are not supported yet: {payload_lens}"
            )

        payloads = torch.stack(
            [chunk.payload.contiguous() for chunk in chunks],
            dim=0,
        ).contiguous()
        token_starts = torch.tensor(
            [int(chunk.token_start) for chunk in chunks],
            device=device,
            dtype=torch.int32,
        )
        token_lens = torch.tensor(
            [int(chunk.token_len) for chunk in chunks],
            device=device,
            dtype=torch.int32,
        )
        return payloads, token_starts, token_lens, encoded_len

    @staticmethod
    def _build_grouped_coeff_token_lookup_tensors(
        token_starts: torch.Tensor,
        token_lens: torch.Tensor,
        encoded_len: int,
        device,
    ):
        token_chunk_indices = torch.full(
            (int(encoded_len),),
            -1,
            device=device,
            dtype=torch.int32,
        )
        token_local_indices = torch.full(
            (int(encoded_len),),
            -1,
            device=device,
            dtype=torch.int32,
        )

        num_chunks = int(token_starts.numel())
        for chunk_idx in range(num_chunks):
            start = int(token_starts[chunk_idx].item())
            length = int(token_lens[chunk_idx].item())
            if length <= 0:
                continue
            end = start + length
            token_chunk_indices[start:end] = int(chunk_idx)
            token_local_indices[start:end] = torch.arange(
                length,
                device=device,
                dtype=torch.int32,
            )

        return token_chunk_indices.contiguous(), token_local_indices.contiguous()

    def _get_or_build_grouped_coeff_token_lookup(
        self,
        compressed_past,
        batch_idx: int,
        device,
        encoded_len: int,
        token_starts: torch.Tensor,
        token_lens: torch.Tensor,
    ):
        cache_name_chunk = "_m4_grouped_coeff_token_chunk_indices_by_batch"
        cache_name_local = "_m4_grouped_coeff_token_local_indices_by_batch"
        cached_chunk = getattr(compressed_past, cache_name_chunk, None)
        cached_local = getattr(compressed_past, cache_name_local, None)

        if not isinstance(cached_chunk, list) or len(cached_chunk) != len(compressed_past.chunks_by_batch):
            cached_chunk = [None] * len(compressed_past.chunks_by_batch)
            setattr(compressed_past, cache_name_chunk, cached_chunk)
        if not isinstance(cached_local, list) or len(cached_local) != len(compressed_past.chunks_by_batch):
            cached_local = [None] * len(compressed_past.chunks_by_batch)
            setattr(compressed_past, cache_name_local, cached_local)

        token_chunk_indices = cached_chunk[batch_idx]
        token_local_indices = cached_local[batch_idx]
        if (
            isinstance(token_chunk_indices, torch.Tensor)
            and isinstance(token_local_indices, torch.Tensor)
            and token_chunk_indices.device == device
            and token_local_indices.device == device
            and token_chunk_indices.dtype == torch.int32
            and token_local_indices.dtype == torch.int32
            and int(token_chunk_indices.numel()) == int(encoded_len)
            and int(token_local_indices.numel()) == int(encoded_len)
            and token_chunk_indices.is_contiguous()
            and token_local_indices.is_contiguous()
        ):
            return token_chunk_indices, token_local_indices

        started_at = time.perf_counter()
        token_chunk_indices, token_local_indices = self._build_grouped_coeff_token_lookup_tensors(
            token_starts=token_starts,
            token_lens=token_lens,
            encoded_len=int(encoded_len),
            device=device,
        )
        self._m4_grouped_coeff_lookup_time_s += (time.perf_counter() - started_at)
        cached_chunk[batch_idx] = token_chunk_indices
        cached_local[batch_idx] = token_local_indices
        return token_chunk_indices, token_local_indices

    def _get_or_build_compressed_batch_metadata(
        self,
        compressed_past,
        batch_idx: int,
        device,
        error_prefix: str,
        duration_attr: str,
    ):
        if compressed_past is None:
            return None

        duration_start = self._duration_start()
        try:
            cached = self._get_cached_compressed_batch_metadata(
                compressed_past=compressed_past,
                batch_idx=batch_idx,
                device=device,
            )
            if cached is not None:
                return cached
            if batch_idx < 0 or batch_idx >= len(compressed_past.chunks_by_batch):
                return None
            return self._build_payload_metadata_from_chunks(
                compressed_past.chunks_by_batch[batch_idx],
                device=device,
                error_prefix=error_prefix,
            )
        finally:
            self._accumulate_duration(duration_attr, duration_start)

    @staticmethod
    def _block_rescue_w4a2_enabled() -> bool:
        return os.environ.get("HS_BLOCK_W4A2_FUSED_ATTN", "0") == "1"

    @staticmethod
    def _block_rescue_w4a2_rope_enabled() -> bool:
        return os.environ.get("HS_BLOCK_W4A2_ROPE_ATTN", "0") == "1"

    @staticmethod
    def _block_rescue_w4a2_rope_transient_enabled() -> bool:
        return os.environ.get("HS_BLOCK_W4A2_ROPE_TRANSIENT", "0") == "1"

    @staticmethod
    def _block_rescue_w4a2_rope_validate_enabled() -> bool:
        return os.environ.get("HS_BLOCK_W4A2_ROPE_VALIDATE", "0") == "1"

    @staticmethod
    def _block_rescue_w4a2_allow_reference_qhead_debug_enabled() -> bool:
        return os.environ.get("HS_BLOCK_W4A2_ALLOW_REFERENCE_QHEAD_DEBUG", "0") == "1"

    @staticmethod
    def _block_rescue_w4a2_rope_q_compare_enabled() -> bool:
        return os.environ.get("HS_BLOCK_W4A2_ROPE_Q_COMPARE", "0") == "1"

    @staticmethod
    def _block_rescue_w4a2_rope_score_compare_enabled() -> bool:
        return os.environ.get("HS_BLOCK_W4A2_ROPE_SCORE_COMPARE", "0") == "1"

    @staticmethod
    def _block_rescue_w4a2_rope_alpha_compare_enabled() -> bool:
        return os.environ.get("HS_BLOCK_W4A2_ROPE_ALPHA_COMPARE", "0") == "1"

    @staticmethod
    def _block_rescue_w4a2_encoded_value_compare_enabled() -> bool:
        return os.environ.get("HS_BLOCK_W4A2_ENCODED_VALUE_COMPARE", "0") == "1"

    @staticmethod
    def _block_rescue_w4a2_rope_score_backend() -> str:
        raw = os.environ.get("HS_BLOCK_W4A2_ROPE_SCORE_BACKEND", "kvhead-tile")
        value = str(raw).strip().lower()
        allowed = (
            "reference-qhead",
            "kvhead-tile",
            "rope-coeff-reference",
            "rope-coeff-head-tile",
            "rope-packed-coeff-head-tile",
            "rope-packed-coeff-head-tile-v2",
            "rope-packed-dp4a-warp-tile",
            "rope-packed-coeff-head-tile-v2b",
        )
        if value not in allowed:
            raise ValueError(
                "[BlockW4A2RoPE] invalid HS_BLOCK_W4A2_ROPE_SCORE_BACKEND="
                f"{raw!r}; expected one of {allowed}."
            )
        return value

    @staticmethod
    def _block_rescue_w4a2_rope_batch_score_enabled() -> bool:
        return os.environ.get("HS_BLOCK_W4A2_ROPE_BATCH_SCORE", "0") == "1"

    @staticmethod
    def _block_rescue_w4a2_rope_batch_allow_temp_arena() -> bool:
        return os.environ.get("HS_BLOCK_W4A2_ROPE_BATCH_ALLOW_TEMP_ARENA", "0") == "1"

    @staticmethod
    def _block_rescue_w4a2_rope_batch_multi_arena_enabled() -> bool:
        return os.environ.get("HS_BLOCK_W4A2_ROPE_BATCH_MULTI_ARENA", "1") == "1"

    @staticmethod
    def _block_rescue_w4a2_rope_score_backend_code() -> int:
        return {
            "reference-qhead": 0,
            "kvhead-tile": 1,
            "rope-coeff-reference": 2,
            "rope-coeff-head-tile": 3,
            "rope-packed-coeff-head-tile": 4,
            "rope-packed-coeff-head-tile-v2": 5,
            "rope-packed-dp4a-warp-tile": 5,
            "rope-packed-coeff-head-tile-v2b": 6,
        }[HSOffloadRuntime._block_rescue_w4a2_rope_score_backend()]

    @staticmethod
    def _block_rescue_w4a2_rope_coeff_algebra_validate_enabled() -> bool:
        return os.environ.get("HS_BLOCK_W4A2_ROPE_COEFF_ALGEBRA_VALIDATE", "0") == "1"

    @staticmethod
    def _block_rescue_w4a2_rope_coeff_compare_enabled() -> bool:
        return os.environ.get("HS_BLOCK_W4A2_ROPE_COEFF_COMPARE", "0") == "1"

    @staticmethod
    def _block_rescue_w4a2_rope_coeff_compare_rtol() -> float:
        return float(os.environ.get("HS_BLOCK_W4A2_ROPE_COEFF_COMPARE_RTOL", "5e-2"))

    @staticmethod
    def _block_rescue_w4a2_rope_coeff_head_tile_compare_enabled() -> bool:
        return os.environ.get("HS_BLOCK_W4A2_ROPE_COEFF_HEAD_TILE_COMPARE", "0") == "1"

    @staticmethod
    def _block_rescue_w4a2_rope_coeff_heads_per_cta() -> int:
        raw = str(os.environ.get("HS_BLOCK_W4A2_ROPE_COEFF_HEADS_PER_CTA", "4")).strip()
        try:
            return int(raw)
        except ValueError:
            return -1

    @staticmethod
    def _block_rescue_w4a2_rope_coeff_token_tile() -> int:
        raw = str(os.environ.get("HS_BLOCK_W4A2_ROPE_COEFF_TOKEN_TILE", "16")).strip()
        try:
            return int(raw)
        except ValueError:
            return -1

    @staticmethod
    def _block_rescue_w4a2_compare_enabled() -> bool:
        return os.environ.get("HS_BLOCK_W4A2_COMPARE", "0") == "1"

    @staticmethod
    def _block_rescue_w4a2_strict_enabled() -> bool:
        return os.environ.get("HS_BLOCK_W4A2_STRICT", "0") == "1"

    @staticmethod
    def _block_rescue_w4a2_verbose_enabled() -> bool:
        return (
            os.environ.get("HS_BLOCK_W4A2_VERBOSE", "0") == "1"
            or os.environ.get("HS_DECODE_PATH_VERBOSE", "0") == "1"
        )

    @staticmethod
    def _block_rescue_w4a2_max_layer() -> int:
        raw = os.environ.get("HS_BLOCK_W4A2_MAX_LAYER", str(2**31 - 1))
        try:
            return int(raw)
        except ValueError:
            return 2**31 - 1

    @staticmethod
    def _block_rescue_w4a2_cold_score_backend() -> str:
        raw = os.environ.get("HS_BLOCK_W4A2_COLD_SCORE_BACKEND", "coeff-int2")
        value = str(raw).strip().lower()
        allowed = ("reference", "dp4a", "coeff-int2", "coeff-int2-native-tile", "coeff-int2-head-tile")
        if value not in allowed:
            raise ValueError(
                "[BlockW4A2] invalid HS_BLOCK_W4A2_COLD_SCORE_BACKEND="
                f"{raw!r}; expected one of {allowed}."
            )
        return value

    @staticmethod
    def _block_rescue_w4a2_cold_score_compare_enabled() -> bool:
        return os.environ.get("HS_BLOCK_W4A2_COLD_SCORE_COMPARE", "0") == "1"

    @staticmethod
    def _block_rescue_w4a2_hot_score_backend() -> str:
        raw = os.environ.get("HS_BLOCK_W4A2_HOT_SCORE_BACKEND", "compact")
        value = str(raw).strip().lower()
        allowed = ("compact", "native-tile", "head-tile")
        if value not in allowed:
            raise ValueError(
                "[BlockW4A2] invalid HS_BLOCK_W4A2_HOT_SCORE_BACKEND="
                f"{raw!r}; expected one of {allowed}."
            )
        return value

    @staticmethod
    def _block_rescue_w4a2_hot_score_compare_enabled() -> bool:
        return os.environ.get("HS_BLOCK_W4A2_HOT_SCORE_COMPARE", "0") == "1"

    @staticmethod
    def _block_rescue_w4a2_hot_int4_integer_dot_debug_enabled() -> bool:
        return hot_int4_integer_dot_debug_enabled()

    @staticmethod
    def _block_rescue_w4a2_hot_int4_integer_dot_debug_sample() -> int:
        raw = os.environ.get("HS_BLOCK_W4A2_HOT_INT4_INTEGER_DOT_DEBUG_SAMPLE", "1024")
        try:
            return max(1, int(raw))
        except ValueError:
            return 1024

    @staticmethod
    def _block_rescue_w4a2_hot_int4_integer_dot_debug_max_print() -> int:
        raw = os.environ.get("HS_BLOCK_W4A2_HOT_INT4_INTEGER_DOT_DEBUG_MAX_PRINT", "5")
        try:
            return max(0, int(raw))
        except ValueError:
            return 5

    @staticmethod
    def _block_rescue_w4a2_hot_int4_integer_dot_debug_atol() -> float:
        raw = os.environ.get("HS_BLOCK_W4A2_HOT_INT4_INTEGER_DOT_DEBUG_ATOL", "1e-3")
        try:
            return float(raw)
        except ValueError:
            return 1e-3

    @staticmethod
    def _block_rescue_w4a2_hot_int4_integer_dot_debug_rtol() -> float:
        raw = os.environ.get("HS_BLOCK_W4A2_HOT_INT4_INTEGER_DOT_DEBUG_RTOL", "1e-3")
        try:
            return float(raw)
        except ValueError:
            return 1e-3

    @staticmethod
    def _block_rescue_w4a2_hot_int4_integer_dot_tensor_ab_enabled() -> bool:
        return hot_int4_integer_dot_tensor_ab_enabled()

    @staticmethod
    def _block_rescue_w4a2_hot_int4_integer_dot_tensor_ab_backend() -> str:
        return hot_int4_integer_dot_tensor_ab_backend()

    @staticmethod
    def _block_rescue_w4a2_hot_int4_integer_dot_tensor_ab_sample_tokens() -> int:
        raw = os.environ.get("HS_BLOCK_W4A2_HOT_INT4_INTEGER_DOT_TENSOR_AB_SAMPLE_TOKENS", "128")
        try:
            return max(1, int(raw))
        except ValueError:
            return 128

    @staticmethod
    def _block_rescue_w4a2_hot_int4_integer_dot_tensor_ab_sample_heads() -> int:
        raw = os.environ.get("HS_BLOCK_W4A2_HOT_INT4_INTEGER_DOT_TENSOR_AB_SAMPLE_HEADS", "8")
        try:
            return max(1, int(raw))
        except ValueError:
            return 8

    @staticmethod
    def _block_rescue_w4a2_hot_int4_integer_dot_tensor_ab_max_print() -> int:
        raw = os.environ.get("HS_BLOCK_W4A2_HOT_INT4_INTEGER_DOT_TENSOR_AB_MAX_PRINT", "5")
        try:
            return max(0, int(raw))
        except ValueError:
            return 5

    @staticmethod
    def _block_rescue_w4a2_hot_int4_integer_dot_tensor_ab_atol() -> float:
        raw = os.environ.get("HS_BLOCK_W4A2_HOT_INT4_INTEGER_DOT_TENSOR_AB_ATOL", "1e-3")
        try:
            return float(raw)
        except ValueError:
            return 1e-3

    @staticmethod
    def _block_rescue_w4a2_hot_int4_integer_dot_tensor_ab_rtol() -> float:
        raw = os.environ.get("HS_BLOCK_W4A2_HOT_INT4_INTEGER_DOT_TENSOR_AB_RTOL", "1e-3")
        try:
            return float(raw)
        except ValueError:
            return 1e-3

    @staticmethod
    def _block_rescue_w4a2_score_heads_per_cta() -> int:
        raw = os.environ.get("HS_BLOCK_W4A2_SCORE_HEADS_PER_CTA", "4")
        try:
            return int(raw)
        except ValueError:
            return 4

    @staticmethod
    def _block_rescue_w4a2_score_head_tile_compare_enabled() -> bool:
        return os.environ.get("HS_BLOCK_W4A2_SCORE_HEAD_TILE_COMPARE", "0") == "1"

    @staticmethod
    def _block_rescue_w4a2_score_head_tile_compare_rtol() -> float:
        return float(os.environ.get("HS_BLOCK_W4A2_SCORE_HEAD_TILE_COMPARE_RTOL", "5e-2"))

    @staticmethod
    def _block_rescue_w4a2_score_breakdown_enabled() -> bool:
        return (
            os.environ.get("HS_BLOCK_W4A2_SCORE_BREAKDOWN", "0") == "1"
            or os.environ.get("HS_BLOCK_W4A2_ROPE_SCORE_BREAKDOWN", "0") == "1"
        )

    @staticmethod
    def _block_rescue_w4a2_opt_batch_score_enabled() -> bool:
        return os.environ.get("HS_BLOCK_W4A2_OPT_BATCH_SCORE", "0") == "1"

    @staticmethod
    def _block_rescue_w4a2_opt_batch_score_compare_enabled() -> bool:
        return os.environ.get("HS_BLOCK_W4A2_OPT_BATCH_SCORE_COMPARE", "0") == "1"

    @staticmethod
    def _block_rescue_w4a2_opt_batch_score_compare_rtol() -> float:
        return float(os.environ.get("HS_BLOCK_W4A2_OPT_BATCH_SCORE_COMPARE_RTOL", "5e-2"))

    @staticmethod
    def _block_rescue_w4a2_value_breakdown_enabled() -> bool:
        return os.environ.get("HS_BLOCK_W4A2_VALUE_BREAKDOWN", "0") == "1"

    @staticmethod
    def _block_rescue_w4a2_value_wv_backend() -> str:
        raw = os.environ.get("HS_BLOCK_W4A2_VALUE_WV_BACKEND", "parallel")
        value = str(raw).strip().lower()
        return value if value in ("reference", "parallel") else "reference"

    @staticmethod
    def _block_rescue_w4a2_value_weighted_backend() -> str:
        raw = os.environ.get("HS_BLOCK_W4A2_VALUE_WEIGHTED_BACKEND", "block")
        value = str(raw).strip().lower()
        return value if value in ("reference", "block", "block-optimized") else "reference"

    @staticmethod
    def _block_rescue_w4a2_value_weighted_head_group() -> int:
        raw = os.environ.get("HS_BLOCK_W4A2_VALUE_WEIGHTED_HEAD_GROUP", "4")
        try:
            return max(int(raw), 1)
        except ValueError:
            return 4

    @staticmethod
    def _block_rescue_w4a2_hot_backend() -> str:
        raw = os.environ.get("HS_BLOCK_W4A2_HOT_BACKEND")
        if raw is not None:
            value = str(raw).strip().lower()
            if value in ("atomic", "dense-no-atomic", "grouped-no-atomic"):
                return value
        return (
            "dense-no-atomic"
            if os.environ.get("HS_BLOCK_W4A2_HOT_NO_ATOMIC", "0") != "0"
            else "atomic"
        )

    @staticmethod
    def _block_rescue_w4a2_hot_backend_code() -> int:
        return {
            "atomic": 0,
            "dense-no-atomic": 1,
            "grouped-no-atomic": 2,
        }[HSOffloadRuntime._block_rescue_w4a2_hot_backend()]

    @staticmethod
    def _block_rescue_w4a2_legacy_native_staging_enabled() -> bool:
        return os.environ.get("HS_BLOCK_W4A2_LEGACY_NATIVE_STAGING", "0") != "0"

    @staticmethod
    def _block_rescue_w4a2_native_staging_enabled() -> bool:
        return HSOffloadRuntime._block_rescue_w4a2_legacy_native_staging_enabled()

    @staticmethod
    def _block_rescue_w4a2_rescue_approx_enabled() -> bool:
        return os.environ.get("HS_BLOCK_W4A2_RESCUE_APPROX", "1") != "0"

    @staticmethod
    def _block_rescue_w4a2_hot_no_atomic_enabled() -> bool:
        return HSOffloadRuntime._block_rescue_w4a2_hot_backend() == "dense-no-atomic"

    @staticmethod
    def _block_rescue_w4a2_cold_nosync_enabled() -> bool:
        return os.environ.get("HS_BLOCK_W4A2_COLD_NOSYNC", "1") != "0"

    @staticmethod
    def _block_rescue_w4a2_metadata_cache_enabled() -> bool:
        return os.environ.get("HS_BLOCK_W4A2_METADATA_CACHE", "1") != "0"

    @staticmethod
    def _block_rescue_w4a2_metadata_cache_max_entries_from_env() -> int:
        raw = os.environ.get("HS_BLOCK_W4A2_METADATA_CACHE_MAX_ENTRIES", "128")
        try:
            return max(int(raw), 1)
        except ValueError:
            return 128

    @staticmethod
    def _block_rescue_w4a2_metadata_cache_auto_entries_enabled() -> bool:
        return os.environ.get("HS_BLOCK_W4A2_METADATA_CACHE_AUTO_ENTRIES", "1") != "0"

    @staticmethod
    def _block_rescue_w4a2_native_staging_cache_mode() -> str:
        raw = str(os.environ.get("HS_BLOCK_W4A2_NATIVE_STAGING_CACHE_MODE", "full")).strip().lower()
        if raw == "budget":
            raise ValueError(
                "budget mode was removed because LRU thrashes on cyclic decode workloads"
            )
        if raw in ("full", "window", "ephemeral"):
            return raw
        return "full"

    @staticmethod
    def _block_rescue_w4a2_native_staging_cache_mode_code(mode: Optional[str] = None) -> int:
        mode_name = str(mode or HSOffloadRuntime._block_rescue_w4a2_native_staging_cache_mode()).strip().lower()
        return {
            "full": 0,
            "window": 1,
            "ephemeral": 2,
        }.get(mode_name, 0)

    @staticmethod
    def _block_rescue_w4a2_native_staging_window_layers() -> int:
        raw = os.environ.get("HS_BLOCK_W4A2_NATIVE_STAGING_WINDOW_LAYERS", "2")
        try:
            return max(int(raw), 1)
        except ValueError:
            return 2

    @staticmethod
    def _block_rescue_w4a2_native_staging_cache_max_bytes() -> int:
        raw = os.environ.get("HS_BLOCK_W4A2_NATIVE_STAGING_CACHE_MAX_BYTES", "0")
        try:
            return max(int(raw), 0)
        except ValueError:
            return 0

    @staticmethod
    def _block_rescue_w4a2_native_staging_prefetch_enabled() -> bool:
        return os.environ.get("HS_BLOCK_W4A2_NATIVE_STAGING_PREFETCH", "0") == "1"

    @staticmethod
    def _block_rescue_w4a2_metadata_prebuild_enabled() -> bool:
        return os.environ.get("HS_BLOCK_W4A2_METADATA_PREBUILD", "0") == "1"

    @staticmethod
    def _block_rescue_w4a2_metadata_stats_from_chunks(chunks) -> tuple[int, int]:
        if not chunks:
            return 0, 0
        payload_bytes = 0
        for chunk in chunks:
            payload = getattr(chunk, "payload", None)
            payload_numel = int(payload.numel()) if isinstance(payload, torch.Tensor) else 0
            payload_bytes += int(getattr(chunk, "actual_bytes", payload_numel))
        return len(chunks), payload_bytes

    def _reset_m4_grouped_coeff_breakdown_stats(self):
        self._m4_grouped_coeff_total_time_s = 0.0
        self._m4_grouped_coeff_hidden_coeff_time_s = 0.0
        self._m4_grouped_coeff_int2_body_time_s = 0.0
        self._m4_grouped_coeff_outlier_correction_time_s = 0.0
        self._m4_grouped_coeff_add_scale_time_s = 0.0
        self._m4_grouped_coeff_lookup_time_s = 0.0
        self._m4_grouped_coeff_calls = 0

    def _record_m4_grouped_coeff_breakdown(self, timing_dict):
        if not timing_dict:
            return

        timing_dict = dict(timing_dict)
        scale = 1.0 / 1000.0
        total_ms = float(timing_dict.get("grouped_coeff_total_ms", 0.0))
        hidden_coeff_ms = float(timing_dict.get("grouped_coeff_hidden_coeff_ms", 0.0))
        int2_body_ms = float(timing_dict.get("grouped_coeff_int2_body_ms", 0.0))
        outlier_correction_ms = float(timing_dict.get("grouped_coeff_outlier_correction_ms", 0.0))
        add_scale_ms = float(timing_dict.get("grouped_coeff_add_scale_ms", 0.0))
        lookup_ms = float(timing_dict.get("grouped_coeff_lookup_ms", 0.0))

        self._m4_grouped_coeff_total_time_s += total_ms * scale
        self._m4_grouped_coeff_hidden_coeff_time_s += hidden_coeff_ms * scale
        self._m4_grouped_coeff_int2_body_time_s += int2_body_ms * scale
        self._m4_grouped_coeff_outlier_correction_time_s += outlier_correction_ms * scale
        self._m4_grouped_coeff_add_scale_time_s += add_scale_ms * scale
        self._m4_grouped_coeff_lookup_time_s += lookup_ms * scale

        if os.environ.get("HS_DECODE_PATH_VERBOSE", "0") == "1" and self._grouped_asym_int2_score_breakdown_enabled():
            print(
                "[GroupedAsymInt2Coeff] score breakdown: "
                f"lookup={lookup_ms:.3f}ms, hidden_coeff={hidden_coeff_ms:.3f}ms, "
                f"int2_body={int2_body_ms:.3f}ms, outlier={outlier_correction_ms:.3f}ms, "
                f"add_scale={add_scale_ms:.3f}ms, total={total_ms:.3f}ms",
                flush=True,
            )

    def _reset_block_rescue_w4a2_score_breakdown_stats(self):
        self._block_rescue_w4a2_score_total_breakdown_time_s = 0.0
        self._block_rescue_w4a2_score_validate_time_s = 0.0
        self._block_rescue_w4a2_score_hidden_coeff_time_s = 0.0
        self._block_rescue_w4a2_score_reference_from_hidden_coeff_time_s = 0.0
        self._block_rescue_w4a2_score_hot_from_hidden_coeff_time_s = 0.0
        self._block_rescue_w4a2_score_hot_compact_time_s = 0.0
        self._block_rescue_w4a2_score_hot_native_tile_time_s = 0.0
        self._block_rescue_w4a2_score_rescue_from_hidden_coeff_time_s = 0.0
        self._block_rescue_w4a2_score_hot_rescue_from_hidden_coeff_time_s = 0.0
        self._block_rescue_w4a2_score_cold_dp4a_time_s = 0.0
        self._block_rescue_w4a2_score_cold_coeff_int2_time_s = 0.0
        self._block_rescue_w4a2_score_cold_coeff_int2_native_tile_time_s = 0.0
        self._block_rescue_w4a2_score_add_hot_cold_time_s = 0.0
        self._block_rescue_w4a2_score_softmax_scale_time_s = 0.0
        self._block_rescue_w4a2_score_breakdown_calls = 0

    def _record_block_rescue_w4a2_score_breakdown(self, timing_dict):
        if not timing_dict:
            return

        timing_dict = dict(timing_dict)
        scale = 1.0 / 1000.0
        total_ms = float(timing_dict.get("score_total_ms", 0.0))
        validate_ms = float(timing_dict.get("score_validate_ms", 0.0))
        hidden_coeff_ms = float(timing_dict.get("score_hidden_coeff_ms", 0.0))
        reference_ms = float(timing_dict.get("score_reference_from_hidden_coeff_ms", 0.0))
        hot_ms = float(timing_dict.get("score_hot_from_hidden_coeff_ms", 0.0))
        hot_compact_ms = float(timing_dict.get("score_hot_compact_ms", 0.0))
        hot_native_tile_ms = float(timing_dict.get("score_hot_native_tile_ms", 0.0))
        rescue_ms = float(timing_dict.get("score_rescue_from_hidden_coeff_ms", 0.0))
        hot_rescue_ms = float(timing_dict.get("score_hot_rescue_from_hidden_coeff_ms", 0.0))
        cold_dp4a_ms = float(timing_dict.get("score_cold_dp4a_ms", 0.0))
        cold_coeff_int2_ms = float(timing_dict.get("score_cold_coeff_int2_ms", 0.0))
        cold_coeff_int2_native_tile_ms = float(
            timing_dict.get("score_cold_coeff_int2_native_tile_ms", 0.0)
        )
        add_hot_cold_ms = float(timing_dict.get("score_add_hot_cold_ms", 0.0))
        softmax_scale_ms = float(timing_dict.get("score_softmax_scale_ms", 0.0))

        self._block_rescue_w4a2_score_total_breakdown_time_s += total_ms * scale
        self._block_rescue_w4a2_score_validate_time_s += validate_ms * scale
        self._block_rescue_w4a2_score_hidden_coeff_time_s += hidden_coeff_ms * scale
        self._block_rescue_w4a2_score_reference_from_hidden_coeff_time_s += reference_ms * scale
        self._block_rescue_w4a2_score_hot_from_hidden_coeff_time_s += hot_ms * scale
        self._block_rescue_w4a2_score_hot_compact_time_s += hot_compact_ms * scale
        self._block_rescue_w4a2_score_hot_native_tile_time_s += hot_native_tile_ms * scale
        self._block_rescue_w4a2_score_rescue_from_hidden_coeff_time_s += rescue_ms * scale
        self._block_rescue_w4a2_score_hot_rescue_from_hidden_coeff_time_s += hot_rescue_ms * scale
        self._block_rescue_w4a2_score_cold_dp4a_time_s += cold_dp4a_ms * scale
        self._block_rescue_w4a2_score_cold_coeff_int2_time_s += cold_coeff_int2_ms * scale
        self._block_rescue_w4a2_score_cold_coeff_int2_native_tile_time_s += (
            cold_coeff_int2_native_tile_ms * scale
        )
        self._block_rescue_w4a2_score_add_hot_cold_time_s += add_hot_cold_ms * scale
        self._block_rescue_w4a2_score_softmax_scale_time_s += softmax_scale_ms * scale
        self._block_rescue_w4a2_score_breakdown_calls += 1

        if self._block_rescue_w4a2_verbose_enabled() and self._block_rescue_w4a2_score_breakdown_enabled():
            print(
                "[BlockW4A2] score breakdown: "
                f"validate={validate_ms:.3f}ms, hidden_coeff={hidden_coeff_ms:.3f}ms, "
                f"ref_from_hidden={reference_ms:.3f}ms, hot={hot_ms:.3f}ms, "
                f"hot_compact={hot_compact_ms:.3f}ms, hot_native_tile={hot_native_tile_ms:.3f}ms, "
                f"rescue={rescue_ms:.3f}ms, "
                f"hot_rescue={hot_rescue_ms:.3f}ms, cold_dp4a={cold_dp4a_ms:.3f}ms, "
                f"cold_coeff_int2={cold_coeff_int2_ms:.3f}ms, "
                f"cold_coeff_int2_native_tile={cold_coeff_int2_native_tile_ms:.3f}ms, "
                f"add={add_hot_cold_ms:.3f}ms, scale={softmax_scale_ms:.3f}ms, total={total_ms:.3f}ms",
                flush=True,
            )

    def _reset_block_rescue_w4a2_rope_score_breakdown_stats(self):
        self._block_w4a2_rope_score_reference_qhead_time_s = 0.0
        self._block_w4a2_rope_score_kvhead_tile_time_s = 0.0
        self._block_w4a2_rope_score_rope_coeff_reference_time_s = 0.0
        self._block_w4a2_rope_score_rope_coeff_head_tile_time_s = 0.0
        self._block_w4a2_rope_score_rope_packed_coeff_head_tile_time_s = 0.0
        self._block_w4a2_rope_score_rope_packed_coeff_head_tile_v2_time_s = 0.0
        self._block_w4a2_rope_score_rope_packed_coeff_head_tile_v2b_time_s = 0.0
        self._block_w4a2_rope_q_rope_prepare_time_s = 0.0
        self._block_w4a2_rope_wk_dequant_or_tile_time_s = 0.0
        self._block_w4a2_rope_hidden_tile_decode_time_s = 0.0
        self._block_w4a2_rope_rescue_correction_time_s = 0.0
        self._block_w4a2_rope_score_breakdown_calls = 0

    def _record_block_rescue_w4a2_rope_score_breakdown(self, timing_dict):
        if not timing_dict:
            return

        timing_dict = dict(timing_dict)
        scale = 1.0 / 1000.0
        reference_qhead_ms = float(timing_dict.get("block_w4a2_rope_score_reference_qhead_ms", 0.0))
        kvhead_tile_ms = float(timing_dict.get("block_w4a2_rope_score_kvhead_tile_ms", 0.0))
        rope_coeff_reference_ms = float(timing_dict.get("block_w4a2_rope_score_rope_coeff_reference_ms", 0.0))
        rope_coeff_head_tile_ms = float(timing_dict.get("block_w4a2_rope_score_rope_coeff_head_tile_ms", 0.0))
        rope_packed_coeff_head_tile_ms = float(
            timing_dict.get("block_w4a2_rope_score_rope_packed_coeff_head_tile_ms", 0.0)
        )
        rope_packed_coeff_head_tile_v2_ms = float(
            timing_dict.get("block_w4a2_rope_score_rope_packed_coeff_head_tile_v2_ms", 0.0)
        )
        rope_packed_coeff_head_tile_v2b_ms = float(
            timing_dict.get("block_w4a2_rope_score_rope_packed_coeff_head_tile_v2b_ms", 0.0)
        )
        q_rope_prepare_ms = float(timing_dict.get("q_rope_prepare_ms", 0.0))
        wk_dequant_or_tile_ms = float(timing_dict.get("wk_dequant_or_tile_ms", 0.0))
        hidden_tile_decode_ms = float(timing_dict.get("hidden_tile_decode_ms", 0.0))
        rescue_correction_ms = float(timing_dict.get("rescue_correction_ms", 0.0))

        self._block_w4a2_rope_score_reference_qhead_time_s += reference_qhead_ms * scale
        self._block_w4a2_rope_score_kvhead_tile_time_s += kvhead_tile_ms * scale
        self._block_w4a2_rope_score_rope_coeff_reference_time_s += rope_coeff_reference_ms * scale
        self._block_w4a2_rope_score_rope_coeff_head_tile_time_s += rope_coeff_head_tile_ms * scale
        self._block_w4a2_rope_score_rope_packed_coeff_head_tile_time_s += rope_packed_coeff_head_tile_ms * scale
        self._block_w4a2_rope_score_rope_packed_coeff_head_tile_v2_time_s += rope_packed_coeff_head_tile_v2_ms * scale
        self._block_w4a2_rope_score_rope_packed_coeff_head_tile_v2b_time_s += rope_packed_coeff_head_tile_v2b_ms * scale
        self._block_w4a2_rope_q_rope_prepare_time_s += q_rope_prepare_ms * scale
        self._block_w4a2_rope_wk_dequant_or_tile_time_s += wk_dequant_or_tile_ms * scale
        self._block_w4a2_rope_hidden_tile_decode_time_s += hidden_tile_decode_ms * scale
        self._block_w4a2_rope_rescue_correction_time_s += rescue_correction_ms * scale
        self._block_w4a2_rope_score_breakdown_calls += 1
        backend_name = str(timing_dict.get("block_w4a2_rope_score_backend", "unknown"))
        self._block_w4a2_rope_score_backend_last = backend_name

        if self._block_rescue_w4a2_verbose_enabled() and self._block_rescue_w4a2_score_breakdown_enabled():
            print(
                "[BlockW4A2RoPE] score breakdown: "
                f"backend={backend_name}, reference_qhead={reference_qhead_ms:.3f}ms, "
                f"kvhead_tile={kvhead_tile_ms:.3f}ms, rope_coeff_reference={rope_coeff_reference_ms:.3f}ms, "
                f"rope_coeff_head_tile={rope_coeff_head_tile_ms:.3f}ms, "
                f"rope_packed_coeff_head_tile={rope_packed_coeff_head_tile_ms:.3f}ms, "
                f"rope_packed_coeff_head_tile_v2={rope_packed_coeff_head_tile_v2_ms:.3f}ms, "
                f"rope_packed_coeff_head_tile_v2b={rope_packed_coeff_head_tile_v2b_ms:.3f}ms, "
                f"q_rope={q_rope_prepare_ms:.3f}ms, "
                f"wk_tile={wk_dequant_or_tile_ms:.3f}ms, hidden_tile={hidden_tile_decode_ms:.3f}ms, "
                f"rescue={rescue_correction_ms:.3f}ms",
                flush=True,
            )

    def _reset_block_rescue_w4a2_value_breakdown_stats(self):
        self._block_rescue_w4a2_value_total_breakdown_time_s = 0.0
        self._block_rescue_w4a2_value_validate_time_s = 0.0
        self._block_rescue_w4a2_value_weighted_hidden_sum_time_s = 0.0
        self._block_rescue_w4a2_value_wv_projection_time_s = 0.0
        self._block_rescue_w4a2_value_output_format_time_s = 0.0
        self._block_rescue_w4a2_value_other_time_s = 0.0
        self._block_rescue_w4a2_value_breakdown_calls = 0

    def _record_block_rescue_w4a2_hot_backend_profile(self, native_staging, hot_backend_name: str) -> None:
        backend_name = str(hot_backend_name).strip().lower()
        self._block_rescue_w4a2_hot_backend_code_last = int({
            "atomic": 0,
            "dense-no-atomic": 1,
            "grouped-no-atomic": 2,
        }.get(backend_name, 0))
        if backend_name == "grouped-no-atomic":
            self._block_rescue_w4a2_hot_backend_grouped_no_atomic_calls += 1
        elif backend_name == "dense-no-atomic":
            self._block_rescue_w4a2_hot_backend_dense_no_atomic_calls += 1
        else:
            self._block_rescue_w4a2_hot_backend_atomic_calls += 1
        if backend_name != "grouped-no-atomic" or native_staging is None:
            return
        num_entries = int(native_staging.hot_group_entries.numel()) if isinstance(native_staging.hot_group_entries, torch.Tensor) else 0
        active_dim_blocks = (
            int(native_staging.hot_active_dim_block_ids.numel())
            if isinstance(native_staging.hot_active_dim_block_ids, torch.Tensor)
            else 0
        )
        self._block_rescue_w4a2_hot_grouped_stats_count += 1
        self._block_rescue_w4a2_hot_grouped_num_entries_total += int(num_entries)
        self._block_rescue_w4a2_hot_grouped_active_dim_blocks_total += int(active_dim_blocks)
        self._block_rescue_w4a2_hot_grouped_num_dim_blocks_total += int(getattr(native_staging, "num_dim_blocks", 0))

    def _record_block_rescue_w4a2_value_breakdown(self, timing_dict):
        if not timing_dict:
            return

        timing_dict = dict(timing_dict)
        scale = 1.0 / 1000.0
        total_ms = float(timing_dict.get("value_total_ms", 0.0))
        validate_ms = float(timing_dict.get("value_validate_ms", 0.0))
        weighted_hidden_sum_ms = float(timing_dict.get("value_weighted_hidden_sum_ms", 0.0))
        wv_projection_ms = float(timing_dict.get("value_wv_projection_ms", 0.0))
        output_format_ms = float(timing_dict.get("value_output_format_ms", 0.0))
        other_ms = float(timing_dict.get("value_other_ms", 0.0))

        self._block_rescue_w4a2_value_total_breakdown_time_s += total_ms * scale
        self._block_rescue_w4a2_value_validate_time_s += validate_ms * scale
        self._block_rescue_w4a2_value_weighted_hidden_sum_time_s += weighted_hidden_sum_ms * scale
        self._block_rescue_w4a2_value_wv_projection_time_s += wv_projection_ms * scale
        self._block_rescue_w4a2_value_output_format_time_s += output_format_ms * scale
        self._block_rescue_w4a2_value_other_time_s += other_ms * scale
        self._block_rescue_w4a2_value_breakdown_calls += 1

        if self._block_rescue_w4a2_verbose_enabled() and self._block_rescue_w4a2_value_breakdown_enabled():
            print(
                "[BlockW4A2] value breakdown: "
                f"validate={validate_ms:.3f}ms, weighted_hidden={weighted_hidden_sum_ms:.3f}ms, "
                f"wv_proj={wv_projection_ms:.3f}ms, format={output_format_ms:.3f}ms, "
                f"other={other_ms:.3f}ms, total={total_ms:.3f}ms",
                flush=True,
            )

    def _clear_block_rescue_w4a2_metadata_cache(self):
        self._block_rescue_w4a2_metadata_cache.clear()

    def _block_rescue_w4a2_metadata_cache_live_entries(self) -> int:
        return int(len(self._block_rescue_w4a2_metadata_cache))

    def _block_rescue_w4a2_native_staging_cache_live_entries(self) -> int:
        return int(len(self._block_rescue_w4a2_native_staging_cache))

    def _block_rescue_w4a2_native_staging_cache_pinned_entries(self) -> int:
        return int(
            sum(
                1
                for record in self._block_rescue_w4a2_native_staging_cache.values()
                if int(getattr(record, "pinned_count", 0)) > 0
            )
        )

    def _iter_unique_block_rescue_w4a2_cached_metadata(self):
        seen = set()
        for metadata in self._block_rescue_w4a2_metadata_cache.values():
            if metadata is None:
                continue
            metadata_id = id(metadata)
            if metadata_id in seen:
                continue
            seen.add(metadata_id)
            yield metadata

    def _block_rescue_w4a2_descriptor_metadata_live_bytes(self) -> int:
        total = 0
        for metadata in self._iter_unique_block_rescue_w4a2_cached_metadata():
            total += int(getattr(metadata, "descriptor_live_bytes", block_w4a2_descriptor_metadata_nbytes(metadata)))
        return int(total)

    def _block_rescue_w4a2_metadata_payload_copy_live_bytes(self) -> int:
        total = 0
        for metadata in self._iter_unique_block_rescue_w4a2_cached_metadata():
            total += int(getattr(metadata, "metadata_payload_copy_live_bytes", 0))
        return int(total)

    def _block_rescue_w4a2_duplicate_payload_copy_count(self) -> int:
        total = 0
        for metadata in self._iter_unique_block_rescue_w4a2_cached_metadata():
            total += int(getattr(metadata, "duplicate_payload_copy_count", 0))
        return int(total)

    def _block_rescue_w4a2_payload_arena_live_bytes(self) -> int:
        if hasattr(self.store, "hidden_store_payload_arena_live_bytes"):
            return int(self.store.hidden_store_payload_arena_live_bytes())
        seen = set()
        total = 0
        for metadata in self._iter_unique_block_rescue_w4a2_cached_metadata():
            payload_arena = getattr(metadata, "payload_arena", None)
            arena_tensor = getattr(payload_arena, "arena", None)
            if arena_tensor is None:
                continue
            arena_key = getattr(payload_arena, "owner_key", None)
            if arena_key is None:
                arena_key = id(arena_tensor)
            if arena_key in seen:
                continue
            seen.add(arena_key)
            total += int(getattr(payload_arena, "total_bytes", int(arena_tensor.numel())))
        return int(total)

    def _block_rescue_w4a2_cold_q2_persistent_live_bytes(self) -> int:
        seen = set()
        total = 0
        for record in self._block_rescue_w4a2_native_staging_cache.values():
            staging = getattr(record, "staging", None)
            if staging is None:
                continue
            staging_id = id(staging)
            if staging_id in seen:
                continue
            seen.add(staging_id)
            cold_q2 = getattr(staging, "cold_q2", None)
            if isinstance(cold_q2, torch.Tensor):
                total += int(cold_q2.numel()) * int(cold_q2.element_size())
        return int(total)

    def _block_rescue_w4a2_hot_q4_persistent_live_bytes(self) -> int:
        seen = set()
        total = 0
        for record in self._block_rescue_w4a2_native_staging_cache.values():
            staging = getattr(record, "staging", None)
            if staging is None:
                continue
            staging_id = id(staging)
            if staging_id in seen:
                continue
            seen.add(staging_id)
            hot_q4 = getattr(staging, "hot_q4", None)
            if isinstance(hot_q4, torch.Tensor):
                total += int(hot_q4.numel()) * int(hot_q4.element_size())
        return int(total)

    def _load_block_w4a2_cuda_ext(self):
        ext = getattr(self, "_block_w4a2_cuda_ext", None)
        if ext is not None:
            return ext
        try:
            ext = load_block_rescue_w4a2_cuda_module()
        except Exception:
            ext = None
        self._block_w4a2_cuda_ext = ext
        return ext

    def _block_rescue_w4a2_extension_debug_counters(self) -> dict[str, int]:
        ext = self._load_block_w4a2_cuda_ext()
        if ext is None:
            return {}
        if hasattr(ext, "get_debug_counters"):
            try:
                return {str(k): int(v) for k, v in dict(ext.get_debug_counters()).items()}
            except Exception:
                return {}
        return {}

    def _block_rescue_w4a2_arena_path_enabled(self) -> bool:
        return bool(getattr(self.store, "storage_device", "") == "cuda")

    def _update_block_rescue_w4a2_metadata_cache_capacity(self, batch_size: int) -> None:
        configured = max(
            int(
                getattr(
                    self,
                    "_block_rescue_w4a2_metadata_cache_configured_max_entries",
                    getattr(self, "_block_rescue_w4a2_metadata_cache_max_entries", 128),
                )
            ),
            1,
        )
        effective = configured
        if self._block_rescue_w4a2_metadata_cache_auto_entries_enabled():
            num_layers = int(getattr(getattr(self, "store", None), "num_layers", 0) or 0)
            if int(batch_size) > 0 and num_layers > 0:
                effective = max(effective, int(batch_size) * num_layers)
        if int(getattr(self, "_block_rescue_w4a2_metadata_cache_max_entries", 0) or 0) < effective:
            self._block_rescue_w4a2_metadata_cache_max_entries = int(effective)
        elif not self._block_rescue_w4a2_metadata_cache_auto_entries_enabled():
            self._block_rescue_w4a2_metadata_cache_max_entries = int(configured)

    @staticmethod
    def _block_rescue_w4a2_metadata_signature_from_metadata(metadata):
        return getattr(metadata, "cache_signature", None) if metadata is not None else None

    def _attach_block_rescue_w4a2_native_staging_to_metadata(self, metadata, cache_key, staging) -> None:
        if metadata is None:
            return
        if cache_key is not None:
            setattr(metadata, "cache_signature", cache_key)
        metadata.native_staging = staging

    def _register_block_rescue_w4a2_native_staging_metadata_ref(self, record, metadata) -> None:
        if record is None or metadata is None:
            return
        refs = list(getattr(record, "metadata_refs", None) or [])
        for ref in refs:
            if ref() is metadata:
                record.metadata_refs = refs
                return
        try:
            refs.append(weakref.ref(metadata))
        except TypeError:
            refs.append(lambda metadata=metadata: metadata)
        record.metadata_refs = refs

    def _detach_block_rescue_w4a2_native_staging_from_metadata(self, metadata, cache_key=None, staging=None) -> None:
        if metadata is None:
            return
        current_staging = getattr(metadata, "native_staging", None)
        if staging is not None and current_staging is not staging:
            return
        if cache_key is not None:
            metadata_key = getattr(metadata, "cache_signature", None)
            if metadata_key is not None and metadata_key != cache_key and staging is None:
                return
        metadata.native_staging = None

    def _touch_block_rescue_w4a2_native_staging_layer(self, layer_idx: Optional[int]) -> None:
        if layer_idx is None:
            return
        layer_idx = int(layer_idx)
        if layer_idx < 0:
            return
        self._block_rescue_w4a2_native_staging_recent_layers[layer_idx] = None
        self._block_rescue_w4a2_native_staging_recent_layers.move_to_end(layer_idx)

    @staticmethod
    def _block_rescue_w4a2_chunk_kind(chunk) -> str:
        kind = getattr(chunk, "chunk_kind", None)
        if kind:
            return str(kind)
        return "alias" if bool(getattr(chunk, "is_alias", False)) else "encoded"

    def _next_block_rescue_w4a2_native_staging_use_counter(self) -> int:
        self._block_rescue_w4a2_native_staging_use_counter = int(
            getattr(self, "_block_rescue_w4a2_native_staging_use_counter", 0)
        ) + 1
        return int(self._block_rescue_w4a2_native_staging_use_counter)

    def _block_rescue_w4a2_native_staging_window_active_entries(self) -> int:
        return int(
            sum(
                1
                for cache_key in getattr(self, "_block_rescue_w4a2_native_staging_window_active_keys", set())
                if cache_key in self._block_rescue_w4a2_native_staging_cache
            )
        )

    def _block_rescue_w4a2_native_staging_window_prefetched_entries(self) -> int:
        return int(
            sum(
                1
                for record in self._block_rescue_w4a2_native_staging_cache.values()
                if bool(getattr(record, "prefetched", False))
            )
        )

    @staticmethod
    def _current_cuda_stream(device=None):
        try:
            return torch.cuda.current_stream(device=device) if device is not None else torch.cuda.current_stream()
        except TypeError:
            return torch.cuda.current_stream()

    def _get_block_rescue_w4a2_native_staging_prefetch_stream(self, device):
        device_obj = torch.device(device)
        if device_obj.type != "cuda" or not torch.cuda.is_available():
            return None
        key = (str(device_obj.type), int(device_obj.index) if device_obj.index is not None else -1)
        streams = getattr(self, "_block_rescue_w4a2_native_staging_prefetch_streams", None)
        if streams is None:
            streams = {}
            self._block_rescue_w4a2_native_staging_prefetch_streams = streams
        stream = streams.get(key)
        if stream is not None:
            return stream
        try:
            stream = torch.cuda.Stream(device=device_obj)
        except TypeError:
            stream = torch.cuda.Stream()
        streams[key] = stream
        return stream

    def _record_block_rescue_w4a2_native_staging_stream_use(self, staging, stream) -> None:
        if staging is None or stream is None:
            return

        seen = set()

        def _visit(value):
            if value is None:
                return
            if torch.is_tensor(value):
                if value.is_cuda and hasattr(value, "record_stream"):
                    value.record_stream(stream)
                return
            value_id = id(value)
            if value_id in seen:
                return
            seen.add(value_id)
            if isinstance(value, dict):
                for nested in value.values():
                    _visit(nested)
                return
            if isinstance(value, (list, tuple, set)):
                for nested in value:
                    _visit(nested)
                return
            if hasattr(value, "__dict__"):
                for nested in vars(value).values():
                    _visit(nested)

        _visit(staging)

    def _make_block_rescue_w4a2_prefetch_compressed_past_from_store(self, layer_idx: int):
        store = getattr(self, "store", None)
        if store is None or not hasattr(store, "has_layer") or not store.has_layer(layer_idx):
            return None

        if self.mode == "decode":
            step_state = self._require_decode_step_state()
            # Pass the CPU mirror: get_past_hiddens only uses this for CPU-side
            # bookkeeping, and the GPU tensor would force a device sync here on
            # every layer (see HSDecodeStepState.cache_seqlens_cpu).
            layer_past_hiddens = store.get_past_hiddens(
                layer_idx,
                cache_seqlens=step_state.cache_seqlens_cpu,
            )
        else:
            layer_past_hiddens = store.get_past_hiddens(layer_idx)
        if layer_past_hiddens is None:
            return None

        block_size = int(getattr(store, "block_size", getattr(self.config, "block_size", 0)) or 0)
        if block_size <= 0:
            raise RuntimeError(
                "[BlockW4A2] native staging prefetch requires a positive block_size to derive token spans."
            )

        chunks_by_batch = []
        for batch_idx, logical_chunks in enumerate(getattr(layer_past_hiddens, "encoded_chunks_by_batch", [])):
            offset = 0
            batch_chunks = []
            for logical_chunk in logical_chunks:
                chunk_kind = self._block_rescue_w4a2_chunk_kind(logical_chunk)
                source_chunk = logical_chunk
                if chunk_kind == "alias":
                    source_chunk = store._resolve_logical_chunk(int(layer_idx), logical_chunk)
                payload = getattr(source_chunk, "payload", None)
                if payload is None:
                    raise RuntimeError(
                        "[BlockW4A2] native staging prefetch could not resolve a payload for "
                        f"layer={int(layer_idx)}, batch={int(batch_idx)}, kind={chunk_kind}."
                    )
                batch_chunks.append(
                    SimpleNamespace(
                        payload=payload,
                        actual_bytes=int(getattr(source_chunk, "actual_bytes", int(payload.numel()))),
                        token_start=int(offset),
                        token_len=int(block_size),
                        global_block_id=int(getattr(source_chunk, "global_block_id", 0)),
                        source_layer_idx=int(
                            getattr(source_chunk, "source_layer_idx", layer_idx)
                            if getattr(source_chunk, "source_layer_idx", None) is not None
                            else int(layer_idx)
                        ),
                        requested_layer_idx=int(layer_idx),
                        chunk_kind=str(chunk_kind),
                        ready_event=getattr(source_chunk, "ready_event", None),
                    )
                )
                offset += int(block_size)
            chunks_by_batch.append(batch_chunks)

        codec = getattr(store, "codec", None)
        return SimpleNamespace(
            layer_idx=int(layer_idx),
            chunks_by_batch=chunks_by_batch,
            codec_name=str(getattr(store, "codec_name", getattr(self.config, "codec_name", ""))),
            block_size=int(block_size),
            hidden_dim=int(getattr(store, "hidden_dim", getattr(self.config, "hidden_dim", 0))),
            group_size=getattr(codec, "group_size", getattr(self.config, "quant_group_size", None)),
            outlier_k=getattr(codec, "outlier_k", getattr(store, "outlier_k", None)),
        )

    def _mark_block_rescue_w4a2_native_staging_prefetched(self, cache_key, batch_idx: int) -> None:
        record = self._block_rescue_w4a2_native_staging_cache.get(cache_key)
        if record is None:
            return
        record.prefetched = True
        record.batch_idx = int(batch_idx)

    def _schedule_block_rescue_w4a2_native_staging_prefetch(
        self,
        current_layer_idx: int,
        device,
    ) -> None:
        if self._block_rescue_w4a2_native_staging_cache_mode() != "window":
            return

        window_layers = max(int(self._block_rescue_w4a2_native_staging_window_layers()), 1)
        num_layers = int(getattr(getattr(self, "store", None), "num_layers", 0) or 0)
        if num_layers <= 0:
            return

        prefetch_stream = self._get_block_rescue_w4a2_native_staging_prefetch_stream(device)
        if prefetch_stream is None:
            return

        active_keys = set()
        start_time = time.perf_counter()
        try:
            for future_layer_idx in range(int(current_layer_idx) + 1, min(int(current_layer_idx) + window_layers + 1, num_layers)):
                if not self.store.has_layer(future_layer_idx):
                    self._block_rescue_w4a2_native_staging_prefetch_skip_no_layer += 1
                    self._block_rescue_w4a2_native_staging_prefetch_no_metadata += 1
                    continue
                prefetch_compressed_past = self._make_block_rescue_w4a2_prefetch_compressed_past_from_store(future_layer_idx)
                if prefetch_compressed_past is None:
                    self._block_rescue_w4a2_native_staging_prefetch_skip_no_layer += 1
                    self._block_rescue_w4a2_native_staging_prefetch_no_metadata += 1
                    continue

                future_chunks_by_batch = getattr(prefetch_compressed_past, "chunks_by_batch", [])
                if not future_chunks_by_batch or not any(future_chunks_by_batch):
                    self._block_rescue_w4a2_native_staging_prefetch_skip_no_chunks += 1
                    self._block_rescue_w4a2_native_staging_prefetch_no_metadata += 1
                    continue

                for batch_idx, batch_chunks in enumerate(future_chunks_by_batch):
                    if not batch_chunks:
                        self._block_rescue_w4a2_native_staging_prefetch_skip_no_chunks += 1
                        self._block_rescue_w4a2_native_staging_prefetch_no_metadata += 1
                        continue
                    cache_key = build_block_rescue_w4a2_batch_cache_signature(
                        compressed_past=prefetch_compressed_past,
                        batch_idx=batch_idx,
                        device=device,
                        cache_epoch=self._block_rescue_w4a2_metadata_cache_epoch,
                        rescue_k=BLOCK_RESCUE_W4A2_RESCUE_K,
                    )
                    if cache_key is None:
                        self._block_rescue_w4a2_native_staging_prefetch_skip_no_chunks += 1
                        self._block_rescue_w4a2_native_staging_prefetch_no_metadata += 1
                        continue

                    active_keys.add(cache_key)
                    self._block_rescue_w4a2_native_staging_prefetch_attempts += 1
                    existing = self._block_rescue_w4a2_native_staging_cache.get(cache_key)
                    if existing is not None and not bool(getattr(existing, "failed", False)):
                        self._block_rescue_w4a2_native_staging_cache.move_to_end(cache_key)
                        existing.last_used_counter = self._next_block_rescue_w4a2_native_staging_use_counter()
                        self._block_rescue_w4a2_native_staging_prefetch_hits += 1
                        if bool(getattr(existing, "in_flight", False)):
                            self._block_rescue_w4a2_native_staging_prefetch_already_inflight += 1
                        else:
                            self._block_rescue_w4a2_native_staging_prefetch_already_ready += 1
                        continue

                    self._block_rescue_w4a2_native_staging_prefetch_misses += 1
                    try:
                        with (torch.cuda.stream(prefetch_stream) if torch.cuda.is_available() else nullcontext()):
                            for chunk in batch_chunks:
                                ready_event = getattr(chunk, "ready_event", None)
                                if ready_event is not None:
                                    prefetch_stream.wait_event(ready_event)
                            metadata = self._get_or_build_block_rescue_w4a2_batch_metadata(
                                compressed_past=prefetch_compressed_past,
                                batch_idx=batch_idx,
                                device=device,
                            )
                            if metadata is None:
                                self._block_rescue_w4a2_native_staging_prefetch_failures += 1
                                continue
                            timing_pair = self._timing_pair()
                            self._record_start(timing_pair, prefetch_stream)
                            native_staging = ensure_block_rescue_w4a2_native_staging(metadata)
                            self._record_end(
                                timing_pair,
                                prefetch_stream,
                                self._block_rescue_w4a2_native_staging_event_pairs,
                            )
                            if native_staging is None:
                                self._block_rescue_w4a2_native_staging_prefetch_failures += 1
                                continue
                            self._block_rescue_w4a2_native_staging_build_calls += 1
                            staged_bytes = int(block_rescue_w4a2_native_staging_nbytes(native_staging))
                            self._block_rescue_w4a2_native_staging_bytes_total += staged_bytes
                            self._block_rescue_w4a2_native_staging_prefetch_scheduled += 1
                            self._block_rescue_w4a2_native_staging_prefetch_stream_scheduled_bytes += staged_bytes
                            ready_event = torch.cuda.Event() if torch.cuda.is_available() else None
                            if ready_event is not None:
                                ready_event.record(prefetch_stream)
                            self._put_block_rescue_w4a2_native_staging_cache(
                                cache_key,
                                metadata,
                                native_staging,
                                future_layer_idx,
                                batch_idx=batch_idx,
                                ready_event=ready_event,
                                stream=prefetch_stream,
                                in_flight=ready_event is not None,
                                prefetched=True,
                            )
                            self._mark_block_rescue_w4a2_native_staging_prefetched(cache_key, batch_idx)
                    except Exception:
                        self._block_rescue_w4a2_native_staging_prefetch_failures += 1
                        self._evict_block_rescue_w4a2_native_staging_cache_entry(cache_key, count_as_evict=False)
                        cached_metadata = self._block_rescue_w4a2_metadata_cache.get(cache_key)
                        if cached_metadata is not None:
                            cached_metadata.native_staging = None
                        if self._block_rescue_w4a2_verbose_enabled():
                            logger.exception(
                                "[BlockW4A2] native staging prefetch failed for layer=%s batch=%s",
                                int(future_layer_idx),
                                int(batch_idx),
                            )
            self._block_rescue_w4a2_native_staging_window_active_keys = active_keys
        finally:
            self._block_rescue_w4a2_native_staging_prefetch_time_s += time.perf_counter() - start_time

    def _evict_block_rescue_w4a2_native_staging_cache_entry(
        self,
        cache_key,
        *,
        count_as_evict: bool = True,
    ) -> bool:
        record = self._block_rescue_w4a2_native_staging_cache.pop(cache_key, None)
        if record is None:
            return False
        self._block_rescue_w4a2_native_staging_cache_live_bytes = max(
            int(self._block_rescue_w4a2_native_staging_cache_live_bytes) - int(getattr(record, "nbytes", 0)),
            0,
        )
        if count_as_evict:
            self._block_rescue_w4a2_native_staging_cache_evict += 1
            if self._block_rescue_w4a2_native_staging_cache_mode() == "window":
                self._block_rescue_w4a2_native_staging_window_evicted_entries += 1
        refs = list(getattr(record, "metadata_refs", None) or [])
        live_refs = []
        for ref in refs:
            metadata = ref()
            if metadata is None:
                continue
            self._detach_block_rescue_w4a2_native_staging_from_metadata(
                metadata,
                cache_key=cache_key,
                staging=getattr(record, "staging", None),
            )
            live_refs.append(ref)
        record.metadata_refs = live_refs
        self._block_rescue_w4a2_native_staging_scope_keys.discard(cache_key)
        self._block_rescue_w4a2_native_staging_window_active_keys.discard(cache_key)
        return True

    def _clear_block_rescue_w4a2_native_staging_cache(self) -> None:
        for cache_key in list(self._block_rescue_w4a2_native_staging_cache.keys()):
            self._evict_block_rescue_w4a2_native_staging_cache_entry(cache_key, count_as_evict=False)
        self._block_rescue_w4a2_native_staging_cache.clear()
        self._block_rescue_w4a2_native_staging_recent_layers.clear()
        self._block_rescue_w4a2_native_staging_window_active_keys.clear()
        self._block_rescue_w4a2_native_staging_scope_keys.clear()
        self._block_rescue_w4a2_native_staging_cache_live_bytes = 0
        self._block_rescue_w4a2_native_staging_scope_depth = 0

    def _maybe_pin_block_rescue_w4a2_native_staging_cache_key(self, cache_key) -> None:
        if cache_key is None or int(getattr(self, "_block_rescue_w4a2_native_staging_scope_depth", 0)) <= 0:
            return
        if cache_key in self._block_rescue_w4a2_native_staging_scope_keys:
            return
        record = self._block_rescue_w4a2_native_staging_cache.get(cache_key)
        if record is None:
            return
        record.pinned_count = int(getattr(record, "pinned_count", 0)) + 1
        self._block_rescue_w4a2_native_staging_scope_keys.add(cache_key)

    def _begin_block_rescue_w4a2_native_staging_scope(self) -> None:
        self._block_rescue_w4a2_native_staging_scope_depth = int(
            getattr(self, "_block_rescue_w4a2_native_staging_scope_depth", 0)
        ) + 1

    def _release_block_rescue_w4a2_native_staging_scope_keys(self) -> None:
        for cache_key in list(self._block_rescue_w4a2_native_staging_scope_keys):
            record = self._block_rescue_w4a2_native_staging_cache.get(cache_key)
            if record is not None and int(getattr(record, "pinned_count", 0)) > 0:
                record.pinned_count = max(int(record.pinned_count) - 1, 0)
        self._block_rescue_w4a2_native_staging_scope_keys.clear()

    def _end_block_rescue_w4a2_native_staging_scope(self, current_layer_idx: Optional[int] = None) -> None:
        depth = int(getattr(self, "_block_rescue_w4a2_native_staging_scope_depth", 0))
        if depth <= 0:
            return
        self._block_rescue_w4a2_native_staging_scope_depth = depth - 1
        if self._block_rescue_w4a2_native_staging_scope_depth > 0:
            return
        self._release_block_rescue_w4a2_native_staging_scope_keys()
        self._enforce_block_rescue_w4a2_native_staging_cache_policy(current_layer_idx=current_layer_idx)

    def _put_block_rescue_w4a2_native_staging_cache(
        self,
        cache_key,
        metadata,
        staging,
        layer_idx: int,
        *,
        batch_idx: int = -1,
        ready_event=None,
        stream=None,
        in_flight: bool = False,
        failed: bool = False,
        prefetched: bool = False,
    ) -> None:
        if cache_key is None or staging is None:
            self._attach_block_rescue_w4a2_native_staging_to_metadata(metadata, cache_key, staging)
            return
        if cache_key in self._block_rescue_w4a2_native_staging_cache:
            self._evict_block_rescue_w4a2_native_staging_cache_entry(cache_key, count_as_evict=False)
        nbytes = int(block_rescue_w4a2_native_staging_nbytes(staging))
        record = BlockW4A2NativeStagingCacheRecord(
            cache_key=cache_key,
            staging=staging,
            nbytes=nbytes,
            layer_idx=int(layer_idx),
            batch_idx=int(batch_idx),
            ready_event=ready_event,
            stream=stream,
            in_flight=bool(in_flight),
            failed=bool(failed),
            prefetched=bool(prefetched),
            last_used_counter=self._next_block_rescue_w4a2_native_staging_use_counter(),
            metadata_refs=[],
        )
        self._block_rescue_w4a2_native_staging_cache[cache_key] = record
        self._block_rescue_w4a2_native_staging_cache.move_to_end(cache_key)
        self._block_rescue_w4a2_native_staging_cache_live_bytes += nbytes
        self._register_block_rescue_w4a2_native_staging_metadata_ref(record, metadata)
        self._attach_block_rescue_w4a2_native_staging_to_metadata(metadata, cache_key, staging)
        self._touch_block_rescue_w4a2_native_staging_layer(layer_idx)
        self._maybe_pin_block_rescue_w4a2_native_staging_cache_key(cache_key)

    def _enforce_block_rescue_w4a2_native_staging_cache_policy(
        self,
        current_layer_idx: Optional[int] = None,
    ) -> None:
        if int(getattr(self, "_block_rescue_w4a2_native_staging_scope_depth", 0)) > 0:
            return
        mode = self._block_rescue_w4a2_native_staging_cache_mode()
        if current_layer_idx is not None:
            self._touch_block_rescue_w4a2_native_staging_layer(current_layer_idx)
        if mode == "full":
            return
        if mode == "ephemeral":
            for cache_key, record in list(self._block_rescue_w4a2_native_staging_cache.items()):
                if int(getattr(record, "pinned_count", 0)) > 0:
                    continue
                self._evict_block_rescue_w4a2_native_staging_cache_entry(cache_key)
            return
        if mode == "window":
            allowed_keys = set(getattr(self, "_block_rescue_w4a2_native_staging_window_active_keys", set()))
            for cache_key, record in list(self._block_rescue_w4a2_native_staging_cache.items()):
                if int(getattr(record, "pinned_count", 0)) > 0:
                    continue
                if cache_key in allowed_keys:
                    continue
                self._evict_block_rescue_w4a2_native_staging_cache_entry(cache_key)
            return

    def _maybe_prefetch_block_rescue_w4a2_native_staging(self, metadata) -> None:
        if metadata is None or not self._block_rescue_w4a2_native_staging_prefetch_enabled():
            return
        if self._block_rescue_w4a2_native_staging_cache_mode() == "window":
            return
        self._block_rescue_w4a2_native_staging_prefetch_attempts += 1
        cache_key = self._block_rescue_w4a2_metadata_signature_from_metadata(metadata)
        if cache_key is not None and cache_key in self._block_rescue_w4a2_native_staging_cache:
            self._block_rescue_w4a2_native_staging_prefetch_hits += 1
            return
        self._block_rescue_w4a2_native_staging_prefetch_misses += 1
        start_time = time.perf_counter()
        try:
            self._get_or_build_block_rescue_w4a2_native_staging(metadata)
        finally:
            self._block_rescue_w4a2_native_staging_prefetch_time_s += time.perf_counter() - start_time

    def _put_block_rescue_w4a2_metadata_cache(self, cache_key, metadata):
        if not self._block_rescue_w4a2_metadata_cache_enabled():
            return
        if cache_key is None or metadata is None:
            return
        setattr(metadata, "cache_signature", cache_key)
        self._block_rescue_w4a2_metadata_cache[cache_key] = metadata
        self._block_rescue_w4a2_metadata_cache.move_to_end(cache_key)
        max_entries = max(int(self._block_rescue_w4a2_metadata_cache_max_entries), 1)
        while len(self._block_rescue_w4a2_metadata_cache) > max_entries:
            evicted_key, _ = self._block_rescue_w4a2_metadata_cache.popitem(last=False)
            self._evict_block_rescue_w4a2_native_staging_cache_entry(evicted_key)

    def _prebuild_block_rescue_w4a2_metadata_for_compressed_past(self, compressed_past, device):
        if not self._block_rescue_w4a2_metadata_prebuild_enabled():
            return
        if compressed_past is None:
            return
        if str(getattr(compressed_past, "codec_name", "")) != BLOCK_RESCUE_W4A2_CODEC_NAME:
            return
        for batch_idx in range(len(getattr(compressed_past, "chunks_by_batch", []))):
            self._get_or_build_block_rescue_w4a2_batch_metadata(
                compressed_past=compressed_past,
                batch_idx=batch_idx,
                device=device,
            )

    @staticmethod
    def _is_opt_no_rope_attention_module(attn_module) -> bool:
        module_name = str(getattr(attn_module.__class__, "__module__", ""))
        return "transformers.models.opt" in module_name or module_name.endswith("modeling_opt")

    @staticmethod
    def _is_llama_rope_attention_module(attn_module) -> bool:
        module_name = str(getattr(attn_module.__class__, "__module__", ""))
        return "transformers.models.llama" in module_name or module_name.endswith("modeling_llama")

    def _requires_rope_block_w4a2_path(self, attn_module, positional_policy: Optional[str] = None) -> bool:
        resolved_policy = self._resolve_positional_policy(attn_module, positional_policy)
        return resolved_policy == "rope" or self._is_llama_rope_attention_module(attn_module)

    def _get_or_build_block_rescue_w4a2_batch_metadata(
        self,
        compressed_past,
        batch_idx: int,
        device,
    ):
        if compressed_past is None:
            return None
        if str(getattr(compressed_past, "codec_name", "")) != BLOCK_RESCUE_W4A2_CODEC_NAME:
            return None
        if batch_idx < 0 or batch_idx >= len(compressed_past.chunks_by_batch):
            return None

        outlier_k = getattr(compressed_past, "outlier_k", None)
        if outlier_k is None:
            raise RuntimeError(
                "[BlockW4A2] compressed_past.outlier_k is required for the block-rescue fused backend."
            )

        batch_chunks = compressed_past.chunks_by_batch[batch_idx]
        if not batch_chunks:
            return None

        self._update_block_rescue_w4a2_metadata_cache_capacity(len(compressed_past.chunks_by_batch))

        cache = getattr(compressed_past, "_block_rescue_w4a2_batch_cache", None)
        if cache is None:
            cache = {}
            setattr(compressed_past, "_block_rescue_w4a2_batch_cache", cache)

        duration_start = self._duration_start()
        try:
            cache_key = (int(batch_idx), str(device))
            runtime_cache_key = build_block_rescue_w4a2_batch_cache_signature(
                compressed_past=compressed_past,
                batch_idx=batch_idx,
                device=device,
                cache_epoch=self._block_rescue_w4a2_metadata_cache_epoch,
                rescue_k=BLOCK_RESCUE_W4A2_RESCUE_K,
            )

            lookup_start = self._duration_start()
            try:
                cached = cache.get(cache_key)
                if cached is not None:
                    if runtime_cache_key is not None and getattr(cached, "cache_signature", None) is None:
                        setattr(cached, "cache_signature", runtime_cache_key)
                    self._block_rescue_w4a2_metadata_cache_hit += 1
                    self._block_rescue_w4a2_metadata_reuse_calls += 1
                    return cached

                if self._block_rescue_w4a2_metadata_cache_enabled():
                    if runtime_cache_key is not None:
                        cached = self._block_rescue_w4a2_metadata_cache.get(runtime_cache_key)
                        if cached is not None:
                            self._block_rescue_w4a2_metadata_cache.move_to_end(runtime_cache_key)
                            setattr(cached, "cache_signature", runtime_cache_key)
                            cache[cache_key] = cached
                            self._block_rescue_w4a2_metadata_cache_hit += 1
                            self._block_rescue_w4a2_metadata_reuse_calls += 1
                            return cached
            finally:
                self._accumulate_duration("_block_rescue_w4a2_metadata_lookup_time_s", lookup_start)

            self._block_rescue_w4a2_metadata_cache_miss += 1
            num_chunks, payload_bytes = self._block_rescue_w4a2_metadata_stats_from_chunks(batch_chunks)
            build_start = self._duration_start()
            try:
                metadata = build_block_rescue_w4a2_batch_metadata(
                    batch_chunks=batch_chunks,
                    hidden_dim=int(compressed_past.hidden_dim),
                    chunk_tokens=int(compressed_past.block_size),
                    outlier_k=int(outlier_k),
                    device=device,
                    rescue_k=BLOCK_RESCUE_W4A2_RESCUE_K,
                )
            finally:
                self._accumulate_duration("_block_rescue_w4a2_metadata_build_time_s", build_start)
            self._block_rescue_w4a2_metadata_build_calls += 1
            self._block_rescue_w4a2_metadata_num_chunks_total += int(num_chunks)
            self._block_rescue_w4a2_metadata_payload_bytes_total += int(payload_bytes)
            if metadata is not None:
                if hasattr(metadata, "payloads"):
                    raise RuntimeError("[BlockW4A2] descriptor metadata must not carry a payloads tensor.")
                if self._block_rescue_w4a2_arena_path_enabled() and int(getattr(metadata, "metadata_payload_copy_live_bytes", 0)) != 0:
                    raise RuntimeError(
                        "[BlockW4A2] CUDA arena path must not retain duplicate metadata payload copies; "
                        f"got metadata_payload_copy_live_bytes={int(getattr(metadata, 'metadata_payload_copy_live_bytes', 0))}."
                    )
                setattr(metadata, "cache_signature", runtime_cache_key)
                cache[cache_key] = metadata
                self._put_block_rescue_w4a2_metadata_cache(runtime_cache_key, metadata)
            return metadata
        finally:
            self._accumulate_duration("_block_rescue_w4a2_metadata_time_s", duration_start)

    def _get_or_build_block_rescue_w4a2_native_staging(self, metadata):
        if metadata is None:
            return None

        cache_key = self._block_rescue_w4a2_metadata_signature_from_metadata(metadata)
        layer_idx = int(getattr(cache_key, "layer_idx", -1)) if cache_key is not None else -1
        batch_idx = int(getattr(cache_key, "batch_idx", -1)) if cache_key is not None else -1

        lookup_start = time.perf_counter()
        native_staging = None
        if cache_key is not None:
            record = self._block_rescue_w4a2_native_staging_cache.get(cache_key)
            if record is not None and bool(getattr(record, "failed", False)):
                self._evict_block_rescue_w4a2_native_staging_cache_entry(cache_key, count_as_evict=False)
                record = None
            if record is not None:
                self._block_rescue_w4a2_native_staging_cache.move_to_end(cache_key)
                if bool(getattr(record, "prefetched", False)):
                    if bool(getattr(record, "in_flight", False)) and getattr(record, "ready_event", None) is not None:
                        metadata_device = getattr(getattr(metadata, "payload_view", None), "arena", None).device if getattr(getattr(metadata, "payload_view", None), "arena", None) is not None else None
                        current_stream = self._current_cuda_stream(device=metadata_device)
                        wait_pair = self._timing_pair()
                        self._record_start(wait_pair, current_stream)
                        current_stream.wait_event(record.ready_event)
                        self._record_end(
                            wait_pair,
                            current_stream,
                            self._block_rescue_w4a2_native_staging_prefetch_wait_event_pairs,
                        )
                        self._record_block_rescue_w4a2_native_staging_stream_use(record.staging, current_stream)
                        self._block_rescue_w4a2_native_staging_prefetch_hit_inflight += 1
                        self._block_rescue_w4a2_native_staging_prefetch_wait_count += 1
                        self._block_rescue_w4a2_native_staging_prefetch_completed += 1
                        record.in_flight = False
                        record.ready_event = None
                        record.stream = None
                    else:
                        self._block_rescue_w4a2_native_staging_prefetch_hit_ready += 1
                self._register_block_rescue_w4a2_native_staging_metadata_ref(record, metadata)
                native_staging = record.staging
                record.last_used_counter = self._next_block_rescue_w4a2_native_staging_use_counter()
                self._attach_block_rescue_w4a2_native_staging_to_metadata(metadata, cache_key, native_staging)
                self._touch_block_rescue_w4a2_native_staging_layer(layer_idx)
                self._maybe_pin_block_rescue_w4a2_native_staging_cache_key(cache_key)
                self._block_rescue_w4a2_native_staging_cache_hit += 1
        if native_staging is None:
            native_staging = metadata.native_staging
        self._block_rescue_w4a2_native_staging_lookup_time_s += time.perf_counter() - lookup_start
        if native_staging is not None:
            self._block_rescue_w4a2_native_staging_reuse_calls += 1
            return native_staging

        if cache_key is not None:
            self._block_rescue_w4a2_native_staging_cache_miss += 1

        timing_pair = self._timing_pair()
        stream = self._current_cuda_stream() if timing_pair is not None else None
        self._record_start(timing_pair, stream)
        native_staging = ensure_block_rescue_w4a2_native_staging(metadata)
        self._record_end(timing_pair, stream, self._block_rescue_w4a2_native_staging_event_pairs)
        self._block_rescue_w4a2_native_staging_build_calls += 1
        if native_staging is not None:
            self._block_rescue_w4a2_native_staging_bytes_total += block_rescue_w4a2_native_staging_nbytes(native_staging)
            self._put_block_rescue_w4a2_native_staging_cache(
                cache_key,
                metadata,
                native_staging,
                layer_idx,
                batch_idx=batch_idx,
            )
        self._enforce_block_rescue_w4a2_native_staging_cache_policy(current_layer_idx=layer_idx)
        return native_staging

    # Preferred BlockW4A2 helper names for new call sites; keep old internals as aliases for now.
    def _get_or_build_block_w4a2_batch_metadata(self, *args, **kwargs):
        return self._get_or_build_block_rescue_w4a2_batch_metadata(*args, **kwargs)

    def _get_or_build_block_w4a2_native_staging(self, *args, **kwargs):
        return self._get_or_build_block_rescue_w4a2_native_staging(*args, **kwargs)

    def _get_block_rescue_w4a2_projection_descriptor(
        self,
        attn_module,
        proj_name: str,
        device,
    ):
        proj_name = str(proj_name)
        if proj_name not in ("k_proj", "v_proj"):
            raise RuntimeError(f"[BlockW4A2] unsupported projection name: {proj_name!r}")

        layer_idx = int(attn_module.layer_idx)
        cache_key = (
            "block_w4a2_projection",
            proj_name,
            layer_idx,
            str(device),
            int(attn_module.num_key_value_heads),
            int(attn_module.head_dim),
        )
        cached = self._m4_wk_int4_cache.get(cache_key)
        if cached is not None:
            return cached

        descriptor_start = self._duration_start()
        try:
            desc = self._get_deepspeed_asym_int4_projection_descriptor_from_deconcat(
                attn_module=attn_module,
                proj_name=proj_name,
                device=device,
            )
        finally:
            self._accumulate_duration("_block_rescue_w4a2_descriptor_time_s", descriptor_start)

        if desc is None:
            return None

        q_packed, q_scale, q_min, q_group_size = tuple(desc[:4])
        out_dim = int(attn_module.num_key_value_heads * attn_module.head_dim)
        hidden_dim = int(self.config.hidden_dim)
        if hidden_dim % int(q_group_size) != 0:
            raise RuntimeError(
                "[BlockW4A2] invalid DeepSpeed INT4 descriptor group size: "
                f"hidden_dim={hidden_dim}, q_group_size={q_group_size}."
            )

        num_groups = hidden_dim // int(q_group_size)
        q_groups = q_packed.contiguous().view(out_dim, num_groups, int(q_group_size) // 2)
        qsum = (
            torch.bitwise_right_shift(q_groups, 4).to(torch.int32).sum(dim=-1, dtype=torch.int32)
            + torch.bitwise_and(q_groups, 0x0F).to(torch.int32).sum(dim=-1, dtype=torch.int32)
        ).contiguous()

        out_desc = (
            q_packed.contiguous(),
            q_scale.contiguous(),
            q_min.contiguous(),
            int(q_group_size),
            qsum,
        )
        self._m4_wk_int4_cache[cache_key] = out_desc
        return out_desc

    def _get_block_rescue_w4a2_reordered_projection_descriptor(
        self,
        attn_module,
        proj_name: str,
        device,
    ):
        proj_name = str(proj_name)
        if proj_name not in ("k_proj", "v_proj"):
            raise RuntimeError(f"[BlockW4A2] unsupported reordered projection name: {proj_name!r}")

        layer_idx = int(attn_module.layer_idx)
        cache_key = (
            "block_w4a2_projection_reordered",
            proj_name,
            layer_idx,
            str(device),
            int(attn_module.num_key_value_heads),
            int(attn_module.head_dim),
        )
        cached = self._m4_wk_int4_cache.get(cache_key)
        if cached is not None:
            return cached

        base_desc = self._get_block_rescue_w4a2_projection_descriptor(
            attn_module=attn_module,
            proj_name=proj_name,
            device=device,
        )
        if base_desc is None:
            return None

        q_packed, q_scale, q_min, q_group_size, qsum = tuple(base_desc[:5])
        reordered = build_reordered_ds_int4_descriptor(
            q_packed=q_packed,
            q_scale=q_scale,
            q_min=q_min,
            qsum=qsum,
            num_key_value_heads=int(attn_module.num_key_value_heads),
            head_dim=int(attn_module.head_dim),
            group_size=int(q_group_size),
        )
        if reordered is None:
            return None
        self._m4_wk_int4_cache[cache_key] = reordered
        return reordered

    @staticmethod
    def _add_opt_no_rope_k_bias_to_scores(attn_module, q: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        k_proj = getattr(attn_module, "k_proj", None)
        k_bias = getattr(k_proj, "bias", None)
        if k_bias is None:
            return scores

        device = q.device
        num_heads = int(attn_module.num_heads)
        num_kv_heads = int(attn_module.num_key_value_heads)
        head_dim = int(attn_module.head_dim)
        num_kv_groups = int(attn_module.num_key_value_groups)
        head_to_kv = (
            torch.arange(num_heads, device=device, dtype=torch.long)
            // max(1, num_kv_groups)
        )
        k_bias = k_bias.to(device=device, dtype=q.dtype)
        k_bias = k_bias.view(num_kv_heads, head_dim).index_select(0, head_to_kv)
        bias_term = (q * k_bias).sum(dim=-1).to(scores.dtype)
        return scores + bias_term.unsqueeze(-1)

    @staticmethod
    def _add_opt_no_rope_k_bias_to_scores_batch(attn_module, q_batch: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        k_proj = getattr(attn_module, "k_proj", None)
        k_bias = getattr(k_proj, "bias", None)
        if k_bias is None:
            return scores

        device = q_batch.device
        num_heads = int(attn_module.num_heads)
        num_kv_heads = int(attn_module.num_key_value_heads)
        head_dim = int(attn_module.head_dim)
        num_kv_groups = int(attn_module.num_key_value_groups)
        head_to_kv = (
            torch.arange(num_heads, device=device, dtype=torch.long)
            // max(1, num_kv_groups)
        )
        k_bias = k_bias.to(device=device, dtype=q_batch.dtype)
        k_bias = k_bias.view(num_kv_heads, head_dim).index_select(0, head_to_kv)
        bias_term = (q_batch * k_bias.unsqueeze(0)).sum(dim=-1).to(scores.dtype)
        return scores + bias_term.unsqueeze(-1)

    def _try_build_block_rescue_w4a2_opt_batch_score_inputs(
        self,
        metadata_by_batch,
        *,
        allow_temp_arena: bool = True,
        allow_multi_arena: bool = False,
        multi_arena_available: bool = False,
    ):
        if not metadata_by_batch:
            return None, "no_metadata"
        if not self._block_rescue_w4a2_arena_path_enabled():
            return None, "arena_path_disabled"

        reference = metadata_by_batch[0]
        compact_ref = getattr(reference, "compact_native_tile_metadata", None)
        if compact_ref is None:
            return None, "missing_compact_native_tile_metadata"

        encoded_len = int(reference.encoded_len)
        chunk_tokens = int(reference.chunk_tokens)
        hidden_dim = int(reference.hidden_dim)
        outlier_k = int(reference.outlier_k)
        compact_by_batch = []
        payload_arenas = []
        shared_payload_arena = None

        for batch_idx, metadata in enumerate(metadata_by_batch):
            compact = getattr(metadata, "compact_native_tile_metadata", None)
            if compact is None:
                return None, f"missing_compact_native_tile_metadata_batch_{batch_idx}"
            if int(getattr(metadata, "encoded_len", -1)) != encoded_len:
                return None, f"encoded_len_batch_{batch_idx}"
            if int(getattr(metadata, "chunk_tokens", -1)) != chunk_tokens:
                return None, f"chunk_tokens_batch_{batch_idx}"
            if int(getattr(metadata, "hidden_dim", -1)) != hidden_dim:
                return None, f"hidden_dim_batch_{batch_idx}"
            if int(getattr(metadata, "outlier_k", -1)) != outlier_k:
                return None, f"outlier_k_batch_{batch_idx}"

            arena = getattr(compact, "payload_arena", None)
            if not isinstance(arena, torch.Tensor) or arena.dtype != torch.uint8:
                return None, f"payload_arena_batch_{batch_idx}"
            if arena.dim() != 1 or not arena.is_contiguous():
                return None, f"payload_arena_layout_batch_{batch_idx}"
            if shared_payload_arena is None:
                shared_payload_arena = arena
            elif arena.device != shared_payload_arena.device:
                return None, f"payload_arena_device_batch_{batch_idx}"

            payload_view = getattr(metadata, "payload_view", None)
            payload_view_arena = getattr(payload_view, "arena", None)
            if not isinstance(payload_view_arena, torch.Tensor):
                return None, f"payload_view_batch_{batch_idx}"
            if (
                payload_view_arena.device != arena.device
                or payload_view_arena.dtype != arena.dtype
                or int(payload_view_arena.numel()) != int(arena.numel())
                or payload_view_arena.data_ptr() != arena.data_ptr()
            ):
                return None, f"payload_view_arena_mismatch_batch_{batch_idx}"

            compact_by_batch.append(compact)
            payload_arenas.append(arena)

        descriptor_fields = (
            "payload_offsets",
            "payload_lengths",
            "token_chunk_indices",
            "token_local_indices",
            "rescue_indices_offsets",
            "rescue_values_offsets",
            "int4_scale_offsets",
            "int4_min_offsets",
            "int4_payload_offsets",
            "int2_scale_offsets",
            "int2_min_offsets",
            "int2_payload_offsets",
            "int4_block_ordinals",
            "int2_block_ordinals",
        )
        stacked_tensors = {}
        for field_name in descriptor_fields:
            reference_tensor = getattr(compact_ref, field_name, None)
            if not isinstance(reference_tensor, torch.Tensor):
                return None, f"{field_name}_missing"
            if not reference_tensor.is_contiguous():
                return None, f"{field_name}_noncontiguous"

            reference_shape = tuple(reference_tensor.shape)
            reference_dtype = reference_tensor.dtype
            reference_device = reference_tensor.device
            tensors = [reference_tensor]
            for batch_idx, compact in enumerate(compact_by_batch[1:], start=1):
                tensor = getattr(compact, field_name, None)
                if not isinstance(tensor, torch.Tensor):
                    return None, f"{field_name}_missing_batch_{batch_idx}"
                if not tensor.is_contiguous():
                    return None, f"{field_name}_noncontiguous_batch_{batch_idx}"
                if (
                    tensor.dtype != reference_dtype
                    or tensor.device != reference_device
                    or tuple(tensor.shape) != reference_shape
                ):
                    return None, f"{field_name}_shape_batch_{batch_idx}"
                tensors.append(tensor)
            stacked_tensors[field_name] = torch.stack(tensors, dim=0).contiguous()

        payload_arena = shared_payload_arena
        payload_arena_ptrs = None
        payload_arena_temp_bytes = 0
        payload_arena_multi_arena = False
        payload_arena_zero_copy = True
        all_share_payload_arena = all(
            int(arena.numel()) == int(shared_payload_arena.numel())
            and arena.data_ptr() == shared_payload_arena.data_ptr()
            for arena in payload_arenas[1:]
        )
        if not all_share_payload_arena:
            if bool(allow_multi_arena):
                if bool(multi_arena_available):
                    payload_arena_ptrs = torch.tensor(
                        [int(arena.data_ptr()) for arena in payload_arenas],
                        device=shared_payload_arena.device,
                        dtype=torch.long,
                    )
                    payload_arena_multi_arena = True
                    payload_arena_zero_copy = True
                elif not bool(allow_temp_arena):
                    return None, "payload_arena_not_shared_multi_arena_unavailable_temp_arena_disabled"
            elif not bool(allow_temp_arena):
                return None, "payload_arena_not_shared_multi_arena_disabled_temp_arena_disabled"

            if not payload_arena_multi_arena:
                alignment = 32
                arena_bases = []
                total_payload_bytes = 0
                for arena in payload_arenas:
                    total_payload_bytes = ((int(total_payload_bytes) + alignment - 1) // alignment) * alignment
                    arena_bases.append(int(total_payload_bytes))
                    total_payload_bytes += int(arena.numel())
                if total_payload_bytes >= (1 << 31):
                    return None, "payload_arena_too_large_for_int32_offsets"

                payload_arena = torch.empty((total_payload_bytes,), device=shared_payload_arena.device, dtype=torch.uint8)
                for base_offset, arena in zip(arena_bases, payload_arenas):
                    payload_arena[base_offset : base_offset + int(arena.numel())].copy_(arena, non_blocking=True)

                rebase_fields = (
                    "payload_offsets",
                )
                for field_name in rebase_fields:
                    tensor = stacked_tensors[field_name]
                    base_tensor = torch.tensor(arena_bases, device=tensor.device, dtype=tensor.dtype).view(
                        len(arena_bases), *([1] * (tensor.dim() - 1))
                    )
                    stacked_tensors[field_name] = (tensor + base_tensor).contiguous()
                payload_arena_temp_bytes = int(total_payload_bytes)
                payload_arena_zero_copy = False

        return SimpleNamespace(
            payload_arena=payload_arena.contiguous(),
            payload_arena_ptrs=payload_arena_ptrs,
            payload_arenas=tuple(payload_arenas),
            payload_arena_temp_bytes=int(payload_arena_temp_bytes),
            payload_arena_zero_copy=bool(payload_arena_zero_copy),
            payload_arena_multi_arena=bool(payload_arena_multi_arena),
            batch_size=int(len(metadata_by_batch)),
            encoded_len=encoded_len,
            chunk_tokens=chunk_tokens,
            hidden_dim=hidden_dim,
            outlier_k=outlier_k,
            **stacked_tensors,
        ), None

    def _compare_block_rescue_w4a2_opt_batch_score_tensor(
        self,
        *,
        scores_new: torch.Tensor,
        scores_ref: torch.Tensor,
        layer_idx: int,
        past_len: int,
        codec_name: str,
    ) -> None:
        metrics = self._block_rescue_w4a2_tensor_diff_metrics(scores_new, scores_ref)
        atol = self._block_rescue_w4a2_compare_atol()
        rtol = self._block_rescue_w4a2_opt_batch_score_compare_rtol()
        matches = (
            metrics["actual_nonfinite"] == 0
            and metrics["reference_nonfinite"] == 0
            and torch.allclose(scores_new.float(), scores_ref.float(), atol=atol, rtol=rtol)
        )
        compare_metrics = {
            "layer_idx": int(layer_idx),
            "past_len": int(past_len),
            "codec_name": str(codec_name),
            "shape": tuple(int(v) for v in scores_new.shape),
            "matched": int(matches),
            "atol": float(atol),
            "rtol": float(rtol),
            **metrics,
        }
        hs_profiler.set_value("block_w4a2_opt_batch_score_last_compare", compare_metrics)

        if self._block_rescue_w4a2_verbose_enabled() or self._block_rescue_w4a2_opt_batch_score_compare_enabled():
            print(
                "[BlockW4A2OptBatchScoreCompare] "
                f"layer={layer_idx}, past_len={past_len}, codec={codec_name}, "
                f"shape={tuple(scores_new.shape)}, matched={int(matches)}, "
                f"max_abs_error={metrics['max_abs']:.6e}, mean_abs_error={metrics['mean_abs']:.6e}, "
                f"max_rel_error={metrics['max_rel']:.6e}, relative_error={metrics['relative_error']:.6e}, "
                f"atol={atol:.6e}, rtol={rtol:.6e}",
                flush=True,
            )

        if self._block_rescue_w4a2_strict_enabled() and not matches:
            raise RuntimeError(
                "[BlockW4A2OptBatchScoreCompare] score mismatch exceeds tolerance "
                f"max_abs_error={metrics['max_abs']:.6e}, max_rel_error={metrics['max_rel']:.6e}, "
                f"atol={atol:.6e}, rtol={rtol:.6e}"
            )

    def _compare_block_rescue_w4a2_score_head_tile_tensor(
        self,
        *,
        scores_new: torch.Tensor,
        scores_ref: torch.Tensor,
        layer_idx: int,
        past_len: int,
        codec_name: str,
        heads_per_cta: int,
    ) -> None:
        atol = self._block_rescue_w4a2_compare_atol()
        rtol = self._block_rescue_w4a2_score_head_tile_compare_rtol()
        metrics = self._block_rescue_w4a2_tensor_diff_metrics(scores_new, scores_ref)
        matches = (
            metrics["actual_nonfinite"] == 0
            and metrics["reference_nonfinite"] == 0
            and torch.allclose(scores_new.float(), scores_ref.float(), atol=atol, rtol=rtol)
        )

        self._block_rescue_w4a2_score_head_tile_compare_calls += 1
        if not matches:
            self._block_rescue_w4a2_score_head_tile_compare_failures += 1

        if self._block_rescue_w4a2_verbose_enabled() or self._block_rescue_w4a2_score_head_tile_compare_enabled():
            print(
                "[BlockW4A2ScoreHeadTileCompare] "
                f"layer={layer_idx}, past_len={past_len}, codec={codec_name}, heads_per_cta={heads_per_cta}, "
                f"shape={tuple(scores_new.shape)}, matched={int(matches)}, "
                f"max_abs_error={metrics['max_abs']:.6e}, mean_abs_error={metrics['mean_abs']:.6e}, "
                f"max_rel_error={metrics['max_rel']:.6e}, relative_error={metrics['relative_error']:.6e}, "
                f"atol={atol:.6e}, rtol={rtol:.6e}",
                flush=True,
            )

        if self._block_rescue_w4a2_strict_enabled() and not matches:
            raise RuntimeError(
                "[BlockW4A2ScoreHeadTileCompare] score mismatch exceeds tolerance "
                f"max_abs_error={metrics['max_abs']:.6e}, max_rel_error={metrics['max_rel']:.6e}, "
                f"atol={atol:.6e}, rtol={rtol:.6e}"
            )

    def _compare_block_rescue_w4a2_rope_coeff_tensor(
        self,
        *,
        scores_new: torch.Tensor,
        scores_ref: torch.Tensor,
        layer_idx: int,
        batch_idx: int,
        encoded_len: int,
        num_heads: int,
        num_key_value_heads: int,
        head_dim: int,
    ) -> None:
        atol = self._block_rescue_w4a2_compare_atol()
        rtol = self._block_rescue_w4a2_rope_coeff_compare_rtol()
        metrics = self._block_rescue_w4a2_tensor_diff_metrics(scores_new, scores_ref)
        matches = (
            metrics["actual_nonfinite"] == 0
            and metrics["reference_nonfinite"] == 0
            and torch.allclose(scores_new.float(), scores_ref.float(), atol=atol, rtol=rtol)
        )

        self._block_w4a2_rope_score_rope_coeff_compare_calls += 1
        if not matches:
            self._block_w4a2_rope_score_rope_coeff_compare_failures += 1

        compare_metrics = {
            "layer_idx": int(layer_idx),
            "batch_idx": int(batch_idx),
            "encoded_len": int(encoded_len),
            "num_heads": int(num_heads),
            "num_key_value_heads": int(num_key_value_heads),
            "head_dim": int(head_dim),
            "shape": tuple(int(v) for v in scores_new.shape),
            "matched": int(matches),
            "atol": float(atol),
            "rtol": float(rtol),
            **metrics,
        }
        hs_profiler.set_value("block_w4a2_rope_last_coeff_compare", compare_metrics)

        if self._block_rescue_w4a2_verbose_enabled() or self._block_rescue_w4a2_rope_coeff_compare_enabled():
            print(
                "[BlockW4A2RoPECoeffCompare] "
                f"layer={layer_idx}, batch={batch_idx}, encoded_len={encoded_len}, "
                f"num_heads={num_heads}, num_key_value_heads={num_key_value_heads}, head_dim={head_dim}, "
                f"shape={tuple(scores_new.shape)}, matched={int(matches)}, "
                f"max_abs_error={metrics['max_abs']:.6e}, mean_abs_error={metrics['mean_abs']:.6e}, "
                f"max_rel_error={metrics['max_rel']:.6e}, relative_error={metrics['relative_error']:.6e}, "
                f"atol={atol:.6e}, rtol={rtol:.6e}",
                flush=True,
            )

        if self._block_rescue_w4a2_strict_enabled() and not matches:
            raise RuntimeError(
                "[BlockW4A2RoPECoeffCompare] score mismatch exceeds tolerance "
                f"max_abs_error={metrics['max_abs']:.6e}, max_rel_error={metrics['max_rel']:.6e}, "
                f"atol={atol:.6e}, rtol={rtol:.6e}"
            )


    def _compare_block_rescue_w4a2_rope_coeff_head_tile_tensor(
        self,
        *,
        scores_new: torch.Tensor,
        scores_ref: torch.Tensor,
        layer_idx: int,
        batch_idx: int,
        encoded_len: int,
        num_heads: int,
        num_key_value_heads: int,
        head_dim: int,
    ) -> None:
        atol = self._block_rescue_w4a2_compare_atol()
        rtol = self._block_rescue_w4a2_rope_coeff_compare_rtol()
        metrics = self._block_rescue_w4a2_tensor_diff_metrics(scores_new, scores_ref)
        matches = (
            metrics["actual_nonfinite"] == 0
            and metrics["reference_nonfinite"] == 0
            and torch.allclose(scores_new.float(), scores_ref.float(), atol=atol, rtol=rtol)
        )

        self._block_w4a2_rope_score_rope_coeff_head_tile_compare_calls += 1
        if not matches:
            self._block_w4a2_rope_score_rope_coeff_head_tile_compare_failures += 1

        compare_metrics = {
            "layer_idx": int(layer_idx),
            "batch_idx": int(batch_idx),
            "encoded_len": int(encoded_len),
            "num_heads": int(num_heads),
            "num_key_value_heads": int(num_key_value_heads),
            "head_dim": int(head_dim),
            "shape": tuple(int(v) for v in scores_new.shape),
            "matched": int(matches),
            "atol": float(atol),
            "rtol": float(rtol),
            **metrics,
        }
        hs_profiler.set_value("block_w4a2_rope_last_coeff_head_tile_compare", compare_metrics)

        if (
            self._block_rescue_w4a2_verbose_enabled()
            or self._block_rescue_w4a2_rope_coeff_head_tile_compare_enabled()
        ):
            print(
                "[BlockW4A2RoPECoeffHeadTileCompare] "
                f"layer={layer_idx}, batch={batch_idx}, encoded_len={encoded_len}, "
                f"num_heads={num_heads}, num_key_value_heads={num_key_value_heads}, head_dim={head_dim}, "
                f"shape={tuple(scores_new.shape)}, matched={int(matches)}, "
                f"max_abs_error={metrics['max_abs']:.6e}, mean_abs_error={metrics['mean_abs']:.6e}, "
                f"max_rel_error={metrics['max_rel']:.6e}, relative_error={metrics['relative_error']:.6e}, "
                f"atol={atol:.6e}, rtol={rtol:.6e}",
                flush=True,
            )

        if self._block_rescue_w4a2_strict_enabled() and not matches:
            raise RuntimeError(
                "[BlockW4A2RoPECoeffHeadTileCompare] score mismatch exceeds tolerance "
                f"max_abs_error={metrics['max_abs']:.6e}, max_rel_error={metrics['max_rel']:.6e}, "
                f"atol={atol:.6e}, rtol={rtol:.6e}"
            )

    @staticmethod
    def _add_opt_v_bias_to_encoded_output(attn_module, alpha: torch.Tensor, encoded_out: torch.Tensor) -> torch.Tensor:
        v_proj = getattr(attn_module, "v_proj", None)
        v_bias = getattr(v_proj, "bias", None)
        if v_bias is None:
            return encoded_out

        num_heads = int(attn_module.num_heads)
        num_kv_heads = int(attn_module.num_key_value_heads)
        head_dim = int(attn_module.head_dim)
        num_kv_groups = int(attn_module.num_key_value_groups)
        head_to_kv = (
            torch.arange(num_heads, device=encoded_out.device, dtype=torch.long)
            // max(1, num_kv_groups)
        )
        v_bias = v_bias.to(device=encoded_out.device, dtype=encoded_out.dtype)
        v_bias = v_bias.view(num_kv_heads, head_dim).index_select(0, head_to_kv)
        alpha_sum = alpha.sum(dim=-1, keepdim=True).to(v_bias.dtype)
        return encoded_out + alpha_sum * v_bias

    def _compare_block_rescue_w4a2_score_tensor(
        self,
        *,
        scores_new: torch.Tensor,
        scores_ref: torch.Tensor,
        layer_idx: int,
        past_len: int,
        codec_name: str,
        backend_name: str,
    ) -> None:
        diff = (scores_new.float() - scores_ref.float())
        abs_diff = diff.abs()
        max_abs = float(abs_diff.max().item()) if abs_diff.numel() > 0 else 0.0
        mean_abs = float(abs_diff.mean().item()) if abs_diff.numel() > 0 else 0.0
        ref_norm = float(scores_ref.float().norm().item())
        rel_error = float(diff.norm().item() / max(ref_norm, 1e-12))

        new_flat = scores_new.float().reshape(-1)
        ref_flat = scores_ref.float().reshape(-1)
        new_norm = float(new_flat.norm().item())
        cosine_similarity = 1.0
        if new_flat.numel() > 0 and new_norm > 0.0 and ref_norm > 0.0:
            cosine_similarity = float((new_flat * ref_flat).sum().item() / (new_norm * ref_norm))

        self._block_rescue_w4a2_score_compare_count += 1
        self._block_rescue_w4a2_score_compare_max_abs = max(
            self._block_rescue_w4a2_score_compare_max_abs,
            max_abs,
        )
        self._block_rescue_w4a2_score_compare_mean_abs_total += mean_abs

        if self._block_rescue_w4a2_verbose_enabled() or self._block_rescue_w4a2_cold_score_compare_enabled():
            print(
                "[BlockW4A2ScoreCompare] "
                f"backend={backend_name}, layer={layer_idx}, past_len={past_len}, codec={codec_name}, "
                f"shape={tuple(scores_new.shape)}, "
                f"max_abs_error={max_abs:.6e}, mean_abs_error={mean_abs:.6e}, "
                f"cosine_similarity={cosine_similarity:.6f}, relative_error={rel_error:.6e}",
                flush=True,
            )

        atol = float(os.environ.get("HS_M3C_COMPRESSED_SCORE_V_REBUILD_ATOL", "5e-2"))
        if self._block_rescue_w4a2_strict_enabled() and max_abs > atol:
            raise RuntimeError(
                "[BlockW4A2ScoreCompare] score mismatch exceeds tolerance "
                f"max_abs_error={max_abs:.6e}, atol={atol:.6e}"
            )

    def _compare_block_rescue_w4a2_hot_score_tensor(
        self,
        *,
        hot_scores_new: torch.Tensor,
        hot_scores_ref: torch.Tensor,
        layer_idx: int,
        codec_name: str,
        backend_name: str,
    ) -> None:
        diff = (hot_scores_new.float() - hot_scores_ref.float())
        abs_diff = diff.abs()
        max_abs = float(abs_diff.max().item()) if abs_diff.numel() > 0 else 0.0
        mean_abs = float(abs_diff.mean().item()) if abs_diff.numel() > 0 else 0.0
        ref_norm = float(hot_scores_ref.float().norm().item())
        rel_error = float(diff.norm().item() / max(ref_norm, 1e-12))

        new_flat = hot_scores_new.float().reshape(-1)
        ref_flat = hot_scores_ref.float().reshape(-1)
        new_norm = float(new_flat.norm().item())
        cosine_similarity = 1.0
        if new_flat.numel() > 0 and new_norm > 0.0 and ref_norm > 0.0:
            cosine_similarity = float((new_flat * ref_flat).sum().item() / (new_norm * ref_norm))

        self._block_rescue_w4a2_score_hot_compare_count += 1
        self._block_rescue_w4a2_score_hot_compare_max_abs = max(
            self._block_rescue_w4a2_score_hot_compare_max_abs,
            max_abs,
        )
        self._block_rescue_w4a2_score_hot_compare_mean_abs_total += mean_abs

        if self._block_rescue_w4a2_verbose_enabled() or self._block_rescue_w4a2_hot_score_compare_enabled():
            print(
                "[BlockW4A2HotScoreCompare] "
                f"backend={backend_name}, layer={layer_idx}, codec={codec_name}, shape={tuple(hot_scores_new.shape)}, "
                f"max_abs_error={max_abs:.6e}, mean_abs_error={mean_abs:.6e}, "
                f"cosine_similarity={cosine_similarity:.6f}, relative_error={rel_error:.6e}",
                flush=True,
            )

        atol = float(os.environ.get("HS_M3C_COMPRESSED_SCORE_V_REBUILD_ATOL", "5e-2"))
        if self._block_rescue_w4a2_strict_enabled() and max_abs > atol:
            raise RuntimeError(
                "[BlockW4A2HotScoreCompare] score mismatch exceeds tolerance "
                f"max_abs_error={max_abs:.6e}, atol={atol:.6e}"
            )

    def _compare_block_rescue_w4a2_attn_output(
        self,
        *,
        attn_module,
        query_states,
        key_states,
        value_states,
        h_gpu_past,
        past_len: int,
        attention_mask,
        attn_output,
        target_dtype,
        project_past_kv_fn,
        codec_name: str,
        layer_idx: int,
    ) -> None:
        if h_gpu_past is None:
            raise RuntimeError(
                "[BlockW4A2] compare mode requires restored_hidden so the rebuild oracle can materialize K/V."
            )

        k_ref, v_ref = self._project_past_kv_for_decode(
            attn_module=attn_module,
            h_gpu_past=h_gpu_past,
            past_len=past_len,
            target_dtype=target_dtype,
            project_past_kv_fn=project_past_kv_fn,
        )
        full_k_ref = torch.cat([k_ref, key_states], dim=2)
        full_k_ref = self._repeat_kv_like_llama(
            full_k_ref,
            attn_module.num_key_value_groups,
        )
        scores_ref = torch.matmul(
            query_states,
            full_k_ref.transpose(2, 3),
        ).float()
        if attention_mask is not None:
            scores_ref = scores_ref + attention_mask.float()

        full_v_ref = torch.cat([v_ref, value_states], dim=2)
        full_v_ref = self._repeat_kv_like_llama(
            full_v_ref,
            attn_module.num_key_value_groups,
        )
        attn_weights_ref = torch.softmax(
            scores_ref,
            dim=-1,
            dtype=torch.float32,
        ).to(query_states.dtype)
        attn_output_ref = torch.matmul(attn_weights_ref, full_v_ref)

        diff = (attn_output.float() - attn_output_ref.float())
        abs_diff = diff.abs()
        max_abs = float(abs_diff.max().item()) if abs_diff.numel() > 0 else 0.0
        mean_abs = float(abs_diff.mean().item()) if abs_diff.numel() > 0 else 0.0
        ref_norm = float(attn_output_ref.float().norm().item())
        rel_error = float(diff.norm().item() / max(ref_norm, 1e-12))

        new_flat = attn_output.float().reshape(-1)
        ref_flat = attn_output_ref.float().reshape(-1)
        new_norm = float(new_flat.norm().item())
        cosine_similarity = 1.0
        if new_flat.numel() > 0 and new_norm > 0.0 and ref_norm > 0.0:
            cosine_similarity = float((new_flat * ref_flat).sum().item() / (new_norm * ref_norm))

        metrics = {
            "layer_idx": int(layer_idx),
            "past_len": int(past_len),
            "codec_name": str(codec_name),
            "max_abs_error": max_abs,
            "mean_abs_error": mean_abs,
            "cosine_similarity": cosine_similarity,
            "relative_error": rel_error,
        }

        self._decode_backend_stats["block_w4a2_compare_count"] += 1
        hs_profiler.set_value("block_w4a2_last_compare", metrics)

        if self._block_rescue_w4a2_verbose_enabled() or self._block_rescue_w4a2_compare_enabled():
            print(
                "[BlockW4A2Compare] "
                f"layer={layer_idx}, past_len={past_len}, codec={codec_name}, "
                f"max_abs_error={max_abs:.6e}, mean_abs_error={mean_abs:.6e}, "
                f"cosine_similarity={cosine_similarity:.6f}, relative_error={rel_error:.6e}",
                flush=True,
            )

        atol = float(os.environ.get("HS_M3C_COMPRESSED_SCORE_V_REBUILD_ATOL", "5e-2"))
        if self._block_rescue_w4a2_strict_enabled() and max_abs > atol:
            raise RuntimeError(
                "[BlockW4A2Compare] output mismatch exceeds tolerance "
                f"max_abs_error={max_abs:.6e}, atol={atol:.6e}"
            )

    def _m5_project_v_tail_and_k_tail(
        self,
        attn_module,
        h_gpu_past: Optional[torch.Tensor],
        past_len: int,
        encoded_len: int,
        target_dtype,
        compressed_past=None,
    ):
        if encoded_len < 0 or encoded_len > past_len:
            raise RuntimeError(
                f"[M5B] invalid encoded_len={encoded_len}, past_len={past_len}."
            )

        tail_len = int(past_len - encoded_len)
        tail_source = h_gpu_past if h_gpu_past is not None else getattr(compressed_past, "active_tail_gpu", None)
        if tail_source is None:
            raise RuntimeError(
                "[M5B] tail projection requires either restored_hidden or compressed_past.active_tail_gpu."
            )

        batch_size = int(tail_source.size(0))
        device = tail_source.device
        target_dtype = target_dtype or tail_source.dtype

        if tail_len <= 0:
            empty_shape = (
                batch_size,
                attn_module.num_key_value_heads,
                0,
                attn_module.head_dim,
            )
            return (
                torch.empty(empty_shape, device=device, dtype=target_dtype),
                torch.empty(empty_shape, device=device, dtype=target_dtype),
            )

        h_tail = self._resolve_active_tail_hidden(
            h_gpu_past=h_gpu_past,
            compressed_past=compressed_past,
            past_len=past_len,
            encoded_len=encoded_len,
            stage_name="M5B",
        )

        k_tail = self._m3_project_hidden_with_projection(
            attn_module=attn_module,
            hidden_states=h_tail,
            proj_name="k_proj",
            target_dtype=target_dtype,
        )

        v_tail = self._m3_project_hidden_with_projection(
            attn_module=attn_module,
            hidden_states=h_tail,
            proj_name="v_proj",
            target_dtype=target_dtype,
        )

        return v_tail, k_tail

    def _m3_run_compressed_score_kernel_fp16_wk(
        self,
        attn_module,
        compressed_past,
        query_states,
        cos_2d,
        sin_2d,
        batch_idx: int = 0,
    ):
        ext = load_grouped_asym_int2_cuda_module()

        if compressed_past is None:
            return None

        if str(getattr(compressed_past, "codec_name", "")) != "grouped_asym_int2_outlier":
            return None

        if query_states.dim() != 4:
            return None

        if int(query_states.size(2)) != 1:
            return None

        bsz = int(query_states.size(0))
        if batch_idx < 0 or batch_idx >= bsz:
            return None
        if batch_idx >= len(compressed_past.chunks_by_batch):
            return None

        chunks = compressed_past.chunks_by_batch[batch_idx]
        if not chunks:
            return None

        encoded_len = max(int(c.token_start) + int(c.token_len) for c in chunks)
        if encoded_len <= 0:
            return None

        device = query_states.device

        payload_lens = [int(c.payload.numel()) for c in chunks]
        if len(set(payload_lens)) != 1:
            raise RuntimeError(
                f"[M3CompressedScore] non-uniform payload sizes are not supported yet: {payload_lens}"
            )

        payloads = torch.stack(
            [c.payload.contiguous() for c in chunks],
            dim=0,
        ).contiguous()

        token_starts = torch.tensor(
            [int(c.token_start) for c in chunks],
            device=device,
            dtype=torch.int32,
        )

        token_lens = torch.tensor(
            [int(c.token_len) for c in chunks],
            device=device,
            dtype=torch.int32,
        )

        token_positions = self.position_ids_history[batch_idx, :encoded_len].to(
            device=device,
            dtype=torch.long,
        ).contiguous()

        q_rope = query_states[batch_idx, :, 0, :].to(torch.float16).contiguous()

        k_proj = getattr(attn_module, "k_proj", None)
        k_weight = getattr(k_proj, "weight", None)
        if k_weight is None:
            return None

        # M3B correctness path: still materialize FP16 W_K.
        # M4 才會換成 INT4 resident descriptor。
        if hasattr(attn_module, "_hs_materialize_projection_weight"):
            wk = attn_module._hs_materialize_projection_weight(k_weight)
        else:
            wk = k_weight

        wk = wk.to(device=device, dtype=torch.float16).contiguous()

        cos_2d = cos_2d.to(device=device, dtype=torch.float16).contiguous()
        sin_2d = sin_2d.to(device=device, dtype=torch.float16).contiguous()

        scores = ext.score_fp16_wk(
            payloads,
            token_starts,
            token_lens,
            token_positions,
            q_rope,
            wk,
            cos_2d,
            sin_2d,
            int(encoded_len),
            int(compressed_past.hidden_dim),
            int(compressed_past.group_size),
            int(compressed_past.outlier_k),
            int(attn_module.num_heads),
            int(attn_module.num_key_value_heads),
            int(attn_module.head_dim),
            float(1.0 / math.sqrt(attn_module.head_dim)),
        )

        return scores, encoded_len

    def _m4_run_compressed_score_kernel_ds_int4_wk_asym(
        self,
        attn_module,
        compressed_past,
        query_states,
        cos_2d,
        sin_2d,
        batch_idx: int = 0,
    ):
        ext = load_grouped_asym_int2_cuda_module()

        if compressed_past is None:
            return None

        if str(getattr(compressed_past, "codec_name", "")) != "grouped_asym_int2_outlier":
            return None

        if query_states.dim() != 4:
            return None

        if int(query_states.size(2)) != 1:
            return None

        bsz = int(query_states.size(0))
        if batch_idx < 0 or batch_idx >= bsz:
            return None
        if batch_idx >= len(compressed_past.chunks_by_batch):
            return None

        chunks = compressed_past.chunks_by_batch[batch_idx]
        if not chunks:
            return None

        device = query_states.device
        metadata = self._get_or_build_compressed_batch_metadata(
            compressed_past=compressed_past,
            batch_idx=batch_idx,
            device=device,
            error_prefix="[M4C]",
            duration_attr="_m4_payload_stack_time_s",
        )
        if metadata is None:
            return None

        payloads, token_starts, token_lens, encoded_len = metadata

        token_positions = self.position_ids_history[batch_idx, :encoded_len].to(
            device=device,
            dtype=torch.long,
        ).contiguous()

        q_rope = query_states[batch_idx, :, 0, :].to(torch.float16).contiguous()

        desc = self._m4_get_deepspeed_wk_asym_descriptor_from_deconcat(
            attn_module=attn_module,
            device=device,
        )

        if desc is None:
            return None

        wk_q_packed, wk_scale, wk_min, wk_group_size, _, _, _, _, _ = self._m4_unpack_wk_asym_descriptor(desc)

        cos_2d = cos_2d.to(device=device, dtype=torch.float16).contiguous()
        sin_2d = sin_2d.to(device=device, dtype=torch.float16).contiguous()

        scores = self._run_profiled_cuda_call(
            self._m4_kernel_event_pairs,
            lambda: ext.score_ds_int4_wk_asym(
                payloads,
                token_starts,
                token_lens,
                token_positions,
                q_rope,
                wk_q_packed,
                wk_scale,
                wk_min,
                cos_2d,
                sin_2d,
                int(encoded_len),
                int(compressed_past.hidden_dim),
                int(compressed_past.group_size),
                int(compressed_past.outlier_k),
                int(attn_module.num_heads),
                int(attn_module.num_key_value_heads),
                int(attn_module.head_dim),
                int(wk_group_size),
                float(1.0 / math.sqrt(attn_module.head_dim)),
            ),
        )

        return scores, encoded_len

    def _m4_prepare_batched_ds_int4_wk_inputs(
        self,
        attn_module,
        compressed_past,
        query_states,
        cos_2d,
        sin_2d,
    ):
        if compressed_past is None:
            return None, "_m4_groupdot_guard_fail_shape"
        if str(getattr(compressed_past, "codec_name", "")) != "grouped_asym_int2_outlier":
            return None, "_m4_groupdot_guard_fail_shape"
        if query_states.dim() != 4 or int(query_states.size(2)) != 1:
            return None, "_m4_groupdot_guard_fail_shape"

        bsz = int(query_states.size(0))
        if bsz <= 0 or len(compressed_past.chunks_by_batch) != bsz:
            return None, "_m4_groupdot_guard_fail_shape"

        hidden_group_size = int(getattr(compressed_past, "group_size", 0) or 0)
        outlier_k = int(getattr(compressed_past, "outlier_k", 0) or 0)
        hidden_dim = int(getattr(compressed_past, "hidden_dim", 0) or 0)

        if outlier_k != 0:
            return None, "_m4_groupdot_guard_fail_outlier_k"
        if hidden_group_size != 128:
            return None, "_m4_groupdot_guard_fail_hidden_group_size"
        if hidden_dim <= 0 or hidden_dim % 128 != 0:
            return None, "_m4_groupdot_guard_fail_hidden_dim"

        device = query_states.device
        desc = self._m4_unpack_wk_asym_descriptor(
            self._m4_get_deepspeed_wk_asym_descriptor_from_deconcat(
                attn_module=attn_module,
                device=device,
            )
        )
        if desc is None:
            return None, "_m4_groupdot_guard_fail_shape"

        wk_q_packed, wk_scale, wk_min, wk_group_size, wk_qsum, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered = desc
        if int(wk_group_size) != 128:
            return None, "_m4_groupdot_guard_fail_wk_group_size"

        duration_start = self._duration_start()
        try:
            payload_tensors = []
            token_starts_tensors = []
            token_lens_tensors = []
            encoded_lens = []
            num_chunks = None
            payload_width = None

            for batch_idx in range(bsz):
                metadata = self._get_cached_compressed_batch_metadata(
                    compressed_past=compressed_past,
                    batch_idx=batch_idx,
                    device=device,
                )
                if metadata is None:
                    return None, "_m4_groupdot_guard_fail_shape"

                payloads_b, token_starts_b, token_lens_b, encoded_len_b = metadata
                if payloads_b.dim() != 2 or token_starts_b.dim() != 1 or token_lens_b.dim() != 1:
                    return None, "_m4_groupdot_guard_fail_shape"

                if num_chunks is None:
                    num_chunks = int(payloads_b.size(0))
                    payload_width = int(payloads_b.size(1))
                else:
                    if int(payloads_b.size(0)) != num_chunks or int(payloads_b.size(1)) != payload_width:
                        return None, "_m4_groupdot_guard_fail_shape"
                    if token_starts_b.numel() != num_chunks or token_lens_b.numel() != num_chunks:
                        return None, "_m4_groupdot_guard_fail_shape"

                payload_tensors.append(payloads_b)
                token_starts_tensors.append(token_starts_b)
                token_lens_tensors.append(token_lens_b)
                encoded_lens.append(int(encoded_len_b))

            if not encoded_lens or len(set(encoded_lens)) != 1:
                return None, "_m4_groupdot_guard_fail_nonuniform_encoded_len"

            encoded_len = int(encoded_lens[0])
            if encoded_len <= 0:
                return None, "_m4_groupdot_guard_fail_shape"

            if self.position_ids_history is None:
                return None, "_m4_groupdot_guard_fail_shape"
            if int(self.position_ids_history.size(0)) < bsz or int(self.position_ids_history.size(1)) < encoded_len:
                return None, "_m4_groupdot_guard_fail_shape"

            payloads = torch.stack(payload_tensors, dim=0).contiguous()
            token_starts = torch.stack(token_starts_tensors, dim=0).contiguous()
            token_lens = torch.stack(token_lens_tensors, dim=0).contiguous()
            token_positions = self.position_ids_history[:bsz, :encoded_len].to(
                device=device,
                dtype=torch.long,
            ).contiguous()
            q_rope = query_states[:, :, 0, :].to(torch.float16).contiguous()
        finally:
            self._accumulate_duration("_m4_payload_stack_time_s", duration_start)

        return {
            "payloads": payloads,
            "token_starts": token_starts,
            "token_lens": token_lens,
            "token_positions": token_positions,
            "q_rope": q_rope,
            "wk_q_packed": wk_q_packed,
            "wk_scale": wk_scale,
            "wk_min": wk_min,
            "wk_qsum": wk_qsum,
            "wk_q_packed_reordered": wk_q_packed_reordered,
            "wk_scale_reordered": wk_scale_reordered,
            "wk_min_reordered": wk_min_reordered,
            "wk_qsum_reordered": wk_qsum_reordered,
            "wk_group_size": int(wk_group_size),
            "encoded_len": encoded_len,
            "hidden_dim": hidden_dim,
            "hidden_group_size": hidden_group_size,
            "outlier_k": outlier_k,
            "cos_2d": cos_2d.to(device=device, dtype=torch.float16).contiguous(),
            "sin_2d": sin_2d.to(device=device, dtype=torch.float16).contiguous(),
            "softmax_scale": float(1.0 / math.sqrt(attn_module.head_dim)),
        }, None

    def _m4_invoke_batched_float_score_kernel_ds_int4_wk_asym(
        self,
        attn_module,
        prepared_inputs,
        *,
        record_metrics: bool,
    ):
        ext = load_grouped_asym_int2_cuda_module()
        if not hasattr(ext, "score_ds_int4_wk_asym_batched"):
            return None

        call = lambda: ext.score_ds_int4_wk_asym_batched(
            prepared_inputs["payloads"],
            prepared_inputs["token_starts"],
            prepared_inputs["token_lens"],
            prepared_inputs["token_positions"],
            prepared_inputs["q_rope"],
            prepared_inputs["wk_q_packed"],
            prepared_inputs["wk_scale"],
            prepared_inputs["wk_min"],
            prepared_inputs["cos_2d"],
            prepared_inputs["sin_2d"],
            int(prepared_inputs["encoded_len"]),
            int(prepared_inputs["hidden_dim"]),
            int(prepared_inputs["hidden_group_size"]),
            int(prepared_inputs["outlier_k"]),
            int(attn_module.num_heads),
            int(attn_module.num_key_value_heads),
            int(attn_module.head_dim),
            int(prepared_inputs["wk_group_size"]),
            float(prepared_inputs["softmax_scale"]),
        )

        if record_metrics:
            scores = self._run_profiled_cuda_call(self._m4_batched_kernel_event_pairs, call)
            self._m4_batched_calls += 1
            self._m4_batched_float_calls += 1
        else:
            scores = call()
        return scores, int(prepared_inputs["encoded_len"])

    def _m4_validate_groupdot_reordered_prepared_inputs(self, prepared_inputs, attn_module):
        wk_q_packed_reordered = prepared_inputs.get("wk_q_packed_reordered")
        wk_scale_reordered = prepared_inputs.get("wk_scale_reordered")
        wk_min_reordered = prepared_inputs.get("wk_min_reordered")
        wk_qsum_reordered = prepared_inputs.get("wk_qsum_reordered")
        if (
            wk_q_packed_reordered is None
            or wk_scale_reordered is None
            or wk_min_reordered is None
            or wk_qsum_reordered is None
        ):
            return False

        hidden_dim = int(prepared_inputs["hidden_dim"])
        wk_group_size = int(prepared_inputs["wk_group_size"])
        if wk_group_size <= 0 or hidden_dim <= 0 or hidden_dim % wk_group_size != 0:
            return False

        num_key_value_heads = int(attn_module.num_key_value_heads)
        head_dim = int(attn_module.head_dim)
        num_groups = hidden_dim // wk_group_size
        group_bytes = wk_group_size // 2

        return (
            wk_q_packed_reordered.dim() == 4
            and tuple(wk_q_packed_reordered.shape) == (num_key_value_heads, num_groups, group_bytes, head_dim)
            and wk_scale_reordered.dim() == 3
            and tuple(wk_scale_reordered.shape) == (num_key_value_heads, num_groups, head_dim)
            and wk_min_reordered.dim() == 3
            and tuple(wk_min_reordered.shape) == (num_key_value_heads, num_groups, head_dim)
            and wk_qsum_reordered.dim() == 3
            and tuple(wk_qsum_reordered.shape) == (num_key_value_heads, num_groups, head_dim)
        )

    def _m4_validate_groupdot_reordered_dp4a_prepared_inputs(self, prepared_inputs, attn_module):
        return self._m4_validate_groupdot_reordered_prepared_inputs(prepared_inputs, attn_module)

    def _m4_run_compressed_score_kernel_ds_int4_wk_asym_batched_groupdot_reordered_dp4a(
        self,
        attn_module,
        compressed_past,
        query_states,
        cos_2d,
        sin_2d,
    ):
        ext = load_grouped_asym_int2_cuda_module()
        if not hasattr(ext, "score_ds_int4_wk_asym_batched_groupdot_reordered_dp4a"):
            self._m4_groupdot_dp4a_guard_fail_no_ext += 1
            return None

        prepared_inputs, _ = self._m4_prepare_batched_ds_int4_wk_inputs(
            attn_module=attn_module,
            compressed_past=compressed_past,
            query_states=query_states,
            cos_2d=cos_2d,
            sin_2d=sin_2d,
        )
        if prepared_inputs is None:
            return None

        if not self._m4_validate_groupdot_reordered_dp4a_prepared_inputs(prepared_inputs, attn_module):
            self._m4_groupdot_dp4a_guard_fail_shape += 1
            return None

        scores = self._run_profiled_cuda_call_multi(
            [
                self._m4_groupdot_kernel_event_pairs,
                self._m4_groupdot_reordered_kernel_event_pairs,
                self._m4_groupdot_dp4a_kernel_event_pairs,
            ],
            lambda: ext.score_ds_int4_wk_asym_batched_groupdot_reordered_dp4a(
                prepared_inputs["payloads"],
                prepared_inputs["token_starts"],
                prepared_inputs["token_lens"],
                prepared_inputs["token_positions"],
                prepared_inputs["q_rope"],
                prepared_inputs["wk_q_packed_reordered"],
                prepared_inputs["wk_scale_reordered"],
                prepared_inputs["wk_min_reordered"],
                prepared_inputs["wk_qsum_reordered"],
                prepared_inputs["cos_2d"],
                prepared_inputs["sin_2d"],
                int(prepared_inputs["encoded_len"]),
                int(prepared_inputs["hidden_dim"]),
                int(prepared_inputs["hidden_group_size"]),
                int(prepared_inputs["outlier_k"]),
                int(attn_module.num_heads),
                int(attn_module.num_key_value_heads),
                int(attn_module.head_dim),
                int(prepared_inputs["wk_group_size"]),
                float(prepared_inputs["softmax_scale"]),
            ),
        )
        self._m4_groupdot_calls += 1
        self._m4_groupdot_reordered_calls += 1
        self._m4_groupdot_dp4a_calls += 1

        if self._env_flag_enabled("HS_M4_GROUPDOT_COMPARE"):
            float_ret = self._m4_invoke_batched_float_score_kernel_ds_int4_wk_asym(
                attn_module=attn_module,
                prepared_inputs=prepared_inputs,
                record_metrics=False,
            )
            if float_ret is None:
                raise RuntimeError(
                    "[M4GroupDotCompare] existing batched float-dequant M4 kernel is unavailable for compare."
                )
            float_scores, _ = float_ret
            self._m4_record_groupdot_compare_metrics((scores.float() - float_scores.float()).abs())

        return scores, int(prepared_inputs["encoded_len"])

    def _m4_run_compressed_score_kernel_ds_int4_wk_asym_batched_groupdot_reordered(
        self,
        attn_module,
        compressed_past,
        query_states,
        cos_2d,
        sin_2d,
    ):
        ext = load_grouped_asym_int2_cuda_module()
        if not hasattr(ext, "score_ds_int4_wk_asym_batched_groupdot_reordered"):
            self._m4_groupdot_reordered_guard_fail_no_ext += 1
            return None

        prepared_inputs, guard_fail = self._m4_prepare_batched_ds_int4_wk_inputs(
            attn_module=attn_module,
            compressed_past=compressed_past,
            query_states=query_states,
            cos_2d=cos_2d,
            sin_2d=sin_2d,
        )
        if prepared_inputs is None:
            return None

        if not self._m4_validate_groupdot_reordered_prepared_inputs(prepared_inputs, attn_module):
            self._m4_groupdot_reordered_guard_fail_shape += 1
            return None

        scores = self._run_profiled_cuda_call_multi(
            [self._m4_groupdot_kernel_event_pairs, self._m4_groupdot_reordered_kernel_event_pairs],
            lambda: ext.score_ds_int4_wk_asym_batched_groupdot_reordered(
                prepared_inputs["payloads"],
                prepared_inputs["token_starts"],
                prepared_inputs["token_lens"],
                prepared_inputs["token_positions"],
                prepared_inputs["q_rope"],
                prepared_inputs["wk_q_packed_reordered"],
                prepared_inputs["wk_scale_reordered"],
                prepared_inputs["wk_min_reordered"],
                prepared_inputs["wk_qsum_reordered"],
                prepared_inputs["cos_2d"],
                prepared_inputs["sin_2d"],
                int(prepared_inputs["encoded_len"]),
                int(prepared_inputs["hidden_dim"]),
                int(prepared_inputs["hidden_group_size"]),
                int(prepared_inputs["outlier_k"]),
                int(attn_module.num_heads),
                int(attn_module.num_key_value_heads),
                int(attn_module.head_dim),
                int(prepared_inputs["wk_group_size"]),
                float(prepared_inputs["softmax_scale"]),
            ),
        )
        self._m4_groupdot_calls += 1
        self._m4_groupdot_reordered_calls += 1

        if self._env_flag_enabled("HS_M4_GROUPDOT_COMPARE"):
            float_ret = self._m4_invoke_batched_float_score_kernel_ds_int4_wk_asym(
                attn_module=attn_module,
                prepared_inputs=prepared_inputs,
                record_metrics=False,
            )
            if float_ret is None:
                raise RuntimeError(
                    "[M4GroupDotCompare] existing batched float-dequant M4 kernel is unavailable for compare."
                )
            float_scores, _ = float_ret
            self._m4_record_groupdot_compare_metrics((scores.float() - float_scores.float()).abs())

        return scores, int(prepared_inputs["encoded_len"])

    def _m4_run_compressed_score_kernel_ds_int4_wk_asym_batched_groupdot(
        self,
        attn_module,
        compressed_past,
        query_states,
        cos_2d,
        sin_2d,
    ):
        ext = load_grouped_asym_int2_cuda_module()
        if not hasattr(ext, "score_ds_int4_wk_asym_batched_groupdot"):
            self._m4_record_groupdot_guard_fail("_m4_groupdot_guard_fail_no_ext")
            return None

        prepared_inputs, guard_fail = self._m4_prepare_batched_ds_int4_wk_inputs(
            attn_module=attn_module,
            compressed_past=compressed_past,
            query_states=query_states,
            cos_2d=cos_2d,
            sin_2d=sin_2d,
        )
        if prepared_inputs is None:
            if guard_fail is not None:
                self._m4_record_groupdot_guard_fail(guard_fail)
            return None

        wk_qsum = prepared_inputs["wk_qsum"]
        wk_scale = prepared_inputs["wk_scale"]
        if wk_qsum is None:
            self._m4_record_groupdot_guard_fail("_m4_groupdot_guard_fail_shape")
            return None
        if wk_qsum.dim() != 2 or wk_qsum.size(0) != wk_scale.size(0) or wk_qsum.size(1) != wk_scale.size(1):
            self._m4_record_groupdot_guard_fail("_m4_groupdot_guard_fail_shape")
            return None
        if int(attn_module.head_dim) > 256:
            self._m4_record_groupdot_guard_fail("_m4_groupdot_guard_fail_shape")
            return None

        scores = self._run_profiled_cuda_call(
            self._m4_groupdot_kernel_event_pairs,
            lambda: ext.score_ds_int4_wk_asym_batched_groupdot(
                prepared_inputs["payloads"],
                prepared_inputs["token_starts"],
                prepared_inputs["token_lens"],
                prepared_inputs["token_positions"],
                prepared_inputs["q_rope"],
                prepared_inputs["wk_q_packed"],
                prepared_inputs["wk_scale"],
                prepared_inputs["wk_min"],
                wk_qsum,
                prepared_inputs["cos_2d"],
                prepared_inputs["sin_2d"],
                int(prepared_inputs["encoded_len"]),
                int(prepared_inputs["hidden_dim"]),
                int(prepared_inputs["hidden_group_size"]),
                int(prepared_inputs["outlier_k"]),
                int(attn_module.num_heads),
                int(attn_module.num_key_value_heads),
                int(attn_module.head_dim),
                int(prepared_inputs["wk_group_size"]),
                float(prepared_inputs["softmax_scale"]),
            ),
        )
        self._m4_groupdot_calls += 1

        if self._env_flag_enabled("HS_M4_GROUPDOT_COMPARE"):
            float_ret = self._m4_invoke_batched_float_score_kernel_ds_int4_wk_asym(
                attn_module=attn_module,
                prepared_inputs=prepared_inputs,
                record_metrics=False,
            )
            if float_ret is None:
                raise RuntimeError(
                    "[M4GroupDotCompare] existing batched float-dequant M4 kernel is unavailable for compare."
                )
            float_scores, _ = float_ret
            self._m4_record_groupdot_compare_metrics((scores.float() - float_scores.float()).abs())

        return scores, int(prepared_inputs["encoded_len"])

    def _m4_run_compressed_score_kernel_ds_int4_wk_asym_batched(
        self,
        attn_module,
        compressed_past,
        query_states,
        cos_2d,
        sin_2d,
    ):
        prepared_inputs, _ = self._m4_prepare_batched_ds_int4_wk_inputs(
            attn_module=attn_module,
            compressed_past=compressed_past,
            query_states=query_states,
            cos_2d=cos_2d,
            sin_2d=sin_2d,
        )
        if prepared_inputs is None:
            return None
        return self._m4_invoke_batched_float_score_kernel_ds_int4_wk_asym(
            attn_module=attn_module,
            prepared_inputs=prepared_inputs,
            record_metrics=True,
        )

    def _m4_collect_scores_ds_int4_wk_asym(
        self,
        attn_module,
        compressed_past,
        query_states,
        cos_2d,
        sin_2d,
    ):
        bsz = int(query_states.size(0))
        reordered_dp4a_groupdot_ret = self._m4_run_compressed_score_kernel_ds_int4_wk_asym_batched_groupdot_reordered_dp4a(
            attn_module=attn_module,
            compressed_past=compressed_past,
            query_states=query_states,
            cos_2d=cos_2d,
            sin_2d=sin_2d,
        )
        if reordered_dp4a_groupdot_ret is not None:
            self._decode_backend_stats["m4_int4_wk_score_attn_calls"] += 1
            return reordered_dp4a_groupdot_ret

        reordered_groupdot_ret = self._m4_run_compressed_score_kernel_ds_int4_wk_asym_batched_groupdot_reordered(
            attn_module=attn_module,
            compressed_past=compressed_past,
            query_states=query_states,
            cos_2d=cos_2d,
            sin_2d=sin_2d,
        )
        if reordered_groupdot_ret is not None:
            self._decode_backend_stats["m4_int4_wk_score_attn_calls"] += 1
            return reordered_groupdot_ret

        groupdot_ret = self._m4_run_compressed_score_kernel_ds_int4_wk_asym_batched_groupdot(
            attn_module=attn_module,
            compressed_past=compressed_past,
            query_states=query_states,
            cos_2d=cos_2d,
            sin_2d=sin_2d,
        )
        if groupdot_ret is not None:
            self._decode_backend_stats["m4_int4_wk_score_attn_calls"] += 1
            return groupdot_ret

        batched_ret = self._m4_run_compressed_score_kernel_ds_int4_wk_asym_batched(
            attn_module=attn_module,
            compressed_past=compressed_past,
            query_states=query_states,
            cos_2d=cos_2d,
            sin_2d=sin_2d,
        )
        if batched_ret is not None:
            self._decode_backend_stats["m4_int4_wk_score_attn_calls"] += 1
            return batched_ret

        self._m4_per_batch_fallback_calls += 1
        per_batch_scores = []
        encoded_lens = []
        for batch_idx in range(bsz):
            score_ret = self._m4_run_compressed_score_kernel_ds_int4_wk_asym(
                attn_module=attn_module,
                compressed_past=compressed_past,
                query_states=query_states,
                cos_2d=cos_2d,
                sin_2d=sin_2d,
                batch_idx=batch_idx,
            )
            if score_ret is None:
                raise RuntimeError(
                    "[M4C] DeepSpeed asymmetric INT4 W_K score path requested but descriptor extraction failed "
                    f"for batch_idx={batch_idx}."
                )
            scores_b, encoded_len_b = score_ret
            per_batch_scores.append(scores_b)
            encoded_lens.append(int(encoded_len_b))

        if not encoded_lens or len(set(encoded_lens)) != 1:
            raise RuntimeError(
                "[M4C] non-uniform encoded lengths across batch are not supported yet: "
                f"{encoded_lens}"
            )

        self._decode_backend_stats["m4_int4_wk_score_attn_calls"] += 1
        return torch.stack(per_batch_scores, dim=0).contiguous(), int(encoded_lens[0])

    def _m4_run_compressed_score_kernel_ds_int4_wk_asym_no_rope(
        self,
        attn_module,
        compressed_past,
        query_states,
        batch_idx: int = 0,
    ):
        ext = load_grouped_asym_int2_cuda_module()

        if not hasattr(ext, "score_ds_int4_wk_asym_no_rope"):
            raise RuntimeError(
                "[HSOffload] Extension function score_ds_int4_wk_asym_no_rope is missing. "
                "Please rebuild grouped_asym_int2_outlier CUDA extension."
            )

        if compressed_past is None:
            return None

        if str(getattr(compressed_past, "codec_name", "")) != "grouped_asym_int2_outlier":
            return None

        if query_states is None or query_states.dim() != 4:
            return None

        if int(query_states.size(2)) != 1:
            return None

        bsz = int(query_states.size(0))
        if batch_idx < 0 or batch_idx >= bsz:
            return None
        if batch_idx >= len(compressed_past.chunks_by_batch):
            return None

        chunks = compressed_past.chunks_by_batch[batch_idx]
        if not chunks:
            return None

        device = query_states.device
        metadata = self._get_or_build_compressed_batch_metadata(
            compressed_past=compressed_past,
            batch_idx=batch_idx,
            device=device,
            error_prefix="[M4CNoRoPE]",
            duration_attr="_m4_payload_stack_time_s",
        )
        if metadata is None:
            return None

        payloads, token_starts, token_lens, encoded_len = metadata

        q = query_states[batch_idx, :, 0, :].to(torch.float16).contiguous()

        desc = self._m4_get_deepspeed_wk_asym_descriptor_from_deconcat(
            attn_module=attn_module,
            device=device,
        )
        if desc is None:
            raise RuntimeError(
                "[M4CNoRoPE] DeepSpeed asymmetric INT4 W_K descriptor is unavailable."
            )

        wk_q_packed, wk_scale, wk_min, wk_group_size, _, _, _, _, _ = self._m4_unpack_wk_asym_descriptor(desc)
        backend_name = self._grouped_asym_int2_score_backend_from_env()
        if backend_name == "coeff-int2":
            coeff_backend_name = self._grouped_asym_int2_coeff_backend_from_env()
            coeff_backend_to_code = {
                "reference": 0,
                "body-split": 1,
                "fast-k0": 2,
            }
            coeff_backend_code = int(coeff_backend_to_code[coeff_backend_name])
            score_breakdown_enabled = self._grouped_asym_int2_score_breakdown_enabled()
            if coeff_backend_name == "fast-k0" and int(compressed_past.outlier_k) != 0:
                raise RuntimeError(
                    "[M4CNoRoPE] HS_GROUPED_ASYM_INT2_COEFF_BACKEND=fast-k0 requires outlier_k == 0; "
                    f"got outlier_k={int(compressed_past.outlier_k)}"
                )
            token_chunk_indices = None
            token_local_indices = None
            if coeff_backend_name != "reference" or score_breakdown_enabled:
                token_chunk_indices, token_local_indices = self._get_or_build_grouped_coeff_token_lookup(
                    compressed_past=compressed_past,
                    batch_idx=batch_idx,
                    device=device,
                    encoded_len=int(encoded_len),
                    token_starts=token_starts,
                    token_lens=token_lens,
                )
            if score_breakdown_enabled and not hasattr(ext, "score_ds_int4_wk_asym_no_rope_coeff_int2_profiled"):
                raise RuntimeError(
                    "[M4CNoRoPE] Extension function score_ds_int4_wk_asym_no_rope_coeff_int2_profiled is missing. "
                    "Please rebuild grouped_asym_int2_outlier CUDA extension."
                )
            if coeff_backend_name != "reference" and not hasattr(ext, "score_ds_int4_wk_asym_no_rope_coeff_int2_backend"):
                raise RuntimeError(
                    "[M4CNoRoPE] Extension function score_ds_int4_wk_asym_no_rope_coeff_int2_backend is missing. "
                    "Please rebuild grouped_asym_int2_outlier CUDA extension."
                )
            if score_breakdown_enabled:
                score_result = self._run_profiled_cuda_call(
                    self._m4_kernel_event_pairs,
                    lambda: ext.score_ds_int4_wk_asym_no_rope_coeff_int2_profiled(
                        payloads,
                        token_starts,
                        token_lens,
                        token_chunk_indices,
                        token_local_indices,
                        q,
                        wk_q_packed,
                        wk_scale,
                        wk_min,
                        int(encoded_len),
                        int(compressed_past.hidden_dim),
                        int(compressed_past.group_size),
                        int(compressed_past.outlier_k),
                        int(attn_module.num_heads),
                        int(attn_module.num_key_value_heads),
                        int(attn_module.head_dim),
                        int(wk_group_size),
                        float(1.0),  # OPT query_states already include attention scaling.
                        int(coeff_backend_code),
                    ),
                )
                scores, timing_dict = score_result
                self._record_m4_grouped_coeff_breakdown(timing_dict)
            elif coeff_backend_name == "reference":
                if not hasattr(ext, "score_ds_int4_wk_asym_no_rope_coeff_int2"):
                    raise RuntimeError(
                        "[M4CNoRoPE] Extension function score_ds_int4_wk_asym_no_rope_coeff_int2 is missing. "
                        "Please rebuild grouped_asym_int2_outlier CUDA extension."
                    )
                scores = self._run_profiled_cuda_call(
                    self._m4_kernel_event_pairs,
                    lambda: ext.score_ds_int4_wk_asym_no_rope_coeff_int2(
                        payloads,
                        token_starts,
                        token_lens,
                        q,
                        wk_q_packed,
                        wk_scale,
                        wk_min,
                        int(encoded_len),
                        int(compressed_past.hidden_dim),
                        int(compressed_past.group_size),
                        int(compressed_past.outlier_k),
                        int(attn_module.num_heads),
                        int(attn_module.num_key_value_heads),
                        int(attn_module.head_dim),
                        int(wk_group_size),
                        float(1.0),  # OPT query_states already include attention scaling.
                    ),
                )
            else:
                scores = self._run_profiled_cuda_call(
                    self._m4_kernel_event_pairs,
                    lambda: ext.score_ds_int4_wk_asym_no_rope_coeff_int2_backend(
                        payloads,
                        token_starts,
                        token_lens,
                        token_chunk_indices,
                        token_local_indices,
                        q,
                        wk_q_packed,
                        wk_scale,
                        wk_min,
                        int(encoded_len),
                        int(compressed_past.hidden_dim),
                        int(compressed_past.group_size),
                        int(compressed_past.outlier_k),
                        int(attn_module.num_heads),
                        int(attn_module.num_key_value_heads),
                        int(attn_module.head_dim),
                        int(wk_group_size),
                        float(1.0),  # OPT query_states already include attention scaling.
                        int(coeff_backend_code),
                    ),
                )
            self._m4_grouped_score_backend_coeff_int2_calls += 1
            self._m4_grouped_coeff_calls += 1
            if coeff_backend_name == "reference":
                self._m4_grouped_coeff_backend_reference_calls += 1
            elif coeff_backend_name == "body-split":
                self._m4_grouped_coeff_backend_body_split_calls += 1
            else:
                self._m4_grouped_coeff_backend_fast_k0_calls += 1
        else:
            score_call = lambda: ext.score_ds_int4_wk_asym_no_rope(
                payloads,
                token_starts,
                token_lens,
                q,
                wk_q_packed,
                wk_scale,
                wk_min,
                int(encoded_len),
                int(compressed_past.hidden_dim),
                int(compressed_past.group_size),
                int(compressed_past.outlier_k),
                int(attn_module.num_heads),
                int(attn_module.num_key_value_heads),
                int(attn_module.head_dim),
                int(wk_group_size),
                float(1.0),  # OPT query_states already include attention scaling.
            )
            self._m4_grouped_score_backend_dequant_calls += 1
            scores = self._run_profiled_cuda_call(
                self._m4_kernel_event_pairs,
                score_call,
            )

        # score += q @ b_k for each head on encoded tokens.
        k_proj = getattr(attn_module, "k_proj", None)
        k_bias = getattr(k_proj, "bias", None)
        if k_bias is not None:
            num_heads = int(attn_module.num_heads)
            num_kv_heads = int(attn_module.num_key_value_heads)
            head_dim = int(attn_module.head_dim)
            num_kv_groups = int(attn_module.num_key_value_groups)
            head_to_kv = (
                torch.arange(num_heads, device=device, dtype=torch.long)
                // max(1, num_kv_groups)
            )
            k_bias = k_bias.to(device=device, dtype=q.dtype)
            k_bias = k_bias.view(num_kv_heads, head_dim).index_select(0, head_to_kv)
            bias_term = (q * k_bias).sum(dim=-1).to(scores.dtype)  # [num_heads]
            scores = scores + bias_term.unsqueeze(-1)

        return scores, encoded_len

    def _m3_run_compressed_score_no_rope_fp16_wk(
        self,
        attn_module,
        compressed_past,
        query_states,
        target_dtype,
        batch_idx: int = 0,
    ):
        ext = load_grouped_asym_int2_cuda_module()

        if compressed_past is None:
            return None, 0

        if str(getattr(compressed_past, "codec_name", "")) != "grouped_asym_int2_outlier":
            return None, 0

        if query_states is None or query_states.dim() != 4:
            return None, 0

        if int(query_states.size(2)) != 1:
            return None, 0

        bsz = int(query_states.size(0))
        if batch_idx < 0 or batch_idx >= bsz:
            return None, 0
        if batch_idx >= len(compressed_past.chunks_by_batch):
            return None, 0

        chunks = compressed_past.chunks_by_batch[batch_idx]
        if not chunks:
            return None, 0

        encoded_len = max(int(c.token_start) + int(c.token_len) for c in chunks)
        if encoded_len <= 0:
            return None, 0

        group_size = getattr(compressed_past, "group_size", None)
        outlier_k = getattr(compressed_past, "outlier_k", None)
        if group_size is None or outlier_k is None:
            raise RuntimeError(
                "[M3CNoRoPE] grouped_asym_int2_outlier metadata is incomplete: "
                f"group_size={group_size}, outlier_k={outlier_k}."
            )

        device = query_states.device
        target_dtype = target_dtype or query_states.dtype
        hidden_dim = int(compressed_past.hidden_dim)
        num_kv_heads = int(attn_module.num_key_value_heads)
        head_dim = int(attn_module.head_dim)

        wk = self._m3_materialize_projection_weight(
            attn_module=attn_module,
            proj_name="k_proj",
            device=device,
            dtype=target_dtype,
        )
        wk_bias = self._m3_materialize_projection_bias(
            attn_module=attn_module,
            proj_name="k_proj",
            device=device,
            dtype=target_dtype,
        )

        expected_w_shape = (num_kv_heads * head_dim, hidden_dim)
        if tuple(wk.shape) != expected_w_shape:
            raise RuntimeError(
                f"[M3CNoRoPE] k_proj weight shape mismatch: {tuple(wk.shape)} != {expected_w_shape}."
            )

        coverage = torch.zeros(encoded_len, device=device, dtype=torch.bool)
        scores_encoded = torch.empty(
            (int(attn_module.num_heads), encoded_len),
            device=device,
            dtype=torch.float32,
        )

        for chunk in chunks:
            token_start = int(chunk.token_start)
            token_len = int(chunk.token_len)
            token_end = token_start + token_len
            if token_start < 0 or token_end > encoded_len:
                raise RuntimeError(
                    f"[M3CNoRoPE] invalid chunk span [{token_start}, {token_end}) for encoded_len={encoded_len}."
                )
            if token_len <= 0:
                continue

            payload = chunk.payload.to(device=device, non_blocking=True).contiguous()
            decoded_hidden = ext.decode(
                payload,
                int(token_len),
                int(hidden_dim),
                int(group_size),
                int(outlier_k),
            )
            if decoded_hidden.dim() != 2 or int(decoded_hidden.size(1)) != hidden_dim:
                raise RuntimeError(
                    "[M3CNoRoPE] decoded hidden shape mismatch: "
                    f"got {tuple(decoded_hidden.shape)}, expected (*, {hidden_dim})."
                )
            if int(decoded_hidden.size(0)) != token_len:
                decoded_hidden = decoded_hidden[:token_len]

            k_chunk = torch._C._nn.linear(
                decoded_hidden.to(dtype=target_dtype),
                wk,
                wk_bias,
            )
            k_chunk = (
                k_chunk
                .view(token_len, num_kv_heads, head_dim)
                .permute(1, 0, 2)
                .unsqueeze(0)
                .contiguous()
            )
            k_chunk = self._repeat_kv_like_llama(k_chunk, attn_module.num_key_value_groups)

            scores_chunk = torch.matmul(
                query_states[batch_idx : batch_idx + 1],
                k_chunk.transpose(2, 3),
            )[0, :, 0, :].float()

            scores_encoded[:, token_start:token_end] = scores_chunk[:, :token_len]
            coverage[token_start:token_end] = True

        if not bool(torch.all(coverage).item()):
            raise RuntimeError(
                "[M3CNoRoPE] encoded coverage has holes; compressed chunks do not cover [0, encoded_len). "
                f"encoded_len={encoded_len}."
            )

        return scores_encoded, encoded_len

    def _maybe_prepare_decode_attention_block_rescue_w4a2(
        self,
        attn_module,
        compressed_past,
        query_states,
        query_states_ref=None,
        query_states_source: str = "query_projection_direct",
        query_states_ref_source: str = "query_projection_reference",
        key_states=None,
        value_states=None,
        h_gpu_past=None,
        attention_mask=None,
        kv_seq_len=0,
        past_len=0,
        position_ids=None,
        positional_policy: str = "none",
        rope_apply_fn=None,
        project_past_kv_fn=None,
        compute_dtype=None,
        output_attentions=False,
    ):
        if not self._block_rescue_w4a2_enabled():
            return None
        if output_attentions:
            return None
        if compressed_past is None:
            return None
        if str(getattr(compressed_past, "codec_name", "")) != BLOCK_RESCUE_W4A2_CODEC_NAME:
            return None
        if query_states is None or query_states.dim() != 4:
            return None
        if int(query_states.size(2)) != 1:
            return None

        layer_idx = int(attn_module.layer_idx)
        if layer_idx > self._block_rescue_w4a2_max_layer():
            return None

        no_fallback = os.environ.get("HS_M3C_NO_FALLBACK", "0") == "1"
        strict = self._block_rescue_w4a2_strict_enabled()

        if self._requires_rope_block_w4a2_path(attn_module, positional_policy):
            return self._maybe_prepare_decode_attention_block_rescue_w4a2_rope(
                attn_module=attn_module,
                compressed_past=compressed_past,
                query_states=query_states,
                query_states_ref=query_states_ref,
                query_states_source=query_states_source,
                query_states_ref_source=query_states_ref_source,
                key_states=key_states,
                value_states=value_states,
                h_gpu_past=h_gpu_past,
                attention_mask=attention_mask,
                kv_seq_len=kv_seq_len,
                past_len=past_len,
                position_ids=position_ids,
                positional_policy=positional_policy,
                rope_apply_fn=rope_apply_fn,
                project_past_kv_fn=project_past_kv_fn,
                compute_dtype=compute_dtype,
                output_attentions=output_attentions,
            )

        if positional_policy != "none":
            error = NotImplementedError(
                "[BlockW4A2] block_rescue_w4a2 currently supports OPT/no-RoPE only; "
                f"positional_policy={positional_policy!r} is not implemented."
            )
            if no_fallback or strict:
                raise error
            if self._block_rescue_w4a2_verbose_enabled():
                print(f"{error}", flush=True)
            self._decode_backend_stats["block_w4a2_fallback_count"] += 1
            return None

        if not self._is_opt_no_rope_attention_module(attn_module):
            error = NotImplementedError(
                "[BlockW4A2] block_rescue_w4a2 is wired only for OPT no-RoPE attention modules in this pass; "
                f"module={attn_module.__class__.__module__}.{attn_module.__class__.__name__}."
            )
            if no_fallback or strict:
                raise error
            if self._block_rescue_w4a2_verbose_enabled():
                print(f"{error}", flush=True)
            self._decode_backend_stats["block_w4a2_fallback_count"] += 1
            return None
        
        native_staging_scope_active = False
        native_staging_scope = None

        try:
            ext = self._load_block_w4a2_cuda_ext()
            if ext is None:
                raise RuntimeError("Failed to load block_rescue_w4a2 CUDA extension.")
            for fn_name in ("score_wk_int4_no_rope", "encoded_value_wv_int4"):
                if not hasattr(ext, fn_name):
                    raise RuntimeError(
                        f"[BlockW4A2] Extension function {fn_name} is missing. "
                        "Please rebuild the block_rescue_w4a2 CUDA extension."
                    )

            device = query_states.device
            bsz = int(query_states.size(0))
            num_heads = int(attn_module.num_heads)
            num_kv_heads = int(attn_module.num_key_value_heads)
            head_dim = int(attn_module.head_dim)
            target_dtype = compute_dtype or value_states.dtype

            wk_desc = self._get_block_rescue_w4a2_projection_descriptor(
                attn_module=attn_module,
                proj_name="k_proj",
                device=device,
            )
            if wk_desc is None:
                raise RuntimeError("[BlockW4A2] failed to extract DeepSpeed INT4 k_proj descriptor")
            wk_q_packed, wk_scale, wk_min, wk_group_size, wk_qsum = wk_desc

            wv_desc = self._get_block_rescue_w4a2_projection_descriptor(
                attn_module=attn_module,
                proj_name="v_proj",
                device=device,
            )
            if wv_desc is None:
                raise RuntimeError("[BlockW4A2] failed to extract DeepSpeed INT4 v_proj descriptor")
            wv_q_packed, wv_scale, wv_min, wv_group_size, wv_qsum = wv_desc

            cold_score_backend_name = self._block_rescue_w4a2_cold_score_backend()
            cold_score_compare_enabled = self._block_rescue_w4a2_cold_score_compare_enabled()
            hot_int4_integer_dot_debug_enabled = bool(
                self._block_rescue_w4a2_hot_int4_integer_dot_debug_enabled()
            )
            hot_int4_integer_dot_tensor_ab_enabled = bool(
                self._block_rescue_w4a2_hot_int4_integer_dot_tensor_ab_enabled()
            )
            wk_reordered_desc = None
            if (
                cold_score_backend_name == "dp4a"
                or cold_score_compare_enabled
                or hot_int4_integer_dot_debug_enabled
                or hot_int4_integer_dot_tensor_ab_enabled
            ):
                wk_reordered_desc = self._get_block_rescue_w4a2_reordered_projection_descriptor(
                    attn_module=attn_module,
                    proj_name="k_proj",
                    device=device,
                )

            if cold_score_backend_name == "dp4a" and (
                int(wk_group_size) != 64 or wk_reordered_desc is None
            ):
                if self._block_rescue_w4a2_verbose_enabled():
                    print(
                        "[BlockW4A2] cold score dp4a backend is unavailable; falling back to reference score backend. "
                        f"wk_group_size={wk_group_size}, reordered_ready={wk_reordered_desc is not None}",
                        flush=True,
                    )
                cold_score_backend_name = "reference"

            if wk_reordered_desc is None:
                wk_q_packed_reordered = wk_q_packed
                wk_scale_reordered = wk_scale
                wk_min_reordered = wk_min
                wk_qsum_reordered = wk_qsum
            else:
                (
                    wk_q_packed_reordered,
                    wk_scale_reordered,
                    wk_min_reordered,
                    wk_qsum_reordered,
                ) = wk_reordered_desc

            selected_cold_score_backend_name = cold_score_backend_name
            selected_hot_score_backend_name = self._block_rescue_w4a2_hot_score_backend()
            score_head_tile_requested = (
                selected_cold_score_backend_name == "coeff-int2-head-tile"
                or selected_hot_score_backend_name == "head-tile"
            )
            score_breakdown_enabled = bool(
                self._block_rescue_w4a2_score_breakdown_enabled()
                and hasattr(ext, "score_wk_int4_no_rope_profiled")
            )
            value_breakdown_enabled = bool(
                self._block_rescue_w4a2_value_breakdown_enabled()
                and hasattr(ext, "encoded_value_wv_int4_profiled")
            )
            value_wv_backend_name = self._block_rescue_w4a2_value_wv_backend()
            value_wv_backend_code = 1 if value_wv_backend_name == "parallel" else 0
            value_weighted_backend_name = self._block_rescue_w4a2_value_weighted_backend()
            value_weighted_backend_code = {"reference": 0, "block": 1, "block-optimized": 2}[value_weighted_backend_name]
            value_weighted_head_group = int(self._block_rescue_w4a2_value_weighted_head_group())
            legacy_native_staging_enabled = bool(self._block_rescue_w4a2_legacy_native_staging_enabled())
            rescue_approx_enabled = bool(self._block_rescue_w4a2_rescue_approx_enabled())
            hot_backend_name = self._block_rescue_w4a2_hot_backend()
            hot_backend_code = int(self._block_rescue_w4a2_hot_backend_code())
            score_head_tile_heads_per_cta = int(self._block_rescue_w4a2_score_heads_per_cta())
            score_head_tile_compare_enabled = bool(self._block_rescue_w4a2_score_head_tile_compare_enabled())
            score_head_tile_active = False
            score_head_tile_fallback_reason = None

            cold_score_backend_name = selected_cold_score_backend_name
            hot_score_backend_name = selected_hot_score_backend_name
            if score_head_tile_requested:
                valid_cold_for_head_tile = selected_cold_score_backend_name in (
                    "coeff-int2-native-tile",
                    "coeff-int2-head-tile",
                )
                valid_hot_for_head_tile = selected_hot_score_backend_name in (
                    "native-tile",
                    "head-tile",
                )

                if not (valid_cold_for_head_tile and valid_hot_for_head_tile):
                    score_head_tile_fallback_reason = (
                        "backend_pair_mismatch:"
                        f"cold={selected_cold_score_backend_name},hot={selected_hot_score_backend_name}"
                    )
                elif not self._block_rescue_w4a2_arena_path_enabled():
                    score_head_tile_fallback_reason = "arena_path_disabled"
                elif legacy_native_staging_enabled:
                    score_head_tile_fallback_reason = "legacy_native_staging_enabled"
                elif score_head_tile_heads_per_cta not in (1, 2, 4, 8):
                    score_head_tile_fallback_reason = f"invalid_heads_per_cta={score_head_tile_heads_per_cta}"
                else:
                    score_head_tile_active = True

                if not score_head_tile_active:
                    self._block_rescue_w4a2_score_head_tile_fallback_calls += 1
                    hs_profiler.set_value(
                        "block_w4a2_score_head_tile_last_fallback_reason",
                        str(score_head_tile_fallback_reason or "unknown"),
                    )
                    if self._block_rescue_w4a2_verbose_enabled():
                        print(
                            "[BlockW4A2ScoreHeadTile] "
                            f"fallback_to_native_tile layer={layer_idx}, past_len={past_len}, bsz={bsz}, "
                            f"reason={score_head_tile_fallback_reason or 'unknown'}",
                            flush=True,
                        )
                    cold_score_backend_name = "coeff-int2-native-tile"
                    hot_score_backend_name = "native-tile"

            backend_name_to_code = {
                "reference": 0,
                "dp4a": 1,
                "coeff-int2": 2,
                "coeff-int2-native-tile": 3,
                "coeff-int2-head-tile": 4,
            }
            cold_score_backend_code = backend_name_to_code[cold_score_backend_name]
            hot_score_backend_code = {"compact": 0, "native-tile": 1, "head-tile": 2}[hot_score_backend_name]
            hot_score_compare_enabled = bool(self._block_rescue_w4a2_hot_score_compare_enabled())
            dp4a_score_available = bool(wk_reordered_desc is not None and int(wk_group_size) == 64)
            if score_head_tile_active:
                compare_backend_name = "coeff-int2-native-tile"
            elif cold_score_backend_name == "dp4a":
                compare_backend_name = "reference"
            elif cold_score_backend_name == "coeff-int2-native-tile":
                compare_backend_name = "coeff-int2"
            elif cold_score_backend_name == "coeff-int2":
                compare_backend_name = "dp4a" if dp4a_score_available else "reference"
            else:
                compare_backend_name = "dp4a" if dp4a_score_available else "coeff-int2"
            score_compare_available = bool(compare_backend_name != cold_score_backend_name)
            score_native_staging_required = legacy_native_staging_enabled and (
                cold_score_backend_name == "coeff-int2-native-tile"
                or hot_score_backend_name == "native-tile"
            )
            value_native_staging_required = legacy_native_staging_enabled and value_weighted_backend_name == "block-optimized"
            compact_native_tile_selected = (
                cold_score_backend_name in ("coeff-int2-native-tile", "coeff-int2-head-tile")
                or hot_score_backend_name in ("native-tile", "head-tile")
                or value_weighted_backend_name == "block-optimized"
            )
            self._block_w4a2_compact_native_tile_enabled = int(compact_native_tile_selected and not legacy_native_staging_enabled)
            if self._block_rescue_w4a2_verbose_enabled():
                print(
                    "[BlockW4A2] score backend configuration: "
                    f"selected={selected_cold_score_backend_name}, backend_code={cold_score_backend_code}, "
                    f"effective={cold_score_backend_name}, "
                    f"compare_enabled={cold_score_compare_enabled}, compare_backend={compare_backend_name}, "
                    f"hot_selected={selected_hot_score_backend_name}, hot_backend_code={hot_score_backend_code}, "
                    f"hot_effective={hot_score_backend_name}, hot_compare_enabled={hot_score_compare_enabled}, "
                    f"score_head_tile_requested={int(score_head_tile_requested)}, "
                    f"score_head_tile_active={int(score_head_tile_active)}, "
                    f"score_head_tile_heads_per_cta={score_head_tile_heads_per_cta}, "
                    f"score_head_tile_fallback_reason={score_head_tile_fallback_reason or 'none'}, "
                    f"legacy_native_staging_enabled={legacy_native_staging_enabled}, "
                    f"compact_native_tile_selected={compact_native_tile_selected}, "
                    f"native_tile_staging_required={score_native_staging_required or value_native_staging_required}, "
                    f"native_staging_cache_mode={self._block_rescue_w4a2_native_staging_cache_mode()}",
                    flush=True,
                )
            codec_name = str(getattr(compressed_past, "codec_name", ""))

            if score_native_staging_required or value_native_staging_required:
                self._begin_block_rescue_w4a2_native_staging_scope()
                native_staging_scope_active = True
                if self._block_rescue_w4a2_native_staging_cache_mode() == "window":
                    self._schedule_block_rescue_w4a2_native_staging_prefetch(
                        current_layer_idx=layer_idx,
                        device=device,
                    )

            metadata_by_batch = []
            q_by_batch = []
            for batch_idx in range(bsz):
                metadata = self._get_or_build_block_rescue_w4a2_batch_metadata(
                    compressed_past=compressed_past,
                    batch_idx=batch_idx,
                    device=device,
                )
                if metadata is None:
                    return None
                metadata_by_batch.append(metadata)
                q_by_batch.append(query_states[batch_idx, :, 0, :].to(torch.float16).contiguous())

            encoded_lens = [int(metadata.encoded_len) for metadata in metadata_by_batch]
            if not encoded_lens or len(set(encoded_lens)) != 1:
                raise RuntimeError(
                    "[BlockW4A2] non-uniform encoded lengths across batch are not supported yet: "
                    f"{encoded_lens}"
                )

            encoded_len = int(encoded_lens[0])
            if encoded_len > past_len:
                raise RuntimeError(
                    f"[BlockW4A2] encoded_len exceeds past_len: {encoded_len} > {past_len}."
                )

            opt_batch_score_compare_enabled = bool(self._block_rescue_w4a2_opt_batch_score_compare_enabled())
            opt_batch_score_requested = bool(
                bsz > 1
                and self._block_rescue_w4a2_opt_batch_score_enabled()
                and not score_head_tile_requested
            )

            def _run_single_batch_opt_score(
                *,
                metadata,
                q: torch.Tensor,
                count_kernel_call: bool,
                enable_compare_side_effects: bool,
                batch_idx: int = -1,
            ) -> torch.Tensor:
                active_heads_per_cta = int(score_head_tile_heads_per_cta if score_head_tile_active else 1)
                score_extra_kwargs = {
                    "hot_score_backend": int(hot_score_backend_code),
                    "cold_q2": torch.empty((0,), device=metadata.payload_view.arena.device, dtype=torch.uint8),
                    "cold_scale": torch.empty((0,), device=metadata.payload_view.arena.device, dtype=torch.float16),
                    "cold_min": torch.empty((0,), device=metadata.payload_view.arena.device, dtype=torch.float16),
                    "hot_q4": torch.empty((0,), device=metadata.payload_view.arena.device, dtype=torch.uint8),
                    "hot_scale": torch.empty((0,), device=metadata.payload_view.arena.device, dtype=torch.float16),
                    "hot_min": torch.empty((0,), device=metadata.payload_view.arena.device, dtype=torch.float16),
                    "hot_dim_block_ids": torch.empty((0,), device=metadata.payload_view.arena.device, dtype=torch.int32),
                }
                native_staging = None
                if score_native_staging_required:
                    if self._block_rescue_w4a2_native_staging_prefetch_enabled():
                        self._maybe_prefetch_block_rescue_w4a2_native_staging(metadata)
                    native_staging = self._get_or_build_block_rescue_w4a2_native_staging(metadata)
                    if native_staging is None:
                        raise RuntimeError(
                            "[BlockW4A2] failed to build native staging for score-time native tile backend."
                        )
                    if cold_score_backend_name == "coeff-int2-native-tile":
                        score_extra_kwargs.update({
                            "cold_q2": native_staging.cold_q2,
                            "cold_scale": native_staging.cold_scale,
                            "cold_min": native_staging.cold_min,
                        })
                    if hot_score_backend_name == "native-tile":
                        score_extra_kwargs.update({
                            "hot_q4": native_staging.hot_q4,
                            "hot_scale": native_staging.hot_scale,
                            "hot_min": native_staging.hot_min,
                            "hot_dim_block_ids": native_staging.hot_dim_block_ids,
                        })

                def _score_call(*, cold_backend_code: int, hot_backend_code_arg: int, heads_per_cta_arg: int):
                    return ext.score_wk_int4_no_rope(
                        metadata.payload_view.arena,
                        metadata.payload_offsets,
                        metadata.payload_lengths,
                        metadata.token_chunk_indices,
                        metadata.token_local_indices,
                        metadata.rescue_indices_offsets,
                        metadata.rescue_values_offsets,
                        metadata.int4_scale_offsets,
                        metadata.int4_min_offsets,
                        metadata.int4_payload_offsets,
                        metadata.int2_scale_offsets,
                        metadata.int2_min_offsets,
                        metadata.int2_payload_offsets,
                        metadata.int4_block_ordinals,
                        metadata.int2_block_ordinals,
                        q,
                        wk_q_packed,
                        wk_scale,
                        wk_min,
                        wk_qsum,
                        wk_q_packed_reordered,
                        wk_scale_reordered,
                        wk_min_reordered,
                        wk_qsum_reordered,
                        int(metadata.hidden_dim),
                        int(metadata.chunk_tokens),
                        int(metadata.outlier_k),
                        int(metadata.encoded_len),
                        int(num_heads),
                        int(num_kv_heads),
                        int(head_dim),
                        int(wk_group_size),
                        int(cold_backend_code),
                        float(1.0),
                        score_extra_kwargs["cold_q2"],
                        score_extra_kwargs["cold_scale"],
                        score_extra_kwargs["cold_min"],
                        hot_score_backend=int(hot_backend_code_arg),
                        hot_q4=score_extra_kwargs["hot_q4"],
                        hot_scale=score_extra_kwargs["hot_scale"],
                        hot_min=score_extra_kwargs["hot_min"],
                        hot_dim_block_ids=score_extra_kwargs["hot_dim_block_ids"],
                        heads_per_cta=int(heads_per_cta_arg),
                    )

                def _score_call_profiled(*, cold_backend_code: int, hot_backend_code_arg: int, heads_per_cta_arg: int):
                    return ext.score_wk_int4_no_rope_profiled(
                        metadata.payload_view.arena,
                        metadata.payload_offsets,
                        metadata.payload_lengths,
                        metadata.token_chunk_indices,
                        metadata.token_local_indices,
                        metadata.rescue_indices_offsets,
                        metadata.rescue_values_offsets,
                        metadata.int4_scale_offsets,
                        metadata.int4_min_offsets,
                        metadata.int4_payload_offsets,
                        metadata.int2_scale_offsets,
                        metadata.int2_min_offsets,
                        metadata.int2_payload_offsets,
                        metadata.int4_block_ordinals,
                        metadata.int2_block_ordinals,
                        q,
                        wk_q_packed,
                        wk_scale,
                        wk_min,
                        wk_qsum,
                        wk_q_packed_reordered,
                        wk_scale_reordered,
                        wk_min_reordered,
                        wk_qsum_reordered,
                        int(metadata.hidden_dim),
                        int(metadata.chunk_tokens),
                        int(metadata.outlier_k),
                        int(metadata.encoded_len),
                        int(num_heads),
                        int(num_kv_heads),
                        int(head_dim),
                        int(wk_group_size),
                        int(cold_backend_code),
                        float(1.0),
                        score_extra_kwargs["cold_q2"],
                        score_extra_kwargs["cold_scale"],
                        score_extra_kwargs["cold_min"],
                        hot_score_backend=int(hot_backend_code_arg),
                        hot_q4=score_extra_kwargs["hot_q4"],
                        hot_scale=score_extra_kwargs["hot_scale"],
                        hot_min=score_extra_kwargs["hot_min"],
                        hot_dim_block_ids=score_extra_kwargs["hot_dim_block_ids"],
                        heads_per_cta=int(heads_per_cta_arg),
                    )

                if count_kernel_call:
                    score_runner = lambda: (
                        _score_call_profiled(
                            cold_backend_code=int(cold_score_backend_code),
                            hot_backend_code_arg=int(hot_score_backend_code),
                            heads_per_cta_arg=active_heads_per_cta,
                        )
                        if score_breakdown_enabled
                        else _score_call(
                            cold_backend_code=int(cold_score_backend_code),
                            hot_backend_code_arg=int(hot_score_backend_code),
                            heads_per_cta_arg=active_heads_per_cta,
                        )
                    )
                    if score_head_tile_active:
                        score_result = self._run_profiled_cuda_call_multi(
                            [
                                self._block_rescue_w4a2_score_kernel_event_pairs,
                                self._block_rescue_w4a2_score_head_tile_event_pairs,
                            ],
                            score_runner,
                        )
                    else:
                        score_result = self._run_profiled_cuda_call(
                            self._block_rescue_w4a2_score_kernel_event_pairs,
                            score_runner,
                        )
                    if score_breakdown_enabled:
                        scores_b, timing_dict = score_result
                        self._record_block_rescue_w4a2_score_breakdown(timing_dict)
                    else:
                        scores_b = score_result
                    self._block_rescue_w4a2_score_calls += 1
                    if score_head_tile_active:
                        self._block_rescue_w4a2_score_head_tile_calls += 1

                        if cold_score_backend_name == "coeff-int2-head-tile":
                            self._block_rescue_w4a2_score_head_tile_cold_calls += 1

                        if hot_score_backend_name == "head-tile":
                            self._block_rescue_w4a2_score_head_tile_hot_calls += 1

                        # head-tile route uses split hot/rescue handling when hot=head-tile.
                        # For cold-only + hot=native-tile, rescue is still split because native-tile hot path
                        # also uses hot_scores + rescue_scores.
                        if hot_score_backend_name in ("native-tile", "head-tile"):
                            self._block_rescue_w4a2_score_head_tile_rescue_old_calls += 1

                        self._block_rescue_w4a2_score_head_tile_heads_per_cta = int(active_heads_per_cta)
                        self._block_w4a2_compact_native_tile_kernel_calls += 1
                    elif score_native_staging_required:
                        self._block_w4a2_legacy_native_staging_kernel_calls += 1
                    elif cold_score_backend_name == "coeff-int2-native-tile" or hot_score_backend_name == "native-tile":
                        self._block_w4a2_compact_native_tile_kernel_calls += 1
                else:
                    scores_b = _score_call(
                        cold_backend_code=int(cold_score_backend_code),
                        hot_backend_code_arg=int(hot_score_backend_code),
                        heads_per_cta_arg=active_heads_per_cta,
                    )

                if enable_compare_side_effects and cold_score_compare_enabled and score_compare_available:
                    compare_backend_code = backend_name_to_code[compare_backend_name]
                    scores_compare = _score_call(
                        cold_backend_code=int(compare_backend_code),
                        hot_backend_code_arg=int(hot_score_backend_code),
                        heads_per_cta_arg=active_heads_per_cta,
                    )
                    if cold_score_backend_name == "reference":
                        self._compare_block_rescue_w4a2_score_tensor(
                            scores_new=scores_compare,
                            scores_ref=scores_b,
                            layer_idx=layer_idx,
                            past_len=past_len,
                            codec_name=codec_name,
                            backend_name=compare_backend_name,
                        )
                    else:
                        self._compare_block_rescue_w4a2_score_tensor(
                            scores_new=scores_b,
                            scores_ref=scores_compare,
                            layer_idx=layer_idx,
                            past_len=past_len,
                            codec_name=codec_name,
                            backend_name=cold_score_backend_name,
                        )
                if enable_compare_side_effects and hot_score_backend_name == "native-tile" and hot_score_compare_enabled:
                    hidden_coeffs_compare = ext.project_query_wk_hidden(
                        q,
                        wk_q_packed,
                        wk_scale,
                        wk_min,
                        int(metadata.hidden_dim),
                        int(num_heads),
                        int(num_kv_heads),
                        int(head_dim),
                        int(wk_group_size),
                    )
                    if native_staging is not None:
                        hot_scores_native = ext.score_hot_from_native_hidden_coeffs_int4(
                            score_extra_kwargs["hot_q4"],
                            score_extra_kwargs["hot_scale"],
                            score_extra_kwargs["hot_min"],
                            score_extra_kwargs["hot_dim_block_ids"],
                            hidden_coeffs_compare,
                            int(metadata.hidden_dim),
                            int(metadata.encoded_len),
                            int(num_heads),
                            int(native_staging.hot_k),
                        )
                    else:
                        hot_scores_native = ext.scores_hot_from_compact_native_tile_hidden_coeffs_int4(
                            metadata.payload_view.arena,
                            metadata.payload_offsets,
                            metadata.payload_lengths,
                            metadata.token_chunk_indices,
                            metadata.token_local_indices,
                            metadata.rescue_indices_offsets,
                            metadata.rescue_values_offsets,
                            metadata.int4_scale_offsets,
                            metadata.int4_min_offsets,
                            metadata.int4_payload_offsets,
                            metadata.int2_scale_offsets,
                            metadata.int2_min_offsets,
                            metadata.int2_payload_offsets,
                            metadata.int4_block_ordinals,
                            metadata.int2_block_ordinals,
                            hidden_coeffs_compare,
                            int(metadata.hidden_dim),
                            int(metadata.chunk_tokens),
                            int(metadata.outlier_k),
                            int(metadata.encoded_len),
                        )
                    hot_scores_compact = ext.scores_hot_from_hidden_coeffs(
                        metadata.payload_view.arena,
                        metadata.payload_offsets,
                        metadata.payload_lengths,
                        metadata.token_chunk_indices,
                        metadata.token_local_indices,
                        metadata.rescue_indices_offsets,
                        metadata.rescue_values_offsets,
                        metadata.int4_scale_offsets,
                        metadata.int4_min_offsets,
                        metadata.int4_payload_offsets,
                        metadata.int2_scale_offsets,
                        metadata.int2_min_offsets,
                        metadata.int2_payload_offsets,
                        metadata.int4_block_ordinals,
                        metadata.int2_block_ordinals,
                        hidden_coeffs_compare,
                        int(metadata.hidden_dim),
                        int(metadata.chunk_tokens),
                        int(metadata.outlier_k),
                        int(metadata.encoded_len),
                    )
                    self._compare_block_rescue_w4a2_hot_score_tensor(
                        hot_scores_new=hot_scores_native,
                        hot_scores_ref=hot_scores_compact,
                        layer_idx=layer_idx,
                        codec_name=codec_name,
                        backend_name=hot_score_backend_name,
                    )
                if enable_compare_side_effects and hot_int4_integer_dot_debug_enabled:
                    try:
                        debug_result = debug_block_w4a2_hot_int4_integer_dot_compare(
                            metadata=metadata,
                            wk_q_packed_reordered=wk_q_packed_reordered,
                            wk_scale_reordered=wk_scale_reordered,
                            wk_min_reordered=wk_min_reordered,
                            layer_idx=int(layer_idx),
                            sample=int(self._block_rescue_w4a2_hot_int4_integer_dot_debug_sample()),
                            atol=float(self._block_rescue_w4a2_hot_int4_integer_dot_debug_atol()),
                            rtol=float(self._block_rescue_w4a2_hot_int4_integer_dot_debug_rtol()),
                        )
                    except Exception as exc:  # pragma: no cover - debug-only safety net
                        debug_result = {
                            "performed": False,
                            "reason": f"exception: {exc}",
                        }
                    printed = int(getattr(self, "_block_w4a2_hot_int4_integer_dot_debug_print_count", 0))
                    max_print = int(self._block_rescue_w4a2_hot_int4_integer_dot_debug_max_print())
                    if printed < max_print:
                        print(format_hot_int4_integer_dot_debug_summary(debug_result), flush=True)
                        self._block_w4a2_hot_int4_integer_dot_debug_print_count = printed + 1

                if enable_compare_side_effects and hot_int4_integer_dot_tensor_ab_enabled:
                    try:
                        hidden_coeffs_tensor_ab = ext.project_query_wk_hidden(
                            q,
                            wk_q_packed,
                            wk_scale,
                            wk_min,
                            int(metadata.hidden_dim),
                            int(num_heads),
                            int(num_kv_heads),
                            int(head_dim),
                            int(wk_group_size),
                        )
                        hot_scores_a_tensor_ab = ext.scores_hot_from_hidden_coeffs(
                            metadata.payload_view.arena,
                            metadata.payload_offsets,
                            metadata.payload_lengths,
                            metadata.token_chunk_indices,
                            metadata.token_local_indices,
                            metadata.rescue_indices_offsets,
                            metadata.rescue_values_offsets,
                            metadata.int4_scale_offsets,
                            metadata.int4_min_offsets,
                            metadata.int4_payload_offsets,
                            metadata.int2_scale_offsets,
                            metadata.int2_min_offsets,
                            metadata.int2_payload_offsets,
                            metadata.int4_block_ordinals,
                            metadata.int2_block_ordinals,
                            hidden_coeffs_tensor_ab,
                            int(metadata.hidden_dim),
                            int(metadata.chunk_tokens),
                            int(metadata.outlier_k),
                            int(metadata.encoded_len),
                        )
                        tensor_ab_result = debug_block_w4a2_hot_int4_integer_dot_tensor_ab_compare(
                            metadata=metadata,
                            q=q,
                            wk_q_packed_reordered=wk_q_packed_reordered,
                            wk_scale_reordered=wk_scale_reordered,
                            wk_min_reordered=wk_min_reordered,
                            hot_scores_a=hot_scores_a_tensor_ab,
                            layer_idx=int(layer_idx),
                            batch_idx=int(batch_idx),
                            sample_tokens=int(self._block_rescue_w4a2_hot_int4_integer_dot_tensor_ab_sample_tokens()),
                            sample_heads=int(self._block_rescue_w4a2_hot_int4_integer_dot_tensor_ab_sample_heads()),
                            atol=float(self._block_rescue_w4a2_hot_int4_integer_dot_tensor_ab_atol()),
                            rtol=float(self._block_rescue_w4a2_hot_int4_integer_dot_tensor_ab_rtol()),
                            backend=str(self._block_rescue_w4a2_hot_int4_integer_dot_tensor_ab_backend()),
                            cuda_ext=ext,
                        )
                    except Exception as exc:  # pragma: no cover - debug-only safety net
                        tensor_ab_result = {
                            "performed": False,
                            "reason": f"exception: {exc}",
                        }
                    printed = int(getattr(self, "_block_w4a2_hot_int4_integer_dot_tensor_ab_print_count", 0))
                    max_print = int(self._block_rescue_w4a2_hot_int4_integer_dot_tensor_ab_max_print())
                    if printed < max_print:
                        print(format_hot_int4_integer_dot_tensor_ab_summary(tensor_ab_result), flush=True)
                        self._block_w4a2_hot_int4_integer_dot_tensor_ab_print_count = printed + 1

                if enable_compare_side_effects and score_head_tile_active and score_head_tile_compare_enabled:
                    scores_head_tile_ref = _score_call(
                        cold_backend_code=int(backend_name_to_code["coeff-int2-native-tile"]),
                        hot_backend_code_arg=1,
                        heads_per_cta_arg=1,
                    )
                    self._compare_block_rescue_w4a2_score_head_tile_tensor(
                        scores_new=scores_b,
                        scores_ref=scores_head_tile_ref,
                        layer_idx=layer_idx,
                        past_len=past_len,
                        codec_name=codec_name,
                        heads_per_cta=active_heads_per_cta,
                    )

                return scores_b

            batch_score_inputs = None
            batch_score_fallback_reason = None
            use_opt_batch_score = False
            if opt_batch_score_requested:
                if not hasattr(ext, "score_wk_int4_no_rope_batch"):
                    batch_score_fallback_reason = "missing_batched_extension"
                elif not self._block_rescue_w4a2_arena_path_enabled():
                    batch_score_fallback_reason = "arena_path_disabled"
                elif cold_score_backend_name != "coeff-int2-native-tile":
                    batch_score_fallback_reason = f"cold_backend={cold_score_backend_name}"
                elif hot_score_backend_name != "native-tile":
                    batch_score_fallback_reason = f"hot_backend={hot_score_backend_name}"
                elif legacy_native_staging_enabled or score_native_staging_required:
                    batch_score_fallback_reason = "legacy_native_staging_enabled"
                elif score_breakdown_enabled:
                    batch_score_fallback_reason = "score_breakdown_enabled"
                elif cold_score_compare_enabled or hot_score_compare_enabled:
                    batch_score_fallback_reason = "score_compare_enabled"
                elif hot_int4_integer_dot_tensor_ab_enabled:
                    batch_score_fallback_reason = "hot_int4_integer_dot_tensor_ab_debug_enabled"
                elif (self._block_rescue_w4a2_compare_enabled() or self._block_rescue_w4a2_strict_enabled()) and not opt_batch_score_compare_enabled:
                    batch_score_fallback_reason = "global_compare_or_strict_enabled"
                else:
                    batch_score_inputs, batch_score_fallback_reason = self._try_build_block_rescue_w4a2_opt_batch_score_inputs(
                        metadata_by_batch
                    )
                    use_opt_batch_score = batch_score_inputs is not None

            if opt_batch_score_requested and not use_opt_batch_score:
                self._block_rescue_w4a2_opt_batch_score_fallback_calls += 1
                hs_profiler.set_value(
                    "block_w4a2_opt_batch_score_last_fallback_reason",
                    str(batch_score_fallback_reason or "unknown"),
                )
                if self._block_rescue_w4a2_verbose_enabled():
                    print(
                        "[BlockW4A2OptBatchScore] "
                        f"fallback_to_per_batch layer={layer_idx}, past_len={past_len}, bsz={bsz}, "
                        f"reason={batch_score_fallback_reason or 'unknown'}",
                        flush=True,
                    )

            if use_opt_batch_score:
                batch_score_extra_kwargs = {
                    "hot_score_backend": int(hot_score_backend_code),
                    "cold_q2": torch.empty((0,), device=batch_score_inputs.payload_arena.device, dtype=torch.uint8),
                    "cold_scale": torch.empty((0,), device=batch_score_inputs.payload_arena.device, dtype=torch.float16),
                    "cold_min": torch.empty((0,), device=batch_score_inputs.payload_arena.device, dtype=torch.float16),
                    "hot_q4": torch.empty((0,), device=batch_score_inputs.payload_arena.device, dtype=torch.uint8),
                    "hot_scale": torch.empty((0,), device=batch_score_inputs.payload_arena.device, dtype=torch.float16),
                    "hot_min": torch.empty((0,), device=batch_score_inputs.payload_arena.device, dtype=torch.float16),
                    "hot_dim_block_ids": torch.empty((0,), device=batch_score_inputs.payload_arena.device, dtype=torch.int32),
                }
                q_batch = query_states[:, :, 0, :].to(torch.float16).contiguous()
                scores_encoded_raw = self._run_profiled_cuda_call_multi(
                    [
                        self._block_rescue_w4a2_score_kernel_event_pairs,
                        self._block_rescue_w4a2_opt_batch_score_event_pairs,
                    ],
                    lambda: ext.score_wk_int4_no_rope_batch(
                        batch_score_inputs.payload_arena,
                        batch_score_inputs.payload_offsets,
                        batch_score_inputs.payload_lengths,
                        batch_score_inputs.token_chunk_indices,
                        batch_score_inputs.token_local_indices,
                        batch_score_inputs.rescue_indices_offsets,
                        batch_score_inputs.rescue_values_offsets,
                        batch_score_inputs.int4_scale_offsets,
                        batch_score_inputs.int4_min_offsets,
                        batch_score_inputs.int4_payload_offsets,
                        batch_score_inputs.int2_scale_offsets,
                        batch_score_inputs.int2_min_offsets,
                        batch_score_inputs.int2_payload_offsets,
                        batch_score_inputs.int4_block_ordinals,
                        batch_score_inputs.int2_block_ordinals,
                        q_batch,
                        wk_q_packed,
                        wk_scale,
                        wk_min,
                        wk_qsum,
                        wk_q_packed_reordered,
                        wk_scale_reordered,
                        wk_min_reordered,
                        wk_qsum_reordered,
                        int(batch_score_inputs.hidden_dim),
                        int(batch_score_inputs.chunk_tokens),
                        int(batch_score_inputs.outlier_k),
                        int(batch_score_inputs.encoded_len),
                        int(num_heads),
                        int(num_kv_heads),
                        int(head_dim),
                        int(wk_group_size),
                        int(cold_score_backend_code),
                        float(1.0),
                        batch_score_extra_kwargs["cold_q2"],
                        batch_score_extra_kwargs["cold_scale"],
                        batch_score_extra_kwargs["cold_min"],
                        hot_score_backend=batch_score_extra_kwargs["hot_score_backend"],
                        hot_q4=batch_score_extra_kwargs["hot_q4"],
                        hot_scale=batch_score_extra_kwargs["hot_scale"],
                        hot_min=batch_score_extra_kwargs["hot_min"],
                        hot_dim_block_ids=batch_score_extra_kwargs["hot_dim_block_ids"],
                    ),
                )
                self._block_rescue_w4a2_score_calls += 1
                self._block_rescue_w4a2_opt_batch_score_calls += 1
                self._block_rescue_w4a2_opt_batch_score_bsz_sum += int(bsz)
                self._block_w4a2_compact_native_tile_kernel_calls += 1
                self._block_w4a2_compact_native_tile_temp_bytes = max(
                    self._block_w4a2_compact_native_tile_temp_bytes,
                    int(getattr(batch_score_inputs, "payload_arena_temp_bytes", 0) or 0),
                )

                if opt_batch_score_compare_enabled:
                    scores_encoded_ref = torch.stack(
                        [
                            _run_single_batch_opt_score(
                                metadata=metadata,
                                q=q,
                                count_kernel_call=False,
                                enable_compare_side_effects=False,
                                batch_idx=batch_idx,
                            )
                            for batch_idx, (metadata, q) in enumerate(zip(metadata_by_batch, q_by_batch))
                        ],
                        dim=0,
                    ).contiguous()
                    self._compare_block_rescue_w4a2_opt_batch_score_tensor(
                        scores_new=scores_encoded_raw,
                        scores_ref=scores_encoded_ref,
                        layer_idx=layer_idx,
                        past_len=past_len,
                        codec_name=codec_name,
                    )

                scores_encoded = self._add_opt_no_rope_k_bias_to_scores_batch(attn_module, q_batch, scores_encoded_raw)
            else:
                per_batch_scores = []
                for batch_idx, (metadata, q) in enumerate(zip(metadata_by_batch, q_by_batch)):
                    scores_b = _run_single_batch_opt_score(
                        metadata=metadata,
                        q=q,
                        count_kernel_call=True,
                        enable_compare_side_effects=True,
                        batch_idx=batch_idx,
                    )
                    scores_b = self._add_opt_no_rope_k_bias_to_scores(attn_module, q, scores_b)
                    per_batch_scores.append(scores_b)

                scores_encoded = torch.stack(per_batch_scores, dim=0).contiguous()
            v_tail, k_tail = self._run_profiled_cuda_call(
                self._tail_kv_projection_event_pairs,
                lambda: self._m5_project_v_tail_and_k_tail(
                    attn_module=attn_module,
                    h_gpu_past=h_gpu_past,
                    past_len=past_len,
                    encoded_len=encoded_len,
                    target_dtype=target_dtype,
                    compressed_past=compressed_past,
                ),
            )

            tail_len = past_len - encoded_len
            if tail_len > 0:
                k_tail_rep = self._repeat_kv_like_llama(
                    k_tail,
                    attn_module.num_key_value_groups,
                )
                scores_tail = torch.matmul(
                    query_states,
                    k_tail_rep.transpose(2, 3),
                )[:, :, 0, :].float()
                scores_past = torch.cat([scores_encoded.float(), scores_tail.float()], dim=-1)
            else:
                scores_past = scores_encoded.float()

            current_k = self._repeat_kv_like_llama(
                key_states,
                attn_module.num_key_value_groups,
            )
            scores_current = torch.matmul(
                query_states,
                current_k.transpose(2, 3),
            )[:, :, 0, :].float()

            scores_full = torch.cat([scores_past, scores_current], dim=-1).view(bsz, num_heads, 1, kv_seq_len)
            if attention_mask is not None:
                scores_full = scores_full + attention_mask.float()

            attn_weights = self._run_profiled_cuda_call(
                self._block_rescue_w4a2_softmax_event_pairs,
                lambda: self._run_profiled_cuda_call(
                    self._softmax_event_pairs,
                    lambda: torch.softmax(scores_full, dim=-1, dtype=torch.float32),
                ),
            ).to(query_states.dtype)

            per_batch_outputs = []
            for batch_idx in range(bsz):
                metadata = metadata_by_batch[batch_idx]
                alpha = attn_weights[batch_idx, :, 0, :encoded_len].float().contiguous()
                value_extra_kwargs = {
                    "cold_q2": torch.empty((0,), device=metadata.payload_view.arena.device, dtype=torch.uint8),
                    "cold_scale": torch.empty((0,), device=metadata.payload_view.arena.device, dtype=torch.float16),
                    "cold_min": torch.empty((0,), device=metadata.payload_view.arena.device, dtype=torch.float16),
                    "hot_q4": torch.empty((0,), device=metadata.payload_view.arena.device, dtype=torch.uint8),
                    "hot_scale": torch.empty((0,), device=metadata.payload_view.arena.device, dtype=torch.float16),
                    "hot_min": torch.empty((0,), device=metadata.payload_view.arena.device, dtype=torch.float16),
                    "hot_dim_block_ids": torch.empty((0,), device=metadata.payload_view.arena.device, dtype=torch.int32),
                    "hot_slot_by_dim_block": torch.empty((0,), device=metadata.payload_view.arena.device, dtype=torch.int32),
                    "hot_group_offsets": torch.empty((0,), device=metadata.payload_view.arena.device, dtype=torch.int32),
                    "hot_group_entries": torch.empty((0,), device=metadata.payload_view.arena.device, dtype=torch.int32),
                    "hot_active_dim_block_ids": torch.empty((0,), device=metadata.payload_view.arena.device, dtype=torch.int32),
                    "rescue_dims": torch.empty((0,), device=metadata.payload_view.arena.device, dtype=torch.int32),
                    "rescue_values": torch.empty((0,), device=metadata.payload_view.arena.device, dtype=torch.float16),
                    "head_group": int(value_weighted_head_group),
                    "rescue_approx": bool(rescue_approx_enabled),
                    "cold_nosync": bool(self._block_rescue_w4a2_cold_nosync_enabled()),
                    "hot_no_atomic": bool(hot_backend_name == "dense-no-atomic"),
                    "hot_backend_code": int(hot_backend_code),
                }
                native_staging = None
                if value_weighted_backend_name == "block-optimized" and legacy_native_staging_enabled:
                    if not score_native_staging_required and self._block_rescue_w4a2_native_staging_prefetch_enabled():
                        self._maybe_prefetch_block_rescue_w4a2_native_staging(metadata)
                    native_staging = self._get_or_build_block_rescue_w4a2_native_staging(metadata)
                    if native_staging is None:
                        raise RuntimeError("[BlockW4A2] failed to build native staging for block-optimized backend.")
                    self._record_block_rescue_w4a2_hot_backend_profile(native_staging, hot_backend_name)
                    value_extra_kwargs = {
                        "cold_q2": native_staging.cold_q2,
                        "cold_scale": native_staging.cold_scale,
                        "cold_min": native_staging.cold_min,
                        "hot_q4": native_staging.hot_q4,
                        "hot_scale": native_staging.hot_scale,
                        "hot_min": native_staging.hot_min,
                        "hot_dim_block_ids": native_staging.hot_dim_block_ids,
                        "hot_slot_by_dim_block": native_staging.hot_slot_by_dim_block,
                        "hot_group_offsets": native_staging.hot_group_offsets,
                        "hot_group_entries": native_staging.hot_group_entries,
                        "hot_active_dim_block_ids": native_staging.hot_active_dim_block_ids,
                        "rescue_dims": native_staging.rescue_dims,
                        "rescue_values": native_staging.rescue_values,
                        "head_group": int(value_weighted_head_group),
                        "rescue_approx": bool(rescue_approx_enabled),
                        "cold_nosync": bool(self._block_rescue_w4a2_cold_nosync_enabled()),
                        "hot_no_atomic": bool(hot_backend_name == "dense-no-atomic"),
                        "hot_backend_code": int(hot_backend_code),
                    }
                    if self._block_rescue_w4a2_verbose_enabled():
                        logger.info(f"[block-optimized] head_group={int(value_weighted_head_group)}")
                        logger.info("[block-optimized] legacy native staging enabled")
                        logger.info(f"[block-optimized] rescue mode={'approx_value' if rescue_approx_enabled else 'exact_body_delta'}")
                        logger.info(f"[block-optimized] cold kernel={'nosync' if value_extra_kwargs['cold_nosync'] else 'sync'}")
                        logger.info(f"[block-optimized] hot kernel={hot_backend_name}")
                        logger.info(f"[block-optimized] rescue_k={int(native_staging.rescue_k)}")
                        logger.info(f"[block-optimized] seq_token_blocks={int(native_staging.seq_token_blocks)}")
                        logger.info(f"[block-optimized] num_dim_blocks={int(native_staging.num_dim_blocks)}")
                elif value_weighted_backend_name == "block-optimized" and self._block_rescue_w4a2_verbose_enabled():
                    logger.info(f"[block-optimized] head_group={int(value_weighted_head_group)}")
                    logger.info("[block-optimized] compact native tile enabled")
                    logger.info(f"[block-optimized] rescue mode={'approx_value' if rescue_approx_enabled else 'exact_body_delta'}")
                    logger.info(f"[block-optimized] cold kernel={'nosync' if value_extra_kwargs['cold_nosync'] else 'sync'}")
                    logger.info(f"[block-optimized] hot kernel={hot_backend_name}")

                if self._block_rescue_w4a2_compare_enabled() and value_weighted_backend_name == "block-optimized":
                    weighted_hidden_reference = ext.weighted_hidden_sum(
                        metadata.payload_view.arena,
                        metadata.payload_offsets,
                        metadata.payload_lengths,
                        metadata.token_chunk_indices,
                        metadata.token_local_indices,
                        metadata.rescue_indices_offsets,
                        metadata.rescue_values_offsets,
                        metadata.int4_scale_offsets,
                        metadata.int4_min_offsets,
                        metadata.int4_payload_offsets,
                        metadata.int2_scale_offsets,
                        metadata.int2_min_offsets,
                        metadata.int2_payload_offsets,
                        metadata.int4_block_ordinals,
                        metadata.int2_block_ordinals,
                        alpha,
                        int(metadata.hidden_dim),
                        int(metadata.chunk_tokens),
                        int(metadata.outlier_k),
                        int(metadata.encoded_len),
                        value_weighted_backend=0,
                        **value_extra_kwargs,
                    )
                    weighted_hidden_new = ext.weighted_hidden_sum(
                        metadata.payload_view.arena,
                        metadata.payload_offsets,
                        metadata.payload_lengths,
                        metadata.token_chunk_indices,
                        metadata.token_local_indices,
                        metadata.rescue_indices_offsets,
                        metadata.rescue_values_offsets,
                        metadata.int4_scale_offsets,
                        metadata.int4_min_offsets,
                        metadata.int4_payload_offsets,
                        metadata.int2_scale_offsets,
                        metadata.int2_min_offsets,
                        metadata.int2_payload_offsets,
                        metadata.int4_block_ordinals,
                        metadata.int2_block_ordinals,
                        alpha,
                        int(metadata.hidden_dim),
                        int(metadata.chunk_tokens),
                        int(metadata.outlier_k),
                        int(metadata.encoded_len),
                        value_weighted_backend=int(value_weighted_backend_code),
                        **value_extra_kwargs,
                    )
                    weighted_hidden_diff = (weighted_hidden_new.float() - weighted_hidden_reference.float()).abs()
                    weighted_hidden_mean = float(weighted_hidden_diff.mean().item())
                    weighted_hidden_max = float(weighted_hidden_diff.max().item())
                    weighted_hidden_ref_mean = float(weighted_hidden_reference.float().abs().mean().item())
                    weighted_hidden_rel = float(weighted_hidden_mean / max(weighted_hidden_ref_mean, 1e-8))
                    logger.info(
                        f"[BlockW4A2ValueCompare] backend=block-optimized max_abs={weighted_hidden_max:.6e} "
                        f"mean_abs={weighted_hidden_mean:.6e} rel={weighted_hidden_rel:.6e}"
                    )

                def _value_call():
                    return ext.encoded_value_wv_int4(
                        metadata.payload_view.arena,
                        metadata.payload_offsets,
                        metadata.payload_lengths,
                        metadata.token_chunk_indices,
                        metadata.token_local_indices,
                        metadata.rescue_indices_offsets,
                        metadata.rescue_values_offsets,
                        metadata.int4_scale_offsets,
                        metadata.int4_min_offsets,
                        metadata.int4_payload_offsets,
                        metadata.int2_scale_offsets,
                        metadata.int2_min_offsets,
                        metadata.int2_payload_offsets,
                        metadata.int4_block_ordinals,
                        metadata.int2_block_ordinals,
                        alpha,
                        wv_q_packed,
                        wv_scale,
                        wv_min,
                        wv_qsum,
                        int(metadata.hidden_dim),
                        int(metadata.chunk_tokens),
                        int(metadata.outlier_k),
                        int(metadata.encoded_len),
                        int(num_heads),
                        int(num_kv_heads),
                        int(head_dim),
                        int(wv_group_size),
                        value_wv_backend=int(value_wv_backend_code),
                        value_weighted_backend=int(value_weighted_backend_code),
                        **value_extra_kwargs,
                    )

                def _value_call_profiled():
                    return ext.encoded_value_wv_int4_profiled(
                        metadata.payload_view.arena,
                        metadata.payload_offsets,
                        metadata.payload_lengths,
                        metadata.token_chunk_indices,
                        metadata.token_local_indices,
                        metadata.rescue_indices_offsets,
                        metadata.rescue_values_offsets,
                        metadata.int4_scale_offsets,
                        metadata.int4_min_offsets,
                        metadata.int4_payload_offsets,
                        metadata.int2_scale_offsets,
                        metadata.int2_min_offsets,
                        metadata.int2_payload_offsets,
                        metadata.int4_block_ordinals,
                        metadata.int2_block_ordinals,
                        alpha,
                        wv_q_packed,
                        wv_scale,
                        wv_min,
                        wv_qsum,
                        int(metadata.hidden_dim),
                        int(metadata.chunk_tokens),
                        int(metadata.outlier_k),
                        int(metadata.encoded_len),
                        int(num_heads),
                        int(num_kv_heads),
                        int(head_dim),
                        int(wv_group_size),
                        value_wv_backend=int(value_wv_backend_code),
                        value_weighted_backend=int(value_weighted_backend_code),
                        **value_extra_kwargs,
                    )

                value_result = self._run_profiled_cuda_call(
                    self._block_rescue_w4a2_value_kernel_event_pairs,
                    lambda: _value_call_profiled() if value_breakdown_enabled else _value_call(),
                )
                if value_breakdown_enabled:
                    encoded_out, value_timing_dict = value_result
                    self._record_block_rescue_w4a2_value_breakdown(value_timing_dict)
                else:
                    encoded_out = value_result
                self._block_rescue_w4a2_value_calls += 1
                if value_wv_backend_name == "parallel":
                    self._block_rescue_w4a2_value_wv_backend_parallel_calls += 1
                else:
                    self._block_rescue_w4a2_value_wv_backend_reference_calls += 1
                if value_weighted_backend_name == "block":
                    self._block_rescue_w4a2_value_weighted_backend_block_calls += 1
                elif value_weighted_backend_name == "block-optimized":
                    self._block_rescue_w4a2_value_weighted_backend_block_optimized_calls += 1
                else:
                    self._block_rescue_w4a2_value_weighted_backend_reference_calls += 1
                encoded_out = self._add_opt_v_bias_to_encoded_output(attn_module, alpha, encoded_out)
                encoded_out = encoded_out.to(dtype=target_dtype).view(1, num_heads, 1, head_dim)

                tail_current_v = torch.cat(
                    [v_tail[batch_idx : batch_idx + 1], value_states[batch_idx : batch_idx + 1]],
                    dim=2,
                )
                tail_current_v = self._repeat_kv_like_llama(
                    tail_current_v,
                    attn_module.num_key_value_groups,
                )
                tail_current_weights = attn_weights[batch_idx : batch_idx + 1, :, :, encoded_len:]
                if int(tail_current_weights.size(-1)) != int(tail_current_v.size(2)):
                    raise RuntimeError(
                        "[BlockW4A2] tail/current length mismatch: "
                        f"weights={int(tail_current_weights.size(-1))}, v={int(tail_current_v.size(2))}"
                    )
                tail_current_out = self._run_profiled_cuda_call(
                    self._tail_current_matmul_event_pairs,
                    lambda: torch.matmul(tail_current_weights, tail_current_v),
                )
                per_batch_outputs.append(encoded_out + tail_current_out)

            attn_output = torch.cat(per_batch_outputs, dim=0)

            if self._block_rescue_w4a2_compare_enabled():
                self._compare_block_rescue_w4a2_attn_output(
                    attn_module=attn_module,
                    query_states=query_states,
                    key_states=key_states,
                    value_states=value_states,
                    h_gpu_past=h_gpu_past,
                    past_len=past_len,
                    attention_mask=attention_mask,
                    attn_output=attn_output,
                    target_dtype=target_dtype,
                    project_past_kv_fn=project_past_kv_fn,
                    codec_name=str(getattr(compressed_past, "codec_name", "")),
                    layer_idx=layer_idx,
                )

            if self._block_rescue_w4a2_verbose_enabled():
                print(
                    "[BlockW4A2] "
                    f"layer={layer_idx}, past_len={past_len}, encoded_len={encoded_len}, "
                    f"tail_len={tail_len}, kv_seq_len={kv_seq_len}, "
                    f"attn_output_shape={tuple(attn_output.shape)}",
                    flush=True,
                )

            if native_staging_scope_active:
                self._end_block_rescue_w4a2_native_staging_scope(current_layer_idx=layer_idx)
                native_staging_scope_active = False
            self._decode_backend_stats["block_w4a2_calls"] += 1
            return HSAttentionRecomputeState(
                attn_output=attn_output,
                kv_seq_len=kv_seq_len,
            )
        except Exception as exc:
            if native_staging_scope_active:
                self._end_block_rescue_w4a2_native_staging_scope(current_layer_idx=layer_idx)
                native_staging_scope_active = False
            self._decode_backend_stats["block_w4a2_fallback_count"] += 1
            if self._block_rescue_w4a2_verbose_enabled() or no_fallback or strict:
                print(
                    "[BlockW4A2] ERROR: falling back to rebuild path: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
            if no_fallback or strict:
                raise
            return None

    @staticmethod
    def _llama_rotate_half(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        x1 = x[..., :half]
        x2 = x[..., half:]
        return torch.cat((-x2, x1), dim=-1)

    def _apply_llama_rope_positions(
        self,
        states: torch.Tensor,
        cos_2d: torch.Tensor,
        sin_2d: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> torch.Tensor:
        if position_ids is None:
            raise RuntimeError("[BlockW4A2RoPE] position_ids are required for RoPE application.")
        if position_ids.dim() != 2:
            raise RuntimeError(
                "[BlockW4A2RoPE] position_ids must be [batch, seq_len], "
                f"got {tuple(position_ids.shape)}."
            )
        if int(position_ids.size(0)) != int(states.size(0)) or int(position_ids.size(1)) != int(states.size(2)):
            raise RuntimeError(
                "[BlockW4A2RoPE] position_ids shape does not match states: "
                f"position_ids={tuple(position_ids.shape)}, states={tuple(states.shape)}."
            )
        pos = position_ids.to(device=states.device, dtype=torch.long)
        if pos.numel() > 0 and int(pos.max().item()) >= int(cos_2d.size(0)):
            raise RuntimeError(
                "[BlockW4A2RoPE] RoPE cache is shorter than requested positions: "
                f"max_position={int(pos.max().item())}, cache_len={int(cos_2d.size(0))}."
            )
        cos = cos_2d.to(device=states.device, dtype=states.dtype)[pos].unsqueeze(1)
        sin = sin_2d.to(device=states.device, dtype=states.dtype)[pos].unsqueeze(1)
        return states * cos + self._llama_rotate_half(states) * sin

    def _llama_relative_rope_query_positions(
        self,
        q_raw: torch.Tensor,
        cos_2d: torch.Tensor,
        sin_2d: torch.Tensor,
        token_positions: torch.Tensor,
        current_position_ids: torch.Tensor,
    ) -> torch.Tensor:
        if q_raw.dim() != 2:
            raise RuntimeError(f"[BlockW4A2RoPE] q_raw must be [num_heads, head_dim], got {tuple(q_raw.shape)}.")
        token_pos = token_positions.to(device=q_raw.device, dtype=torch.long).reshape(-1)
        current_pos = current_position_ids.to(device=q_raw.device, dtype=torch.long).reshape(-1)
        if current_pos.numel() != 1:
            raise RuntimeError(
                "[BlockW4A2RoPE] current_position_ids must contain exactly one decode position for relative RoPE."
            )
        if token_pos.numel() > 0 and int(token_pos.max().item()) >= int(cos_2d.size(0)):
            raise RuntimeError(
                "[BlockW4A2RoPE] token_positions exceed cached RoPE range for relative RoPE computation."
            )
        if int(current_pos.max().item()) >= int(cos_2d.size(0)):
            raise RuntimeError(
                "[BlockW4A2RoPE] current_position_ids exceed cached RoPE range for relative RoPE computation."
            )
        cos_t = cos_2d.to(device=q_raw.device, dtype=q_raw.dtype)[token_pos]
        sin_t = sin_2d.to(device=q_raw.device, dtype=q_raw.dtype)[token_pos]
        cos_p = cos_2d.to(device=q_raw.device, dtype=q_raw.dtype)[current_pos[0]].view(1, -1)
        sin_p = sin_2d.to(device=q_raw.device, dtype=q_raw.dtype)[current_pos[0]].view(1, -1)
        cos_delta = cos_p * cos_t + sin_p * sin_t
        sin_delta = sin_p * cos_t - cos_p * sin_t
        q_rot = self._llama_rotate_half(q_raw)
        return q_raw.unsqueeze(0) * cos_delta.unsqueeze(1) + q_rot.unsqueeze(0) * sin_delta.unsqueeze(1)

    @staticmethod
    def _dequantize_block_rescue_w4a2_ds_int4_projection(
        q_packed: torch.Tensor,
        q_scale: torch.Tensor,
        q_min: torch.Tensor,
        group_size: int,
    ) -> torch.Tensor:
        if q_packed.dtype != torch.uint8 or q_packed.dim() != 2:
            raise RuntimeError("[BlockW4A2RoPE] q_packed must be a [out_dim, hidden_dim/2] uint8 tensor.")
        if q_scale.dim() != 2 or q_min.dim() != 2 or tuple(q_scale.shape) != tuple(q_min.shape):
            raise RuntimeError("[BlockW4A2RoPE] q_scale and q_min must be [out_dim, num_groups] tensors.")
        out_dim = int(q_packed.size(0))
        hidden_dim = int(q_packed.size(1)) * 2
        num_groups = int(q_scale.size(1))
        if int(q_scale.size(0)) != out_dim:
            raise RuntimeError("[BlockW4A2RoPE] q_scale/q_min out_dim mismatch for DS INT4 dequantization.")
        if group_size <= 0 or hidden_dim != num_groups * int(group_size):
            raise RuntimeError(
                "[BlockW4A2RoPE] invalid DS INT4 descriptor layout for dequantization: "
                f"hidden_dim={hidden_dim}, num_groups={num_groups}, group_size={group_size}."
            )
        q_hi = torch.bitwise_right_shift(q_packed, 4).to(torch.float32)
        q_lo = torch.bitwise_and(q_packed, 0x0F).to(torch.float32)
        q = torch.stack((q_hi, q_lo), dim=-1).reshape(out_dim, hidden_dim)
        scale = q_scale.to(dtype=torch.float32).repeat_interleave(int(group_size), dim=1)
        min_val = q_min.to(dtype=torch.float32).repeat_interleave(int(group_size), dim=1)
        return q / scale + min_val

    def _maybe_validate_block_rescue_w4a2_rope_coeff_algebra(
        self,
        *,
        compressed_past,
        batch_idx: int,
        layer_idx: int,
        q_raw: torch.Tensor,
        wk_q_packed: torch.Tensor,
        wk_scale: torch.Tensor,
        wk_min: torch.Tensor,
        wk_group_size: int,
        token_positions: torch.Tensor,
        current_position_ids: torch.Tensor,
        cos_2d: torch.Tensor,
        sin_2d: torch.Tensor,
        encoded_len: int,
        num_heads: int,
        num_key_value_heads: int,
        num_key_value_groups: int,
        head_dim: int,
        device,
        strict: bool,
    ) -> None:
        if not self._block_rescue_w4a2_rope_coeff_algebra_validate_enabled():
            return
        if self._block_w4a2_rope_coeff_algebra_validate_done:
            return
        if int(encoded_len) <= 0:
            return

        encoded_hidden, decoded_len = self._decode_block_rescue_w4a2_encoded_hidden_batch(
            compressed_past=compressed_past,
            batch_idx=int(batch_idx),
            layer_idx=int(layer_idx),
            device=device,
            dtype=torch.float32,
        )
        if int(decoded_len) != int(encoded_len):
            raise RuntimeError(
                "[BlockW4A2RoPE] rope-coeff algebra validation encoded_len mismatch: "
                f"decoded_len={decoded_len}, encoded_len={encoded_len}."
            )

        q_raw_f = q_raw.to(device=device, dtype=torch.float32).contiguous()
        encoded_hidden = encoded_hidden[:encoded_len].to(device=device, dtype=torch.float32).contiguous()
        wk_weight = self._dequantize_block_rescue_w4a2_ds_int4_projection(
            wk_q_packed,
            wk_scale,
            wk_min,
            int(wk_group_size),
        )
        hidden_dim = int(encoded_hidden.size(1))
        wk_by_kv = wk_weight.view(int(num_key_value_heads), int(head_dim), hidden_dim).contiguous()

        q_rope = self._apply_llama_rope_positions(
            q_raw_f.view(1, int(num_heads), 1, int(head_dim)),
            cos_2d.to(device=device, dtype=torch.float32),
            sin_2d.to(device=device, dtype=torch.float32),
            current_position_ids.view(1, 1).to(device=device, dtype=torch.long),
        )
        k_raw = torch.einsum("tm,kdm->tkd", encoded_hidden, wk_by_kv)
        k_rope = self._apply_llama_rope_positions(
            k_raw.permute(1, 0, 2).contiguous().unsqueeze(0),
            cos_2d.to(device=device, dtype=torch.float32),
            sin_2d.to(device=device, dtype=torch.float32),
            token_positions.view(1, -1).to(device=device, dtype=torch.long),
        )
        k_rope = self._repeat_kv_like_llama(k_rope, int(num_key_value_groups))
        score_a = torch.matmul(q_rope.float(), k_rope.float().transpose(2, 3))[:, :, 0, :].float()[0]

        head_to_kv = (
            torch.arange(int(num_heads), device=device, dtype=torch.long)
            // max(1, int(num_key_value_groups))
        )
        wk_by_head = wk_by_kv.index_select(0, head_to_kv).contiguous()
        relative_q = self._llama_relative_rope_query_positions(
            q_raw_f,
            cos_2d.to(device=device, dtype=torch.float32),
            sin_2d.to(device=device, dtype=torch.float32),
            token_positions.to(device=device, dtype=torch.long),
            current_position_ids.to(device=device, dtype=torch.long),
        )
        hidden_coeff = torch.einsum("thd,hdm->thm", relative_q, wk_by_head)
        score_b = torch.einsum("tm,thm->ht", encoded_hidden, hidden_coeff)

        atol = self._block_rescue_w4a2_compare_atol()
        rtol = self._block_rescue_w4a2_rope_coeff_compare_rtol()
        metrics = self._block_rescue_w4a2_tensor_diff_metrics(score_a, score_b)
        matches = (
            metrics["actual_nonfinite"] == 0
            and metrics["reference_nonfinite"] == 0
            and torch.allclose(score_a.float(), score_b.float(), atol=atol, rtol=rtol)
        )
        result = {
            "layer_idx": int(layer_idx),
            "batch_idx": int(batch_idx),
            "encoded_len": int(encoded_len),
            "num_heads": int(num_heads),
            "num_key_value_heads": int(num_key_value_heads),
            "head_dim": int(head_dim),
            "matched": int(matches),
            "atol": float(atol),
            "rtol": float(rtol),
            **metrics,
        }
        hs_profiler.set_value("block_w4a2_rope_last_coeff_algebra_validate", result)
        print(
            "[BlockW4A2RoPECoeffAlgebra] "
            f"layer={layer_idx}, batch={batch_idx}, encoded_len={encoded_len}, "
            f"num_heads={num_heads}, num_key_value_heads={num_key_value_heads}, head_dim={head_dim}, "
            f"matched={int(matches)}, max_abs_diff={metrics['max_abs']:.6e}, mean_abs_diff={metrics['mean_abs']:.6e}, "
            f"max_rel_diff={metrics['max_rel']:.6e}, atol={atol:.6e}, rtol={rtol:.6e}",
            flush=True,
        )
        self._block_w4a2_rope_coeff_algebra_validate_done = True
        if strict and not matches:
            raise RuntimeError(
                "[BlockW4A2RoPECoeffAlgebra] algebra validation mismatch exceeds tolerance "
                f"max_abs_diff={metrics['max_abs']:.6e}, max_rel_diff={metrics['max_rel']:.6e}, "
                f"atol={atol:.6e}, rtol={rtol:.6e}"
            )

    def _validate_block_rescue_w4a2_rope_positions(
        self,
        bsz: int,
        q_len: int,
        past_len: int,
        position_ids,
        device,
    ) -> torch.Tensor:
        if self.position_ids_history is None:
            raise RuntimeError("[BlockW4A2RoPE] position_ids_history is missing during decode.")
        expected_len = int(past_len) + int(q_len)
        if int(self.position_ids_history.size(0)) != int(bsz):
            raise RuntimeError(
                "[BlockW4A2RoPE] position_ids_history batch mismatch: "
                f"{int(self.position_ids_history.size(0))} != {int(bsz)}."
            )
        if int(self.position_ids_history.size(1)) < expected_len:
            raise RuntimeError(
                "[BlockW4A2RoPE] position_ids_history is shorter than decode positions: "
                f"{int(self.position_ids_history.size(1))} < {expected_len}."
            )
        history = self.position_ids_history[:, :expected_len].to(device=device, dtype=torch.long)
        if history.numel() > 0 and int(history.min().item()) < 0:
            raise RuntimeError("[BlockW4A2RoPE] position_ids_history contains negative positions.")
        if position_ids is None:
            raise RuntimeError("[BlockW4A2RoPE] position_ids must be provided during RoPE fused decode.")
        current = position_ids.to(device=device, dtype=torch.long)
        expected_current = history[:, int(past_len):expected_len]
        if tuple(current.shape) != tuple(expected_current.shape) or not torch.equal(current, expected_current):
            raise RuntimeError(
                "[BlockW4A2RoPE] current position_ids do not match position_ids_history: "
                f"got={current.tolist()}, expected={expected_current.tolist()}."
            )
        return history

    def _decode_block_rescue_w4a2_encoded_hidden_batch(
        self,
        compressed_past,
        batch_idx: int,
        layer_idx: int,
        device,
        dtype,
    ) -> tuple[torch.Tensor, int]:
        chunks = compressed_past.chunks_by_batch[batch_idx]
        hidden_dim = int(compressed_past.hidden_dim)
        if not chunks:
            return torch.empty((0, hidden_dim), device=device, dtype=dtype), 0
        encoded_len = max(int(chunk.token_start) + int(chunk.token_len) for chunk in chunks)
        if encoded_len < 0:
            raise RuntimeError(f"[BlockW4A2RoPE] invalid encoded_len={encoded_len}.")
        codec = getattr(self.store, "codec", None)
        if codec is None:
            raise RuntimeError("[BlockW4A2RoPE] HS store codec is unavailable for transient BlockW4A2 decode.")
        decoded_hidden = torch.empty((encoded_len, hidden_dim), device=device, dtype=dtype)
        coverage = torch.zeros((encoded_len,), device=device, dtype=torch.bool)
        for chunk in chunks:
            token_start = int(chunk.token_start)
            token_len = int(chunk.token_len)
            token_end = token_start + token_len
            if token_start < 0 or token_len < 0 or token_end > encoded_len:
                raise RuntimeError(
                    "[BlockW4A2RoPE] invalid compressed chunk span: "
                    f"[{token_start}, {token_end}) for encoded_len={encoded_len}."
                )
            if token_len == 0:
                continue
            payload = getattr(chunk, "payload", None)
            if payload is None:
                payload_arena = getattr(chunk, "payload_arena", None)
                if payload_arena is None:
                    raise RuntimeError("[BlockW4A2RoPE] compressed chunk has neither payload nor payload_arena.")
                payload = payload_arena.narrow(0, int(chunk.payload_offset), int(chunk.actual_bytes))
            payload = payload.to(device=device, non_blocking=True).contiguous()
            anchor = getattr(chunk, "anchor", None)
            if anchor is not None:
                anchor = anchor.to(device=device, non_blocking=True)
            decoded = codec.decode(
                payload,
                anchor,
                int(getattr(chunk, "source_layer_idx", layer_idx) or layer_idx),
                int(getattr(chunk, "global_block_id", 0) or 0),
            )
            if decoded.dim() != 2 or int(decoded.size(1)) != hidden_dim:
                raise RuntimeError(
                    "[BlockW4A2RoPE] decoded hidden shape mismatch: "
                    f"got {tuple(decoded.shape)}, expected (*, {hidden_dim})."
                )
            if int(decoded.size(0)) < token_len:
                raise RuntimeError(
                    "[BlockW4A2RoPE] decoded hidden chunk is shorter than token_len: "
                    f"{int(decoded.size(0))} < {token_len}."
                )
            decoded_hidden[token_start:token_end] = decoded[:token_len].to(dtype=dtype)
            coverage[token_start:token_end] = True
        if encoded_len > 0 and not bool(torch.all(coverage).item()):
            raise RuntimeError(
                "[BlockW4A2RoPE] encoded coverage has holes; compressed chunks do not cover [0, encoded_len). "
                f"encoded_len={encoded_len}."
            )
        return decoded_hidden, encoded_len

    def _build_block_rescue_w4a2_rope_past_hidden(
        self,
        compressed_past,
        h_gpu_past,
        bsz: int,
        past_len: int,
        layer_idx: int,
        device,
        dtype,
    ) -> tuple[torch.Tensor, int]:
        encoded_by_batch = []
        encoded_lens = []
        for batch_idx in range(bsz):
            hidden_b, encoded_len_b = self._decode_block_rescue_w4a2_encoded_hidden_batch(
                compressed_past=compressed_past,
                batch_idx=batch_idx,
                layer_idx=layer_idx,
                device=device,
                dtype=dtype,
            )
            encoded_by_batch.append(hidden_b)
            encoded_lens.append(int(encoded_len_b))
        if not encoded_lens:
            encoded_len = 0
        elif len(set(encoded_lens)) != 1:
            raise RuntimeError(
                "[BlockW4A2RoPE] non-uniform encoded lengths across batch are not supported yet: "
                f"{encoded_lens}."
            )
        else:
            encoded_len = int(encoded_lens[0])
        if encoded_len > int(past_len):
            raise RuntimeError(f"[BlockW4A2RoPE] encoded_len exceeds past_len: {encoded_len} > {past_len}.")
        if encoded_len > 0:
            encoded_hidden = torch.stack(encoded_by_batch, dim=0).contiguous()
        else:
            encoded_hidden = torch.empty(
                (bsz, 0, int(compressed_past.hidden_dim)),
                device=device,
                dtype=dtype,
            )
        tail_hidden = self._resolve_active_tail_hidden(
            h_gpu_past=h_gpu_past,
            compressed_past=compressed_past,
            past_len=past_len,
            encoded_len=encoded_len,
            stage_name="BlockW4A2RoPE",
        )
        if tail_hidden is None:
            return encoded_hidden, encoded_len
        return torch.cat([encoded_hidden, tail_hidden.to(device=device, dtype=dtype)], dim=1).contiguous(), encoded_len

    def _compute_llama_rope_attention_output(
        self,
        attn_module,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        k_past: torch.Tensor,
        v_past: torch.Tensor,
        position_history: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask,
        kv_seq_len: int,
        cos_2d: torch.Tensor,
        sin_2d: torch.Tensor,
    ) -> torch.Tensor:
        past_len = int(k_past.size(2))
        q_rope = self._apply_llama_rope_positions(query_states, cos_2d, sin_2d, position_ids)
        key_states_rope = self._apply_llama_rope_positions(key_states, cos_2d, sin_2d, position_ids)
        if past_len > 0:
            past_position_ids = position_history[:, :past_len]
            k_past = self._apply_llama_rope_positions(k_past, cos_2d, sin_2d, past_position_ids)
        full_k = torch.cat([k_past, key_states_rope], dim=2)
        full_v = torch.cat([v_past, value_states], dim=2)
        full_k = self._repeat_kv_like_llama(full_k, int(attn_module.num_key_value_groups))
        full_v = self._repeat_kv_like_llama(full_v, int(attn_module.num_key_value_groups))
        scores = torch.matmul(q_rope, full_k.transpose(2, 3)).float() / math.sqrt(float(attn_module.head_dim))
        if tuple(scores.shape) != (int(query_states.size(0)), int(attn_module.num_heads), int(query_states.size(2)), int(kv_seq_len)):
            raise RuntimeError(
                "[BlockW4A2RoPE] attention score shape mismatch: "
                f"got {tuple(scores.shape)}, expected "
                f"{(int(query_states.size(0)), int(attn_module.num_heads), int(query_states.size(2)), int(kv_seq_len))}."
            )
        if attention_mask is not None:
            scores = scores + attention_mask.float()
        attn_weights = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query_states.dtype)
        return torch.matmul(attn_weights, full_v)


    @staticmethod
    def _block_rescue_w4a2_compare_atol() -> float:
        return float(
            os.environ.get(
                "HS_BLOCK_W4A2_COMPARE_ATOL",
                os.environ.get("HS_M3C_COMPRESSED_SCORE_V_REBUILD_ATOL", "5e-2"),
            )
        )

    @staticmethod
    def _block_rescue_w4a2_tensor_diff_metrics(actual: torch.Tensor, reference: torch.Tensor) -> Dict[str, float]:
        if tuple(actual.shape) != tuple(reference.shape):
            raise RuntimeError(
                "[BlockW4A2Compare] tensor shape mismatch: "
                f"actual={tuple(actual.shape)}, reference={tuple(reference.shape)}."
            )
        actual_f = actual.float()
        reference_f = reference.float()
        diff = actual_f - reference_f
        abs_diff = diff.abs()
        return {
            "actual_nonfinite": int((~torch.isfinite(actual)).sum().item()),
            "reference_nonfinite": int((~torch.isfinite(reference)).sum().item()),
            "max_abs": float(abs_diff.max().item()) if abs_diff.numel() > 0 else 0.0,
            "mean_abs": float(abs_diff.mean().item()) if abs_diff.numel() > 0 else 0.0,
            "max_rel": float((abs_diff / reference_f.abs().clamp_min(1e-8)).max().item()) if abs_diff.numel() > 0 else 0.0,
            "relative_error": float(diff.norm().item() / max(float(reference_f.norm().item()), 1e-12)),
        }

    def _maybe_compare_block_rescue_w4a2_rope_q(
        self,
        *,
        layer_idx: int,
        query_states,
        query_states_ref,
        query_states_source: str,
        query_states_ref_source: str,
        softmax_scale: float,
    ) -> None:
        if not self._block_rescue_w4a2_rope_q_compare_enabled():
            return
        if query_states_ref is None:
            print(
                "[BlockW4A2RoPEQCompare] "
                f"layer={layer_idx}, source={query_states_source}, ref_source={query_states_ref_source}, "
                "skipped=no_reference_q",
                flush=True,
            )
            return
        metrics = self._block_rescue_w4a2_tensor_diff_metrics(query_states, query_states_ref)
        hs_profiler.set_value(
            "block_w4a2_rope_last_q_compare",
            {
                "layer_idx": int(layer_idx),
                "query_states_source": str(query_states_source),
                "query_states_ref_source": str(query_states_ref_source),
                "max_abs_error": metrics["max_abs"],
                "mean_abs_error": metrics["mean_abs"],
                "max_rel_error": metrics["max_rel"],
                "relative_error": metrics["relative_error"],
            },
        )
        print(
            "[BlockW4A2RoPEQCompare] "
            f"layer={layer_idx}, source={query_states_source}, ref_source={query_states_ref_source}, "
            f"fused_shape={tuple(query_states.shape)}, ref_shape={tuple(query_states_ref.shape)}, "
            f"layout=B,H,T,D, softmax_scale={float(softmax_scale):.6e}, "
            f"actual_nonfinite={metrics['actual_nonfinite']}, ref_nonfinite={metrics['reference_nonfinite']}, "
            f"max_abs_err={metrics['max_abs']:.6e}, mean_abs_err={metrics['mean_abs']:.6e}, "
            f"max_rel_err={metrics['max_rel']:.6e}, relative_error={metrics['relative_error']:.6e}",
            flush=True,
        )

    def _maybe_debug_block_rescue_w4a2_rope_layout_self_test(
        self,
        *,
        layer_idx: int,
        query_states,
        key_states,
        position_ids,
        cos,
        sin,
        cos_2d,
        sin_2d,
        rope_apply_fn,
        strict: bool,
    ) -> None:
        if not self._block_rescue_w4a2_rope_validate_enabled():
            return
        if self._block_w4a2_rope_layout_self_test_done or layer_idx != 0 or rope_apply_fn is None:
            return
        q_sample = query_states[:1, :1, :, :].contiguous()
        k_sample = key_states[:1, :1, :, :].contiguous()
        if q_sample.numel() == 0 or k_sample.numel() == 0:
            return
        q_ref, k_ref = rope_apply_fn(q_sample, k_sample, cos, sin, position_ids[:1])
        q_test = self._apply_llama_rope_positions(q_sample, cos_2d, sin_2d, position_ids[:1])
        k_test = self._apply_llama_rope_positions(k_sample, cos_2d, sin_2d, position_ids[:1])
        q_metrics = self._block_rescue_w4a2_tensor_diff_metrics(q_test, q_ref)
        k_metrics = self._block_rescue_w4a2_tensor_diff_metrics(k_test, k_ref)
        print(
            "[BlockW4A2RoPELayout] "
            f"layer={layer_idx}, layout=split-half, position_ids={position_ids[:1].tolist()}, "
            f"q_shape={tuple(q_sample.shape)}, k_shape={tuple(k_sample.shape)}, "
            f"cos_shape={tuple(cos.shape)}, sin_shape={tuple(sin.shape)}, "
            f"cos2d_shape={tuple(cos_2d.shape)}, sin2d_shape={tuple(sin_2d.shape)}, "
            f"q_max_abs_err={q_metrics['max_abs']:.6e}, k_max_abs_err={k_metrics['max_abs']:.6e}",
            flush=True,
        )
        max_abs = max(q_metrics["max_abs"], k_metrics["max_abs"])
        if strict and max_abs > self._block_rescue_w4a2_compare_atol():
            raise RuntimeError(
                "[BlockW4A2RoPELayout] self-test mismatch exceeds tolerance "
                f"max_abs_err={max_abs:.6e}, atol={self._block_rescue_w4a2_compare_atol():.6e}."
            )
        self._block_w4a2_rope_layout_self_test_done = True

    def _maybe_compare_block_rescue_w4a2_wk_layout(
        self,
        *,
        attn_module,
        wk_desc,
        wk_reordered_desc,
        device,
        layer_idx: int,
        strict: bool,
    ) -> None:
        if not self._block_rescue_w4a2_rope_validate_enabled():
            return
        if self._block_w4a2_wk_layout_compare_done or layer_idx != 0:
            return
        if wk_desc is None or wk_reordered_desc is None:
            return
        wk_q_packed, wk_scale, wk_min, _wk_group_size, _wk_qsum = wk_desc
        wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, _wk_qsum_reordered = wk_reordered_desc

        wk_q_packed_roundtrip = wk_q_packed_reordered.permute(0, 3, 1, 2).contiguous().view_as(wk_q_packed)
        wk_scale_roundtrip = wk_scale_reordered.permute(0, 2, 1).contiguous().view_as(wk_scale)
        wk_min_roundtrip = wk_min_reordered.permute(0, 2, 1).contiguous().view_as(wk_min)

        reorder_q_mismatch = int((wk_q_packed_roundtrip != wk_q_packed).sum().item())
        reorder_scale_max_abs = self._block_rescue_w4a2_tensor_diff_metrics(wk_scale_roundtrip, wk_scale)["max_abs"]
        reorder_min_max_abs = self._block_rescue_w4a2_tensor_diff_metrics(wk_min_roundtrip, wk_min)["max_abs"]

        base_q_mismatch = 0
        base_scale_max_abs = 0.0
        base_min_max_abs = 0.0
        deq_max_abs = 0.0
        deq_mean_abs = 0.0
        k_proj_weight = getattr(getattr(attn_module, "k_proj", None), "weight", None)
        if k_proj_weight is not None and hasattr(k_proj_weight, "deconcat"):
            q_view_raw, q_scale_raw, q_min_raw = k_proj_weight.deconcat(k_proj_weight)
            raw_q_packed = q_view_raw.contiguous().view(torch.uint8).view_as(wk_q_packed).to(
                device=device,
                dtype=torch.uint8,
                non_blocking=True,
            ).contiguous()
            raw_scale = q_scale_raw.contiguous().view_as(wk_scale).to(
                device=device,
                dtype=torch.float16,
                non_blocking=True,
            ).contiguous()
            raw_min = q_min_raw.contiguous().view_as(wk_min).to(
                device=device,
                dtype=torch.float16,
                non_blocking=True,
            ).contiguous()
            base_q_mismatch = int((raw_q_packed != wk_q_packed).sum().item())
            base_scale_max_abs = self._block_rescue_w4a2_tensor_diff_metrics(raw_scale, wk_scale)["max_abs"]
            base_min_max_abs = self._block_rescue_w4a2_tensor_diff_metrics(raw_min, wk_min)["max_abs"]
            if hasattr(k_proj_weight, "dequantizer"):
                wk_ref = self._m3_materialize_projection_weight(
                    attn_module=attn_module,
                    proj_name="k_proj",
                    device=device,
                    dtype=torch.float16,
                ).contiguous()
                wk_deq = k_proj_weight.dequantizer.dequantize(
                    q_view_raw.view(torch.uint8),
                    q_scale_raw,
                    q_min_raw,
                ).to(device=device, dtype=torch.float16).contiguous().view_as(wk_ref)
                deq_metrics = self._block_rescue_w4a2_tensor_diff_metrics(wk_deq, wk_ref)
                deq_max_abs = deq_metrics["max_abs"]
                deq_mean_abs = deq_metrics["mean_abs"]

        print(
            "[BlockW4A2WKLayoutCompare] "
            f"layer={layer_idx}, base_q_shape={tuple(wk_q_packed.shape)}, reordered_shape={tuple(wk_q_packed_reordered.shape)}, "
            f"base_q_mismatch={base_q_mismatch}, reorder_q_mismatch={reorder_q_mismatch}, "
            f"base_scale_max_abs={base_scale_max_abs:.6e}, reorder_scale_max_abs={reorder_scale_max_abs:.6e}, "
            f"base_min_max_abs={base_min_max_abs:.6e}, reorder_min_max_abs={reorder_min_max_abs:.6e}, "
            f"deq_max_abs={deq_max_abs:.6e}, deq_mean_abs={deq_mean_abs:.6e}",
            flush=True,
        )
        if strict and (
            base_q_mismatch != 0
            or reorder_q_mismatch != 0
            or base_scale_max_abs > 0.0
            or reorder_scale_max_abs > 0.0
            or base_min_max_abs > 0.0
            or reorder_min_max_abs > 0.0
            or deq_max_abs > self._block_rescue_w4a2_compare_atol()
        ):
            raise RuntimeError(
                "[BlockW4A2WKLayoutCompare] W_K descriptor validation failed. "
                f"base_q_mismatch={base_q_mismatch}, reorder_q_mismatch={reorder_q_mismatch}, "
                f"deq_max_abs={deq_max_abs:.6e}, atol={self._block_rescue_w4a2_compare_atol():.6e}."
            )
        self._block_w4a2_wk_layout_compare_done = True

    def _compare_block_rescue_w4a2_rope_attn_output(
        self,
        *,
        attn_module,
        query_states,
        key_states,
        value_states,
        h_gpu_past,
        past_len: int,
        position_history,
        position_ids,
        attention_mask,
        kv_seq_len: int,
        cos_2d,
        sin_2d,
        attn_output,
        target_dtype,
        project_past_kv_fn,
        layer_idx: int,
        query_states_source: str = "query_projection_direct",
        k_past_ref=None,
        v_past_ref=None,
    ) -> None:
        if k_past_ref is None or v_past_ref is None:
            if h_gpu_past is None:
                message = (
                    "[BlockW4A2RoPECompare] compare mode requires restored_hidden; "
                    "disable HS_COMPRESSED_ONLY_RESTORE for strict correctness smoke."
                )
                print(message, flush=True)
                if self._block_rescue_w4a2_strict_enabled():
                    raise RuntimeError(message)
                return
            k_ref, v_ref = self._project_past_kv_for_decode(
                attn_module=attn_module,
                h_gpu_past=h_gpu_past,
                past_len=past_len,
                target_dtype=target_dtype,
                project_past_kv_fn=project_past_kv_fn,
            )
        else:
            k_ref, v_ref = k_past_ref, v_past_ref
        attn_output_ref = self._compute_llama_rope_attention_output(
            attn_module=attn_module,
            query_states=query_states,
            key_states=key_states,
            value_states=value_states,
            k_past=k_ref,
            v_past=v_ref,
            position_history=position_history,
            position_ids=position_ids,
            attention_mask=attention_mask,
            kv_seq_len=kv_seq_len,
            cos_2d=cos_2d,
            sin_2d=sin_2d,
        )
        metrics = self._block_rescue_w4a2_tensor_diff_metrics(attn_output, attn_output_ref)
        if metrics["actual_nonfinite"] or metrics["reference_nonfinite"]:
            message = (
                "[BlockW4A2RoPECompare] non-finite attention output detected: "
                f"output_nonfinite={metrics['actual_nonfinite']}, ref_nonfinite={metrics['reference_nonfinite']}."
            )
            print(message, flush=True)
            if self._block_rescue_w4a2_strict_enabled():
                raise RuntimeError(message)
        self._decode_backend_stats["block_w4a2_compare_count"] += 1
        hs_profiler.set_value(
            "block_w4a2_rope_last_compare",
            {
                "layer_idx": int(layer_idx),
                "past_len": int(past_len),
                "query_states_source": str(query_states_source),
                "max_abs_error": metrics["max_abs"],
                "mean_abs_error": metrics["mean_abs"],
                "max_rel_error": metrics["max_rel"],
                "relative_error": metrics["relative_error"],
            },
        )
        print(
            "[BlockW4A2RoPECompare] "
            f"layer={layer_idx}, batch={int(query_states.size(0))}, past_len={past_len}, "
            f"q_source={query_states_source}, max_abs_err={metrics['max_abs']:.6e}, "
            f"max_rel_err={metrics['max_rel']:.6e}, mean_abs_err={metrics['mean_abs']:.6e}, "
            f"relative_error={metrics['relative_error']:.6e}",
            flush=True,
        )
        atol = self._block_rescue_w4a2_compare_atol()
        if self._block_rescue_w4a2_strict_enabled() and metrics["max_abs"] > atol:
            raise RuntimeError(
                "[BlockW4A2RoPECompare] output mismatch exceeds tolerance "
                f"max_abs_err={metrics['max_abs']:.6e}, atol={atol:.6e}."
            )


    def _maybe_prepare_decode_attention_block_rescue_w4a2_rope(
        self,
        attn_module,
        compressed_past,
        query_states,
        query_states_ref=None,
        query_states_source: str = "query_projection_direct",
        query_states_ref_source: str = "query_projection_reference",
        key_states=None,
        value_states=None,
        h_gpu_past=None,
        attention_mask=None,
        kv_seq_len=0,
        past_len=0,
        position_ids=None,
        positional_policy: str = "rope",
        rope_apply_fn=None,
        project_past_kv_fn=None,
        compute_dtype=None,
        output_attentions=False,
    ):
        no_fallback = os.environ.get("HS_M3C_NO_FALLBACK", "0") == "1"
        strict = self._block_rescue_w4a2_strict_enabled() or os.environ.get("HS_BLOCK_W4A2_ROPE_STRICT", "0") == "1"
        if not self._block_rescue_w4a2_rope_enabled():
            error = RuntimeError(
                "[BlockW4A2RoPE] HS_BLOCK_W4A2_ROPE_ATTN=1 is required for LLaMA fused-kernel routing."
            )
            self._block_w4a2_rope_fallback_calls += 1
            self._decode_backend_stats["block_w4a2_rope_fallback_calls"] += 1
            if no_fallback or strict:
                raise error
            if self._block_rescue_w4a2_verbose_enabled():
                print(f"{error}", flush=True)
            return None
        if self._block_rescue_w4a2_rope_transient_enabled():
            return self._maybe_prepare_decode_attention_block_rescue_w4a2_rope_transient(
                attn_module=attn_module,
                compressed_past=compressed_past,
                query_states=query_states,
                query_states_ref=query_states_ref,
                query_states_source=query_states_source,
                query_states_ref_source=query_states_ref_source,
                key_states=key_states,
                value_states=value_states,
                h_gpu_past=h_gpu_past,
                attention_mask=attention_mask,
                kv_seq_len=kv_seq_len,
                past_len=past_len,
                position_ids=position_ids,
                positional_policy=positional_policy,
                rope_apply_fn=rope_apply_fn,
                project_past_kv_fn=project_past_kv_fn,
                compute_dtype=compute_dtype,
                output_attentions=output_attentions,
            )
        return self._maybe_prepare_decode_attention_block_rescue_w4a2_rope_fused(
            attn_module=attn_module,
            compressed_past=compressed_past,
            query_states=query_states,
            query_states_ref=query_states_ref,
            query_states_source=query_states_source,
            query_states_ref_source=query_states_ref_source,
            key_states=key_states,
            value_states=value_states,
            h_gpu_past=h_gpu_past,
            attention_mask=attention_mask,
            kv_seq_len=kv_seq_len,
            past_len=past_len,
            position_ids=position_ids,
            positional_policy=positional_policy,
            rope_apply_fn=rope_apply_fn,
            project_past_kv_fn=project_past_kv_fn,
            compute_dtype=compute_dtype,
            output_attentions=output_attentions,
        )


    def _maybe_prepare_decode_attention_block_rescue_w4a2_rope_fused(
        self,
        attn_module,
        compressed_past,
        query_states,
        query_states_ref=None,
        query_states_source: str = "query_projection_direct",
        query_states_ref_source: str = "query_projection_reference",
        key_states=None,
        value_states=None,
        h_gpu_past=None,
        attention_mask=None,
        kv_seq_len=0,
        past_len=0,
        position_ids=None,
        positional_policy: str = "rope",
        rope_apply_fn=None,
        project_past_kv_fn=None,
        compute_dtype=None,
        output_attentions=False,
    ):
        if output_attentions:
            return None
        if positional_policy != "rope":
            raise RuntimeError(
                "[BlockW4A2RoPE] Internal routing error: expected positional_policy='rope', "
                f"got {positional_policy!r}."
            )
        if query_states is None or query_states.dim() != 4 or int(query_states.size(2)) != 1:
            return None
        if compressed_past is None:
            return None
        if str(getattr(compressed_past, "codec_name", "")) != BLOCK_RESCUE_W4A2_CODEC_NAME:
            return None

        no_fallback = os.environ.get("HS_M3C_NO_FALLBACK", "0") == "1"
        strict = self._block_rescue_w4a2_strict_enabled() or os.environ.get("HS_BLOCK_W4A2_ROPE_STRICT", "0") == "1"
        native_staging_scope_active = False
        layer_idx = int(attn_module.layer_idx)

        try:
            ext = self._load_block_w4a2_cuda_ext()
            if ext is None:
                raise RuntimeError("Failed to load block_rescue_w4a2 CUDA extension.")
            for fn_name in ("score_wk_int4_rope", "encoded_value_wv_int4"):
                if not hasattr(ext, fn_name):
                    raise RuntimeError(
                        f"[BlockW4A2RoPE] Extension function {fn_name} is missing. "
                        "Please rebuild the block_rescue_w4a2 CUDA extension."
                    )

            device = query_states.device
            bsz = int(query_states.size(0))
            q_len = int(query_states.size(2))
            num_heads = int(attn_module.num_heads)
            num_kv_heads = int(attn_module.num_key_value_heads)
            num_kv_groups = int(attn_module.num_key_value_groups)
            head_dim = int(attn_module.head_dim)
            target_dtype = compute_dtype or value_states.dtype
            if num_heads % num_kv_heads != 0 or num_kv_groups != num_heads // num_kv_heads:
                raise RuntimeError(
                    "[BlockW4A2RoPE] Invalid GQA layout: "
                    f"num_heads={num_heads}, num_key_value_heads={num_kv_heads}, "
                    f"num_key_value_groups={num_kv_groups}."
                )

            position_history = self._validate_block_rescue_w4a2_rope_positions(
                bsz=bsz,
                q_len=q_len,
                past_len=past_len,
                position_ids=position_ids,
                device=device,
            )
            current_position_ids = position_history[:, int(past_len):int(past_len) + q_len]
            rope_seq_len = int(position_history.max().item()) + 1 if position_history.numel() > 0 else 1
            cos, sin, cos_2d, sin_2d = self._get_cached_rope(
                attn_module,
                rope_seq_len,
                device,
                target_dtype,
            )
            rope_score_cos = cos_2d if cos_2d.dtype in (torch.float16, torch.float32) else cos_2d.float()
            rope_score_sin = sin_2d if sin_2d.dtype in (torch.float16, torch.float32) else sin_2d.float()

            wk_desc = self._get_block_rescue_w4a2_projection_descriptor(
                attn_module=attn_module,
                proj_name="k_proj",
                device=device,
            )
            if wk_desc is None:
                raise RuntimeError("[BlockW4A2RoPE] failed to extract DeepSpeed INT4 k_proj descriptor")
            wk_q_packed, wk_scale, wk_min, wk_group_size, _wk_qsum = wk_desc
            rope_score_backend_name = self._block_rescue_w4a2_rope_score_backend()
            rope_score_backend_code = int(self._block_rescue_w4a2_rope_score_backend_code())
            rope_score_uses_kvhead_tile = rope_score_backend_name == "kvhead-tile"
            rope_score_uses_reference_qhead = rope_score_backend_name == "reference-qhead"
            rope_score_uses_coeff_reference = rope_score_backend_name == "rope-coeff-reference"
            rope_score_uses_coeff_head_tile = rope_score_backend_name == "rope-coeff-head-tile"
            rope_score_uses_packed_coeff_head_tile_v2 = rope_score_backend_name in (
                "rope-packed-coeff-head-tile-v2",
                "rope-packed-dp4a-warp-tile",
            )
            rope_score_uses_packed_coeff_head_tile_v2b = rope_score_backend_name == "rope-packed-coeff-head-tile-v2b"
            rope_score_uses_packed_coeff_head_tile = rope_score_backend_name in (
                "rope-packed-coeff-head-tile",
                "rope-packed-coeff-head-tile-v2",
                "rope-packed-dp4a-warp-tile",
                "rope-packed-coeff-head-tile-v2b",
            )
            rope_coeff_compare_enabled = bool(
                self._block_rescue_w4a2_rope_coeff_compare_enabled()
                and rope_score_uses_coeff_reference
            )
            rope_coeff_head_tile_compare_enabled = bool(
                self._block_rescue_w4a2_rope_coeff_head_tile_compare_enabled()
                and rope_score_uses_coeff_head_tile
            )
            rope_coeff_head_tile_heads_per_cta = int(self._block_rescue_w4a2_rope_coeff_heads_per_cta())
            rope_coeff_head_tile_token_tile = int(self._block_rescue_w4a2_rope_coeff_token_tile())
            if rope_score_uses_coeff_head_tile or rope_score_uses_packed_coeff_head_tile:
                self._block_w4a2_rope_score_rope_coeff_head_tile_heads_per_cta = int(
                    rope_coeff_head_tile_heads_per_cta
                )
                self._block_w4a2_rope_score_rope_coeff_head_tile_token_tile = int(
                    rope_coeff_head_tile_token_tile
                )
                self._block_w4a2_rope_score_rope_coeff_head_tile_global_temp_bytes = 0
            reference_qhead_debug_override = (
                no_fallback
                and rope_score_uses_reference_qhead
                and self._block_rescue_w4a2_allow_reference_qhead_debug_enabled()
            )
            if no_fallback and rope_score_uses_reference_qhead and not reference_qhead_debug_override:
                raise RuntimeError(
                    "[BlockW4A2RoPE] HS_M3C_NO_FALLBACK=1 formal fused routing requires "
                    "HS_BLOCK_W4A2_ROPE_SCORE_BACKEND=kvhead-tile, rope-coeff-reference, rope-coeff-head-tile, rope-packed-coeff-head-tile, rope-packed-coeff-head-tile-v2, rope-packed-dp4a-warp-tile, or rope-packed-coeff-head-tile-v2b, got reference-qhead."
                )
            if reference_qhead_debug_override and not self._block_w4a2_rope_reference_qhead_debug_logged:
                print(
                    "[BlockW4A2RoPEDebug] reference-qhead backend allowed under HS_M3C_NO_FALLBACK=1 "
                    "because HS_BLOCK_W4A2_ALLOW_REFERENCE_QHEAD_DEBUG=1. This is debug-only and not the formal fused-path backend.",
                    flush=True,
                )
                self._block_w4a2_rope_reference_qhead_debug_logged = True
            score_breakdown_enabled = bool(
                self._block_rescue_w4a2_score_breakdown_enabled()
                and hasattr(ext, "score_wk_int4_rope_profiled")
            )
            wk_q_packed_reordered = torch.empty((0,), device=device, dtype=torch.uint8)
            wk_scale_reordered = torch.empty((0,), device=device, dtype=torch.float16)
            wk_min_reordered = torch.empty((0,), device=device, dtype=torch.float16)
            wk_qsum_reordered = torch.empty((0,), device=device, dtype=torch.int32)
            wk_reordered_desc = None
            need_wk_layout_compare = (
                self._block_rescue_w4a2_rope_validate_enabled()
                and layer_idx == 0
                and not self._block_w4a2_wk_layout_compare_done
            )
            if (
                rope_score_uses_kvhead_tile
                or rope_score_uses_coeff_head_tile
                or rope_score_uses_packed_coeff_head_tile
                or rope_coeff_compare_enabled
                or rope_coeff_head_tile_compare_enabled
                or need_wk_layout_compare
            ):
                wk_reordered_desc = self._get_block_rescue_w4a2_reordered_projection_descriptor(
                    attn_module=attn_module,
                    proj_name="k_proj",
                    device=device,
                )
                if wk_reordered_desc is None:
                    raise RuntimeError(
                        "[BlockW4A2RoPE] failed to build reordered DeepSpeed INT4 k_proj descriptor "
                        f"for backend={rope_score_backend_name}."
                    )
                if (
                    rope_score_uses_kvhead_tile
                    or rope_score_uses_coeff_head_tile
                    or rope_score_uses_packed_coeff_head_tile
                    or rope_coeff_compare_enabled
                    or rope_coeff_head_tile_compare_enabled
                ):
                    wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered = wk_reordered_desc
            self._maybe_compare_block_rescue_w4a2_wk_layout(
                attn_module=attn_module,
                wk_desc=wk_desc,
                wk_reordered_desc=wk_reordered_desc,
                device=device,
                layer_idx=layer_idx,
                strict=strict,
            )

            wv_desc = self._get_block_rescue_w4a2_projection_descriptor(
                attn_module=attn_module,
                proj_name="v_proj",
                device=device,
            )
            if wv_desc is None:
                raise RuntimeError("[BlockW4A2RoPE] failed to extract DeepSpeed INT4 v_proj descriptor")
            wv_q_packed, wv_scale, wv_min, wv_group_size, wv_qsum = wv_desc

            value_wv_backend_name = self._block_rescue_w4a2_value_wv_backend()
            value_wv_backend_code = 1 if value_wv_backend_name == "parallel" else 0
            value_weighted_backend_name = self._block_rescue_w4a2_value_weighted_backend()
            value_weighted_backend_code = {"reference": 0, "block": 1, "block-optimized": 2}[value_weighted_backend_name]
            value_weighted_head_group = int(self._block_rescue_w4a2_value_weighted_head_group())
            legacy_native_staging_enabled = bool(self._block_rescue_w4a2_legacy_native_staging_enabled())
            rescue_approx_enabled = bool(self._block_rescue_w4a2_rescue_approx_enabled())
            hot_backend_name = self._block_rescue_w4a2_hot_backend()
            hot_backend_code = int(self._block_rescue_w4a2_hot_backend_code())
            value_native_staging_required = legacy_native_staging_enabled and value_weighted_backend_name == "block-optimized"
            self._block_w4a2_compact_native_tile_enabled = int(
                value_weighted_backend_name == "block-optimized" and not legacy_native_staging_enabled
            )

            if value_native_staging_required:
                self._begin_block_rescue_w4a2_native_staging_scope()
                native_staging_scope_active = True
                if self._block_rescue_w4a2_native_staging_cache_mode() == "window":
                    self._schedule_block_rescue_w4a2_native_staging_prefetch(
                        current_layer_idx=layer_idx,
                        device=device,
                    )

            per_batch_scores = []
            encoded_lens = []
            metadata_by_batch = []
            softmax_scale = 1.0 / math.sqrt(float(head_dim))

            def _run_rope_score_call(call):
                if rope_score_uses_coeff_reference:
                    return self._run_profiled_cuda_call_multi(
                        [
                            self._block_rescue_w4a2_score_kernel_event_pairs,
                            self._block_rescue_w4a2_rope_coeff_reference_event_pairs,
                        ],
                        call,
                    )
                if rope_score_uses_coeff_head_tile:
                    return self._run_profiled_cuda_call_multi(
                        [
                            self._block_rescue_w4a2_score_kernel_event_pairs,
                            self._block_rescue_w4a2_rope_coeff_head_tile_event_pairs,
                        ],
                        call,
                    )
                return self._run_profiled_cuda_call(
                    self._block_rescue_w4a2_score_kernel_event_pairs,
                    call,
                )

            # This fused path has two legal cases:
            #   1. encoded_len > 0: use BlockW4A2 RoPE compressed-domain score kernel.
            #   2. encoded_len == 0: tail-only decode; do NOT build metadata or call score kernel.
            #
            # For this codec, compact chunks are full 64-token chunks. A prompt shorter than
            # one chunk has chunks=0 and all past tokens live in the active tail.
            chunk_tokens_hint = int(getattr(compressed_past, "chunk_tokens", 64) or 64)
            scores_encoded = None
            rope_batch_score_requested = bool(self._block_rescue_w4a2_rope_batch_score_enabled())
            self._block_w4a2_rope_batch_score_enabled_last = int(rope_batch_score_requested)
            rope_batch_score_fallback_reason = "disabled"
            if rope_batch_score_requested:
                rope_batch_score_fallback_reason = None
                if not rope_score_uses_packed_coeff_head_tile:
                    rope_batch_score_fallback_reason = (
                        "batch RoPE score currently supports only rope-packed-coeff-head-tile family; "
                        f"requested backend={rope_score_backend_name}."
                    )
                elif bsz <= 1:
                    rope_batch_score_fallback_reason = f"batch size must be > 1, got {bsz}."
                elif q_len != 1:
                    rope_batch_score_fallback_reason = f"decode q_len must be 1, got {q_len}."
                elif not hasattr(ext, "score_wk_int4_rope_batch"):
                    rope_batch_score_fallback_reason = (
                        "extension function score_wk_int4_rope_batch is missing; rebuild block_rescue_w4a2."
                    )
                else:
                    batch_metadata_candidates = []
                    batch_encoded_lens = []
                    for batch_idx in range(bsz):
                        metadata = self._get_or_build_block_rescue_w4a2_batch_metadata(
                            compressed_past=compressed_past,
                            batch_idx=batch_idx,
                            device=device,
                        )
                        encoded_len_b = int(getattr(metadata, "encoded_len", 0) or 0) if metadata is not None else 0
                        payload_view = getattr(metadata, "payload_view", None) if metadata is not None else None
                        if encoded_len_b <= 0 or metadata is None or payload_view is None:
                            rope_batch_score_fallback_reason = "empty encoded prefix in at least one batch item."
                            break
                        batch_metadata_candidates.append(metadata)
                        batch_encoded_lens.append(encoded_len_b)

                    if rope_batch_score_fallback_reason is None and len(set(batch_encoded_lens)) != 1:
                        rope_batch_score_fallback_reason = (
                            "non-uniform encoded lengths across batch: "
                            f"{batch_encoded_lens}."
                        )

                    batch_score_inputs = None
                    if rope_batch_score_fallback_reason is None:
                        rope_batch_multi_arena_available = hasattr(ext, "score_wk_int4_rope_batch_multi_arena")
                        batch_score_inputs, rope_batch_score_fallback_reason = self._try_build_block_rescue_w4a2_opt_batch_score_inputs(
                            batch_metadata_candidates,
                            allow_temp_arena=self._block_rescue_w4a2_rope_batch_allow_temp_arena(),
                            allow_multi_arena=self._block_rescue_w4a2_rope_batch_multi_arena_enabled(),
                            multi_arena_available=rope_batch_multi_arena_available,
                        )

                    if rope_batch_score_fallback_reason is None:
                        batch_rescue_ks = {
                            int(getattr(metadata, "rescue_k", 0) or 0)
                            for metadata in batch_metadata_candidates
                        }
                        if len(batch_rescue_ks) != 1:
                            rope_batch_score_fallback_reason = f"non-uniform rescue_k across batch: {sorted(batch_rescue_ks)}."
                        else:
                            metadata_rescue_k = int(next(iter(batch_rescue_ks)))
                            if metadata_rescue_k != BLOCK_RESCUE_W4A2_RESCUE_K:
                                raise RuntimeError(
                                    "[BlockW4A2RoPE] metadata.rescue_k must match BLOCK_RESCUE_W4A2_RESCUE_K "
                                    f"for codec={BLOCK_RESCUE_W4A2_CODEC_NAME}: "
                                    f"metadata.rescue_k={metadata_rescue_k}, "
                                    f"BLOCK_RESCUE_W4A2_RESCUE_K={BLOCK_RESCUE_W4A2_RESCUE_K}."
                                )
                            if self._block_rescue_w4a2_rope_validate_enabled() and layer_idx == 0:
                                metadata0 = batch_metadata_candidates[0]
                                print(
                                    "[BlockW4A2RoPE] "
                                    f"metadata.outlier_k={int(getattr(metadata0, 'outlier_k', 0) or 0)}, "
                                    f"metadata.rescue_k={metadata_rescue_k}",
                                    flush=True,
                                )

                            q_batch = query_states[:, :, 0, :]
                            if q_batch.dtype not in (torch.float16, torch.float32):
                                q_batch = q_batch.to(torch.float16)
                            q_batch = q_batch.contiguous()
                            encoded_len_batch = int(batch_score_inputs.encoded_len)
                            token_positions_batch = position_history[:, :encoded_len_batch].to(
                                device=device,
                                dtype=torch.long,
                            ).contiguous()
                            current_position_batch = current_position_ids[:, 0].to(device=device, dtype=torch.long).contiguous()

                            for batch_idx, metadata in enumerate(batch_metadata_candidates):
                                self._maybe_validate_block_rescue_w4a2_rope_coeff_algebra(
                                    compressed_past=compressed_past,
                                    batch_idx=int(batch_idx),
                                    layer_idx=int(layer_idx),
                                    q_raw=q_batch[batch_idx].contiguous(),
                                    wk_q_packed=wk_q_packed,
                                    wk_scale=wk_scale,
                                    wk_min=wk_min,
                                    wk_group_size=int(wk_group_size),
                                    token_positions=token_positions_batch[batch_idx].contiguous(),
                                    current_position_ids=current_position_batch[batch_idx:batch_idx + 1].contiguous(),
                                    cos_2d=rope_score_cos,
                                    sin_2d=rope_score_sin,
                                    encoded_len=int(metadata.encoded_len),
                                    num_heads=int(num_heads),
                                    num_key_value_heads=int(num_kv_heads),
                                    num_key_value_groups=int(num_kv_groups),
                                    head_dim=int(head_dim),
                                    device=device,
                                    strict=bool(strict),
                                )

                            payload_arena_multi_arena = bool(
                                getattr(batch_score_inputs, "payload_arena_multi_arena", False)
                            )
                            rope_batch_score_fn = (
                                ext.score_wk_int4_rope_batch_multi_arena
                                if payload_arena_multi_arena
                                else ext.score_wk_int4_rope_batch
                            )
                            rope_batch_score_profiled_fn = None
                            if payload_arena_multi_arena:
                                rope_batch_score_profiled_fn = getattr(
                                    ext,
                                    "score_wk_int4_rope_batch_multi_arena_profiled",
                                    None,
                                )
                            else:
                                rope_batch_score_profiled_fn = getattr(ext, "score_wk_int4_rope_batch_profiled", None)
                            rope_batch_payload_arg = (
                                batch_score_inputs.payload_arena_ptrs
                                if payload_arena_multi_arena
                                else batch_score_inputs.payload_arena
                            )
                            rope_batch_score_args = (
                                rope_batch_payload_arg,
                                batch_score_inputs.payload_offsets,
                                batch_score_inputs.payload_lengths,
                                batch_score_inputs.token_chunk_indices,
                                batch_score_inputs.token_local_indices,
                                batch_score_inputs.rescue_indices_offsets,
                                batch_score_inputs.rescue_values_offsets,
                                batch_score_inputs.int4_scale_offsets,
                                batch_score_inputs.int4_min_offsets,
                                batch_score_inputs.int4_payload_offsets,
                                batch_score_inputs.int2_scale_offsets,
                                batch_score_inputs.int2_min_offsets,
                                batch_score_inputs.int2_payload_offsets,
                                batch_score_inputs.int4_block_ordinals,
                                batch_score_inputs.int2_block_ordinals,
                                q_batch,
                                wk_q_packed,
                                wk_scale,
                                wk_min,
                                token_positions_batch,
                                current_position_batch,
                                rope_score_cos,
                                rope_score_sin,
                                int(batch_score_inputs.hidden_dim),
                                int(batch_score_inputs.chunk_tokens),
                                metadata_rescue_k,
                                int(batch_score_inputs.encoded_len),
                                int(num_heads),
                                int(num_kv_heads),
                                int(head_dim),
                                int(wk_group_size),
                                float(softmax_scale),
                                wk_q_packed_reordered,
                                wk_scale_reordered,
                                wk_min_reordered,
                                wk_qsum_reordered,
                                int(rope_score_backend_code),
                            )
                            batch_event_pairs = [
                                self._block_rescue_w4a2_score_kernel_event_pairs,
                                self._block_rescue_w4a2_rope_batch_score_event_pairs,
                            ]
                            if score_breakdown_enabled and rope_batch_score_profiled_fn is not None:
                                scores_encoded, rope_timing = self._run_profiled_cuda_call_multi(
                                    batch_event_pairs,
                                    lambda: rope_batch_score_profiled_fn(*rope_batch_score_args),
                                )
                                rope_timing_dict = dict(rope_timing)
                                self._record_block_rescue_w4a2_rope_score_breakdown(rope_timing_dict)
                                ms_to_s = 1.0e-3
                                packed_body_total_ms = float(
                                    rope_timing_dict.get("block_w4a2_rope_score_rope_packed_coeff_head_tile_ms", 0.0)
                                ) + float(
                                    rope_timing_dict.get("block_w4a2_rope_score_rope_packed_coeff_head_tile_v2_ms", 0.0)
                                ) + float(
                                    rope_timing_dict.get("block_w4a2_rope_score_rope_packed_coeff_head_tile_v2b_ms", 0.0)
                                )
                                self._block_w4a2_rope_batch_score_time_s += packed_body_total_ms * ms_to_s
                                self._block_w4a2_rope_batch_score_body_time_s += float(
                                    rope_timing_dict.get("wk_dequant_or_tile_ms", 0.0)
                                ) * ms_to_s
                                self._block_w4a2_rope_batch_score_rescue_correction_time_s += float(
                                    rope_timing_dict.get("rescue_correction_ms", 0.0)
                                ) * ms_to_s
                            else:
                                scores_encoded = self._run_profiled_cuda_call_multi(
                                    batch_event_pairs,
                                    lambda: rope_batch_score_fn(*rope_batch_score_args),
                                )
                                self._block_w4a2_rope_score_backend_last = rope_score_backend_name

                            metadata_by_batch = batch_metadata_candidates
                            encoded_lens = batch_encoded_lens
                            self._block_rescue_w4a2_score_calls += 1
                            self._block_w4a2_rope_fused_score_calls += 1
                            payload_arena_temp_bytes = int(getattr(batch_score_inputs, "payload_arena_temp_bytes", 0) or 0)
                            payload_arena_zero_copy = bool(getattr(batch_score_inputs, "payload_arena_zero_copy", False))
                            payload_arena_multi_arena = bool(
                                getattr(batch_score_inputs, "payload_arena_multi_arena", False)
                            )
                            self._block_w4a2_rope_batch_score_calls += 1
                            self._block_w4a2_rope_batch_score_bsz_sum += int(bsz)
                            if payload_arena_multi_arena:
                                self._block_w4a2_rope_batch_score_multi_arena_calls += 1
                            else:
                                self._block_w4a2_rope_batch_score_single_arena_calls += 1
                            self._block_w4a2_rope_batch_score_multi_arena_last = int(payload_arena_multi_arena)
                            self._block_w4a2_rope_batch_score_payload_arena_temp_bytes = max(
                                self._block_w4a2_rope_batch_score_payload_arena_temp_bytes,
                                payload_arena_temp_bytes,
                            )
                            self._block_w4a2_rope_batch_score_zero_copy_last = int(payload_arena_zero_copy)
                            if rope_score_uses_packed_coeff_head_tile_v2b:
                                self._block_w4a2_rope_score_rope_packed_coeff_head_tile_v2b_calls += 1
                                self._decode_backend_stats["block_w4a2_rope_score_rope_packed_coeff_head_tile_v2b_calls"] += 1
                            elif rope_score_uses_packed_coeff_head_tile_v2:
                                self._block_w4a2_rope_score_rope_packed_coeff_head_tile_v2_calls += 1
                                self._decode_backend_stats["block_w4a2_rope_score_rope_packed_coeff_head_tile_v2_calls"] += 1
                            else:
                                self._block_w4a2_rope_score_rope_packed_coeff_head_tile_calls += 1
                                self._decode_backend_stats["block_w4a2_rope_score_rope_packed_coeff_head_tile_calls"] += 1
                            self._decode_backend_stats["block_w4a2_rope_batch_score_calls"] += 1
                            self._decode_backend_stats["block_w4a2_rope_batch_score_bsz_sum"] = (
                                self._decode_backend_stats.get("block_w4a2_rope_batch_score_bsz_sum", 0) + int(bsz)
                            )
                            if payload_arena_multi_arena:
                                self._decode_backend_stats["block_w4a2_rope_batch_score_multi_arena_calls"] += 1
                            else:
                                self._decode_backend_stats["block_w4a2_rope_batch_score_single_arena_calls"] += 1
                            self._decode_backend_stats["block_w4a2_rope_batch_score_payload_arena_temp_bytes"] = max(
                                self._decode_backend_stats.get("block_w4a2_rope_batch_score_payload_arena_temp_bytes", 0),
                                payload_arena_temp_bytes,
                            )
                            self._block_w4a2_rope_batch_score_last_fallback_reason = "none"
                            hs_profiler.set_value(
                                "block_w4a2_rope_last_batch_score",
                                {
                                    "layer_idx": int(layer_idx),
                                    "batch_size": int(bsz),
                                    "encoded_len": int(encoded_len_batch),
                                    "backend": str(rope_score_backend_name),
                                    "payload_arena_temp_bytes": int(payload_arena_temp_bytes),
                                    "payload_arena_zero_copy": bool(payload_arena_zero_copy),
                                    "payload_arena_multi_arena": bool(payload_arena_multi_arena),
                                    "profiled": bool(score_breakdown_enabled and rope_batch_score_profiled_fn is not None),
                                },
                            )

                if scores_encoded is None and rope_batch_score_fallback_reason is not None:
                    self._block_w4a2_rope_batch_score_fallback_calls += 1
                    self._decode_backend_stats["block_w4a2_rope_batch_score_fallback_calls"] += 1
                    self._block_w4a2_rope_batch_score_zero_copy_last = 0
                    self._block_w4a2_rope_batch_score_multi_arena_last = 0
                    self._block_w4a2_rope_batch_score_last_fallback_reason = str(rope_batch_score_fallback_reason)
                    hs_profiler.set_value(
                        "block_w4a2_rope_last_batch_score_fallback",
                        {
                            "layer_idx": int(layer_idx),
                            "batch_size": int(bsz),
                            "backend": str(rope_score_backend_name),
                            "reason": str(rope_batch_score_fallback_reason),
                        },
                    )
                    if self._block_rescue_w4a2_verbose_enabled():
                        print(
                            "[BlockW4A2RoPE] batch score fallback -> per-batch score: "
                            f"{rope_batch_score_fallback_reason}",
                            flush=True,
                        )

            for batch_idx in (range(bsz) if scores_encoded is None else range(0)):
                metadata = self._get_or_build_block_rescue_w4a2_batch_metadata(
                    compressed_past=compressed_past,
                    batch_idx=batch_idx,
                    device=device,
                )
                encoded_len_b = int(getattr(metadata, "encoded_len", 0) or 0) if metadata is not None else 0
                payload_view = getattr(metadata, "payload_view", None) if metadata is not None else None
                empty_encoded_prefix = (
                    encoded_len_b <= 0
                    or metadata is None
                    or payload_view is None
                )
                if empty_encoded_prefix:
                    # No encoded prefix exists when prompt/history length is smaller than the compact chunk size.
                    # This is a valid short-context fused-path case; skip encoded-prefix kernels and use active-tail attention only.
                    metadata_by_batch.append(None)
                    per_batch_scores.append(
                        torch.empty((num_heads, 0), device=device, dtype=torch.float32)
                    )
                    encoded_lens.append(0)
                    self._block_w4a2_rope_fused_empty_encoded_prefix_calls += 1
                    self._decode_backend_stats["block_w4a2_rope_fused_empty_encoded_prefix_calls"] += 1
                    continue

                metadata_by_batch.append(metadata)
                q_raw = query_states[batch_idx, :, 0, :]
                if q_raw.dtype not in (torch.float16, torch.float32):
                    q_raw = q_raw.to(torch.float16)
                q_raw = q_raw.contiguous()
                metadata_outlier_k = int(getattr(metadata, "outlier_k", 0) or 0)
                metadata_rescue_k = int(getattr(metadata, "rescue_k", 0) or 0)
                if metadata_rescue_k != BLOCK_RESCUE_W4A2_RESCUE_K:
                    raise RuntimeError(
                        "[BlockW4A2RoPE] metadata.rescue_k must match BLOCK_RESCUE_W4A2_RESCUE_K "
                        f"for codec={BLOCK_RESCUE_W4A2_CODEC_NAME}: "
                        f"metadata.rescue_k={metadata_rescue_k}, "
                        f"BLOCK_RESCUE_W4A2_RESCUE_K={BLOCK_RESCUE_W4A2_RESCUE_K}."
                    )
                if self._block_rescue_w4a2_rope_validate_enabled() and layer_idx == 0 and batch_idx == 0:
                    print(
                        "[BlockW4A2RoPE] "
                        f"metadata.outlier_k={metadata_outlier_k}, "
                        f"metadata.rescue_k={metadata_rescue_k}",
                        flush=True,
                    )
                token_positions = position_history[batch_idx, :encoded_len_b].to(
                    device=device,
                    dtype=torch.long,
                ).contiguous()
                current_position_b = current_position_ids[batch_idx].to(device=device, dtype=torch.long).contiguous()

                self._maybe_validate_block_rescue_w4a2_rope_coeff_algebra(
                    compressed_past=compressed_past,
                    batch_idx=int(batch_idx),
                    layer_idx=int(layer_idx),
                    q_raw=q_raw,
                    wk_q_packed=wk_q_packed,
                    wk_scale=wk_scale,
                    wk_min=wk_min,
                    wk_group_size=int(wk_group_size),
                    token_positions=token_positions,
                    current_position_ids=current_position_b,
                    cos_2d=rope_score_cos,
                    sin_2d=rope_score_sin,
                    encoded_len=int(metadata.encoded_len),
                    num_heads=int(num_heads),
                    num_key_value_heads=int(num_kv_heads),
                    num_key_value_groups=int(num_kv_groups),
                    head_dim=int(head_dim),
                    device=device,
                    strict=bool(strict),
                )

                effective_rope_score_backend_name = rope_score_backend_name
                effective_rope_score_backend_code = int(rope_score_backend_code)
                rope_coeff_head_tile_ran = bool(rope_score_uses_coeff_head_tile)
                rope_packed_coeff_head_tile_ran = bool(rope_score_uses_packed_coeff_head_tile)
                rope_coeff_head_tile_fallback_reason = None
                if rope_score_uses_coeff_head_tile:
                    if int(num_heads) != int(num_kv_heads):
                        rope_coeff_head_tile_fallback_reason = (
                            "rope-coeff-head-tile currently supports MHA only; "
                            f"got num_heads={int(num_heads)}, num_key_value_heads={int(num_kv_heads)}."
                        )
                    elif rope_coeff_head_tile_heads_per_cta not in (1, 2, 4, 8):
                        rope_coeff_head_tile_fallback_reason = (
                            "invalid HS_BLOCK_W4A2_ROPE_COEFF_HEADS_PER_CTA="
                            f"{rope_coeff_head_tile_heads_per_cta}; expected one of (1, 2, 4, 8)."
                        )
                    elif rope_coeff_head_tile_token_tile not in (16, 32):
                        rope_coeff_head_tile_fallback_reason = (
                            "invalid HS_BLOCK_W4A2_ROPE_COEFF_TOKEN_TILE="
                            f"{rope_coeff_head_tile_token_tile}; expected one of (16, 32)."
                        )

                    if rope_coeff_head_tile_fallback_reason is not None:
                        effective_rope_score_backend_name = "kvhead-tile"
                        effective_rope_score_backend_code = 1
                        rope_coeff_head_tile_ran = False
                        self._block_w4a2_rope_score_rope_coeff_head_tile_fallback_calls += 1
                        self._decode_backend_stats["block_w4a2_rope_score_rope_coeff_head_tile_fallback_calls"] += 1
                        hs_profiler.set_value(
                            "block_w4a2_rope_last_coeff_head_tile_fallback",
                            {
                                "layer_idx": int(layer_idx),
                                "batch_idx": int(batch_idx),
                                "reason": str(rope_coeff_head_tile_fallback_reason),
                                "requested_backend": str(rope_score_backend_name),
                                "fallback_backend": "kvhead-tile",
                                "num_heads": int(num_heads),
                                "num_key_value_heads": int(num_kv_heads),
                                "heads_per_cta": int(rope_coeff_head_tile_heads_per_cta),
                                "token_tile": int(rope_coeff_head_tile_token_tile),
                            },
                        )
                        if self._block_rescue_w4a2_verbose_enabled():
                            print(
                                "[BlockW4A2RoPE] rope-coeff-head-tile fallback -> kvhead-tile: "
                                f"{rope_coeff_head_tile_fallback_reason}",
                                flush=True,
                            )

                rope_score_args = (
                    metadata.payload_view.arena,
                    metadata.payload_offsets,
                    metadata.payload_lengths,
                    metadata.token_chunk_indices,
                    metadata.token_local_indices,
                    metadata.rescue_indices_offsets,
                    metadata.rescue_values_offsets,
                    metadata.int4_scale_offsets,
                    metadata.int4_min_offsets,
                    metadata.int4_payload_offsets,
                    metadata.int2_scale_offsets,
                    metadata.int2_min_offsets,
                    metadata.int2_payload_offsets,
                    metadata.int4_block_ordinals,
                    metadata.int2_block_ordinals,
                    q_raw,
                    wk_q_packed,
                    wk_scale,
                    wk_min,
                    token_positions,
                    current_position_b,
                    rope_score_cos,
                    rope_score_sin,
                    int(metadata.hidden_dim),
                    int(metadata.chunk_tokens),
                    metadata_rescue_k,
                    int(metadata.encoded_len),
                    int(num_heads),
                    int(num_kv_heads),
                    int(head_dim),
                    int(wk_group_size),
                    float(softmax_scale),
                    wk_q_packed_reordered,
                    wk_scale_reordered,
                    wk_min_reordered,
                    wk_qsum_reordered,
                    int(effective_rope_score_backend_code),
                )
                if score_breakdown_enabled:
                    scores_b, rope_timing = _run_rope_score_call(
                        lambda: ext.score_wk_int4_rope_profiled(*rope_score_args),
                    )
                    self._record_block_rescue_w4a2_rope_score_breakdown(dict(rope_timing))
                else:
                    scores_b = _run_rope_score_call(
                        lambda: ext.score_wk_int4_rope(*rope_score_args),
                    )
                    self._block_w4a2_rope_score_backend_last = effective_rope_score_backend_name

                if rope_coeff_compare_enabled:
                    rope_score_compare_args = rope_score_args[:-1] + (1,)
                    scores_b_kvhead = ext.score_wk_int4_rope(*rope_score_compare_args)
                    self._compare_block_rescue_w4a2_rope_coeff_tensor(
                        scores_new=scores_b,
                        scores_ref=scores_b_kvhead,
                        layer_idx=int(layer_idx),
                        batch_idx=int(batch_idx),
                        encoded_len=int(metadata.encoded_len),
                        num_heads=int(num_heads),
                        num_key_value_heads=int(num_kv_heads),
                        head_dim=int(head_dim),
                    )
                if rope_coeff_head_tile_compare_enabled and rope_coeff_head_tile_ran:
                    rope_score_compare_args = rope_score_args[:-1] + (2,)
                    scores_b_reference = ext.score_wk_int4_rope(*rope_score_compare_args)
                    self._compare_block_rescue_w4a2_rope_coeff_head_tile_tensor(
                        scores_new=scores_b,
                        scores_ref=scores_b_reference,
                        layer_idx=int(layer_idx),
                        batch_idx=int(batch_idx),
                        encoded_len=int(metadata.encoded_len),
                        num_heads=int(num_heads),
                        num_key_value_heads=int(num_kv_heads),
                        head_dim=int(head_dim),
                    )

                self._block_rescue_w4a2_score_calls += 1
                self._block_w4a2_rope_per_batch_score_calls += 1
                self._decode_backend_stats["block_w4a2_rope_per_batch_score_calls"] += 1
                self._block_w4a2_rope_fused_score_calls += 1
                if rope_score_uses_reference_qhead:
                    self._block_w4a2_rope_score_reference_qhead_calls += 1
                elif rope_score_uses_coeff_reference:
                    self._block_w4a2_rope_score_rope_coeff_reference_calls += 1
                elif rope_packed_coeff_head_tile_ran:
                    if effective_rope_score_backend_name == "rope-packed-coeff-head-tile-v2b":
                        self._block_w4a2_rope_score_rope_packed_coeff_head_tile_v2b_calls += 1
                        self._decode_backend_stats["block_w4a2_rope_score_rope_packed_coeff_head_tile_v2b_calls"] += 1
                    elif effective_rope_score_backend_name in ("rope-packed-coeff-head-tile-v2", "rope-packed-dp4a-warp-tile"):
                        self._block_w4a2_rope_score_rope_packed_coeff_head_tile_v2_calls += 1
                        self._decode_backend_stats["block_w4a2_rope_score_rope_packed_coeff_head_tile_v2_calls"] += 1
                    else:
                        self._block_w4a2_rope_score_rope_packed_coeff_head_tile_calls += 1
                        self._decode_backend_stats["block_w4a2_rope_score_rope_packed_coeff_head_tile_calls"] += 1
                elif rope_coeff_head_tile_ran:
                    self._block_w4a2_rope_score_rope_coeff_head_tile_calls += 1
                    self._decode_backend_stats["block_w4a2_rope_score_rope_coeff_head_tile_calls"] += 1
                else:
                    self._block_w4a2_rope_score_kvhead_tile_calls += 1

                per_batch_scores.append(scores_b)
                encoded_lens.append(int(metadata.encoded_len))

            if not encoded_lens or len(set(encoded_lens)) != 1:
                raise RuntimeError(
                    "[BlockW4A2RoPE] non-uniform encoded lengths across batch are not supported yet: "
                    f"{encoded_lens}."
                )
            encoded_len = int(encoded_lens[0])
            if encoded_len > int(past_len):
                raise RuntimeError(f"[BlockW4A2RoPE] encoded_len exceeds past_len: {encoded_len} > {past_len}.")

            if scores_encoded is None:
                scores_encoded = torch.stack(per_batch_scores, dim=0).contiguous()
            else:
                scores_encoded = scores_encoded.contiguous()
            query_states_t = query_states.to(dtype=target_dtype)
            key_states_t = key_states.to(dtype=target_dtype)
            value_states_t = value_states.to(dtype=target_dtype)
            query_states_ref_t = None
            if query_states_ref is not None:
                query_states_ref_t = query_states_ref.to(device=device, dtype=target_dtype).contiguous()

            self._maybe_compare_block_rescue_w4a2_rope_q(
                layer_idx=layer_idx,
                query_states=query_states_t,
                query_states_ref=query_states_ref_t,
                query_states_source=query_states_source,
                query_states_ref_source=query_states_ref_source,
                softmax_scale=softmax_scale,
            )
            self._maybe_debug_block_rescue_w4a2_rope_layout_self_test(
                layer_idx=layer_idx,
                query_states=query_states_t,
                key_states=key_states_t,
                position_ids=current_position_ids,
                cos=cos,
                sin=sin,
                cos_2d=cos_2d,
                sin_2d=sin_2d,
                rope_apply_fn=rope_apply_fn,
                strict=strict,
            )

            q_rope = self._apply_llama_rope_positions(query_states_t, cos_2d, sin_2d, current_position_ids)
            key_states_rope = self._apply_llama_rope_positions(key_states_t, cos_2d, sin_2d, current_position_ids)
            q_rope_ref = None
            if query_states_ref_t is not None:
                q_rope_ref = self._apply_llama_rope_positions(query_states_ref_t, cos_2d, sin_2d, current_position_ids)

            score_compare_enabled = bool(self._block_rescue_w4a2_rope_score_compare_enabled())
            alpha_compare_enabled = bool(self._block_rescue_w4a2_rope_alpha_compare_enabled())
            encoded_value_compare_enabled = bool(self._block_rescue_w4a2_encoded_value_compare_enabled())
            final_compare_enabled = bool(self._block_rescue_w4a2_compare_enabled())
            need_reference_past = final_compare_enabled or (
                encoded_len > 0 and (score_compare_enabled or alpha_compare_enabled or encoded_value_compare_enabled)
            )
            k_ref = None
            v_ref = None
            if need_reference_past:
                if h_gpu_past is None:
                    compare_message = (
                        "[BlockW4A2RoPEDebug] score/alpha/value compare requires restored_hidden; "
                        "disable HS_COMPRESSED_ONLY_RESTORE for this debug run."
                    )
                    print(compare_message, flush=True)
                    if strict:
                        raise RuntimeError(compare_message)
                    score_compare_enabled = False
                    alpha_compare_enabled = False
                    encoded_value_compare_enabled = False
                    final_compare_enabled = False
                else:
                    k_ref, v_ref = self._project_past_kv_for_decode(
                        attn_module=attn_module,
                        h_gpu_past=h_gpu_past,
                        past_len=past_len,
                        target_dtype=target_dtype,
                        project_past_kv_fn=project_past_kv_fn,
                    )

            if score_compare_enabled and encoded_len > 0 and k_ref is not None:
                encoded_position_ids = position_history[:, :encoded_len]
                k_encoded_ref = self._apply_llama_rope_positions(
                    k_ref[:, :, :encoded_len, :].to(dtype=target_dtype),
                    cos_2d,
                    sin_2d,
                    encoded_position_ids,
                )
                k_encoded_ref = self._repeat_kv_like_llama(k_encoded_ref, num_kv_groups)
                scores_encoded_ref_fused = torch.matmul(q_rope, k_encoded_ref.transpose(2, 3))[:, :, 0, :].float()
                scores_encoded_ref_fused = scores_encoded_ref_fused * float(softmax_scale)
                score_metrics_fused = self._block_rescue_w4a2_tensor_diff_metrics(
                    scores_encoded.float(),
                    scores_encoded_ref_fused.float(),
                )
                hs_profiler.set_value(
                    "block_w4a2_rope_last_score_compare",
                    {
                        "layer_idx": int(layer_idx),
                        "backend": str(rope_score_backend_name),
                        "query_states_source": str(query_states_source),
                        "max_abs_error": score_metrics_fused["max_abs"],
                        "mean_abs_error": score_metrics_fused["mean_abs"],
                        "max_rel_error": score_metrics_fused["max_rel"],
                        "relative_error": score_metrics_fused["relative_error"],
                    },
                )
                print(
                    "[BlockW4A2RoPEScoreCompare] "
                    f"layer={layer_idx}, backend={rope_score_backend_name}, q_source={query_states_source}, "
                    f"score_shape={tuple(scores_encoded.shape)}, encoded_len={encoded_len}, softmax_scale={float(softmax_scale):.6e}, "
                    f"max_abs_err={score_metrics_fused['max_abs']:.6e}, mean_abs_err={score_metrics_fused['mean_abs']:.6e}, "
                    f"max_rel_err={score_metrics_fused['max_rel']:.6e}, relative_error={score_metrics_fused['relative_error']:.6e}",
                    flush=True,
                )
                if q_rope_ref is not None:
                    scores_encoded_ref_q = torch.matmul(q_rope_ref, k_encoded_ref.transpose(2, 3))[:, :, 0, :].float()
                    scores_encoded_ref_q = scores_encoded_ref_q * float(softmax_scale)
                    score_metrics_ref_q = self._block_rescue_w4a2_tensor_diff_metrics(
                        scores_encoded.float(),
                        scores_encoded_ref_q.float(),
                    )
                    hs_profiler.set_value(
                        "block_w4a2_rope_last_score_compare_reference_q",
                        {
                            "layer_idx": int(layer_idx),
                            "backend": str(rope_score_backend_name),
                            "query_states_ref_source": str(query_states_ref_source),
                            "max_abs_error": score_metrics_ref_q["max_abs"],
                            "mean_abs_error": score_metrics_ref_q["mean_abs"],
                            "max_rel_error": score_metrics_ref_q["max_rel"],
                            "relative_error": score_metrics_ref_q["relative_error"],
                        },
                    )
                    print(
                        "[BlockW4A2RoPEScoreCompare] "
                        f"layer={layer_idx}, backend={rope_score_backend_name}, q_source={query_states_ref_source}, "
                        f"score_shape={tuple(scores_encoded.shape)}, encoded_len={encoded_len}, softmax_scale={float(softmax_scale):.6e}, "
                        f"max_abs_err={score_metrics_ref_q['max_abs']:.6e}, mean_abs_err={score_metrics_ref_q['mean_abs']:.6e}, "
                        f"max_rel_err={score_metrics_ref_q['max_rel']:.6e}, relative_error={score_metrics_ref_q['relative_error']:.6e}",
                        flush=True,
                    )
                if strict and score_metrics_fused["max_abs"] > self._block_rescue_w4a2_compare_atol():
                    raise RuntimeError(
                        "[BlockW4A2RoPEScoreCompare] fused encoded-prefix score mismatch exceeds tolerance "
                        f"max_abs_err={score_metrics_fused['max_abs']:.6e}, atol={self._block_rescue_w4a2_compare_atol():.6e}."
                    )

            v_tail, k_tail = self._run_profiled_cuda_call(
                self._tail_kv_projection_event_pairs,
                lambda: self._m5_project_v_tail_and_k_tail(
                    attn_module=attn_module,
                    h_gpu_past=h_gpu_past,
                    past_len=past_len,
                    encoded_len=encoded_len,
                    target_dtype=target_dtype,
                    compressed_past=compressed_past,
                ),
            )

            tail_len = int(past_len) - encoded_len
            if tail_len > 0:
                tail_position_ids = position_history[:, encoded_len:int(past_len)]
                k_tail_rope = self._apply_llama_rope_positions(
                    k_tail.to(dtype=target_dtype),
                    cos_2d,
                    sin_2d,
                    tail_position_ids,
                )
                k_tail_rep = self._repeat_kv_like_llama(k_tail_rope, num_kv_groups)
                scores_tail = torch.matmul(q_rope, k_tail_rep.transpose(2, 3))[:, :, 0, :].float()
                scores_tail = scores_tail * float(softmax_scale)
                scores_past = torch.cat([scores_encoded.float(), scores_tail], dim=-1)
            else:
                scores_past = scores_encoded.float()

            current_k = self._repeat_kv_like_llama(key_states_rope, num_kv_groups)
            scores_current = torch.matmul(q_rope, current_k.transpose(2, 3))[:, :, 0, :].float()
            scores_current = scores_current * float(softmax_scale)

            scores_full = torch.cat([scores_past, scores_current], dim=-1).view(bsz, num_heads, 1, kv_seq_len)
            if attention_mask is not None:
                scores_full = scores_full + attention_mask.float()

            attn_weights = self._run_profiled_cuda_call(
                self._block_rescue_w4a2_softmax_event_pairs,
                lambda: self._run_profiled_cuda_call(
                    self._softmax_event_pairs,
                    lambda: torch.softmax(scores_full, dim=-1, dtype=torch.float32),
                ),
            ).to(query_states.dtype)

            attn_weights_ref_fused = None
            attn_weights_ref_q = None
            if (alpha_compare_enabled or encoded_value_compare_enabled) and k_ref is not None and v_ref is not None:
                if int(past_len) > 0:
                    past_position_ids = position_history[:, :int(past_len)]
                    k_past_ref_rope = self._apply_llama_rope_positions(
                        k_ref.to(dtype=target_dtype),
                        cos_2d,
                        sin_2d,
                        past_position_ids,
                    )
                else:
                    k_past_ref_rope = k_ref[:, :, :0, :].to(dtype=target_dtype)
                full_k_ref = torch.cat([k_past_ref_rope, key_states_rope], dim=2)
                full_k_ref = self._repeat_kv_like_llama(full_k_ref, num_kv_groups)
                scores_full_ref_fused = torch.matmul(q_rope, full_k_ref.transpose(2, 3)).float() * float(softmax_scale)
                if attention_mask is not None:
                    scores_full_ref_fused = scores_full_ref_fused + attention_mask.float()
                attn_weights_ref_fused = torch.softmax(scores_full_ref_fused, dim=-1, dtype=torch.float32).to(query_states.dtype)
                if q_rope_ref is not None:
                    scores_full_ref_q = torch.matmul(q_rope_ref, full_k_ref.transpose(2, 3)).float() * float(softmax_scale)
                    if attention_mask is not None:
                        scores_full_ref_q = scores_full_ref_q + attention_mask.float()
                    attn_weights_ref_q = torch.softmax(scores_full_ref_q, dim=-1, dtype=torch.float32).to(query_states.dtype)

            if alpha_compare_enabled and encoded_len > 0 and attn_weights_ref_fused is not None:
                alpha_actual = attn_weights[:, :, 0, :encoded_len].float()
                alpha_ref_fused = attn_weights_ref_fused[:, :, 0, :encoded_len].float()
                alpha_metrics = self._block_rescue_w4a2_tensor_diff_metrics(alpha_actual, alpha_ref_fused)
                hs_profiler.set_value(
                    "block_w4a2_rope_last_alpha_compare",
                    {
                        "layer_idx": int(layer_idx),
                        "query_states_source": str(query_states_source),
                        "max_abs_error": alpha_metrics["max_abs"],
                        "mean_abs_error": alpha_metrics["mean_abs"],
                        "max_rel_error": alpha_metrics["max_rel"],
                        "relative_error": alpha_metrics["relative_error"],
                    },
                )
                print(
                    "[BlockW4A2RoPEAlphaCompare] "
                    f"layer={layer_idx}, q_source={query_states_source}, alpha_shape={tuple(alpha_actual.shape)}, encoded_len={encoded_len}, "
                    f"max_abs_err={alpha_metrics['max_abs']:.6e}, mean_abs_err={alpha_metrics['mean_abs']:.6e}, "
                    f"max_rel_err={alpha_metrics['max_rel']:.6e}, relative_error={alpha_metrics['relative_error']:.6e}",
                    flush=True,
                )
                if attn_weights_ref_q is not None:
                    alpha_ref_q = attn_weights_ref_q[:, :, 0, :encoded_len].float()
                    alpha_ref_q_metrics = self._block_rescue_w4a2_tensor_diff_metrics(alpha_actual, alpha_ref_q)
                    hs_profiler.set_value(
                        "block_w4a2_rope_last_alpha_compare_reference_q",
                        {
                            "layer_idx": int(layer_idx),
                            "query_states_ref_source": str(query_states_ref_source),
                            "max_abs_error": alpha_ref_q_metrics["max_abs"],
                            "mean_abs_error": alpha_ref_q_metrics["mean_abs"],
                            "max_rel_error": alpha_ref_q_metrics["max_rel"],
                            "relative_error": alpha_ref_q_metrics["relative_error"],
                        },
                    )
                    print(
                        "[BlockW4A2RoPEAlphaCompare] "
                        f"layer={layer_idx}, q_source={query_states_ref_source}, alpha_shape={tuple(alpha_actual.shape)}, encoded_len={encoded_len}, "
                        f"max_abs_err={alpha_ref_q_metrics['max_abs']:.6e}, mean_abs_err={alpha_ref_q_metrics['mean_abs']:.6e}, "
                        f"max_rel_err={alpha_ref_q_metrics['max_rel']:.6e}, relative_error={alpha_ref_q_metrics['relative_error']:.6e}",
                        flush=True,
                    )

            per_batch_outputs = []
            for batch_idx in range(bsz):
                metadata = metadata_by_batch[batch_idx]

                if encoded_len == 0:
                    # Tail-only case: no encoded prefix value contribution.
                    encoded_out = torch.zeros(
                        (1, num_heads, 1, head_dim),
                        device=device,
                        dtype=target_dtype,
                    )
                else:
                    if metadata is None:
                        raise RuntimeError(
                            "[BlockW4A2RoPE] metadata is missing for non-empty encoded prefix."
                        )
                    if metadata.payload_view is None:
                        raise RuntimeError(
                            "[BlockW4A2RoPE] metadata.payload_view is missing for non-empty encoded prefix."
                        )

                    alpha = attn_weights[batch_idx, :, 0, :encoded_len].float().contiguous()
                    value_extra_kwargs = {
                        "cold_q2": torch.empty((0,), device=metadata.payload_view.arena.device, dtype=torch.uint8),
                        "cold_scale": torch.empty((0,), device=metadata.payload_view.arena.device, dtype=torch.float16),
                        "cold_min": torch.empty((0,), device=metadata.payload_view.arena.device, dtype=torch.float16),
                        "hot_q4": torch.empty((0,), device=metadata.payload_view.arena.device, dtype=torch.uint8),
                        "hot_scale": torch.empty((0,), device=metadata.payload_view.arena.device, dtype=torch.float16),
                        "hot_min": torch.empty((0,), device=metadata.payload_view.arena.device, dtype=torch.float16),
                        "hot_dim_block_ids": torch.empty((0,), device=metadata.payload_view.arena.device, dtype=torch.int32),
                        "hot_slot_by_dim_block": torch.empty((0,), device=metadata.payload_view.arena.device, dtype=torch.int32),
                        "hot_group_offsets": torch.empty((0,), device=metadata.payload_view.arena.device, dtype=torch.int32),
                        "hot_group_entries": torch.empty((0,), device=metadata.payload_view.arena.device, dtype=torch.int32),
                        "hot_active_dim_block_ids": torch.empty((0,), device=metadata.payload_view.arena.device, dtype=torch.int32),
                        "rescue_dims": torch.empty((0,), device=metadata.payload_view.arena.device, dtype=torch.int32),
                        "rescue_values": torch.empty((0,), device=metadata.payload_view.arena.device, dtype=torch.float16),
                        "head_group": int(value_weighted_head_group),
                        "rescue_approx": bool(rescue_approx_enabled),
                        "cold_nosync": bool(self._block_rescue_w4a2_cold_nosync_enabled()),
                        "hot_no_atomic": bool(hot_backend_name == "dense-no-atomic"),
                        "hot_backend_code": int(hot_backend_code),
                    }
                    if value_native_staging_required:
                        if self._block_rescue_w4a2_native_staging_prefetch_enabled():
                            self._maybe_prefetch_block_rescue_w4a2_native_staging(metadata)
                        native_staging = self._get_or_build_block_rescue_w4a2_native_staging(metadata)
                        if native_staging is None:
                            raise RuntimeError("[BlockW4A2RoPE] failed to build native staging for value backend.")
                        self._record_block_rescue_w4a2_hot_backend_profile(native_staging, hot_backend_name)
                        value_extra_kwargs.update({
                            "cold_q2": native_staging.cold_q2,
                            "cold_scale": native_staging.cold_scale,
                            "cold_min": native_staging.cold_min,
                            "hot_q4": native_staging.hot_q4,
                            "hot_scale": native_staging.hot_scale,
                            "hot_min": native_staging.hot_min,
                            "hot_dim_block_ids": native_staging.hot_dim_block_ids,
                            "hot_slot_by_dim_block": native_staging.hot_slot_by_dim_block,
                            "hot_group_offsets": native_staging.hot_group_offsets,
                            "hot_group_entries": native_staging.hot_group_entries,
                            "hot_active_dim_block_ids": native_staging.hot_active_dim_block_ids,
                            "rescue_dims": native_staging.rescue_dims,
                            "rescue_values": native_staging.rescue_values,
                        })

                    encoded_out = self._run_profiled_cuda_call(
                        self._block_rescue_w4a2_value_kernel_event_pairs,
                        lambda: ext.encoded_value_wv_int4(
                            metadata.payload_view.arena,
                            metadata.payload_offsets,
                            metadata.payload_lengths,
                            metadata.token_chunk_indices,
                            metadata.token_local_indices,
                            metadata.rescue_indices_offsets,
                            metadata.rescue_values_offsets,
                            metadata.int4_scale_offsets,
                            metadata.int4_min_offsets,
                            metadata.int4_payload_offsets,
                            metadata.int2_scale_offsets,
                            metadata.int2_min_offsets,
                            metadata.int2_payload_offsets,
                            metadata.int4_block_ordinals,
                            metadata.int2_block_ordinals,
                            alpha,
                            wv_q_packed,
                            wv_scale,
                            wv_min,
                            wv_qsum,
                            int(metadata.hidden_dim),
                            int(metadata.chunk_tokens),
                            int(metadata.outlier_k),
                            int(metadata.encoded_len),
                            int(num_heads),
                            int(num_kv_heads),
                            int(head_dim),
                            int(wv_group_size),
                            value_wv_backend=int(value_wv_backend_code),
                            value_weighted_backend=int(value_weighted_backend_code),
                            **value_extra_kwargs,
                        ),
                    )
                    self._block_rescue_w4a2_value_calls += 1
                    self._block_w4a2_rope_fused_value_calls += 1
                    if value_wv_backend_name == "parallel":
                        self._block_rescue_w4a2_value_wv_backend_parallel_calls += 1
                    else:
                        self._block_rescue_w4a2_value_wv_backend_reference_calls += 1
                    if value_weighted_backend_name == "block":
                        self._block_rescue_w4a2_value_weighted_backend_block_calls += 1
                    elif value_weighted_backend_name == "block-optimized":
                        self._block_rescue_w4a2_value_weighted_backend_block_optimized_calls += 1
                    else:
                        self._block_rescue_w4a2_value_weighted_backend_reference_calls += 1
                    encoded_out = encoded_out.to(dtype=target_dtype).view(1, num_heads, 1, head_dim)

                    if encoded_value_compare_enabled and v_ref is not None:
                        encoded_v_ref = v_ref[batch_idx:batch_idx + 1, :, :encoded_len, :].to(dtype=target_dtype)
                        encoded_v_ref = self._repeat_kv_like_llama(encoded_v_ref, num_kv_groups)
                        alpha_fused_b = alpha.view(1, num_heads, 1, encoded_len).to(dtype=target_dtype)
                        encoded_out_ref_fused = torch.matmul(alpha_fused_b, encoded_v_ref)
                        encoded_value_metrics = self._block_rescue_w4a2_tensor_diff_metrics(
                            encoded_out,
                            encoded_out_ref_fused,
                        )
                        hs_profiler.set_value(
                            "block_w4a2_last_encoded_value_compare",
                            {
                                "layer_idx": int(layer_idx),
                                "batch_idx": int(batch_idx),
                                "max_abs_error": encoded_value_metrics["max_abs"],
                                "mean_abs_error": encoded_value_metrics["mean_abs"],
                                "max_rel_error": encoded_value_metrics["max_rel"],
                                "relative_error": encoded_value_metrics["relative_error"],
                            },
                        )
                        print(
                            "[BlockW4A2EncodedValueCompare] "
                            f"layer={layer_idx}, batch={batch_idx}, alpha_source={query_states_source}, encoded_len={encoded_len}, "
                            f"max_abs_err={encoded_value_metrics['max_abs']:.6e}, mean_abs_err={encoded_value_metrics['mean_abs']:.6e}, "
                            f"max_rel_err={encoded_value_metrics['max_rel']:.6e}, relative_error={encoded_value_metrics['relative_error']:.6e}",
                            flush=True,
                        )
                        if attn_weights_ref_q is not None:
                            alpha_ref_b = attn_weights_ref_q[batch_idx:batch_idx + 1, :, :, :encoded_len].to(dtype=target_dtype)
                            encoded_out_ref_q = torch.matmul(alpha_ref_b, encoded_v_ref)
                            encoded_alpha_ref_metrics = self._block_rescue_w4a2_tensor_diff_metrics(
                                encoded_out_ref_fused,
                                encoded_out_ref_q,
                            )
                            print(
                                "[BlockW4A2EncodedValueCompare] "
                                f"layer={layer_idx}, batch={batch_idx}, compare=alpha_fused_vs_alpha_ref, encoded_len={encoded_len}, "
                                f"max_abs_err={encoded_alpha_ref_metrics['max_abs']:.6e}, mean_abs_err={encoded_alpha_ref_metrics['mean_abs']:.6e}, "
                                f"max_rel_err={encoded_alpha_ref_metrics['max_rel']:.6e}, relative_error={encoded_alpha_ref_metrics['relative_error']:.6e}",
                                flush=True,
                            )
                        if strict and encoded_value_metrics["max_abs"] > self._block_rescue_w4a2_compare_atol():
                            raise RuntimeError(
                                "[BlockW4A2EncodedValueCompare] encoded-prefix value mismatch exceeds tolerance "
                                f"max_abs_err={encoded_value_metrics['max_abs']:.6e}, atol={self._block_rescue_w4a2_compare_atol():.6e}."
                            )

                tail_current_v = torch.cat(
                    [v_tail[batch_idx : batch_idx + 1].to(dtype=target_dtype), value_states_t[batch_idx : batch_idx + 1]],
                    dim=2,
                )
                tail_current_v = self._repeat_kv_like_llama(tail_current_v, num_kv_groups)
                tail_current_weights = attn_weights[batch_idx : batch_idx + 1, :, :, encoded_len:]
                if int(tail_current_weights.size(-1)) != int(tail_current_v.size(2)):
                    raise RuntimeError(
                        "[BlockW4A2RoPE] tail/current length mismatch: "
                        f"weights={int(tail_current_weights.size(-1))}, v={int(tail_current_v.size(2))}"
                    )
                tail_current_out = self._run_profiled_cuda_call(
                    self._tail_current_matmul_event_pairs,
                    lambda: torch.matmul(tail_current_weights, tail_current_v),
                )
                per_batch_outputs.append(encoded_out + tail_current_out)

            attn_output = torch.cat(per_batch_outputs, dim=0)

            if final_compare_enabled:
                self._compare_block_rescue_w4a2_rope_attn_output(
                    attn_module=attn_module,
                    query_states=query_states_t,
                    key_states=key_states_t,
                    value_states=value_states_t,
                    h_gpu_past=h_gpu_past,
                    past_len=past_len,
                    position_history=position_history,
                    position_ids=current_position_ids,
                    attention_mask=attention_mask,
                    kv_seq_len=kv_seq_len,
                    cos_2d=cos_2d,
                    sin_2d=sin_2d,
                    attn_output=attn_output,
                    target_dtype=target_dtype,
                    project_past_kv_fn=project_past_kv_fn,
                    layer_idx=layer_idx,
                    query_states_source=query_states_source,
                    k_past_ref=k_ref,
                    v_past_ref=v_ref,
                )

            if self._block_rescue_w4a2_verbose_enabled():
                print(
                    "[BlockW4A2RoPE] fused compressed-domain decode path: "
                    f"layer={layer_idx}, batch={bsz}, past_len={past_len}, encoded_len={encoded_len}, "
                    f"tail_len={tail_len}, kv_seq_len={kv_seq_len}, num_heads={num_heads}, "
                    f"num_key_value_heads={num_kv_heads}, num_key_value_groups={num_kv_groups}, "
                    f"head_dim={head_dim}, chunk_tokens_hint={chunk_tokens_hint}",
                    flush=True,
                )

            if native_staging_scope_active:
                self._end_block_rescue_w4a2_native_staging_scope(current_layer_idx=layer_idx)
                native_staging_scope_active = False
            self._decode_backend_stats["block_w4a2_rope_fused_calls"] += 1
            self._decode_backend_stats["block_w4a2_calls"] += 1
            return HSAttentionRecomputeState(attn_output=attn_output, kv_seq_len=kv_seq_len)
        except Exception as exc:
            if native_staging_scope_active:
                self._end_block_rescue_w4a2_native_staging_scope(current_layer_idx=layer_idx)
                native_staging_scope_active = False
            self._block_w4a2_rope_fallback_calls += 1
            self._decode_backend_stats["block_w4a2_rope_fallback_calls"] += 1
            self._decode_backend_stats["block_w4a2_fallback_count"] += 1
            if self._block_rescue_w4a2_verbose_enabled() or no_fallback or strict:
                print(
                    "[BlockW4A2RoPE] ERROR: falling back from fused compressed-domain path: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
            if no_fallback or strict:
                raise
            return None

    def _maybe_prepare_decode_attention_block_rescue_w4a2_rope_transient(
        self,
        attn_module,
        compressed_past,
        query_states,
        query_states_ref=None,
        query_states_source: str = "query_projection_direct",
        query_states_ref_source: str = "query_projection_reference",
        key_states=None,
        value_states=None,
        h_gpu_past=None,
        attention_mask=None,
        kv_seq_len=0,
        past_len=0,
        position_ids=None,
        positional_policy: str = "rope",
        rope_apply_fn=None,
        project_past_kv_fn=None,
        compute_dtype=None,
        output_attentions=False,
    ):
        if output_attentions:
            return None
        if positional_policy != "rope":
            raise RuntimeError(
                "[BlockW4A2RoPE] Internal routing error: expected positional_policy='rope', "
                f"got {positional_policy!r}."
            )
        if query_states is None or query_states.dim() != 4 or int(query_states.size(2)) != 1:
            return None
        if compressed_past is None:
            return None
        if str(getattr(compressed_past, "codec_name", "")) != BLOCK_RESCUE_W4A2_CODEC_NAME:
            return None

        layer_idx = int(attn_module.layer_idx)
        device = query_states.device
        bsz = int(query_states.size(0))
        q_len = int(query_states.size(2))
        target_dtype = compute_dtype or value_states.dtype

        if int(attn_module.num_heads) % int(attn_module.num_key_value_heads) != 0:
            raise RuntimeError(
                "[BlockW4A2RoPE] Invalid GQA layout: "
                f"num_heads={int(attn_module.num_heads)}, num_key_value_heads={int(attn_module.num_key_value_heads)}."
            )
        if int(attn_module.num_key_value_groups) != int(attn_module.num_heads) // int(attn_module.num_key_value_heads):
            raise RuntimeError(
                "[BlockW4A2RoPE] num_key_value_groups does not match num_heads // num_key_value_heads: "
                f"{int(attn_module.num_key_value_groups)} != "
                f"{int(attn_module.num_heads) // int(attn_module.num_key_value_heads)}."
            )

        position_history = self._validate_block_rescue_w4a2_rope_positions(
            bsz=bsz,
            q_len=q_len,
            past_len=past_len,
            position_ids=position_ids,
            device=device,
        )
        current_position_ids = position_history[:, int(past_len):int(past_len) + q_len]
        rope_seq_len = int(position_history.max().item()) + 1 if position_history.numel() > 0 else 1
        _, _, cos_2d, sin_2d = self._get_cached_rope(
            attn_module,
            rope_seq_len,
            device,
            target_dtype,
        )

        h_past, encoded_len = self._build_block_rescue_w4a2_rope_past_hidden(
            compressed_past=compressed_past,
            h_gpu_past=h_gpu_past,
            bsz=bsz,
            past_len=past_len,
            layer_idx=layer_idx,
            device=device,
            dtype=target_dtype,
        )
        if int(h_past.size(1)) != int(past_len):
            raise RuntimeError(
                "[BlockW4A2RoPE] reconstructed transient hidden length mismatch: "
                f"{int(h_past.size(1))} != {int(past_len)}."
            )
        if int(encoded_len) > 0:
            self._encoded_prefix_materialized += 1

        k_past, v_past = self._project_past_kv_for_decode(
            attn_module=attn_module,
            h_gpu_past=h_past,
            past_len=past_len,
            target_dtype=target_dtype,
            project_past_kv_fn=project_past_kv_fn,
        )
        if int(encoded_len) > 0:
            self._encoded_kv_materialized += 1
        attn_output = self._compute_llama_rope_attention_output(
            attn_module=attn_module,
            query_states=query_states.to(dtype=target_dtype),
            key_states=key_states.to(dtype=target_dtype),
            value_states=value_states.to(dtype=target_dtype),
            k_past=k_past,
            v_past=v_past,
            position_history=position_history,
            position_ids=current_position_ids,
            attention_mask=attention_mask,
            kv_seq_len=kv_seq_len,
            cos_2d=cos_2d,
            sin_2d=sin_2d,
        )

        if self._block_rescue_w4a2_compare_enabled():
            self._compare_block_rescue_w4a2_rope_attn_output(
                attn_module=attn_module,
                query_states=query_states.to(dtype=target_dtype),
                key_states=key_states.to(dtype=target_dtype),
                value_states=value_states.to(dtype=target_dtype),
                h_gpu_past=h_gpu_past,
                past_len=past_len,
                position_history=position_history,
                position_ids=current_position_ids,
                attention_mask=attention_mask,
                kv_seq_len=kv_seq_len,
                cos_2d=cos_2d,
                sin_2d=sin_2d,
                attn_output=attn_output,
                target_dtype=target_dtype,
                project_past_kv_fn=project_past_kv_fn,
                layer_idx=layer_idx,
            )

        if self._block_rescue_w4a2_verbose_enabled():
            print(
                "[BlockW4A2RoPE] correctness-first transient decode path: "
                f"layer={layer_idx}, batch={bsz}, past_len={past_len}, encoded_len={encoded_len}, "
                f"tail_len={int(past_len) - int(encoded_len)}, kv_seq_len={kv_seq_len}, "
                f"num_heads={int(attn_module.num_heads)}, num_key_value_heads={int(attn_module.num_key_value_heads)}, "
                f"num_key_value_groups={int(attn_module.num_key_value_groups)}, head_dim={int(attn_module.head_dim)}",
                flush=True,
            )

        self._block_w4a2_rope_transient_calls += 1
        self._decode_backend_stats["block_w4a2_rope_transient_calls"] += 1
        self._decode_backend_stats["block_w4a2_calls"] += 1
        return HSAttentionRecomputeState(attn_output=attn_output, kv_seq_len=kv_seq_len)

    def _maybe_prepare_decode_attention_m3c_v_rebuild_no_rope(
        self,
        attn_module,
        compressed_past,
        query_states,
        key_states,
        value_states,
        h_gpu_past,
        attention_mask,
        kv_seq_len,
        past_len,
        project_past_kv_fn=None,
        compute_dtype=None,
        output_attentions=False,
    ):
        if os.environ.get("HS_M3C_COMPRESSED_SCORE_V_REBUILD", "0") != "1":
            return None

        if output_attentions:
            return None

        if compressed_past is None:
            return None

        if str(getattr(compressed_past, "codec_name", "")) != "grouped_asym_int2_outlier":
            return None

        if query_states.dim() != 4 or key_states.dim() != 4 or value_states.dim() != 4:
            return None

        if int(query_states.size(2)) != 1:
            return None

        layer_idx = int(attn_module.layer_idx)
        max_layer = int(os.environ.get("HS_M3C_COMPRESSED_SCORE_V_REBUILD_MAX_LAYER", "0"))
        if layer_idx > max_layer:
            return None

        try:
            bsz = int(query_states.size(0))
            use_int4_wk_score = os.environ.get("HS_M4_INT4_WK_SCORE_ATTN", "0") == "1"
            per_batch_scores = []
            encoded_lens = []

            if use_int4_wk_score:
                for batch_idx in range(bsz):
                    score_ret = self._m4_run_compressed_score_kernel_ds_int4_wk_asym_no_rope(
                        attn_module=attn_module,
                        compressed_past=compressed_past,
                        query_states=query_states,
                        batch_idx=batch_idx,
                    )
                    if score_ret is None:
                        raise RuntimeError(
                            "[HSOffload] decode_path=int4-wk-score requested but no-RoPE INT4 W_K score kernel "
                            f"could not produce scores for batch_idx={batch_idx}."
                        )
                    scores_b, encoded_len_b = score_ret
                    per_batch_scores.append(scores_b)
                    encoded_lens.append(int(encoded_len_b))
                self._decode_backend_stats["m4_int4_wk_score_attn_calls"] += 1
            else:
                for batch_idx in range(bsz):
                    scores_b, encoded_len_b = self._m3_run_compressed_score_no_rope_fp16_wk(
                        attn_module=attn_module,
                        compressed_past=compressed_past,
                        query_states=query_states,
                        target_dtype=compute_dtype or value_states.dtype,
                        batch_idx=batch_idx,
                    )
                    if scores_b is None:
                        return None
                    per_batch_scores.append(scores_b)
                    encoded_lens.append(int(encoded_len_b))

            if not encoded_lens:
                return None
            if len(set(encoded_lens)) != 1:
                raise RuntimeError(
                    "[M3CNoRoPE] non-uniform encoded lengths across batch are not supported yet: "
                    f"{encoded_lens}"
                )
            encoded_len = int(encoded_lens[0])
            scores_encoded = torch.stack(per_batch_scores, dim=0).contiguous()
            if encoded_len > past_len:
                raise RuntimeError(
                    f"[M3CNoRoPE] encoded_len exceeds past_len: {encoded_len} > {past_len}."
                )

            target_dtype = compute_dtype or value_states.dtype
            m5b_attn_enabled = (
                os.environ.get("HS_M5B_ENCODED_VALUE_ATTN", "0") == "1"
                and layer_idx <= int(os.environ.get("HS_M5B_ENCODED_VALUE_MAX_LAYER", "0"))
            )

            if m5b_attn_enabled:
                v_tail, k_tail = self._run_profiled_cuda_call(
                    self._tail_kv_projection_event_pairs,
                    lambda: self._m5_project_v_tail_and_k_tail(
                        attn_module=attn_module,
                        h_gpu_past=h_gpu_past,
                        past_len=past_len,
                        encoded_len=encoded_len,
                        target_dtype=target_dtype,
                        compressed_past=compressed_past,
                    ),
                )
                v_past = None
            else:
                v_past, k_tail = self._m3_project_v_past_and_k_tail(
                    attn_module=attn_module,
                    h_gpu_past=h_gpu_past,
                    past_len=past_len,
                    encoded_len=encoded_len,
                    target_dtype=target_dtype,
                )
                v_tail = None

            tail_len = past_len - encoded_len
            if tail_len > 0:
                k_tail_rep = self._repeat_kv_like_llama(
                    k_tail,
                    attn_module.num_key_value_groups,
                )
                scores_tail = torch.matmul(
                    query_states,
                    k_tail_rep.transpose(2, 3),
                )[:, :, 0, :].float()
                scores_past = torch.cat(
                    [scores_encoded.float(), scores_tail.float()],
                    dim=-1,
                )
            else:
                scores_past = scores_encoded.float()

            current_k = self._repeat_kv_like_llama(
                key_states,
                attn_module.num_key_value_groups,
            )
            scores_current = torch.matmul(
                query_states,
                current_k.transpose(2, 3),
            )[:, :, 0, :].float()

            scores_full_before_mask = torch.cat(
                [scores_past, scores_current],
                dim=-1,
            ).view(int(query_states.size(0)), attn_module.num_heads, 1, kv_seq_len)

            if attention_mask is not None:
                scores_full = scores_full_before_mask + attention_mask.float()
            else:
                scores_full = scores_full_before_mask

            attn_weights = self._run_profiled_cuda_call(
                self._softmax_event_pairs,
                lambda: torch.softmax(
                    scores_full,
                    dim=-1,
                    dtype=torch.float32,
                ),
            ).to(query_states.dtype)

            if m5b_attn_enabled:
                attn_output = self._m5b_try_encoded_value_attention_output(
                    attn_module=attn_module,
                    compressed_past=compressed_past,
                    attn_weights=attn_weights,
                    v_tail=v_tail,
                    value_states=value_states,
                    target_dtype=target_dtype,
                )
                if attn_output is None:
                    raise RuntimeError(
                        "[M5BNoRoPE] encoded value attention path was enabled but returned None."
                    )
            else:
                full_v = torch.cat([v_past, value_states], dim=2)
                full_v = self._repeat_kv_like_llama(
                    full_v,
                    attn_module.num_key_value_groups,
                )
                attn_output = torch.matmul(attn_weights, full_v)

            if os.environ.get("HS_M3C_COMPRESSED_SCORE_V_REBUILD_COMPARE", "1") == "1":
                k_ref, v_ref = self._project_past_kv_for_decode(
                    attn_module=attn_module,
                    h_gpu_past=h_gpu_past,
                    past_len=past_len,
                    target_dtype=target_dtype,
                    project_past_kv_fn=project_past_kv_fn,
                )

                full_k_ref = torch.cat([k_ref, key_states], dim=2)
                full_k_ref = self._repeat_kv_like_llama(
                    full_k_ref,
                    attn_module.num_key_value_groups,
                )
                scores_ref = torch.matmul(
                    query_states,
                    full_k_ref.transpose(2, 3),
                ).float()
                if attention_mask is not None:
                    scores_ref_masked = scores_ref + attention_mask.float()
                else:
                    scores_ref_masked = scores_ref

                full_v_ref = torch.cat([v_ref, value_states], dim=2)
                full_v_ref = self._repeat_kv_like_llama(
                    full_v_ref,
                    attn_module.num_key_value_groups,
                )
                attn_weights_ref = torch.softmax(
                    scores_ref_masked,
                    dim=-1,
                    dtype=torch.float32,
                ).to(query_states.dtype)
                attn_output_ref = torch.matmul(attn_weights_ref, full_v_ref)

                output_diff = (attn_output.float() - attn_output_ref.float()).abs()
                output_max_abs = float(output_diff.max().item())
                output_mean_abs = float(output_diff.mean().item())
                if not math.isfinite(output_max_abs) or not math.isfinite(output_mean_abs):
                    raise RuntimeError(
                        "[M3CCompressedScoreVRebuildNoRoPE] non-finite compare result"
                    )
                atol = float(os.environ.get("HS_M3C_COMPRESSED_SCORE_V_REBUILD_ATOL", "5e-2"))
                if output_max_abs > atol:
                    print(
                        "[M3CCompressedScoreVRebuildNoRoPE] WARNING: output mismatch exceeds tolerance "
                        f"output_max_abs={output_max_abs:.6e}, atol={atol:.6e}",
                        flush=True,
                    )
                    if os.environ.get("HS_M3C_COMPRESSED_SCORE_V_REBUILD_STRICT", "0") == "1":
                        raise RuntimeError(
                            "[M3CCompressedScoreVRebuildNoRoPE] output mismatch exceeds tolerance"
                        )

            if os.environ.get("HS_DECODE_PATH_VERBOSE", "0") == "1":
                print(
                    "[M3CCompressedScoreVRebuildNoRoPE] "
                    f"layer={layer_idx}, past_len={past_len}, encoded_len={encoded_len}, "
                    f"tail_len={tail_len}, kv_seq_len={kv_seq_len}, "
                    f"attn_output_shape={tuple(attn_output.shape)}",
                    flush=True,
                )

            self._decode_backend_stats["m3c_compressed_score_v_rebuild_no_rope_calls"] += 1
            return HSAttentionRecomputeState(
                attn_output=attn_output,
                kv_seq_len=kv_seq_len,
            )

        except Exception as exc:
            raise RuntimeError(
                "[M3CCompressedScoreVRebuildNoRoPE] no-fallback policy active: "
                f"{type(exc).__name__}: {exc}"
            )
    
    def _m5_weighted_hidden_sum_kernel(
        self,
        compressed_past,
        attn_weights,
        batch_idx: int = 0,
    ):
        ext = load_grouped_asym_int2_cuda_module()

        if compressed_past is None:
            return None, 0

        if str(getattr(compressed_past, "codec_name", "")) != "grouped_asym_int2_outlier":
            return None, 0

        if attn_weights is None or attn_weights.dim() != 4:
            return None, 0

        if int(attn_weights.size(2)) != 1:
            return None, 0

        bsz = int(attn_weights.size(0))
        if batch_idx < 0 or batch_idx >= bsz:
            return None, 0
        if batch_idx >= len(compressed_past.chunks_by_batch):
            return None, 0

        chunks = compressed_past.chunks_by_batch[batch_idx]
        if not chunks:
            return None, 0

        device = attn_weights.device
        metadata = self._get_or_build_compressed_batch_metadata(
            compressed_past=compressed_past,
            batch_idx=batch_idx,
            device=device,
            error_prefix="[M5WeightedHidden]",
            duration_attr="_m5_payload_stack_time_s",
        )
        if metadata is None:
            return None, 0

        payloads, token_starts, token_lens, encoded_len = metadata

        alpha_encoded = attn_weights[batch_idx, :, 0, :encoded_len].float().contiguous()

        z_kernel = self._run_profiled_cuda_call(
            self._m5_weighted_sum_kernel_event_pairs,
            lambda: ext.weighted_hidden_sum(
                payloads,
                token_starts,
                token_lens,
                alpha_encoded,
                int(encoded_len),
                int(compressed_past.hidden_dim),
                int(compressed_past.group_size),
                int(compressed_past.outlier_k),
            ),
        )

        return z_kernel, int(encoded_len)
            
    def _m5b_project_weighted_hidden_to_value_output(
        self,
        attn_module,
        z_hidden: torch.Tensor,
        target_dtype,
    ):
        if z_hidden is None or z_hidden.dim() != 2:
            raise RuntimeError(
                f"[M5B] z_hidden must be [num_heads, hidden_dim], got {None if z_hidden is None else tuple(z_hidden.shape)}"
            )

        device = z_hidden.device
        num_heads = int(attn_module.num_heads)
        num_kv_heads = int(attn_module.num_key_value_heads)
        head_dim = int(attn_module.head_dim)
        hidden_dim = int(z_hidden.size(1))
        num_kv_groups = int(attn_module.num_key_value_groups)

        if int(z_hidden.size(0)) != num_heads:
            raise RuntimeError(
                f"[M5B] z_hidden heads mismatch: {int(z_hidden.size(0))} != {num_heads}"
            )

        wv = self._m3_materialize_projection_weight(
            attn_module=attn_module,
            proj_name="v_proj",
            device=device,
            dtype=target_dtype or torch.float16,
        )

        expected_shape = (num_kv_heads * head_dim, hidden_dim)
        if tuple(wv.shape) != expected_shape:
            raise RuntimeError(
                f"[M5B] v_proj weight shape mismatch: {tuple(wv.shape)} != {expected_shape}"
            )

        wv = wv.view(num_kv_heads, head_dim, hidden_dim).contiguous()

        head_to_kv = (
            torch.arange(num_heads, device=device, dtype=torch.long)
            // max(1, num_kv_groups)
        )

        wv_by_head = wv.index_select(0, head_to_kv).float()
        z = z_hidden.float()

        encoded_out = torch.einsum("nh,ndh->nd", z, wv_by_head)

        return encoded_out.view(1, num_heads, 1, head_dim).to(
            dtype=target_dtype or torch.float16
        )
    
    def _m5c_project_weighted_hidden_to_value_output_ds_int4(
        self,
        attn_module,
        z_hidden: torch.Tensor,
        target_dtype,
    ):
        ext = load_grouped_asym_int2_cuda_module()

        if z_hidden is None or z_hidden.dim() != 2:
            raise RuntimeError(
                f"[M5C] z_hidden must be [num_heads, hidden_dim], got "
                f"{None if z_hidden is None else tuple(z_hidden.shape)}"
            )

        device = z_hidden.device
        num_heads = int(attn_module.num_heads)
        num_kv_heads = int(attn_module.num_key_value_heads)
        head_dim = int(attn_module.head_dim)
        hidden_dim = int(z_hidden.size(1))

        if int(z_hidden.size(0)) != num_heads:
            raise RuntimeError(
                f"[M5C] z_hidden heads mismatch: {int(z_hidden.size(0))} != {num_heads}"
            )

        descriptor_start = self._duration_start()
        try:
            desc = self._get_deepspeed_asym_int4_projection_descriptor_from_deconcat(
                attn_module=attn_module,
                proj_name="v_proj",
                device=device,
            )
        finally:
            self._accumulate_duration("_m5c_descriptor_time_s", descriptor_start)

        if desc is None:
            raise RuntimeError("[M5C] failed to extract DeepSpeed asymmetric INT4 v_proj descriptor")

        v_q_packed, v_scale, v_min, v_group_size = desc
        z_hidden_fp32 = z_hidden.float().contiguous()

        out = self._run_profiled_cuda_call(
            self._m5c_kernel_event_pairs,
            lambda: ext.weighted_hidden_to_value_ds_int4(
                z_hidden_fp32,
                v_q_packed,
                v_scale,
                v_min,
                int(hidden_dim),
                int(num_heads),
                int(num_kv_heads),
                int(head_dim),
                int(v_group_size),
            ),
        )

        return out.view(1, num_heads, 1, head_dim).to(dtype=target_dtype or torch.float16)

    def _m5b_try_encoded_value_attention_output(
        self,
        attn_module,
        compressed_past,
        attn_weights,
        v_tail,
        value_states,
        target_dtype,
    ):
        if os.environ.get("HS_M5B_ENCODED_VALUE_ATTN", "0") != "1":
            return None

        layer_idx = int(attn_module.layer_idx)
        max_layer = int(os.environ.get("HS_M5B_ENCODED_VALUE_MAX_LAYER", "0"))
        if layer_idx > max_layer:
            return None

        bsz = int(attn_weights.size(0))
        use_m5c = os.environ.get("HS_M5C_DS_INT4_WV_PROJ", "0") == "1"
        per_batch_outputs = []
        encoded_lens = []

        for batch_idx in range(bsz):
            z_hidden, encoded_len = self._m5_weighted_hidden_sum_kernel(
                compressed_past=compressed_past,
                attn_weights=attn_weights,
                batch_idx=batch_idx,
            )
            if z_hidden is None or encoded_len <= 0:
                return None

            if use_m5c:
                encoded_out = self._m5c_project_weighted_hidden_to_value_output_ds_int4(
                    attn_module=attn_module,
                    z_hidden=z_hidden,
                    target_dtype=target_dtype,
                )
            else:
                encoded_out = self._m5b_project_weighted_hidden_to_value_output(
                    attn_module=attn_module,
                    z_hidden=z_hidden,
                    target_dtype=target_dtype,
                )

            # OPT uses attention projection bias by default. For the encoded segment,
            # sum(alpha_i * (h_i @ Wv^T + b)) = (sum alpha_i h_i) @ Wv^T + (sum alpha_i) * b.
            v_proj = getattr(attn_module, "v_proj", None)
            v_bias = getattr(v_proj, "bias", None)
            if v_bias is not None:
                num_heads = int(attn_module.num_heads)
                num_kv_heads = int(attn_module.num_key_value_heads)
                head_dim = int(attn_module.head_dim)
                num_kv_groups = int(attn_module.num_key_value_groups)
                head_to_kv = (
                    torch.arange(num_heads, device=encoded_out.device, dtype=torch.long)
                    // max(1, num_kv_groups)
                )
                v_bias = v_bias.to(device=encoded_out.device, dtype=encoded_out.dtype)
                v_bias = v_bias.view(num_kv_heads, head_dim).index_select(0, head_to_kv)
                v_bias = v_bias.view(1, num_heads, 1, head_dim)
                alpha_sum = attn_weights[batch_idx : batch_idx + 1, :, :, :encoded_len].sum(
                    dim=-1,
                    keepdim=True,
                ).to(v_bias.dtype)
                encoded_out = encoded_out + alpha_sum * v_bias

            tail_current_v = torch.cat(
                [v_tail[batch_idx : batch_idx + 1], value_states[batch_idx : batch_idx + 1]],
                dim=2,
            )
            tail_current_v = self._repeat_kv_like_llama(
                tail_current_v,
                attn_module.num_key_value_groups,
            )

            tail_current_weights = attn_weights[batch_idx : batch_idx + 1, :, :, encoded_len:]

            if int(tail_current_weights.size(-1)) != int(tail_current_v.size(2)):
                raise RuntimeError(
                    "[M5B] tail/current length mismatch: "
                    f"weights={int(tail_current_weights.size(-1))}, "
                    f"v={int(tail_current_v.size(2))}"
                )

            tail_current_out = self._run_profiled_cuda_call(
                self._tail_current_matmul_event_pairs,
                lambda: torch.matmul(
                    tail_current_weights,
                    tail_current_v,
                ),
            )

            per_batch_outputs.append(encoded_out + tail_current_out)
            encoded_lens.append(int(encoded_len))

        if use_m5c:
            # Keep stats semantics as one logical M5C backend invocation per layer call.
            self._decode_backend_stats["m5c_ds_int4_wv_proj_calls"] += 1

        if len(set(encoded_lens)) != 1:
            raise RuntimeError(
                "[M5B] non-uniform encoded lengths across batch are not supported yet: "
                f"{encoded_lens}"
            )

        attn_output = torch.cat(per_batch_outputs, dim=0)
        self._decode_backend_stats["m5b_encoded_value_attn_calls"] += 1
        return attn_output
    
    def _get_deepspeed_asym_int4_projection_descriptor_from_deconcat(
        self,
        attn_module,
        proj_name: str,
        device,
    ):
        layer_idx = int(attn_module.layer_idx)
        proj_name = str(proj_name)

        if proj_name not in ("k_proj", "v_proj"):
            raise RuntimeError(f"[M5C] unsupported proj_name={proj_name!r}")

        cache_key = (
            "deepspeed_asym_projection",
            proj_name,
            layer_idx,
            str(device),
            int(attn_module.num_key_value_heads),
            int(attn_module.head_dim),
        )

        cached = self._m4_wk_int4_cache.get(cache_key)
        if cached is not None:
            return cached

        proj = getattr(attn_module, proj_name, None)
        p = getattr(proj, "weight", None)

        if p is None:
            return None

        if not bool(getattr(p, "weight_quantized", False)):
            return None

        if not hasattr(p, "deconcat"):
            return None

        q_view, q_scale, q_min = p.deconcat(p)

        out_dim = int(attn_module.num_key_value_heads * attn_module.head_dim)
        hidden_dim = int(self.config.hidden_dim)

        q_uint8 = q_view.contiguous().view(torch.uint8)

        expected_q_numel = out_dim * (hidden_dim // 2)
        if int(q_uint8.numel()) != expected_q_numel:
            raise RuntimeError(
                f"[M5C] DeepSpeed {proj_name} qweight size mismatch: "
                f"q_uint8.numel={int(q_uint8.numel())}, expected={expected_q_numel}, "
                f"q_view_shape={tuple(q_view.shape)}, q_view_dtype={q_view.dtype}"
            )

        q_packed = q_uint8.view(out_dim, hidden_dim // 2).contiguous()

        scale_numel = int(q_scale.numel())
        min_numel = int(q_min.numel())

        if scale_numel != min_numel:
            raise RuntimeError(
                f"[M5C] DeepSpeed {proj_name} scale/min numel mismatch: {scale_numel} != {min_numel}"
            )

        if scale_numel % out_dim != 0:
            raise RuntimeError(
                f"[M5C] DeepSpeed {proj_name} scale numel={scale_numel} "
                f"is not divisible by out_dim={out_dim}"
            )

        num_groups = scale_numel // out_dim
        if hidden_dim % num_groups != 0:
            raise RuntimeError(
                f"[M5C] Cannot infer group_size for {proj_name}: "
                f"hidden_dim={hidden_dim}, num_groups={num_groups}"
            )

        group_size = hidden_dim // num_groups

        q_packed = q_packed.to(device=device, dtype=torch.uint8, non_blocking=True).contiguous()
        q_scale = q_scale.contiguous().view(out_dim, num_groups).to(
            device=device,
            dtype=torch.float16,
            non_blocking=True,
        ).contiguous()
        q_min = q_min.contiguous().view(out_dim, num_groups).to(
            device=device,
            dtype=torch.float16,
            non_blocking=True,
        ).contiguous()

        print(
            "[M5CDeepSpeedDescriptor] deconcat ACCEPT "
            f"layer={layer_idx}, "
            f"proj={proj_name}, "
            f"q_packed_shape={tuple(q_packed.shape)}, "
            f"scale_shape={tuple(q_scale.shape)}, "
            f"min_shape={tuple(q_min.shape)}, "
            f"group_size={group_size}",
            flush=True,
        )

        if os.environ.get("HS_M5C_DS_V_DECONCAT_VALIDATE", "0") == "1":
            ref = self._m3_materialize_projection_weight(
                attn_module=attn_module,
                proj_name=proj_name,
                device=device,
                dtype=torch.float16,
            ).contiguous()

            q_view2, q_scale2, q_min2 = p.deconcat(p)

            deq = p.dequantizer.dequantize(
                q_view2.view(torch.uint8),
                q_scale2,
                q_min2,
            ).to(device=device, dtype=torch.float16).contiguous()

            deq = deq.view_as(ref)

            diff = (deq.float() - ref.float()).abs()
            max_abs = float(diff.max().item())
            mean_abs = float(diff.mean().item())

            print(
                "[M5CDeepSpeedDescriptor] deconcat validation "
                f"layer={layer_idx}, proj={proj_name}, "
                f"max_abs={max_abs:.6e}, mean_abs={mean_abs:.6e}",
                flush=True,
            )

            atol = float(os.environ.get("HS_M5C_DS_V_DECONCAT_VALIDATE_ATOL", "2e-2"))
            if not math.isfinite(max_abs) or max_abs > atol:
                raise RuntimeError(
                    "[M5CDeepSpeedDescriptor] deconcat validation failed "
                    f"layer={layer_idx}, proj={proj_name}, max_abs={max_abs:.6e}, atol={atol:.6e}"
                )

        desc = (q_packed, q_scale, q_min, int(group_size))
        self._m4_wk_int4_cache[cache_key] = desc
        return desc

    def _m4_get_deepspeed_wk_asym_descriptor_from_deconcat(
        self,
        attn_module,
        device,
    ):
        layer_idx = int(attn_module.layer_idx)

        cache_key = (
            "deepspeed_asym_wk",
            layer_idx,
            str(device),
            int(attn_module.num_key_value_heads),
            int(attn_module.head_dim),
        )

        cached = self._m4_wk_int4_cache.get(cache_key)
        if cached is not None:
            return cached

        k_proj = getattr(attn_module, "k_proj", None)
        p = getattr(k_proj, "weight", None)

        if p is None:
            return None

        if not bool(getattr(p, "weight_quantized", False)):
            return None

        if not hasattr(p, "deconcat"):
            return None

        q_view, q_scale, q_min = p.deconcat(p)

        out_dim = int(attn_module.num_key_value_heads * attn_module.head_dim)
        hidden_dim = int(self.config.hidden_dim)

        q_uint8 = q_view.contiguous().view(torch.uint8)

        expected_q_numel = out_dim * (hidden_dim // 2)
        if int(q_uint8.numel()) != expected_q_numel:
            raise RuntimeError(
                "[M4C] DeepSpeed qweight size mismatch: "
                f"q_uint8.numel={int(q_uint8.numel())}, expected={expected_q_numel}, "
                f"q_view_shape={tuple(q_view.shape)}, q_view_dtype={q_view.dtype}"
            )

        q_packed = q_uint8.view(out_dim, hidden_dim // 2).contiguous()

        scale_numel = int(q_scale.numel())
        min_numel = int(q_min.numel())

        if scale_numel != min_numel:
            raise RuntimeError(
                f"[M4C] DeepSpeed scale/min numel mismatch: {scale_numel} != {min_numel}"
            )

        if scale_numel % out_dim != 0:
            raise RuntimeError(
                f"[M4C] DeepSpeed scale numel={scale_numel} is not divisible by out_dim={out_dim}"
            )

        num_groups = scale_numel // out_dim
        if hidden_dim % num_groups != 0:
            raise RuntimeError(
                f"[M4C] Cannot infer group_size from hidden_dim={hidden_dim}, num_groups={num_groups}"
            )

        group_size = hidden_dim // num_groups

        q_scale = q_scale.contiguous().view(out_dim, num_groups).to(
            device=device,
            dtype=torch.float16,
            non_blocking=True,
        )
        q_min = q_min.contiguous().view(out_dim, num_groups).to(
            device=device,
            dtype=torch.float16,
            non_blocking=True,
        )
        q_packed = q_packed.to(
            device=device,
            dtype=torch.uint8,
            non_blocking=True,
        )

        q_groups = q_packed.contiguous().view(out_dim, num_groups, group_size // 2)
        wk_qsum = (
            torch.bitwise_right_shift(q_groups, 4).to(torch.int32).sum(dim=-1, dtype=torch.int32)
            + torch.bitwise_and(q_groups, 0x0F).to(torch.int32).sum(dim=-1, dtype=torch.int32)
        ).contiguous()

        print(
            "[M4CDeepSpeedDescriptor] deconcat ACCEPT "
            f"layer={layer_idx}, "
            f"q_packed_shape={tuple(q_packed.shape)}, "
            f"scale_shape={tuple(q_scale.shape)}, "
            f"min_shape={tuple(q_min.shape)}, "
            f"group_size={group_size}",
            flush=True,
        )

        if os.environ.get("HS_M4_DS_DECONCAT_VALIDATE", "0") == "1":
            wk_ref = self._m3_materialize_projection_weight(
                attn_module=attn_module,
                proj_name="k_proj",
                device=device,
                dtype=torch.float16,
            ).contiguous()

            q_view2, q_scale2, q_min2 = p.deconcat(p)

            wk_deq = p.dequantizer.dequantize(
                q_view2.view(torch.uint8),
                q_scale2,
                q_min2,
            ).to(device=device, dtype=torch.float16).contiguous()

            wk_deq = wk_deq.view_as(wk_ref)

            diff = (wk_deq.float() - wk_ref.float()).abs()
            max_abs = float(diff.max().item())
            mean_abs = float(diff.mean().item())

            print(
                "[M4CDeepSpeedDescriptor] deconcat validation "
                f"layer={layer_idx}, "
                f"max_abs={max_abs:.6e}, "
                f"mean_abs={mean_abs:.6e}",
                flush=True,
            )

            if not math.isfinite(max_abs) or max_abs > float(
                os.environ.get("HS_M4_DS_DECONCAT_VALIDATE_ATOL", "2e-2")
            ):
                raise RuntimeError(
                    "[M4CDeepSpeedDescriptor] deconcat validation failed "
                    f"layer={layer_idx}, max_abs={max_abs:.6e}"
                )

        wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered = self._m4_build_reordered_wk_descriptor(
            wk_q_packed=q_packed.contiguous(),
            wk_scale=q_scale.contiguous(),
            wk_min=q_min.contiguous(),
            wk_qsum=wk_qsum,
            num_key_value_heads=int(attn_module.num_key_value_heads),
            head_dim=int(attn_module.head_dim),
            wk_group_size=int(group_size),
        )

        desc = (
            q_packed.contiguous(),
            q_scale.contiguous(),
            q_min.contiguous(),
            int(group_size),
            wk_qsum,
            wk_q_packed_reordered,
            wk_scale_reordered,
            wk_min_reordered,
            wk_qsum_reordered,
        )

        self._m4_wk_int4_cache[cache_key] = desc
        return desc


    def _ash_fused_attn_requested(self) -> bool:
        return (
            self.store.codec_name == "adaptive_shared_hidden_int4"
            and self.decode_path == "fused-kernel"
            and self._env_flag_enabled("HS_ASH_FUSED_ATTN")
        )

    def _ash_fused_strict_enabled(self) -> bool:
        return self._env_flag_enabled("HS_ASH_FUSED_STRICT")

    def _ash_fused_verbose_enabled(self) -> bool:
        return self._env_flag_enabled("HS_ASH_FUSED_VERBOSE") or os.environ.get("HS_DECODE_PATH_VERBOSE", "0") == "1"

    def _qbclerp_fused_attn_requested(self) -> bool:
        return (
            self.store.codec_name == QBCLERP_CODEC_NAME
            and self.decode_path == "fused-kernel"
            and self._env_flag_enabled("HS_QBCLERP_FUSED_ATTN")
        )

    def _qbclerp_fused_strict_enabled(self) -> bool:
        return self._env_flag_enabled("HS_QBCLERP_FUSED_STRICT")

    def _qbclerp_fused_verbose_enabled(self) -> bool:
        return self._env_flag_enabled("HS_QBCLERP_FUSED_VERBOSE") or os.environ.get("HS_DECODE_PATH_VERBOSE", "0") == "1"

    def _qbclerp_vdelayed_attn_requested(self) -> bool:
        return (
            self.store.codec_name == QBCLERP_CODEC_NAME
            and self.decode_path == "rebuild_vdelayed"
            and self._env_flag_enabled("HS_QBCLERP_VDELAYED_ATTN")
        )

    def _qbclerp_vdelayed_strict_enabled(self) -> bool:
        return self._env_flag_enabled("HS_QBCLERP_VDELAYED_STRICT")

    def _qbclerp_vdelayed_verbose_enabled(self) -> bool:
        return self._env_flag_enabled("HS_QBCLERP_VDELAYED_VERBOSE") or os.environ.get("HS_DECODE_PATH_VERBOSE", "0") == "1"

    def _ash_fused_attention_mask_supported(
        self,
        attention_mask,
        *,
        bsz: int,
        q_len: int,
        expected_kv_len: int,
    ) -> tuple:
        if attention_mask is None:
            return True, ""
        if not torch.is_tensor(attention_mask):
            return False, f"attention_mask must be a tensor or None, got {type(attention_mask).__name__}"
        expected = (int(bsz), 1, int(q_len), int(expected_kv_len))
        if attention_mask.dim() != 4 or tuple(attention_mask.size()) != expected:
            return False, (
                "attention_mask shape is unsupported for ASH fused reference: "
                f"got {tuple(attention_mask.size())}, expected {expected}"
            )
        if attention_mask.dtype == torch.bool:
            return False, (
                "boolean attention_mask is not supported by ASH fused reference yet; "
                "expected an additive floating mask"
            )
        if not torch.is_floating_point(attention_mask):
            return False, (
                "attention_mask dtype is unsupported for ASH fused reference: "
                f"{attention_mask.dtype}; expected an additive floating mask"
            )
        return True, ""

    def _ash_fused_materialize_projection_weight(
        self,
        attn_module,
        proj_name: str,
        *,
        device=None,
        expected_hidden_dim: Optional[int] = None,
    ) -> tuple:
        self._decode_backend_stats["ash_fused_weight_materialize_calls"] += 1
        try:
            proj = getattr(attn_module, proj_name, None)
            if proj is None:
                raise RuntimeError(f"attention module has no {proj_name}")
            weight = getattr(proj, "weight", None)
            if weight is None:
                raise RuntimeError(f"{proj_name}.weight is missing")

            materializer = getattr(attn_module, "_hs_materialize_projection_weight", None)
            if materializer is None:
                materializer = getattr(type(attn_module), "_hs_materialize_projection_weight", None)
            if materializer is not None:
                weight = materializer(weight)
            elif hasattr(weight, "ds_id") or getattr(weight, "weight_quantized", False):
                raise RuntimeError(
                    f"{proj_name}.weight requires _hs_materialize_projection_weight for ZeRO/quantized materialization"
                )

            if not torch.is_tensor(weight):
                raise RuntimeError(f"{proj_name}.weight materializer returned {type(weight).__name__}, expected tensor")
            if weight.dim() != 2:
                raise RuntimeError(f"{proj_name}.weight must be 2D after materialization, got {tuple(weight.shape)}")

            num_kv_heads = int(getattr(attn_module, "num_key_value_heads", 0))
            head_dim = int(getattr(attn_module, "head_dim", 0))
            expected_rows = num_kv_heads * head_dim
            if expected_rows <= 0:
                raise RuntimeError("invalid num_key_value_heads/head_dim for materialized projection weight validation")
            if int(weight.size(0)) != expected_rows:
                raise RuntimeError(f"{proj_name}.weight rows {int(weight.size(0))} != expected {expected_rows}")
            if expected_hidden_dim is not None and int(weight.size(1)) != int(expected_hidden_dim):
                raise RuntimeError(
                    f"{proj_name}.weight hidden dim {int(weight.size(1))} != expected {int(expected_hidden_dim)}"
                )
            if weight.dtype not in (torch.float16, torch.bfloat16, torch.float32):
                raise RuntimeError(f"{proj_name}.weight dtype {weight.dtype} is unsupported for ASH fused reference")
            if device is not None and weight.device != device:
                weight = weight.to(device=device, non_blocking=True)
            if not weight.is_cuda:
                raise RuntimeError(f"{proj_name}.weight must be CUDA-resident after materialization, got {weight.device}")
            return weight.contiguous(), ""
        except Exception as exc:
            self._decode_backend_stats["ash_fused_weight_materialize_failures"] += 1
            return None, str(exc)

    def _ash_fused_preflight(
        self,
        *,
        attn_module,
        bsz: int,
        q_len: int,
        position_ids,
        attention_mask,
        expected_kv_len: int,
        output_attentions: bool,
    ) -> tuple:
        if not self._ash_fused_attn_requested():
            return False, "ASH fused attention is not requested"

        self._decode_backend_stats["ash_fused_preflight_calls"] += 1
        reasons = []
        layout = getattr(self.store, "ash_static_layout", None)
        if int(q_len) != 1:
            reasons.append(f"q_len={q_len} is not supported")
        if bool(output_attentions):
            reasons.append("output_attentions=True is not supported")
        if getattr(attn_module, "layer_idx", None) is None:
            reasons.append("attention module is missing layer_idx")
        if getattr(attn_module, "is_cross_attention", False):
            reasons.append("cross-attention is not supported")
        if not self._is_llama_rope_attention_module(attn_module):
            reasons.append("attention module is not LLaMA-compatible")
        else:
            try:
                if self._resolve_positional_policy(attn_module, None) != "rope":
                    reasons.append("positional policy is not rope")
            except Exception as exc:
                reasons.append(f"could not resolve positional policy: {exc}")
        if layout is None:
            reasons.append("ASH static layout is not initialized")
        if position_ids is None:
            reasons.append("position_ids is required")
        elif getattr(position_ids, "dim", lambda: -1)() != 2 or tuple(position_ids.size()) != (int(bsz), int(q_len)):
            reasons.append(f"position_ids shape {tuple(position_ids.size())} != {(int(bsz), int(q_len))}")
        if int(getattr(attn_module, "num_heads", 0)) <= 0 or int(getattr(attn_module, "num_key_value_heads", 0)) <= 0:
            reasons.append("num_heads/num_key_value_heads must be positive")
        elif int(attn_module.num_heads) % int(attn_module.num_key_value_heads) != 0:
            reasons.append("num_heads must be divisible by num_key_value_heads")
        head_dim = int(getattr(attn_module, "head_dim", 0))
        if head_dim <= 0:
            reasons.append("head_dim must be positive")
        elif head_dim > 256:
            reasons.append("reference fused kernel currently supports head_dim <= 256")
        mask_ok, mask_reason = self._ash_fused_attention_mask_supported(
            attention_mask,
            bsz=int(bsz),
            q_len=int(q_len),
            expected_kv_len=int(expected_kv_len),
        )
        if not mask_ok:
            reasons.append(mask_reason)
        try:
            from .ash_static_cuda import load_ash_static_cuda

            if load_ash_static_cuda(verbose=False) is None:
                reasons.append("CUDA extension _ash_static_cuda is not importable")
        except Exception as exc:
            reasons.append(f"CUDA extension _ash_static_cuda is not importable: {exc}")
        if layout is not None:
            device = layout.device
            for proj_name in ("k_proj", "v_proj"):
                _, reason = self._ash_fused_materialize_projection_weight(
                    attn_module,
                    proj_name,
                    device=device,
                    expected_hidden_dim=int(layout.hidden_dim),
                )
                if reason:
                    reasons.append(f"{proj_name} materialization failed: {reason}")

        if reasons:
            reason = "; ".join(str(r) for r in reasons if r)
            self._decode_backend_stats["ash_fused_preflight_fail"] += 1
            if self._ash_fused_strict_enabled():
                raise RuntimeError(f"[ASHFused] unsupported: {reason}")
            return False, reason
        self._decode_backend_stats["ash_fused_preflight_pass"] += 1
        return True, ""

    def _should_use_ash_fused_no_restore(
        self,
        attn_module,
        *,
        bsz: int,
        q_len: int,
        attention_mask,
        expected_kv_len: int,
        output_attentions: bool,
        position_ids=None,
    ) -> bool:
        ok, reason = self._ash_fused_preflight(
            attn_module=attn_module,
            bsz=int(bsz),
            q_len=int(q_len),
            position_ids=position_ids,
            attention_mask=attention_mask,
            expected_kv_len=int(expected_kv_len),
            output_attentions=bool(output_attentions),
        )
        if ok:
            return True
        if self._ash_fused_attn_requested():
            self._decode_backend_stats["ash_fused_fallback_count"] += 1
            if self._ash_fused_verbose_enabled():
                print(f"[ASHFused] fallback to rebuild before restore submission: {reason}", flush=True)
        return False

    def _build_ash_fused_decode_context(
        self,
        attn_module,
        decode_request: HSDecodeRequest,
    ) -> HSDecodeContext:
        bsz = int(decode_request.bsz)
        q_len = int(decode_request.q_len)
        position_ids = decode_request.position_ids
        attention_mask = decode_request.attention_mask
        cache_seqlens = decode_request.cache_seqlens
        cache_position = decode_request.cache_position
        if cache_seqlens is None or cache_position is None:
            raise RuntimeError("[ASHFused] decode request is missing cache_seqlens/cache_position.")
        if decode_request.past_key_values_length is None:
            raise RuntimeError("[ASHFused] decode request is missing past_key_values_length.")
        layout = getattr(self.store, "ash_static_layout", None)
        if layout is None:
            raise RuntimeError("[ASHFused] ASH static layout is missing for no-staging fused decode context.")
        if self.position_ids_history is None:
            raise RuntimeError("[ASHFused] position_ids_history is missing during decode.")
        if self.position_ids_history.size(0) != bsz:
            raise RuntimeError(
                f"[ASHFused] position_ids_history batch mismatch. Expected {bsz}, got {self.position_ids_history.size(0)}."
            )
        cache_position = cache_position.to(device=position_ids.device, dtype=position_ids.dtype)
        if not torch.equal(cache_position, position_ids):
            raise RuntimeError("[ASHFused] decode cache_position does not match current position_ids.")
        if not torch.equal(
            self.position_ids_history[:, -q_len:].to(
                device=cache_position.device,
                dtype=cache_position.dtype,
            ),
            cache_position,
        ):
            raise RuntimeError("[ASHFused] Current decode position_ids do not match position_ids_history.")
        past_lens = cache_seqlens.to(device=position_ids.device, dtype=torch.long)
        if past_lens.numel() != bsz:
            raise RuntimeError(f"[ASHFused] cache_seqlens batch size mismatch: {past_lens.numel()} != {bsz}.")
        restored_past_len = int(past_lens.max().item())
        expected_past_len = int(decode_request.past_key_values_length)
        layout_seq_len = int(layout.seq_len)
        if layout_seq_len != expected_past_len:
            raise RuntimeError(
                "[ASHFused] ASH static layout length does not match decode cache_seqlens snapshot: "
                f"layout_seq_len={layout_seq_len}, expected_past_len={expected_past_len}."
            )
        if not torch.all(past_lens == expected_past_len):
            raise RuntimeError(
                "[ASHFused] Current ASH fused shared-control-plane path requires synchronized cache_seqlens. "
                f"cache_seqlens={past_lens.tolist()}, expected={expected_past_len}."
            )
        store_seq_lens = self.store.seq_lens()
        if store_seq_lens is not None:
            store_seq_lens = store_seq_lens.to(device=past_lens.device, dtype=past_lens.dtype)
            if store_seq_lens.numel() != bsz:
                raise RuntimeError(
                    "[ASHFused] Hidden-store physical cursor batch size mismatch: "
                    f"{store_seq_lens.numel()} != {bsz}."
                )
            allowed = (store_seq_lens == past_lens) | (store_seq_lens == past_lens + q_len)
            if not torch.all(allowed):
                raise RuntimeError(
                    "[ASHFused] Hidden-store physical cursor is outside the valid decode-step window: "
                    f"store_seq_lens={store_seq_lens.tolist()}, cache_seqlens={past_lens.tolist()}, q_len={q_len}."
                )
        expected_history_len = expected_past_len + q_len
        if self.position_ids_history.size(1) != expected_history_len:
            raise RuntimeError(
                "[ASHFused] position_ids_history length is inconsistent with decode lengths: "
                f"{self.position_ids_history.size(1)} != {expected_history_len}."
            )
        self._decode_kv_seq_len(bsz, q_len, attention_mask, past_lens)
        layer_idx = int(attn_module.layer_idx)
        self.observe_decode_tensor(layer_idx, "past_lens", past_lens)
        self.observe_decode_tensor(layer_idx, "position_ids", position_ids)
        self.observe_decode_tensor(layer_idx, "position_ids_history", self.position_ids_history[:, :restored_past_len])
        self.observe_decode_tensor(layer_idx, "attention_mask", attention_mask)
        self.observe_decode_tensor(layer_idx, "h_gpu_past", None)
        return HSDecodeContext(
            h_gpu_past=None,
            past_lens=past_lens,
            restored_past_len=restored_past_len,
            compressed_past=None,
            ash_static_layout=layout,
        )

    def submit_decode_layer_work(
        self,
        attn_module,
        bsz: int,
        q_len: int,
        position_ids,
        attention_mask,
        output_attentions=False,
    ) -> LayerOverlapTicket:
        if q_len != 1:
            raise NotImplementedError("[HSOffload] Shared-control-plane decode currently supports q_len=1 only.")
        if position_ids is None:
            raise ValueError("[HSOffload] position_ids must be provided during decode.")
        if position_ids.dim() != 2 or tuple(position_ids.size()) != (bsz, q_len):
            raise ValueError(
                "[HSOffload] position_ids shape mismatch during decode: "
                f"expected {(bsz, q_len)}, got {tuple(position_ids.size())}."
            )
        if getattr(attn_module, "layer_idx", None) is None:
            raise ValueError("[HSOffload] attention module is missing layer_idx.")

        step_state = self._require_decode_step_state()
        if int(step_state.bsz) != int(bsz) or int(step_state.q_len) != int(q_len):
            raise RuntimeError(
                "[HSOffload] Decode layer request shape does not match the current decode step: "
                f"request={(int(bsz), int(q_len))}, step={(int(step_state.bsz), int(step_state.q_len))}."
            )
        layer_idx = int(attn_module.layer_idx)
        use_ash_fused_no_restore = self._should_use_ash_fused_no_restore(
            attn_module,
            bsz=int(bsz),
            q_len=int(q_len),
            position_ids=position_ids,
            attention_mask=attention_mask,
            expected_kv_len=step_state.kv_seq_len,
            output_attentions=bool(output_attentions),
        )
        past_kv_ticket = None if use_ash_fused_no_restore else self._peek_past_kv_prefetch_ticket(layer_idx)
        restore_ticket = (
            None
            if use_ash_fused_no_restore or past_kv_ticket is not None
            else self.submit_restore_ticket(layer_idx)
        )
        self._submitted_decode_layer_work_count += 1
        return LayerOverlapTicket(
            step=int(self.decode_past_len),
            layer_idx=layer_idx,
            decode_request=HSDecodeRequest(
                bsz=int(bsz),
                q_len=int(q_len),
                position_ids=position_ids,
                attention_mask=attention_mask,
                output_attentions=bool(output_attentions),
                cache_seqlens=step_state.cache_seqlens,
                cache_position=step_state.cache_position,
                past_key_values_length=step_state.past_key_values_length,
            ),
            restore_ticket=restore_ticket,
            past_kv_ticket=past_kv_ticket,
            weight_ticket=HSWorkTicket.ready("weight_prefetch", layer_idx),
            store_ticket=HSWorkTicket.ready("hidden_store", layer_idx),
        )

    def _build_decode_context_from_past_kv_prefetch(
        self,
        attn_module,
        decode_request: HSDecodeRequest,
        ticket: PastKVPrefetchTicket,
    ) -> HSDecodeContext:
        bsz = int(decode_request.bsz)
        q_len = int(decode_request.q_len)
        position_ids = decode_request.position_ids
        attention_mask = decode_request.attention_mask
        past_lens = ticket.past_lens
        if past_lens is None:
            raise RuntimeError("[HSOffload] past-KV prefetch ticket is missing past_lens.")
        if past_lens.numel() != bsz:
            raise ValueError(
                f"[HSOffload] Past-KV prefetch past_lens batch mismatch. Expected {bsz}, got {past_lens.numel()}."
            )
        if self.position_ids_history is None:
            raise RuntimeError("[HSOffload] position_ids_history is missing during past-KV prefetch consume.")
        if self.position_ids_history.size(0) != bsz:
            raise RuntimeError(
                f"[HSOffload] position_ids_history batch mismatch. Expected {bsz}, got {self.position_ids_history.size(0)}."
            )
        if not torch.equal(
            self.position_ids_history[:, -q_len:].to(device=position_ids.device, dtype=position_ids.dtype),
            position_ids,
        ):
            raise RuntimeError("[HSOffload] Current decode position_ids do not match position_ids_history.")

        cache_seqlens = decode_request.cache_seqlens
        if cache_seqlens is None:
            raise RuntimeError("[HSOffload] decode_request.cache_seqlens is missing.")
        cache_seqlens = cache_seqlens.to(device=past_lens.device, dtype=past_lens.dtype)
        if not torch.equal(past_lens, cache_seqlens):
            raise RuntimeError(
                "[HSOffload] past-KV prefetch past_lens do not match decode cache_seqlens: "
                f"prefetch={past_lens.tolist()}, cache_seqlens={cache_seqlens.tolist()}."
            )
        if decode_request.past_key_values_length is None:
            raise RuntimeError("[HSOffload] decode_request.past_key_values_length is missing.")
        expected_past_len = int(decode_request.past_key_values_length)
        restored_past_len = int(past_lens.max().item())
        if restored_past_len != expected_past_len or int(ticket.restored_past_len) != expected_past_len:
            raise RuntimeError(
                "[HSOffload] Past-KV prefetch length does not match decode sentinel length: "
                f"ticket={int(ticket.restored_past_len)}, past_lens={restored_past_len}, expected={expected_past_len}."
            )
        if not torch.all(past_lens == expected_past_len):
            raise RuntimeError(
                "[HSOffload] Shared-control-plane HS decode requires synchronized stored padded decode lengths. "
                f"Got per-batch past_lens={past_lens.tolist()}, expected all {expected_past_len}."
            )
        expected_history_len = expected_past_len + q_len
        if self.position_ids_history.size(1) != expected_history_len:
            raise RuntimeError(
                "[HSOffload] position_ids_history length is inconsistent with decode lengths: "
                f"{self.position_ids_history.size(1)} != {expected_history_len}."
            )
        self._decode_kv_seq_len(bsz, q_len, attention_mask, past_lens)
        layer_idx = int(attn_module.layer_idx)
        self.observe_decode_tensor(layer_idx, "past_lens", past_lens)
        self.observe_decode_tensor(layer_idx, "position_ids", position_ids)
        self.observe_decode_tensor(
            layer_idx,
            "position_ids_history",
            self.position_ids_history[:, :restored_past_len],
        )
        self.observe_decode_tensor(layer_idx, "attention_mask", attention_mask)
        self.observe_decode_tensor(layer_idx, "h_gpu_past", None)
        return HSDecodeContext(
            h_gpu_past=None,
            past_lens=past_lens,
            restored_past_len=restored_past_len,
            compressed_past=None,
            ash_static_layout=None,
        )

    def _validate_decode_context_from_restore(
        self,
        decode_request: HSDecodeRequest,
        h_gpu_past: Optional[torch.Tensor],
        past_lens: torch.Tensor,
        compressed_past,
        expected_past_len: int,
    ) -> None:
        """Slow-path correctness checks that read GPU tensor values (forces a
        device sync per call). Gated behind HS_PAST_KV_VALIDATE_CONTEXT; the
        steady-state decode contract (synchronized padded past lengths,
        position_ids_history bookkeeping) is otherwise trusted on the fast path.
        """
        bsz = int(decode_request.bsz)
        q_len = int(decode_request.q_len)
        position_ids = decode_request.position_ids
        attention_mask = decode_request.attention_mask

        if not torch.equal(
            self.position_ids_history[:, -q_len:].to(device=position_ids.device, dtype=position_ids.dtype),
            position_ids,
        ):
            raise RuntimeError("[HSOffload] Current decode position_ids do not match position_ids_history.")

        cache_seqlens = decode_request.cache_seqlens
        if cache_seqlens is None:
            raise RuntimeError("[HSOffload] decode_request.cache_seqlens is missing.")
        cache_seqlens = cache_seqlens.to(device=past_lens.device, dtype=past_lens.dtype)
        if not torch.equal(past_lens, cache_seqlens):
            raise RuntimeError(
                "[HSOffload] restored past_lens do not match decode cache_seqlens: "
                f"restored={past_lens.tolist()}, cache_seqlens={cache_seqlens.tolist()}."
            )
        restored_past_len = int(past_lens.max().item())
        if restored_past_len != expected_past_len:
            raise RuntimeError(
                "[HSOffload] Restored past length does not match decode sentinel length: "
                f"{restored_past_len} != {expected_past_len}."
            )
        if not torch.all(past_lens == expected_past_len):
            raise RuntimeError(
                "[HSOffload] Shared-control-plane HS decode currently requires synchronized stored padded decode lengths. "
                "HF-style EOS/pad continuation is supported, but packed effective-length timelines are not. "
                f"Got per-batch past_lens={past_lens.tolist()}, expected all {expected_past_len}."
            )
        store_seq_lens = self.store.seq_lens()
        if store_seq_lens is not None:
            store_seq_lens = store_seq_lens.to(device=past_lens.device, dtype=past_lens.dtype)
            if store_seq_lens.numel() != bsz:
                raise RuntimeError(
                    "[HSOffload] Hidden-store batch size does not match restored past lengths during decode: "
                    f"{store_seq_lens.numel()} != {bsz}."
                )
            allowed = (store_seq_lens == past_lens) | (store_seq_lens == past_lens + q_len)
            if not torch.all(allowed):
                raise RuntimeError(
                    "[HSOffload] Hidden-store physical cursor is outside the valid decode-step window: "
                    f"store_seq_lens={store_seq_lens.tolist()}, cache_seqlens={past_lens.tolist()}, q_len={q_len}."
                )
        self._decode_kv_seq_len(bsz, q_len, attention_mask, past_lens)
        if compressed_past is not None:
            if compressed_past.past_lens.numel() != bsz:
                raise RuntimeError(
                    "[HSOffload] Compressed past view batch mismatch: "
                    f"{compressed_past.past_lens.numel()} != {bsz}."
                )
            if int(compressed_past.max_past_len) != restored_past_len:
                raise RuntimeError(
                    "[HSOffload] Compressed past view length mismatch: "
                    f"{compressed_past.max_past_len} != {restored_past_len}."
                )

    def _build_decode_context_from_restore(
        self,
        attn_module,
        decode_request: HSDecodeRequest,
        restored: StagedRestore,
    ) -> HSDecodeContext:
        bsz = int(decode_request.bsz)
        q_len = int(decode_request.q_len)
        position_ids = decode_request.position_ids
        attention_mask = decode_request.attention_mask
        layer_idx = int(attn_module.layer_idx)

        with nvtx_range(f"HS_PAST_KV_BUILD_CONTEXT_L{layer_idx}"):
            if restored is None:
                raise RuntimeError(f"[HSOffload] Restore result for layer {attn_module.layer_idx} is missing.")
            h_gpu_past = restored.restored_hidden
            compressed_past = getattr(restored, "compressed_past", None)
            past_lens = restored.past_lens
            if past_lens.numel() != bsz:
                raise ValueError(
                    f"[HSOffload] Restored past lengths batch mismatch. Expected {bsz}, got {past_lens.numel()}."
                )
            if h_gpu_past is None:
                if compressed_past is None:
                    raise RuntimeError(
                        "[HSOffload] restored_hidden is None, but compressed_past is also missing."
                    )
                if not self.compressed_only_restore:
                    raise RuntimeError(
                        "[HSOffload] restored_hidden is None outside the fused compressed-only restore path."
                    )
            elif h_gpu_past.dim() != 3 or h_gpu_past.size(0) != bsz:
                raise RuntimeError(
                    "[HSOffload] Restored hidden payload shape mismatch during decode: "
                    f"expected batch {bsz}, got {tuple(h_gpu_past.size())}."
                )
            if self.position_ids_history is None:
                raise RuntimeError("[HSOffload] position_ids_history is missing during decode.")
            if self.position_ids_history.size(0) != bsz:
                raise RuntimeError(
                    f"[HSOffload] position_ids_history batch mismatch. Expected {bsz}, got {self.position_ids_history.size(0)}."
                )
            if decode_request.past_key_values_length is None:
                raise RuntimeError("[HSOffload] decode_request.past_key_values_length is missing.")
            # Fast path: trust the synchronized padded-past-length decode contract
            # instead of reading past_lens off the GPU (avoids a device sync here).
            # HS_PAST_KV_VALIDATE_CONTEXT=1 re-derives and cross-checks this value.
            expected_past_len = int(decode_request.past_key_values_length)
            restored_past_len = expected_past_len
            if h_gpu_past is not None and h_gpu_past.size(1) < restored_past_len:
                raise RuntimeError(
                    "[HSOffload] Restored hidden staging buffer is shorter than the reported past length: "
                    f"{h_gpu_past.size(1)} < {restored_past_len}."
                )
            expected_history_len = expected_past_len + q_len
            if self.position_ids_history.size(1) != expected_history_len:
                raise RuntimeError(
                    "[HSOffload] position_ids_history length is inconsistent with decode lengths: "
                    f"{self.position_ids_history.size(1)} != {expected_history_len}."
                )
            if compressed_past is not None:
                if not self._compressed_staging_logged:
                    if isinstance(compressed_past, QBCLERPPastView):
                        print(
                            "[HSOffload] M2 compressed staging view is active: "
                            f"codec={QBCLERP_CODEC_NAME}, "
                            f"max_past_len={compressed_past.max_past_len}, "
                            f"active_block_lens="
                            f"{compressed_past.active_block_lens.tolist() if compressed_past.active_block_lens is not None else None}",
                            flush=True,
                        )
                    elif isinstance(compressed_past, CompressedPastView):
                        print(
                            "[HSOffload] M2 compressed staging view is active: "
                            f"codec={compressed_past.codec_name}, "
                            f"chunks={compressed_past.encoded_chunk_count}, "
                            f"max_past_len={compressed_past.max_past_len}, "
                            f"group_size={compressed_past.group_size}, "
                            f"outlier_k={compressed_past.outlier_k}, "
                            f"active_tail_lens="
                            f"{compressed_past.active_tail_lens.tolist() if compressed_past.active_tail_lens is not None else None}",
                            flush=True,
                        )
                    self._compressed_staging_logged = True
                prebuild_device = None
                if h_gpu_past is not None:
                    prebuild_device = h_gpu_past.device
                elif getattr(compressed_past, "active_tail_gpu", None) is not None:
                    prebuild_device = compressed_past.active_tail_gpu.device
                else:
                    prebuild_device = compressed_past.past_lens.device
                self._prebuild_block_rescue_w4a2_metadata_for_compressed_past(
                    compressed_past=compressed_past,
                    device=prebuild_device,
                )

        if self._past_kv_validate_context_enabled():
            with nvtx_range(f"HS_PAST_KV_VALIDATE_CONTEXT_L{layer_idx}"):
                self._validate_decode_context_from_restore(
                    decode_request=decode_request,
                    h_gpu_past=h_gpu_past,
                    past_lens=past_lens,
                    compressed_past=compressed_past,
                    expected_past_len=expected_past_len,
                )

        self.observe_decode_tensor(layer_idx, "past_lens", past_lens)
        self.observe_decode_tensor(layer_idx, "position_ids", position_ids)
        self.observe_decode_tensor(
            layer_idx,
            "position_ids_history",
            self.position_ids_history[:, :restored_past_len],
        )
        self.observe_decode_tensor(layer_idx, "attention_mask", attention_mask)
        if h_gpu_past is not None:
            self.observe_decode_tensor(layer_idx, "h_gpu_past", h_gpu_past[:, :restored_past_len, :])
        else:
            self.observe_decode_tensor(layer_idx, "h_gpu_past", None)
        return HSDecodeContext(
            h_gpu_past=h_gpu_past,
            past_lens=past_lens,
            restored_past_len=restored_past_len,
            compressed_past=compressed_past,
            ash_static_layout=None,
        )

    def consume_decode_layer_work(self, layer_work: LayerOverlapTicket, attn_module) -> HSDecodeContext:
        if layer_work.layer_idx != int(attn_module.layer_idx):
            raise RuntimeError(
                "[HSOffload] Layer overlap ticket mismatch: "
                f"ticket={layer_work.layer_idx}, module={attn_module.layer_idx}."
            )
        if layer_work.past_kv_ticket is not None:
            context = self._build_decode_context_from_past_kv_prefetch(
                attn_module=attn_module,
                decode_request=layer_work.decode_request,
                ticket=layer_work.past_kv_ticket,
            )
        elif layer_work.restore_ticket is None:
            context = self._build_ash_fused_decode_context(
                attn_module=attn_module,
                decode_request=layer_work.decode_request,
            )
        else:
            restored = self.wait_restore_ticket(layer_work.restore_ticket)
            context = self._build_decode_context_from_restore(
                attn_module=attn_module,
                decode_request=layer_work.decode_request,
                restored=restored,
            )
        layer_work.context_ready = True
        self._consumed_decode_layer_work_count += 1
        return context

    def prepare_decode_context(
        self,
        attn_module,
        bsz: int,
        q_len: int,
        position_ids,
        attention_mask,
        output_attentions=False,
    ):
        layer_work = self.submit_decode_layer_work(
            attn_module=attn_module,
            bsz=bsz,
            q_len=q_len,
            position_ids=position_ids,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
        )
        return self.consume_decode_layer_work(layer_work, attn_module)

    def finish_decode_attention(
        self,
        context: HSDecodeContext,
        attn_module,
        query_states,
        query_states_ticket,
        wait_query_fn,
        query_states_ref=None,
        query_states_ref_source="query_projection_reference",
        key_states=None,
        value_states=None,
        position_ids=None,
        attention_mask=None,
        rope_apply_fn=None,
        positional_policy=None,
        output_attentions=False,
        project_past_kv_fn=None,
        compute_dtype=None,
    ):
        layer_idx = int(attn_module.layer_idx)
        self.observe_decode_tensor(layer_idx, "key_states_pre_rope", key_states)
        self.observe_decode_tensor(layer_idx, "value_states", value_states)
        return self._prepare_decode_attention_rebuild(
            attn_module=attn_module,
            query_states=query_states,
            query_states_ticket=query_states_ticket,
            wait_query_fn=wait_query_fn,
            query_states_ref=query_states_ref,
            query_states_ref_source=query_states_ref_source,
            key_states=key_states,
            value_states=value_states,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_lens=context.past_lens,
            h_gpu_past=context.h_gpu_past,
            rope_apply_fn=rope_apply_fn,
            positional_policy=positional_policy,
            project_past_kv_fn=project_past_kv_fn,
            compute_dtype=compute_dtype,
            compressed_past=context.compressed_past,
            ash_static_layout=context.ash_static_layout,
            output_attentions=output_attentions,
        )

    def prepare_decode_attention(
        self,
        attn_module,
        query_states,
        key_states,
        value_states,
        position_ids,
        attention_mask,
        rope_apply_fn,
        positional_policy=None,
        output_attentions=False,
    ):
        bsz, _, q_len, _ = query_states.shape
        context = self.prepare_decode_context(
            attn_module=attn_module,
            bsz=bsz,
            q_len=q_len,
            position_ids=position_ids,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
        )
        return self.finish_decode_attention(
            context=context,
            attn_module=attn_module,
            query_states=query_states,
            query_states_ticket=None,
            wait_query_fn=None,
            key_states=key_states,
            value_states=value_states,
            position_ids=position_ids,
            attention_mask=attention_mask,
            rope_apply_fn=rope_apply_fn,
            positional_policy=positional_policy,
            output_attentions=output_attentions,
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
        self._active_forward_event = None
        self._prefill_forward_count = 0
        self._decode_forward_count = 0
        self._decode_forward_index_in_generation = 0
        self._submitted_decode_layer_work_count = 0
        self._consumed_decode_layer_work_count = 0
        self._m4_kernel_event_pairs.clear()
        self._m4_batched_kernel_event_pairs.clear()
        self._m4_groupdot_kernel_event_pairs.clear()
        self._m4_groupdot_reordered_kernel_event_pairs.clear()
        self._m4_groupdot_dp4a_kernel_event_pairs.clear()
        self._m5_weighted_sum_kernel_event_pairs.clear()
        self._m5c_kernel_event_pairs.clear()
        self._block_rescue_w4a2_score_kernel_event_pairs.clear()
        self._block_rescue_w4a2_score_head_tile_event_pairs.clear()
        self._block_rescue_w4a2_opt_batch_score_event_pairs.clear()
        self._block_rescue_w4a2_rope_coeff_reference_event_pairs.clear()
        self._block_rescue_w4a2_rope_coeff_head_tile_event_pairs.clear()
        self._block_rescue_w4a2_value_kernel_event_pairs.clear()
        self._block_rescue_w4a2_native_staging_event_pairs.clear()
        self._block_rescue_w4a2_projection_kernel_event_pairs.clear()
        self._block_rescue_w4a2_softmax_event_pairs.clear()
        self._tail_kv_projection_event_pairs.clear()
        self._tail_current_matmul_event_pairs.clear()
        self._softmax_event_pairs.clear()
        self._past_kv_prefetch_project_event_pairs.clear()
        self._past_kv_prefetch_wait_event_pairs.clear()
        self._m4_payload_stack_time_s = 0.0
        self._m5_payload_stack_time_s = 0.0
        self._m5c_descriptor_time_s = 0.0
        self._block_rescue_w4a2_metadata_time_s = 0.0
        self._block_rescue_w4a2_metadata_lookup_time_s = 0.0
        self._block_rescue_w4a2_metadata_build_time_s = 0.0
        self._block_rescue_w4a2_native_staging_lookup_time_s = 0.0
        self._block_rescue_w4a2_descriptor_time_s = 0.0
        self._block_rescue_w4a2_metadata_cache_hit = 0
        self._block_rescue_w4a2_metadata_cache_miss = 0
        self._block_rescue_w4a2_metadata_build_calls = 0
        self._block_rescue_w4a2_metadata_reuse_calls = 0
        self._block_rescue_w4a2_native_staging_build_calls = 0
        self._block_rescue_w4a2_native_staging_reuse_calls = 0
        self._block_rescue_w4a2_native_staging_bytes_total = 0
        self._block_rescue_w4a2_native_staging_cache_hit = 0
        self._block_rescue_w4a2_native_staging_cache_miss = 0
        self._block_rescue_w4a2_native_staging_cache_evict = 0
        self._block_rescue_w4a2_native_staging_prefetch_attempts = 0
        self._block_rescue_w4a2_native_staging_prefetch_hits = 0
        self._block_rescue_w4a2_native_staging_prefetch_misses = 0
        self._block_rescue_w4a2_native_staging_prefetch_scheduled = 0
        self._block_rescue_w4a2_native_staging_prefetch_no_metadata = 0
        self._block_rescue_w4a2_native_staging_prefetch_already_ready = 0
        self._block_rescue_w4a2_native_staging_prefetch_already_inflight = 0
        self._block_rescue_w4a2_native_staging_prefetch_completed = 0
        self._block_rescue_w4a2_native_staging_prefetch_hit_ready = 0
        self._block_rescue_w4a2_native_staging_prefetch_hit_inflight = 0
        self._block_rescue_w4a2_native_staging_prefetch_wait_count = 0
        self._block_rescue_w4a2_native_staging_prefetch_stream_scheduled_bytes = 0
        self._block_rescue_w4a2_native_staging_prefetch_skip_no_layer = 0
        self._block_rescue_w4a2_native_staging_prefetch_skip_no_chunks = 0
        self._block_rescue_w4a2_native_staging_prefetch_failures = 0
        self._block_rescue_w4a2_native_staging_window_evicted_entries = 0
        self._block_rescue_w4a2_native_staging_prefetch_time_s = 0.0
        self._block_rescue_w4a2_metadata_num_chunks_total = 0
        self._block_rescue_w4a2_metadata_payload_bytes_total = 0
        self._block_rescue_w4a2_score_calls = 0
        self._block_rescue_w4a2_score_head_tile_calls = 0
        self._block_rescue_w4a2_score_head_tile_hot_calls = 0
        self._block_rescue_w4a2_score_head_tile_cold_calls = 0
        self._block_rescue_w4a2_score_head_tile_rescue_old_calls = 0
        self._block_rescue_w4a2_score_head_tile_heads_per_cta = 0
        self._block_rescue_w4a2_score_head_tile_fallback_calls = 0
        self._block_rescue_w4a2_score_head_tile_compare_calls = 0
        self._block_rescue_w4a2_score_head_tile_compare_failures = 0
        self._block_rescue_w4a2_score_head_tile_global_temp_bytes = 0
        self._block_rescue_w4a2_opt_batch_score_calls = 0
        self._block_rescue_w4a2_opt_batch_score_fallback_calls = 0
        self._block_rescue_w4a2_opt_batch_score_bsz_sum = 0
        self._block_rescue_w4a2_value_calls = 0
        self._block_w4a2_rope_fused_score_calls = 0
        self._block_w4a2_rope_fused_value_calls = 0
        self._block_w4a2_rope_transient_calls = 0
        self._block_w4a2_rope_fallback_calls = 0
        self._block_w4a2_rope_fused_empty_encoded_prefix_calls = 0
        self._block_w4a2_rope_score_reference_qhead_calls = 0
        self._block_w4a2_rope_score_kvhead_tile_calls = 0
        self._block_w4a2_rope_score_rope_coeff_reference_calls = 0
        self._block_w4a2_rope_score_rope_coeff_reference_fallback_calls = 0
        self._block_w4a2_rope_score_rope_coeff_compare_calls = 0
        self._block_w4a2_rope_score_rope_coeff_compare_failures = 0
        self._block_w4a2_rope_score_rope_coeff_global_temp_bytes = 0
        self._block_w4a2_rope_score_rope_coeff_head_tile_calls = 0
        self._block_w4a2_rope_score_rope_packed_coeff_head_tile_calls = 0
        self._block_w4a2_rope_score_rope_packed_coeff_head_tile_v2_calls = 0
        self._block_w4a2_rope_batch_score_enabled_last = 0
        self._block_w4a2_rope_batch_score_calls = 0
        self._block_w4a2_rope_batch_score_fallback_calls = 0
        self._block_w4a2_rope_per_batch_score_calls = 0
        self._block_w4a2_rope_batch_score_bsz_sum = 0
        self._block_w4a2_rope_batch_score_payload_arena_temp_bytes = 0
        self._block_w4a2_rope_batch_score_zero_copy_last = 0
        self._block_w4a2_rope_batch_score_multi_arena_calls = 0
        self._block_w4a2_rope_batch_score_single_arena_calls = 0
        self._block_w4a2_rope_batch_score_multi_arena_last = 0
        self._block_w4a2_rope_batch_score_time_s = 0.0
        self._block_w4a2_rope_batch_score_body_time_s = 0.0
        self._block_w4a2_rope_batch_score_rescue_correction_time_s = 0.0
        self._block_w4a2_rope_batch_score_last_fallback_reason = "unset"
        self._block_w4a2_rope_score_rope_coeff_head_tile_fallback_calls = 0
        self._block_w4a2_rope_score_rope_coeff_head_tile_compare_calls = 0
        self._block_w4a2_rope_score_rope_coeff_head_tile_compare_failures = 0
        self._block_w4a2_rope_score_rope_coeff_head_tile_heads_per_cta = 0
        self._block_w4a2_rope_score_rope_coeff_head_tile_token_tile = 0
        self._block_w4a2_rope_score_rope_coeff_head_tile_global_temp_bytes = 0
        self._block_w4a2_rope_score_backend_last = "unset"
        self._block_w4a2_rope_reference_qhead_debug_logged = False
        self._block_w4a2_rope_coeff_algebra_validate_done = False
        self._block_w4a2_rope_layout_self_test_done = False
        self._block_w4a2_wk_layout_compare_done = False
        self._encoded_prefix_materialized = 0
        self._encoded_kv_materialized = 0
        self._block_rescue_w4a2_value_wv_backend_reference_calls = 0
        self._block_rescue_w4a2_value_wv_backend_parallel_calls = 0
        self._block_rescue_w4a2_value_weighted_backend_reference_calls = 0
        self._block_rescue_w4a2_value_weighted_backend_block_calls = 0
        self._block_rescue_w4a2_value_weighted_backend_block_optimized_calls = 0
        self._block_w4a2_compact_native_tile_enabled = 0
        self._block_w4a2_compact_native_tile_kernel_calls = 0
        self._block_w4a2_legacy_native_staging_kernel_calls = 0
        self._block_w4a2_weighted_hidden_block_cuda_calls = 0
        self._block_w4a2_weighted_hidden_block_optimized_legacy_staging_calls = 0
        self._block_w4a2_weighted_hidden_block_optimized_compact_native_tile_calls = 0
        self._block_w4a2_weighted_hidden_block_optimized_compact_native_tile_fallback_to_block_calls = 0
        self._block_w4a2_transient_native_staging_build_calls = 0
        self._block_w4a2_transient_native_staging_bytes_total = 0
        self._block_w4a2_transient_native_staging_time_s = 0.0
        self._block_w4a2_compact_native_tile_temp_bytes = 0
        self._block_w4a2_payload_offset_dtype_int32_calls = 0
        self._block_w4a2_payload_offset_dtype_int64_calls = 0
        self._block_w4a2_payload_offset_runtime_cast_count = 0
        self._block_rescue_w4a2_hot_backend_code_last = -1
        self._block_rescue_w4a2_hot_backend_atomic_calls = 0
        self._block_rescue_w4a2_hot_backend_dense_no_atomic_calls = 0
        self._block_rescue_w4a2_hot_backend_grouped_no_atomic_calls = 0
        self._block_rescue_w4a2_hot_grouped_stats_count = 0
        self._block_rescue_w4a2_hot_grouped_num_entries_total = 0
        self._block_rescue_w4a2_hot_grouped_active_dim_blocks_total = 0
        self._block_rescue_w4a2_hot_grouped_num_dim_blocks_total = 0
        self._block_rescue_w4a2_score_compare_count = 0
        self._block_rescue_w4a2_score_compare_max_abs = 0.0
        self._block_rescue_w4a2_score_compare_mean_abs_total = 0.0
        self._block_rescue_w4a2_score_hot_compare_count = 0
        self._block_rescue_w4a2_score_hot_compare_max_abs = 0.0
        self._block_rescue_w4a2_score_hot_compare_mean_abs_total = 0.0
        self._reset_block_rescue_w4a2_score_breakdown_stats()
        self._reset_block_rescue_w4a2_rope_score_breakdown_stats()
        self._reset_block_rescue_w4a2_value_breakdown_stats()
        self._m4_batched_calls = 0
        self._m4_batched_float_calls = 0
        self._m4_groupdot_calls = 0
        self._m4_groupdot_reordered_calls = 0
        self._m4_groupdot_dp4a_calls = 0
        self._m4_per_batch_fallback_calls = 0
        self._m4_groupdot_compare_count = 0
        self._m4_groupdot_score_max_abs = 0.0
        self._m4_groupdot_score_mean_abs_total = 0.0
        self._m4_groupdot_guard_fail_no_ext = 0
        self._m4_groupdot_guard_fail_outlier_k = 0
        self._m4_groupdot_guard_fail_hidden_group_size = 0
        self._m4_groupdot_guard_fail_wk_group_size = 0
        self._m4_groupdot_guard_fail_hidden_dim = 0
        self._m4_groupdot_guard_fail_nonuniform_encoded_len = 0
        self._m4_groupdot_guard_fail_shape = 0
        self._m4_groupdot_reordered_guard_fail_no_ext = 0
        self._m4_groupdot_reordered_guard_fail_shape = 0
        self._m4_grouped_score_backend_dequant_calls = 0
        self._m4_grouped_score_backend_coeff_int2_calls = 0
        self._m4_grouped_coeff_backend_reference_calls = 0
        self._m4_grouped_coeff_backend_body_split_calls = 0
        self._m4_grouped_coeff_backend_fast_k0_calls = 0
        self._reset_m4_grouped_coeff_breakdown_stats()

    def profiler_summary(self):
        prefill_forward_time_s = self._event_pairs_time_seconds(self._prefill_forward_event_pairs)
        decode_forward_time_s = self._event_pairs_time_seconds(self._decode_forward_event_pairs)
        block_rescue_metadata_build_calls = max(int(self._block_rescue_w4a2_metadata_build_calls), 1)
        summary = {}
        summary.update(self.store.compression_profile())
        summary.update(self.staging.decompression_profile())
        block_rescue_native_staging_build_calls = max(self._block_rescue_w4a2_native_staging_build_calls, 0)
        block_rescue_native_staging_build_time_s = self._event_pairs_time_seconds(self._block_rescue_w4a2_native_staging_event_pairs)
        block_rescue_native_staging_lookup_time_s = float(self._block_rescue_w4a2_native_staging_lookup_time_s)
        block_rescue_native_staging_time_s = block_rescue_native_staging_build_time_s + block_rescue_native_staging_lookup_time_s
        block_rescue_native_staging_prefetch_wait_time_s = self._event_pairs_time_seconds(
            self._block_rescue_w4a2_native_staging_prefetch_wait_event_pairs
        )
        block_rescue_native_staging_cache_mode = self._block_rescue_w4a2_native_staging_cache_mode()
        block_w4a2_descriptor_cache_entries = float(self._block_rescue_w4a2_metadata_cache_live_entries())
        block_w4a2_descriptor_metadata_live_bytes = float(self._block_rescue_w4a2_descriptor_metadata_live_bytes())
        block_w4a2_payload_arena_live_bytes = float(self._block_rescue_w4a2_payload_arena_live_bytes())
        block_w4a2_metadata_payload_copy_live_bytes = float(self._block_rescue_w4a2_metadata_payload_copy_live_bytes())
        block_w4a2_duplicate_payload_copy_count = float(self._block_rescue_w4a2_duplicate_payload_copy_count())
        block_w4a2_native_staging_cache_entries = float(self._block_rescue_w4a2_native_staging_cache_live_entries())
        block_w4a2_native_staging_live_bytes = float(self._block_rescue_w4a2_native_staging_cache_live_bytes)
        block_w4a2_cold_q2_persistent_live_bytes = float(self._block_rescue_w4a2_cold_q2_persistent_live_bytes())
        block_w4a2_hot_q4_persistent_live_bytes = float(self._block_rescue_w4a2_hot_q4_persistent_live_bytes())
        block_w4a2_extension_debug_counters = self._block_rescue_w4a2_extension_debug_counters()
        self._block_w4a2_payload_offset_dtype_int32_calls = int(
            block_w4a2_extension_debug_counters.get(
                "payload_offset_dtype_int32_calls",
                self._block_w4a2_payload_offset_dtype_int32_calls,
            )
        )
        self._block_w4a2_payload_offset_dtype_int64_calls = int(
            block_w4a2_extension_debug_counters.get(
                "payload_offset_dtype_int64_calls",
                self._block_w4a2_payload_offset_dtype_int64_calls,
            )
        )
        self._block_w4a2_payload_offset_runtime_cast_count = int(
            block_w4a2_extension_debug_counters.get(
                "payload_offset_runtime_cast_count",
                self._block_w4a2_payload_offset_runtime_cast_count,
            )
        )
        self._block_w4a2_weighted_hidden_block_cuda_calls = int(
            block_w4a2_extension_debug_counters.get(
                "weighted_hidden_block_cuda_calls",
                self._block_w4a2_weighted_hidden_block_cuda_calls,
            )
        )
        self._block_w4a2_weighted_hidden_block_optimized_legacy_staging_calls = int(
            block_w4a2_extension_debug_counters.get(
                "weighted_hidden_block_optimized_legacy_staging_calls",
                self._block_w4a2_weighted_hidden_block_optimized_legacy_staging_calls,
            )
        )
        self._block_w4a2_weighted_hidden_block_optimized_compact_native_tile_calls = int(
            block_w4a2_extension_debug_counters.get(
                "weighted_hidden_block_optimized_compact_native_tile_calls",
                self._block_w4a2_weighted_hidden_block_optimized_compact_native_tile_calls,
            )
        )
        self._block_w4a2_weighted_hidden_block_optimized_compact_native_tile_fallback_to_block_calls = int(
            block_w4a2_extension_debug_counters.get(
                "weighted_hidden_block_optimized_compact_native_tile_fallback_to_block_calls",
                self._block_w4a2_weighted_hidden_block_optimized_compact_native_tile_fallback_to_block_calls,
            )
        )
        self._block_w4a2_transient_native_staging_build_calls = int(
            block_w4a2_extension_debug_counters.get(
                "transient_native_staging_build_calls",
                self._block_w4a2_transient_native_staging_build_calls,
            )
        )
        self._block_w4a2_transient_native_staging_bytes_total = int(
            block_w4a2_extension_debug_counters.get(
                "transient_native_staging_bytes_total",
                self._block_w4a2_transient_native_staging_bytes_total,
            )
        )
        self._block_w4a2_transient_native_staging_time_s = float(
            block_w4a2_extension_debug_counters.get(
                "transient_native_staging_time_us",
                int(round(self._block_w4a2_transient_native_staging_time_s * 1_000_000.0)),
            )
        ) / 1_000_000.0
        block_w4a2_arena_path_enabled = float(self._block_rescue_w4a2_arena_path_enabled())
        anchor_delta_codec_enabled = self.store.codec_name == ANCHOR_DELTA_INT4_CODEC_NAME
        anchor_delta_score_backend_last_code = int(
            self._decode_backend_stats.get("anchor_delta_score_backend_last", 0)
        )
        anchor_delta_score_backend_last = {
            1: "torch",
            2: "cuda",
        }.get(anchor_delta_score_backend_last_code, "none")
        summary.update(
            {
                "prefill_forward_gpu_time_s": prefill_forward_time_s,
                "prefill_forward_count": float(self._prefill_forward_count),
                "prefill_forward_avg_gpu_time_s": prefill_forward_time_s / max(self._prefill_forward_count, 1),
                "decode_forward_gpu_time_s": decode_forward_time_s,
                "decode_forward_count": float(self._decode_forward_count),
                "decode_forward_avg_gpu_time_s": decode_forward_time_s / max(self._decode_forward_count, 1),
                "decode_layer_work_submit_count": float(self._submitted_decode_layer_work_count),
                "decode_layer_work_consume_count": float(self._consumed_decode_layer_work_count),
                "ash_fused_route_calls": float(self._decode_backend_stats.get("ash_fused_route_calls", 0)),
                "ash_fused_kernel_calls": float(self._decode_backend_stats.get("ash_fused_kernel_calls", 0)),
                "ash_fused_preflight_calls": float(self._decode_backend_stats.get("ash_fused_preflight_calls", 0)),
                "ash_fused_preflight_pass": float(self._decode_backend_stats.get("ash_fused_preflight_pass", 0)),
                "ash_fused_preflight_fail": float(self._decode_backend_stats.get("ash_fused_preflight_fail", 0)),
                "ash_fused_weight_materialize_calls": float(self._decode_backend_stats.get("ash_fused_weight_materialize_calls", 0)),
                "ash_fused_weight_materialize_failures": float(self._decode_backend_stats.get("ash_fused_weight_materialize_failures", 0)),
                "ash_fused_fallback_count": float(self._decode_backend_stats.get("ash_fused_fallback_count", 0)),
                "ash_fused_late_failures": float(self._decode_backend_stats.get("ash_fused_late_failures", 0)),
                "ash_fused_compare_count": float(self._decode_backend_stats.get("ash_fused_compare_count", 0)),
                "ash_fused_compare_failures": float(self._decode_backend_stats.get("ash_fused_compare_failures", 0)),
                "ash_fused_compare_max_abs": float(self._decode_backend_stats.get("ash_fused_compare_max_abs", 0.0)),
                "ash_fused_compare_rel_l2": float(self._decode_backend_stats.get("ash_fused_compare_rel_l2", 0.0)),
                "ash_fused_seq_len_total": float(self._decode_backend_stats.get("ash_fused_seq_len_total", 0)),
                "ash_fused_batch_size_total": float(self._decode_backend_stats.get("ash_fused_batch_size_total", 0)),
                "qbclerp_fused_route_calls": float(self._decode_backend_stats.get("qbclerp_fused_route_calls", 0)),
                "qbclerp_fused_kernel_calls": float(self._decode_backend_stats.get("qbclerp_fused_kernel_calls", 0)),
                "qbclerp_fused_preflight_calls": float(self._decode_backend_stats.get("qbclerp_fused_preflight_calls", 0)),
                "qbclerp_fused_preflight_pass": float(self._decode_backend_stats.get("qbclerp_fused_preflight_pass", 0)),
                "qbclerp_fused_preflight_fail": float(self._decode_backend_stats.get("qbclerp_fused_preflight_fail", 0)),
                "qbclerp_fused_weight_materialize_calls": float(self._decode_backend_stats.get("qbclerp_fused_weight_materialize_calls", 0)),
                "qbclerp_fused_weight_materialize_failures": float(self._decode_backend_stats.get("qbclerp_fused_weight_materialize_failures", 0)),
                "qbclerp_fused_fallback_count": float(self._decode_backend_stats.get("qbclerp_fused_fallback_count", 0)),
                "qbclerp_fused_late_failures": float(self._decode_backend_stats.get("qbclerp_fused_late_failures", 0)),
                "qbclerp_fused_compare_count": float(self._decode_backend_stats.get("qbclerp_fused_compare_count", 0)),
                "qbclerp_fused_compare_failures": float(self._decode_backend_stats.get("qbclerp_fused_compare_failures", 0)),
                "qbclerp_fused_compare_max_abs": float(self._decode_backend_stats.get("qbclerp_fused_compare_max_abs", 0.0)),
                "qbclerp_fused_compare_rel_l2": float(self._decode_backend_stats.get("qbclerp_fused_compare_rel_l2", 0.0)),
                "qbclerp_fused_seq_len_total": float(self._decode_backend_stats.get("qbclerp_fused_seq_len_total", 0)),
                "qbclerp_fused_batch_size_total": float(self._decode_backend_stats.get("qbclerp_fused_batch_size_total", 0)),
                "qbclerp_vdelayed_route_calls": float(self._decode_backend_stats.get("qbclerp_vdelayed_route_calls", 0)),
                "qbclerp_vdelayed_kernel_calls": float(self._decode_backend_stats.get("qbclerp_vdelayed_kernel_calls", 0)),
                "qbclerp_vdelayed_preflight_calls": float(self._decode_backend_stats.get("qbclerp_vdelayed_preflight_calls", 0)),
                "qbclerp_vdelayed_preflight_pass": float(self._decode_backend_stats.get("qbclerp_vdelayed_preflight_pass", 0)),
                "qbclerp_vdelayed_preflight_fail": float(self._decode_backend_stats.get("qbclerp_vdelayed_preflight_fail", 0)),
                "qbclerp_vdelayed_weight_materialize_calls": float(self._decode_backend_stats.get("qbclerp_vdelayed_weight_materialize_calls", 0)),
                "qbclerp_vdelayed_weight_materialize_failures": float(self._decode_backend_stats.get("qbclerp_vdelayed_weight_materialize_failures", 0)),
                "qbclerp_vdelayed_fallback_count": float(self._decode_backend_stats.get("qbclerp_vdelayed_fallback_count", 0)),
                "qbclerp_vdelayed_late_failures": float(self._decode_backend_stats.get("qbclerp_vdelayed_late_failures", 0)),
                "qbclerp_vdelayed_v_projection_calls": float(self._decode_backend_stats.get("qbclerp_vdelayed_v_projection_calls", 0)),
                "past_kv_prefetch_enabled": float(self._past_kv_submit != "none"),
                "past_decompress_submit": self._past_decompress_submit,
                "past_kv_submit": self._past_kv_submit,
                "past_kv_prefetch_chunk_tokens": float(self._past_kv_chunk_tokens()),
                "past_kv_prefetch_submit_count": float(self._decode_backend_stats.get("past_kv_prefetch_submit_count", 0)),
                "past_kv_prefetch_hit_count": float(self._decode_backend_stats.get("past_kv_prefetch_hit_count", 0)),
                "past_kv_prefetch_fallback_count": float(self._decode_backend_stats.get("past_kv_prefetch_fallback_count", 0)),
                "past_kv_prefetch_skip_count": float(self._decode_backend_stats.get("past_kv_prefetch_skip_count", 0)),
                "past_kv_prefetch_error_count": float(self._decode_backend_stats.get("past_kv_prefetch_error_count", 0)),
                "past_kv_restore_async_enabled": float(self._past_kv_restore_async_submit_enabled()),
                "past_kv_restore_async_submit_count": float(self._decode_backend_stats.get("past_kv_restore_async_submit_count", 0)),
                "past_kv_restore_worker_job_count": float(self._decode_backend_stats.get("past_kv_restore_worker_job_count", 0)),
                "past_kv_restore_worker_issue_restore_count": float(self._decode_backend_stats.get("past_kv_restore_worker_issue_restore_count", 0)),
                "past_kv_restore_worker_reuse_restore_count": float(self._decode_backend_stats.get("past_kv_restore_worker_reuse_restore_count", 0)),
                "past_kv_restore_worker_attach_resident_count": float(self._decode_backend_stats.get("past_kv_restore_worker_attach_resident_count", 0)),
                "past_kv_restore_worker_attach_nonresident_count": float(self._decode_backend_stats.get("past_kv_restore_worker_attach_nonresident_count", 0)),
                "past_kv_restore_worker_error_count": float(self._decode_backend_stats.get("past_kv_restore_worker_error_count", 0)),
                "past_kv_restore_enqueue_wait_count": float(self._decode_backend_stats.get("past_kv_restore_enqueue_wait_count", 0)),
                "past_kv_restore_enqueue_timeout_count": float(self._decode_backend_stats.get("past_kv_restore_enqueue_timeout_count", 0)),
                "past_kv_restore_async_queue_depth_peak": float(self._decode_backend_stats.get("past_kv_restore_async_queue_depth_peak", 0)),
                "past_kv_restore_async_submit_time_s": float(self._decode_backend_stats.get("past_kv_restore_async_submit_time_s", 0.0)),
                "past_kv_restore_worker_issue_time_s": float(self._decode_backend_stats.get("past_kv_restore_worker_issue_time_s", 0.0)),
                "resident_past_kv_continuation_attach_count": float(self._decode_backend_stats.get("resident_past_kv_continuation_attach_count", 0)),
                "resident_past_kv_restore_reuse_count": float(self._decode_backend_stats.get("resident_past_kv_restore_reuse_count", 0)),
                "resident_past_kv_projection_enqueue_count": float(self._decode_backend_stats.get("resident_past_kv_projection_enqueue_count", 0)),
                "resident_past_kv_ready_count": float(self._decode_backend_stats.get("resident_past_kv_ready_count", 0)),
                "resident_past_kv_fallback_count": float(self._decode_backend_stats.get("resident_past_kv_fallback_count", 0)),
                "nonresident_past_kv_enabled": float(self._past_kv_nonresident_requested()),
                "nonresident_past_kv_weight_prefetch_submit_count": float(self._decode_backend_stats.get("nonresident_past_kv_weight_prefetch_submit_count", 0)),
                "nonresident_past_kv_continuation_attach_count": float(self._decode_backend_stats.get("nonresident_past_kv_continuation_attach_count", 0)),
                "nonresident_past_kv_projection_enqueue_count": float(self._decode_backend_stats.get("nonresident_past_kv_projection_enqueue_count", 0)),
                "nonresident_past_kv_ready_count": float(self._decode_backend_stats.get("nonresident_past_kv_ready_count", 0)),
                "nonresident_past_kv_fallback_count": float(self._decode_backend_stats.get("nonresident_past_kv_fallback_count", 0)),
                "wkv_prefetch_available_fastpath_count": float(self._decode_backend_stats.get("wkv_prefetch_available_fastpath_count", 0)),
                "wkv_prefetch_inflight_reuse_count": float(self._decode_backend_stats.get("wkv_prefetch_inflight_reuse_count", 0)),
                "wkv_prefetch_not_available_fetch_count": float(self._decode_backend_stats.get("wkv_prefetch_not_available_fetch_count", 0)),
                "wkv_prefetch_host_wait_submit_count": float(self._decode_backend_stats.get("wkv_prefetch_host_wait_submit_count", 0)),
                "wkv_prefetch_submit_duration": float(self._decode_backend_stats.get("wkv_prefetch_submit_duration", 0.0)),
                "nonres_enqueue_wait_wkv_thread_duration": float(self._decode_backend_stats.get("nonres_enqueue_wait_wkv_thread_duration", 0.0)),
                "past_kv_prefetch_wait_time_s": self._event_pairs_time_seconds(self._past_kv_prefetch_wait_event_pairs),
                "past_kv_prefetch_project_time_s": self._event_pairs_time_seconds(self._past_kv_prefetch_project_event_pairs),
                "num_layers": float(self.store.num_layers),
                "cpu_encoded_bytes": float(self.store.cpu_encoded_bytes()),
                "gpu_active_tail_live_bytes": float(self.store.gpu_active_tail_live_bytes()),
                "gpu_active_tail_alloc_bytes": float(self.store.gpu_active_tail_alloc_bytes()),
                "stored_seq_len": float(self.store.seq_len()),
                "decode_hidden_prefetch_overlap_enabled": float(self.decode_hidden_prefetch_overlap),
                "async_hidden_offload_enabled": float(self.async_hidden_offload),
                "async_hidden_compression_enabled": float(self.async_hidden_compression),
                "compressed_only_restore_enabled": float(self.compressed_only_restore),
                "anchor_delta_codec_enabled": float(anchor_delta_codec_enabled),
                "anchor_delta_rebuild_restore_enabled": float(anchor_delta_codec_enabled and self.decode_path == "rebuild"),
                "anchor_delta_compressed_staging_enabled": float(
                    anchor_delta_codec_enabled and bool(getattr(self.config, "compressed_staging", False))
                ),
                "anchor_delta_compressed_only_restore_enabled": float(
                    anchor_delta_codec_enabled and self.compressed_only_restore
                ),
                "anchor_delta_compressed_only_restore_count": float(
                    self._decode_backend_stats.get("anchor_delta_compressed_only_restore_count", 0)
                ),
                "anchor_delta_materialize_from_compressed_count": float(
                    self._decode_backend_stats.get("anchor_delta_materialize_from_compressed_count", 0)
                ),
                "anchor_delta_materialize_from_compressed_time_s": float(
                    self._decode_backend_stats.get("anchor_delta_materialize_from_compressed_time_s", 0.0)
                ),
                "anchor_delta_compressed_block_count": float(summary.get("compressed_block_count", 0.0))
                if anchor_delta_codec_enabled else 0.0,
                "anchor_delta_codec_input_bytes": float(summary.get("codec_input_bytes", 0.0))
                if anchor_delta_codec_enabled else 0.0,
                "anchor_delta_codec_output_bytes": float(summary.get("codec_output_bytes", 0.0))
                if anchor_delta_codec_enabled else 0.0,
                "anchor_delta_codec_compression_ratio": float(summary.get("codec_compression_ratio", 0.0))
                if anchor_delta_codec_enabled else 0.0,
                "anchor_delta_codec_compressed_size_ratio": float(summary.get("codec_compressed_size_ratio", 0.0))
                if anchor_delta_codec_enabled else 0.0,
                "anchor_delta_score_cuda_calls": float(self._decode_backend_stats.get("anchor_delta_score_cuda_calls", 0)),
                "anchor_delta_route_calls": float(self._decode_backend_stats.get("anchor_delta_route_calls", 0)),
                "anchor_delta_value_rebuild_calls": float(self._decode_backend_stats.get("anchor_delta_value_rebuild_calls", 0)),
                "anchor_delta_full_reference_calls": float(self._decode_backend_stats.get("anchor_delta_full_reference_calls", 0)),
                "anchor_delta_score_torch_calls": float(self._decode_backend_stats.get("anchor_delta_score_torch_calls", 0)),
                "anchor_delta_score_anchor_torch_calls": float(self._decode_backend_stats.get("anchor_delta_score_anchor_torch_calls", 0)),
                "anchor_delta_score_tail_torch_calls": float(self._decode_backend_stats.get("anchor_delta_score_tail_torch_calls", 0)),
                "anchor_delta_score_cuda_time_s": float(self._decode_backend_stats.get("anchor_delta_score_cuda_time_s", 0.0)),
                "anchor_delta_score_torch_time_s": float(self._decode_backend_stats.get("anchor_delta_score_torch_time_s", 0.0)),
                "anchor_delta_score_anchor_torch_time_s": float(self._decode_backend_stats.get("anchor_delta_score_anchor_torch_time_s", 0.0)),
                "anchor_delta_score_tail_torch_time_s": float(self._decode_backend_stats.get("anchor_delta_score_tail_torch_time_s", 0.0)),
                "anchor_delta_value_p_delta_cuda_calls": float(self._decode_backend_stats.get("anchor_delta_value_p_delta_cuda_calls", 0)),
                "anchor_delta_value_p_delta_torch_calls": float(self._decode_backend_stats.get("anchor_delta_value_p_delta_torch_calls", 0)),
                "anchor_delta_value_p_delta_compare_count": float(self._decode_backend_stats.get("anchor_delta_value_p_delta_compare_count", 0)),
                "anchor_delta_value_p_delta_compare_failures": float(self._decode_backend_stats.get("anchor_delta_value_p_delta_compare_failures", 0)),
                "anchor_delta_value_p_delta_compare_max_abs": float(self._decode_backend_stats.get("anchor_delta_value_p_delta_compare_max_abs", 0.0)),
                "anchor_delta_value_p_delta_compare_rel_l2": float(self._decode_backend_stats.get("anchor_delta_value_p_delta_compare_rel_l2", 0.0)),
                "anchor_delta_value_p_delta_cuda_time_s": float(self._decode_backend_stats.get("anchor_delta_value_p_delta_cuda_time_s", 0.0)),
                "anchor_delta_value_p_delta_torch_time_s": float(self._decode_backend_stats.get("anchor_delta_value_p_delta_torch_time_s", 0.0)),
                "anchor_delta_score_backend_last": anchor_delta_score_backend_last,
                "anchor_delta_kernel_compare_count": float(self._decode_backend_stats.get("anchor_delta_kernel_compare_count", 0.0)),
                "anchor_delta_kernel_compare_failures": float(self._decode_backend_stats.get("anchor_delta_kernel_compare_failures", 0.0)),
                "anchor_delta_kernel_compare_max_abs": float(self._decode_backend_stats.get("anchor_delta_kernel_compare_max_abs", 0.0)),
                "anchor_delta_kernel_compare_mean_abs": float(self._decode_backend_stats.get("anchor_delta_kernel_compare_mean_abs", 0.0)),
                "anchor_delta_kernel_compare_rel_l2": float(self._decode_backend_stats.get("anchor_delta_kernel_compare_rel_l2", 0.0)),
                "anchor_delta_model_score_compare_count": float(self._decode_backend_stats.get("anchor_delta_model_score_compare_count", 0.0)),
                "anchor_delta_model_score_compare_failures": float(self._decode_backend_stats.get("anchor_delta_model_score_compare_failures", 0.0)),
                "anchor_delta_model_score_compare_max_abs": float(self._decode_backend_stats.get("anchor_delta_model_score_compare_max_abs", 0.0)),
                "anchor_delta_model_score_compare_mean_abs": float(self._decode_backend_stats.get("anchor_delta_model_score_compare_mean_abs", 0.0)),
                "anchor_delta_model_score_compare_rel_l2": float(self._decode_backend_stats.get("anchor_delta_model_score_compare_rel_l2", 0.0)),
                "anchor_delta_model_output_compare_count": float(self._decode_backend_stats.get("anchor_delta_model_output_compare_count", 0.0)),
                "anchor_delta_model_output_compare_failures": float(self._decode_backend_stats.get("anchor_delta_model_output_compare_failures", 0.0)),
                "anchor_delta_model_output_compare_max_abs": float(self._decode_backend_stats.get("anchor_delta_model_output_compare_max_abs", 0.0)),
                "anchor_delta_model_output_compare_mean_abs": float(self._decode_backend_stats.get("anchor_delta_model_output_compare_mean_abs", 0.0)),
                "anchor_delta_model_output_compare_rel_l2": float(self._decode_backend_stats.get("anchor_delta_model_output_compare_rel_l2", 0.0)),
                "anchor_delta_score_compare_count": float(
                    self._decode_backend_stats.get("anchor_delta_score_compare_count", 0)
                ),
                "anchor_delta_score_compare_failures": float(
                    self._decode_backend_stats.get("anchor_delta_score_compare_failures", 0)
                ),
                "anchor_delta_score_compare_max_abs": float(
                    self._decode_backend_stats.get("anchor_delta_score_compare_max_abs", 0.0)
                ),
                "anchor_delta_score_compare_mean_abs": float(
                    self._decode_backend_stats.get("anchor_delta_score_compare_mean_abs", 0.0)
                ),
                "anchor_delta_score_compare_rel_l2": float(
                    self._decode_backend_stats.get("anchor_delta_score_compare_rel_l2", 0.0)
                ),
                "anchor_delta_rope_reference_time_s": float(
                    self._decode_backend_stats.get("anchor_delta_rope_reference_time_s", 0.0)
                ),
                "m4_payload_stack_time_s": float(self._m4_payload_stack_time_s),
                "m4_kernel_time_s": self._event_pairs_time_seconds(self._m4_kernel_event_pairs),
                "m4_batched_kernel_time_s": self._event_pairs_time_seconds(self._m4_batched_kernel_event_pairs),
                "m4_batched_calls": float(self._m4_batched_calls),
                "m4_batched_float_kernel_time_s": self._event_pairs_time_seconds(self._m4_batched_kernel_event_pairs),
                "m4_batched_float_calls": float(self._m4_batched_float_calls),
                "m4_groupdot_kernel_time_s": self._event_pairs_time_seconds(self._m4_groupdot_kernel_event_pairs),
                "m4_groupdot_calls": float(self._m4_groupdot_calls),
                "m4_groupdot_reordered_kernel_time_s": self._event_pairs_time_seconds(self._m4_groupdot_reordered_kernel_event_pairs),
                "m4_groupdot_reordered_calls": float(self._m4_groupdot_reordered_calls),
                "m4_groupdot_dp4a_kernel_time_s": self._event_pairs_time_seconds(self._m4_groupdot_dp4a_kernel_event_pairs),
                "m4_groupdot_dp4a_calls": float(self._m4_groupdot_dp4a_calls),
                "m4_grouped_score_backend_dequant_calls": float(self._m4_grouped_score_backend_dequant_calls),
                "m4_grouped_score_backend_coeff_int2_calls": float(self._m4_grouped_score_backend_coeff_int2_calls),
                "m4_grouped_coeff_backend_reference_calls": float(self._m4_grouped_coeff_backend_reference_calls),
                "m4_grouped_coeff_backend_body_split_calls": float(self._m4_grouped_coeff_backend_body_split_calls),
                "m4_grouped_coeff_backend_fast_k0_calls": float(self._m4_grouped_coeff_backend_fast_k0_calls),
                "m4_grouped_coeff_total_time_s": float(self._m4_grouped_coeff_total_time_s),
                "m4_grouped_coeff_hidden_coeff_time_s": float(self._m4_grouped_coeff_hidden_coeff_time_s),
                "m4_grouped_coeff_int2_body_time_s": float(self._m4_grouped_coeff_int2_body_time_s),
                "m4_grouped_coeff_outlier_correction_time_s": float(self._m4_grouped_coeff_outlier_correction_time_s),
                "m4_grouped_coeff_add_scale_time_s": float(self._m4_grouped_coeff_add_scale_time_s),
                "m4_grouped_coeff_lookup_time_s": float(self._m4_grouped_coeff_lookup_time_s),
                "m4_grouped_coeff_calls": float(self._m4_grouped_coeff_calls),
                "m4_per_batch_fallback_calls": float(self._m4_per_batch_fallback_calls),
                "m4_groupdot_compare_count": float(self._m4_groupdot_compare_count),
                "m4_groupdot_score_max_abs": float(self._m4_groupdot_score_max_abs),
                "m4_groupdot_score_mean_abs": float(self._m4_groupdot_score_mean_abs_total / max(self._m4_groupdot_compare_count, 1)),
                "m4_groupdot_guard_fail_no_ext": float(self._m4_groupdot_guard_fail_no_ext),
                "m4_groupdot_guard_fail_outlier_k": float(self._m4_groupdot_guard_fail_outlier_k),
                "m4_groupdot_guard_fail_hidden_group_size": float(self._m4_groupdot_guard_fail_hidden_group_size),
                "m4_groupdot_guard_fail_wk_group_size": float(self._m4_groupdot_guard_fail_wk_group_size),
                "m4_groupdot_guard_fail_hidden_dim": float(self._m4_groupdot_guard_fail_hidden_dim),
                "m4_groupdot_guard_fail_nonuniform_encoded_len": float(self._m4_groupdot_guard_fail_nonuniform_encoded_len),
                "m4_groupdot_guard_fail_shape": float(self._m4_groupdot_guard_fail_shape),
                "m4_groupdot_reordered_guard_fail_no_ext": float(self._m4_groupdot_reordered_guard_fail_no_ext),
                "m4_groupdot_reordered_guard_fail_shape": float(self._m4_groupdot_reordered_guard_fail_shape),
                "m4_groupdot_dp4a_guard_fail_no_ext": float(self._m4_groupdot_dp4a_guard_fail_no_ext),
                "m4_groupdot_dp4a_guard_fail_shape": float(self._m4_groupdot_dp4a_guard_fail_shape),
                "m5_payload_stack_time_s": float(self._m5_payload_stack_time_s),
                "m5_weighted_sum_kernel_time_s": self._event_pairs_time_seconds(self._m5_weighted_sum_kernel_event_pairs),
                "m5c_descriptor_time_s": float(self._m5c_descriptor_time_s),
                "m5c_kernel_time_s": self._event_pairs_time_seconds(self._m5c_kernel_event_pairs),
                "block_w4a2_metadata_time_s": float(self._block_rescue_w4a2_metadata_time_s),
                "block_w4a2_metadata_lookup_time_s": float(self._block_rescue_w4a2_metadata_lookup_time_s),
                "block_w4a2_metadata_build_time_s": float(self._block_rescue_w4a2_metadata_build_time_s),
                "block_w4a2_metadata_cache_hit": float(self._block_rescue_w4a2_metadata_cache_hit),
                "block_w4a2_metadata_cache_miss": float(self._block_rescue_w4a2_metadata_cache_miss),
                "block_w4a2_metadata_build_calls": float(self._block_rescue_w4a2_metadata_build_calls),
                "block_w4a2_metadata_reuse_calls": float(self._block_rescue_w4a2_metadata_reuse_calls),
                "block_w4a2_metadata_cache_max_entries": float(self._block_rescue_w4a2_metadata_cache_max_entries),
                "block_w4a2_metadata_cache_live_entries": float(self._block_rescue_w4a2_metadata_cache_live_entries()),
                "block_w4a2_descriptor_cache_entries": block_w4a2_descriptor_cache_entries,
                "block_w4a2_descriptor_metadata_live_bytes": block_w4a2_descriptor_metadata_live_bytes,
                "block_w4a2_payload_arena_live_bytes": block_w4a2_payload_arena_live_bytes,
                "block_w4a2_metadata_payload_copy_live_bytes": block_w4a2_metadata_payload_copy_live_bytes,
                "block_w4a2_duplicate_payload_copy_count": block_w4a2_duplicate_payload_copy_count,
                "block_w4a2_metadata_num_chunks_total": float(self._block_rescue_w4a2_metadata_num_chunks_total),
                "block_w4a2_metadata_payload_bytes_total": float(self._block_rescue_w4a2_metadata_payload_bytes_total),
                "block_w4a2_metadata_avg_chunks": float(
                    self._block_rescue_w4a2_metadata_num_chunks_total / block_rescue_metadata_build_calls
                ),
                "block_w4a2_metadata_avg_payload_bytes": float(
                    self._block_rescue_w4a2_metadata_payload_bytes_total / block_rescue_metadata_build_calls
                ),
                "block_w4a2_descriptor_time_s": float(self._block_rescue_w4a2_descriptor_time_s),
                "block_w4a2_native_staging_time_s": float(block_rescue_native_staging_time_s),
                "block_w4a2_native_staging_build_time_s": float(block_rescue_native_staging_build_time_s),
                "block_w4a2_native_staging_lookup_time_s": float(block_rescue_native_staging_lookup_time_s),
                "block_w4a2_native_staging_build_calls": float(self._block_rescue_w4a2_native_staging_build_calls),
                "block_w4a2_native_staging_reuse_calls": float(self._block_rescue_w4a2_native_staging_reuse_calls),
                "block_w4a2_native_staging_bytes_total": float(self._block_rescue_w4a2_native_staging_bytes_total),
                "block_w4a2_native_staging_cache_mode": float(
                    self._block_rescue_w4a2_native_staging_cache_mode_code(block_rescue_native_staging_cache_mode)
                ),
                "block_w4a2_native_staging_cache_live_entries": float(
                    self._block_rescue_w4a2_native_staging_cache_live_entries()
                ),
                "block_w4a2_native_staging_cache_entries": block_w4a2_native_staging_cache_entries,
                "block_w4a2_native_staging_cache_live_bytes": float(
                    self._block_rescue_w4a2_native_staging_cache_live_bytes
                ),
                "block_w4a2_native_staging_live_bytes": block_w4a2_native_staging_live_bytes,
                "block_w4a2_cold_q2_persistent_live_bytes": block_w4a2_cold_q2_persistent_live_bytes,
                "block_w4a2_hot_q4_persistent_live_bytes": block_w4a2_hot_q4_persistent_live_bytes,
                "block_w4a2_compact_native_tile_enabled": float(self._block_w4a2_compact_native_tile_enabled),
                "block_w4a2_compact_native_tile_temp_bytes": float(self._block_w4a2_compact_native_tile_temp_bytes),
                "block_w4a2_compact_native_tile_kernel_calls": float(self._block_w4a2_compact_native_tile_kernel_calls),
                "block_w4a2_legacy_native_staging_kernel_calls": float(self._block_w4a2_legacy_native_staging_kernel_calls),
                "block_w4a2_weighted_hidden_block_cuda_calls": float(self._block_w4a2_weighted_hidden_block_cuda_calls),
                "block_w4a2_weighted_hidden_block_optimized_legacy_staging_calls": float(
                    self._block_w4a2_weighted_hidden_block_optimized_legacy_staging_calls
                ),
                "block_w4a2_weighted_hidden_block_optimized_compact_native_tile_calls": float(
                    self._block_w4a2_weighted_hidden_block_optimized_compact_native_tile_calls
                ),
                "block_w4a2_weighted_hidden_block_optimized_compact_native_tile_fallback_to_block_calls": float(
                    self._block_w4a2_weighted_hidden_block_optimized_compact_native_tile_fallback_to_block_calls
                ),
                "block_w4a2_transient_native_staging_build_calls": float(
                    self._block_w4a2_transient_native_staging_build_calls
                ),
                "block_w4a2_transient_native_staging_bytes_total": float(
                    self._block_w4a2_transient_native_staging_bytes_total
                ),
                "block_w4a2_transient_native_staging_time_s": float(
                    self._block_w4a2_transient_native_staging_time_s
                ),
                "block_w4a2_payload_offset_dtype_int32_calls": float(self._block_w4a2_payload_offset_dtype_int32_calls),
                "block_w4a2_payload_offset_dtype_int64_calls": float(self._block_w4a2_payload_offset_dtype_int64_calls),
                "block_w4a2_payload_offset_runtime_cast_count": float(self._block_w4a2_payload_offset_runtime_cast_count),
                "block_w4a2_arena_path_enabled": block_w4a2_arena_path_enabled,
                "block_w4a2_native_staging_cache_hit": float(
                    self._block_rescue_w4a2_native_staging_cache_hit
                ),
                "block_w4a2_native_staging_cache_miss": float(
                    self._block_rescue_w4a2_native_staging_cache_miss
                ),
                "block_w4a2_native_staging_cache_evict": float(
                    self._block_rescue_w4a2_native_staging_cache_evict
                ),
                "block_w4a2_native_staging_cache_pinned": float(
                    self._block_rescue_w4a2_native_staging_cache_pinned_entries()
                ),
                "block_w4a2_native_staging_window_active_entries": float(
                    self._block_rescue_w4a2_native_staging_window_active_entries()
                ),
                "block_w4a2_native_staging_window_prefetched_entries": float(
                    self._block_rescue_w4a2_native_staging_window_prefetched_entries()
                ),
                "block_w4a2_native_staging_window_evicted_entries": float(
                    self._block_rescue_w4a2_native_staging_window_evicted_entries
                ),
                "block_w4a2_native_staging_prefetch_attempts": float(
                    self._block_rescue_w4a2_native_staging_prefetch_attempts
                ),
                "block_w4a2_native_staging_prefetch_scheduled": float(
                    self._block_rescue_w4a2_native_staging_prefetch_scheduled
                ),
                "block_w4a2_native_staging_prefetch_no_metadata": float(
                    self._block_rescue_w4a2_native_staging_prefetch_no_metadata
                ),
                "block_w4a2_native_staging_prefetch_hits": float(
                    self._block_rescue_w4a2_native_staging_prefetch_hits
                ),
                "block_w4a2_native_staging_prefetch_misses": float(
                    self._block_rescue_w4a2_native_staging_prefetch_misses
                ),
                "block_w4a2_native_staging_prefetch_already_ready": float(
                    self._block_rescue_w4a2_native_staging_prefetch_already_ready
                ),
                "block_w4a2_native_staging_prefetch_already_inflight": float(
                    self._block_rescue_w4a2_native_staging_prefetch_already_inflight
                ),
                "block_w4a2_native_staging_prefetch_completed": float(
                    self._block_rescue_w4a2_native_staging_prefetch_completed
                ),
                "block_w4a2_native_staging_prefetch_hit_ready": float(
                    self._block_rescue_w4a2_native_staging_prefetch_hit_ready
                ),
                "block_w4a2_native_staging_prefetch_hit_inflight": float(
                    self._block_rescue_w4a2_native_staging_prefetch_hit_inflight
                ),
                "block_w4a2_native_staging_prefetch_wait_count": float(
                    self._block_rescue_w4a2_native_staging_prefetch_wait_count
                ),
                "block_w4a2_native_staging_prefetch_wait_time_s": float(
                    block_rescue_native_staging_prefetch_wait_time_s
                ),
                "block_w4a2_native_staging_prefetch_stream_scheduled_bytes": float(
                    self._block_rescue_w4a2_native_staging_prefetch_stream_scheduled_bytes
                ),
                "block_w4a2_native_staging_prefetch_skip_no_layer": float(
                    self._block_rescue_w4a2_native_staging_prefetch_skip_no_layer
                ),
                "block_w4a2_native_staging_prefetch_skip_no_chunks": float(
                    self._block_rescue_w4a2_native_staging_prefetch_skip_no_chunks
                ),
                "block_w4a2_native_staging_prefetch_failures": float(
                    self._block_rescue_w4a2_native_staging_prefetch_failures
                ),
                "block_w4a2_native_staging_prefetch_time_s": float(
                    self._block_rescue_w4a2_native_staging_prefetch_time_s
                ),
                "block_w4a2_native_staging_avg_bytes": float(
                    self._block_rescue_w4a2_native_staging_bytes_total / block_rescue_native_staging_build_calls
                ) if block_rescue_native_staging_build_calls > 0 else 0.0,
                "block_w4a2_score_kernel_time_s": self._event_pairs_time_seconds(self._block_rescue_w4a2_score_kernel_event_pairs),
                "block_w4a2_score_calls": float(self._block_rescue_w4a2_score_calls),
                "block_w4a2_score_head_tile_time": self._event_pairs_time_seconds(self._block_rescue_w4a2_score_head_tile_event_pairs),
                "block_w4a2_score_head_tile_calls": float(self._block_rescue_w4a2_score_head_tile_calls),
                "block_w4a2_score_head_tile_hot_calls": float(self._block_rescue_w4a2_score_head_tile_hot_calls),
                "block_w4a2_score_head_tile_cold_calls": float(self._block_rescue_w4a2_score_head_tile_cold_calls),
                "block_w4a2_score_head_tile_rescue_old_calls": float(self._block_rescue_w4a2_score_head_tile_rescue_old_calls),
                "block_w4a2_score_head_tile_heads_per_cta": float(self._block_rescue_w4a2_score_head_tile_heads_per_cta),
                "block_w4a2_score_head_tile_fallback_calls": float(self._block_rescue_w4a2_score_head_tile_fallback_calls),
                "block_w4a2_score_head_tile_compare_calls": float(self._block_rescue_w4a2_score_head_tile_compare_calls),
                "block_w4a2_score_head_tile_compare_failures": float(self._block_rescue_w4a2_score_head_tile_compare_failures),
                "block_w4a2_score_head_tile_global_temp_bytes": float(self._block_rescue_w4a2_score_head_tile_global_temp_bytes),
                "block_w4a2_opt_batch_score_time": self._event_pairs_time_seconds(self._block_rescue_w4a2_opt_batch_score_event_pairs),
                "block_w4a2_opt_batch_score_calls": float(self._block_rescue_w4a2_opt_batch_score_calls),
                "block_w4a2_opt_batch_score_fallback_calls": float(self._block_rescue_w4a2_opt_batch_score_fallback_calls),
                "block_w4a2_opt_batch_score_bsz_sum": float(self._block_rescue_w4a2_opt_batch_score_bsz_sum),
                "block_w4a2_score_total_breakdown_time_s": float(self._block_rescue_w4a2_score_total_breakdown_time_s),
                "block_w4a2_score_validate_time_s": float(self._block_rescue_w4a2_score_validate_time_s),
                "block_w4a2_score_hidden_coeff_time_s": float(self._block_rescue_w4a2_score_hidden_coeff_time_s),
                "block_w4a2_score_reference_from_hidden_coeff_time_s": float(
                    self._block_rescue_w4a2_score_reference_from_hidden_coeff_time_s
                ),
                "block_w4a2_score_hot_from_hidden_coeff_time_s": float(
                    self._block_rescue_w4a2_score_hot_from_hidden_coeff_time_s
                ),
                "block_w4a2_score_hot_compact_time_s": float(
                    self._block_rescue_w4a2_score_hot_compact_time_s
                ),
                "block_w4a2_score_hot_native_tile_time_s": float(
                    self._block_rescue_w4a2_score_hot_native_tile_time_s
                ),
                "block_w4a2_score_rescue_from_hidden_coeff_time_s": float(
                    self._block_rescue_w4a2_score_rescue_from_hidden_coeff_time_s
                ),
                "block_w4a2_score_hot_rescue_from_hidden_coeff_time_s": float(
                    self._block_rescue_w4a2_score_hot_rescue_from_hidden_coeff_time_s
                ),
                "block_w4a2_score_cold_dp4a_time_s": float(self._block_rescue_w4a2_score_cold_dp4a_time_s),
                "block_w4a2_score_cold_coeff_int2_time_s": float(self._block_rescue_w4a2_score_cold_coeff_int2_time_s),
                "block_w4a2_score_cold_coeff_int2_native_tile_time_s": float(
                    self._block_rescue_w4a2_score_cold_coeff_int2_native_tile_time_s
                ),
                "block_w4a2_score_add_hot_cold_time_s": float(self._block_rescue_w4a2_score_add_hot_cold_time_s),
                "block_w4a2_score_softmax_scale_time_s": float(self._block_rescue_w4a2_score_softmax_scale_time_s),
                "block_w4a2_score_breakdown_calls": float(self._block_rescue_w4a2_score_breakdown_calls),
                "encoded_value_wv_int4_kernel_time_s": self._event_pairs_time_seconds(self._block_rescue_w4a2_value_kernel_event_pairs),
                "encoded_value_wv_int4_calls": float(self._block_rescue_w4a2_value_calls),
                "block_w4a2_rope_fused_score_calls": float(self._block_w4a2_rope_fused_score_calls),
                "block_w4a2_rope_fused_value_calls": float(self._block_w4a2_rope_fused_value_calls),
                "block_w4a2_rope_transient_calls": float(self._block_w4a2_rope_transient_calls),
                "block_w4a2_rope_fallback_calls": float(self._block_w4a2_rope_fallback_calls),
                "block_w4a2_rope_fused_empty_encoded_prefix_calls": float(
                    self._block_w4a2_rope_fused_empty_encoded_prefix_calls
                ),
                "block_w4a2_rope_score_reference_qhead_calls": float(self._block_w4a2_rope_score_reference_qhead_calls),
                "block_w4a2_rope_score_kvhead_tile_calls": float(self._block_w4a2_rope_score_kvhead_tile_calls),
                "block_w4a2_rope_score_rope_coeff_reference_calls": float(
                    self._block_w4a2_rope_score_rope_coeff_reference_calls
                ),
                "block_w4a2_rope_score_rope_coeff_reference_fallback_calls": float(
                    self._block_w4a2_rope_score_rope_coeff_reference_fallback_calls
                ),
                "block_w4a2_rope_score_rope_coeff_compare_calls": float(
                    self._block_w4a2_rope_score_rope_coeff_compare_calls
                ),
                "block_w4a2_rope_score_rope_coeff_compare_failures": float(
                    self._block_w4a2_rope_score_rope_coeff_compare_failures
                ),
                "block_w4a2_rope_score_rope_coeff_global_temp_bytes": float(
                    self._block_w4a2_rope_score_rope_coeff_global_temp_bytes
                ),
                "block_w4a2_rope_score_rope_coeff_head_tile_calls": float(
                    self._block_w4a2_rope_score_rope_coeff_head_tile_calls
                ),
                "block_w4a2_rope_score_rope_packed_coeff_head_tile_calls": float(
                    self._block_w4a2_rope_score_rope_packed_coeff_head_tile_calls
                ),
                "block_w4a2_rope_score_rope_packed_coeff_head_tile_v2_calls": float(
                    self._block_w4a2_rope_score_rope_packed_coeff_head_tile_v2_calls
                ),
                "block_w4a2_rope_score_rope_packed_coeff_head_tile_v2b_calls": float(
                    self._block_w4a2_rope_score_rope_packed_coeff_head_tile_v2b_calls
                ),
                "block_w4a2_rope_batch_score_enabled_last": float(self._block_w4a2_rope_batch_score_enabled_last),
                "block_w4a2_rope_batch_score_calls": float(self._block_w4a2_rope_batch_score_calls),
                "block_w4a2_rope_batch_score_fallback_calls": float(
                    self._block_w4a2_rope_batch_score_fallback_calls
                ),
                "block_w4a2_rope_per_batch_score_calls": float(self._block_w4a2_rope_per_batch_score_calls),
                "block_w4a2_rope_batch_score_bsz_sum": float(self._block_w4a2_rope_batch_score_bsz_sum),
                "block_w4a2_rope_batch_score_kernel_time": self._event_pairs_time_seconds(
                    self._block_rescue_w4a2_rope_batch_score_event_pairs
                ),
                "block_w4a2_rope_batch_score_payload_arena_temp_bytes": float(
                    self._block_w4a2_rope_batch_score_payload_arena_temp_bytes
                ),
                "block_w4a2_rope_batch_score_zero_copy_last": float(
                    self._block_w4a2_rope_batch_score_zero_copy_last
                ),
                "block_w4a2_rope_batch_score_multi_arena_calls": float(
                    self._block_w4a2_rope_batch_score_multi_arena_calls
                ),
                "block_w4a2_rope_batch_score_single_arena_calls": float(
                    self._block_w4a2_rope_batch_score_single_arena_calls
                ),
                "block_w4a2_rope_batch_score_multi_arena_last": float(
                    self._block_w4a2_rope_batch_score_multi_arena_last
                ),
                "block_w4a2_rope_batch_score_time_s": float(self._block_w4a2_rope_batch_score_time_s),
                "block_w4a2_rope_batch_score_body_time": float(
                    self._block_w4a2_rope_batch_score_body_time_s
                ),
                "block_w4a2_rope_batch_score_body_time_s": float(
                    self._block_w4a2_rope_batch_score_body_time_s
                ),
                "block_w4a2_rope_batch_score_rescue_correction_time": float(
                    self._block_w4a2_rope_batch_score_rescue_correction_time_s
                ),
                "block_w4a2_rope_batch_score_rescue_correction_time_s": float(
                    self._block_w4a2_rope_batch_score_rescue_correction_time_s
                ),
                "block_w4a2_rope_batch_score_last_fallback_reason": str(
                    self._block_w4a2_rope_batch_score_last_fallback_reason
                ),
                "block_w4a2_rope_score_rope_coeff_head_tile_fallback_calls": float(
                    self._block_w4a2_rope_score_rope_coeff_head_tile_fallback_calls
                ),
                "block_w4a2_rope_score_rope_coeff_head_tile_compare_calls": float(
                    self._block_w4a2_rope_score_rope_coeff_head_tile_compare_calls
                ),
                "block_w4a2_rope_score_rope_coeff_head_tile_compare_failures": float(
                    self._block_w4a2_rope_score_rope_coeff_head_tile_compare_failures
                ),
                "block_w4a2_rope_score_rope_coeff_head_tile_heads_per_cta": float(
                    self._block_w4a2_rope_score_rope_coeff_head_tile_heads_per_cta
                ),
                "block_w4a2_rope_score_rope_coeff_head_tile_token_tile": float(
                    self._block_w4a2_rope_score_rope_coeff_head_tile_token_tile
                ),
                "block_w4a2_rope_score_rope_coeff_head_tile_global_temp_bytes": float(
                    self._block_w4a2_rope_score_rope_coeff_head_tile_global_temp_bytes
                ),
                "block_w4a2_rope_score_backend": self._block_w4a2_rope_score_backend_last,
                "block_w4a2_rope_score_reference_qhead_time_s": float(self._block_w4a2_rope_score_reference_qhead_time_s),
                "block_w4a2_rope_score_kvhead_tile_time_s": float(self._block_w4a2_rope_score_kvhead_tile_time_s),
                "block_w4a2_rope_score_rope_coeff_reference_time": self._event_pairs_time_seconds(
                    self._block_rescue_w4a2_rope_coeff_reference_event_pairs
                ),
                "block_w4a2_rope_score_rope_coeff_head_tile_time": self._event_pairs_time_seconds(
                    self._block_rescue_w4a2_rope_coeff_head_tile_event_pairs
                ),
                "block_w4a2_rope_score_rope_coeff_reference_time_s": float(
                    self._block_w4a2_rope_score_rope_coeff_reference_time_s
                ),
                "block_w4a2_rope_score_rope_coeff_head_tile_time_s": float(
                    self._block_w4a2_rope_score_rope_coeff_head_tile_time_s
                ),
                "block_w4a2_rope_score_rope_packed_coeff_head_tile_time_s": float(
                    self._block_w4a2_rope_score_rope_packed_coeff_head_tile_time_s
                ),
                "block_w4a2_rope_score_rope_packed_coeff_head_tile_v2_time_s": float(
                    self._block_w4a2_rope_score_rope_packed_coeff_head_tile_v2_time_s
                ),
                "block_w4a2_rope_score_rope_packed_coeff_head_tile_v2b_time_s": float(
                    self._block_w4a2_rope_score_rope_packed_coeff_head_tile_v2b_time_s
                ),
                "block_w4a2_rope_q_rope_prepare_time_s": float(self._block_w4a2_rope_q_rope_prepare_time_s),
                "block_w4a2_rope_wk_dequant_or_tile_time_s": float(self._block_w4a2_rope_wk_dequant_or_tile_time_s),
                "block_w4a2_rope_hidden_tile_decode_time_s": float(self._block_w4a2_rope_hidden_tile_decode_time_s),
                "block_w4a2_rope_rescue_correction_time_s": float(self._block_w4a2_rope_rescue_correction_time_s),
                "block_w4a2_rope_score_breakdown_calls": float(self._block_w4a2_rope_score_breakdown_calls),
                "encoded_prefix_materialized": float(self._encoded_prefix_materialized),
                "encoded_kv_materialized": float(self._encoded_kv_materialized),
                "block_w4a2_value_wv_backend_reference_calls": float(self._block_rescue_w4a2_value_wv_backend_reference_calls),
                "block_w4a2_value_wv_backend_parallel_calls": float(self._block_rescue_w4a2_value_wv_backend_parallel_calls),
                "block_w4a2_value_weighted_backend_reference_calls": float(self._block_rescue_w4a2_value_weighted_backend_reference_calls),
                "block_w4a2_value_weighted_backend_block_calls": float(self._block_rescue_w4a2_value_weighted_backend_block_calls),
                "block_w4a2_value_weighted_backend_block_optimized_calls": float(self._block_rescue_w4a2_value_weighted_backend_block_optimized_calls),
                "block_w4a2_hot_backend_code_last": float(self._block_rescue_w4a2_hot_backend_code_last),
                "block_w4a2_hot_backend_atomic_calls": float(self._block_rescue_w4a2_hot_backend_atomic_calls),
                "block_w4a2_hot_backend_dense_no_atomic_calls": float(self._block_rescue_w4a2_hot_backend_dense_no_atomic_calls),
                "block_w4a2_hot_backend_grouped_no_atomic_calls": float(self._block_rescue_w4a2_hot_backend_grouped_no_atomic_calls),
                "block_w4a2_hot_grouped_num_entries": float(
                    self._block_rescue_w4a2_hot_grouped_num_entries_total / self._block_rescue_w4a2_hot_grouped_stats_count
                ) if self._block_rescue_w4a2_hot_grouped_stats_count > 0 else 0.0,
                "block_w4a2_hot_grouped_active_dim_blocks": float(
                    self._block_rescue_w4a2_hot_grouped_active_dim_blocks_total / self._block_rescue_w4a2_hot_grouped_stats_count
                ) if self._block_rescue_w4a2_hot_grouped_stats_count > 0 else 0.0,
                "block_w4a2_hot_grouped_active_dim_block_ratio": float(
                    self._block_rescue_w4a2_hot_grouped_active_dim_blocks_total / max(self._block_rescue_w4a2_hot_grouped_num_dim_blocks_total, 1)
                ),
                "block_w4a2_hot_grouped_avg_entries_per_active_dim_block": float(
                    self._block_rescue_w4a2_hot_grouped_num_entries_total / max(self._block_rescue_w4a2_hot_grouped_active_dim_blocks_total, 1)
                ),
                "block_w4a2_value_total_breakdown_time_s": float(self._block_rescue_w4a2_value_total_breakdown_time_s),
                "block_w4a2_value_validate_time_s": float(self._block_rescue_w4a2_value_validate_time_s),
                "block_w4a2_value_weighted_hidden_sum_time_s": float(self._block_rescue_w4a2_value_weighted_hidden_sum_time_s),
                "block_w4a2_value_wv_projection_time_s": float(self._block_rescue_w4a2_value_wv_projection_time_s),
                "block_w4a2_value_output_format_time_s": float(self._block_rescue_w4a2_value_output_format_time_s),
                "block_w4a2_value_other_time_s": float(self._block_rescue_w4a2_value_other_time_s),
                "block_w4a2_value_breakdown_calls": float(self._block_rescue_w4a2_value_breakdown_calls),
                "block_w4a2_projection_kernel_time_s": self._event_pairs_time_seconds(self._block_rescue_w4a2_projection_kernel_event_pairs),
                "block_w4a2_softmax_time_s": self._event_pairs_time_seconds(self._block_rescue_w4a2_softmax_event_pairs),
                "block_w4a2_score_compare_count": float(self._block_rescue_w4a2_score_compare_count),
                "block_w4a2_score_compare_max_abs": float(self._block_rescue_w4a2_score_compare_max_abs),
                "block_w4a2_score_compare_mean_abs": float(
                    self._block_rescue_w4a2_score_compare_mean_abs_total / max(self._block_rescue_w4a2_score_compare_count, 1)
                ),
                "block_w4a2_score_hot_compare_count": float(self._block_rescue_w4a2_score_hot_compare_count),
                "block_w4a2_score_hot_compare_max_abs": float(self._block_rescue_w4a2_score_hot_compare_max_abs),
                "block_w4a2_score_hot_compare_mean_abs": float(
                    self._block_rescue_w4a2_score_hot_compare_mean_abs_total / max(self._block_rescue_w4a2_score_hot_compare_count, 1)
                ),
                "tail_kv_projection_time_s": self._event_pairs_time_seconds(self._tail_kv_projection_event_pairs),
                "tail_current_matmul_time_s": self._event_pairs_time_seconds(self._tail_current_matmul_event_pairs),
                "softmax_time_s": self._event_pairs_time_seconds(self._softmax_event_pairs),
            }
        )
        for key, value in self.decode_backend_stats().items():
            summary[f"decode_backend_{key}"] = float(value)
        return summary

    def compression_summary(self):
        return self.store.compression_summary()

    def layer_alias_summary(self):
        return self.store.layer_alias_summary()

    def reorder_state(self, beam_idx: torch.LongTensor):
        self.store.reorder_state(beam_idx)

        if self.position_ids_history is not None:
            beam_idx_device = beam_idx.to(self.position_ids_history.device, dtype=torch.long)
            self.position_ids_history = self.position_ids_history.index_select(0, beam_idx_device).clone()

        # Any prefetched restores/tickets are tied to the pre-reorder batch layout, so drop them.
        self._clear_prefetched_restores()
        self._clear_past_kv_prefetch_tickets(synchronize=True)
        self.staging.reset()
        self._block_rescue_w4a2_metadata_cache_epoch += 1
        self._clear_block_rescue_w4a2_native_staging_cache()
        self._clear_block_rescue_w4a2_metadata_cache()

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
        self._block_rescue_w4a2_metadata_cache_epoch += 1
        self._clear_block_rescue_w4a2_native_staging_cache()
        self._clear_block_rescue_w4a2_metadata_cache()
        self._block_rescue_w4a2_metadata_cache_max_entries = int(
            getattr(
                self,
                "_block_rescue_w4a2_metadata_cache_configured_max_entries",
                self._block_rescue_w4a2_metadata_cache_max_entries,
            )
        )
        self._set_mode("disabled")
        self.position_ids_history = None
        self._clear_prefetched_restores()
        self._rope_cache_key = None
        self._rope_cache = None
        self._compressed_staging_logged = False
        self._anchor_delta_pytorch_fallback_logged = False
        self._last_completed_decode_past_len = 0
        self._decode_forward_index_in_generation = 0
        self._submitted_decode_layer_work_count = 0
        self._consumed_decode_layer_work_count = 0
        self.reset_decode_backend_stats()
        if self._decode_observer is not None and hasattr(self._decode_observer, "reset"):
            self._decode_observer.reset()
        if self._gpu_stats_observer is not None and hasattr(self._gpu_stats_observer, "reset"):
            self._gpu_stats_observer.reset()
