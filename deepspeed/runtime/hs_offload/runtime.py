import os
import math
import time
import weakref
from collections import OrderedDict
from contextlib import nullcontext
from types import SimpleNamespace
import torch
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional
from deepspeed.utils import logger
from .block_w4a2 import (
    BLOCK_W4A2_CODEC_NAME as BLOCK_RESCUE_W4A2_CODEC_NAME,
    BLOCK_W4A2_RESCUE_K as BLOCK_RESCUE_W4A2_RESCUE_K,
    block_w4a2_descriptor_metadata_nbytes,
    block_w4a2_native_staging_nbytes as block_rescue_w4a2_native_staging_nbytes,
    build_block_w4a2_batch_cache_signature as build_block_rescue_w4a2_batch_cache_signature,
    build_reordered_ds_int4_descriptor,
    build_block_w4a2_batch_metadata as build_block_rescue_w4a2_batch_metadata,
    ensure_block_w4a2_native_staging as ensure_block_rescue_w4a2_native_staging,
    load_block_w4a2_cuda_module as load_block_rescue_w4a2_cuda_module,
)
from .codecs import load_grouped_asym_int2_cuda_module
from .hidden_store import CPUHiddenStore
from .staging import GPUStageManager, StagedRestore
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


@dataclass
class HSDecodeRequest:
    bsz: int
    q_len: int
    position_ids: torch.Tensor
    attention_mask: Optional[torch.Tensor]
    output_attentions: bool = False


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
class LayerOverlapTicket:
    step: int
    layer_idx: int
    decode_request: HSDecodeRequest
    restore_ticket: HSRestoreTicket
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
        self.store = CPUHiddenStore(config)
        self.staging = GPUStageManager(config)
        self.rebuilder = KVRebuilder(config)
        self.triton_chunk_size = int(getattr(config, "triton_chunk_size", 128))
        self.decode_hidden_prefetch_overlap = bool(getattr(config, "decode_hidden_prefetch_overlap", True))
        self.async_hidden_offload = bool(getattr(config, "async_store", True))
        self.async_hidden_compression = bool(getattr(config, "async_compression", False))
        self.decode_path = str(getattr(config, "decode_path", "rebuild") or "rebuild").strip().lower()
        self.compressed_only_restore_requested = self._env_flag_enabled("HS_COMPRESSED_ONLY_RESTORE")
        self.compressed_only_restore = self._resolve_compressed_only_restore_mode()
        self._compressed_staging_logged = False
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

        self.prefetched_restores: Dict[int, StagedRestore] = {}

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
        self._block_rescue_w4a2_value_calls = 0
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

    def _clear_prefetched_restores(self):
        self.prefetched_restores.clear()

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
            "block_w4a2_calls": 0,
            "block_w4a2_compare_count": 0,
            "block_w4a2_fallback_count": 0,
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
        self._clear_prefetched_restores()
        if self.decode_hidden_prefetch_overlap:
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
            self._decode_forward_count += 1
            self._decode_forward_index_in_generation += 1
            self.begin_decode_step(past_key_values_length)
            if self.position_ids_history is None:
                self.position_ids_history = position_ids
            else:
                self.position_ids_history = torch.cat([self.position_ids_history, position_ids], dim=1)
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
        if not self.store.has_layer(layer_idx):
            return None
        if layer_idx in self.prefetched_restores:
            return self.prefetched_restores[layer_idx]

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
    
    def submit_restore_ticket(self, layer_idx: int) -> HSRestoreTicket:
        """Capture the prefetched restore state without synchronizing it yet."""
        if self.mode != "decode":
            raise RuntimeError("[HSOffload] submit_restore_ticket() is only valid during decode.")

        prefetched = self.prefetched_restores.pop(layer_idx, None)
        if prefetched is None:
            prefetched = self._issue_prefetch(layer_idx)
        if prefetched is None:
            raise RuntimeError(f"[HSOffload] Prefetched tensor for Layer {layer_idx} is missing.")
        if prefetched.layer_idx != layer_idx:
            raise RuntimeError(
                f"[HSOffload] Prefetched layer mismatch. Requested {layer_idx}, got {prefetched.layer_idx}."
            )

        return HSRestoreTicket(
            layer_idx=int(layer_idx),
            step=int(self.decode_past_len),
            staged_restore=prefetched,
        )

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
            if self.decode_hidden_prefetch_overlap:
                self._issue_prefetch(restore_ticket.layer_idx + 1)
            restore_ticket.synchronized = True

        restore_ticket.consumed = True
        return restore_ticket.staged_restore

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

    @staticmethod
    def _has_zero_projection_params(attn_module) -> bool:
        for proj_name in ("k_proj", "v_proj"):
            proj = getattr(attn_module, proj_name, None)
            param = getattr(proj, "weight", None)
            if hasattr(param, "ds_id"):
                return True
        return False

    def _project_past_kv_for_decode(
        self,
        attn_module,
        h_gpu_past: torch.Tensor,
        past_len: int,
        target_dtype,
        project_past_kv_fn=None,
    ):
        if h_gpu_past is None:
            raise RuntimeError(
                "[HSOffload] Full hidden restore is required to materialize past K/V, but restored_hidden is unavailable. "
                "Disable HS_COMPRESSED_ONLY_RESTORE or use the fused-kernel compressed path only."
            )
        batch_size = h_gpu_past.size(0)
        device = h_gpu_past.device
        target_dtype = target_dtype or h_gpu_past.dtype
        if past_len == 0:
            empty_shape = (batch_size, attn_module.num_key_value_heads, 0, attn_module.head_dim)
            return (
                torch.empty(empty_shape, device=device, dtype=target_dtype),
                torch.empty(empty_shape, device=device, dtype=target_dtype),
            )

        h_gpu_past = h_gpu_past[:, :past_len, :]
        if project_past_kv_fn is None:
            if self._has_zero_projection_params(attn_module):
                raise RuntimeError(
                    "[HSOffload] HS decode attempted to rebuild past K/V without the controlled projection callback "
                    "while K/V projection parameters are ZeRO-partitioned."
                )
            return self.rebuilder.project_and_reshape_past_kv(
                attn_module,
                h_gpu_past,
                target_dtype=target_dtype,
            )

        chunk_size = max(1, int(self.triton_chunk_size))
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

        return torch.cat(k_chunks, dim=2), torch.cat(v_chunks, dim=2)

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

        bsz = int(key_states.size(0))
        q_len = int(key_states.size(2))
        layer_idx = int(attn_module.layer_idx)
        expected_hidden = int(attn_module.num_heads * attn_module.head_dim)

        if query_states.dim() == 3:
            expected_shape = (bsz, q_len, expected_hidden)
            if tuple(query_states.size()) != expected_shape:
                raise RuntimeError(
                    "[HSOffload] Deferred query projection shape mismatch before reshape: "
                    f"{tuple(query_states.size())} != {expected_shape}."
                )
            query_states = query_states.view(bsz, q_len, attn_module.num_heads, attn_module.head_dim).transpose(1, 2)
        elif query_states.dim() == 4:
            expected_shape = (bsz, attn_module.num_heads, q_len, attn_module.head_dim)
            if tuple(query_states.size()) != expected_shape:
                raise RuntimeError(
                    "[HSOffload] Deferred query projection shape mismatch after reshape: "
                    f"{tuple(query_states.size())} != {expected_shape}."
                )
        else:
            raise RuntimeError(
                "[HSOffload] Deferred query projection returned an unsupported tensor rank: "
                f"{query_states.dim()}."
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
        
    def _prepare_decode_attention_rebuild(
        self,
        attn_module,
        query_states,
        query_states_ticket,
        wait_query_fn,
        key_states,
        value_states,
        position_ids,
        attention_mask,
        past_lens,
        h_gpu_past,
        rope_apply_fn,
        positional_policy=None,
        project_past_kv_fn=None,
        compute_dtype=None,
        compressed_past=None,
        output_attentions=False,
    ):
        self._decode_backend_stats["decode_attention_entry_calls"] += 1
        self._decode_backend_stats["rebuild_decode_calls"] += 1
        positional_policy = self._resolve_positional_policy(attn_module, positional_policy)
        use_rope = positional_policy == "rope"
        if use_rope and rope_apply_fn is None:
            raise ValueError("[HSOffload] rope_apply_fn is required when positional_policy='rope'.")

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
            block_rescue_state = self._maybe_prepare_decode_attention_block_rescue_w4a2(
                attn_module=attn_module,
                compressed_past=compressed_past,
                query_states=query_states,
                key_states=key_states,
                value_states=value_states,
                h_gpu_past=h_gpu_past,
                attention_mask=attention_mask,
                kv_seq_len=kv_seq_len,
                past_len=past_len,
                positional_policy=positional_policy,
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
        self._decode_backend_stats["full_kv_rebuild_fallback_calls"] += 1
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

        if use_rope:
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
        allowed = ("reference", "dp4a", "coeff-int2", "coeff-int2-native-tile")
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
        allowed = ("compact", "native-tile")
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
    def _block_rescue_w4a2_score_breakdown_enabled() -> bool:
        return os.environ.get("HS_BLOCK_W4A2_SCORE_BREAKDOWN", "0") == "1"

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
        key_states,
        value_states,
        h_gpu_past,
        attention_mask,
        kv_seq_len,
        past_len,
        positional_policy: str,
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
            for fn_name in ("score_wk_int4_no_rope", "value_wv_int4_no_rope"):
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
            wk_reordered_desc = None
            if cold_score_backend_name == "dp4a" or cold_score_compare_enabled:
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

            backend_name_to_code = {
                "reference": 0,
                "dp4a": 1,
                "coeff-int2": 2,
                "coeff-int2-native-tile": 3,
            }
            cold_score_backend_code = backend_name_to_code[cold_score_backend_name]
            hot_score_backend_name = self._block_rescue_w4a2_hot_score_backend()
            hot_score_backend_code = {"compact": 0, "native-tile": 1}[hot_score_backend_name]
            hot_score_compare_enabled = bool(self._block_rescue_w4a2_hot_score_compare_enabled())
            dp4a_score_available = bool(wk_reordered_desc is not None and int(wk_group_size) == 64)
            if cold_score_backend_name == "dp4a":
                compare_backend_name = "reference"
            elif cold_score_backend_name == "coeff-int2-native-tile":
                compare_backend_name = "coeff-int2"
            elif cold_score_backend_name == "coeff-int2":
                compare_backend_name = "dp4a" if dp4a_score_available else "reference"
            else:
                compare_backend_name = "dp4a" if dp4a_score_available else "coeff-int2"
            score_compare_available = bool(compare_backend_name != cold_score_backend_name)
            score_native_staging_required = (
                cold_score_backend_name == "coeff-int2-native-tile"
                or hot_score_backend_name == "native-tile"
            )
            score_breakdown_enabled = bool(
                self._block_rescue_w4a2_score_breakdown_enabled()
                and hasattr(ext, "score_wk_int4_no_rope_profiled")
            )
            value_breakdown_enabled = bool(
                self._block_rescue_w4a2_value_breakdown_enabled()
                and hasattr(ext, "value_wv_int4_no_rope_profiled")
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
            score_native_staging_required = legacy_native_staging_enabled and (
                cold_score_backend_name == "coeff-int2-native-tile"
                or hot_score_backend_name == "native-tile"
            )
            value_native_staging_required = legacy_native_staging_enabled and value_weighted_backend_name == "block-optimized"
            compact_native_tile_selected = (
                cold_score_backend_name == "coeff-int2-native-tile"
                or hot_score_backend_name == "native-tile"
                or value_weighted_backend_name == "block-optimized"
            )
            self._block_w4a2_compact_native_tile_enabled = int(compact_native_tile_selected and not legacy_native_staging_enabled)
            if self._block_rescue_w4a2_verbose_enabled():
                print(
                    "[BlockW4A2] score backend configuration: "
                    f"selected={cold_score_backend_name}, backend_code={cold_score_backend_code}, "
                    f"compare_enabled={cold_score_compare_enabled}, compare_backend={compare_backend_name}, "
                    f"hot_selected={hot_score_backend_name}, hot_backend_code={hot_score_backend_code}, "
                    f"hot_compare_enabled={hot_score_compare_enabled}, "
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

            per_batch_scores = []
            encoded_lens = []
            metadata_by_batch = []
            for batch_idx in range(bsz):
                metadata = self._get_or_build_block_rescue_w4a2_batch_metadata(
                    compressed_past=compressed_past,
                    batch_idx=batch_idx,
                    device=device,
                )
                if metadata is None:
                    return None
                metadata_by_batch.append(metadata)
                q = query_states[batch_idx, :, 0, :].to(torch.float16).contiguous()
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

                def _score_call(backend_code: int):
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
                        int(backend_code),
                        float(1.0),
                        score_extra_kwargs["cold_q2"],
                        score_extra_kwargs["cold_scale"],
                        score_extra_kwargs["cold_min"],
                        hot_score_backend=score_extra_kwargs["hot_score_backend"],
                        hot_q4=score_extra_kwargs["hot_q4"],
                        hot_scale=score_extra_kwargs["hot_scale"],
                        hot_min=score_extra_kwargs["hot_min"],
                        hot_dim_block_ids=score_extra_kwargs["hot_dim_block_ids"],
                    )

                def _score_call_profiled(backend_code: int):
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
                        int(backend_code),
                        float(1.0),
                        score_extra_kwargs["cold_q2"],
                        score_extra_kwargs["cold_scale"],
                        score_extra_kwargs["cold_min"],
                        hot_score_backend=score_extra_kwargs["hot_score_backend"],
                        hot_q4=score_extra_kwargs["hot_q4"],
                        hot_scale=score_extra_kwargs["hot_scale"],
                        hot_min=score_extra_kwargs["hot_min"],
                        hot_dim_block_ids=score_extra_kwargs["hot_dim_block_ids"],
                    )

                score_result = self._run_profiled_cuda_call(
                    self._block_rescue_w4a2_score_kernel_event_pairs,
                    lambda: (
                        _score_call_profiled(cold_score_backend_code)
                        if score_breakdown_enabled
                        else _score_call(cold_score_backend_code)
                    ),
                )
                if score_breakdown_enabled:
                    scores_b, timing_dict = score_result
                    self._record_block_rescue_w4a2_score_breakdown(timing_dict)
                else:
                    scores_b = score_result
                self._block_rescue_w4a2_score_calls += 1
                if score_native_staging_required:
                    self._block_w4a2_legacy_native_staging_kernel_calls += 1
                elif cold_score_backend_name == "coeff-int2-native-tile" or hot_score_backend_name == "native-tile":
                    self._block_w4a2_compact_native_tile_kernel_calls += 1
                if cold_score_compare_enabled and score_compare_available:
                    compare_backend_code = backend_name_to_code[compare_backend_name]
                    scores_compare = _score_call(compare_backend_code)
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
                if hot_score_backend_name == "native-tile" and hot_score_compare_enabled:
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
                scores_b = self._add_opt_no_rope_k_bias_to_scores(attn_module, q, scores_b)
                per_batch_scores.append(scores_b)
                encoded_lens.append(int(metadata.encoded_len))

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
                    return ext.value_wv_int4_no_rope(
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
                    return ext.value_wv_int4_no_rope_profiled(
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

        layer_idx = int(attn_module.layer_idx)
        restore_ticket = self.submit_restore_ticket(layer_idx)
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
            ),
            restore_ticket=restore_ticket,
            weight_ticket=HSWorkTicket.ready("weight_prefetch", layer_idx),
            store_ticket=HSWorkTicket.ready("hidden_store", layer_idx),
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
        output_attentions = bool(decode_request.output_attentions)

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
        if not torch.equal(
            self.position_ids_history[:, -q_len:].to(device=position_ids.device, dtype=position_ids.dtype),
            position_ids,
        ):
            raise RuntimeError("[HSOffload] Current decode position_ids do not match position_ids_history.")

        expected_past_len = int(self.decode_past_len)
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
        store_seq_lens = self.store.seq_lens()
        if store_seq_lens is not None:
            store_seq_lens = store_seq_lens.to(device=past_lens.device, dtype=past_lens.dtype)
            if store_seq_lens.numel() != bsz:
                raise RuntimeError(
                    "[HSOffload] Hidden-store batch size does not match restored past lengths during decode: "
                    f"{store_seq_lens.numel()} != {bsz}."
                )
            seq_len_delta = store_seq_lens - past_lens
            if torch.any(seq_len_delta < 0) or torch.any(seq_len_delta > 1):
                raise RuntimeError(
                    "[HSOffload] Hidden-store stored padded sequence lengths drifted beyond the allowed decode-step window: "
                    "the current HS path allows only the shared HF padded timeline, not a packed effective-length timeline. "
                    f"store seq_lens={store_seq_lens.tolist()}, restored past_lens={past_lens.tolist()}."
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
            if not self._compressed_staging_logged:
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
        layer_idx = int(attn_module.layer_idx)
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
        )

    def consume_decode_layer_work(self, layer_work: LayerOverlapTicket, attn_module) -> HSDecodeContext:
        if layer_work.layer_idx != int(attn_module.layer_idx):
            raise RuntimeError(
                "[HSOffload] Layer overlap ticket mismatch: "
                f"ticket={layer_work.layer_idx}, module={attn_module.layer_idx}."
            )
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
        key_states,
        value_states,
        position_ids,
        attention_mask,
        rope_apply_fn,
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
        self._block_rescue_w4a2_value_kernel_event_pairs.clear()
        self._block_rescue_w4a2_native_staging_event_pairs.clear()
        self._block_rescue_w4a2_projection_kernel_event_pairs.clear()
        self._block_rescue_w4a2_softmax_event_pairs.clear()
        self._tail_kv_projection_event_pairs.clear()
        self._tail_current_matmul_event_pairs.clear()
        self._softmax_event_pairs.clear()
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
        self._block_rescue_w4a2_value_calls = 0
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
                "num_layers": float(self.store.num_layers),
                "cpu_encoded_bytes": float(self.store.cpu_encoded_bytes()),
                "gpu_active_tail_live_bytes": float(self.store.gpu_active_tail_live_bytes()),
                "gpu_active_tail_alloc_bytes": float(self.store.gpu_active_tail_alloc_bytes()),
                "stored_seq_len": float(self.store.seq_len()),
                "decode_hidden_prefetch_overlap_enabled": float(self.decode_hidden_prefetch_overlap),
                "async_hidden_offload_enabled": float(self.async_hidden_offload),
                "async_hidden_compression_enabled": float(self.async_hidden_compression),
                "compressed_only_restore_enabled": float(self.compressed_only_restore),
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
                "block_w4a2_value_kernel_time_s": self._event_pairs_time_seconds(self._block_rescue_w4a2_value_kernel_event_pairs),
                "block_w4a2_value_calls": float(self._block_rescue_w4a2_value_calls),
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

        # Any prefetched restores are tied to the pre-reorder batch layout, so drop them.
        self._clear_prefetched_restores()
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
        self._last_completed_decode_past_len = 0
        self._decode_forward_index_in_generation = 0
        self._submitted_decode_layer_work_count = 0
        self._consumed_decode_layer_work_count = 0
        self.reset_decode_backend_stats()
        if self._decode_observer is not None and hasattr(self._decode_observer, "reset"):
            self._decode_observer.reset()
        if self._gpu_stats_observer is not None and hasattr(self._gpu_stats_observer, "reset"):
            self._gpu_stats_observer.reset()
