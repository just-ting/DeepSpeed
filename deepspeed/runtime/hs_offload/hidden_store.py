import inspect
import os
import torch
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
from deepspeed.utils import logger
from .block_w4a2 import (
    BLOCK_W4A2_CODEC_NAME,
    BLOCK_W4A2_DIM_BLOCK_SIZE,
    BLOCK_W4A2_RESCUE_K,
    BLOCK_W4A2_TOKEN_BLOCK_SIZE,
    estimate_block_w4a2_chunk_payload_bytes,
)
from .codecs import (
    ADAPTIVE_SHARED_HIDDEN_INT4_CODEC_NAME,
    CODEC_REGISTRY,
)
from .anchor_delta import ANCHOR_DELTA_INT4_CODEC_NAME
from .qbi import QBI_ADAPTIVE_CODEC_NAME, QBI_CODEC_NAME
from .qbc import (
    QBC_FP16_CODEC_NAME,
    QBC_INT4_CODEC_NAME,
    qbc_layer_ids_csv,
    qbc_segment_specs,
)
from .qbclerp import QBCLERP_CODEC_NAME, qbclerp_layer_ids_csv
from .profiler import enabled as hs_profile_enabled
from .profiler import nvtx_range

CUDA_PAYLOAD_ARENA_ALIGNMENT = 32
MULTI_LAYER_NLERP_CODEC_NAME = "multi_layer_nlerp"


@dataclass
class EncodedChunk:
    payload: Optional[torch.Tensor]
    actual_bytes: int
    anchor: Optional[torch.Tensor] = None
    ready_event: Optional[torch.cuda.Event] = None # Check D2H
    batch_idx: int = 0
    global_block_id: int = 0
    source_layer_idx: Optional[int] = None
    is_alias: bool = False
    chunk_kind: str = "encoded"
    payload_arena: Optional[torch.Tensor] = None
    payload_offset: int = 0
    payload_owner_key: Optional[Any] = None
    codec_metadata: Optional[Dict[str, Any]] = None


@dataclass
class LayerPastHiddens:
    layer_idx: int
    encoded_chunks_by_batch: List[List[EncodedChunk]]
    active_blocks_gpu: Optional[torch.Tensor]
    active_block_lens: Optional[torch.Tensor]
    past_lens: torch.Tensor
    logical_chunks_by_layer: Optional[Dict[int, List[List[EncodedChunk]]]] = None
    ash_static_layout: Optional[Any] = None
    qbi_cache: Optional[Any] = None
    qbc_cache: Optional[Any] = None
    qbclerp_cache: Optional[Any] = None

    @property
    def batch_size(self) -> int:
        return len(self.encoded_chunks_by_batch)

    @property
    def max_past_len(self) -> int:
        return int(self.past_lens.max().item()) if self.past_lens.numel() > 0 else 0

class HSHiddenStore:
    def __init__(self, config):
        self.config = config
        self.block_size = config.block_size
        self.hidden_dim = config.hidden_dim
        self.codec_name = config.codec_name
        self.qbclerp_enabled = self.codec_name == QBCLERP_CODEC_NAME
        if self.qbclerp_enabled:
            self.block_size = int(getattr(config, "hs_qbclerp_block_tokens", self.block_size) or self.block_size)
        self.multi_layer_nlerp_enabled = self.codec_name == MULTI_LAYER_NLERP_CODEC_NAME
        self.adaptive_shared_hidden_enabled = self.codec_name == ADAPTIVE_SHARED_HIDDEN_INT4_CODEC_NAME
        self.qbi_adaptive_enabled = self.codec_name == QBI_ADAPTIVE_CODEC_NAME
        self.qbi_enabled = self.codec_name in {QBI_CODEC_NAME, QBI_ADAPTIVE_CODEC_NAME}
        self.qbc_enabled = self.codec_name in {QBC_FP16_CODEC_NAME, QBC_INT4_CODEC_NAME}
        self.async_offload_enabled = bool(getattr(config, "async_store", True))
        self.async_compression_enabled = bool(getattr(config, "async_compression", False))
        self.storage_device = str(getattr(config, "device", "cpu") or "cpu").lower()
        self.max_gen_len = int(getattr(config, "max_gen_len", 0) or 0)
        
        if self.storage_device not in ("cpu", "cuda"):
            raise ValueError(
                f"[HSOffload] Unsupported hidden-store device: {self.storage_device!r}. "
                "Expected 'cpu' or 'cuda'."
            )

        if self.storage_device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("[HSOffload] hidden-store device='cuda' requires CUDA.")

        if self.async_compression_enabled and not self.async_offload_enabled:
            raise ValueError(
                "[HSOffload] async_compression requires async_store/async offload to stay enabled."
            )
        if self.multi_layer_nlerp_enabled and self.async_compression_enabled:
            raise ValueError(
                "[MultiLayerNLERP] async_compression=True is not supported for multi_layer_nlerp; "
                "group compression must run synchronously before async store."
            )
        if self.adaptive_shared_hidden_enabled and self.async_compression_enabled:
            raise ValueError(
                "[AdaptiveSharedHiddenInt4] async_compression=True is not supported for adaptive_shared_hidden_int4; "
                "adaptive group selection must run synchronously before async store."
            )
        if self.qbi_enabled and self.async_compression_enabled:
            raise ValueError(
                "[QBI] async_compression=True is not supported for qbi; "
                "boundary anchors are encoded synchronously into the static cache."
            )
        if self.qbc_enabled and self.async_compression_enabled:
            raise ValueError(
                "[QBC] hs_async_compression=True is not supported for qbc_fp16/qbc_int4; "
                "QBC requires synchronized full-layer blocks before static-cache encoding."
            )
        if self.qbclerp_enabled and self.async_compression_enabled:
            raise ValueError(
                "[QBCLERP] hs_async_compression=True is not supported for qbclerp; "
                "QBCLERP uses its own CUDA compression stream and event pipeline."
            )
        self.layer_alias_enabled = bool(getattr(config, "layer_alias_enabled", False))
        configured_alias_threshold = getattr(config, "layer_alias_threshold", None)
        self.layer_alias_threshold = None
        if self.layer_alias_enabled:
            if configured_alias_threshold is None:
                raise ValueError("[HSOffload] layer_alias_enabled requires layer_alias_threshold to be set.")
            self.layer_alias_threshold = float(configured_alias_threshold)
            if not -1.0 <= self.layer_alias_threshold <= 1.0:
                raise ValueError(
                    f"[HSOffload] layer_alias_threshold must be in [-1, 1], got {self.layer_alias_threshold}."
                )
        if self.multi_layer_nlerp_enabled and self.layer_alias_enabled:
            raise ValueError("[MultiLayerNLERP] layer_alias_enabled=True is not supported with multi_layer_nlerp.")
        if self.adaptive_shared_hidden_enabled and self.layer_alias_enabled:
            raise ValueError("[AdaptiveSharedHiddenInt4] layer_alias_enabled=True is not supported with adaptive_shared_hidden_int4.")
        if self.qbi_enabled and self.layer_alias_enabled:
            raise ValueError("[QBI] layer_alias_enabled=True is not supported with qbi.")
        if self.qbc_enabled and self.layer_alias_enabled:
            raise ValueError("[QBC] layer_alias_enabled=True is not supported with qbc.")
        if self.qbclerp_enabled and self.layer_alias_enabled:
            raise ValueError("[QBCLERP] layer_alias_enabled=True is not supported with qbclerp.")

        # Initialize Codec
        if self.codec_name not in CODEC_REGISTRY:
            raise ValueError(f"Unknown codec: {self.codec_name}. Available: {list(CODEC_REGISTRY.keys())}")
        codec_cls = CODEC_REGISTRY[self.codec_name]
        codec_kwargs = {}
        codec_params = inspect.signature(codec_cls).parameters
        configured_outlier_k = getattr(config, "outlier_k", None)
        if configured_outlier_k is not None:
            if "outlier_k" in codec_params:
                codec_kwargs["outlier_k"] = int(configured_outlier_k)
            else:
                logger.info(
                    f"[HSOffload] Ignoring outlier_k={configured_outlier_k} for codec {self.codec_name}; "
                    "the codec constructor does not accept outlier_k."
                )
        configured_group_size = getattr(config, "quant_group_size", None)
        if configured_group_size is not None:
            if "group_size" in codec_params:
                codec_kwargs["group_size"] = int(configured_group_size)
            elif not self.adaptive_shared_hidden_enabled:
                logger.info(
                    f"[HSOffload] Ignoring quant_group_size={configured_group_size} for codec {self.codec_name}; "
                    "the codec constructor does not accept group_size."
                )
        configured_nlerp_prefix_layers = getattr(config, "nlerp_prefix_layers", None)
        if configured_nlerp_prefix_layers is not None and "prefix_layers" in codec_params:
            codec_kwargs["prefix_layers"] = int(configured_nlerp_prefix_layers)
        configured_nlerp_layer_group_size = getattr(config, "nlerp_layer_group_size", None)
        if configured_nlerp_layer_group_size is not None and "layer_group_size" in codec_params:
            codec_kwargs["layer_group_size"] = int(configured_nlerp_layer_group_size)
        configured_ash_prefix_layers = getattr(config, "ash_prefix_layers", None)
        if configured_ash_prefix_layers is not None and "prefix_layers" in codec_params:
            codec_kwargs["prefix_layers"] = int(configured_ash_prefix_layers)
        configured_ash_base_group_size = getattr(config, "ash_base_group_size", None)
        if configured_ash_base_group_size is not None and "base_group_size" in codec_params:
            codec_kwargs["base_group_size"] = int(configured_ash_base_group_size)
        configured_ash_split_group_size = getattr(config, "ash_split_group_size", None)
        if configured_ash_split_group_size is not None and "split_group_size" in codec_params:
            codec_kwargs["split_group_size"] = int(configured_ash_split_group_size)
        configured_ash_split_topk = getattr(config, "ash_split_topk", None)
        if configured_ash_split_topk is not None and "split_topk" in codec_params:
            codec_kwargs["split_topk"] = int(configured_ash_split_topk)
        configured_ash_quant_group_size = getattr(config, "ash_quant_group_size", None)
        if configured_ash_quant_group_size is not None and "quant_group_size" in codec_params:
            codec_kwargs["quant_group_size"] = int(configured_ash_quant_group_size)
        configured_ash_prefix_fp16 = getattr(config, "ash_prefix_fp16", None)
        if configured_ash_prefix_fp16 is not None and "prefix_fp16" in codec_params:
            codec_kwargs["prefix_fp16"] = bool(configured_ash_prefix_fp16)
        configured_ash_direction_fp16 = getattr(config, "ash_direction_fp16", None)
        configured_qbi_stride = getattr(config, "hs_qbi_stride", None)
        if configured_qbi_stride is None:
            configured_qbi_stride = getattr(config, "qbi_stride", None)
        if configured_qbi_stride is None:
            configured_qbi_stride = getattr(config, "qbi_group_size", None)
        if configured_qbi_stride is not None and self.qbi_enabled:
            if "stride" in codec_params:
                codec_kwargs["stride"] = int(configured_qbi_stride)
            elif "layer_group_size" in codec_params:
                codec_kwargs["layer_group_size"] = int(configured_qbi_stride)
        configured_qbi_quant_group_size = getattr(config, "qbi_quant_group_size", None)
        if configured_qbi_quant_group_size is not None and self.qbi_enabled and "quant_group_size" in codec_params:
            codec_kwargs["quant_group_size"] = int(configured_qbi_quant_group_size)
        configured_qbi_exact_layer = getattr(config, "qbi_exact_layer", None)
        if self.qbi_adaptive_enabled and "exact_layer" in codec_params:
            codec_kwargs["exact_layer"] = configured_qbi_exact_layer
        configured_qbi_exact_layers = getattr(config, "qbi_exact_layers", None)
        if self.qbi_adaptive_enabled and "exact_layers" in codec_params:
            codec_kwargs["exact_layers"] = configured_qbi_exact_layers
        configured_qbi_rel_l2_threshold = getattr(config, "qbi_rel_l2_threshold", None)
        if self.qbi_adaptive_enabled and "rel_l2_threshold" in codec_params:
            codec_kwargs["rel_l2_threshold"] = configured_qbi_rel_l2_threshold
        def _qbc_config_value(canonical_name: str, public_name: str, default=None):
            public_value = getattr(config, public_name, None)
            if public_value is not None:
                return public_value
            return getattr(config, canonical_name, default)

        configured_qbc_group_size = _qbc_config_value("qbc_group_size", "hs_qbc_group_size")
        if configured_qbc_group_size is not None and self.qbc_enabled:
            codec_kwargs["group_size"] = int(configured_qbc_group_size)
        configured_qbc_scheme = _qbc_config_value("qbc_scheme", "hs_qbc_scheme")
        if configured_qbc_scheme is not None and self.qbc_enabled:
            codec_kwargs["scheme"] = str(configured_qbc_scheme)
        configured_qbc_split = _qbc_config_value("qbc_split", "hs_qbc_split")
        if configured_qbc_split is not None and self.qbc_enabled:
            codec_kwargs["split"] = int(configured_qbc_split)
        configured_qbc_quant_group_size = _qbc_config_value("qbc_quant_group_size", "hs_qbc_quant_group_size")
        if configured_qbc_quant_group_size is not None and self.qbc_enabled:
            codec_kwargs["quant_group_size"] = int(configured_qbc_quant_group_size)
        configured_qbc_prefix_layers = _qbc_config_value("qbc_prefix_layers", "hs_qbc_prefix_layers", 0)
        if configured_qbc_prefix_layers is not None and self.qbc_enabled:
            codec_kwargs["prefix_layers"] = int(configured_qbc_prefix_layers)
        configured_qbc_int4_backend = _qbc_config_value(
            "qbc_int4_backend", "hs_qbc_int4_backend", "deepspeed_group_asym"
        )
        if configured_qbc_int4_backend is not None and self.qbc_enabled:
            codec_kwargs["int4_backend"] = str(configured_qbc_int4_backend)
        if self.qbclerp_enabled:
            codec_kwargs["stride"] = int(getattr(config, "hs_qbclerp_stride", 3))
            codec_kwargs["prefix_layers"] = int(getattr(config, "hs_qbclerp_prefix_layers", 4))
            codec_kwargs["quant_group_size"] = int(getattr(config, "hs_qbclerp_quant_group_size", 32))
            codec_kwargs["block_tokens"] = int(getattr(config, "hs_qbclerp_block_tokens", self.block_size))
        if configured_ash_direction_fp16 is not None and "direction_fp16" in codec_params:
            codec_kwargs["direction_fp16"] = bool(configured_ash_direction_fp16)
        configured_num_layers = getattr(config, "num_layers", None)
        if configured_num_layers is None:
            if self.multi_layer_nlerp_enabled:
                raise ValueError(
                    "[MultiLayerNLERP] num_layers must be provided in HSOffloadConfig so the final partial "
                    "layer group can be formed correctly."
                )
            if self.adaptive_shared_hidden_enabled:
                raise ValueError(
                    "[AdaptiveSharedHiddenInt4] num_layers must be provided in HSOffloadConfig so adaptive "
                    "base groups and final partial groups can be formed correctly."
                )
            if self.qbi_enabled:
                raise ValueError(
                    "[QBI] num_layers must be provided in HSOffloadConfig so boundary groups "
                    "and the final partial group can be formed correctly."
                )
            if self.qbc_enabled:
                raise ValueError(
                    "[QBC] num_layers must be provided in HSOffloadConfig so shared-boundary groups "
                    "and the final partial group can be formed correctly."
                )
            if self.qbclerp_enabled:
                raise ValueError(
                    "[QBCLERP] num_layers must be provided in HSOffloadConfig so the anchor schedule "
                    "and curvature segments can be formed correctly."
                )
            logger.warning(
                "[HSOffload] num_layers was not provided in HSOffloadConfig; "
                "falling back to codec num_layers=32. Prefer wiring model.config.num_hidden_layers."
            )
            configured_num_layers = 32
        self.num_layers = int(configured_num_layers)
        self.codec = codec_cls(self.hidden_dim, self.block_size, self.num_layers, **codec_kwargs)
        self.anchor_delta_enabled = self.codec_name == ANCHOR_DELTA_INT4_CODEC_NAME
        self.outlier_k = codec_kwargs.get("outlier_k", None)
        outlier_msg = f", outlier_k={self.outlier_k}" if self.outlier_k is not None else ""
        alias_msg = (
            f", layer_alias_threshold={self.layer_alias_threshold:.6f}"
            if self.layer_alias_enabled and self.layer_alias_threshold is not None
            else ""
        )
        logger.info(
            f"[HSOffload] HSHiddenStore initialized with codec: {self.codec_name}, "
            f"num_layers={self.num_layers}{outlier_msg}{alias_msg}, "
            f"storage_device={self.storage_device}"
        )

        # Store structure: layer_idx -> TList[Tensor of shape [seq_len, hidden_size]]
        self.store = {}
        self.logical_chunks_by_batch = {}
        # Process FP16 active blocks that do not yet contain 64 tokens
        self.offload_stream = torch.cuda.Stream()
        self.active_blocks_gpu = {}
        self.active_block_lens = {}
        self.encoded_block_counts = {}
        self.batch_size = None
        # Stored padded timeline length seen by the shared-control-plane HF
        # decode path. This is not a packed effective token length.
        self._seq_len = 0
        self._seq_lens = None
        self._encode_event_pairs = []
        self._d2h_event_pairs = []
        self._encoded_input_bytes = 0
        self._encoded_output_bytes = 0
        self._encoded_block_count = 0
        self._d2h_copy_bytes = 0
        self._sync_offload_count = 0
        self._async_offload_count = 0
        self._async_compression_count = 0
        self._sync_compression_count = 0
        self._logical_block_count = 0
        self._aliased_block_count = 0
        self._physical_layers_with_storage = set()
        self._layers_with_alias = set()
        self._physical_block_count_by_layer: Dict[int, int] = {}
        self._logical_block_count_by_layer: Dict[int, int] = {}
        self._aliased_block_count_by_layer: Dict[int, int] = {}
        self._prefill_prev_layer_hidden: Optional[torch.Tensor] = None
        self._prefill_prev_layer_idx: Optional[int] = None
        self._prefill_anchor_hiddens: Dict[int, torch.Tensor] = {}
        self._cuda_payload_arenas: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self._hidden_store_payload_arena_live_bytes = 0
        self._hidden_store_payload_arena_capacity_bytes = 0
        self._hidden_store_payload_arena_exact_alloc_count = 0
        self._hidden_store_payload_arena_exact_alloc_bytes = 0
        self._hidden_store_payload_arena_formula_estimate_count = 0
        self._hidden_store_payload_arena_formula_estimated_bytes = 0
        self._hidden_store_payload_arena_formula_validation_failures = 0
        self._hidden_store_payload_arena_growth_count = 0
        self._hidden_store_decode_flush_chunks_total = 0
        self._nlerp_pending_groups: Dict[Tuple[int, int, int], Dict[int, Dict[str, Any]]] = {}
        self.qbi_cache = None
        self._qbi_prefill_hidden_by_layer: Dict[int, torch.Tensor] = {}
        self._qbi_input_hidden_bytes = 0
        self._qbi_storage_bytes = 0
        self.qbc_cache = None
        self._qbc_prefill_hidden_by_layer: Dict[int, torch.Tensor] = {}
        self._qbc_input_hidden_bytes = 0
        self._qbc_storage_bytes = 0
        self.qbclerp_cache = None
        self._qbclerp_input_hidden_bytes = 0
        self._qbclerp_storage_bytes = 0
        self._qbclerp_prefill_compare_by_layer: Dict[int, torch.Tensor] = {}
        self._qbclerp_runtime_prefill_by_layer: Dict[int, torch.Tensor] = {}
        self._qbclerp_runtime_sample_tokens_config = 0
        self._qbclerp_runtime_schedule_tokens = 0
        self._qbclerp_runtime_schedule_full_len = 0
        self._ash_pending_base_groups: Dict[Tuple[int, int, int], Dict[int, Dict[str, Any]]] = {}
        self._ash_ready_base_groups: Dict[Tuple[int, int], Dict[int, Dict[str, Any]]] = {}
        self.ash_static_layout = None
        self._ash_prefill_hidden_by_layer: Dict[int, torch.Tensor] = {}
        self._ash_selected_split_group_indices: Tuple[int, ...] = tuple()
        self._ash_static_input_hidden_bytes = 0
        self._ash_static_storage_bytes = 0

    @staticmethod
    def _timing_pair():
        if not hs_profile_enabled():
            return None
        return torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    @staticmethod
    def _record_start(pair, stream):
        if pair is not None:
            pair[0].record(stream)

    @staticmethod
    def _record_end(pair, stream, sink):
        if pair is not None:
            pair[1].record(stream)
            sink.append(pair)

    def _normalize_hidden_batch(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states.detach().to(torch.cuda.current_device(), dtype=self.config.store_dtype)
        if hidden_states.dim() == 2:
            hidden_states = hidden_states.unsqueeze(0)
        if hidden_states.dim() != 3:
            raise ValueError(f"[HSOffload] Expected hidden states with rank 2 or 3, got shape {tuple(hidden_states.shape)}")
        if hidden_states.size(-1) != self.hidden_dim:
            raise ValueError(
                f"[HSOffload] Hidden dim mismatch. Expected {self.hidden_dim}, got {hidden_states.size(-1)}."
            )
        return hidden_states

    def _ensure_batch_size(self, batch_size: int):
        if self.batch_size is None:
            self.batch_size = batch_size
        elif self.batch_size != batch_size:
            raise ValueError(
                f"[HSOffload] Batch size changed within the same runtime state: {self.batch_size} -> {batch_size}."
            )

    def _make_codec_block_id(self, batch_idx: int, block_idx: int) -> int:
        return (int(batch_idx) << 32) | int(block_idx)

    def _local_block_id_from_global(self, global_block_id: int) -> int:
        return int(global_block_id) & 0xFFFFFFFF

    def _group_encoded_chunks(self, layer_idx: int) -> List[List[EncodedChunk]]:
        grouped = self.logical_chunks_by_batch.get(layer_idx)
        if grouped is None:
            return []
        return [list(batch_chunks) for batch_chunks in grouped]

    @staticmethod
    def _chunk_kind(chunk: EncodedChunk) -> str:
        kind = getattr(chunk, "chunk_kind", None)
        if kind:
            return str(kind)
        return "alias" if getattr(chunk, "is_alias", False) else "encoded"

    def _append_logical_chunk(self, layer_idx: int, batch_idx: int, chunk: EncodedChunk) -> None:
        chunk.source_layer_idx = int(layer_idx) if chunk.source_layer_idx is None else int(chunk.source_layer_idx)
        self.store[layer_idx].append(chunk)
        self.logical_chunks_by_batch[layer_idx][batch_idx].append(chunk)
        self._logical_block_count += 1
        self._logical_block_count_by_layer[layer_idx] = self._logical_block_count_by_layer.get(layer_idx, 0) + 1

        chunk_kind = self._chunk_kind(chunk)
        if chunk_kind == "alias":
            self._aliased_block_count += 1
            self._layers_with_alias.add(int(layer_idx))
            self._aliased_block_count_by_layer[layer_idx] = self._aliased_block_count_by_layer.get(layer_idx, 0) + 1
        else:
            self._physical_layers_with_storage.add(int(layer_idx))
            self._physical_block_count_by_layer[layer_idx] = self._physical_block_count_by_layer.get(layer_idx, 0) + 1

    def _logical_chunk_for(self, layer_idx: int, batch_idx: int, local_block_id: int) -> Optional[EncodedChunk]:
        grouped = self.logical_chunks_by_batch.get(layer_idx)
        if grouped is None or batch_idx >= len(grouped):
            return None
        batch_chunks = grouped[batch_idx]
        if local_block_id < 0 or local_block_id >= len(batch_chunks):
            return None
        return batch_chunks[local_block_id]

    def _resolve_logical_chunk(
        self,
        layer_idx: int,
        chunk: EncodedChunk,
        depth: int = 0,
        visited: Optional[set[tuple[int, int, int]]] = None,
    ) -> EncodedChunk:
        if self._chunk_kind(chunk) != "alias":
            return chunk

        if chunk.source_layer_idx is None:
            raise RuntimeError(f"[HSOffload] Alias chunk for layer {layer_idx} is missing source_layer_idx metadata.")
        if depth > self.num_layers:
            raise RuntimeError(f"[HSOffload] Alias resolution exceeded num_layers for layer {layer_idx}.")

        batch_idx = int(chunk.batch_idx)
        local_block_id = self._local_block_id_from_global(chunk.global_block_id)
        source_layer_idx = int(chunk.source_layer_idx)
        visit_key = (source_layer_idx, batch_idx, local_block_id)
        if visited is None:
            visited = set()
        if visit_key in visited:
            raise RuntimeError(f"[HSOffload] Detected alias cycle while resolving layer {layer_idx}: {visit_key}.")
        visited.add(visit_key)

        source_chunk = self._logical_chunk_for(source_layer_idx, batch_idx, local_block_id)
        if source_chunk is None:
            raise RuntimeError(
                "[HSOffload] Alias source chunk is missing from logical metadata: "
                f"target_layer={layer_idx}, source_layer={source_layer_idx}, batch={batch_idx}, block={local_block_id}."
            )
        return self._resolve_logical_chunk(source_layer_idx, source_chunk, depth + 1, visited)

    @staticmethod
    def _flatten_block_for_similarity(block: torch.Tensor) -> torch.Tensor:
        return block.detach().float().reshape(-1)

    def _block_cosine_similarity(self, candidate: torch.Tensor, reference: torch.Tensor) -> float:
        candidate_flat = self._flatten_block_for_similarity(candidate)
        reference_flat = self._flatten_block_for_similarity(reference)
        if candidate_flat.numel() == 0 or reference_flat.numel() == 0:
            raise ValueError("[HSOffload] Cannot compute alias cosine on empty blocks.")
        eps = 1e-12
        return float(
            torch.nn.functional.cosine_similarity(
                candidate_flat.unsqueeze(0),
                reference_flat.unsqueeze(0),
                dim=1,
                eps=eps,
            ).item()
        )

    def _should_alias_block(
        self,
        layer_idx: int,
        batch_idx: int,
        local_block_id: int,
        candidate_block: torch.Tensor,
        reference_block: Optional[torch.Tensor],
    ) -> bool:
        if not self.layer_alias_enabled or self.layer_alias_threshold is None:
            return False
        if layer_idx <= 0 or reference_block is None:
            return False
        if self._logical_chunk_for(layer_idx - 1, batch_idx, local_block_id) is None:
            return False
        cosine = self._block_cosine_similarity(candidate_block, reference_block)
        return cosine >= self.layer_alias_threshold

    def _make_alias_chunk(
        self,
        batch_idx: int,
        global_block_id: int,
        source_layer_idx: int,
    ) -> EncodedChunk:
        return EncodedChunk(
            payload=None,
            actual_bytes=0,
            anchor=None,
            ready_event=None,
            batch_idx=int(batch_idx),
            global_block_id=int(global_block_id),
            source_layer_idx=int(source_layer_idx),
            is_alias=True,
            chunk_kind="alias",
        )

    @staticmethod
    def _align_payload_offset(value: int, alignment: int = CUDA_PAYLOAD_ARENA_ALIGNMENT) -> int:
        return ((int(value) + int(alignment) - 1) // int(alignment)) * int(alignment)

    @staticmethod
    def _env_flag_enabled(name: str, default: str = "1") -> bool:
        raw = os.environ.get(name, default)
        return str(raw).strip().lower() not in ("", "0", "false", "no", "off")

    def _recount_cuda_payload_arena_bytes(self) -> None:
        live_bytes = 0
        capacity_bytes = 0
        for record in self._cuda_payload_arenas.values():
            live_bytes += int(record.get("used_bytes", 0))
            capacity_bytes += int(record.get("capacity_bytes", 0))
        self._hidden_store_payload_arena_live_bytes = int(live_bytes)
        self._hidden_store_payload_arena_capacity_bytes = int(capacity_bytes)

    def _block_w4a2_formula_arena_enabled(self) -> bool:
        return self.storage_device == "cuda" and self.codec_name == BLOCK_W4A2_CODEC_NAME

    def _block_w4a2_formula_arena_strict_enabled(self) -> bool:
        return self._env_flag_enabled("HS_BLOCK_W4A2_FORMULA_ARENA_STRICT", "1")

    @staticmethod
    def _make_cuda_payload_arena_owner_key(layer_idx: int, batch_idx: int, generation: int) -> Tuple[str, int, int, int]:
        return ("hidden_store_cuda_payload_arena", int(layer_idx), int(batch_idx), int(generation))

    def _block_w4a2_hot_blocks_per_token_block(self) -> int:
        value = int(getattr(self.codec, "outlier_k", getattr(self.config, "outlier_k", 0) or 0) or 0)
        if value < 0:
            raise RuntimeError(f"[BlockW4A2] outlier_k must be >= 0, got {value}.")
        return value

    def _block_w4a2_rescue_k(self) -> int:
        value = int(getattr(self.codec, "rescue_k", BLOCK_W4A2_RESCUE_K) or BLOCK_W4A2_RESCUE_K)
        if value <= 0:
            raise RuntimeError(f"[BlockW4A2] rescue_k must be > 0, got {value}.")
        return value

    def _block_w4a2_token_block_size(self) -> int:
        return int(getattr(self.codec, "token_block_size", BLOCK_W4A2_TOKEN_BLOCK_SIZE) or BLOCK_W4A2_TOKEN_BLOCK_SIZE)

    def _block_w4a2_dim_block_size(self) -> int:
        base_codec = getattr(self.codec, "base_codec", self.codec)
        return int(getattr(base_codec, "group_size", BLOCK_W4A2_DIM_BLOCK_SIZE) or BLOCK_W4A2_DIM_BLOCK_SIZE)

    def _planned_decode_steps_for_prefill_seq_len(self, seq_len: int) -> int:
        if self.max_gen_len <= 0:
            return 0
        return max(int(self.max_gen_len) - int(seq_len) - 1, 0)

    def _planned_decode_flush_chunks_for_prefill_seq_len(self, seq_len: int) -> int:
        prefill_tail = int(seq_len) % int(self.block_size)
        planned_decode_steps = self._planned_decode_steps_for_prefill_seq_len(seq_len)
        return (prefill_tail + planned_decode_steps) // int(self.block_size)

    def _estimate_block_w4a2_chunk_payload_bytes(self, token_len: int) -> int:
        return estimate_block_w4a2_chunk_payload_bytes(
            chunk_tokens=int(self.block_size),
            hidden_dim=int(self.hidden_dim),
            token_block_size=self._block_w4a2_token_block_size(),
            dim_block_size=self._block_w4a2_dim_block_size(),
            hot_blocks_per_token_block=self._block_w4a2_hot_blocks_per_token_block(),
            rescue_k=self._block_w4a2_rescue_k(),
            token_len=int(token_len),
        )

    def _build_exact_cuda_payload_arena_layout(self, expected_lengths: List[int]) -> Tuple[List[int], int]:
        offsets: List[int] = []
        total_bytes = 0
        for expected_length in expected_lengths:
            total_bytes = self._align_payload_offset(total_bytes)
            offsets.append(int(total_bytes))
            total_bytes += int(expected_length)
        return offsets, int(total_bytes)

    def _allocate_exact_cuda_payload_arena_record(
        self,
        *,
        layer_idx: int,
        batch_idx: int,
        payload_device: torch.device,
        expected_lengths: List[int],
        record_formula_metrics: bool,
    ) -> Dict[str, Any]:
        if not expected_lengths:
            raise RuntimeError("[HSOffload] expected_lengths must be non-empty for exact CUDA payload arena allocation.")
        offsets, total_bytes = self._build_exact_cuda_payload_arena_layout(expected_lengths)
        arena = torch.empty((int(total_bytes),), device=payload_device, dtype=torch.uint8)
        generation = 0
        owner_key = self._make_cuda_payload_arena_owner_key(layer_idx, batch_idx, generation)
        record = {
            "arena": arena,
            "used_bytes": 0,
            "capacity_bytes": int(arena.numel()),
            "owner_key": owner_key,
            "generation": generation,
            "chunks": [],
            "expected_offsets": tuple(int(v) for v in offsets),
            "expected_lengths": tuple(int(v) for v in expected_lengths),
            "next_chunk_idx": 0,
            "formula_exact": True,
        }
        self._cuda_payload_arenas[(int(layer_idx), int(batch_idx))] = record
        self._hidden_store_payload_arena_exact_alloc_count += 1
        self._hidden_store_payload_arena_exact_alloc_bytes += int(arena.numel())
        if record_formula_metrics:
            self._hidden_store_payload_arena_formula_estimate_count += len(expected_lengths)
            self._hidden_store_payload_arena_formula_estimated_bytes += int(sum(int(v) for v in expected_lengths))
        self._recount_cuda_payload_arena_bytes()
        return record

    def _prepare_block_w4a2_exact_prefill_batch_arena(
        self,
        *,
        layer_idx: int,
        batch_idx: int,
        payload_device: torch.device,
        encoded_token_lens: List[int],
    ) -> Optional[Dict[str, Any]]:
        if not self._block_w4a2_formula_arena_enabled() or not encoded_token_lens:
            return None
        expected_lengths = [self._estimate_block_w4a2_chunk_payload_bytes(token_len) for token_len in encoded_token_lens]
        key = (int(layer_idx), int(batch_idx))
        existing = self._cuda_payload_arenas.get(key)
        if existing is not None:
            same_lengths = tuple(int(v) for v in expected_lengths) == tuple(int(v) for v in existing.get("expected_lengths", ()))
            if existing.get("formula_exact") and same_lengths and int(existing.get("next_chunk_idx", 0)) == 0:
                return existing
            if self._block_w4a2_formula_arena_strict_enabled():
                raise RuntimeError(
                    "[BlockW4A2] exact CUDA payload arena already exists before prefill allocation and cannot be reused safely: "
                    f"layer_idx={layer_idx}, batch_idx={batch_idx}, codec_name={self.codec_name}."
                )
            self._cuda_payload_arenas.pop(key, None)
        return self._allocate_exact_cuda_payload_arena_record(
            layer_idx=layer_idx,
            batch_idx=batch_idx,
            payload_device=payload_device,
            expected_lengths=expected_lengths,
            record_formula_metrics=True,
        )

    def _ensure_cuda_payload_arena_record_debug(
        self,
        *,
        layer_idx: int,
        batch_idx: int,
        payload_device: torch.device,
        actual_bytes: int,
    ) -> Dict[str, Any]:
        key = (int(layer_idx), int(batch_idx))
        record = self._cuda_payload_arenas.get(key)
        aligned_actual = self._align_payload_offset(actual_bytes)
        if record is None:
            arena = torch.empty((int(aligned_actual),), device=payload_device, dtype=torch.uint8)
            record = {
                "arena": arena,
                "used_bytes": 0,
                "capacity_bytes": int(arena.numel()),
                "owner_key": self._make_cuda_payload_arena_owner_key(layer_idx, batch_idx, 0),
                "generation": 0,
                "chunks": [],
                "expected_offsets": (),
                "expected_lengths": (),
                "next_chunk_idx": 0,
                "formula_exact": False,
            }
            self._cuda_payload_arenas[key] = record
            self._hidden_store_payload_arena_exact_alloc_count += 1
            self._hidden_store_payload_arena_exact_alloc_bytes += int(arena.numel())
            self._recount_cuda_payload_arena_bytes()
            return record

        required_bytes = self._align_payload_offset(int(record.get("used_bytes", 0))) + int(actual_bytes)
        if required_bytes <= int(record.get("capacity_bytes", 0)):
            return record

        old_arena = record["arena"]
        used_bytes = int(record.get("used_bytes", 0))
        new_arena = torch.empty((int(required_bytes),), device=payload_device, dtype=torch.uint8)
        if used_bytes > 0:
            new_arena[:used_bytes].copy_(old_arena[:used_bytes], non_blocking=False)
        self._hidden_store_payload_arena_growth_count += 1
        generation = int(record.get("generation", 0)) + 1
        owner_key = self._make_cuda_payload_arena_owner_key(layer_idx, batch_idx, generation)
        for chunk in record.get("chunks", []):
            if getattr(chunk, "is_alias", False):
                continue
            payload_offset = int(getattr(chunk, "payload_offset", 0))
            actual = int(getattr(chunk, "actual_bytes", 0))
            chunk.payload_arena = new_arena
            chunk.payload_offset = payload_offset
            chunk.payload_owner_key = owner_key
            chunk.payload = new_arena[payload_offset: payload_offset + actual]
        record.update({
            "arena": new_arena,
            "capacity_bytes": int(new_arena.numel()),
            "owner_key": owner_key,
            "generation": generation,
            "formula_exact": False,
        })
        self._recount_cuda_payload_arena_bytes()
        return record

    def _store_encoded_payload_in_cuda_arena_debug(
        self,
        encoded_gpu,
        *,
        layer_idx: int,
        batch_idx: int,
        global_block_id: int,
        ready_event: Optional[torch.cuda.Event],
    ) -> EncodedChunk:
        payload_gpu = encoded_gpu.payload.contiguous()
        anchor_gpu = encoded_gpu.anchor.contiguous().clone() if encoded_gpu.anchor is not None else None
        actual_bytes = int(encoded_gpu.actual_bytes)
        record = self._ensure_cuda_payload_arena_record_debug(
            layer_idx=layer_idx,
            batch_idx=batch_idx,
            payload_device=payload_gpu.device,
            actual_bytes=actual_bytes,
        )
        write_offset = self._align_payload_offset(int(record.get("used_bytes", 0)))
        arena = record["arena"]
        arena[write_offset: write_offset + actual_bytes].copy_(
            payload_gpu[:actual_bytes],
            non_blocking=ready_event is not None,
        )
        chunk = EncodedChunk(
            payload=arena[write_offset: write_offset + actual_bytes],
            actual_bytes=actual_bytes,
            anchor=anchor_gpu,
            ready_event=ready_event,
            batch_idx=int(batch_idx),
            global_block_id=int(global_block_id),
            payload_arena=arena,
            payload_offset=int(write_offset),
            payload_owner_key=record["owner_key"],
            codec_metadata=getattr(encoded_gpu, "codec_metadata", None),
        )
        record.setdefault("chunks", []).append(chunk)
        record["used_bytes"] = int(write_offset + actual_bytes)
        self._recount_cuda_payload_arena_bytes()
        return chunk

    def _store_encoded_payload_in_exact_cuda_arena(
        self,
        encoded_gpu,
        *,
        layer_idx: int,
        batch_idx: int,
        global_block_id: int,
        ready_event: Optional[torch.cuda.Event],
        token_len: int,
    ) -> EncodedChunk:
        key = (int(layer_idx), int(batch_idx))
        actual_bytes = int(encoded_gpu.actual_bytes)
        record = self._cuda_payload_arenas.get(key)
        if record is None:
            record = self._allocate_exact_cuda_payload_arena_record(
                layer_idx=layer_idx,
                batch_idx=batch_idx,
                payload_device=encoded_gpu.payload.device,
                expected_lengths=[self._estimate_block_w4a2_chunk_payload_bytes(token_len)],
                record_formula_metrics=True,
            )

        expected_lengths = tuple(int(v) for v in record.get("expected_lengths", ()))
        next_chunk_idx = int(record.get("next_chunk_idx", 0))
        if next_chunk_idx >= len(expected_lengths):
            message = (
                "[BlockW4A2] exact CUDA payload arena exhausted and dynamic growth is disabled by default: "
                f"layer_idx={layer_idx}, batch_idx={batch_idx}, chunk_idx={next_chunk_idx}, "
                f"planned_chunks={len(expected_lengths)}, token_len={int(token_len)}, hidden_dim={self.hidden_dim}, "
                f"outlier_k={self._block_w4a2_hot_blocks_per_token_block()}, rescue_k={self._block_w4a2_rescue_k()}, "
                f"codec_name={self.codec_name}."
            )
            if self._block_w4a2_formula_arena_strict_enabled():
                raise RuntimeError(message)
            return self._store_encoded_payload_in_cuda_arena_debug(
                encoded_gpu,
                layer_idx=layer_idx,
                batch_idx=batch_idx,
                global_block_id=global_block_id,
                ready_event=ready_event,
            )

        expected_bytes = int(expected_lengths[next_chunk_idx])
        if actual_bytes != expected_bytes:
            self._hidden_store_payload_arena_formula_validation_failures += 1
            message = (
                "[BlockW4A2] formula-exact CUDA payload arena validation failed: "
                f"layer_idx={layer_idx}, batch_idx={batch_idx}, chunk_idx={next_chunk_idx}, token_len={int(token_len)}, "
                f"hidden_dim={self.hidden_dim}, outlier_k={self._block_w4a2_hot_blocks_per_token_block()}, "
                f"rescue_k={self._block_w4a2_rescue_k()}, expected_bytes={expected_bytes}, actual_bytes={actual_bytes}, "
                f"codec_name={self.codec_name}."
            )
            if self._block_w4a2_formula_arena_strict_enabled():
                raise RuntimeError(message)
            return self._store_encoded_payload_in_cuda_arena_debug(
                encoded_gpu,
                layer_idx=layer_idx,
                batch_idx=batch_idx,
                global_block_id=global_block_id,
                ready_event=ready_event,
            )

        payload_gpu = encoded_gpu.payload.contiguous()
        anchor_gpu = encoded_gpu.anchor.contiguous().clone() if encoded_gpu.anchor is not None else None
        write_offset = int(record["expected_offsets"][next_chunk_idx])
        arena = record["arena"]
        arena[write_offset: write_offset + actual_bytes].copy_(
            payload_gpu[:actual_bytes],
            non_blocking=ready_event is not None,
        )
        chunk = EncodedChunk(
            payload=arena[write_offset: write_offset + actual_bytes],
            actual_bytes=actual_bytes,
            anchor=anchor_gpu,
            ready_event=ready_event,
            batch_idx=int(batch_idx),
            global_block_id=int(global_block_id),
            payload_arena=arena,
            payload_offset=int(write_offset),
            payload_owner_key=record["owner_key"],
            codec_metadata=getattr(encoded_gpu, "codec_metadata", None),
        )
        record.setdefault("chunks", []).append(chunk)
        record["next_chunk_idx"] = next_chunk_idx + 1
        record["used_bytes"] = int(write_offset + actual_bytes)
        self._recount_cuda_payload_arena_bytes()
        return chunk

    def _store_encoded_payload_in_cuda_arena(
        self,
        encoded_gpu,
        *,
        layer_idx: int,
        batch_idx: int,
        global_block_id: int,
        ready_event: Optional[torch.cuda.Event],
        token_len: Optional[int] = None,
    ) -> EncodedChunk:
        if self._block_w4a2_formula_arena_enabled():
            return self._store_encoded_payload_in_exact_cuda_arena(
                encoded_gpu,
                layer_idx=layer_idx,
                batch_idx=batch_idx,
                global_block_id=global_block_id,
                ready_event=ready_event,
                token_len=int(token_len if token_len is not None else self.block_size),
            )
        return self._store_encoded_payload_in_cuda_arena_debug(
            encoded_gpu,
            layer_idx=layer_idx,
            batch_idx=batch_idx,
            global_block_id=global_block_id,
            ready_event=ready_event,
        )

    def _rebuild_cuda_payload_arenas_from_grouped_chunks(self, grouped_chunks_by_layer: Dict[int, list]) -> None:
        if self.storage_device != "cuda":
            return

        rebuilt_records: Dict[Tuple[int, int], Dict[str, Any]] = {}
        for layer_idx, grouped_chunks in grouped_chunks_by_layer.items():
            for batch_idx, batch_chunks in enumerate(grouped_chunks):
                encoded_chunks = [
                    chunk
                    for chunk in batch_chunks
                    if self._chunk_kind(chunk) == "encoded"
                    and getattr(chunk, "payload", None) is not None
                    and int(getattr(chunk, "actual_bytes", 0) or 0) > 0
                ]
                if not encoded_chunks:
                    continue

                payload_device = encoded_chunks[0].payload.device
                expected_lengths = [int(chunk.actual_bytes) for chunk in encoded_chunks]
                offsets, used_bytes = self._build_exact_cuda_payload_arena_layout(expected_lengths)
                arena = torch.empty((int(used_bytes),), device=payload_device, dtype=torch.uint8)
                owner_key = self._make_cuda_payload_arena_owner_key(layer_idx, batch_idx, 0)
                for offset, chunk in zip(offsets, encoded_chunks):
                    actual_bytes = int(chunk.actual_bytes)
                    arena[offset: offset + actual_bytes].copy_(
                        chunk.payload[:actual_bytes],
                        non_blocking=False,
                    )
                    chunk.payload = arena[offset: offset + actual_bytes]
                    chunk.payload_arena = arena
                    chunk.payload_offset = int(offset)
                    chunk.payload_owner_key = owner_key

                rebuilt_records[(int(layer_idx), int(batch_idx))] = {
                    "arena": arena,
                    "used_bytes": int(used_bytes),
                    "capacity_bytes": int(arena.numel()),
                    "owner_key": owner_key,
                    "generation": 0,
                    "chunks": encoded_chunks,
                    "expected_offsets": tuple(int(v) for v in offsets),
                    "expected_lengths": tuple(expected_lengths),
                    "next_chunk_idx": len(encoded_chunks),
                    "formula_exact": False,
                }
                self._hidden_store_payload_arena_exact_alloc_count += 1
                self._hidden_store_payload_arena_exact_alloc_bytes += int(arena.numel())

        self._cuda_payload_arenas = rebuilt_records
        self._recount_cuda_payload_arena_bytes()

    def _clone_codec_state_value(self, value):
        if torch.is_tensor(value):
            return value.clone()
        return deepcopy(value)

    def _rekey_codec_state(self, block_id_map: Dict[int, int]):
        for attr in (
            "encode_prev_states",
            "decode_prev_states",
            "encode_quantized_states",
            "decode_quantized_states",
        ):
            state = getattr(self.codec, attr, None)
            if not isinstance(state, dict):
                continue

            reordered_state = {}
            for new_block_id, old_block_id in block_id_map.items():
                if old_block_id in state:
                    reordered_state[int(new_block_id)] = self._clone_codec_state_value(state[old_block_id])
            state.clear()
            state.update(reordered_state)

    def _init_layer_state(self, layer_idx: int, device: torch.device, batch_size: int):
        if layer_idx in self.store:
            return

        self.store[layer_idx] = []
        self.logical_chunks_by_batch[layer_idx] = [[] for _ in range(batch_size)]
        self.encoded_block_counts[layer_idx] = torch.zeros(batch_size, dtype=torch.long)
        self.active_block_lens[layer_idx] = torch.zeros(batch_size, dtype=torch.long)
        self.active_blocks_gpu[layer_idx] = torch.empty(
            (batch_size, self.block_size, self.hidden_dim),
            dtype=self.config.store_dtype,
            device=device,
        )

    def _clone_encoded_to_gpu_store(
        self,
        encoded_gpu,
        layer_idx: int,
        batch_idx: int,
        global_block_id: int,
        token_len: Optional[int] = None,
    ) -> EncodedChunk:
        # Keep completed encoded hidden blocks resident on GPU in a canonical per-layer/per-batch arena.
        return self._store_encoded_payload_in_cuda_arena(
            encoded_gpu,
            layer_idx=layer_idx,
            batch_idx=batch_idx,
            global_block_id=global_block_id,
            ready_event=None,
            token_len=token_len,
        )


    def _async_encode_and_store_on_gpu(
        self,
        chunk_gpu: torch.Tensor,
        layer_idx: int,
        batch_idx: int,
        global_block_id: int,
        token_len: Optional[int] = None,
        ref_chunk: Optional[torch.Tensor] = None,
        ref_layer_idx: Optional[int] = None,
    ) -> EncodedChunk:
        current_stream = torch.cuda.current_stream()
        self.offload_stream.wait_stream(current_stream)

        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        ready_event = torch.cuda.Event()
        with torch.cuda.stream(self.offload_stream):
            start_event.record(self.offload_stream)

            with nvtx_range(f"HS_STORE_ENCODE_ASYNC_GPU_L{int(layer_idx)}"):
                encoded_gpu = self._codec_encode(
                    chunk_gpu,
                    layer_idx,
                    global_block_id,
                    ref_chunk=ref_chunk,
                    ref_layer_idx=ref_layer_idx,
                )
                stored_chunk = self._store_encoded_payload_in_cuda_arena(
                    encoded_gpu,
                    layer_idx=layer_idx,
                    batch_idx=batch_idx,
                    global_block_id=global_block_id,
                    ready_event=ready_event,
                    token_len=token_len,
                )

            end_event.record(self.offload_stream)
            ready_event.record(self.offload_stream)

            chunk_gpu.record_stream(self.offload_stream)
            if ref_chunk is not None:
                ref_chunk.record_stream(self.offload_stream)
            stored_chunk.payload.record_stream(self.offload_stream)
            if stored_chunk.payload_arena is not None:
                stored_chunk.payload_arena.record_stream(self.offload_stream)
            if stored_chunk.anchor is not None:
                stored_chunk.anchor.record_stream(self.offload_stream)

        self._encode_event_pairs.append((start_event, end_event))
        self._encoded_input_bytes += int(chunk_gpu.numel() * chunk_gpu.element_size())
        self._encoded_output_bytes += int(encoded_gpu.actual_bytes)
        self._encoded_block_count += 1

        return stored_chunk

    def _async_copy_encoded_to_cpu(self, encoded_gpu, layer_idx: int, batch_idx: int, global_block_id: int) -> EncodedChunk:
        # Clone GPU-side payload/anchor before the async D2H copy.
        # Some codecs (notably FP16) expose a view into the mutable active-block
        # buffer; without cloning here, the active block can be overwritten
        # before the offload stream finishes copying its bytes to CPU.
        payload_gpu = encoded_gpu.payload.contiguous().clone()
        anchor_gpu = encoded_gpu.anchor.contiguous().clone() if encoded_gpu.anchor is not None else None

        payload_cpu = torch.empty_like(payload_gpu, device="cpu", pin_memory=True)
        anchor_cpu = torch.empty_like(anchor_gpu, device="cpu", pin_memory=True) if anchor_gpu is not None else None

        # Assure encode is finished.
        current_stream = torch.cuda.current_stream()
        self.offload_stream.wait_stream(current_stream)
        
        ev = torch.cuda.Event()
        with torch.cuda.stream(self.offload_stream):
            d2h_events = self._timing_pair()
            self._record_start(d2h_events, self.offload_stream)
            with nvtx_range(f"HS_STORE_D2H_L{int(layer_idx)}"):
                payload_cpu.copy_(payload_gpu, non_blocking=True)
                if anchor_cpu is not None:
                    anchor_cpu.copy_(anchor_gpu, non_blocking=True)
            self._record_end(d2h_events, self.offload_stream, self._d2h_event_pairs)
            ev.record(self.offload_stream)
        self._d2h_copy_bytes += int(payload_cpu.numel() * payload_cpu.element_size())
        if anchor_cpu is not None:
            self._d2h_copy_bytes += int(anchor_cpu.numel() * anchor_cpu.element_size())

        # Avoid PyTorch GC
        payload_gpu.record_stream(self.offload_stream)
        if anchor_gpu is not None:
            anchor_gpu.record_stream(self.offload_stream)

        return EncodedChunk(
            payload=payload_cpu,
            actual_bytes=encoded_gpu.actual_bytes,
            anchor=anchor_cpu,
            ready_event=ev,
            batch_idx=int(batch_idx),
            global_block_id=int(global_block_id),
            codec_metadata=getattr(encoded_gpu, "codec_metadata", None),
        )    

    def _sync_copy_encoded_to_cpu(self, encoded_gpu, layer_idx: int, batch_idx: int, global_block_id: int) -> EncodedChunk:
        payload_gpu = encoded_gpu.payload.contiguous().clone()
        anchor_gpu = encoded_gpu.anchor.contiguous().clone() if encoded_gpu.anchor is not None else None

        payload_cpu = torch.empty_like(payload_gpu, device="cpu", pin_memory=True)
        anchor_cpu = torch.empty_like(anchor_gpu, device="cpu", pin_memory=True) if anchor_gpu is not None else None

        current_stream = torch.cuda.current_stream()
        d2h_events = self._timing_pair()
        self._record_start(d2h_events, current_stream)
        with nvtx_range(f"HS_STORE_D2H_SYNC_L{int(layer_idx)}"):
            payload_cpu.copy_(payload_gpu, non_blocking=False)
            if anchor_cpu is not None:
                anchor_cpu.copy_(anchor_gpu, non_blocking=False)
        self._record_end(d2h_events, current_stream, self._d2h_event_pairs)

        self._d2h_copy_bytes += int(payload_cpu.numel() * payload_cpu.element_size())
        if anchor_cpu is not None:
            self._d2h_copy_bytes += int(anchor_cpu.numel() * anchor_cpu.element_size())

        return EncodedChunk(
            payload=payload_cpu,
            actual_bytes=encoded_gpu.actual_bytes,
            anchor=anchor_cpu,
            ready_event=None,
            batch_idx=int(batch_idx),
            global_block_id=int(global_block_id),
            codec_metadata=getattr(encoded_gpu, "codec_metadata", None),
        )

    def _codec_encode(
        self,
        chunk_gpu: torch.Tensor,
        layer_idx: int,
        global_block_id: int,
        ref_chunk: Optional[torch.Tensor] = None,
        ref_layer_idx: Optional[int] = None,
    ):
        if self.anchor_delta_enabled:
            return self.codec.encode(
                chunk_gpu,
                layer_idx,
                global_block_id,
                ref_chunk=ref_chunk,
                ref_layer_idx=ref_layer_idx,
            )
        return self.codec.encode(chunk_gpu, layer_idx, global_block_id)

    def _encode_with_profiling(
        self,
        chunk_gpu: torch.Tensor,
        layer_idx: int,
        global_block_id: int,
        ref_chunk: Optional[torch.Tensor] = None,
        ref_layer_idx: Optional[int] = None,
    ):
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        stream = torch.cuda.current_stream()
        start_event.record(stream)
        encoded_gpu = self._codec_encode(
            chunk_gpu,
            layer_idx,
            global_block_id,
            ref_chunk=ref_chunk,
            ref_layer_idx=ref_layer_idx,
        )
        end_event.record(stream)
        self._encode_event_pairs.append((start_event, end_event))
        self._encoded_input_bytes += int(chunk_gpu.numel() * chunk_gpu.element_size())
        self._encoded_output_bytes += int(encoded_gpu.actual_bytes)
        self._encoded_block_count += 1
        return encoded_gpu

    def _async_encode_and_copy_to_cpu(
        self,
        chunk_gpu: torch.Tensor,
        layer_idx: int,
        batch_idx: int,
        global_block_id: int,
        ref_chunk: Optional[torch.Tensor] = None,
        ref_layer_idx: Optional[int] = None,
    ) -> EncodedChunk:
        payload_cpu = None
        anchor_cpu = None

        current_stream = torch.cuda.current_stream()
        self.offload_stream.wait_stream(current_stream)

        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        ready_event = torch.cuda.Event()

        with torch.cuda.stream(self.offload_stream):
            start_event.record(self.offload_stream)
            with nvtx_range(f"HS_STORE_ENCODE_ASYNC_L{int(layer_idx)}"):
                encoded_gpu = self._codec_encode(
                    chunk_gpu,
                    layer_idx,
                    global_block_id,
                    ref_chunk=ref_chunk,
                    ref_layer_idx=ref_layer_idx,
                )
            end_event.record(self.offload_stream)

            payload_gpu = encoded_gpu.payload
            anchor_gpu = encoded_gpu.anchor
            payload_cpu = torch.empty_like(payload_gpu, device="cpu", pin_memory=True)
            anchor_cpu = torch.empty_like(anchor_gpu, device="cpu", pin_memory=True) if anchor_gpu is not None else None

            d2h_events = self._timing_pair()
            self._record_start(d2h_events, self.offload_stream)
            with nvtx_range(f"HS_STORE_D2H_L{int(layer_idx)}"):
                payload_cpu.copy_(payload_gpu, non_blocking=True)
                if anchor_cpu is not None:
                    anchor_cpu.copy_(anchor_gpu, non_blocking=True)
            self._record_end(d2h_events, self.offload_stream, self._d2h_event_pairs)
            ready_event.record(self.offload_stream)

            chunk_gpu.record_stream(self.offload_stream)
            if ref_chunk is not None:
                ref_chunk.record_stream(self.offload_stream)
            payload_gpu.record_stream(self.offload_stream)
            if anchor_gpu is not None:
                anchor_gpu.record_stream(self.offload_stream)

        self._encode_event_pairs.append((start_event, end_event))
        self._encoded_input_bytes += int(chunk_gpu.numel() * chunk_gpu.element_size())
        self._encoded_output_bytes += int(encoded_gpu.actual_bytes)
        self._encoded_block_count += 1
        self._d2h_copy_bytes += int(payload_cpu.numel() * payload_cpu.element_size())
        if anchor_cpu is not None:
            self._d2h_copy_bytes += int(anchor_cpu.numel() * anchor_cpu.element_size())

        return EncodedChunk(
            payload=payload_cpu,
            actual_bytes=encoded_gpu.actual_bytes,
            anchor=anchor_cpu,
            ready_event=ready_event,
            batch_idx=int(batch_idx),
            global_block_id=int(global_block_id),
            codec_metadata=getattr(encoded_gpu, "codec_metadata", None),
        )

    def _encode_and_store_chunk(
        self,
        chunk_gpu: torch.Tensor,
        layer_idx: int,
        batch_idx: int,
        global_block_id: int,
        async_compression: bool = False,
        token_len: Optional[int] = None,
        ref_chunk: Optional[torch.Tensor] = None,
        ref_layer_idx: Optional[int] = None,
    ) -> EncodedChunk:
        if self.storage_device == "cuda":
            if async_compression:
                self._async_compression_count += 1
                return self._async_encode_and_store_on_gpu(
                    chunk_gpu=chunk_gpu,
                    layer_idx=layer_idx,
                    batch_idx=batch_idx,
                    global_block_id=global_block_id,
                    token_len=token_len,
                    ref_chunk=ref_chunk,
                    ref_layer_idx=ref_layer_idx,
                )

            self._sync_compression_count += 1
            encoded_gpu = self._encode_with_profiling(
                chunk_gpu,
                layer_idx,
                global_block_id,
                ref_chunk=ref_chunk,
                ref_layer_idx=ref_layer_idx,
            )
            return self._clone_encoded_to_gpu_store(
                encoded_gpu,
                layer_idx,
                batch_idx,
                global_block_id,
                token_len=token_len,
            )
        if async_compression:
            self._async_offload_count += 1
            self._async_compression_count += 1
            return self._async_encode_and_copy_to_cpu(
                chunk_gpu=chunk_gpu,
                layer_idx=layer_idx,
                batch_idx=batch_idx,
                global_block_id=global_block_id,
                ref_chunk=ref_chunk,
                ref_layer_idx=ref_layer_idx,
            )

        self._sync_compression_count += 1
        encoded_gpu = self._encode_with_profiling(
            chunk_gpu,
            layer_idx,
            global_block_id,
            ref_chunk=ref_chunk,
            ref_layer_idx=ref_layer_idx,
        )
        if self.async_offload_enabled:
            self._async_offload_count += 1
            return self._async_copy_encoded_to_cpu(encoded_gpu, layer_idx, batch_idx, global_block_id)

        self._sync_offload_count += 1
        return self._sync_copy_encoded_to_cpu(encoded_gpu, layer_idx, batch_idx, global_block_id)
    

    def _assert_no_pending_nlerp_groups(self, context: str, layer_idx: Optional[int] = None) -> None:
        if not self.multi_layer_nlerp_enabled or not self._nlerp_pending_groups:
            return
        pending = sorted(
            (int(batch_idx), int(local_block_id), int(group_start), sorted(int(layer) for layer in entries.keys()))
            for (batch_idx, local_block_id, group_start), entries in self._nlerp_pending_groups.items()
            if layer_idx is None or int(layer_idx) in entries
        )
        if not pending:
            return
        raise RuntimeError(
            f"[MultiLayerNLERP] Pending layer groups remain during {context}: {pending}. "
            "This indicates layer/block flush ordering did not complete the requested NLERP layer group."
        )

    def _encode_nlerp_group_with_profiling(
        self,
        chunks_by_layer: Dict[int, torch.Tensor],
        global_block_id: Optional[int] = None,
    ) -> Dict[int, Any]:
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        stream = torch.cuda.current_stream()
        start_event.record(stream)
        encoded_by_layer = self.codec.encode_layer_group(chunks_by_layer, global_block_id=global_block_id)
        end_event.record(stream)
        self._encode_event_pairs.append((start_event, end_event))
        self._encoded_input_bytes += sum(int(chunk.numel() * chunk.element_size()) for chunk in chunks_by_layer.values())
        self._encoded_output_bytes += sum(int(encoded.actual_bytes) for encoded in encoded_by_layer.values())
        self._encoded_block_count += len(encoded_by_layer)
        self._sync_compression_count += len(encoded_by_layer)
        return encoded_by_layer

    def _nlerp_store_order(self, encoded_by_layer: Dict[int, Any]) -> List[int]:
        first_layer = int(next(iter(encoded_by_layer.keys())))
        leader_layer = int(self.codec.group_leader_layer(first_layer))
        return [leader_layer] + [layer for layer in sorted(int(layer) for layer in encoded_by_layer.keys()) if layer != leader_layer]

    def _async_copy_nlerp_group_to_cpu(
        self,
        encoded_by_layer: Dict[int, Any],
        entries_by_layer: Dict[int, Dict[str, Any]],
        ordered_layers: List[int],
    ) -> Dict[int, EncodedChunk]:
        payload_gpus = {
            int(layer): encoded_by_layer[int(layer)].payload.contiguous().clone()
            for layer in ordered_layers
        }
        payload_cpus = {
            int(layer): torch.empty_like(payload_gpus[int(layer)], device="cpu", pin_memory=True)
            for layer in ordered_layers
        }

        current_stream = torch.cuda.current_stream()
        self.offload_stream.wait_stream(current_stream)

        ready_event = torch.cuda.Event()
        with torch.cuda.stream(self.offload_stream):
            d2h_events = self._timing_pair()
            self._record_start(d2h_events, self.offload_stream)
            with nvtx_range("HS_STORE_D2H_MULTI_LAYER_NLERP"):
                for layer in ordered_layers:
                    payload_cpus[int(layer)].copy_(payload_gpus[int(layer)], non_blocking=True)
            self._record_end(d2h_events, self.offload_stream, self._d2h_event_pairs)
            ready_event.record(self.offload_stream)

            for layer in ordered_layers:
                payload_gpus[int(layer)].record_stream(self.offload_stream)
                source_chunk = entries_by_layer[int(layer)].get("chunk")
                if torch.is_tensor(source_chunk) and source_chunk.is_cuda:
                    source_chunk.record_stream(self.offload_stream)

        self._d2h_copy_bytes += sum(int(payload.numel() * payload.element_size()) for payload in payload_cpus.values())
        leader_layer = int(ordered_layers[0])
        leader_payload = payload_cpus[leader_layer]
        stored_by_layer: Dict[int, EncodedChunk] = {}
        for layer in ordered_layers:
            layer = int(layer)
            entry = entries_by_layer[layer]
            stored_by_layer[layer] = EncodedChunk(
                payload=payload_cpus[layer],
                actual_bytes=int(encoded_by_layer[layer].actual_bytes),
                anchor=None if layer == leader_layer else leader_payload,
                ready_event=ready_event,
                batch_idx=int(entry["batch_idx"]),
                global_block_id=int(entry["global_block_id"]),
                codec_metadata=getattr(encoded_by_layer[layer], "codec_metadata", None),
            )
        return stored_by_layer

    def _sync_copy_nlerp_group_to_cpu(
        self,
        encoded_by_layer: Dict[int, Any],
        entries_by_layer: Dict[int, Dict[str, Any]],
        ordered_layers: List[int],
    ) -> Dict[int, EncodedChunk]:
        payload_gpus = {
            int(layer): encoded_by_layer[int(layer)].payload.contiguous().clone()
            for layer in ordered_layers
        }
        payload_cpus = {
            int(layer): torch.empty_like(payload_gpus[int(layer)], device="cpu", pin_memory=True)
            for layer in ordered_layers
        }

        current_stream = torch.cuda.current_stream()
        d2h_events = self._timing_pair()
        self._record_start(d2h_events, current_stream)
        with nvtx_range("HS_STORE_D2H_SYNC_MULTI_LAYER_NLERP"):
            for layer in ordered_layers:
                payload_cpus[int(layer)].copy_(payload_gpus[int(layer)], non_blocking=False)
        self._record_end(d2h_events, current_stream, self._d2h_event_pairs)

        self._d2h_copy_bytes += sum(int(payload.numel() * payload.element_size()) for payload in payload_cpus.values())
        leader_layer = int(ordered_layers[0])
        leader_payload = payload_cpus[leader_layer]
        stored_by_layer: Dict[int, EncodedChunk] = {}
        for layer in ordered_layers:
            layer = int(layer)
            entry = entries_by_layer[layer]
            stored_by_layer[layer] = EncodedChunk(
                payload=payload_cpus[layer],
                actual_bytes=int(encoded_by_layer[layer].actual_bytes),
                anchor=None if layer == leader_layer else leader_payload,
                ready_event=None,
                batch_idx=int(entry["batch_idx"]),
                global_block_id=int(entry["global_block_id"]),
                codec_metadata=getattr(encoded_by_layer[layer], "codec_metadata", None),
            )
        return stored_by_layer

    def _store_nlerp_group_encoded_chunks(
        self,
        encoded_by_layer: Dict[int, Any],
        entries_by_layer: Dict[int, Dict[str, Any]],
    ) -> Dict[int, EncodedChunk]:
        ordered_layers = self._nlerp_store_order(encoded_by_layer)
        leader_layer = int(ordered_layers[0])

        if self.storage_device == "cuda":
            stored_by_layer: Dict[int, EncodedChunk] = {}
            leader_entry = entries_by_layer[leader_layer]
            leader_chunk = self._clone_encoded_to_gpu_store(
                encoded_by_layer[leader_layer],
                leader_layer,
                int(leader_entry["batch_idx"]),
                int(leader_entry["global_block_id"]),
                token_len=int(leader_entry["token_len"]),
            )
            stored_by_layer[leader_layer] = leader_chunk
            for layer in ordered_layers[1:]:
                entry = entries_by_layer[int(layer)]
                follower_chunk = self._clone_encoded_to_gpu_store(
                    encoded_by_layer[int(layer)],
                    int(layer),
                    int(entry["batch_idx"]),
                    int(entry["global_block_id"]),
                    token_len=int(entry["token_len"]),
                )
                follower_chunk.anchor = leader_chunk.payload
                stored_by_layer[int(layer)] = follower_chunk
            return stored_by_layer

        if self.async_offload_enabled:
            self._async_offload_count += len(encoded_by_layer)
            return self._async_copy_nlerp_group_to_cpu(encoded_by_layer, entries_by_layer, ordered_layers)

        self._sync_offload_count += len(encoded_by_layer)
        return self._sync_copy_nlerp_group_to_cpu(encoded_by_layer, entries_by_layer, ordered_layers)

    def _refresh_nlerp_follower_anchors(self) -> None:
        if not self.multi_layer_nlerp_enabled:
            return
        for layer_idx, grouped_chunks in self.logical_chunks_by_batch.items():
            for batch_idx, batch_chunks in enumerate(grouped_chunks):
                for chunk in batch_chunks:
                    metadata = getattr(chunk, "codec_metadata", None) or {}
                    if metadata.get("codec_name") != MULTI_LAYER_NLERP_CODEC_NAME or int(metadata.get("kind", -1)) != 2:
                        continue
                    local_block_id = self._local_block_id_from_global(int(chunk.global_block_id))
                    leader_layer = int(metadata["leader_layer_idx"])
                    leader_chunk = self._logical_chunk_for(leader_layer, int(batch_idx), local_block_id)
                    if leader_chunk is None or getattr(leader_chunk, "payload", None) is None:
                        raise RuntimeError(
                            "[MultiLayerNLERP] Could not refresh follower anchor: "
                            f"layer={layer_idx}, leader_layer={leader_layer}, batch={batch_idx}, block={local_block_id}."
                        )
                    chunk.anchor = leader_chunk.payload

    def _nlerp_buffer_or_flush_group_chunk(
        self,
        *,
        layer_idx: int,
        batch_idx: int,
        local_block_id: int,
        global_block_id: int,
        chunk_gpu: torch.Tensor,
        token_len: int,
    ) -> None:
        layer_idx = int(layer_idx)
        if self.codec.is_exact_layer(layer_idx):
            raise RuntimeError("[MultiLayerNLERP] Exact prefix layers must not use the NLERP group buffer.")

        group_layers = tuple(int(layer) for layer in self.codec.group_layers(layer_idx))
        group_start = int(group_layers[0])
        key = (int(batch_idx), int(local_block_id), group_start)
        pending = self._nlerp_pending_groups.setdefault(key, {})
        if layer_idx in pending:
            raise RuntimeError(
                "[MultiLayerNLERP] Duplicate pending group chunk: "
                f"layer={layer_idx}, batch={batch_idx}, block={local_block_id}."
            )

        pending[layer_idx] = {
            "chunk": chunk_gpu.detach().clone(),
            "global_block_id": int(global_block_id),
            "batch_idx": int(batch_idx),
            "token_len": int(token_len),
        }

        if any(layer not in pending for layer in group_layers):
            return

        entries_by_layer = {layer: pending[layer] for layer in group_layers}
        token_lens = {int(entry["token_len"]) for entry in entries_by_layer.values()}
        if len(token_lens) != 1:
            raise RuntimeError(
                f"[MultiLayerNLERP] Group token lengths differ for key={key}: {sorted(token_lens)}."
            )
        group_token_len = int(next(iter(token_lens)))
        chunks_by_layer = {
            layer: entries_by_layer[layer]["chunk"][:group_token_len].contiguous()
            for layer in group_layers
        }
        encoded_by_layer = self._encode_nlerp_group_with_profiling(
            chunks_by_layer,
            global_block_id=int(entries_by_layer[group_layers[0]]["global_block_id"]),
        )
        stored_by_layer = self._store_nlerp_group_encoded_chunks(encoded_by_layer, entries_by_layer)

        for group_layer in group_layers:
            entry = entries_by_layer[group_layer]
            self._append_logical_chunk(group_layer, int(entry["batch_idx"]), stored_by_layer[group_layer])
            self.encoded_block_counts[group_layer][int(entry["batch_idx"])] += 1

        self._nlerp_pending_groups.pop(key, None)


    def _assert_no_pending_ash_groups(self, context: str, layer_idx: Optional[int] = None) -> None:
        del context, layer_idx
        return

    def _refresh_ash_follower_anchors(self) -> None:
        return

    def _ash_static_capacity_len(self, seq_len: int) -> int:
        configured = int(self.max_gen_len or 0)
        return max(int(seq_len), configured, int(seq_len) + int(self.block_size))

    def _sync_ash_static_storage_counters(self) -> None:
        if not self.adaptive_shared_hidden_enabled:
            return
        if self.ash_static_layout is not None:
            self._ash_static_storage_bytes = int(self.ash_static_layout.storage_bytes())
        if hasattr(self.codec, "record_ash_static_storage"):
            self.codec.record_ash_static_storage(
                storage_bytes=int(self._ash_static_storage_bytes),
                input_hidden_bytes=int(self._ash_static_input_hidden_bytes),
            )
        self._encoded_input_bytes = int(self._ash_static_input_hidden_bytes)
        self._encoded_output_bytes = int(self._ash_static_storage_bytes)
        self._hidden_store_payload_arena_live_bytes = int(self._ash_static_storage_bytes)
        self._hidden_store_payload_arena_capacity_bytes = int(self._ash_static_storage_bytes)

    def _record_ash_static_input(self, tensor: torch.Tensor) -> None:
        self._ash_static_input_hidden_bytes += int(tensor.numel() * tensor.element_size())
        self._sync_ash_static_storage_counters()

    def _record_ash_static_metrics(self, metrics: Dict[str, float]) -> None:
        if hasattr(self.codec, "record_ash_static_block_metrics"):
            self.codec.record_ash_static_block_metrics(metrics)
        blocks = int(metrics.get("ash_static_blocks_encoded", 0.0) or 0)
        self._encoded_block_count += blocks
        self._sync_compression_count += blocks
        self._sync_ash_static_storage_counters()

    def _ash_static_compare_enabled(self) -> bool:
        return self._env_flag_enabled("HS_ASH_STATIC_COMPARE", "0")

    def _ash_static_strict_enabled(self) -> bool:
        return self._env_flag_enabled("HS_ASH_STATIC_STRICT", "0")

    def _ash_static_compare_layout(self, *, hidden_reference: Optional[torch.Tensor] = None) -> None:
        if not self._ash_static_compare_enabled() or self.ash_static_layout is None:
            return
        from .ash_static import ash_static_decode_all_layers, _relative_layout_error

        cuda_decoded = ash_static_decode_all_layers(self.ash_static_layout, use_cuda=True, output_dtype=torch.float16)
        python_decoded = ash_static_decode_all_layers(self.ash_static_layout, use_cuda=False, output_dtype=torch.float16)
        err = _relative_layout_error(cuda_decoded, python_decoded)
        atol = float(os.environ.get("HS_ASH_STATIC_COMPARE_ATOL", "0.0"))
        rel_tol = float(os.environ.get("HS_ASH_STATIC_COMPARE_REL_L2_TOL", "0.0"))
        failed = (atol > 0.0 and err["max_abs"] > atol) or (rel_tol > 0.0 and err["rel_l2"] > rel_tol)
        if hasattr(self.codec, "record_ash_static_compare"):
            self.codec.record_ash_static_compare(max_abs=err["max_abs"], rel_l2=err["rel_l2"], failed=failed)
        if failed and self._ash_static_strict_enabled():
            raise RuntimeError(
                "[ASHStaticLayout] CUDA decode and Python reference differ: "
                f"max_abs={err['max_abs']:.6g}, rel_l2={err['rel_l2']:.6g}."
            )
        if hidden_reference is not None:
            ref = hidden_reference[:, :, : int(self.ash_static_layout.seq_len)].to(dtype=torch.float16)
            raw_err = _relative_layout_error(cuda_decoded, ref)
            raw_failed = (atol > 0.0 and raw_err["max_abs"] > atol) or (rel_tol > 0.0 and raw_err["rel_l2"] > rel_tol)
            if hasattr(self.codec, "record_ash_static_compare"):
                self.codec.record_ash_static_compare(
                    max_abs=raw_err["max_abs"],
                    rel_l2=raw_err["rel_l2"],
                    failed=raw_failed,
                )
            if raw_failed and self._ash_static_strict_enabled():
                raise RuntimeError(
                    "[ASHStaticLayout] Static decode and raw hidden reference differ: "
                    f"max_abs={raw_err['max_abs']:.6g}, rel_l2={raw_err['rel_l2']:.6g}."
                )

    def initialize_ash_static_storage(self, hidden_states: torch.Tensor) -> None:
        hidden_states = hidden_states.contiguous().to(dtype=torch.float16)
        batch_size, num_layers, seq_len, hidden_dim = (int(v) for v in hidden_states.shape)
        from .ash_static import (
            encode_hidden_into_ash_static_layout,
            initialize_ash_static_storage,
            select_split_group_indices_by_error,
        )

        split_indices = select_split_group_indices_by_error(
            hidden_states,
            prefix_layers=int(self.codec.prefix_layers),
            base_group_size=int(self.codec.base_group_size),
            split_group_size=int(self.codec.split_group_size),
            split_topk=int(self.codec.split_topk),
            eps=float(getattr(self.codec, "eps", 1e-6)),
        )
        self._ash_selected_split_group_indices = tuple(int(x) for x in split_indices)
        self.ash_static_layout = initialize_ash_static_storage(
            batch_size=batch_size,
            num_layers=num_layers,
            seq_len=seq_len,
            hidden_dim=hidden_dim,
            prefix_layers=int(self.codec.prefix_layers),
            base_group_size=int(self.codec.base_group_size),
            split_group_size=int(self.codec.split_group_size),
            split_group_indices=self._ash_selected_split_group_indices,
            block_tokens=int(self.block_size),
            quant_group_size=int(self.codec.quant_group_size),
            prefix_fp16=bool(self.codec.prefix_fp16),
            direction_fp16=bool(self.codec.direction_fp16),
            max_seq_len=self._ash_static_capacity_len(seq_len),
            device=hidden_states.device,
        )
        metrics = encode_hidden_into_ash_static_layout(
            self.ash_static_layout,
            hidden_states,
            seq_len=seq_len,
            eps=float(getattr(self.codec, "eps", 1e-6)),
        )
        self._record_ash_static_metrics(metrics)
        num_blocks = (seq_len + int(self.block_size) - 1) // int(self.block_size) if seq_len > 0 else 0
        self._logical_block_count += int(batch_size) * int(num_layers) * int(num_blocks)
        for layer in range(int(num_layers)):
            self._physical_layers_with_storage.add(int(layer))
            self._logical_block_count_by_layer[layer] = self._logical_block_count_by_layer.get(layer, 0) + int(batch_size) * int(num_blocks)
            self._physical_block_count_by_layer[layer] = self._physical_block_count_by_layer.get(layer, 0) + int(batch_size) * int(num_blocks)
        self._ash_static_compare_layout(hidden_reference=hidden_states)

    def append_ash_static_block(self, hidden_block: torch.Tensor, *, block_idx: int, valid_tokens: int) -> Dict[str, float]:
        if self.ash_static_layout is None:
            raise RuntimeError("[ASHStaticLayout] ASH static layout has not been initialized.")
        from .ash_static import append_ash_static_block

        metrics = append_ash_static_block(
            self.ash_static_layout,
            hidden_block,
            block_idx=int(block_idx),
            valid_tokens=int(valid_tokens),
            eps=float(getattr(self.codec, "eps", 1e-6)),
        )
        self._record_ash_static_metrics(metrics)
        return metrics

    def update_ash_static_block(self, hidden_block: torch.Tensor, *, block_idx: int, valid_tokens: int) -> Dict[str, float]:
        if self.ash_static_layout is None:
            raise RuntimeError("[ASHStaticLayout] ASH static layout has not been initialized.")
        from .ash_static import update_ash_static_block

        metrics = update_ash_static_block(
            self.ash_static_layout,
            hidden_block,
            block_idx=int(block_idx),
            valid_tokens=int(valid_tokens),
            eps=float(getattr(self.codec, "eps", 1e-6)),
        )
        self._record_ash_static_metrics(metrics)
        return metrics

    def _append_prefill_ash_static(self, layer_idx: int, h_gpu: torch.Tensor) -> None:
        layer_idx = int(layer_idx)
        batch_size, seq_len, _ = h_gpu.shape
        self._record_ash_static_input(h_gpu)
        num_full_blocks = int(seq_len) // int(self.block_size)
        remainder = int(seq_len) % int(self.block_size)
        self.encoded_block_counts[layer_idx].fill_(num_full_blocks)
        if remainder > 0:
            self.active_blocks_gpu[layer_idx][:, :remainder].copy_(
                h_gpu[:, num_full_blocks * int(self.block_size):],
                non_blocking=True,
            )
            self.active_block_lens[layer_idx].fill_(remainder)
        else:
            self.active_block_lens[layer_idx].zero_()
        if layer_idx == 0:
            self._seq_lens = torch.full((batch_size,), int(seq_len), dtype=torch.long)
            self._seq_len = int(seq_len)
        self._ash_prefill_hidden_by_layer[layer_idx] = h_gpu.detach().clone()
        self._prefill_prev_layer_hidden = h_gpu.detach().clone()
        self._prefill_prev_layer_idx = int(layer_idx)
        if len(self._ash_prefill_hidden_by_layer) != int(self.num_layers):
            return
        hidden = torch.stack([self._ash_prefill_hidden_by_layer[layer] for layer in range(int(self.num_layers))], dim=1)
        self.initialize_ash_static_storage(hidden)
        self._ash_prefill_hidden_by_layer.clear()

    def _ash_static_active_valid_tokens(self) -> int:
        if not self.active_block_lens:
            return 0
        ref = self.active_block_lens.get(0)
        if ref is None or ref.numel() == 0:
            return 0
        valid = int(ref.max().item())
        for layer in range(int(self.num_layers)):
            lens = self.active_block_lens.get(layer)
            if lens is None:
                raise RuntimeError(f"[ASHStaticLayout] Missing active lens for layer {layer}.")
            if torch.any(lens != valid):
                raise RuntimeError(
                    "[ASHStaticLayout] ASH static decode token update requires synchronized active lengths across layers. "
                    f"layer={layer}, lens={lens.tolist()}, expected={valid}."
                )
        return int(valid)

    def _ash_static_current_block_idx(self) -> int:
        counts = self.encoded_block_counts.get(0)
        if counts is None or counts.numel() == 0:
            return 0
        block_idx = int(counts.max().item())
        for layer in range(int(self.num_layers)):
            layer_counts = self.encoded_block_counts.get(layer)
            if layer_counts is None:
                raise RuntimeError(f"[ASHStaticLayout] Missing encoded block counts for layer {layer}.")
            if torch.any(layer_counts != block_idx):
                raise RuntimeError(
                    "[ASHStaticLayout] ASH static decode token update requires synchronized block indices across layers. "
                    f"layer={layer}, counts={layer_counts.tolist()}, expected={block_idx}."
                )
        return int(block_idx)

    def _update_ash_static_active_block(self) -> None:
        if self.ash_static_layout is None:
            raise RuntimeError("[ASHStaticLayout] Cannot update ASH static block before prefill layout initialization.")
        valid = self._ash_static_active_valid_tokens()
        if valid <= 0:
            return
        block_idx = self._ash_static_current_block_idx()
        if block_idx >= int(self.ash_static_layout.num_blocks):
            raise RuntimeError(
                "[ASHStaticLayout] Stored sequence length exceeds ASH static capacity. "
                f"block_idx={block_idx}, capacity_blocks={self.ash_static_layout.num_blocks}, max_gen_len={self.max_gen_len}."
            )
        hidden_block = torch.stack(
            [self.active_blocks_gpu[layer][:, :valid] for layer in range(int(self.num_layers))],
            dim=1,
        ).contiguous()
        self.update_ash_static_block(hidden_block, block_idx=block_idx, valid_tokens=valid)
        self.ash_static_layout.seq_len = int(self.seq_len())
        self._ash_static_compare_layout(hidden_reference=None)
        if valid == int(self.block_size):
            for layer in range(int(self.num_layers)):
                self.encoded_block_counts[layer] += 1
                self.active_block_lens[layer].zero_()
            self._hidden_store_decode_flush_chunks_total += int(self.batch_size or 0)

    def _append_decode_token_ash_static(self, layer_idx: int, h_gpu: torch.Tensor) -> None:
        layer_idx = int(layer_idx)
        self._record_ash_static_input(h_gpu)
        for batch_idx in range(int(h_gpu.size(0))):
            offset = int(self.active_block_lens[layer_idx][batch_idx].item())
            if offset >= int(self.block_size):
                raise RuntimeError(
                    f"[ASHStaticLayout] Active ASH block is already full before appending layer={layer_idx}, batch={batch_idx}."
                )
            self.active_blocks_gpu[layer_idx][batch_idx, offset].copy_(h_gpu[batch_idx, 0], non_blocking=True)
            self.active_block_lens[layer_idx][batch_idx] += 1
        if layer_idx == 0:
            if self._seq_lens is None:
                self._seq_lens = torch.ones(int(h_gpu.size(0)), dtype=torch.long)
            else:
                self._seq_lens += 1
            self._seq_len = int(self._seq_lens.max().item())
        if layer_idx == int(self.num_layers) - 1:
            self._update_ash_static_active_block()

    def decode_ash_static_layer(self, layer_idx: int, *, use_cuda: bool = True, output_dtype: torch.dtype = torch.float16) -> torch.Tensor:
        if self.ash_static_layout is None:
            raise RuntimeError("[ASHStaticLayout] ASH static layout has not been initialized.")
        from .ash_static import ash_static_decode_layer

        if hasattr(self.codec, "record_ash_static_decode_layer"):
            self.codec.record_ash_static_decode_layer()
        return ash_static_decode_layer(self.ash_static_layout, int(layer_idx), use_cuda=use_cuda, output_dtype=output_dtype)

    def decode_ash_static_all_layers(self, *, use_cuda: bool = True, output_dtype: torch.dtype = torch.float16) -> torch.Tensor:
        if self.ash_static_layout is None:
            raise RuntimeError("[ASHStaticLayout] ASH static layout has not been initialized.")
        from .ash_static import ash_static_decode_all_layers

        if hasattr(self.codec, "record_ash_static_decode_all_layers"):
            self.codec.record_ash_static_decode_all_layers()
        return ash_static_decode_all_layers(self.ash_static_layout, use_cuda=use_cuda, output_dtype=output_dtype)

    def _ash_reorder_static_layout(self, beam_idx_cpu: torch.LongTensor) -> None:
        if self.ash_static_layout is None:
            return
        layout = self.ash_static_layout
        index = beam_idx_cpu.to(device=layout.device, dtype=torch.long)
        for name in layout.payload_tensors(include_metadata=False):
            tensor = getattr(layout, name)
            if tensor.numel() == 0:
                continue
            setattr(layout, name, tensor.index_select(0, index).contiguous())
        layout.batch_size = int(beam_idx_cpu.numel())
        self._sync_ash_static_storage_counters()

    def build_ash_static_layout_from_decoded_reference_for_debug_only(
        self,
        *,
        split_group_indices: Optional[Tuple[int, ...]] = None,
        split_topk: Optional[int] = None,
        debug: bool = False,
    ):
        del split_group_indices, split_topk, debug
        if self.ash_static_layout is None:
            raise RuntimeError("[ASHStaticLayout] No static ASH layout exists yet; legacy decoded-reference migration is not a production API.")
        return self.ash_static_layout


    def _sync_qbi_storage_counters(self) -> None:
        if not self.qbi_enabled:
            return
        tail_bytes = int(self.gpu_active_tail_live_bytes())
        allocated_storage_bytes = 0
        if self.qbi_cache is not None:
            storage = self.qbi_cache.storage_breakdown(tail_bytes=tail_bytes)
            self._qbi_storage_bytes = int(storage.get("anchor", 0))
            allocated_storage_bytes = int(storage.get("allocated", 0))
            total_storage_bytes = int(storage.get("total", self._qbi_storage_bytes + tail_bytes))
        else:
            total_storage_bytes = int(self._qbi_storage_bytes) + int(tail_bytes)
        if hasattr(self.codec, "record_qbi_storage"):
            self.codec.record_qbi_storage(
                storage_bytes=int(self._qbi_storage_bytes),
                tail_storage_bytes=int(tail_bytes),
                allocated_storage_bytes=int(allocated_storage_bytes),
                input_hidden_bytes=int(self._qbi_input_hidden_bytes),
            )
        self._encoded_input_bytes = int(self._qbi_input_hidden_bytes)
        self._encoded_output_bytes = int(total_storage_bytes)
        self._hidden_store_payload_arena_live_bytes = int(total_storage_bytes)
        self._hidden_store_payload_arena_capacity_bytes = int(allocated_storage_bytes + tail_bytes)

    def _record_qbi_input(self, tensor: torch.Tensor) -> None:
        self._qbi_input_hidden_bytes += int(tensor.numel() * tensor.element_size())
        self._sync_qbi_storage_counters()

    def _record_qbi_metrics(self, metrics: Dict[str, float]) -> None:
        if hasattr(self.codec, "record_qbi_block_metrics"):
            self.codec.record_qbi_block_metrics(metrics)
        blocks = int(metrics.get("qbi_blocks_encoded", 0.0) or 0)
        self._encoded_block_count += blocks
        self._sync_compression_count += blocks
        self._sync_qbi_storage_counters()

    def _qbi_compare_enabled(self) -> bool:
        return self._env_flag_enabled("HS_QBI_COMPARE", "0")

    def _record_qbi_compare(
        self,
        hidden_block: torch.Tensor,
        *,
        block_idx: int,
        token_start: int,
        token_end: int,
    ) -> None:
        if not self._qbi_compare_enabled():
            return
        from .qbi import qbi_compare_block

        metrics = qbi_compare_block(
            self.qbi_cache,
            hidden_block,
            block_idx=int(block_idx),
            token_start=int(token_start),
            token_end=int(token_end),
        )
        if hasattr(self.codec, "record_qbi_compare"):
            self.codec.record_qbi_compare(metrics)


    def initialize_qbi_storage(self, hidden_states: torch.Tensor) -> None:
        from .qbi import (
            encode_hidden_into_qbi_cache,
            initialize_qbi_cache,
            qbi_anchor_layer_ids,
            select_qbi_threshold_exact_layers,
        )

        hidden_states = hidden_states.contiguous().to(dtype=torch.float16)
        batch_size, num_layers, seq_len, hidden_dim = (int(v) for v in hidden_states.shape)
        full_len = (seq_len // int(self.block_size)) * int(self.block_size)
        encoded_seq_len = full_len if self.qbi_adaptive_enabled else seq_len
        # Adaptive selection may inspect the complete prefill, but only complete
        # temporal blocks become part of the production compressed cache.

        anchor_layer_ids = None
        interpolation_mode = "group"
        selected_exact_layer_ids: Tuple[int, ...] = tuple()
        explicit_exact_layer_ids: Tuple[int, ...] = tuple()
        threshold_promoted_layer_ids: Tuple[int, ...] = tuple()
        baseline_rel_l2_by_layer: Dict[int, float] = {}
        if self.qbi_adaptive_enabled:
            explicit_exact_layer_ids = tuple(int(x) for x in self.codec.exact_layers)
            if self.codec.rel_l2_threshold is not None:
                threshold_promoted_layer_ids, baseline_rel_l2_by_layer = (
                    select_qbi_threshold_exact_layers(
                        hidden_states,
                        stride=int(self.codec.stride),
                        block_tokens=int(self.block_size),
                        quant_group_size=int(self.codec.quant_group_size),
                        rel_l2_threshold=float(self.codec.rel_l2_threshold),
                        eps=float(getattr(self.codec, "eps", 1e-6)),
                    )
                )
            selected_exact_layer_ids = tuple(
                sorted(set(explicit_exact_layer_ids).union(threshold_promoted_layer_ids))
            )
            base_anchor_ids = qbi_anchor_layer_ids(
                num_layers,
                min(4, num_layers),
                int(self.codec.stride),
            )
            anchor_layer_ids = tuple(sorted(set(base_anchor_ids).union(selected_exact_layer_ids)))
            interpolation_mode = "nearest"
            if hasattr(self.codec, "record_qbi_adaptive_selection"):
                self.codec.record_qbi_adaptive_selection(
                    anchor_layer_ids=anchor_layer_ids,
                    selected_exact_layer_ids=selected_exact_layer_ids,
                    threshold_promoted_layer_ids=threshold_promoted_layer_ids,
                    baseline_rel_l2_by_layer=baseline_rel_l2_by_layer,
                )

        self.qbi_cache = initialize_qbi_cache(
            batch_size=batch_size,
            num_layers=num_layers,
            seq_len=0 if self.qbi_adaptive_enabled else seq_len,
            hidden_dim=hidden_dim,
            stride=int(self.codec.stride),
            block_tokens=int(self.block_size),
            quant_group_size=int(self.codec.quant_group_size),
            max_seq_len=self._ash_static_capacity_len(seq_len),
            device=hidden_states.device,
            anchor_layer_ids=anchor_layer_ids,
            interpolation_mode=interpolation_mode,
            selected_exact_layer_ids=selected_exact_layer_ids,
            explicit_exact_layer_ids=explicit_exact_layer_ids,
            threshold_promoted_layer_ids=threshold_promoted_layer_ids,
            baseline_rel_l2_by_layer=baseline_rel_l2_by_layer,
        )
        metrics = encode_hidden_into_qbi_cache(
            self.qbi_cache,
            hidden_states[:, :, :encoded_seq_len],
            seq_len=encoded_seq_len,
            eps=float(getattr(self.codec, "eps", 1e-6)),
        )
        self._record_qbi_metrics(metrics)
        num_blocks = (encoded_seq_len + int(self.block_size) - 1) // int(self.block_size) if encoded_seq_len > 0 else 0
        if self._qbi_compare_enabled():
            for block_idx in range(int(num_blocks)):
                start = block_idx * int(self.block_size)
                valid = min(int(self.block_size), int(encoded_seq_len) - start)
                self._record_qbi_compare(
                    hidden_states[:, :, start:start + valid],
                    block_idx=block_idx,
                    token_start=0,
                    token_end=valid,
                )
        self._logical_block_count += int(batch_size) * int(num_layers) * int(num_blocks)
        for layer in range(int(num_layers)):
            self._logical_block_count_by_layer[layer] = (
                self._logical_block_count_by_layer.get(layer, 0) + int(batch_size) * int(num_blocks)
            )
        for layer in set(int(x) for x in self.qbi_cache.anchor_layer_ids):
            self._physical_layers_with_storage.add(layer)
            self._physical_block_count_by_layer[layer] = (
                self._physical_block_count_by_layer.get(layer, 0) + int(batch_size) * int(num_blocks)
            )

    def _append_prefill_qbi(self, layer_idx: int, h_gpu: torch.Tensor) -> None:
        layer_idx = int(layer_idx)
        batch_size, seq_len, _ = h_gpu.shape
        self._record_qbi_input(h_gpu)
        num_full_blocks = int(seq_len) // int(self.block_size)
        remainder = int(seq_len) % int(self.block_size)
        self.encoded_block_counts[layer_idx].fill_(num_full_blocks)
        if remainder > 0:
            self.active_blocks_gpu[layer_idx][:, :remainder].copy_(
                h_gpu[:, num_full_blocks * int(self.block_size):],
                non_blocking=True,
            )
            self.active_block_lens[layer_idx].fill_(remainder)
        else:
            self.active_block_lens[layer_idx].zero_()
        if layer_idx == 0:
            self._seq_lens = torch.full((batch_size,), int(seq_len), dtype=torch.long)
            self._seq_len = int(seq_len)
        self._qbi_prefill_hidden_by_layer[layer_idx] = h_gpu.detach().clone()
        self._prefill_prev_layer_hidden = h_gpu.detach().clone()
        self._prefill_prev_layer_idx = layer_idx
        if len(self._qbi_prefill_hidden_by_layer) != int(self.num_layers):
            return
        hidden = torch.stack(
            [self._qbi_prefill_hidden_by_layer[layer] for layer in range(int(self.num_layers))],
            dim=1,
        )
        self.initialize_qbi_storage(hidden)
        self._qbi_prefill_hidden_by_layer.clear()

    def _qbi_active_valid_tokens(self) -> int:
        ref = self.active_block_lens.get(0)
        if ref is None or ref.numel() == 0:
            return 0
        valid = int(ref.max().item())
        for layer in range(int(self.num_layers)):
            lens = self.active_block_lens.get(layer)
            if lens is None or torch.any(lens != valid):
                raise RuntimeError(
                    f"[QBI] decode update requires synchronized active lengths; layer={layer}."
                )
        return valid

    def _qbi_current_block_idx(self) -> int:
        ref = self.encoded_block_counts.get(0)
        if ref is None or ref.numel() == 0:
            return 0
        block_idx = int(ref.max().item())
        for layer in range(int(self.num_layers)):
            counts = self.encoded_block_counts.get(layer)
            if counts is None or torch.any(counts != block_idx):
                raise RuntimeError(
                    f"[QBI] decode update requires synchronized block indices; layer={layer}."
                )
        return block_idx

    def _update_qbi_active_block(self) -> None:
        from .qbi import update_qbi_block

        if self.qbi_cache is None:
            raise RuntimeError("[QBI] Cannot update the cache before prefill initialization.")
        valid = self._qbi_active_valid_tokens()
        if valid <= 0:
            return
        block_idx = self._qbi_current_block_idx()
        if block_idx >= int(self.qbi_cache.num_blocks):
            raise RuntimeError(
                f"[QBI] block_idx={block_idx} exceeds cache capacity={self.qbi_cache.num_blocks}."
            )
        hidden_block = torch.stack(
            [self.active_blocks_gpu[layer][:, :valid] for layer in range(int(self.num_layers))],
            dim=1,
        ).contiguous()
        metrics = update_qbi_block(
            self.qbi_cache,
            hidden_block,
            block_idx=block_idx,
            valid_tokens=valid,
            eps=float(getattr(self.codec, "eps", 1e-6)),
        )
        self._record_qbi_metrics(metrics)
        self._record_qbi_compare(
            hidden_block,
            block_idx=block_idx,
            token_start=valid - 1,
            token_end=valid,
        )
        self.qbi_cache.seq_len = int(self.seq_len())
        if valid == int(self.block_size):
            for layer in range(int(self.num_layers)):
                self.encoded_block_counts[layer] += 1
                self.active_block_lens[layer].zero_()
            self._hidden_store_decode_flush_chunks_total += int(self.batch_size or 0)

    def _flush_qbi_full_active_block(self) -> None:
        """Encode one synchronized full temporal block for qbi_adaptive."""
        from .qbi import update_qbi_block

        if self.qbi_cache is None:
            raise RuntimeError("[QBIAdaptive] Cannot flush before prefill cache initialization.")
        valid = self._qbi_active_valid_tokens()
        if valid != int(self.block_size):
            raise RuntimeError(
                "[QBIAdaptive] Production flush requires one complete synchronized active block: "
                f"valid={valid}, block_size={self.block_size}."
            )
        block_idx = self._qbi_current_block_idx()
        if block_idx >= int(self.qbi_cache.num_blocks):
            raise RuntimeError(
                f"[QBIAdaptive] block_idx={block_idx} exceeds cache capacity={self.qbi_cache.num_blocks}."
            )
        expected_encoded_len = block_idx * int(self.block_size)
        if int(self.qbi_cache.seq_len) != expected_encoded_len:
            raise RuntimeError(
                "[QBIAdaptive] Encoded-prefix length drift before full-block flush: "
                f"cache_seq_len={self.qbi_cache.seq_len}, expected={expected_encoded_len}."
            )

        hidden_block = torch.stack(
            [self.active_blocks_gpu[layer][:, :valid] for layer in range(int(self.num_layers))],
            dim=1,
        ).contiguous()
        metrics = update_qbi_block(
            self.qbi_cache,
            hidden_block,
            block_idx=block_idx,
            valid_tokens=valid,
            eps=float(getattr(self.codec, "eps", 1e-6)),
        )
        self._record_qbi_metrics(metrics)
        self._record_qbi_compare(
            hidden_block,
            block_idx=block_idx,
            token_start=0,
            token_end=valid,
        )

        batch_size = int(self.batch_size or 0)
        self.qbi_cache.seq_len = expected_encoded_len + int(self.block_size)
        for layer in range(int(self.num_layers)):
            self.encoded_block_counts[layer] += 1
            self.active_block_lens[layer].zero_()
            self._logical_block_count_by_layer[layer] = self._logical_block_count_by_layer.get(layer, 0) + batch_size
        self._logical_block_count += batch_size * int(self.num_layers)
        for layer in set(int(x) for x in self.qbi_cache.anchor_layer_ids):
            self._physical_layers_with_storage.add(layer)
            self._physical_block_count_by_layer[layer] = self._physical_block_count_by_layer.get(layer, 0) + batch_size
        self._hidden_store_decode_flush_chunks_total += batch_size
        self._sync_qbi_storage_counters()

    def _append_decode_token_qbi(self, layer_idx: int, h_gpu: torch.Tensor) -> None:
        layer_idx = int(layer_idx)
        self._record_qbi_input(h_gpu)
        for batch_idx in range(int(h_gpu.size(0))):
            offset = int(self.active_block_lens[layer_idx][batch_idx].item())
            if offset >= int(self.block_size):
                raise RuntimeError(
                    f"[QBI] active block is full before appending layer={layer_idx}, batch={batch_idx}."
                )
            self.active_blocks_gpu[layer_idx][batch_idx, offset].copy_(h_gpu[batch_idx, 0], non_blocking=True)
            self.active_block_lens[layer_idx][batch_idx] += 1
        if layer_idx == 0:
            if self._seq_lens is None:
                self._seq_lens = torch.ones(int(h_gpu.size(0)), dtype=torch.long)
            else:
                self._seq_lens += 1
            self._seq_len = int(self._seq_lens.max().item())
        if layer_idx == int(self.num_layers) - 1:
            if self.qbi_adaptive_enabled:
                valid = self._qbi_active_valid_tokens()
                if valid == int(self.block_size):
                    self._flush_qbi_full_active_block()
                elif valid > int(self.block_size):
                    raise RuntimeError(
                        f"[QBIAdaptive] active block length {valid} exceeds block_size={self.block_size}."
                    )
            else:
                self._update_qbi_active_block()

    def decode_qbi_layer(self, layer_idx: int, *, output_dtype: torch.dtype = torch.float16) -> torch.Tensor:
        if self.qbi_cache is None:
            raise RuntimeError("[QBI] cache has not been initialized.")
        from .qbi import qbi_decode_layer

        if hasattr(self.codec, "record_qbi_decode_layer"):
            self.codec.record_qbi_decode_layer()
        return qbi_decode_layer(self.qbi_cache, int(layer_idx), output_dtype=output_dtype)

    def decode_qbi_all_layers(self, *, output_dtype: torch.dtype = torch.float16) -> torch.Tensor:
        if self.qbi_cache is None:
            raise RuntimeError("[QBI] cache has not been initialized.")
        from .qbi import qbi_decode_all_layers

        if hasattr(self.codec, "record_qbi_decode_all_layers"):
            self.codec.record_qbi_decode_all_layers()
        return qbi_decode_all_layers(self.qbi_cache, output_dtype=output_dtype)

    def _qbi_reorder_cache(self, beam_idx_cpu: torch.LongTensor) -> None:
        if self.qbi_cache is None:
            return
        for anchor in self.qbi_cache.anchor_tensors:
            index = beam_idx_cpu.to(device=anchor.q.device, dtype=torch.long)
            anchor.q = anchor.q.index_select(0, index).contiguous()
            anchor.scale = anchor.scale.index_select(0, index).contiguous()
            anchor.quant_min = anchor.quant_min.index_select(0, index).contiguous()
        self.qbi_cache.batch_size = int(beam_idx_cpu.numel())
        self._sync_qbi_storage_counters()



    def _sync_qbc_storage_counters(self) -> None:
        if not self.qbc_enabled:
            return
        if self.qbc_cache is not None:
            self._qbc_storage_bytes = int(self.qbc_cache.storage_bytes())
        if hasattr(self.codec, "record_qbc_storage"):
            self.codec.record_qbc_storage(
                storage_bytes=int(self._qbc_storage_bytes),
                input_hidden_bytes=int(self._qbc_input_hidden_bytes),
            )
        self._encoded_input_bytes = int(self._qbc_input_hidden_bytes)
        self._encoded_output_bytes = int(self._qbc_storage_bytes)
        self._hidden_store_payload_arena_live_bytes = int(self._qbc_storage_bytes)
        self._hidden_store_payload_arena_capacity_bytes = int(self._qbc_storage_bytes)

    def _record_qbc_input(self, tensor: torch.Tensor) -> None:
        self._qbc_input_hidden_bytes += int(tensor.numel() * tensor.element_size())
        self._sync_qbc_storage_counters()

    def _record_qbc_metrics(self, metrics: Dict[str, float]) -> None:
        if hasattr(self.codec, "record_qbc_block_metrics"):
            self.codec.record_qbc_block_metrics(metrics)
        blocks = int(metrics.get("qbc_blocks_encoded", 0.0) or 0)
        self._encoded_block_count += blocks
        self._sync_compression_count += blocks
        self._sync_qbc_storage_counters()

    def _qbc_compare_enabled(self) -> bool:
        return self._env_flag_enabled("HS_QBC_COMPARE", "0")

    def _record_qbc_compare(
        self,
        hidden_block: torch.Tensor,
        *,
        block_idx: int,
        token_start: int,
        token_end: int,
    ) -> None:
        if not self._qbc_compare_enabled():
            return
        if self.qbc_cache is None:
            raise RuntimeError("[QBC] compare requested before QBC cache initialization.")
        from .qbc import qbc_compare_block

        metrics = qbc_compare_block(
            self.qbc_cache,
            hidden_block,
            block_idx=int(block_idx),
            token_start=int(token_start),
            token_end=int(token_end),
        )
        if hasattr(self.codec, "record_qbc_compare"):
            self.codec.record_qbc_compare(metrics)

    def _qbc_cache_profile_summary(self) -> Dict[str, object]:
        if not self.qbc_enabled or self.qbc_cache is None:
            return {}
        cache = self.qbc_cache
        return {
            "qbc_cache_group_size": float(cache.group_size),
            "qbc_cache_scheme": str(cache.scheme),
            "qbc_cache_split": float(cache.split),
            "qbc_int4_backend": str(getattr(cache, "int4_backend", "deepspeed_group_asym")),
            "qbc_prefix_layers": float(cache.prefix_layers),
            "qbc_exact_prefix_count": float(len(cache.exact_prefix_layer_ids)),
            "qbc_exact_prefix_layer_ids": qbc_layer_ids_csv(cache.exact_prefix_layer_ids),
            "qbc_exact_prefix_layer_ids_1idx": qbc_layer_ids_csv(cache.exact_prefix_layer_ids, one_indexed=True),
            "qbc_anchor_layer_ids": qbc_layer_ids_csv(cache.anchor_layer_ids),
            "qbc_anchor_layer_ids_1idx": qbc_layer_ids_csv(cache.anchor_layer_ids, one_indexed=True),
            "qbc_segment_count": float(len(cache.segments)),
            "qbc_segment_specs": qbc_segment_specs(cache.segments),
            "qbc_anchor_count": float(len(cache.anchors)),
            "qbc_curvature_count": float(len(cache.curvatures)),
        }

    def initialize_qbc_storage(self, hidden_states: torch.Tensor) -> None:
        from .qbc import encode_hidden_into_qbc_cache, initialize_qbc_cache

        hidden_states = hidden_states.contiguous().to(dtype=torch.float16)
        batch_size, num_layers, seq_len, hidden_dim = (int(v) for v in hidden_states.shape)
        full_len = (seq_len // int(self.block_size)) * int(self.block_size)
        storage_bits = 4 if self.codec_name == QBC_INT4_CODEC_NAME else 16
        self.qbc_cache = initialize_qbc_cache(
            batch_size=batch_size,
            num_layers=num_layers,
            seq_len=0,
            hidden_dim=hidden_dim,
            group_size=int(self.codec.group_size),
            scheme=str(self.codec.scheme),
            split=int(self.codec.split),
            prefix_layers=int(getattr(self.codec, "prefix_layers", 0)),
            storage_bits=storage_bits,
            block_tokens=int(self.block_size),
            quant_group_size=int(self.codec.quant_group_size),
            int4_backend=str(getattr(self.codec, "int4_backend", "deepspeed_group_asym")),
            max_seq_len=self._ash_static_capacity_len(seq_len),
            device=hidden_states.device,
        )
        logger.info(
            "[QBC] init cache: "
            f"codec={self.codec_name} group_size={self.qbc_cache.group_size} "
            f"scheme={self.qbc_cache.scheme} split={self.qbc_cache.split} "
            f"int4_backend={getattr(self.qbc_cache, 'int4_backend', 'deepspeed_group_asym')} "
            f"anchors={len(self.qbc_cache.anchor_layer_ids)} curvatures={len(self.qbc_cache.curvatures)} "
            f"anchors_1idx={qbc_layer_ids_csv(self.qbc_cache.anchor_layer_ids, one_indexed=True)}"
        )
        logger.info(
            "[QBC] exact prefix layers: "
            f"count={len(self.qbc_cache.exact_prefix_layer_ids)} "
            f"layers_1idx={qbc_layer_ids_csv(self.qbc_cache.exact_prefix_layer_ids, one_indexed=True)}"
        )
        metrics = encode_hidden_into_qbc_cache(
            self.qbc_cache,
            hidden_states[:, :, :full_len],
            seq_len=full_len,
        )
        self._record_qbc_metrics(metrics)
        num_blocks = full_len // int(self.block_size) if full_len > 0 else 0
        if self._qbc_compare_enabled():
            for block_idx in range(int(num_blocks)):
                start = block_idx * int(self.block_size)
                self._record_qbc_compare(
                    hidden_states[:, :, start:start + int(self.block_size)],
                    block_idx=block_idx,
                    token_start=0,
                    token_end=int(self.block_size),
                )
        self._logical_block_count += int(batch_size) * int(num_layers) * int(num_blocks)
        for layer in range(int(num_layers)):
            self._logical_block_count_by_layer[layer] = (
                self._logical_block_count_by_layer.get(layer, 0) + int(batch_size) * int(num_blocks)
            )
        for layer in set(int(x) for x in self.qbc_cache.anchor_layer_ids):
            self._physical_layers_with_storage.add(layer)
            self._physical_block_count_by_layer[layer] = (
                self._physical_block_count_by_layer.get(layer, 0) + int(batch_size) * int(num_blocks)
            )
        self._sync_qbc_storage_counters()

    def _append_prefill_qbc(self, layer_idx: int, h_gpu: torch.Tensor) -> None:
        layer_idx = int(layer_idx)
        batch_size, seq_len, _ = h_gpu.shape
        self._record_qbc_input(h_gpu)
        num_full_blocks = int(seq_len) // int(self.block_size)
        remainder = int(seq_len) % int(self.block_size)
        self.encoded_block_counts[layer_idx].fill_(num_full_blocks)
        if remainder > 0:
            self.active_blocks_gpu[layer_idx][:, :remainder].copy_(
                h_gpu[:, num_full_blocks * int(self.block_size):],
                non_blocking=True,
            )
            self.active_block_lens[layer_idx].fill_(remainder)
        else:
            self.active_block_lens[layer_idx].zero_()
        if layer_idx == 0:
            self._seq_lens = torch.full((batch_size,), int(seq_len), dtype=torch.long)
            self._seq_len = int(seq_len)
        self._qbc_prefill_hidden_by_layer[layer_idx] = h_gpu.detach().clone()
        self._prefill_prev_layer_hidden = h_gpu.detach().clone()
        self._prefill_prev_layer_idx = layer_idx
        if len(self._qbc_prefill_hidden_by_layer) != int(self.num_layers):
            if layer_idx == int(self.num_layers) - 1:
                missing = sorted(set(range(int(self.num_layers))).difference(self._qbc_prefill_hidden_by_layer.keys()))
                raise RuntimeError(
                    "[QBC] full hidden states are required for every layer before QBC encoding; "
                    f"missing layers={missing}."
                )
            return
        hidden = torch.stack(
            [self._qbc_prefill_hidden_by_layer[layer] for layer in range(int(self.num_layers))],
            dim=1,
        )
        self.initialize_qbc_storage(hidden)
        self._qbc_prefill_hidden_by_layer.clear()

    def _qbc_active_valid_tokens(self) -> int:
        ref = self.active_block_lens.get(0)
        if ref is None or ref.numel() == 0:
            return 0
        valid = int(ref.max().item())
        for layer in range(int(self.num_layers)):
            lens = self.active_block_lens.get(layer)
            if lens is None or torch.any(lens != valid):
                raise RuntimeError(
                    f"[QBC] decode update requires synchronized active lengths across layers; layer={layer}."
                )
        return valid

    def _qbc_current_block_idx(self) -> int:
        ref = self.encoded_block_counts.get(0)
        if ref is None or ref.numel() == 0:
            return 0
        block_idx = int(ref.max().item())
        for layer in range(int(self.num_layers)):
            counts = self.encoded_block_counts.get(layer)
            if counts is None or torch.any(counts != block_idx):
                raise RuntimeError(
                    f"[QBC] decode update requires synchronized block indices across layers; layer={layer}."
                )
        return block_idx

    def _flush_qbc_full_active_block(self) -> None:
        from .qbc import update_qbc_block

        if self.qbc_cache is None:
            raise RuntimeError("[QBC] Cannot flush before prefill cache initialization.")
        valid = self._qbc_active_valid_tokens()
        if valid != int(self.block_size):
            raise RuntimeError(
                "[QBC] Production flush requires one complete synchronized active block: "
                f"valid={valid}, block_size={self.block_size}."
            )
        block_idx = self._qbc_current_block_idx()
        if block_idx >= int(self.qbc_cache.num_blocks):
            raise RuntimeError(f"[QBC] block_idx={block_idx} exceeds cache capacity={self.qbc_cache.num_blocks}.")
        expected_encoded_len = block_idx * int(self.block_size)
        if int(self.qbc_cache.seq_len) != expected_encoded_len:
            raise RuntimeError(
                "[QBC] Encoded-prefix length drift before full-block flush: "
                f"cache_seq_len={self.qbc_cache.seq_len}, expected={expected_encoded_len}."
            )
        hidden_block = torch.stack(
            [self.active_blocks_gpu[layer][:, :valid] for layer in range(int(self.num_layers))],
            dim=1,
        ).contiguous()
        metrics = update_qbc_block(
            self.qbc_cache,
            hidden_block,
            block_idx=block_idx,
            valid_tokens=valid,
        )
        self._record_qbc_metrics(metrics)
        self._record_qbc_compare(
            hidden_block,
            block_idx=block_idx,
            token_start=0,
            token_end=valid,
        )

        batch_size = int(self.batch_size or 0)
        self.qbc_cache.seq_len = expected_encoded_len + int(self.block_size)
        for layer in range(int(self.num_layers)):
            self.encoded_block_counts[layer] += 1
            self.active_block_lens[layer].zero_()
            self._logical_block_count_by_layer[layer] = self._logical_block_count_by_layer.get(layer, 0) + batch_size
        self._logical_block_count += batch_size * int(self.num_layers)
        for layer in set(int(x) for x in self.qbc_cache.anchor_layer_ids):
            self._physical_layers_with_storage.add(layer)
            self._physical_block_count_by_layer[layer] = self._physical_block_count_by_layer.get(layer, 0) + batch_size
        self._hidden_store_decode_flush_chunks_total += batch_size
        self._sync_qbc_storage_counters()

    def _append_decode_token_qbc(self, layer_idx: int, h_gpu: torch.Tensor) -> None:
        layer_idx = int(layer_idx)
        self._record_qbc_input(h_gpu)
        for batch_idx in range(int(h_gpu.size(0))):
            offset = int(self.active_block_lens[layer_idx][batch_idx].item())
            if offset >= int(self.block_size):
                raise RuntimeError(
                    f"[QBC] active block is full before appending layer={layer_idx}, batch={batch_idx}."
                )
            self.active_blocks_gpu[layer_idx][batch_idx, offset].copy_(h_gpu[batch_idx, 0], non_blocking=True)
            self.active_block_lens[layer_idx][batch_idx] += 1
        if layer_idx == 0:
            if self._seq_lens is None:
                self._seq_lens = torch.ones(int(h_gpu.size(0)), dtype=torch.long)
            else:
                self._seq_lens += 1
            self._seq_len = int(self._seq_lens.max().item())
        if layer_idx == int(self.num_layers) - 1:
            valid = self._qbc_active_valid_tokens()
            if valid == int(self.block_size):
                self._flush_qbc_full_active_block()
            elif valid > int(self.block_size):
                raise RuntimeError(f"[QBC] active block length {valid} exceeds block_size={self.block_size}.")

    def decode_qbc_layer(self, layer_idx: int, *, output_dtype: torch.dtype = torch.float16) -> torch.Tensor:
        if self.qbc_cache is None:
            raise RuntimeError("[QBC] cache has not been initialized.")
        from .qbc import qbc_decode_layer

        if hasattr(self.codec, "record_qbc_decode_layer"):
            self.codec.record_qbc_decode_layer()
        return qbc_decode_layer(self.qbc_cache, int(layer_idx), output_dtype=output_dtype)

    def decode_qbc_all_layers(self, *, output_dtype: torch.dtype = torch.float16) -> torch.Tensor:
        if self.qbc_cache is None:
            raise RuntimeError("[QBC] cache has not been initialized.")
        from .qbc import qbc_decode_all_layers

        if hasattr(self.codec, "record_qbc_decode_all_layers"):
            self.codec.record_qbc_decode_all_layers()
        return qbc_decode_all_layers(self.qbc_cache, output_dtype=output_dtype)

    def _qbc_reorder_cache(self, beam_idx_cpu: torch.LongTensor) -> None:
        if self.qbc_cache is None:
            return
        for stored in tuple(self.qbc_cache.anchors.values()) + tuple(self.qbc_cache.curvatures.values()):
            if stored.fp16 is not None:
                index = beam_idx_cpu.to(device=stored.fp16.device, dtype=torch.long)
                stored.fp16 = stored.fp16.index_select(0, index).contiguous()
            elif stored.q4 is not None:
                index = beam_idx_cpu.to(device=stored.q4.q.device, dtype=torch.long)
                stored.q4.q = stored.q4.q.index_select(0, index).contiguous()
                stored.q4.scale = stored.q4.scale.index_select(0, index).contiguous()
                stored.q4.quant_min = stored.q4.quant_min.index_select(0, index).contiguous()
        self.qbc_cache.batch_size = int(beam_idx_cpu.numel())
        self._sync_qbc_storage_counters()


    def _qbclerp_tail_tokens(self) -> int:
        if len(self.active_block_lens) < int(self.num_layers):
            return 0
        ref = self.active_block_lens.get(0)
        if ref is None or ref.numel() == 0:
            return 0
        valid = int(ref.max().item())
        for layer in range(int(self.num_layers)):
            lens = self.active_block_lens.get(layer)
            if lens is None or torch.any(lens != valid):
                raise RuntimeError(
                    f"[QBCLERP] decode update requires synchronized active lengths across layers; layer={layer}."
                )
        return valid

    def _qbclerp_current_block_idx(self) -> int:
        if len(self.encoded_block_counts) < int(self.num_layers):
            return 0
        ref = self.encoded_block_counts.get(0)
        if ref is None or ref.numel() == 0:
            return 0
        block_idx = int(ref.max().item())
        for layer in range(int(self.num_layers)):
            counts = self.encoded_block_counts.get(layer)
            if counts is None or torch.any(counts != block_idx):
                raise RuntimeError(
                    f"[QBCLERP] decode update requires synchronized block indices across layers; layer={layer}."
                )
        return block_idx

    def _sync_qbclerp_storage_counters(self) -> None:
        if not self.qbclerp_enabled:
            return
        tail_bytes = int(self.gpu_active_tail_live_bytes())
        allocated_bytes = 0
        if self.qbclerp_cache is not None:
            try:
                self.qbclerp_cache.tail_tokens = int(self._qbclerp_tail_tokens())
            except RuntimeError:
                self.qbclerp_cache.tail_tokens = int(self.hidden_store_active_tail_tokens_total())
            storage = self.qbclerp_cache.storage_breakdown(tail_bytes=tail_bytes)
            self._qbclerp_storage_bytes = int(storage["total"])
            allocated_bytes = int(storage.get("allocated", 0))
        if hasattr(self.codec, "record_qbclerp_storage"):
            anchor_bytes = 0
            curve_bytes = 0
            if self.qbclerp_cache is not None:
                storage = self.qbclerp_cache.storage_breakdown(tail_bytes=tail_bytes)
                anchor_bytes = int(storage.get("anchor", 0))
                curve_bytes = int(storage.get("curvature", 0))
                allocated_bytes = int(storage.get("allocated", allocated_bytes))
            self.codec.record_qbclerp_storage(
                anchor_storage_bytes=int(anchor_bytes),
                curvature_storage_bytes=int(curve_bytes),
                tail_storage_bytes=int(tail_bytes),
                total_storage_bytes=int(self._qbclerp_storage_bytes),
                input_hidden_bytes=int(self._qbclerp_input_hidden_bytes),
                cache_allocated_bytes=int(allocated_bytes),
            )
        self._encoded_input_bytes = int(self._qbclerp_input_hidden_bytes)
        self._encoded_output_bytes = int(self._qbclerp_storage_bytes)
        self._hidden_store_payload_arena_live_bytes = int(self._qbclerp_storage_bytes)
        self._hidden_store_payload_arena_capacity_bytes = int(allocated_bytes + tail_bytes)

    def _record_qbclerp_input(self, tensor: torch.Tensor) -> None:
        self._qbclerp_input_hidden_bytes += int(tensor.numel() * tensor.element_size())
        self._sync_qbclerp_storage_counters()

    def _record_qbclerp_metrics(self, metrics: Dict[str, float]) -> None:
        if hasattr(self.codec, "record_qbclerp_block_metrics"):
            self.codec.record_qbclerp_block_metrics(metrics)
        stored_tensor_blocks = int(
            metrics.get("qbclerp_stored_tensor_blocks", metrics.get("qbclerp_blocks_encoded", 0.0)) or 0
        )
        if stored_tensor_blocks > 0:
            self._encoded_block_count = stored_tensor_blocks
            self._sync_compression_count = stored_tensor_blocks
        self._sync_qbclerp_storage_counters()

    def _qbclerp_compare_enabled(self) -> bool:
        return self._env_flag_enabled("HS_QBCLERP_COMPARE", "0")

    def _record_qbclerp_compare(
        self,
        hidden_block: torch.Tensor,
        *,
        block_idx: int,
        token_start: int,
        token_end: int,
    ) -> None:
        if not self._qbclerp_compare_enabled():
            return
        if self.qbclerp_cache is None:
            raise RuntimeError("[QBCLERP] compare requested before QBCLERP cache initialization.")
        from .qbclerp import qbclerp_compare_block

        metrics = qbclerp_compare_block(
            self.qbclerp_cache,
            hidden_block,
            block_idx=int(block_idx),
            token_start=int(token_start),
            token_end=int(token_end),
        )
        if hasattr(self.codec, "record_qbclerp_compare"):
            self.codec.record_qbclerp_compare(metrics)

    def _qbclerp_cache_profile_summary(self) -> Dict[str, object]:
        if not self.qbclerp_enabled or self.qbclerp_cache is None:
            return {}
        self._sync_qbclerp_storage_counters()
        summary = self.qbclerp_cache.profile_summary(
            tail_bytes=int(self.gpu_active_tail_live_bytes()),
            input_hidden_bytes=int(self._qbclerp_input_hidden_bytes),
        )
        summary.update(
            {
                "qbclerp_runtime_sample_tokens": float(self._qbclerp_runtime_sample_tokens_config),
                "qbclerp_runtime_schedule_tokens": float(self._qbclerp_runtime_schedule_tokens),
                "qbclerp_runtime_schedule_full_len": float(self._qbclerp_runtime_schedule_full_len),
            }
        )
        return summary

    def _qbclerp_custom_anchor_layer_ids(self) -> Optional[List[int]]:
        """HS_QBCLERP_CUSTOM_ANCHORS=0,1,2,3,9,15,21,27,31 overrides the
        stride-derived anchor schedule with an explicit (e.g. curvature-derived,
        non-uniform-stride) anchor layer list. Read directly from the environment
        rather than threaded through model_args, since the anchor list's own
        commas would otherwise collide with lm-eval's model_args parsing.
        """
        raw = os.environ.get("HS_QBCLERP_CUSTOM_ANCHORS", "").strip()
        if not raw:
            return None
        return [int(x) for x in raw.split(",") if x.strip()]

    def initialize_qbclerp_storage(
        self, *, batch_size: int, seq_len: int, hidden_dim: int, device,
        anchor_layer_ids_override: Optional[List[int]] = None,
    ) -> None:
        from .qbclerp import initialize_qbclerp_cache, qbclerp_segment_specs

        # An explicit override (e.g. a runtime-decided schedule) wins over
        # the HS_QBCLERP_CUSTOM_ANCHORS env list, which in turn wins over stride.
        custom_anchors = anchor_layer_ids_override
        if custom_anchors is None:
            custom_anchors = self._qbclerp_custom_anchor_layer_ids()
        cache_device = device if self.storage_device == "cuda" else torch.device("cpu")
        self.qbclerp_cache = initialize_qbclerp_cache(
            batch_size=int(batch_size),
            num_layers=int(self.num_layers),
            seq_len=0,
            hidden_dim=int(hidden_dim),
            stride=int(self.codec.stride),
            prefix_layers=int(self.codec.prefix_layers),
            quant_group_size=int(self.codec.quant_group_size),
            block_tokens=int(self.block_size),
            max_seq_len=self._ash_static_capacity_len(seq_len),
            device=cache_device,
            anchor_layer_ids=custom_anchors,
        )
        logger.info(
            "[QBCLERP] init cache: "
            f"codec={self.codec_name} stride={self.qbclerp_cache.stride} "
            f"prefix_layers={self.qbclerp_cache.prefix_layers} block_tokens={self.qbclerp_cache.block_tokens} "
            f"quant_group_size={self.qbclerp_cache.quant_group_size} "
            f"store_device={self.storage_device} cache_device={self.qbclerp_cache.device} "
            f"anchors={len(self.qbclerp_cache.anchor_layer_ids)} curvatures={len(self.qbclerp_cache.segments)} "
            f"anchors_1idx={qbclerp_layer_ids_csv(self.qbclerp_cache.anchor_layer_ids, one_indexed=True)}"
        )
        logger.info(
            "[QBCLERP] segments: "
            f"count={len(self.qbclerp_cache.segments)} specs={qbclerp_segment_specs(self.qbclerp_cache.segments)}"
        )
        self._sync_qbclerp_storage_counters()

    def _finalize_qbclerp_encoded_len(self, full_len: int) -> None:
        from .qbclerp import qbclerp_finalize_encoded_len

        if self.qbclerp_cache is None:
            raise RuntimeError("[QBCLERP] cache has not been initialized.")
        metrics = qbclerp_finalize_encoded_len(self.qbclerp_cache, int(full_len))
        self._record_qbclerp_metrics(metrics)

    def _qbclerp_runtime_anchor_config(self) -> Optional[Dict[str, float]]:
        """HS_QBCLERP_RUNTIME_REL_L2=1 enables deciding the anchor schedule at
        runtime from the current prefill's own worst inner-layer rel-L2
        reconstruction error, with
        no offline calibration. Knobs (all read from the environment, same
        rationale as HS_QBCLERP_CUSTOM_ANCHORS): HS_QBCLERP_RUNTIME_N (target
        calibration gap, the main knob), HS_QBCLERP_RUNTIME_SAMPLE_TOKENS
        (optional token cap for the rel-L2 decision), HS_QBCLERP_RUNTIME_BUDGET_PCT,
        HS_QBCLERP_RUNTIME_OUTLIER_PCT, HS_QBCLERP_RUNTIME_FORCE_PREFIX (pin the
        first K layers as anchors; 0 = pure rel-L2 scheduling).
        HS_QBCLERP_RUNTIME_CURVATURE is accepted as a legacy alias.
        """
        if not (
            self._env_flag_enabled("HS_QBCLERP_RUNTIME_REL_L2", "0")
            or self._env_flag_enabled("HS_QBCLERP_RUNTIME_CURVATURE", "0")
        ):
            return None
        return {
            "n_mult": float(os.environ.get("HS_QBCLERP_RUNTIME_N", "5")),
            "budget_pct": float(os.environ.get("HS_QBCLERP_RUNTIME_BUDGET_PCT", "70")),
            "outlier_pct": float(os.environ.get("HS_QBCLERP_RUNTIME_OUTLIER_PCT", "99")),
            "force_prefix_layers": int(os.environ.get("HS_QBCLERP_RUNTIME_FORCE_PREFIX", "0")),
            "sample_tokens": int(os.environ.get("HS_QBCLERP_RUNTIME_SAMPLE_TOKENS", "0")),
        }

    def _encode_prefill_qbclerp_layer(
        self, layer_idx: int, h_gpu: torch.Tensor, num_full_blocks: int, full_len: int, remainder: int
    ) -> None:
        from .qbclerp import qbclerp_append_layer_block

        self.encoded_block_counts[layer_idx].fill_(num_full_blocks)
        for block_idx in range(num_full_blocks):
            start = block_idx * int(self.block_size)
            end = start + int(self.block_size)
            metrics = qbclerp_append_layer_block(
                self.qbclerp_cache,
                layer_idx,
                block_idx,
                h_gpu[:, start:end].contiguous(),
            )
            self._record_qbclerp_metrics(metrics)
        if remainder > 0:
            self.active_blocks_gpu[layer_idx][:, :remainder].copy_(
                h_gpu[:, full_len:],
                non_blocking=True,
            )
            self.active_block_lens[layer_idx].fill_(remainder)
        else:
            self.active_block_lens[layer_idx].zero_()

    def _finalize_prefill_qbclerp(self, num_full_blocks: int, full_len: int, batch_size: int) -> None:
        self._finalize_qbclerp_encoded_len(full_len)
        if self._qbclerp_compare_enabled() and num_full_blocks > 0:
            missing = sorted(set(range(int(self.num_layers))).difference(self._qbclerp_prefill_compare_by_layer.keys()))
            if missing:
                raise RuntimeError(f"[QBCLERP] compare requires all prefill layers; missing={missing}.")
            for block_idx in range(num_full_blocks):
                start = block_idx * int(self.block_size)
                end = start + int(self.block_size)
                hidden_block = torch.stack(
                    [self._qbclerp_prefill_compare_by_layer[layer][:, start:end] for layer in range(int(self.num_layers))],
                    dim=1,
                ).contiguous()
                self._record_qbclerp_compare(
                    hidden_block,
                    block_idx=block_idx,
                    token_start=0,
                    token_end=int(self.block_size),
                )
            self._qbclerp_prefill_compare_by_layer.clear()
        self._logical_block_count += int(batch_size) * int(self.num_layers) * int(num_full_blocks)
        for layer in range(int(self.num_layers)):
            self._logical_block_count_by_layer[layer] = (
                self._logical_block_count_by_layer.get(layer, 0) + int(batch_size) * int(num_full_blocks)
            )
        for layer in set(int(x) for x in self.qbclerp_cache.anchor_layer_ids):
            self._physical_layers_with_storage.add(layer)
            self._physical_block_count_by_layer[layer] = (
                self._physical_block_count_by_layer.get(layer, 0) + int(batch_size) * int(num_full_blocks)
            )
        self._sync_qbclerp_storage_counters()

    def _append_prefill_qbclerp(self, layer_idx: int, h_gpu: torch.Tensor) -> None:
        layer_idx = int(layer_idx)
        batch_size, seq_len, _ = h_gpu.shape
        self._record_qbclerp_input(h_gpu)

        # Runtime rel-L2 scheduling needs every layer's hidden state before it
        # can pick anchors, so it defers cache creation + encoding to the last
        # layer. An explicit HS_QBCLERP_CUSTOM_ANCHORS list takes precedence.
        runtime_cfg = self._qbclerp_runtime_anchor_config()
        if runtime_cfg is not None and self._qbclerp_custom_anchor_layer_ids() is None:
            self._append_prefill_qbclerp_runtime(layer_idx, h_gpu, int(batch_size), int(seq_len), runtime_cfg)
            return

        if self.qbclerp_cache is None:
            self.initialize_qbclerp_storage(
                batch_size=int(batch_size),
                seq_len=int(seq_len),
                hidden_dim=int(h_gpu.size(-1)),
                device=h_gpu.device,
            )
        num_full_blocks = int(seq_len) // int(self.block_size)
        full_len = num_full_blocks * int(self.block_size)
        remainder = int(seq_len) % int(self.block_size)
        self._encode_prefill_qbclerp_layer(layer_idx, h_gpu, num_full_blocks, full_len, remainder)
        if layer_idx == 0:
            self._seq_lens = torch.full((batch_size,), int(seq_len), dtype=torch.long)
            self._seq_len = int(seq_len)
        if self._qbclerp_compare_enabled():
            self._qbclerp_prefill_compare_by_layer[layer_idx] = h_gpu.detach().clone()
        if layer_idx == int(self.num_layers) - 1:
            self._finalize_prefill_qbclerp(num_full_blocks, full_len, int(batch_size))

    def _maybe_dump_qbclerp_window_error_matrix(
        self,
        schedule_input: List[torch.Tensor],
        cfg: Dict[str, float],
        *,
        sample_tokens: int,
        schedule_len: int,
        full_len: int,
        seq_len: int,
        anchors: List[int],
    ) -> None:
        matrix_path_text = os.environ.get("HS_QBCLERP_WINDOW_ERROR_MATRIX_PATH", "").strip()
        if not matrix_path_text:
            return

        rank_text = os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))
        try:
            rank = int(rank_text)
        except (TypeError, ValueError):
            rank = 0
        if rank != 0:
            return

        import json
        from pathlib import Path

        from .qbclerp import qbclerp_segment_rel_l2_matrix

        matrix_path = Path(matrix_path_text).expanduser()
        overwrite = self._env_flag_enabled("HS_QBCLERP_WINDOW_ERROR_MATRIX_OVERWRITE", "0")
        if matrix_path.exists() and not overwrite:
            logger.info(
                "[QBCLERP] window-error matrix dump already exists; skipping "
                f"path={matrix_path} (set HS_QBCLERP_WINDOW_ERROR_MATRIX_OVERWRITE=1 to replace it)."
            )
            return

        payload = qbclerp_segment_rel_l2_matrix(
            schedule_input,
            n_mult=cfg["n_mult"],
            budget_pct=cfg["budget_pct"],
            outlier_pct=cfg["outlier_pct"],
            force_prefix_layers=int(cfg["force_prefix_layers"]),
        )
        payload.update(
            {
                "sample_tokens_config": int(sample_tokens),
                "schedule_tokens": int(schedule_len),
                "schedule_full_len": int(full_len),
                "seq_len": int(seq_len),
                "anchor_layer_ids": [int(anchor) for anchor in anchors],
                "anchor_layer_ids_1idx": qbclerp_layer_ids_csv(anchors, one_indexed=True),
                "segments": [
                    {
                        "start_layer": int(left),
                        "end_layer": int(right),
                        "gap": int(right - left),
                    }
                    for left, right in zip(anchors[:-1], anchors[1:])
                ],
            }
        )

        matrix_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = matrix_path.with_name(matrix_path.name + ".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True))
        os.replace(tmp_path, matrix_path)
        logger.info(f"[QBCLERP] wrote window-error matrix dump to {matrix_path}")

    def _append_prefill_qbclerp_runtime(
        self, layer_idx: int, h_gpu: torch.Tensor, batch_size: int, seq_len: int, cfg: Dict[str, float]
    ) -> None:
        # Buffer every layer's prefill hidden state; decide + encode at the last layer.
        self._qbclerp_runtime_prefill_by_layer[layer_idx] = h_gpu.detach().clone()
        if layer_idx == 0:
            self._seq_lens = torch.full((batch_size,), int(seq_len), dtype=torch.long)
            self._seq_len = int(seq_len)
        if layer_idx != int(self.num_layers) - 1:
            return

        missing = sorted(set(range(int(self.num_layers))).difference(self._qbclerp_runtime_prefill_by_layer.keys()))
        if missing:
            raise RuntimeError(f"[QBCLERP] runtime rel-l2 requires all prefill layers; missing={missing}.")

        from .qbclerp import qbclerp_runtime_rel_l2_anchors

        num_full_blocks = int(seq_len) // int(self.block_size)
        full_len = num_full_blocks * int(self.block_size)
        remainder = int(seq_len) % int(self.block_size)
        hidden_by_layer = [self._qbclerp_runtime_prefill_by_layer[l] for l in range(int(self.num_layers))]
        # Match the encoded region used by QBCLERP compare by default. When
        # configured, cap the rel-L2 decision to the first N tokens so long
        # prompts do not make runtime scheduling cost grow linearly.
        sample_tokens = max(0, int(cfg.get("sample_tokens", 0) or 0))
        schedule_len = full_len if full_len > 0 else int(seq_len)
        if sample_tokens > 0:
            schedule_len = min(schedule_len, sample_tokens)
        schedule_input = [h[:, :schedule_len] for h in hidden_by_layer]
        self._qbclerp_runtime_sample_tokens_config = int(sample_tokens)
        self._qbclerp_runtime_schedule_tokens = int(schedule_len)
        self._qbclerp_runtime_schedule_full_len = int(full_len)
        anchors = qbclerp_runtime_rel_l2_anchors(
            schedule_input,
            n_mult=cfg["n_mult"],
            budget_pct=cfg["budget_pct"],
            outlier_pct=cfg["outlier_pct"],
            force_prefix_layers=int(cfg["force_prefix_layers"]),
        )
        logger.info(
            "[QBCLERP] runtime-rel-l2-max schedule "
            f"(N={cfg['n_mult']}, budget_pct={cfg['budget_pct']}, outlier_pct={cfg['outlier_pct']}, "
            f"force_prefix={int(cfg['force_prefix_layers'])}, sample_tokens={sample_tokens}, "
            f"schedule_tokens={schedule_len}): anchors={anchors}"
        )
        self._maybe_dump_qbclerp_window_error_matrix(
            schedule_input,
            cfg,
            sample_tokens=int(sample_tokens),
            schedule_len=int(schedule_len),
            full_len=int(full_len),
            seq_len=int(seq_len),
            anchors=anchors,
        )
        self.initialize_qbclerp_storage(
            batch_size=int(batch_size),
            seq_len=int(seq_len),
            hidden_dim=int(h_gpu.size(-1)),
            device=h_gpu.device,
            anchor_layer_ids_override=anchors,
        )
        for l in range(int(self.num_layers)):
            self._encode_prefill_qbclerp_layer(l, hidden_by_layer[l], num_full_blocks, full_len, remainder)
        if self._qbclerp_compare_enabled():
            # Reuse the already-buffered detached clones for the compare pass.
            self._qbclerp_prefill_compare_by_layer = {
                l: hidden_by_layer[l] for l in range(int(self.num_layers))
            }
        self._finalize_prefill_qbclerp(num_full_blocks, full_len, int(batch_size))
        self._qbclerp_runtime_prefill_by_layer.clear()

    def _flush_qbclerp_full_active_block(self) -> None:
        from .qbclerp import qbclerp_append_layer_block

        if self.qbclerp_cache is None:
            raise RuntimeError("[QBCLERP] Cannot flush before prefill cache initialization.")
        valid = self._qbclerp_tail_tokens()
        if valid != int(self.block_size):
            raise RuntimeError(
                "[QBCLERP] Production flush requires one complete synchronized active block: "
                f"valid={valid}, block_size={self.block_size}."
            )
        block_idx = self._qbclerp_current_block_idx()
        if block_idx >= int(self.qbclerp_cache.num_blocks):
            raise RuntimeError(f"[QBCLERP] block_idx={block_idx} exceeds cache capacity={self.qbclerp_cache.num_blocks}.")
        expected_encoded_len = block_idx * int(self.block_size)
        if int(self.qbclerp_cache.seq_len) != expected_encoded_len:
            raise RuntimeError(
                "[QBCLERP] Encoded-prefix length drift before full-block flush: "
                f"cache_seq_len={self.qbclerp_cache.seq_len}, expected={expected_encoded_len}."
            )
        for layer in range(int(self.num_layers)):
            metrics = qbclerp_append_layer_block(
                self.qbclerp_cache,
                layer,
                block_idx,
                self.active_blocks_gpu[layer][:, :valid].contiguous(),
            )
            self._record_qbclerp_metrics(metrics)
        self._finalize_qbclerp_encoded_len(expected_encoded_len + int(self.block_size))
        if self._qbclerp_compare_enabled():
            hidden_block = torch.stack(
                [self.active_blocks_gpu[layer][:, :valid] for layer in range(int(self.num_layers))],
                dim=1,
            ).contiguous()
            self._record_qbclerp_compare(
                hidden_block,
                block_idx=block_idx,
                token_start=0,
                token_end=valid,
            )
        batch_size = int(self.batch_size or 0)
        for layer in range(int(self.num_layers)):
            self.encoded_block_counts[layer] += 1
            self.active_block_lens[layer].zero_()
            self._logical_block_count_by_layer[layer] = self._logical_block_count_by_layer.get(layer, 0) + batch_size
        self._logical_block_count += batch_size * int(self.num_layers)
        for layer in set(int(x) for x in self.qbclerp_cache.anchor_layer_ids):
            self._physical_layers_with_storage.add(layer)
            self._physical_block_count_by_layer[layer] = self._physical_block_count_by_layer.get(layer, 0) + batch_size
        self._hidden_store_decode_flush_chunks_total += batch_size
        self._sync_qbclerp_storage_counters()

    def _append_decode_token_qbclerp(self, layer_idx: int, h_gpu: torch.Tensor) -> None:
        layer_idx = int(layer_idx)
        self._record_qbclerp_input(h_gpu)
        for batch_idx in range(int(h_gpu.size(0))):
            offset = int(self.active_block_lens[layer_idx][batch_idx].item())
            if offset >= int(self.block_size):
                raise RuntimeError(
                    f"[QBCLERP] active block is full before appending layer={layer_idx}, batch={batch_idx}."
                )
            self.active_blocks_gpu[layer_idx][batch_idx, offset].copy_(h_gpu[batch_idx, 0], non_blocking=True)
            self.active_block_lens[layer_idx][batch_idx] += 1
        if layer_idx == 0:
            if self._seq_lens is None:
                self._seq_lens = torch.ones(int(h_gpu.size(0)), dtype=torch.long)
            else:
                self._seq_lens += 1
            self._seq_len = int(self._seq_lens.max().item())
        if layer_idx == int(self.num_layers) - 1:
            valid = self._qbclerp_tail_tokens()
            if valid == int(self.block_size):
                self._flush_qbclerp_full_active_block()
            elif valid > int(self.block_size):
                raise RuntimeError(f"[QBCLERP] active block length {valid} exceeds block_size={self.block_size}.")

    def decode_qbclerp_layer(self, layer_idx: int, *, output_dtype: torch.dtype = torch.float16) -> torch.Tensor:
        if self.qbclerp_cache is None:
            raise RuntimeError("[QBCLERP] cache has not been initialized.")
        from .qbclerp import qbclerp_decode_layer

        if hasattr(self.codec, "record_qbclerp_decode_layer"):
            self.codec.record_qbclerp_decode_layer()
        return qbclerp_decode_layer(self.qbclerp_cache, int(layer_idx), output_dtype=output_dtype)

    def _qbclerp_reorder_cache(self, beam_idx_cpu: torch.LongTensor) -> None:
        if self.qbclerp_cache is None:
            return
        self.qbclerp_cache.wait_all_pending()
        if self.qbclerp_cache.compression_stream is not None:
            self.qbclerp_cache.compression_stream.synchronize()
        self.qbclerp_cache.arena.reorder_batch(beam_idx_cpu)
        self.qbclerp_cache.batch_size = int(beam_idx_cpu.numel())
        self.qbclerp_cache.invalidate_decode_cache()
        self._sync_qbclerp_storage_counters()


    def append_prefill(self, layer_idx: int, h_norm_seq: torch.Tensor):
        """
        Prefill stage: encode in GPU and async D2H 
        """
        h_gpu = self._normalize_hidden_batch(h_norm_seq)
        batch_size, seq_len, _ = h_gpu.shape
        self._ensure_batch_size(batch_size)
        self._init_layer_state(layer_idx, h_gpu.device, batch_size)
        if self.adaptive_shared_hidden_enabled:
            self._append_prefill_ash_static(layer_idx, h_gpu)
            return
        if self.qbclerp_enabled:
            self._append_prefill_qbclerp(layer_idx, h_gpu)
            return
        if self.qbc_enabled:
            self._append_prefill_qbc(layer_idx, h_gpu)
            return
        prev_layer_hidden = None
        if self.qbi_enabled:
            self._append_prefill_qbi(layer_idx, h_gpu)
            return
        if self._prefill_prev_layer_idx is not None and int(self._prefill_prev_layer_idx) == int(layer_idx) - 1:
            prev_layer_hidden = self._prefill_prev_layer_hidden

        ad_is_anchor = False
        ad_ref_layer_idx = None
        ad_ref_hidden = None
        if self.anchor_delta_enabled:
            ad_is_anchor = bool(self.codec.is_anchor_layer(layer_idx))
            if not ad_is_anchor:
                ad_ref_layer_idx = int(self.codec.ref_layer_idx(layer_idx))
                ad_ref_hidden = self._prefill_anchor_hiddens.get(ad_ref_layer_idx)
                if ad_ref_hidden is None:
                    raise RuntimeError(
                        "[AnchorDeltaInt4] Prefill anchor hidden is missing for non-anchor encode: "
                        f"layer={layer_idx}, ref_layer={ad_ref_layer_idx}. "
                        "Flush/capture must run in increasing layer order for anchor_delta_int4."
                    )
                if tuple(ad_ref_hidden.shape) != tuple(h_gpu.shape):
                    raise RuntimeError(
                        "[AnchorDeltaInt4] Prefill anchor hidden shape mismatch: "
                        f"layer={layer_idx} shape={tuple(h_gpu.shape)}, "
                        f"ref_layer={ad_ref_layer_idx} shape={tuple(ad_ref_hidden.shape)}."
                    )

        num_full_blocks = seq_len // self.block_size
        remainder = seq_len % self.block_size

        for batch_idx in range(batch_size):
            batch_plan = []
            for i in range(num_full_blocks):
                start_idx = i * self.block_size
                end_idx = start_idx + self.block_size
                chunk_gpu = h_gpu[batch_idx, start_idx:end_idx]
                local_block_id = int(self.encoded_block_counts[layer_idx][batch_idx].item()) + len(batch_plan)
                global_block_id = self._make_codec_block_id(batch_idx, local_block_id)
                reference_block = None
                if prev_layer_hidden is not None:
                    reference_block = prev_layer_hidden[batch_idx, start_idx:end_idx]
                will_alias = (
                    False
                    if self.anchor_delta_enabled
                    else self._should_alias_block(layer_idx, batch_idx, local_block_id, chunk_gpu, reference_block)
                )
                batch_plan.append((start_idx, end_idx, local_block_id, global_block_id, will_alias))

            if self._block_w4a2_formula_arena_enabled():
                encoded_token_lens = [
                    end_idx - start_idx
                    for start_idx, end_idx, _, _, will_alias in batch_plan
                    if not will_alias
                ]
                planned_decode_flush_chunks = self._planned_decode_flush_chunks_for_prefill_seq_len(seq_len)
                if planned_decode_flush_chunks > 0:
                    encoded_token_lens.extend([int(self.block_size)] * int(planned_decode_flush_chunks))
                if encoded_token_lens:
                    self._prepare_block_w4a2_exact_prefill_batch_arena(
                        layer_idx=layer_idx,
                        batch_idx=batch_idx,
                        payload_device=h_gpu.device,
                        encoded_token_lens=encoded_token_lens,
                    )

            for start_idx, end_idx, local_block_id, global_block_id, will_alias in batch_plan:
                chunk_gpu = h_gpu[batch_idx, start_idx:end_idx]
                ref_chunk = None
                if ad_ref_hidden is not None:
                    ref_chunk = ad_ref_hidden[batch_idx, start_idx:end_idx]
                if self.multi_layer_nlerp_enabled and not self.codec.is_exact_layer(layer_idx):
                    self._nlerp_buffer_or_flush_group_chunk(
                        layer_idx=layer_idx,
                        batch_idx=batch_idx,
                        local_block_id=local_block_id,
                        global_block_id=global_block_id,
                        chunk_gpu=chunk_gpu,
                        token_len=end_idx - start_idx,
                    )
                    continue
                if will_alias:
                    logical_chunk = self._make_alias_chunk(
                        batch_idx=batch_idx,
                        global_block_id=global_block_id,
                        source_layer_idx=layer_idx - 1,
                    )
                else:
                    logical_chunk = self._encode_and_store_chunk(
                        chunk_gpu=chunk_gpu,
                        layer_idx=layer_idx,
                        batch_idx=batch_idx,
                        global_block_id=global_block_id,
                        async_compression=False,
                        token_len=end_idx - start_idx,
                        ref_chunk=ref_chunk,
                        ref_layer_idx=ad_ref_layer_idx,
                    )
                self._append_logical_chunk(layer_idx, batch_idx, logical_chunk)
                self.encoded_block_counts[layer_idx][batch_idx] += 1

        if remainder > 0:
            self.active_blocks_gpu[layer_idx][:, :remainder].copy_(
                h_gpu[:, num_full_blocks * self.block_size:], non_blocking=True
            )
            self.active_block_lens[layer_idx].fill_(remainder)
        else:
            self.active_block_lens[layer_idx].zero_()

        if layer_idx == 0:
            self._seq_lens = torch.full((batch_size,), seq_len, dtype=torch.long)
            self._seq_len = int(self._seq_lens.max().item())
        if self.anchor_delta_enabled and ad_is_anchor:
            self._prefill_anchor_hiddens[int(layer_idx)] = h_gpu.detach().clone()
        self._prefill_prev_layer_hidden = h_gpu.detach().clone()
        self._prefill_prev_layer_idx = int(layer_idx)

    def append_decode_token(self, layer_idx: int, h_cur_token: torch.Tensor):
        """
        Decode stage: write the new generated token to the active block.
        If full, encode and offload.
        """
        h_gpu = self._normalize_hidden_batch(h_cur_token)
        batch_size, token_count, _ = h_gpu.shape
        self._ensure_batch_size(batch_size)
        if token_count != 1:
            raise ValueError(f"[HSOffload] append_decode_token expects one token per step, got seq_len={token_count}.")
            
        if layer_idx not in self.store:
            raise RuntimeError(f"[HSOffload] Layer {layer_idx} not found in CPU store. Did prefill run?")
        if self.adaptive_shared_hidden_enabled:
            self._append_decode_token_ash_static(layer_idx, h_gpu)
            return

        if self.qbclerp_enabled:
            self._append_decode_token_qbclerp(layer_idx, h_gpu)
            return

        if self.qbc_enabled:
            self._append_decode_token_qbc(layer_idx, h_gpu)
            return

        if self.qbi_enabled:
            self._append_decode_token_qbi(layer_idx, h_gpu)
            return
        for batch_idx in range(batch_size):
            offset = int(self.active_block_lens[layer_idx][batch_idx].item())

            # Block is not full -> block in GPU
            self.active_blocks_gpu[layer_idx][batch_idx, offset].copy_(h_gpu[batch_idx, 0], non_blocking=True)
            self.active_block_lens[layer_idx][batch_idx] += 1

            # Block is full -> GPU encode + Async D2H
            if int(self.active_block_lens[layer_idx][batch_idx].item()) == self.block_size:
                self._hidden_store_decode_flush_chunks_total += 1
                local_block_id = int(self.encoded_block_counts[layer_idx][batch_idx].item())
                global_block_id = self._make_codec_block_id(batch_idx, local_block_id)
                chunk_gpu = self.active_blocks_gpu[layer_idx][batch_idx]
                if self.multi_layer_nlerp_enabled and not self.codec.is_exact_layer(layer_idx):
                    self._nlerp_buffer_or_flush_group_chunk(
                        layer_idx=layer_idx,
                        batch_idx=batch_idx,
                        local_block_id=local_block_id,
                        global_block_id=global_block_id,
                        chunk_gpu=chunk_gpu,
                        token_len=int(chunk_gpu.size(0)),
                    )
                    self.active_block_lens[layer_idx][batch_idx] = 0
                    continue
                reference_block = None
                ad_ref_layer_idx = None
                if self.anchor_delta_enabled:
                    if not self.codec.is_anchor_layer(layer_idx):
                        ad_ref_layer_idx = int(self.codec.ref_layer_idx(layer_idx))
                        if ad_ref_layer_idx not in self.active_blocks_gpu:
                            raise RuntimeError(
                                "[AnchorDeltaInt4] Decode anchor active block is missing: "
                                f"layer={layer_idx}, ref_layer={ad_ref_layer_idx}."
                            )
                        ref_count = int(self.encoded_block_counts[ad_ref_layer_idx][batch_idx].item())
                        if ref_count != local_block_id + 1:
                            raise RuntimeError(
                                "[AnchorDeltaInt4] Decode flush order mismatch: "
                                f"layer={layer_idx}, ref_layer={ad_ref_layer_idx}, batch={batch_idx}, "
                                f"local_block={local_block_id}, ref_encoded_count={ref_count}. "
                                "Anchor layer must flush the same token block before the non-anchor layer."
                            )
                        reference_block = self.active_blocks_gpu[ad_ref_layer_idx][batch_idx]
                else:
                    reference_block = self.active_blocks_gpu[layer_idx - 1][batch_idx] if layer_idx > 0 else None

                will_alias = (
                    False
                    if self.anchor_delta_enabled
                    else self._should_alias_block(layer_idx, batch_idx, local_block_id, chunk_gpu, reference_block)
                )
                if will_alias:
                    logical_chunk = self._make_alias_chunk(
                        batch_idx=batch_idx,
                        global_block_id=global_block_id,
                        source_layer_idx=layer_idx - 1,
                    )
                else:
                    encode_chunk = chunk_gpu.clone() if self.async_compression_enabled else chunk_gpu
                    encode_ref_chunk = (
                        reference_block.clone()
                        if reference_block is not None and self.async_compression_enabled
                        else reference_block
                    )
                    logical_chunk = self._encode_and_store_chunk(
                        chunk_gpu=encode_chunk,
                        layer_idx=layer_idx,
                        batch_idx=batch_idx,
                        global_block_id=global_block_id,
                        async_compression=self.async_compression_enabled,
                        token_len=int(chunk_gpu.size(0)),
                        ref_chunk=encode_ref_chunk,
                        ref_layer_idx=ad_ref_layer_idx,
                    )
                self._append_logical_chunk(layer_idx, batch_idx, logical_chunk)
                self.encoded_block_counts[layer_idx][batch_idx] += 1

                self.active_block_lens[layer_idx][batch_idx] = 0

        if layer_idx == 0:
            if self._seq_lens is None:
                self._seq_lens = torch.ones(batch_size, dtype=torch.long)
            else:
                # Follow HF-style EOS/pad continuation: every batch row advances
                # along the stored padded timeline even if some rows have
                # already finished semantically.
                self._seq_lens += 1
            self._seq_len = int(self._seq_lens.max().item())

    def has_layer(self, layer_idx: int) -> bool:
        return layer_idx in self.store

    def get_past_hiddens(self, layer_idx: int, *, cache_seqlens: Optional[torch.Tensor] = None):
        """
        Return pinned CPU Tensors that will be sent back to GPU.
        """
        self._assert_no_pending_nlerp_groups("get_past_hiddens", layer_idx=layer_idx)
        self._assert_no_pending_ash_groups("get_past_hiddens", layer_idx=layer_idx)
        if layer_idx not in self.store:
            return None
        if cache_seqlens is not None:
            visible_past_lens = cache_seqlens.detach().to(device="cpu", dtype=torch.long).clone()
        else:
            # Legacy callers derive their logical length from the store's current
            # per-layer contents. Decode runtime callers must pass cache_seqlens.
            visible_past_lens = None
        if self.adaptive_shared_hidden_enabled:
            if self.ash_static_layout is None:
                raise RuntimeError("[ASHStaticLayout] ASH static layout has not been initialized before restore.")

            layout_seq_len = int(self.ash_static_layout.seq_len)
            if visible_past_lens is None:
                if self._seq_lens is not None:
                    visible_past_lens = self._seq_lens.clone()
                else:
                    visible_past_lens = torch.full(
                        (int(self.batch_size or 0),),
                        layout_seq_len,
                        dtype=torch.long,
                    )
            if int(visible_past_lens.max().item()) != layout_seq_len:
                raise RuntimeError(
                    "[ASHStaticLayout] visible cache_seqlens must match ASH static layout length: "
                    f"{int(visible_past_lens.max().item())} != {layout_seq_len}."
                )

            return LayerPastHiddens(
                layer_idx=layer_idx,
                encoded_chunks_by_batch=[[] for _ in range(int(self.batch_size or 0))],
                active_blocks_gpu=None,
                active_block_lens=None,
                past_lens=visible_past_lens,
                logical_chunks_by_layer=None,
                ash_static_layout=self.ash_static_layout,
            )


        if self.qbclerp_enabled:
            if self.qbclerp_cache is None:
                raise RuntimeError("[QBCLERP] cache has not been initialized before restore.")
            cache_seq_len = int(self.qbclerp_cache.seq_len)
            active_block_gpu = self.active_blocks_gpu.get(layer_idx)
            active_len = self.active_block_lens.get(layer_idx)
            if active_block_gpu is None or active_len is None:
                raise RuntimeError(f"[QBCLERP] active FP16 tail metadata is missing for layer {layer_idx}.")
            if visible_past_lens is None:
                # Legacy/non-decode callers don't pass cache_seqlens, so past_lens must be
                # derived from the GPU metadata here (device sync unavoidable on this path).
                visible_past_lens = active_len.detach().to(device="cpu", dtype=torch.long) + cache_seq_len
            elif self._env_flag_enabled("HS_PAST_KV_VALIDATE_CONTEXT", "0"):
                # Decode hot path already has visible_past_lens from cache_seqlens (CPU).
                # Cross-checking against GPU metadata forces a device sync that blocks on
                # the full in-flight queue, so only do it when explicitly requested.
                stored_past_lens = active_len.detach().to(device="cpu", dtype=torch.long) + cache_seq_len
                if visible_past_lens.shape != stored_past_lens.shape:
                    raise RuntimeError(
                        "[QBCLERP] cache_seqlens batch layout does not match active-tail metadata: "
                        f"{tuple(visible_past_lens.shape)} != {tuple(stored_past_lens.shape)}."
                    )
                if not torch.equal(visible_past_lens, stored_past_lens):
                    raise RuntimeError(
                        "[QBCLERP] visible cache_seqlens must equal encoded QBCLERP prefix plus FP16 active tail: "
                        f"visible={visible_past_lens.tolist()}, encoded={cache_seq_len}, active={active_len.tolist()}."
                    )
            return LayerPastHiddens(
                layer_idx=layer_idx,
                encoded_chunks_by_batch=[[] for _ in range(int(self.batch_size or 0))],
                active_blocks_gpu=active_block_gpu,
                active_block_lens=active_len,
                past_lens=visible_past_lens,
                logical_chunks_by_layer=None,
                qbclerp_cache=self.qbclerp_cache,
            )

        if self.qbc_enabled:
            if self.qbc_cache is None:
                raise RuntimeError("[QBC] cache has not been initialized before restore.")
            cache_seq_len = int(self.qbc_cache.seq_len)
            active_block_gpu = self.active_blocks_gpu.get(layer_idx)
            active_len = self.active_block_lens.get(layer_idx)
            if active_block_gpu is None or active_len is None:
                raise RuntimeError(f"[QBC] active FP16 tail metadata is missing for layer {layer_idx}.")
            if visible_past_lens is None:
                # Legacy/non-decode callers don't pass cache_seqlens, so past_lens must be
                # derived from the GPU metadata here (device sync unavoidable on this path).
                visible_past_lens = active_len.detach().to(device="cpu", dtype=torch.long) + cache_seq_len
            elif self._env_flag_enabled("HS_PAST_KV_VALIDATE_CONTEXT", "0"):
                # Decode hot path already has visible_past_lens from cache_seqlens (CPU).
                # Cross-checking against GPU metadata forces a device sync that blocks on
                # the full in-flight queue, so only do it when explicitly requested.
                stored_past_lens = active_len.detach().to(device="cpu", dtype=torch.long) + cache_seq_len
                if visible_past_lens.shape != stored_past_lens.shape:
                    raise RuntimeError(
                        "[QBC] cache_seqlens batch layout does not match active-tail metadata: "
                        f"{tuple(visible_past_lens.shape)} != {tuple(stored_past_lens.shape)}."
                    )
                if not torch.equal(visible_past_lens, stored_past_lens):
                    raise RuntimeError(
                        "[QBC] visible cache_seqlens must equal encoded QBC prefix plus FP16 active tail: "
                        f"visible={visible_past_lens.tolist()}, encoded={cache_seq_len}, active={active_len.tolist()}."
                    )
            return LayerPastHiddens(
                layer_idx=layer_idx,
                encoded_chunks_by_batch=[[] for _ in range(int(self.batch_size or 0))],
                active_blocks_gpu=active_block_gpu,
                active_block_lens=active_len,
                past_lens=visible_past_lens,
                logical_chunks_by_layer=None,
                qbc_cache=self.qbc_cache,
            )

        if self.qbi_enabled:
            if self.qbi_cache is None:
                raise RuntimeError("[QBI] cache has not been initialized before restore.")
            cache_seq_len = int(self.qbi_cache.seq_len)
            if self.qbi_adaptive_enabled:
                active_block_gpu = self.active_blocks_gpu.get(layer_idx)
                active_len = self.active_block_lens.get(layer_idx)
                if active_block_gpu is None or active_len is None:
                    raise RuntimeError(
                        f"[QBIAdaptive] active FP16 tail metadata is missing for layer {layer_idx}."
                    )
                if visible_past_lens is None:
                    # Legacy/non-decode callers don't pass cache_seqlens, so past_lens must be
                    # derived from the GPU metadata here (device sync unavoidable on this path).
                    visible_past_lens = active_len.detach().to(device="cpu", dtype=torch.long) + cache_seq_len
                elif self._env_flag_enabled("HS_PAST_KV_VALIDATE_CONTEXT", "0"):
                    # Decode hot path already has visible_past_lens from cache_seqlens (CPU).
                    # Cross-checking against GPU metadata forces a device sync that blocks on
                    # the full in-flight queue, so only do it when explicitly requested.
                    stored_past_lens = active_len.detach().to(device="cpu", dtype=torch.long) + cache_seq_len
                    if visible_past_lens.shape != stored_past_lens.shape:
                        raise RuntimeError(
                            "[QBIAdaptive] cache_seqlens batch layout does not match active-tail metadata: "
                            f"{tuple(visible_past_lens.shape)} != {tuple(stored_past_lens.shape)}."
                        )
                    if not torch.equal(visible_past_lens, stored_past_lens):
                        raise RuntimeError(
                            "[QBIAdaptive] visible cache_seqlens must equal encoded QBI prefix plus FP16 active tail: "
                            f"visible={visible_past_lens.tolist()}, encoded={cache_seq_len}, "
                            f"active={active_len.tolist()}."
                        )
                return LayerPastHiddens(
                    layer_idx=layer_idx,
                    encoded_chunks_by_batch=[[] for _ in range(int(self.batch_size or 0))],
                    active_blocks_gpu=active_block_gpu,
                    active_block_lens=active_len,
                    past_lens=visible_past_lens,
                    logical_chunks_by_layer=None,
                    qbi_cache=self.qbi_cache,
                )

            if visible_past_lens is None:
                if self._seq_lens is not None:
                    visible_past_lens = self._seq_lens.clone()
                else:
                    visible_past_lens = torch.full(
                        (int(self.batch_size or 0),),
                        cache_seq_len,
                        dtype=torch.long,
                    )
            if int(visible_past_lens.max().item()) != cache_seq_len:
                raise RuntimeError(
                    "[QBI] visible cache_seqlens must match QBICache length: "
                    f"{int(visible_past_lens.max().item())} != {cache_seq_len}."
                )
            return LayerPastHiddens(
                layer_idx=layer_idx,
                encoded_chunks_by_batch=[[] for _ in range(int(self.batch_size or 0))],
                active_blocks_gpu=None,
                active_block_lens=None,
                past_lens=visible_past_lens,
                logical_chunks_by_layer=None,
                qbi_cache=self.qbi_cache,
            )

        active_block_gpu = self.active_blocks_gpu.get(layer_idx)
        active_len = self.active_block_lens.get(layer_idx)
        stored_past_lens = self.encoded_block_counts[layer_idx] * self.block_size + active_len
        if self._seq_lens is not None:
            expected_seq_lens = self._seq_lens.to(dtype=stored_past_lens.dtype, device=stored_past_lens.device)
            if stored_past_lens.shape != expected_seq_lens.shape:
                raise RuntimeError(
                    "[HSOffload] Layer hidden-store batch layout is inconsistent with the runtime sequence lengths: "
                    f"layer {layer_idx} has shape {tuple(stored_past_lens.shape)}, expected {tuple(expected_seq_lens.shape)}."
                )
            seq_len_delta = expected_seq_lens - stored_past_lens
            if torch.any(seq_len_delta < 0) or torch.any(seq_len_delta > 1):
                raise RuntimeError(
                    "[HSOffload] Layer hidden-store stored padded lengths drifted beyond the allowed decode-step window: "
                    "the current backend follows the shared HF padded timeline and does not support packed effective-length decode. "
                    f"layer {layer_idx} has {stored_past_lens.tolist()}, runtime seq_lens are {expected_seq_lens.tolist()}."
                )
        if visible_past_lens is None:
            visible_past_lens = stored_past_lens.detach().to(device="cpu", dtype=torch.long).clone()
        elif visible_past_lens.shape != stored_past_lens.shape:
            raise RuntimeError(
                "[HSOffload] cache_seqlens batch layout does not match the layer hidden store: "
                f"{tuple(visible_past_lens.shape)} != {tuple(stored_past_lens.shape)}."
            )

        return LayerPastHiddens(
            layer_idx=layer_idx,
            encoded_chunks_by_batch=self._group_encoded_chunks(layer_idx),
            active_blocks_gpu=active_block_gpu,
            active_block_lens=active_len,
            past_lens=visible_past_lens,
            logical_chunks_by_layer=self.logical_chunks_by_batch,
        )

    def reorder_state(self, beam_idx: torch.LongTensor):
        if self.batch_size is None:
            return
        self._assert_no_pending_nlerp_groups("reorder_state")
        self._assert_no_pending_ash_groups("reorder_state")
        if beam_idx.dim() != 1:
            raise ValueError(f"[HSOffload] beam_idx must be rank-1, got shape {tuple(beam_idx.shape)}.")

        beam_idx_cpu = beam_idx.detach().to(dtype=torch.long, device="cpu")
        if beam_idx_cpu.numel() == 0:
            raise ValueError("[HSOffload] beam_idx cannot be empty.")
        if int(beam_idx_cpu.min().item()) < 0 or int(beam_idx_cpu.max().item()) >= int(self.batch_size):
            raise ValueError(
                f"[HSOffload] beam_idx contains out-of-range entries for batch_size={self.batch_size}: {beam_idx_cpu.tolist()}"
            )

        block_id_map: Dict[int, int] = {}
        new_batch_size = int(beam_idx_cpu.numel())

        for layer_idx in list(self.store.keys()):
            grouped_chunks = self._group_encoded_chunks(layer_idx)
            reordered_chunks = []
            reordered_grouped_chunks = [[] for _ in range(new_batch_size)]
            for new_batch_idx, old_batch_idx_tensor in enumerate(beam_idx_cpu):
                old_batch_idx = int(old_batch_idx_tensor.item())
                for chunk in grouped_chunks[old_batch_idx]:
                    local_block_id = self._local_block_id_from_global(chunk.global_block_id)
                    new_global_block_id = self._make_codec_block_id(new_batch_idx, local_block_id)
                    if self._chunk_kind(chunk) == "encoded":
                        block_id_map[int(new_global_block_id)] = int(chunk.global_block_id)
                    reordered_chunk = EncodedChunk(
                        payload=chunk.payload,
                        actual_bytes=chunk.actual_bytes,
                        anchor=chunk.anchor,
                        ready_event=chunk.ready_event,
                        batch_idx=int(new_batch_idx),
                        global_block_id=int(new_global_block_id),
                        source_layer_idx=int(chunk.source_layer_idx) if chunk.source_layer_idx is not None else int(layer_idx),
                        is_alias=bool(chunk.is_alias),
                        chunk_kind=self._chunk_kind(chunk),
                        payload_arena=getattr(chunk, "payload_arena", None),
                        payload_offset=int(getattr(chunk, "payload_offset", 0) or 0),
                        payload_owner_key=getattr(chunk, "payload_owner_key", None),
                        codec_metadata=getattr(chunk, "codec_metadata", None),
                    )
                    reordered_grouped_chunks[new_batch_idx].append(reordered_chunk)
                    reordered_chunks.append(
                        reordered_chunk
                    )

            self.store[layer_idx] = reordered_chunks
            self.logical_chunks_by_batch[layer_idx] = reordered_grouped_chunks

            active_block_gpu = self.active_blocks_gpu.get(layer_idx)
            if active_block_gpu is not None:
                device_beam_idx = beam_idx_cpu.to(active_block_gpu.device)
                self.active_blocks_gpu[layer_idx] = active_block_gpu.index_select(0, device_beam_idx).clone()

            active_len = self.active_block_lens.get(layer_idx)
            if active_len is not None:
                self.active_block_lens[layer_idx] = active_len.index_select(0, beam_idx_cpu).clone()

            encoded_counts = self.encoded_block_counts.get(layer_idx)
            if encoded_counts is not None:
                self.encoded_block_counts[layer_idx] = encoded_counts.index_select(0, beam_idx_cpu).clone()

        if self.adaptive_shared_hidden_enabled:
            self._ash_reorder_static_layout(beam_idx_cpu)
        if self.qbclerp_enabled:
            self._qbclerp_reorder_cache(beam_idx_cpu)
        if self.qbc_enabled:
            self._qbc_reorder_cache(beam_idx_cpu)
        if self.qbi_enabled:
            self._qbi_reorder_cache(beam_idx_cpu)
        if self.storage_device == "cuda":
            self._rebuild_cuda_payload_arenas_from_grouped_chunks(self.logical_chunks_by_batch)
        self._refresh_nlerp_follower_anchors()
        self._refresh_ash_follower_anchors()
        if self._seq_lens is not None:
            self._seq_lens = self._seq_lens.index_select(0, beam_idx_cpu).clone()
            self._seq_len = int(self._seq_lens.max().item())
        self.batch_size = new_batch_size
        self._rekey_codec_state(block_id_map)

    def seq_len(self):
        """Return the stored padded timeline length for the current batch."""
        if self._seq_lens is not None:
            return int(self._seq_lens.max().item())
        return self._seq_len

    def seq_lens(self):
        """Return per-sample stored padded timeline lengths, not packed effective lengths."""
        if self._seq_lens is None:
            return None
        return self._seq_lens.clone()

    def reset(self):
        self.offload_stream.synchronize()
        if getattr(self, "qbclerp_cache", None) is not None and self.qbclerp_cache.compression_stream is not None:
            self.qbclerp_cache.compression_stream.synchronize()
        self.store.clear()
        self.logical_chunks_by_batch.clear()
        self.active_blocks_gpu.clear()
        self.active_block_lens.clear()
        self.encoded_block_counts.clear()
        self._cuda_payload_arenas.clear()
        self._hidden_store_payload_arena_live_bytes = 0
        self._hidden_store_payload_arena_capacity_bytes = 0
        self._hidden_store_payload_arena_exact_alloc_count = 0
        self._hidden_store_payload_arena_exact_alloc_bytes = 0
        self._hidden_store_payload_arena_formula_estimate_count = 0
        self._hidden_store_payload_arena_formula_estimated_bytes = 0
        self._hidden_store_payload_arena_formula_validation_failures = 0
        self._hidden_store_payload_arena_growth_count = 0
        self._hidden_store_decode_flush_chunks_total = 0
        self.batch_size = None
        self._seq_len = 0
        self._seq_lens = None
        self._prefill_prev_layer_hidden = None
        self._prefill_prev_layer_idx = None
        self._prefill_anchor_hiddens.clear()
        self._nlerp_pending_groups.clear()
        self._ash_pending_base_groups.clear()
        self._ash_ready_base_groups.clear()
        self.ash_static_layout = None
        self._ash_prefill_hidden_by_layer.clear()
        self._ash_selected_split_group_indices = tuple()
        self.qbi_cache = None
        self._qbi_prefill_hidden_by_layer.clear()
        self._qbi_input_hidden_bytes = 0
        self._qbi_storage_bytes = 0
        self.qbc_cache = None
        self._qbc_prefill_hidden_by_layer.clear()
        self._qbc_input_hidden_bytes = 0
        self._qbc_storage_bytes = 0
        self.qbclerp_cache = None
        self._qbclerp_input_hidden_bytes = 0
        self._qbclerp_storage_bytes = 0
        self._qbclerp_prefill_compare_by_layer.clear()
        self._qbclerp_runtime_prefill_by_layer.clear()
        self._qbclerp_runtime_sample_tokens_config = 0
        self._qbclerp_runtime_schedule_tokens = 0
        self._qbclerp_runtime_schedule_full_len = 0

        self._ash_static_input_hidden_bytes = 0
        self._ash_static_storage_bytes = 0

        if hasattr(self.codec, "reset"):
            self.codec.reset()

    def cpu_encoded_bytes(self) -> int:
        if self.adaptive_shared_hidden_enabled:
            self._sync_ash_static_storage_counters()
            return int(self._ash_static_storage_bytes)
        if self.qbi_enabled:
            self._sync_qbi_storage_counters()
            return int(self._encoded_output_bytes)
        if self.qbc_enabled:
            self._sync_qbc_storage_counters()
            return int(self._qbc_storage_bytes)
        if self.qbclerp_enabled:
            self._sync_qbclerp_storage_counters()
            return int(self._qbclerp_storage_bytes)
        if self.storage_device == "cuda":
            return int(self._hidden_store_payload_arena_live_bytes)
        total = 0
        for _, chunks in self.store.items():
            for chunk in chunks:
                if hasattr(chunk, "actual_bytes"):
                    total += int(chunk.actual_bytes)
                else:
                    total += chunk.payload.numel() * chunk.payload.element_size()
        return total

    def hidden_store_payload_arena_live_bytes(self) -> int:
        return int(self._hidden_store_payload_arena_live_bytes)

    def hidden_store_compact_chunks_total(self) -> int:
        return int(self._encoded_block_count)

    def hidden_store_active_tail_tokens_total(self) -> int:
        total = 0
        for active_len in self.active_block_lens.values():
            total += int(active_len.sum().item())
        return int(total)

    def hidden_store_payload_arena_capacity_bytes(self) -> int:
        return int(self._hidden_store_payload_arena_capacity_bytes)

    def hidden_store_payload_arena_slack_bytes(self) -> int:
        return max(
            int(self._hidden_store_payload_arena_capacity_bytes)
            - int(self._hidden_store_payload_arena_live_bytes),
            0,
        )

    def hidden_store_payload_arena_slack_ratio(self) -> float:
        live_bytes = max(int(self._hidden_store_payload_arena_live_bytes), 1)
        return float(int(self._hidden_store_payload_arena_capacity_bytes)) / float(live_bytes)

    def gpu_active_tail_live_bytes(self) -> int:
        elem_size = torch.tensor([], dtype=self.config.store_dtype).element_size()
        total = 0
        for layer_idx, active_len in self.active_block_lens.items():
            total += int(active_len.sum().item()) * self.hidden_dim * elem_size
        return total

    def gpu_active_tail_alloc_bytes(self) -> int:
        total = 0
        for _, active_block_gpu in self.active_blocks_gpu.items():
            if active_block_gpu is not None:
                total += active_block_gpu.numel() * active_block_gpu.element_size()
        return total

    def compression_time_seconds(self) -> float:
        return self._event_pairs_time_seconds(self._encode_event_pairs)

    @staticmethod
    def _event_pairs_time_seconds(event_pairs) -> float:
        total_ms = 0.0
        for start_event, end_event in event_pairs:
            end_event.synchronize()
            total_ms += float(start_event.elapsed_time(end_event))
        return total_ms / 1000.0

    def compression_summary(self) -> Dict[str, float]:
        if self.adaptive_shared_hidden_enabled:
            self._sync_ash_static_storage_counters()
        codec_input_bytes = float(self._encoded_input_bytes)
        if self.qbi_enabled:
            self._sync_qbi_storage_counters()
        if self.qbc_enabled:
            self._sync_qbc_storage_counters()
        if self.qbclerp_enabled:
            self._sync_qbclerp_storage_counters()
        codec_output_bytes = float(self._encoded_output_bytes)
        stored_output_bytes = float(self.cpu_encoded_bytes())
        codec_compressed_size_ratio = codec_output_bytes / codec_input_bytes if codec_input_bytes > 0 else 0.0
        logical_block_count = float(self._logical_block_count)
        aliased_block_count = float(self._aliased_block_count)
        codec_profile_summary = {}
        if hasattr(self.codec, "compression_profile_summary"):
            codec_profile_summary = self.codec.compression_profile_summary()
        if self.adaptive_shared_hidden_enabled:
            hidden_input_bytes = float(self._ash_static_input_hidden_bytes)
        elif self.qbi_enabled:
            hidden_input_bytes = float(self._qbi_input_hidden_bytes)
        elif self.qbc_enabled:
            hidden_input_bytes = float(self._qbc_input_hidden_bytes)
        elif self.qbclerp_enabled:
            hidden_input_bytes = float(self._qbclerp_input_hidden_bytes)
        else:
            hidden_input_bytes = float(
                self._logical_block_count
                * self.block_size
                * self.hidden_dim
                * torch.tensor([], dtype=self.config.store_dtype).element_size()
            )
        if getattr(self.config, "num_attention_heads", None) and getattr(self.config, "num_key_value_heads", None):
            num_attention_heads = int(self.config.num_attention_heads)
            num_key_value_heads = int(self.config.num_key_value_heads)
            if self.hidden_dim % num_attention_heads != 0:
                raise RuntimeError(
                    "[HSOffload] hidden_dim must be divisible by num_attention_heads to estimate KV cache bytes: "
                    f"{self.hidden_dim} % {num_attention_heads} != 0."
                )
            head_dim = self.hidden_dim // num_attention_heads
            kv_bytes_per_token_per_layer = (
                2 * num_key_value_heads * head_dim * torch.tensor([], dtype=self.config.store_dtype).element_size()
            )
        else:
            kv_bytes_per_token_per_layer = 2 * self.hidden_dim * torch.tensor([], dtype=self.config.store_dtype).element_size()
        kv_input_bytes = float(self._logical_block_count * self.block_size * kv_bytes_per_token_per_layer)
        hidden_storage_size_ratio = stored_output_bytes / hidden_input_bytes if hidden_input_bytes > 0 else 0.0
        kv_storage_size_ratio = stored_output_bytes / kv_input_bytes if kv_input_bytes > 0 else 0.0
        summary = {
            "compressed_input_bytes": codec_input_bytes,
            "compressed_output_bytes": codec_output_bytes,
            "compressed_block_count": float(self._encoded_block_count),
            "logical_block_count": logical_block_count,
            "hidden_input_bytes": hidden_input_bytes,
            "kv_input_bytes": kv_input_bytes,
            "codec_input_bytes": codec_input_bytes,
            "codec_output_bytes": codec_output_bytes,
            "stored_output_bytes": stored_output_bytes,
            "hidden_store_payload_arena_live_bytes": float(self.hidden_store_payload_arena_live_bytes()),
            "hidden_store_payload_arena_capacity_bytes": float(self.hidden_store_payload_arena_capacity_bytes()),
            "hidden_store_payload_arena_slack_bytes": float(self.hidden_store_payload_arena_slack_bytes()),
            "hidden_store_payload_arena_slack_ratio": float(self.hidden_store_payload_arena_slack_ratio()),
            "hidden_store_payload_arena_exact_alloc_count": float(self._hidden_store_payload_arena_exact_alloc_count),
            "hidden_store_payload_arena_exact_alloc_bytes": float(self._hidden_store_payload_arena_exact_alloc_bytes),
            "hidden_store_payload_arena_formula_estimate_count": float(self._hidden_store_payload_arena_formula_estimate_count),
            "hidden_store_payload_arena_formula_estimated_bytes": float(self._hidden_store_payload_arena_formula_estimated_bytes),
            "hidden_store_payload_arena_formula_validation_failures": float(self._hidden_store_payload_arena_formula_validation_failures),
            "hidden_store_payload_arena_growth_count": float(self._hidden_store_payload_arena_growth_count),
            "hidden_store_compact_chunks_total": float(self.hidden_store_compact_chunks_total()),
            "hidden_store_active_tail_tokens_total": float(self.hidden_store_active_tail_tokens_total()),
            "hidden_store_decode_flush_chunks_total": float(self._hidden_store_decode_flush_chunks_total),
            "qbi_active_fp16_tail_bytes": (
                float(self.gpu_active_tail_live_bytes()) if self.qbi_enabled else 0.0
            ),
            "qbi_active_fp16_tail_tokens": (
                float(self.hidden_store_active_tail_tokens_total()) if self.qbi_enabled else 0.0
            ),
            "qbi_encoded_prefix_tokens": (
                float(self.qbi_cache.seq_len) if self.qbi_cache is not None else 0.0
            ),
            "qbc_active_fp16_tail_bytes": (
                float(self.gpu_active_tail_live_bytes()) if self.qbc_enabled else 0.0
            ),
            "qbc_active_fp16_tail_tokens": (
                float(self.hidden_store_active_tail_tokens_total()) if self.qbc_enabled else 0.0
            ),
            "qbc_encoded_prefix_tokens": (
                float(self.qbc_cache.seq_len) if self.qbc_cache is not None else 0.0
            ),
            "qbclerp_active_fp16_tail_bytes": (
                float(self.gpu_active_tail_live_bytes()) if self.qbclerp_enabled else 0.0
            ),
            "qbclerp_active_fp16_tail_tokens": (
                float(self.hidden_store_active_tail_tokens_total()) if self.qbclerp_enabled else 0.0
            ),
            "qbclerp_encoded_prefix_tokens": (
                float(self.qbclerp_cache.seq_len) if self.qbclerp_cache is not None else 0.0
            ),
            "aliased_block_count": aliased_block_count,
            "aliased_block_ratio": aliased_block_count / logical_block_count if logical_block_count > 0 else 0.0,
            "physical_stored_layer_count": float(len(self._physical_layers_with_storage)),
            "aliased_layer_count": float(len(self._layers_with_alias)),
            "aliased_only_layer_count": float(len(self._layers_with_alias - self._physical_layers_with_storage)),
            "layer_alias_enabled": float(self.layer_alias_enabled),
            "layer_alias_threshold": float(self.layer_alias_threshold) if self.layer_alias_threshold is not None else 0.0,
            # User-facing compression metrics compare HS storage directly against an exact KV cache.
            "compression_ratio": kv_input_bytes / stored_output_bytes if stored_output_bytes > 0 else 0.0,
            "compressed_size_ratio": kv_storage_size_ratio,
            "compression_savings": 1.0 - kv_storage_size_ratio if kv_input_bytes > 0 else 0.0,
            "hidden_storage_ratio": hidden_input_bytes / stored_output_bytes if stored_output_bytes > 0 else 0.0,
            "hidden_storage_size_ratio": hidden_storage_size_ratio,
            "hidden_storage_savings": 1.0 - hidden_storage_size_ratio if hidden_input_bytes > 0 else 0.0,
            "codec_compression_ratio": codec_input_bytes / codec_output_bytes if codec_output_bytes > 0 else 0.0,
            "codec_compressed_size_ratio": codec_compressed_size_ratio,
            "codec_compression_savings": 1.0 - codec_compressed_size_ratio if codec_input_bytes > 0 else 0.0,
        }
        summary.update(codec_profile_summary)
        if self.qbclerp_enabled:
            for profile_key in list(summary.keys()):
                if str(profile_key).startswith("qbc_"):
                    summary.pop(profile_key, None)
        if self.qbc_enabled:
            summary.update(self._qbc_cache_profile_summary())
        if self.qbclerp_enabled:
            summary.update(self._qbclerp_cache_profile_summary())
        return summary

    def layer_alias_summary(self) -> Dict[str, Any]:
        if not self.layer_alias_enabled:
            return {
                "enabled": False,
                "mode": "completed_blocks_only",
            }

        all_layer_ids = sorted(set(self.store.keys()) | self._physical_layers_with_storage | self._layers_with_alias)
        per_layer = []
        for layer_idx in all_layer_ids:
            logical_blocks = int(self._logical_block_count_by_layer.get(layer_idx, 0))
            physical_blocks = int(self._physical_block_count_by_layer.get(layer_idx, 0))
            aliased_blocks = int(self._aliased_block_count_by_layer.get(layer_idx, 0))
            per_layer.append(
                {
                    "layer_idx": int(layer_idx),
                    "logical_block_count": logical_blocks,
                    "physical_block_count": physical_blocks,
                    "aliased_block_count": aliased_blocks,
                    "aliased_block_ratio": float(aliased_blocks / logical_blocks) if logical_blocks > 0 else 0.0,
                }
            )

        return {
            "enabled": True,
            "threshold": float(self.layer_alias_threshold),
            "mode": "completed_blocks_only",
            "physical_stored_layers": sorted(int(x) for x in self._physical_layers_with_storage),
            "aliased_layers": sorted(int(x) for x in self._layers_with_alias),
            "per_layer": per_layer,
        }

    def compression_profile(self) -> Dict[str, float]:
        profile = {
            "compression_time_s": self.compression_time_seconds(),
            "offload_d2h_time_s": self._event_pairs_time_seconds(self._d2h_event_pairs),
            "offload_d2h_bytes": float(self._d2h_copy_bytes),
            "hidden_store_device_cuda": float(self.storage_device == "cuda"),
            "async_hidden_offload_enabled": float(self.async_offload_enabled),
            "async_hidden_compression_enabled": float(self.async_compression_enabled),
            "sync_hidden_offload_count": float(self._sync_offload_count),
            "async_hidden_offload_count": float(self._async_offload_count),
            "sync_hidden_compression_count": float(self._sync_compression_count),
            "async_hidden_compression_count": float(self._async_compression_count),
        }
        profile.update(self.compression_summary())
        return profile

    def reset_profiler(self):
        self._encode_event_pairs.clear()
        self._d2h_event_pairs.clear()
        self._encoded_input_bytes = 0
        self._encoded_output_bytes = 0
        self._encoded_block_count = 0
        self._d2h_copy_bytes = 0
        self._sync_offload_count = 0
        self._async_offload_count = 0
        self._async_compression_count = 0
        self._sync_compression_count = 0
        self._logical_block_count = 0
        self._aliased_block_count = 0
        self._physical_layers_with_storage.clear()
        self._layers_with_alias.clear()
        self._physical_block_count_by_layer.clear()
        self._logical_block_count_by_layer.clear()
        self._aliased_block_count_by_layer.clear()
        self._ash_static_input_hidden_bytes = 0
        self._ash_static_storage_bytes = int(self.ash_static_layout.storage_bytes()) if self.ash_static_layout is not None else 0
        self._sync_ash_static_storage_counters()
        self._qbi_input_hidden_bytes = 0
        self._qbi_storage_bytes = int(self.qbi_cache.storage_bytes()) if self.qbi_cache is not None else 0
        self._sync_qbi_storage_counters()
        self._qbc_input_hidden_bytes = 0
        self._qbc_storage_bytes = int(self.qbc_cache.storage_bytes()) if self.qbc_cache is not None else 0
        self._sync_qbc_storage_counters()
        self._qbclerp_input_hidden_bytes = 0
        self._qbclerp_storage_bytes = (
            int(self.qbclerp_cache.storage_breakdown(tail_bytes=int(self.gpu_active_tail_live_bytes())).get("total", 0))
            if self.qbclerp_cache is not None else 0
        )
        self._sync_qbclerp_storage_counters()
        if hasattr(self.codec, "reset_profile_counters"):
            self.codec.reset_profile_counters()
