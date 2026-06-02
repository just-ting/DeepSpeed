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
from .codecs import CODEC_REGISTRY
from .profiler import enabled as hs_profile_enabled
from .profiler import nvtx_range

CUDA_PAYLOAD_ARENA_ALIGNMENT = 32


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


@dataclass
class LayerPastHiddens:
    layer_idx: int
    encoded_chunks_by_batch: List[List[EncodedChunk]]
    active_blocks_gpu: Optional[torch.Tensor]
    active_block_lens: Optional[torch.Tensor]
    past_lens: torch.Tensor
    logical_chunks_by_layer: Optional[Dict[int, List[List[EncodedChunk]]]] = None

    @property
    def batch_size(self) -> int:
        return len(self.encoded_chunks_by_batch)

    @property
    def max_past_len(self) -> int:
        return int(self.past_lens.max().item()) if self.past_lens.numel() > 0 else 0

class CPUHiddenStore:
    def __init__(self, config):
        self.config = config
        self.block_size = config.block_size
        self.hidden_dim = config.hidden_dim
        self.codec_name = config.codec_name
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

        # Initialize Codec
        if self.codec_name not in CODEC_REGISTRY:
            raise ValueError(f"Unknown codec: {self.codec_name}. Available: {list(CODEC_REGISTRY.keys())}")
        codec_cls = CODEC_REGISTRY[self.codec_name]
        codec_kwargs = {}
        configured_outlier_k = getattr(config, "outlier_k", None)
        if configured_outlier_k is not None:
            if "outlier_k" in inspect.signature(codec_cls).parameters:
                codec_kwargs["outlier_k"] = int(configured_outlier_k)
            else:
                logger.info(
                    f"[HSOffload] Ignoring outlier_k={configured_outlier_k} for codec {self.codec_name}; "
                    "the codec constructor does not accept outlier_k."
                )
        configured_group_size = getattr(config, "quant_group_size", None)
        if configured_group_size is not None:
            if "group_size" in inspect.signature(codec_cls).parameters:
                codec_kwargs["group_size"] = int(configured_group_size)
            else:
                logger.info(
                    f"[HSOffload] Ignoring quant_group_size={configured_group_size} for codec {self.codec_name}; "
                    "the codec constructor does not accept group_size."
                )
        configured_num_layers = getattr(config, "num_layers", None)
        if configured_num_layers is None:
            logger.warning(
                "[HSOffload] num_layers was not provided in HSOffloadConfig; "
                "falling back to codec num_layers=32. Prefer wiring model.config.num_hidden_layers."
            )
            configured_num_layers = 32
        self.num_layers = int(configured_num_layers)
        self.codec = codec_cls(self.hidden_dim, self.block_size, self.num_layers, **codec_kwargs)
        self.outlier_k = codec_kwargs.get("outlier_k", None)
        outlier_msg = f", outlier_k={self.outlier_k}" if self.outlier_k is not None else ""
        alias_msg = (
            f", layer_alias_threshold={self.layer_alias_threshold:.6f}"
            if self.layer_alias_enabled and self.layer_alias_threshold is not None
            else ""
        )
        logger.info(
            f"[HSOffload] CPUHiddenStore initialized with codec: {self.codec_name}, "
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
    ) -> EncodedChunk:
        current_stream = torch.cuda.current_stream()
        self.offload_stream.wait_stream(current_stream)

        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        ready_event = torch.cuda.Event()
        with torch.cuda.stream(self.offload_stream):
            start_event.record(self.offload_stream)

            with nvtx_range(f"HS_STORE_ENCODE_ASYNC_GPU_L{int(layer_idx)}"):
                encoded_gpu = self.codec.encode(chunk_gpu, layer_idx, global_block_id)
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
        )

    def _encode_with_profiling(self, chunk_gpu: torch.Tensor, layer_idx: int, global_block_id: int):
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        stream = torch.cuda.current_stream()
        start_event.record(stream)
        encoded_gpu = self.codec.encode(chunk_gpu, layer_idx, global_block_id)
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
                encoded_gpu = self.codec.encode(chunk_gpu, layer_idx, global_block_id)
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
        )

    def _encode_and_store_chunk(
        self,
        chunk_gpu: torch.Tensor,
        layer_idx: int,
        batch_idx: int,
        global_block_id: int,
        async_compression: bool = False,
        token_len: Optional[int] = None,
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
                )

            self._sync_compression_count += 1
            encoded_gpu = self._encode_with_profiling(chunk_gpu, layer_idx, global_block_id)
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
            )

        self._sync_compression_count += 1
        encoded_gpu = self._encode_with_profiling(chunk_gpu, layer_idx, global_block_id)
        if self.async_offload_enabled:
            self._async_offload_count += 1
            return self._async_copy_encoded_to_cpu(encoded_gpu, layer_idx, batch_idx, global_block_id)

        self._sync_offload_count += 1
        return self._sync_copy_encoded_to_cpu(encoded_gpu, layer_idx, batch_idx, global_block_id)
    
    def append_prefill(self, layer_idx: int, h_norm_seq: torch.Tensor):
        """
        Prefill stage: encode in GPU and async D2H 
        """
        h_gpu = self._normalize_hidden_batch(h_norm_seq)
        batch_size, seq_len, _ = h_gpu.shape
        self._ensure_batch_size(batch_size)
        self._init_layer_state(layer_idx, h_gpu.device, batch_size)
        prev_layer_hidden = None
        if self._prefill_prev_layer_idx is not None and int(self._prefill_prev_layer_idx) == int(layer_idx) - 1:
            prev_layer_hidden = self._prefill_prev_layer_hidden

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
                will_alias = self._should_alias_block(layer_idx, batch_idx, local_block_id, chunk_gpu, reference_block)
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
                reference_block = self.active_blocks_gpu[layer_idx - 1][batch_idx] if layer_idx > 0 else None
                if self._should_alias_block(layer_idx, batch_idx, local_block_id, chunk_gpu, reference_block):
                    logical_chunk = self._make_alias_chunk(
                        batch_idx=batch_idx,
                        global_block_id=global_block_id,
                        source_layer_idx=layer_idx - 1,
                    )
                else:
                    encode_chunk = chunk_gpu.clone() if self.async_compression_enabled else chunk_gpu
                    logical_chunk = self._encode_and_store_chunk(
                        chunk_gpu=encode_chunk,
                        layer_idx=layer_idx,
                        batch_idx=batch_idx,
                        global_block_id=global_block_id,
                        async_compression=self.async_compression_enabled,
                        token_len=int(chunk_gpu.size(0)),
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

    def get_past_hiddens(self, layer_idx: int):
        """
        Return pinned CPU Tensors that will be sent back to GPU.
        """
        if layer_idx not in self.store:
            return None

        active_block_gpu = self.active_blocks_gpu.get(layer_idx)
        active_len = self.active_block_lens.get(layer_idx)
        past_lens = self.encoded_block_counts[layer_idx] * self.block_size + active_len
        if self._seq_lens is not None:
            expected_seq_lens = self._seq_lens.to(dtype=past_lens.dtype, device=past_lens.device)
            if past_lens.shape != expected_seq_lens.shape:
                raise RuntimeError(
                    "[HSOffload] Layer hidden-store batch layout is inconsistent with the runtime sequence lengths: "
                    f"layer {layer_idx} has shape {tuple(past_lens.shape)}, expected {tuple(expected_seq_lens.shape)}."
                )
            seq_len_delta = expected_seq_lens - past_lens
            if torch.any(seq_len_delta < 0) or torch.any(seq_len_delta > 1):
                raise RuntimeError(
                    "[HSOffload] Layer hidden-store stored padded lengths drifted beyond the allowed decode-step window: "
                    "the current backend follows the shared HF padded timeline and does not support packed effective-length decode. "
                    f"layer {layer_idx} has {past_lens.tolist()}, runtime seq_lens are {expected_seq_lens.tolist()}."
                )

        return LayerPastHiddens(
            layer_idx=layer_idx,
            encoded_chunks_by_batch=self._group_encoded_chunks(layer_idx),
            active_blocks_gpu=active_block_gpu,
            active_block_lens=active_len,
            past_lens=past_lens.clone(),
            logical_chunks_by_layer=self.logical_chunks_by_batch,
        )

    def reorder_state(self, beam_idx: torch.LongTensor):
        if self.batch_size is None:
            return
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

        if self.storage_device == "cuda":
            self._rebuild_cuda_payload_arenas_from_grouped_chunks(self.logical_chunks_by_batch)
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

        if hasattr(self.codec, "reset"):
            self.codec.reset()

    def cpu_encoded_bytes(self) -> int:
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
        codec_input_bytes = float(self._encoded_input_bytes)
        codec_output_bytes = float(self._encoded_output_bytes)
        stored_output_bytes = float(self.cpu_encoded_bytes())
        codec_compressed_size_ratio = codec_output_bytes / codec_input_bytes if codec_input_bytes > 0 else 0.0
        logical_block_count = float(self._logical_block_count)
        aliased_block_count = float(self._aliased_block_count)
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
        return {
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
