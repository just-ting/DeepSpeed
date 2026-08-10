"""Hidden-state storage for the AshCache paper implementation.

Supported codecs are FP16, QBI/QBI-adaptive, and QBCLERP.
"""

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch

from deepspeed.utils import logger
from .codecs import CODEC_REGISTRY
from .qbi import QBI_ADAPTIVE_CODEC_NAME, QBI_CODEC_NAME
from .qbclerp import QBCLERP_CODEC_NAME, qbclerp_layer_ids_csv
from .profiler import enabled as hs_profile_enabled
from .profiler import nvtx_range


CUDA_PAYLOAD_ARENA_ALIGNMENT = 32


@dataclass
class EncodedChunk:
    payload: Optional[torch.Tensor]
    actual_bytes: int
    anchor: Optional[torch.Tensor] = None
    ready_event: Optional[torch.cuda.Event] = None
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
    qbi_cache: Optional[Any] = None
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
        self.block_size = int(config.block_size)
        self.hidden_dim = int(config.hidden_dim)
        self.codec_name = str(config.codec_name).lower()
        self.qbi_adaptive_enabled = self.codec_name == QBI_ADAPTIVE_CODEC_NAME
        self.qbi_enabled = self.codec_name in {QBI_CODEC_NAME, QBI_ADAPTIVE_CODEC_NAME}
        self.qbclerp_enabled = self.codec_name == QBCLERP_CODEC_NAME
        if self.qbclerp_enabled:
            self.block_size = int(getattr(config, "hs_qbclerp_block_tokens", self.block_size) or self.block_size)
        if self.codec_name not in CODEC_REGISTRY:
            raise ValueError(
                f"Unsupported AshCache codec: {self.codec_name}. "
                f"Available: {sorted(CODEC_REGISTRY)}"
            )

        self.async_offload_enabled = bool(getattr(config, "async_store", True))
        self.async_compression_enabled = bool(getattr(config, "async_compression", False))
        self.storage_device = str(getattr(config, "device", "cpu") or "cpu").lower()
        self.max_gen_len = int(getattr(config, "max_gen_len", 0) or 0)
        if self.storage_device not in {"cpu", "cuda"}:
            raise ValueError(f"[HSOffload] Unsupported hidden-store device: {self.storage_device!r}.")
        if self.storage_device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("[HSOffload] hidden-store device='cuda' requires CUDA.")
        if self.async_compression_enabled and not self.async_offload_enabled:
            raise ValueError("[HSOffload] async_compression requires async hidden offload.")
        if (self.qbi_enabled or self.qbclerp_enabled) and self.async_compression_enabled:
            raise ValueError(
                f"[{self.codec_name}] async compression is unsupported by the static paper cache."
            )

        configured_num_layers = getattr(config, "num_layers", None)
        if configured_num_layers is None:
            if self.qbi_enabled or self.qbclerp_enabled:
                raise ValueError(f"[{self.codec_name}] num_layers must be provided.")
            configured_num_layers = 32
        self.num_layers = int(configured_num_layers)

        codec_kwargs = {}
        if self.qbi_enabled:
            stride = getattr(config, "hs_qbi_stride", None)
            if stride is None:
                stride = getattr(config, "qbi_stride", 4)
            codec_kwargs.update(
                stride=int(stride),
                quant_group_size=int(getattr(config, "qbi_quant_group_size", 64)),
            )
            if self.qbi_adaptive_enabled:
                codec_kwargs.update(
                    exact_layer=getattr(config, "qbi_exact_layer", None),
                    exact_layers=getattr(config, "qbi_exact_layers", None),
                    rel_l2_threshold=getattr(config, "qbi_rel_l2_threshold", None),
                )
        elif self.qbclerp_enabled:
            codec_kwargs.update(
                stride=int(getattr(config, "hs_qbclerp_stride", 3)),
                prefix_layers=int(getattr(config, "hs_qbclerp_prefix_layers", 4)),
                quant_group_size=int(getattr(config, "hs_qbclerp_quant_group_size", 32)),
                block_tokens=self.block_size,
            )
        codec_cls = CODEC_REGISTRY[self.codec_name]
        self.codec = codec_cls(self.hidden_dim, self.block_size, self.num_layers, **codec_kwargs)
        logger.info(
            f"[HSOffload] hidden store codec={self.codec_name}, "
            f"num_layers={self.num_layers}, storage_device={self.storage_device}"
        )

        self.store = {}
        self.logical_chunks_by_batch = {}
        self.offload_stream = torch.cuda.Stream()
        self.active_blocks_gpu = {}
        self.active_block_lens = {}
        self.encoded_block_counts = {}
        self.batch_size = None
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
        self._physical_layers_with_storage = set()
        self._physical_block_count_by_layer: Dict[int, int] = {}
        self._logical_block_count_by_layer: Dict[int, int] = {}
        self._hidden_store_payload_arena_live_bytes = 0
        self._hidden_store_payload_arena_capacity_bytes = 0
        self._hidden_store_decode_flush_chunks_total = 0

        self.qbi_cache = None
        self._qbi_prefill_hidden_by_layer: Dict[int, torch.Tensor] = {}
        self._qbi_input_hidden_bytes = 0
        self._qbi_storage_bytes = 0

        self.qbclerp_cache = None
        self._qbclerp_input_hidden_bytes = 0
        self._qbclerp_storage_bytes = 0
        self._qbclerp_prefill_compare_by_layer: Dict[int, torch.Tensor] = {}
        self._qbclerp_runtime_prefill_by_layer: Dict[int, torch.Tensor] = {}
        self._qbclerp_runtime_sample_tokens_config = 0
        self._qbclerp_runtime_schedule_tokens = 0
        self._qbclerp_runtime_schedule_full_len = 0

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
        chunk.source_layer_idx = int(layer_idx)
        chunk.chunk_kind = "encoded"
        chunk.is_alias = False
        self.store[layer_idx].append(chunk)
        self.logical_chunks_by_batch[layer_idx][batch_idx].append(chunk)
        self._logical_block_count += 1
        self._logical_block_count_by_layer[layer_idx] = self._logical_block_count_by_layer.get(layer_idx, 0) + 1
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

    def _resolve_logical_chunk(self, layer_idx: int, chunk: EncodedChunk) -> EncodedChunk:
        if self._chunk_kind(chunk) != "encoded":
            raise RuntimeError(
                f"[HSOffload] unsupported legacy logical chunk in layer {layer_idx}: {self._chunk_kind(chunk)}"
            )
        return chunk

    @staticmethod
    def _env_flag_enabled(name: str, default: str = "1") -> bool:
        raw = os.environ.get(name, default)
        return str(raw).strip().lower() not in ("", "0", "false", "no", "off")

    def _storage_capacity_len(self, seq_len: int) -> int:
        configured = int(self.max_gen_len or 0)
        return max(int(seq_len), configured, int(seq_len) + int(self.block_size))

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
        self, encoded_gpu, layer_idx: int, batch_idx: int, global_block_id: int,
        token_len: Optional[int] = None,
    ) -> EncodedChunk:
        del token_len
        payload = encoded_gpu.payload.contiguous().clone()
        anchor = encoded_gpu.anchor.contiguous().clone() if encoded_gpu.anchor is not None else None
        stored_bytes = int(payload.numel() * payload.element_size())
        if anchor is not None:
            stored_bytes += int(anchor.numel() * anchor.element_size())
        self._hidden_store_payload_arena_live_bytes += stored_bytes
        self._hidden_store_payload_arena_capacity_bytes += stored_bytes
        return EncodedChunk(
            payload=payload,
            actual_bytes=int(encoded_gpu.actual_bytes),
            anchor=anchor,
            batch_idx=int(batch_idx),
            global_block_id=int(global_block_id),
            source_layer_idx=int(layer_idx),
            codec_metadata=getattr(encoded_gpu, "codec_metadata", None),
        )

    def _async_encode_and_store_on_gpu(
        self, chunk_gpu: torch.Tensor, layer_idx: int, batch_idx: int,
        global_block_id: int, token_len: Optional[int] = None,
        ref_chunk: Optional[torch.Tensor] = None, ref_layer_idx: Optional[int] = None,
    ) -> EncodedChunk:
        del ref_chunk, ref_layer_idx
        current_stream = torch.cuda.current_stream()
        self.offload_stream.wait_stream(current_stream)
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        ready_event = torch.cuda.Event()
        with torch.cuda.stream(self.offload_stream):
            start_event.record(self.offload_stream)
            with nvtx_range(f"HS_STORE_ENCODE_ASYNC_GPU_L{int(layer_idx)}"):
                encoded_gpu = self.codec.encode(chunk_gpu, layer_idx, global_block_id)
                stored_chunk = self._clone_encoded_to_gpu_store(
                    encoded_gpu, layer_idx, batch_idx, global_block_id, token_len=token_len
                )
                stored_chunk.ready_event = ready_event
            end_event.record(self.offload_stream)
            ready_event.record(self.offload_stream)
            chunk_gpu.record_stream(self.offload_stream)
            stored_chunk.payload.record_stream(self.offload_stream)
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
        self, chunk_gpu: torch.Tensor, layer_idx: int, global_block_id: int,
        ref_chunk: Optional[torch.Tensor] = None, ref_layer_idx: Optional[int] = None,
    ):
        del ref_chunk, ref_layer_idx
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
            max_seq_len=self._storage_capacity_len(seq_len),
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
            max_seq_len=self._storage_capacity_len(seq_len),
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
        h_gpu = self._normalize_hidden_batch(h_norm_seq)
        batch_size, seq_len, _ = h_gpu.shape
        self._ensure_batch_size(batch_size)
        self._init_layer_state(layer_idx, h_gpu.device, batch_size)
        if self.qbclerp_enabled:
            self._append_prefill_qbclerp(layer_idx, h_gpu)
            return
        if self.qbi_enabled:
            self._append_prefill_qbi(layer_idx, h_gpu)
            return

        num_full_blocks = seq_len // self.block_size
        remainder = seq_len % self.block_size
        for batch_idx in range(batch_size):
            for block_idx in range(num_full_blocks):
                start = block_idx * self.block_size
                end = start + self.block_size
                global_block_id = self._make_codec_block_id(batch_idx, block_idx)
                chunk = self._encode_and_store_chunk(
                    h_gpu[batch_idx, start:end], layer_idx, batch_idx, global_block_id,
                    async_compression=False, token_len=self.block_size,
                )
                self._append_logical_chunk(layer_idx, batch_idx, chunk)
                self.encoded_block_counts[layer_idx][batch_idx] += 1
        if remainder:
            self.active_blocks_gpu[layer_idx][:, :remainder].copy_(
                h_gpu[:, num_full_blocks * self.block_size:], non_blocking=True
            )
            self.active_block_lens[layer_idx].fill_(remainder)
        else:
            self.active_block_lens[layer_idx].zero_()
        if layer_idx == 0:
            self._seq_lens = torch.full((batch_size,), int(seq_len), dtype=torch.long)
            self._seq_len = int(seq_len)

    def append_decode_token(self, layer_idx: int, h_cur_token: torch.Tensor):
        h_gpu = self._normalize_hidden_batch(h_cur_token)
        batch_size, token_count, _ = h_gpu.shape
        self._ensure_batch_size(batch_size)
        if token_count != 1:
            raise ValueError(f"[HSOffload] expected one decode token, got {token_count}.")
        if layer_idx not in self.store:
            raise RuntimeError(f"[HSOffload] layer {layer_idx} was not initialized by prefill.")
        if self.qbclerp_enabled:
            self._append_decode_token_qbclerp(layer_idx, h_gpu)
            return
        if self.qbi_enabled:
            self._append_decode_token_qbi(layer_idx, h_gpu)
            return

        for batch_idx in range(batch_size):
            offset = int(self.active_block_lens[layer_idx][batch_idx].item())
            self.active_blocks_gpu[layer_idx][batch_idx, offset].copy_(h_gpu[batch_idx, 0], non_blocking=True)
            self.active_block_lens[layer_idx][batch_idx] += 1
            if int(self.active_block_lens[layer_idx][batch_idx].item()) == self.block_size:
                self._hidden_store_decode_flush_chunks_total += 1
                local_block_id = int(self.encoded_block_counts[layer_idx][batch_idx].item())
                global_block_id = self._make_codec_block_id(batch_idx, local_block_id)
                chunk_gpu = self.active_blocks_gpu[layer_idx][batch_idx]
                encode_chunk = chunk_gpu.clone() if self.async_compression_enabled else chunk_gpu
                chunk = self._encode_and_store_chunk(
                    encode_chunk, layer_idx, batch_idx, global_block_id,
                    async_compression=self.async_compression_enabled, token_len=self.block_size,
                )
                self._append_logical_chunk(layer_idx, batch_idx, chunk)
                self.encoded_block_counts[layer_idx][batch_idx] += 1
                self.active_block_lens[layer_idx][batch_idx] = 0
        if layer_idx == 0:
            if self._seq_lens is None:
                self._seq_lens = torch.ones(batch_size, dtype=torch.long)
            else:
                self._seq_lens += 1
            self._seq_len = int(self._seq_lens.max().item())

    def has_layer(self, layer_idx: int) -> bool:
        return layer_idx in self.store

    def get_past_hiddens(self, layer_idx: int, *, cache_seqlens: Optional[torch.Tensor] = None):
        if layer_idx not in self.store:
            return None
        visible = (
            cache_seqlens.detach().to(device="cpu", dtype=torch.long).clone()
            if cache_seqlens is not None else None
        )
        if self.qbclerp_enabled:
            if self.qbclerp_cache is None:
                raise RuntimeError("[QBCLERP] cache has not been initialized.")
            encoded_len = int(self.qbclerp_cache.seq_len)
            active = self.active_blocks_gpu.get(layer_idx)
            active_lens = self.active_block_lens.get(layer_idx)
            if visible is None:
                visible = active_lens.detach().to(device="cpu", dtype=torch.long) + encoded_len
            return LayerPastHiddens(
                layer_idx, [[] for _ in range(int(self.batch_size or 0))], active,
                active_lens, visible, qbclerp_cache=self.qbclerp_cache,
            )
        if self.qbi_enabled:
            if self.qbi_cache is None:
                raise RuntimeError("[QBI] cache has not been initialized.")
            encoded_len = int(self.qbi_cache.seq_len)
            if self.qbi_adaptive_enabled:
                active = self.active_blocks_gpu.get(layer_idx)
                active_lens = self.active_block_lens.get(layer_idx)
                if visible is None:
                    visible = active_lens.detach().to(device="cpu", dtype=torch.long) + encoded_len
                return LayerPastHiddens(
                    layer_idx, [[] for _ in range(int(self.batch_size or 0))], active,
                    active_lens, visible, qbi_cache=self.qbi_cache,
                )
            if visible is None:
                visible = self._seq_lens.clone() if self._seq_lens is not None else torch.full(
                    (int(self.batch_size or 0),), encoded_len, dtype=torch.long
                )
            if int(visible.max().item()) != encoded_len:
                raise RuntimeError(
                    f"[QBI] visible length {int(visible.max().item())} != cache length {encoded_len}."
                )
            return LayerPastHiddens(
                layer_idx, [[] for _ in range(int(self.batch_size or 0))], None,
                None, visible, qbi_cache=self.qbi_cache,
            )

        active = self.active_blocks_gpu.get(layer_idx)
        active_lens = self.active_block_lens.get(layer_idx)
        stored_lens = self.encoded_block_counts[layer_idx] * self.block_size + active_lens
        if visible is None:
            visible = stored_lens.detach().to(device="cpu", dtype=torch.long).clone()
        elif visible.shape != stored_lens.shape:
            raise RuntimeError("[HSOffload] cache_seqlens batch layout does not match hidden store.")
        return LayerPastHiddens(
            layer_idx, self._group_encoded_chunks(layer_idx), active, active_lens,
            visible, logical_chunks_by_layer=self.logical_chunks_by_batch,
        )

    def reorder_state(self, beam_idx: torch.LongTensor):
        if self.batch_size is None:
            return
        if beam_idx.dim() != 1:
            raise ValueError(f"[HSOffload] beam_idx must be rank-1, got {tuple(beam_idx.shape)}.")
        beam_idx_cpu = beam_idx.detach().to(dtype=torch.long, device="cpu")
        new_batch_size = int(beam_idx_cpu.numel())
        for layer_idx in list(self.store):
            grouped = self._group_encoded_chunks(layer_idx)
            reordered_grouped = [[] for _ in range(new_batch_size)]
            reordered_flat = []
            for new_batch_idx, old_idx_tensor in enumerate(beam_idx_cpu):
                old_batch_idx = int(old_idx_tensor.item())
                for chunk in grouped[old_batch_idx]:
                    local_id = self._local_block_id_from_global(chunk.global_block_id)
                    reordered = EncodedChunk(
                        payload=chunk.payload, actual_bytes=chunk.actual_bytes,
                        anchor=chunk.anchor, ready_event=chunk.ready_event,
                        batch_idx=new_batch_idx,
                        global_block_id=self._make_codec_block_id(new_batch_idx, local_id),
                        source_layer_idx=layer_idx,
                        codec_metadata=chunk.codec_metadata,
                    )
                    reordered_grouped[new_batch_idx].append(reordered)
                    reordered_flat.append(reordered)
            self.store[layer_idx] = reordered_flat
            self.logical_chunks_by_batch[layer_idx] = reordered_grouped
            if self.active_blocks_gpu.get(layer_idx) is not None:
                device_idx = beam_idx_cpu.to(self.active_blocks_gpu[layer_idx].device)
                self.active_blocks_gpu[layer_idx] = self.active_blocks_gpu[layer_idx].index_select(0, device_idx).clone()
            if self.active_block_lens.get(layer_idx) is not None:
                self.active_block_lens[layer_idx] = self.active_block_lens[layer_idx].index_select(0, beam_idx_cpu).clone()
            if self.encoded_block_counts.get(layer_idx) is not None:
                self.encoded_block_counts[layer_idx] = self.encoded_block_counts[layer_idx].index_select(0, beam_idx_cpu).clone()
        if self.qbclerp_enabled:
            self._qbclerp_reorder_cache(beam_idx_cpu)
        if self.qbi_enabled:
            self._qbi_reorder_cache(beam_idx_cpu)
        if self._seq_lens is not None:
            self._seq_lens = self._seq_lens.index_select(0, beam_idx_cpu).clone()
            self._seq_len = int(self._seq_lens.max().item())
        self.batch_size = new_batch_size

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
        if self.qbclerp_cache is not None:
            self.qbclerp_cache.wait_all_pending()
            if self.qbclerp_cache.compression_stream is not None:
                self.qbclerp_cache.compression_stream.synchronize()
        self.store.clear()
        self.logical_chunks_by_batch.clear()
        self.active_blocks_gpu.clear()
        self.active_block_lens.clear()
        self.encoded_block_counts.clear()
        self.batch_size = None
        self._seq_len = 0
        self._seq_lens = None
        self._hidden_store_payload_arena_live_bytes = 0
        self._hidden_store_payload_arena_capacity_bytes = 0
        self._hidden_store_decode_flush_chunks_total = 0
        self.qbi_cache = None
        self._qbi_prefill_hidden_by_layer.clear()
        self._qbi_input_hidden_bytes = 0
        self._qbi_storage_bytes = 0
        self.qbclerp_cache = None
        self._qbclerp_input_hidden_bytes = 0
        self._qbclerp_storage_bytes = 0
        self._qbclerp_prefill_compare_by_layer.clear()
        self._qbclerp_runtime_prefill_by_layer.clear()
        self._qbclerp_runtime_sample_tokens_config = 0
        self._qbclerp_runtime_schedule_tokens = 0
        self._qbclerp_runtime_schedule_full_len = 0
        if hasattr(self.codec, "reset"):
            self.codec.reset()

    def cpu_encoded_bytes(self) -> int:
        if self.qbi_enabled:
            self._sync_qbi_storage_counters()
            return int(self._encoded_output_bytes)
        if self.qbclerp_enabled:
            self._sync_qbclerp_storage_counters()
            return int(self._qbclerp_storage_bytes)
        if self.storage_device == "cuda":
            return int(self._hidden_store_payload_arena_live_bytes)
        return sum(int(chunk.actual_bytes) for chunks in self.store.values() for chunk in chunks)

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
        if self.qbi_enabled:
            self._sync_qbi_storage_counters()
        if self.qbclerp_enabled:
            self._sync_qbclerp_storage_counters()
        codec_input_bytes = float(self._encoded_input_bytes)
        codec_output_bytes = float(self._encoded_output_bytes)
        stored_output_bytes = float(self.cpu_encoded_bytes())
        if self.qbi_enabled:
            hidden_input_bytes = float(self._qbi_input_hidden_bytes)
        elif self.qbclerp_enabled:
            hidden_input_bytes = float(self._qbclerp_input_hidden_bytes)
        else:
            hidden_input_bytes = codec_input_bytes
        elem_size = torch.tensor([], dtype=self.config.store_dtype).element_size()
        if getattr(self.config, "num_attention_heads", None) and getattr(self.config, "num_key_value_heads", None):
            head_dim = self.hidden_dim // int(self.config.num_attention_heads)
            kv_bytes_per_token_layer = 2 * int(self.config.num_key_value_heads) * head_dim * elem_size
        else:
            kv_bytes_per_token_layer = 2 * self.hidden_dim * elem_size
        kv_input_bytes = float(self._logical_block_count * self.block_size * kv_bytes_per_token_layer)
        summary = {
            "compressed_input_bytes": codec_input_bytes,
            "compressed_output_bytes": codec_output_bytes,
            "compressed_block_count": float(self._encoded_block_count),
            "logical_block_count": float(self._logical_block_count),
            "hidden_input_bytes": hidden_input_bytes,
            "kv_input_bytes": kv_input_bytes,
            "codec_input_bytes": codec_input_bytes,
            "codec_output_bytes": codec_output_bytes,
            "stored_output_bytes": stored_output_bytes,
            "hidden_store_payload_arena_live_bytes": float(self.hidden_store_payload_arena_live_bytes()),
            "hidden_store_payload_arena_capacity_bytes": float(self.hidden_store_payload_arena_capacity_bytes()),
            "hidden_store_compact_chunks_total": float(self.hidden_store_compact_chunks_total()),
            "hidden_store_active_tail_tokens_total": float(self.hidden_store_active_tail_tokens_total()),
            "hidden_store_decode_flush_chunks_total": float(self._hidden_store_decode_flush_chunks_total),
            "qbi_active_fp16_tail_bytes": float(self.gpu_active_tail_live_bytes()) if self.qbi_enabled else 0.0,
            "qbi_encoded_prefix_tokens": float(self.qbi_cache.seq_len) if self.qbi_cache is not None else 0.0,
            "qbclerp_active_fp16_tail_bytes": float(self.gpu_active_tail_live_bytes()) if self.qbclerp_enabled else 0.0,
            "qbclerp_encoded_prefix_tokens": float(self.qbclerp_cache.seq_len) if self.qbclerp_cache is not None else 0.0,
            "physical_stored_layer_count": float(len(self._physical_layers_with_storage)),
            "compression_ratio": kv_input_bytes / stored_output_bytes if stored_output_bytes > 0 else 0.0,
            "compressed_size_ratio": stored_output_bytes / kv_input_bytes if kv_input_bytes > 0 else 0.0,
            "hidden_storage_ratio": hidden_input_bytes / stored_output_bytes if stored_output_bytes > 0 else 0.0,
            "codec_compression_ratio": codec_input_bytes / codec_output_bytes if codec_output_bytes > 0 else 0.0,
        }
        if hasattr(self.codec, "compression_profile_summary"):
            summary.update(self.codec.compression_profile_summary())
        if self.qbclerp_enabled:
            summary.update(self._qbclerp_cache_profile_summary())
        return summary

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
        self._physical_layers_with_storage.clear()
        self._physical_block_count_by_layer.clear()
        self._logical_block_count_by_layer.clear()
        self._hidden_store_decode_flush_chunks_total = 0
        self._qbi_input_hidden_bytes = 0
        self._qbi_storage_bytes = int(self.qbi_cache.storage_bytes()) if self.qbi_cache is not None else 0
        self._sync_qbi_storage_counters()
        self._qbclerp_input_hidden_bytes = 0
        self._qbclerp_storage_bytes = (
            int(self.qbclerp_cache.storage_breakdown(tail_bytes=int(self.gpu_active_tail_live_bytes())).get("total", 0))
            if self.qbclerp_cache is not None else 0
        )
        self._sync_qbclerp_storage_counters()
        if hasattr(self.codec, "reset_profile_counters"):
            self.codec.reset_profile_counters()
