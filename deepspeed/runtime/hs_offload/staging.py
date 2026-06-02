import torch
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple
from deepspeed.accelerator import get_accelerator
from .hidden_store import LayerPastHiddens
from .profiler import enabled as hs_profile_enabled
from .profiler import nvtx_range


@dataclass
class StageSlot:
    buffer: torch.Tensor
    ready_event: torch.cuda.Event
    active_tail_buffer: Optional[torch.Tensor] = None

    def numel(self) -> int:
        total = self.buffer.numel()
        if self.active_tail_buffer is not None:
            total += self.active_tail_buffer.numel()
        return total

    def element_size(self) -> int:
        return self.buffer.element_size()

@dataclass
class StagedCompressedChunk:
    batch_idx: int
    token_start: int
    token_len: int
    payload: torch.Tensor
    actual_bytes: int
    anchor: Optional[torch.Tensor] = None
    requested_layer_idx: int = 0
    source_layer_idx: int = 0
    global_block_id: int = 0
    chunk_kind: str = "encoded"
    payload_arena: Optional[torch.Tensor] = None
    payload_offset: int = 0
    payload_owner_key: Optional[object] = None

@dataclass
class CompressedPastView:
    layer_idx: int
    chunks_by_batch: List[List[StagedCompressedChunk]]
    active_tail_gpu: Optional[torch.Tensor]
    active_tail_lens: Optional[torch.Tensor]
    past_lens: torch.Tensor
    codec_name: str
    block_size: int
    hidden_dim: int
    group_size: Optional[int] = None
    outlier_k: Optional[int] = None
    payloads_by_batch: Optional[List[torch.Tensor]] = None
    token_starts_by_batch: Optional[List[torch.Tensor]] = None
    token_lens_by_batch: Optional[List[torch.Tensor]] = None
    encoded_lens_by_batch: Optional[List[int]] = None

    @property
    def max_past_len(self) -> int:
        return int(self.past_lens.max().item()) if self.past_lens.numel() > 0 else 0

    @property
    def encoded_chunk_count(self) -> int:
        return sum(len(chunks) for chunks in self.chunks_by_batch)

@dataclass
class StagedRestore:
    layer_idx: int
    slot_idx: int
    restored_hidden: Optional[torch.Tensor]
    past_lens: torch.Tensor
    compressed_past: Optional[CompressedPastView] = None

    @property
    def max_past_len(self) -> int:
        return int(self.past_lens.max().item()) if self.past_lens.numel() > 0 else 0

class GPUStageManager:
    def __init__(self, config):
        self.config = config
        self.device = get_accelerator().current_device_name()

        # Async staging
        self.restore_stream = torch.cuda.Stream()

        max_len = self.config.max_gen_len
        hidden_dim = self.config.hidden_dim
        num_slots = getattr(self.config, "stage_slots", 2)

        self.max_len = max_len
        self.hidden_dim = hidden_dim
        self.num_slots = num_slots
        self.slots: List[StageSlot] = []
        self.slot_batch_size = None
        self.current_slot_idx = 0
        self.compressed_staging = bool(getattr(self.config, "compressed_staging", True))
        self._decode_event_pairs = []
        self._restore_event_pairs = []
        self._h2d_event_pairs = []
        self._slot_copy_event_pairs = []
        self._active_tail_copy_event_pairs = []
        self._zero_event_pairs = []
        self._compute_wait_event_pairs = []
        self._decoded_block_count = 0
        self._restore_call_count = 0
        self._restored_token_count = 0
        self._compressed_view_count = 0
        self._compressed_view_chunk_count = 0
        self._compressed_view_payload_bytes = 0
        self._compressed_view_active_tail_tokens = 0
        self._compressed_only_restore_count = 0
        self._full_hidden_restore_count = 0
        self._full_hidden_decode_block_count = 0
        self._compressed_payload_h2d_bytes = 0
        self._active_tail_copy_bytes = 0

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

    def _ensure_slots(self, batch_size: int):
        if self.slot_batch_size == batch_size and len(self.slots) == self.num_slots:
            return

        self.slots = [
            StageSlot(
                buffer=torch.empty(
                    (batch_size, self.max_len, self.hidden_dim),
                    dtype=self.config.store_dtype,
                    device=self.device,
                ),
                ready_event=torch.cuda.Event(),
                active_tail_buffer=torch.empty(
                    (batch_size, self.config.block_size, self.hidden_dim),
                    dtype=self.config.store_dtype,
                    device=self.device,
                ),
            )
            for _ in range(self.num_slots)
        ]
        self.slot_batch_size = batch_size
        self.current_slot_idx = 0

    @staticmethod
    def _chunk_kind(chunk) -> str:
        kind = getattr(chunk, "chunk_kind", None)
        if kind:
            return str(kind)
        return "alias" if getattr(chunk, "is_alias", False) else "encoded"

    @staticmethod
    def _local_block_id_from_global(global_block_id: int) -> int:
        return int(global_block_id) & 0xFFFFFFFF

    @staticmethod
    def _logical_chunk_for(
        logical_chunks_by_layer: Optional[Dict[int, List[List]]],
        layer_idx: int,
        batch_idx: int,
        local_block_id: int,
    ):
        if logical_chunks_by_layer is None:
            return None
        grouped = logical_chunks_by_layer.get(int(layer_idx))
        if grouped is None or int(batch_idx) >= len(grouped):
            return None
        batch_chunks = grouped[int(batch_idx)]
        if int(local_block_id) < 0 or int(local_block_id) >= len(batch_chunks):
            return None
        return batch_chunks[int(local_block_id)]

    @staticmethod
    def _tensor_nbytes(tensor: Optional[torch.Tensor]) -> int:
        if tensor is None:
            return 0
        return int(tensor.numel() * tensor.element_size())

    def _build_cached_metadata_for_batch(
        self,
        batch_chunks: List[StagedCompressedChunk],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        empty_payload_dtype = batch_chunks[0].payload.dtype if batch_chunks else torch.uint8
        empty_payload = torch.empty((0,), device=self.device, dtype=empty_payload_dtype)
        empty_tokens = torch.empty((0,), device=self.device, dtype=torch.int32)

        if not batch_chunks:
            return empty_payload, empty_tokens, empty_tokens.clone(), 0

        token_starts = torch.tensor(
            [int(chunk.token_start) for chunk in batch_chunks],
            device=self.device,
            dtype=torch.int32,
        )
        token_lens = torch.tensor(
            [int(chunk.token_len) for chunk in batch_chunks],
            device=self.device,
            dtype=torch.int32,
        )
        encoded_len = int((token_starts + token_lens).max().item()) if token_starts.numel() > 0 else 0

        payload_lens = [int(chunk.payload.numel()) for chunk in batch_chunks]
        if len(set(payload_lens)) != 1:
            return empty_payload, token_starts, token_lens, encoded_len

        payloads = torch.stack(
            [chunk.payload.contiguous() for chunk in batch_chunks],
            dim=0,
        ).contiguous()
        return payloads, token_starts, token_lens, encoded_len

    def _encoded_chunk_token_len(self) -> int:
        token_len = int(getattr(self.config, "block_size", 0) or 0)
        if token_len <= 0:
            raise RuntimeError(
                "[HSOffload] compressed restore requires a positive block_size to recover encoded token spans."
            )
        return token_len

    def _restore_encoded_chunk_with_compressed_view(
        self,
        chunk,
        fallback_layer_idx: int,
        batch_idx: int,
        token_start: int,
        codec,
        decode_hidden: bool = True,
    ) -> Tuple[Optional[torch.Tensor], Optional[StagedCompressedChunk]]:
        payload_gpu, anchor_gpu = self._stage_encoded_payload_to_gpu(
            chunk,
            fallback_layer_idx,
        )
        chunk_id = getattr(chunk, "global_block_id", "na")
        decode_layer_idx = int(getattr(chunk, "source_layer_idx", fallback_layer_idx))
        decoded = None
        token_len = self._encoded_chunk_token_len()

        if decode_hidden:
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record(self.restore_stream)

            with nvtx_range(f"HS_RESTORE_DECODE_L{int(fallback_layer_idx)}_C{chunk_id}"):
                decoded = codec.decode(payload_gpu, anchor_gpu, decode_layer_idx, chunk.global_block_id)

            end_event.record(self.restore_stream)
            self._decode_event_pairs.append((start_event, end_event))
            self._decoded_block_count += 1
            self._full_hidden_decode_block_count += 1
            token_len = int(decoded.size(0))

        compressed_chunk = None
        if self.compressed_staging:
            compressed_chunk = StagedCompressedChunk(
                batch_idx=int(batch_idx),
                token_start=int(token_start),
                token_len=int(token_len),
                payload=payload_gpu,
                actual_bytes=int(getattr(chunk, "actual_bytes", payload_gpu.numel())),
                anchor=anchor_gpu,
                requested_layer_idx=int(fallback_layer_idx),
                source_layer_idx=int(getattr(chunk, "source_layer_idx", fallback_layer_idx)),
                global_block_id=int(chunk.global_block_id),
                chunk_kind=self._chunk_kind(chunk),
                payload_arena=getattr(chunk, "payload_arena", None),
                payload_offset=int(getattr(chunk, "payload_offset", 0) or 0),
                payload_owner_key=getattr(chunk, "payload_owner_key", None),
            )
            self._compressed_view_chunk_count += 1
            self._compressed_view_payload_bytes += int(payload_gpu.numel() * payload_gpu.element_size())
            if anchor_gpu is not None:
                self._compressed_view_payload_bytes += int(anchor_gpu.numel() * anchor_gpu.element_size())

        return decoded, compressed_chunk
    
    def _stage_encoded_payload_to_gpu(self, chunk, fallback_layer_idx: int):
        chunk_id = getattr(chunk, "global_block_id", "na")

        if hasattr(chunk, "ready_event") and chunk.ready_event is not None:
            self.restore_stream.wait_event(chunk.ready_event)

        if chunk.payload.is_cuda:
            payload_gpu = chunk.payload
            anchor_gpu = chunk.anchor if (chunk.anchor is not None and chunk.anchor.is_cuda) else None
            if chunk.anchor is not None and anchor_gpu is None:
                anchor_gpu = chunk.anchor.to(self.device, non_blocking=True)
                self._compressed_payload_h2d_bytes += self._tensor_nbytes(anchor_gpu)
            return payload_gpu, anchor_gpu

        h2d_events = self._timing_pair()
        self._record_start(h2d_events, self.restore_stream)

        with nvtx_range(f"HS_RESTORE_H2D_L{int(fallback_layer_idx)}_C{chunk_id}"):
            payload_gpu = chunk.payload.to(self.device, non_blocking=True)
            anchor_gpu = (
                chunk.anchor.to(self.device, non_blocking=True)
                if chunk.anchor is not None
                else None
            )
            self._compressed_payload_h2d_bytes += self._tensor_nbytes(payload_gpu)
            self._compressed_payload_h2d_bytes += self._tensor_nbytes(anchor_gpu)

        self._record_end(h2d_events, self.restore_stream, self._h2d_event_pairs)

        return payload_gpu, anchor_gpu


    def _restore_encoded_chunk(self, chunk, fallback_layer_idx: int, codec) -> torch.Tensor:
        payload_gpu, anchor_gpu = self._stage_encoded_payload_to_gpu(
            chunk,
            fallback_layer_idx,
        )

        chunk_id = getattr(chunk, "global_block_id", "na")

        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record(self.restore_stream)

        decode_layer_idx = int(getattr(chunk, "source_layer_idx", fallback_layer_idx))

        with nvtx_range(f"HS_RESTORE_DECODE_L{int(fallback_layer_idx)}_C{chunk_id}"):
            decoded = codec.decode(
                payload_gpu,
                anchor_gpu,
                decode_layer_idx,
                chunk.global_block_id,
            )

        end_event.record(self.restore_stream)
        self._decode_event_pairs.append((start_event, end_event))
        self._decoded_block_count += 1

        return decoded

    def _restore_logical_chunk(
        self,
        chunk,
        layer_idx: int,
        batch_idx: int,
        local_block_id: int,
        logical_chunks_by_layer: Optional[Dict[int, List[List]]],
        codec,
        visiting: Optional[Set[Tuple[int, int, int]]] = None,
    ) -> torch.Tensor:
        visit_key = (int(layer_idx), int(batch_idx), int(local_block_id))
        if visiting is None:
            visiting = set()
        if visit_key in visiting:
            raise RuntimeError(f"[HSOffload] Detected restore cycle while resolving hidden chunk {visit_key}.")
        visiting.add(visit_key)
        try:
            chunk_kind = self._chunk_kind(chunk)
            if chunk_kind == "encoded":
                return self._restore_encoded_chunk(chunk, fallback_layer_idx=layer_idx, codec=codec)
            if chunk_kind == "alias":
                source_layer_idx = getattr(chunk, "source_layer_idx", None)
                if source_layer_idx is None:
                    raise RuntimeError(f"[HSOffload] Alias chunk for layer {layer_idx} is missing source_layer_idx metadata.")
                source_chunk = self._logical_chunk_for(logical_chunks_by_layer, int(source_layer_idx), batch_idx, local_block_id)
                if source_chunk is None:
                    raise RuntimeError(
                        "[HSOffload] Alias source chunk is missing from logical metadata: "
                        f"target_layer={layer_idx}, source_layer={source_layer_idx}, batch={batch_idx}, block={local_block_id}."
                    )
                return self._restore_logical_chunk(
                    chunk=source_chunk,
                    layer_idx=int(source_layer_idx),
                    batch_idx=batch_idx,
                    local_block_id=local_block_id,
                    logical_chunks_by_layer=logical_chunks_by_layer,
                    codec=codec,
                    visiting=visiting,
                )
            raise RuntimeError(f"[HSOffload] Unsupported hidden chunk kind during restore: {chunk_kind!r}.")
        finally:
            visiting.remove(visit_key)

    def _restore_logical_chunk_with_compressed_view(
        self,
        chunk,
        layer_idx: int,
        batch_idx: int,
        local_block_id: int,
        token_start: int,
        logical_chunks_by_layer: Optional[Dict[int, List[List]]],
        codec,
        decode_hidden: bool = True,
        visiting: Optional[Set[Tuple[int, int, int]]] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[StagedCompressedChunk]]:
        visit_key = (int(layer_idx), int(batch_idx), int(local_block_id))
        if visiting is None:
            visiting = set()
        if visit_key in visiting:
            raise RuntimeError(
                f"[HSOffload] Detected restore cycle while resolving hidden chunk {visit_key}."
            )

        visiting.add(visit_key)
        try:
            chunk_kind = self._chunk_kind(chunk)

            if chunk_kind == "encoded":
                return self._restore_encoded_chunk_with_compressed_view(
                    chunk=chunk,
                    fallback_layer_idx=layer_idx,
                    batch_idx=batch_idx,
                    token_start=token_start,
                    codec=codec,
                    decode_hidden=decode_hidden,
                )

            if chunk_kind == "alias":
                source_layer_idx = getattr(chunk, "source_layer_idx", None)
                if source_layer_idx is None:
                    raise RuntimeError(
                        f"[HSOffload] Alias chunk for layer {layer_idx} is missing source_layer_idx metadata."
                    )

                source_chunk = self._logical_chunk_for(
                    logical_chunks_by_layer,
                    int(source_layer_idx),
                    batch_idx,
                    local_block_id,
                )
                if source_chunk is None:
                    raise RuntimeError(
                        "[HSOffload] Alias source chunk is missing from logical metadata: "
                        f"target_layer={layer_idx}, source_layer={source_layer_idx}, "
                        f"batch={batch_idx}, block={local_block_id}."
                    )

                decoded, compressed_chunk = self._restore_logical_chunk_with_compressed_view(
                    chunk=source_chunk,
                    layer_idx=int(source_layer_idx),
                    batch_idx=batch_idx,
                    local_block_id=local_block_id,
                    token_start=token_start,
                    logical_chunks_by_layer=logical_chunks_by_layer,
                    codec=codec,
                    decode_hidden=decode_hidden,
                    visiting=visiting,
                )

                if compressed_chunk is not None:
                    compressed_chunk.requested_layer_idx = int(layer_idx)
                    compressed_chunk.chunk_kind = "alias"

                return decoded, compressed_chunk

            raise RuntimeError(
                f"[HSOffload] Unsupported hidden chunk kind during restore: {chunk_kind!r}."
            )
        finally:
            visiting.remove(visit_key)

    def async_restore_and_decode(self, past_hiddens: LayerPastHiddens, codec, decode_hidden: bool = True):
        batch_size = past_hiddens.batch_size
        if past_hiddens.past_lens.numel() != batch_size:
            raise ValueError(
                f"[HSOffload] past_lens batch mismatch in staging restore. Expected {batch_size}, got {past_hiddens.past_lens.numel()}."
            )
        if not decode_hidden and not self.compressed_staging:
            raise RuntimeError(
                "[HSOffload] decode_hidden=False requires compressed_staging=True so compressed_past can be built."
            )
        self._ensure_slots(batch_size)
        slot_idx = self.current_slot_idx % len(self.slots)
        self.current_slot_idx += 1
        slot = self.slots[slot_idx]
        out_buffer = slot.buffer
        layer_idx = int(past_hiddens.layer_idx)
        max_past_len = past_hiddens.max_past_len
        if max_past_len > out_buffer.size(1):
            raise RuntimeError(
                "[HSOffload] Restored hidden length exceeds the staging capacity: "
                f"{max_past_len} > {out_buffer.size(1)}."
            )

        # Assure `append_decode_token` is finished.
        current_stream = torch.cuda.current_stream()
        self.restore_stream.wait_stream(current_stream)

        restore_events = self._timing_pair()
        self._restore_call_count += 1
        self._restored_token_count += int(max_past_len) * int(batch_size)
        if decode_hidden:
            self._full_hidden_restore_count += 1
        else:
            self._compressed_only_restore_count += 1

        with torch.cuda.stream(self.restore_stream), nvtx_range(f"HS_RESTORE_TOTAL_L{layer_idx}_S{int(slot_idx)}"):
            self._record_start(restore_events, self.restore_stream)
            if decode_hidden and max_past_len > 0:
                zero_events = self._timing_pair()
                self._record_start(zero_events, self.restore_stream)
                out_buffer[:, :max_past_len].zero_()
                self._record_end(zero_events, self.restore_stream, self._zero_event_pairs)
            logical_chunks_by_layer = past_hiddens.logical_chunks_by_layer
            compressed_chunks_by_batch = (
                [[] for _ in range(batch_size)]
                if self.compressed_staging
                else None
            )
            active_tail_lens = (
                past_hiddens.active_block_lens.clone()
                if self.compressed_staging and past_hiddens.active_block_lens is not None
                else None
            )
            for batch_idx, batch_chunks in enumerate(past_hiddens.encoded_chunks_by_batch):
                offset = 0

                # Process the complete block
                for chunk in batch_chunks:
                    chunk_id = getattr(chunk, "global_block_id", "na")
                    local_block_id = self._local_block_id_from_global(int(chunk.global_block_id))
                    decoded, compressed_chunk = self._restore_logical_chunk_with_compressed_view(
                        chunk=chunk,
                        layer_idx=layer_idx,
                        batch_idx=batch_idx,
                        local_block_id=local_block_id,
                        token_start=offset,
                        logical_chunks_by_layer=logical_chunks_by_layer,
                        codec=codec,
                        decode_hidden=decode_hidden,
                    )
                    if decoded is not None:
                        chunk_len = int(decoded.size(0))
                    elif compressed_chunk is not None:
                        chunk_len = int(compressed_chunk.token_len)
                    else:
                        chunk_len = self._encoded_chunk_token_len()

                    if compressed_chunks_by_batch is not None and compressed_chunk is not None:
                        compressed_chunks_by_batch[batch_idx].append(compressed_chunk)

                    if decode_hidden:
                        slot_copy_events = self._timing_pair()
                        self._record_start(slot_copy_events, self.restore_stream)
                        with nvtx_range(f"HS_RESTORE_SLOT_COPY_L{layer_idx}_B{int(batch_idx)}_S{int(slot_idx)}"):
                            out_buffer[batch_idx, offset : offset + chunk_len].copy_(decoded, non_blocking=True)
                        self._record_end(slot_copy_events, self.restore_stream, self._slot_copy_event_pairs)
                    offset += chunk_len

                # In GPU -> Zero copy
                active_lens = past_hiddens.active_block_lens
                batch_active_len = int(active_lens[batch_idx].item()) if active_lens is not None else 0
                if batch_active_len > 0:
                    if past_hiddens.active_blocks_gpu is None:
                        raise RuntimeError(
                            f"[HSOffload] Active hidden tail for batch {batch_idx} is missing from GPU staging input."
                        )
                    active_copy_events = self._timing_pair()
                    self._record_start(active_copy_events, self.restore_stream)
                    with nvtx_range(f"HS_RESTORE_ACTIVE_TAIL_COPY_L{layer_idx}_B{int(batch_idx)}_S{int(slot_idx)}"):
                        active_tail_src = past_hiddens.active_blocks_gpu[batch_idx, :batch_active_len]
                        self._active_tail_copy_bytes += self._tensor_nbytes(active_tail_src)

                        if decode_hidden:
                            out_buffer[batch_idx, offset : offset + batch_active_len].copy_(
                                active_tail_src,
                                non_blocking=True,
                            )

                        if self.compressed_staging and slot.active_tail_buffer is not None:
                            slot.active_tail_buffer[batch_idx, :batch_active_len].copy_(
                                active_tail_src,
                                non_blocking=True,
                            )
                            self._compressed_view_active_tail_tokens += int(batch_active_len)
                    self._record_end(
                        active_copy_events,
                        self.restore_stream,
                        self._active_tail_copy_event_pairs,
                    )
                    offset += batch_active_len

                expected_past_len = int(past_hiddens.past_lens[batch_idx].item())
                if offset != expected_past_len:
                    raise RuntimeError(
                        "[HSOffload] Restored hidden length does not match hidden-store metadata: "
                        f"batch {batch_idx} restored {offset}, expected {expected_past_len}."
                    )

            compressed_past = None
            if self.compressed_staging:
                codec_name = getattr(self.config, "codec_name", type(codec).__name__)
                payloads_by_batch = None
                token_starts_by_batch = None
                token_lens_by_batch = None
                encoded_lens_by_batch = None
                if str(codec_name) != "block_asym_int2_inner64_dense_outlier_int4_inner64_token_top1_fp16_rescue":
                    payloads_by_batch = []
                    token_starts_by_batch = []
                    token_lens_by_batch = []
                    encoded_lens_by_batch = []
                    for batch_chunks in compressed_chunks_by_batch:
                        batch_payloads, batch_token_starts, batch_token_lens, batch_encoded_len = (
                            self._build_cached_metadata_for_batch(batch_chunks)
                        )
                        payloads_by_batch.append(batch_payloads)
                        token_starts_by_batch.append(batch_token_starts)
                        token_lens_by_batch.append(batch_token_lens)
                        encoded_lens_by_batch.append(int(batch_encoded_len))

                compressed_past = CompressedPastView(
                    layer_idx=int(past_hiddens.layer_idx),
                    chunks_by_batch=compressed_chunks_by_batch,
                    active_tail_gpu=slot.active_tail_buffer,
                    active_tail_lens=active_tail_lens,
                    past_lens=past_hiddens.past_lens.clone(),
                    codec_name=str(codec_name),
                    block_size=int(getattr(self.config, "block_size", getattr(codec, "chunk_tokens", 0))),
                    hidden_dim=int(self.hidden_dim),
                    group_size=(
                        int(getattr(codec, "group_size"))
                        if getattr(codec, "group_size", None) is not None
                        else None
                    ),
                    outlier_k=(
                        int(getattr(codec, "outlier_k"))
                        if getattr(codec, "outlier_k", None) is not None
                        else None
                    ),
                    payloads_by_batch=payloads_by_batch,
                    token_starts_by_batch=token_starts_by_batch,
                    token_lens_by_batch=token_lens_by_batch,
                    encoded_lens_by_batch=encoded_lens_by_batch,
                )
                self._compressed_view_count += 1

            slot.ready_event.record(self.restore_stream)
            self._record_end(restore_events, self.restore_stream, self._restore_event_pairs)

        return StagedRestore(
            layer_idx=past_hiddens.layer_idx,
            slot_idx=slot_idx,
            restored_hidden=out_buffer[:, :max_past_len] if decode_hidden else None,
            past_lens=past_hiddens.past_lens.clone(),
            compressed_past=compressed_past,
        )
    
    def sync_compute_stream(self, slot_idx: int):
        """
        Wait restore is finished before GPU compute.
        """
        if slot_idx < 0 or slot_idx >= len(self.slots):
            raise ValueError(f"[HSOffload] Invalid staging slot index: {slot_idx}.")
        current_stream = torch.cuda.current_stream()
        wait_events = self._timing_pair()
        self._record_start(wait_events, current_stream)
        current_stream.wait_event(self.slots[slot_idx].ready_event)
        self._record_end(wait_events, current_stream, self._compute_wait_event_pairs)

    def reset(self):
        self.restore_stream.synchronize()
        self.current_slot_idx = 0

    def decompression_time_seconds(self) -> float:
        return self._event_pairs_time_seconds(self._decode_event_pairs)

    @staticmethod
    def _event_pairs_time_seconds(event_pairs) -> float:
        total_ms = 0.0
        for start_event, end_event in event_pairs:
            end_event.synchronize()
            total_ms += float(start_event.elapsed_time(end_event))
        return total_ms / 1000.0

    def decompression_profile(self):
        return {
            "decompression_time_s": self.decompression_time_seconds(),
            "decoded_block_count": float(self._decoded_block_count),
            "restore_total_time_s": self._event_pairs_time_seconds(self._restore_event_pairs),
            "restore_call_count": float(self._restore_call_count),
            "restored_token_count": float(self._restored_token_count),
            "restore_h2d_time_s": self._event_pairs_time_seconds(self._h2d_event_pairs),
            "restore_slot_copy_time_s": self._event_pairs_time_seconds(self._slot_copy_event_pairs),
            "restore_active_tail_copy_time_s": self._event_pairs_time_seconds(self._active_tail_copy_event_pairs),
            "restore_zero_time_s": self._event_pairs_time_seconds(self._zero_event_pairs),
            "restore_compute_wait_time_s": self._event_pairs_time_seconds(self._compute_wait_event_pairs),
            "compressed_staging_enabled": float(bool(self.compressed_staging)),
            "compressed_view_count": float(self._compressed_view_count),
            "compressed_view_chunk_count": float(self._compressed_view_chunk_count),
            "compressed_view_payload_bytes": float(self._compressed_view_payload_bytes),
            "compressed_view_active_tail_tokens": float(self._compressed_view_active_tail_tokens),
            "compressed_only_restore_count": float(self._compressed_only_restore_count),
            "full_hidden_restore_count": float(self._full_hidden_restore_count),
            "full_hidden_decode_block_count": float(self._full_hidden_decode_block_count),
            "compressed_payload_h2d_bytes": float(self._compressed_payload_h2d_bytes),
            "active_tail_copy_bytes": float(self._active_tail_copy_bytes),
        }

    def reset_profiler(self):
        self._decode_event_pairs.clear()
        self._restore_event_pairs.clear()
        self._h2d_event_pairs.clear()
        self._slot_copy_event_pairs.clear()
        self._active_tail_copy_event_pairs.clear()
        self._zero_event_pairs.clear()
        self._compute_wait_event_pairs.clear()
        self._decoded_block_count = 0
        self._restore_call_count = 0
        self._restored_token_count = 0
        self._compressed_view_count = 0
        self._compressed_view_chunk_count = 0
        self._compressed_view_payload_bytes = 0
        self._compressed_view_active_tail_tokens = 0
        self._compressed_only_restore_count = 0
        self._full_hidden_restore_count = 0
        self._full_hidden_decode_block_count = 0
        self._compressed_payload_h2d_bytes = 0
        self._active_tail_copy_bytes = 0
