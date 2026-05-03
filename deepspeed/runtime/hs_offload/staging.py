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

    def numel(self) -> int:
        return self.buffer.numel()

    def element_size(self) -> int:
        return self.buffer.element_size()


@dataclass
class StagedRestore:
    layer_idx: int
    slot_idx: int
    restored_hidden: torch.Tensor
    past_lens: torch.Tensor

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

    def _restore_encoded_chunk(self, chunk, fallback_layer_idx: int, codec) -> torch.Tensor:
        chunk_id = getattr(chunk, "global_block_id", "na")
        if hasattr(chunk, "ready_event") and chunk.ready_event is not None:
            self.restore_stream.wait_event(chunk.ready_event)

        h2d_events = self._timing_pair()
        self._record_start(h2d_events, self.restore_stream)
        with nvtx_range(f"HS_RESTORE_H2D_L{int(fallback_layer_idx)}_C{chunk_id}"):
            payload_gpu = chunk.payload.to(self.device, non_blocking=True)
            anchor_gpu = chunk.anchor.to(self.device, non_blocking=True) if chunk.anchor is not None else None
        self._record_end(h2d_events, self.restore_stream, self._h2d_event_pairs)

        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record(self.restore_stream)
        decode_layer_idx = int(getattr(chunk, "source_layer_idx", fallback_layer_idx))
        with nvtx_range(f"HS_RESTORE_DECODE_L{int(fallback_layer_idx)}_C{chunk_id}"):
            decoded = codec.decode(payload_gpu, anchor_gpu, decode_layer_idx, chunk.global_block_id)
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

    def async_restore_and_decode(self, past_hiddens: LayerPastHiddens, codec):
        batch_size = past_hiddens.batch_size
        if past_hiddens.past_lens.numel() != batch_size:
            raise ValueError(
                f"[HSOffload] past_lens batch mismatch in staging restore. Expected {batch_size}, got {past_hiddens.past_lens.numel()}."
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

        with torch.cuda.stream(self.restore_stream), nvtx_range(f"HS_RESTORE_TOTAL_L{layer_idx}_S{int(slot_idx)}"):
            self._record_start(restore_events, self.restore_stream)
            if max_past_len > 0:
                zero_events = self._timing_pair()
                self._record_start(zero_events, self.restore_stream)
                out_buffer[:, :max_past_len].zero_()
                self._record_end(zero_events, self.restore_stream, self._zero_event_pairs)
            logical_chunks_by_layer = past_hiddens.logical_chunks_by_layer
            for batch_idx, batch_chunks in enumerate(past_hiddens.encoded_chunks_by_batch):
                offset = 0

                # Process the complete block
                for chunk in batch_chunks:
                    chunk_id = getattr(chunk, "global_block_id", "na")
                    local_block_id = self._local_block_id_from_global(int(chunk.global_block_id))
                    decoded = self._restore_logical_chunk(
                        chunk=chunk,
                        layer_idx=layer_idx,
                        batch_idx=batch_idx,
                        local_block_id=local_block_id,
                        logical_chunks_by_layer=logical_chunks_by_layer,
                        codec=codec,
                    )
                    chunk_len = decoded.size(0)

                    # Write to slot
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
                        out_buffer[batch_idx, offset : offset + batch_active_len].copy_(
                            past_hiddens.active_blocks_gpu[batch_idx, :batch_active_len], non_blocking=True
                        )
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

            slot.ready_event.record(self.restore_stream)
            self._record_end(restore_events, self.restore_stream, self._restore_event_pairs)

        return StagedRestore(
            layer_idx=past_hiddens.layer_idx,
            slot_idx=slot_idx,
            restored_hidden=out_buffer[:, :max_past_len],
            past_lens=past_hiddens.past_lens.clone(),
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
