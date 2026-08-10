"""GPU staging for the AshCache rebuild decode path."""

from dataclasses import dataclass
from typing import Optional

import torch

from deepspeed.accelerator import get_accelerator
from .hidden_store import LayerPastHiddens
from .profiler import enabled as hs_profile_enabled
from .profiler import nvtx_range


@dataclass
class StageSlot:
    buffer: torch.Tensor
    ready_event: torch.cuda.Event
    consumer_event: Optional[torch.cuda.Event] = None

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
    compressed_past: None = None

    @property
    def max_past_len(self) -> int:
        return int(self.past_lens.max().item()) if self.past_lens.numel() > 0 else 0


class GPUStageManager:
    def __init__(self, config):
        self.config = config
        self.device = get_accelerator().current_device_name()
        self.restore_stream = torch.cuda.Stream()
        self.max_len = int(config.max_gen_len)
        self.hidden_dim = int(config.hidden_dim)
        self.num_slots = int(getattr(config, "stage_slots", 2))
        self.slots = []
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
            )
            for _ in range(self.num_slots)
        ]
        self.slot_batch_size = batch_size
        self.current_slot_idx = 0

    @staticmethod
    def _tensor_nbytes(tensor: Optional[torch.Tensor]) -> int:
        if tensor is None:
            return 0
        return int(tensor.numel() * tensor.element_size())

    def _stage_encoded_payload_to_gpu(self, chunk, layer_idx: int):
        if chunk.ready_event is not None:
            self.restore_stream.wait_event(chunk.ready_event)
        if chunk.payload.is_cuda:
            payload = chunk.payload
            anchor = chunk.anchor
            if anchor is not None and not anchor.is_cuda:
                anchor = anchor.to(self.device, non_blocking=True)
                self._compressed_payload_h2d_bytes += self._tensor_nbytes(anchor)
            return payload, anchor
        events = self._timing_pair()
        self._record_start(events, self.restore_stream)
        with nvtx_range(f"HS_RESTORE_H2D_L{int(layer_idx)}"):
            payload = chunk.payload.to(self.device, non_blocking=True)
            anchor = chunk.anchor.to(self.device, non_blocking=True) if chunk.anchor is not None else None
        self._compressed_payload_h2d_bytes += self._tensor_nbytes(payload)
        self._compressed_payload_h2d_bytes += self._tensor_nbytes(anchor)
        self._record_end(events, self.restore_stream, self._h2d_event_pairs)
        return payload, anchor

    def _restore_encoded_chunk(self, chunk, layer_idx: int, codec) -> torch.Tensor:
        payload, anchor = self._stage_encoded_payload_to_gpu(chunk, layer_idx)
        events = self._timing_pair()
        self._record_start(events, self.restore_stream)
        with nvtx_range(f"HS_RESTORE_DECODE_L{int(layer_idx)}"):
            decoded = codec.decode(payload, anchor, int(layer_idx), int(chunk.global_block_id))
        self._record_end(events, self.restore_stream, self._decode_event_pairs)
        self._decoded_block_count += 1
        self._full_hidden_decode_block_count += 1
        return decoded

    def _restore_static_layer(self, past_hiddens, codec, slot_idx, out_buffer, label, decoder):
        layer_idx = int(past_hiddens.layer_idx)
        batch_size = int(past_hiddens.batch_size)
        max_past_len = int(past_hiddens.max_past_len)
        cache = past_hiddens.qbclerp_cache if label == "QBCLERP" else past_hiddens.qbi_cache
        encoded_len = int(cache.seq_len)
        restore_events = self._timing_pair()
        with torch.cuda.stream(self.restore_stream), nvtx_range(f"HS_RESTORE_{label}_L{layer_idx}_S{slot_idx}"):
            self._record_start(restore_events, self.restore_stream)
            decode_events = self._timing_pair()
            self._record_start(decode_events, self.restore_stream)
            decoded = decoder(cache, layer_idx, output_dtype=self.config.store_dtype)
            self._record_end(decode_events, self.restore_stream, self._decode_event_pairs)
            if tuple(decoded.shape) != (batch_size, encoded_len, self.hidden_dim):
                raise RuntimeError(
                    f"[{label}] decoded shape {tuple(decoded.shape)} != "
                    f"{(batch_size, encoded_len, self.hidden_dim)}."
                )
            record = getattr(codec, f"record_{label.lower()}_decode_layer", None)
            if record is not None:
                record()
            self._decoded_block_count += 1
            self._full_hidden_decode_block_count += 1
            if encoded_len:
                copy_events = self._timing_pair()
                self._record_start(copy_events, self.restore_stream)
                out_buffer[:, :encoded_len].copy_(decoded, non_blocking=True)
                self._record_end(copy_events, self.restore_stream, self._slot_copy_event_pairs)

            active_lens = past_hiddens.active_block_lens
            for batch_idx in range(batch_size):
                active_len = int(active_lens[batch_idx].item()) if active_lens is not None else 0
                copied_len = encoded_len
                if active_len:
                    if past_hiddens.active_blocks_gpu is None:
                        raise RuntimeError(f"[{label}] missing active FP16 tail for batch {batch_idx}.")
                    tail = past_hiddens.active_blocks_gpu[batch_idx, :active_len]
                    tail_events = self._timing_pair()
                    self._record_start(tail_events, self.restore_stream)
                    out_buffer[batch_idx, encoded_len:encoded_len + active_len].copy_(tail, non_blocking=True)
                    self._record_end(tail_events, self.restore_stream, self._active_tail_copy_event_pairs)
                    self._active_tail_copy_bytes += self._tensor_nbytes(tail)
                    copied_len += active_len
                expected = int(past_hiddens.past_lens[batch_idx].item())
                if copied_len != expected:
                    raise RuntimeError(
                        f"[{label}] restored {copied_len} tokens for batch {batch_idx}; expected {expected}."
                    )
            self.slots[slot_idx].ready_event.record(self.restore_stream)
            self._record_end(restore_events, self.restore_stream, self._restore_event_pairs)
        return StagedRestore(
            layer_idx=layer_idx,
            slot_idx=slot_idx,
            restored_hidden=out_buffer[:, :max_past_len],
            past_lens=past_hiddens.past_lens.clone(),
        )

    def async_restore_and_decode(self, past_hiddens: LayerPastHiddens, codec):
        batch_size = int(past_hiddens.batch_size)
        if past_hiddens.past_lens.numel() != batch_size:
            raise ValueError("[HSOffload] past_lens batch size does not match staging input.")
        self._ensure_slots(batch_size)
        slot_idx = self.current_slot_idx % len(self.slots)
        self.current_slot_idx += 1
        slot = self.slots[slot_idx]
        if slot.consumer_event is not None:
            self.restore_stream.wait_event(slot.consumer_event)
            slot.consumer_event = None
        max_past_len = int(past_hiddens.max_past_len)
        if max_past_len > slot.buffer.size(1):
            raise RuntimeError(
                f"[HSOffload] restore length {max_past_len} exceeds staging capacity {slot.buffer.size(1)}."
            )
        self.restore_stream.wait_stream(torch.cuda.current_stream())
        self._restore_call_count += 1
        self._restored_token_count += max_past_len * batch_size
        self._full_hidden_restore_count += 1

        if past_hiddens.qbclerp_cache is not None:
            from .qbclerp import qbclerp_decode_layer
            return self._restore_static_layer(
                past_hiddens, codec, slot_idx, slot.buffer, "QBCLERP", qbclerp_decode_layer
            )
        if past_hiddens.qbi_cache is not None:
            from .qbi import qbi_decode_layer
            return self._restore_static_layer(
                past_hiddens, codec, slot_idx, slot.buffer, "QBI", qbi_decode_layer
            )

        restore_events = self._timing_pair()
        layer_idx = int(past_hiddens.layer_idx)
        with torch.cuda.stream(self.restore_stream), nvtx_range(f"HS_RESTORE_TOTAL_L{layer_idx}_S{slot_idx}"):
            self._record_start(restore_events, self.restore_stream)
            if max_past_len:
                zero_events = self._timing_pair()
                self._record_start(zero_events, self.restore_stream)
                slot.buffer[:, :max_past_len].zero_()
                self._record_end(zero_events, self.restore_stream, self._zero_event_pairs)
            for batch_idx, chunks in enumerate(past_hiddens.encoded_chunks_by_batch):
                offset = 0
                for chunk in chunks:
                    decoded = self._restore_encoded_chunk(chunk, layer_idx, codec)
                    token_len = int(decoded.size(0))
                    copy_events = self._timing_pair()
                    self._record_start(copy_events, self.restore_stream)
                    slot.buffer[batch_idx, offset:offset + token_len].copy_(decoded, non_blocking=True)
                    self._record_end(copy_events, self.restore_stream, self._slot_copy_event_pairs)
                    offset += token_len
                active_lens = past_hiddens.active_block_lens
                active_len = int(active_lens[batch_idx].item()) if active_lens is not None else 0
                if active_len:
                    tail = past_hiddens.active_blocks_gpu[batch_idx, :active_len]
                    tail_events = self._timing_pair()
                    self._record_start(tail_events, self.restore_stream)
                    slot.buffer[batch_idx, offset:offset + active_len].copy_(tail, non_blocking=True)
                    self._record_end(tail_events, self.restore_stream, self._active_tail_copy_event_pairs)
                    self._active_tail_copy_bytes += self._tensor_nbytes(tail)
                    offset += active_len
                expected = int(past_hiddens.past_lens[batch_idx].item())
                if offset != expected:
                    raise RuntimeError(
                        f"[HSOffload] restored {offset} tokens for batch {batch_idx}; expected {expected}."
                    )
            slot.ready_event.record(self.restore_stream)
            self._record_end(restore_events, self.restore_stream, self._restore_event_pairs)
        return StagedRestore(
            layer_idx=layer_idx,
            slot_idx=slot_idx,
            restored_hidden=slot.buffer[:, :max_past_len],
            past_lens=past_hiddens.past_lens.clone(),
        )

    def mark_slot_consumer_event(self, slot_idx: int, event: Optional[torch.cuda.Event]) -> None:
        if event is not None:
            self.slots[int(slot_idx)].consumer_event = event

    def sync_compute_stream(self, slot_idx: int):
        current_stream = torch.cuda.current_stream()
        events = self._timing_pair()
        self._record_start(events, current_stream)
        current_stream.wait_event(self.slots[int(slot_idx)].ready_event)
        self._record_end(events, current_stream, self._compute_wait_event_pairs)

    def reset(self):
        self.restore_stream.synchronize()
        for slot in self.slots:
            slot.consumer_event = None
        self.current_slot_idx = 0

    @staticmethod
    def _event_pairs_time_seconds(event_pairs) -> float:
        total_ms = 0.0
        for start_event, end_event in event_pairs:
            end_event.synchronize()
            total_ms += float(start_event.elapsed_time(end_event))
        return total_ms / 1000.0

    def decompression_time_seconds(self) -> float:
        return self._event_pairs_time_seconds(self._decode_event_pairs)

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
            "full_hidden_restore_count": float(self._full_hidden_restore_count),
            "full_hidden_decode_block_count": float(self._full_hidden_decode_block_count),
            "compressed_payload_h2d_bytes": float(self._compressed_payload_h2d_bytes),
            "active_tail_copy_bytes": float(self._active_tail_copy_bytes),
        }

    def reset_profiler(self):
        for events in (
            self._decode_event_pairs, self._restore_event_pairs, self._h2d_event_pairs,
            self._slot_copy_event_pairs, self._active_tail_copy_event_pairs,
            self._zero_event_pairs, self._compute_wait_event_pairs,
        ):
            events.clear()
        self._decoded_block_count = 0
        self._restore_call_count = 0
        self._restored_token_count = 0
        self._full_hidden_restore_count = 0
        self._full_hidden_decode_block_count = 0
        self._compressed_payload_h2d_bytes = 0
        self._active_tail_copy_bytes = 0
