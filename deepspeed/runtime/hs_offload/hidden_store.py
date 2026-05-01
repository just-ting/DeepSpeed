import inspect
import torch
from copy import deepcopy
from dataclasses import dataclass
from typing import Dict, List, Optional
from deepspeed.utils import logger
from .codecs import CODEC_REGISTRY
from .profiler import enabled as hs_profile_enabled
from .profiler import nvtx_range

@dataclass
class EncodedChunk:
    payload: torch.Tensor
    actual_bytes: int
    anchor: Optional[torch.Tensor] = None
    ready_event: Optional[torch.cuda.Event] = None # Check D2H
    batch_idx: int = 0
    global_block_id: int = 0


@dataclass
class LayerPastHiddens:
    layer_idx: int
    encoded_chunks_by_batch: List[List[EncodedChunk]]
    active_blocks_gpu: Optional[torch.Tensor]
    active_block_lens: Optional[torch.Tensor]
    past_lens: torch.Tensor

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
        if self.async_compression_enabled and not self.async_offload_enabled:
            raise ValueError(
                "[HSOffload] async_compression requires async_store/async offload to stay enabled."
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
        logger.info(
            f"[HSOffload] CPUHiddenStore initialized with codec: {self.codec_name}, "
            f"num_layers={self.num_layers}{outlier_msg}"
        )

        # Store structure: layer_idx -> TList[Tensor of shape [seq_len, hidden_size]]
        self.store = {}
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
        batch_size = int(self.batch_size or 0)
        encoded_chunks = [[] for _ in range(batch_size)]
        for chunk in self.store.get(layer_idx, []):
            encoded_chunks[chunk.batch_idx].append(chunk)
        return encoded_chunks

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
        self.encoded_block_counts[layer_idx] = torch.zeros(batch_size, dtype=torch.long)
        self.active_block_lens[layer_idx] = torch.zeros(batch_size, dtype=torch.long)
        self.active_blocks_gpu[layer_idx] = torch.empty(
            (batch_size, self.block_size, self.hidden_dim),
            dtype=self.config.store_dtype,
            device=device,
        )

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
    ) -> EncodedChunk:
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

        num_full_blocks = seq_len // self.block_size
        remainder = seq_len % self.block_size

        for batch_idx in range(batch_size):
            for i in range(num_full_blocks):
                start_idx = i * self.block_size
                end_idx = start_idx + self.block_size
                chunk_gpu = h_gpu[batch_idx, start_idx:end_idx]

                local_block_id = int(self.encoded_block_counts[layer_idx][batch_idx].item())
                global_block_id = self._make_codec_block_id(batch_idx, local_block_id)
                encoded_cpu = self._encode_and_store_chunk(
                    chunk_gpu=chunk_gpu,
                    layer_idx=layer_idx,
                    batch_idx=batch_idx,
                    global_block_id=global_block_id,
                    async_compression=False,
                )
                self.store[layer_idx].append(encoded_cpu)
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
                if self.async_compression_enabled:
                    chunk_gpu = self.active_blocks_gpu[layer_idx][batch_idx].clone()
                else:
                    chunk_gpu = self.active_blocks_gpu[layer_idx][batch_idx]
                local_block_id = int(self.encoded_block_counts[layer_idx][batch_idx].item())
                global_block_id = self._make_codec_block_id(batch_idx, local_block_id)
                encoded_cpu = self._encode_and_store_chunk(
                    chunk_gpu=chunk_gpu,
                    layer_idx=layer_idx,
                    batch_idx=batch_idx,
                    global_block_id=global_block_id,
                    async_compression=self.async_compression_enabled,
                )
                self.store[layer_idx].append(encoded_cpu)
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
            for new_batch_idx, old_batch_idx_tensor in enumerate(beam_idx_cpu):
                old_batch_idx = int(old_batch_idx_tensor.item())
                for chunk in grouped_chunks[old_batch_idx]:
                    local_block_id = self._local_block_id_from_global(chunk.global_block_id)
                    new_global_block_id = self._make_codec_block_id(new_batch_idx, local_block_id)
                    block_id_map[int(new_global_block_id)] = int(chunk.global_block_id)
                    reordered_chunks.append(
                        EncodedChunk(
                            payload=chunk.payload,
                            actual_bytes=chunk.actual_bytes,
                            anchor=chunk.anchor,
                            ready_event=chunk.ready_event,
                            batch_idx=int(new_batch_idx),
                            global_block_id=int(new_global_block_id),
                        )
                    )

            self.store[layer_idx] = reordered_chunks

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
        self.active_blocks_gpu.clear()
        self.active_block_lens.clear()
        self.encoded_block_counts.clear()
        self.batch_size = None
        self._seq_len = 0
        self._seq_lens = None

        if hasattr(self.codec, "reset"):
            self.codec.reset()

    def cpu_encoded_bytes(self) -> int:
        total = 0
        for _, chunks in self.store.items():
            for chunk in chunks:
                if hasattr(chunk, "actual_bytes"):
                    total += int(chunk.actual_bytes)
                else:
                    total += chunk.payload.numel() * chunk.payload.element_size()
        return total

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
        input_bytes = float(self._encoded_input_bytes)
        output_bytes = float(self._encoded_output_bytes)
        compressed_size_ratio = output_bytes / input_bytes if input_bytes > 0 else 0.0
        return {
            "compressed_input_bytes": float(self._encoded_input_bytes),
            "compressed_output_bytes": float(self._encoded_output_bytes),
            "compressed_block_count": float(self._encoded_block_count),
            # Conventional compression ratio: original bytes / compressed bytes.
            "compression_ratio": input_bytes / output_bytes if output_bytes > 0 else 0.0,
            # Size ratio is also recorded to avoid ambiguity around "compression rate".
            "compressed_size_ratio": compressed_size_ratio,
            "compression_savings": 1.0 - compressed_size_ratio if input_bytes > 0 else 0.0,
        }

    def compression_profile(self) -> Dict[str, float]:
        profile = {
            "compression_time_s": self.compression_time_seconds(),
            "offload_d2h_time_s": self._event_pairs_time_seconds(self._d2h_event_pairs),
            "offload_d2h_bytes": float(self._d2h_copy_bytes),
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
