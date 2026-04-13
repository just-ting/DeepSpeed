import torch
from dataclasses import dataclass
from typing import Optional
from deepspeed.utils import logger
from .codecs import CODEC_REGISTRY

@dataclass
class EncodedChunk:
    payload: torch.Tensor
    actual_bytes: int
    anchor: Optional[torch.Tensor] = None
    ready_event: Optional[torch.cuda.Event] = None # Check D2H

class CPUHiddenStore:
    def __init__(self, config):
        self.config = config
        self.block_size = config.block_size
        self.hidden_dim = config.hidden_dim
        self.codec_name = config.codec_name

        # Initialize Codec
        if self.codec_name not in CODEC_REGISTRY:
            raise ValueError(f"Unknown codec: {self.codec_name}. Available: {list(CODEC_REGISTRY.keys())}")
        self.codec = CODEC_REGISTRY[self.codec_name](self.hidden_dim, self.block_size, 32)
        logger.info(f"[HSOffload] CPUHiddenStore initialized with codec: {self.codec_name}")

        # Store structure: layer_idx -> TList[Tensor of shape [seq_len, hidden_size]]
        self.store = {}
        # Process FP16 active blocks that do not yet contain 64 tokens
        self.offload_stream = torch.cuda.Stream()
        self.active_blocks_gpu = {}
        self.active_block_lens = {}
        self._seq_len = 0 # Record currert total length

    def _async_copy_encoded_to_cpu(self, encoded_gpu) -> EncodedChunk:
        payload_cpu = torch.empty_like(encoded_gpu.payload, device="cpu", pin_memory=True)
        anchor_cpu = torch.empty_like(encoded_gpu.anchor, device="cpu", pin_memory=True) if encoded_gpu.anchor is not None else None

        # Assure encode is finished.
        current_stream = torch.cuda.current_stream()
        self.offload_stream.wait_stream(current_stream)
        
        ev = torch.cuda.Event()
        with torch.cuda.stream(self.offload_stream):
            payload_cpu.copy_(encoded_gpu.payload, non_blocking=True)
            if anchor_cpu is not None:
                anchor_cpu.copy_(encoded_gpu.anchor, non_blocking=True)
            ev.record(self.offload_stream)

        # Avoid PyTorch GC
        encoded_gpu.payload.record_stream(self.offload_stream)
        if encoded_gpu.anchor is not None:
            encoded_gpu.anchor.record_stream(self.offload_stream)

        return EncodedChunk(
            payload=payload_cpu,
            actual_bytes=encoded_gpu.actual_bytes,
            anchor=anchor_cpu,
            ready_event=ev
        )    
    
    def append_prefill(self, layer_idx: int, h_norm_seq: torch.Tensor):
        """
        Prefill stage: encode in GPU and async D2H 
        """
        h_gpu = h_norm_seq.detach().to(torch.cuda.current_device(), dtype=self.config.store_dtype)
        
        if h_gpu.dim() == 3 and h_gpu.size(0) == 1:
            h_gpu = h_gpu.squeeze(0)

        seq_len, hidden_size = h_gpu.shape

        if layer_idx not in self.store:
            self.store[layer_idx] = []
            self.active_block_lens[layer_idx] = 0
            self.active_blocks_gpu[layer_idx] = torch.empty(
                (self.block_size, self.hidden_dim),
                dtype=self.config.store_dtype,
                device=h_gpu.device
            )

        num_full_blocks = seq_len // self.block_size
        remainder = seq_len % self.block_size

        for i in range(num_full_blocks):
            start_idx = i * self.block_size
            end_idx = start_idx + self.block_size
            chunk_gpu = h_gpu[start_idx:end_idx]

            encoded_gpu = self.codec.encode(chunk_gpu, layer_idx, len(self.store[layer_idx]))
            encoded_cpu = self._async_copy_encoded_to_cpu(encoded_gpu)
            self.store[layer_idx].append(encoded_cpu)

        if remainder > 0:
            if layer_idx not in self.active_blocks_gpu:
                self.active_blocks_gpu[layer_idx] = torch.empty(
                    (self.block_size, self.hidden_dim),
                    dtype=self.config.store_dtype,
                    device=h_gpu.device
                )
            self.active_blocks_gpu[layer_idx][:remainder].copy_(
                h_gpu[num_full_blocks * self.block_size:], non_blocking=True
            )
            self.active_block_lens[layer_idx] = remainder

        if layer_idx == 0:
            self._seq_len = seq_len

    def append_decode_token(self, layer_idx: int, h_cur_token: torch.Tensor):
        """
        Decode stage: write the new generated token to the active block.
        If full, encode and offload.
        """
        h_gpu = h_cur_token.detach().to(torch.cuda.current_device(), dtype=self.config.store_dtype)
        if h_gpu.dim() == 3 and h_gpu.size(0) == 1:
            h_gpu = h_gpu.squeeze(0) # [1, hidden_size]
            
        if layer_idx not in self.store:
            raise RuntimeError(f"[HSOffload] Layer {layer_idx} not found in CPU store. Did prefill run?")
            
        offset = self.active_block_lens[layer_idx]
        
        # Block is not full -> block in GPU
        self.active_blocks_gpu[layer_idx][offset].copy_(h_gpu[0], non_blocking=True)
        self.active_block_lens[layer_idx] += 1
        
        # Block is full -> GPU encode + Async D2H
        if self.active_block_lens[layer_idx] == self.block_size:
            chunk_gpu = self.active_blocks_gpu[layer_idx]
            encoded_gpu = self.codec.encode(chunk_gpu, layer_idx, len(self.store[layer_idx]))
            encoded_cpu = self._async_copy_encoded_to_cpu(encoded_gpu)
            self.store[layer_idx].append(encoded_cpu)

            self.active_blocks_gpu[layer_idx] = torch.empty_like(self.active_blocks_gpu[layer_idx])
            self.active_block_lens[layer_idx] = 0

        if layer_idx == 0:
            self._seq_len += 1

    def get_past_hiddens(self, layer_idx: int):
        """
        Return pinned CPU Tensors that will be sent back to GPU.
        """
        if layer_idx not in self.store:
            return None, None, 0
        
        encoded_chunks = self.store[layer_idx]
        active_block_gpu = self.active_blocks_gpu.get(layer_idx)
        active_len = self.active_block_lens.get(layer_idx)

        return encoded_chunks, active_block_gpu, active_len

    def seq_len(self):
        return self._seq_len

    def reset(self):
        self.store.clear()
        self.active_blocks_gpu.clear()
        self.active_block_lens.clear()
        self._seq_len = 0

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
            total += int(active_len) * self.hidden_dim * elem_size
        return total

    def gpu_active_tail_alloc_bytes(self) -> int:
        total = 0
        for _, active_block_gpu in self.active_blocks_gpu.items():
            if active_block_gpu is not None:
                total += active_block_gpu.numel() * active_block_gpu.element_size()
        return total