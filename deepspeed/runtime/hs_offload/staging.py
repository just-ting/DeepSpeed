import torch
from deepspeed.accelerator import get_accelerator

class GPUStageManager:
    def __init__(self, config):
        self.config = config
        self.device = get_accelerator().current_device_name()

        # Async staging
        self.restore_stream = torch.cuda.Stream()
        self.restore_event = torch.cuda.Event()

        max_len = self.config.max_gen_len
        hidden_dim = self.config.hidden_dim
        num_slots = getattr(self.config, "stage_slots", 2)

        self.slots = [
            torch.empty((max_len, hidden_dim), dtype=self.config.store_dtype, device=self.device)
            for _ in range(num_slots)
        ]
        self.current_slot_idx = 0

    def async_restore_and_decode(self, encoded_chunks, active_block, active_len, codec, layer_idx, past_len):
        slot_idx = self.current_slot_idx % len(self.slots)
        self.current_slot_idx += 1
        out_buffer = self.slots[slot_idx]

        # Assure `append_decode_token` is finished.
        current_stream = torch.cuda.current_stream()
        self.restore_stream.wait_stream(current_stream)

        with torch.cuda.stream(self.restore_stream):
            offset = 0

            # Process the complete block
            for i, chunk in enumerate(encoded_chunks):
                # Assure the chunk in CPU
                if hasattr(chunk, "ready_event") and chunk.ready_event is not None:
                    self.restore_stream.wait_event(chunk.ready_event)

                # Async H2D (1D byte array)
                payload_gpu = chunk.payload.to(self.device, non_blocking=True)
                anchor_gpu = chunk.anchor.to(self.device, non_blocking=True) if chunk.anchor is not None else None

                # Decode in GPU ([block_size, hidden_dim])
                decoded = codec.decode(payload_gpu, anchor_gpu, layer_idx, i)
                chunk_len = decoded.size(0)

                # Write to slot
                out_buffer[offset : offset+chunk_len].copy_(decoded, non_blocking=True)
                offset += chunk_len

            # In GPU -> Zero copy
            if active_len > 0:
                out_buffer[offset : offset+active_len].copy_(active_block[:active_len], non_blocking=True)

            self.restore_event.record(self.restore_stream)

        return out_buffer[:past_len]
    
    def sync_compute_stream(self):
        """
        Wait restore is finished before GPU compute.
        """
        torch.cuda.current_stream().wait_event(self.restore_event)

    def reset(self):
        self.restore_stream.synchronize()
        self.current_slot_idx=0