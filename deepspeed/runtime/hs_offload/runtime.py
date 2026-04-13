import torch
from deepspeed.utils import logger
from .hidden_store import CPUHiddenStore
from .staging import GPUStageManager
from .kv_rebuilder import KVRebuilder

class HSOffloadRuntime:
    def __init__(self, config):
        self.config = config
        self.store = CPUHiddenStore(config)
        self.staging = GPUStageManager(config)
        self.rebuilder = KVRebuilder(config)
        
        # mode: "disabled", "prefill", "decode"
        self.mode = "disabled" 
        self.current_step = 0
        self.position_ids_history = None # 記錄精準的 RoPE 位置

        self.prefetched_h_past = None

        self._rope_cache_key = None
        self._rope_cache = None  # (cos_2d, sin_2d)

    def begin_prefill(self):
        self.reset()
        self.mode = "prefill"
        logger.info("[HSOffload] Begin Prefill Phase")

    def end_prefill(self):
        self.mode = "disabled"
        logger.info(f"[HSOffload] End Prefill Phase. Initial seq_len: {self.store.seq_len()}")

    def begin_decode_step(self, step: int):
        self.mode = "decode"
        self.current_step = step
        self._issue_prefetch(layer_idx=0)

    def end_decode_step(self):
        self.mode = "disabled"
        self.prefetched_h_past = None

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
        if layer_idx not in self.store.store:
            return
        
        encoded_chunks, active_block, active_len = self.store.get_past_hiddens(layer_idx)
        past_len = len(encoded_chunks) * self.store.block_size + active_len

        if past_len > 0:
            self.prefetched_h_past = self.staging.async_restore_and_decode(
                encoded_chunks,
                active_block,
                active_len,
                self.store.codec,
                layer_idx,
                past_len
            )
    
    def restore_past_hidden(self, layer_idx: int):
        """
        Decode stage: read back all past hidden of the layer in CPU.
        """
        if self.mode != "decode":
            return None
        
        # Assure the hidden states of the layer in GPU
        self.staging.sync_compute_stream()
        h_gpu_past = self.prefetched_h_past

        if h_gpu_past is None:
            raise RuntimeError(f"[HSOffload] Prefetched tensor for Layer {layer_idx} is missing.")
        
        self._issue_prefetch(layer_idx + 1)
        
        return h_gpu_past

    def is_prefill(self):
        return self.mode == "prefill"

    def is_decode(self):
        return self.mode == "decode"
    
    def get_step_rope(self, rotary_emb, kv_seq_len, device, dtype):
        """
        Layer-level RoPE Cache
        """
        key = (kv_seq_len, device.index if device.index is not None else 0, str(dtype))
        if self._rope_cache_key != key:
            v_dummy = torch.empty(1, kv_seq_len, 1, rotary_emb.dim, device=device, dtype=dtype)
            cos, sin = rotary_emb(v_dummy, seq_len=kv_seq_len)
            
            self._rope_cache = (
                cos[0, 0, :, :].contiguous(), 
                sin[0, 0, :, :].contiguous()
            )
            self._rope_cache_key = key
            
        return self._rope_cache

    def reset(self):
        self.store.reset()
        self.staging.reset()
        self.mode = "disabled"
        self.current_step = 0
        self.position_ids_history = None
        self.prefetched_h_past = None