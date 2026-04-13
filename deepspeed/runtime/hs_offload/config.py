from dataclasses import dataclass
import torch

@dataclass
class HSOffloadConfig:
    enabled: bool = False
    max_gen_len: int = 1024
    sync_mode: bool = True
    store_dtype: torch.dtype = torch.float16
    device: str = "cpu"
    block_size: int = 64
    codec_name: str = "fp16_raw"  # Support "fp16_raw" or "int8"
    hidden_dim: int = None

    async_store: bool = True
    active_block_on_gpu: bool = True
    stage_slots: int = 2