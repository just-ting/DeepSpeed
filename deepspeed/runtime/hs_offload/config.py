from dataclasses import dataclass
from typing import Optional
import torch

@dataclass
class HSOffloadConfig:
    enabled: bool = False
    max_gen_len: int = 1024
    sync_mode: bool = True
    store_dtype: torch.dtype = torch.float16
    device: str = "cpu"
    block_size: int = 64
    codec_name: str = "fp16"
    outlier_k: Optional[int] = None
    quant_group_size: Optional[int] = None
    hidden_dim: int = None
    num_layers: Optional[int] = None
    num_attention_heads: Optional[int] = None
    num_key_value_heads: Optional[int] = None
    layer_alias_enabled: bool = False
    layer_alias_threshold: Optional[float] = None

    async_store: bool = True
    async_compression: bool = False
    active_block_on_gpu: bool = True
    stage_slots: int = 2
    decode_hidden_prefetch_overlap: bool = True
    triton_chunk_size: int = 128

    compressed_staging: bool = True
    decode_path: str = "rebuild"
    decode_path_max_layer: int = 39
    decode_path_verbose: bool = False
