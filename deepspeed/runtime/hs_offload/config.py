"""Configuration for the AshCache paper implementation."""

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class HSOffloadConfig:
    enabled: bool = False
    max_gen_len: int = 1024
    store_dtype: torch.dtype = torch.float16
    device: str = "cpu"
    block_size: int = 64
    codec_name: str = "fp16"

    # QBI / adaptive QBI.
    qbi_stride: int = 4
    hs_qbi_stride: Optional[int] = None
    qbi_quant_group_size: int = 64
    qbi_exact_layer: Optional[str] = None
    qbi_exact_layers: Optional[str] = None
    qbi_rel_l2_threshold: Optional[float] = None

    # QBCLERP.
    hs_qbclerp_stride: int = 3
    hs_qbclerp_prefix_layers: int = 4
    hs_qbclerp_quant_group_size: int = 32
    hs_qbclerp_block_tokens: int = 64

    # Filled from the model configuration by the runner/adapter.
    hidden_dim: Optional[int] = None
    num_layers: Optional[int] = None
    num_attention_heads: Optional[int] = None
    num_key_value_heads: Optional[int] = None

    async_store: bool = True
    async_compression: bool = False
    active_block_on_gpu: bool = True
    stage_slots: int = 2
    decode_hidden_prefetch_overlap: bool = True
    triton_chunk_size: int = 128

    # AshCache's released attention path is fixed to full hidden rebuild.
    decode_path: str = "rebuild"
