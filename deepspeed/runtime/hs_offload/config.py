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
    nlerp_prefix_layers: int = 0
    nlerp_layer_group_size: int = 4
    ash_prefix_layers: int = 4
    ash_base_group_size: int = 4
    ash_split_group_size: int = 2
    ash_split_topk: int = 2
    ash_quant_group_size: int = 64
    ash_prefix_fp16: bool = False
    ash_direction_fp16: bool = False
    qbi_stride: int = 4
    qbi_group_size: Optional[int] = None
    qbi_quant_group_size: int = 64
    hs_qbi_stride: Optional[int] = None
    qbi_exact_layer: Optional[str] = None
    qbi_exact_layers: Optional[str] = None
    qbi_rel_l2_threshold: Optional[float] = None
    qbc_group_size: int = 8
    qbc_scheme: str = "single"
    qbc_split: int = 0
    qbc_quant_group_size: int = 64
    qbc_prefix_layers: int = 0
    qbc_int4_backend: str = "deepspeed_group_asym"
    # Public adapter/CLI spelling aliases. If set, QBC uses these over qbc_* defaults.
    hs_qbc_group_size: Optional[int] = None
    hs_qbc_scheme: Optional[str] = None
    hs_qbc_split: Optional[int] = None
    hs_qbc_quant_group_size: Optional[int] = None
    hs_qbc_prefix_layers: Optional[int] = None
    hs_qbc_int4_backend: Optional[str] = None
    hs_qbclerp_stride: int = 3
    hs_qbclerp_prefix_layers: int = 4
    hs_qbclerp_quant_group_size: int = 32
    hs_qbclerp_block_tokens: int = 64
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
