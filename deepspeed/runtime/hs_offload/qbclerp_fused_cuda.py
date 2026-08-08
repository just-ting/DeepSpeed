import importlib.util
import sys
from pathlib import Path
from typing import Optional

import torch

from .qbclerp import QBCLERPCache


_QBCLERP_FUSED_CUDA_MOD = None
_QBCLERP_FUSED_CUDA_IMPORT_ERROR = None
_QBCLERP_FUSED_CUDA_MODULE_NAME = "_qbclerp_fused_cuda"


def _local_binary_path() -> Optional[Path]:
    base_dir = Path(__file__).resolve().parent / "csrc" / "qbclerp_int4"
    for pattern in ("_qbclerp_fused_cuda*.so", "_qbclerp_fused_cuda*.pyd"):
        candidates = sorted(base_dir.glob(pattern))
        if candidates:
            return candidates[0].resolve()
        build_candidates = sorted((base_dir / "build").rglob(pattern))
        if build_candidates:
            return build_candidates[0].resolve()
    return None


def load_qbclerp_fused_cuda(verbose: bool = False):
    global _QBCLERP_FUSED_CUDA_MOD, _QBCLERP_FUSED_CUDA_IMPORT_ERROR
    if _QBCLERP_FUSED_CUDA_MOD is not None:
        return _QBCLERP_FUSED_CUDA_MOD
    if _QBCLERP_FUSED_CUDA_IMPORT_ERROR is not None:
        if verbose:
            print(f"[QBCLERPFused] CUDA extension unavailable: {_QBCLERP_FUSED_CUDA_IMPORT_ERROR}", flush=True)
        return None
    try:
        binary = _local_binary_path()
        if binary is not None:
            spec = importlib.util.spec_from_file_location(_QBCLERP_FUSED_CUDA_MODULE_NAME, str(binary))
            if spec is None or spec.loader is None:
                raise ImportError(f"could not load spec for {binary}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[_QBCLERP_FUSED_CUDA_MODULE_NAME] = module
            spec.loader.exec_module(module)
        else:
            module = __import__(_QBCLERP_FUSED_CUDA_MODULE_NAME)
        _QBCLERP_FUSED_CUDA_MOD = module
        return module
    except Exception as exc:
        _QBCLERP_FUSED_CUDA_IMPORT_ERROR = exc
        if verbose:
            print(f"[QBCLERPFused] CUDA extension unavailable: {exc}", flush=True)
        return None


def _rope_cache_to_2d(cache: torch.Tensor, *, name: str, device: torch.device) -> torch.Tensor:
    if cache is None:
        raise ValueError(f"[QBCLERPFused] {name} is required for QBCLERP fused attention.")
    cache = cache.to(device=device)
    while cache.dim() > 2:
        if int(cache.size(0)) != 1:
            raise ValueError(f"[QBCLERPFused] {name} must be broadcastable to [seq, head_dim], got {tuple(cache.shape)}.")
        cache = cache.squeeze(0)
    if cache.dim() != 2:
        raise ValueError(f"[QBCLERPFused] {name} must be [seq, head_dim], got {tuple(cache.shape)}.")
    return cache.contiguous()


def qbclerp_fused_attn_ref(
    cache: QBCLERPCache,
    *,
    layer_idx: int,
    active_blocks: torch.Tensor,
    query_states: torch.Tensor,
    k_weight: torch.Tensor,
    v_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_heads: int,
    num_key_value_heads: int,
    head_dim: int,
    scale: float,
    seq_lens: Optional[torch.Tensor] = None,
    token_positions: Optional[torch.Tensor] = None,
    current_key_states: Optional[torch.Tensor] = None,
    current_value_states: Optional[torch.Tensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run the correctness-first QBCLERP fused attention reference CUDA kernel.

    This is the Phase 1 oracle from QBCLERP_FUSE_PLAN.md: structurally identical
    to ``ash_fused_attn_ref`` (grid (num_heads, batch), 1 thread, online softmax,
    GQA, optional mask/current-token); the only change is hidden reconstruction,
    which dequantizes (multiply, not ASH's divide) + LERPs INT4 anchors/curves
    for already-encoded tokens (``cache.layer_to_decode_info[layer_idx]``), and
    reads the per-layer fp16 tail straight from ``active_blocks`` for tokens at
    or past ``cache.seq_len`` (the not-yet-compressed suffix, §1.2 of the plan).

    query_states must be q_rope [B, num_heads, 1, head_dim] and is not pre-scaled;
    the kernel multiplies scores by ``scale``. current_key_states, when provided,
    must already be RoPE-applied current K [B, num_kv_heads, 1, head_dim].
    """
    module = load_qbclerp_fused_cuda(verbose=True)
    if module is None:
        raise RuntimeError("[QBCLERPFused] CUDA extension _qbclerp_fused_cuda is not available.")
    cache.validate()
    device = cache.device
    info = cache.layer_to_decode_info.get(int(layer_idx))
    if info is None:
        raise RuntimeError(f"[QBCLERPFused] layer {layer_idx} is not covered by decode metadata.")

    query_states = query_states.to(device=device, dtype=torch.float16).contiguous()
    k_weight = k_weight.to(device=device, dtype=torch.float16).contiguous()
    v_weight = v_weight.to(device=device, dtype=torch.float16).contiguous()
    cos_2d = _rope_cache_to_2d(cos, name="cos", device=device).to(dtype=torch.float16).contiguous()
    sin_2d = _rope_cache_to_2d(sin, name="sin", device=device).to(dtype=torch.float16).contiguous()
    active_blocks = active_blocks.to(device=device, dtype=torch.float16).contiguous()

    batch_size = int(query_states.size(0))
    if seq_lens is None:
        seq_lens = torch.full(
            (batch_size,), int(cache.seq_len) + int(active_blocks.size(1)), dtype=torch.long, device=device
        )
    else:
        seq_lens = seq_lens.to(device=device, dtype=torch.long).contiguous()
    if token_positions is None:
        token_positions = torch.empty((0,), dtype=torch.long, device=device)
    else:
        token_positions = token_positions.to(device=device, dtype=torch.long).contiguous()

    include_current = current_key_states is not None or current_value_states is not None
    if include_current:
        if current_key_states is None or current_value_states is None:
            raise ValueError("[QBCLERPFused] current_key_states/current_value_states must be provided together.")
        current_key_states = current_key_states.to(device=device, dtype=torch.float16).contiguous()
        current_value_states = current_value_states.to(device=device, dtype=torch.float16).contiguous()
    else:
        current_key_states = torch.empty((0,), dtype=torch.float16, device=device)
        current_value_states = torch.empty((0,), dtype=torch.float16, device=device)

    if attention_mask is None:
        attention_mask = torch.empty((0,), dtype=torch.float32, device=device)
    else:
        attention_mask = attention_mask.to(device=device, dtype=torch.float32).contiguous()

    return module.qbclerp_fused_attn_ref(
        cache.arena.anchor_q4,
        cache.arena.anchor_scale,
        cache.arena.anchor_min,
        cache.arena.curve_q4,
        cache.arena.curve_scale,
        cache.arena.curve_min,
        active_blocks,
        seq_lens,
        query_states,
        k_weight,
        v_weight,
        cos_2d,
        sin_2d,
        token_positions,
        current_key_states,
        current_value_states,
        attention_mask,
        int(cache.batch_size),
        int(cache.block_tokens),
        int(cache.hidden_dim),
        int(cache.quant_group_size),
        int(cache.num_anchor_slots),
        int(cache.num_segments),
        int(cache.seq_len),
        int(bool(info.is_anchor)),
        int(info.anchor_slot) if info.anchor_slot is not None else 0,
        int(info.segment_id) if info.segment_id is not None else 0,
        int(info.left_anchor_slot) if info.left_anchor_slot is not None else 0,
        int(info.right_anchor_slot) if info.right_anchor_slot is not None else 0,
        float(info.alpha) if info.alpha is not None else 0.0,
        float(info.gamma) if info.gamma is not None else 0.0,
        int(num_heads),
        int(num_key_value_heads),
        int(head_dim),
        float(scale),
        bool(include_current),
    )
