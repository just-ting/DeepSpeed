import importlib.util
import sys
from pathlib import Path
from typing import Optional

import torch


_ASH_STATIC_CUDA_MOD = None
_ASH_STATIC_CUDA_IMPORT_ERROR = None
_ASH_STATIC_CUDA_MODULE_NAME = "_ash_static_cuda"


def _local_binary_path() -> Optional[Path]:
    base_dir = Path(__file__).resolve().parent / "csrc" / "adaptive_shared_hidden_int4"
    for pattern in ("_ash_static_cuda*.so", "_ash_static_cuda*.pyd"):
        candidates = sorted(base_dir.glob(pattern))
        if candidates:
            return candidates[0].resolve()
        build_candidates = sorted((base_dir / "build").rglob(pattern))
        if build_candidates:
            return build_candidates[0].resolve()
    return None


def load_ash_static_cuda(verbose: bool = False):
    global _ASH_STATIC_CUDA_MOD, _ASH_STATIC_CUDA_IMPORT_ERROR
    if _ASH_STATIC_CUDA_MOD is not None:
        return _ASH_STATIC_CUDA_MOD
    if _ASH_STATIC_CUDA_IMPORT_ERROR is not None:
        if verbose:
            print(f"[ASHStaticLayout] CUDA extension unavailable: {_ASH_STATIC_CUDA_IMPORT_ERROR}", flush=True)
        return None
    try:
        binary = _local_binary_path()
        if binary is not None:
            spec = importlib.util.spec_from_file_location(_ASH_STATIC_CUDA_MODULE_NAME, str(binary))
            if spec is None or spec.loader is None:
                raise ImportError(f"could not load spec for {binary}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[_ASH_STATIC_CUDA_MODULE_NAME] = module
            spec.loader.exec_module(module)
        else:
            module = __import__(_ASH_STATIC_CUDA_MODULE_NAME)
        _ASH_STATIC_CUDA_MOD = module
        return module
    except Exception as exc:
        _ASH_STATIC_CUDA_IMPORT_ERROR = exc
        if verbose:
            print(f"[ASHStaticLayout] CUDA extension unavailable: {exc}", flush=True)
        return None


def _cuda_args(layout):
    p = layout.policy
    return (
        layout.prefix_q,
        layout.prefix_scale,
        layout.prefix_min,
        layout.normal_q,
        layout.normal_scale,
        layout.normal_min,
        layout.normal_mag,
        layout.split_q,
        layout.split_scale,
        layout.split_min,
        layout.split_mag,
        layout.split_flags,
        layout.normal_index,
        layout.split_index,
        int(layout.num_layers),
        int(layout.seq_len),
        int(p.prefix_layers),
        int(p.base_group_size),
        int(p.split_group_size),
        int(p.base_num_groups),
        int(p.num_normal_groups),
        int(p.num_split_base_groups),
        int(p.num_split_physical_groups),
        int(p.block_tokens),
        int(p.hidden_dim),
        int(p.quant_group_size),
    )


def ash_static_decode_all_layers(layout, *, output_dtype=torch.float16):
    module = load_ash_static_cuda(verbose=True)
    if module is None:
        raise RuntimeError("[ASHStaticLayout] CUDA extension _ash_static_cuda is not available.")
    layout.validate(require_cuda=True)
    output_fp32 = output_dtype == torch.float32
    if output_dtype not in (torch.float16, torch.float32):
        raise TypeError(f"[ASHStaticLayout] output_dtype must be fp16 or fp32, got {output_dtype}.")
    return module.ash_static_decode_all_layers(*_cuda_args(layout), bool(output_fp32))


def ash_static_decode_layer(layout, layer_idx: int, *, output_dtype=torch.float16):
    module = load_ash_static_cuda(verbose=True)
    if module is None:
        raise RuntimeError("[ASHStaticLayout] CUDA extension _ash_static_cuda is not available.")
    layout.validate(require_cuda=True)
    output_fp32 = output_dtype == torch.float32
    if output_dtype not in (torch.float16, torch.float32):
        raise TypeError(f"[ASHStaticLayout] output_dtype must be fp16 or fp32, got {output_dtype}.")
    return module.ash_static_decode_layer(*_cuda_args(layout), int(layer_idx), bool(output_fp32))


def _rope_cache_to_2d(cache: torch.Tensor, *, name: str, device: torch.device) -> torch.Tensor:
    if cache is None:
        raise ValueError(f"[ASHStaticLayout] {name} is required for ASH fused attention.")
    cache = cache.to(device=device)
    while cache.dim() > 2:
        if int(cache.size(0)) != 1:
            raise ValueError(f"[ASHStaticLayout] {name} must be broadcastable to [seq, head_dim], got {tuple(cache.shape)}.")
        cache = cache.squeeze(0)
    if cache.dim() != 2:
        raise ValueError(f"[ASHStaticLayout] {name} must be [seq, head_dim], got {tuple(cache.shape)}.")
    return cache.contiguous()


def ash_fused_attn_ref(
    layout,
    *,
    layer_idx: int,
    query_states: torch.Tensor,
    k_weight: torch.Tensor,
    v_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor,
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
    """Run the correctness-first ASH fused attention reference CUDA kernel.

    query_states must be q_rope [B, num_heads, 1, head_dim] and is not pre-scaled;
    the kernel multiplies scores by ``scale``. current_key_states, when provided,
    must already be RoPE-applied current K [B, num_kv_heads, 1, head_dim].
    This reference kernel currently accepts fp16 CUDA inputs; the wrapper casts
    Q/K/V weights and RoPE cache to fp16 before launch.
    """
    module = load_ash_static_cuda(verbose=True)
    if module is None:
        raise RuntimeError("[ASHStaticLayout] CUDA extension _ash_static_cuda is not available.")
    layout.validate(require_cuda=True)
    device = layout.device
    query_states = query_states.to(device=device, dtype=torch.float16).contiguous()
    k_weight = k_weight.to(device=device, dtype=torch.float16).contiguous()
    v_weight = v_weight.to(device=device, dtype=torch.float16).contiguous()
    cos_2d = _rope_cache_to_2d(cos, name="cos", device=device).to(dtype=torch.float16).contiguous()
    sin_2d = _rope_cache_to_2d(sin, name="sin", device=device).to(dtype=torch.float16).contiguous()
    position_ids = position_ids.to(device=device, dtype=torch.long).contiguous()

    batch_size = int(query_states.size(0))
    if seq_lens is None:
        seq_lens = torch.full((batch_size,), int(layout.seq_len), dtype=torch.long, device=device)
    else:
        seq_lens = seq_lens.to(device=device, dtype=torch.long).contiguous()
    if token_positions is None:
        token_positions = torch.empty((0,), dtype=torch.long, device=device)
    else:
        token_positions = token_positions.to(device=device, dtype=torch.long).contiguous()

    include_current = current_key_states is not None or current_value_states is not None
    if include_current:
        if current_key_states is None or current_value_states is None:
            raise ValueError("[ASHStaticLayout] current_key_states/current_value_states must be provided together.")
        current_key_states = current_key_states.to(device=device, dtype=torch.float16).contiguous()
        current_value_states = current_value_states.to(device=device, dtype=torch.float16).contiguous()
    else:
        current_key_states = torch.empty((0,), dtype=torch.float16, device=device)
        current_value_states = torch.empty((0,), dtype=torch.float16, device=device)

    if attention_mask is None:
        attention_mask = torch.empty((0,), dtype=torch.float32, device=device)
    else:
        if attention_mask.dtype == torch.bool or not torch.is_floating_point(attention_mask):
            raise TypeError(
                "[ASHStaticLayout] attention_mask must be an additive floating tensor, "
                f"got {attention_mask.dtype}."
            )
        expected_kv_len = int(seq_lens.max().item()) + int(include_current)
        expected_mask_shape = (batch_size, 1, 1, expected_kv_len)
        if attention_mask.dim() != 4 or tuple(attention_mask.shape) != expected_mask_shape:
            raise ValueError(
                "[ASHStaticLayout] attention_mask shape mismatch for ASH fused attention: "
                f"{tuple(attention_mask.shape)} != {expected_mask_shape}."
            )
        attention_mask = attention_mask.to(device=device, dtype=torch.float32).contiguous().clone()
        # Treat standard decoder hard-mask values as true exclusions. ASH padded
        # token reconstructions may be non-finite; skipping excluded columns keeps
        # NaN K/V values from contaminating the online-softmax state.
        hard_masked = torch.isneginf(attention_mask) | (attention_mask <= -1.0e4)
        attention_mask.masked_fill_(hard_masked, float("-inf"))

    return module.ash_fused_attn_ref(
        layout.prefix_q,
        layout.prefix_scale,
        layout.prefix_min,
        layout.normal_q,
        layout.normal_scale,
        layout.normal_min,
        layout.normal_mag,
        layout.split_q,
        layout.split_scale,
        layout.split_min,
        layout.split_mag,
        layout.split_flags,
        layout.normal_index,
        layout.split_index,
        seq_lens,
        query_states,
        k_weight,
        v_weight,
        cos_2d,
        sin_2d,
        position_ids,
        token_positions,
        current_key_states,
        current_value_states,
        attention_mask,
        int(layout.num_layers),
        int(layout.seq_len),
        int(layout.policy.prefix_layers),
        int(layout.policy.base_group_size),
        int(layout.policy.split_group_size),
        int(layout.policy.base_num_groups),
        int(layout.policy.num_normal_groups),
        int(layout.policy.num_split_base_groups),
        int(layout.policy.num_split_physical_groups),
        int(layout.policy.block_tokens),
        int(layout.policy.hidden_dim),
        int(layout.policy.quant_group_size),
        int(layer_idx),
        int(num_heads),
        int(num_key_value_heads),
        int(head_dim),
        float(scale),
        bool(include_current),
    )
