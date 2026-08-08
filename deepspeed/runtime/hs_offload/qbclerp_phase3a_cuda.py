from typing import Optional

import torch

from .qbclerp import QBCLERPCache
from .qbclerp_fused_cuda import load_qbclerp_fused_cuda


def qbclerp_phase3a_attention(
    cache: QBCLERPCache,
    *,
    layer_idx: int,
    tail_hidden: torch.Tensor,
    tail_lens: torch.Tensor,
    current_hidden: torch.Tensor,
    weight_k_gemm: torch.Tensor,
    weight_v_gemm: torch.Tensor,
    query_states: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_heads: int,
    num_key_value_heads: int,
    head_dim: int,
    scale: float,
    token_positions: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Phase 3a fully fused decode attention (§3.3/Step B).

    One kernel launch, grid ``(batch, kv_head)``, covers the whole decode
    step for this layer: K-dim tiled dequant+LERP (or raw fp16 passthrough
    for tail/current) -> tensor-core projection (N=head_dim only, not D_kv)
    -> smem-resident K/V tile -> in-kernel RoPE -> FMA online-softmax
    attention, serially over all KV blocks (no split-K). Hidden and K/V never
    touch global memory.

    ``tail_hidden``: [B, max_tail_tokens, D] fp16 (layer's uncompressed
    active-block suffix, §1.2). ``tail_lens``: [B] long. ``current_hidden``:
    [B, 1, D] fp16, the new token about to be decoded. ``weight_k_gemm`` /
    ``weight_v_gemm``: [hidden_dim, D_kv] fp16 (already transposed from the
    usual nn.Linear ``[out, in]`` layout, §2.5/§4 -- the kernel itself slices
    out this kv_head's ``[hidden_dim, head_dim]`` columns internally).
    ``query_states``: [B, num_heads, head_dim] fp16, already RoPE'd (decode
    q_len=1). ``cos``/``sin``: [rope_seq_len, head_dim] fp16.

    ``token_positions``: optional ``[B, num_compressed_blocks*block_tokens]``
    long tensor giving each past token's *real* RoPE position (the model's
    own ``position_ids``, e.g. ``self.position_ids_history`` in
    runtime.py) -- required whenever the batch is padded (left-padding makes
    position != the token's index in the past sequence). If omitted, the
    kernel falls back to treating the token's index in the past sequence as
    its position directly, which is only correct for unpadded batches (what
    the toy/real-D pytest fixtures use).

    Returns ``[B, num_heads, head_dim]`` fp16 (the q_len=1 attention output).
    """
    module = load_qbclerp_fused_cuda(verbose=True)
    if module is None:
        raise RuntimeError("[QBCLERPPhase3a] CUDA extension _qbclerp_fused_cuda is not available.")
    cache.validate()
    device = cache.device
    info = cache.layer_to_decode_info.get(int(layer_idx))
    if info is None:
        raise RuntimeError(f"[QBCLERPPhase3a] layer {layer_idx} is not covered by decode metadata.")

    batch_size = int(cache.batch_size)
    block_tokens = int(cache.block_tokens)
    encoded_len = int(cache.seq_len)
    num_compressed_blocks = encoded_len // block_tokens if block_tokens > 0 else 0

    weight_k_gemm = weight_k_gemm.to(device=device, dtype=torch.float16).contiguous()
    weight_v_gemm = weight_v_gemm.to(device=device, dtype=torch.float16).contiguous()
    query_states = query_states.to(device=device, dtype=torch.float16).contiguous()
    cos = cos.to(device=device, dtype=torch.float16).contiguous()
    sin = sin.to(device=device, dtype=torch.float16).contiguous()
    tail_lens = tail_lens.to(device=device, dtype=torch.long)

    max_tail_tokens = int(tail_hidden.size(1))
    raw_hidden = torch.zeros((batch_size, block_tokens, cache.hidden_dim), dtype=torch.float16, device=device)
    raw_hidden[:, :max_tail_tokens, :] = tail_hidden.to(device=device, dtype=torch.float16)
    for b in range(batch_size):
        t = int(tail_lens[b].item())
        raw_hidden[b, t, :] = current_hidden[b, 0, :].to(device=device, dtype=torch.float16)
    raw_valid_len = (tail_lens + 1).clamp(max=block_tokens).contiguous()

    if token_positions is None:
        token_positions = torch.empty((0,), dtype=torch.long, device=device)
    else:
        token_positions = token_positions.to(device=device, dtype=torch.long).contiguous()

    return module.qbclerp_phase3a_attn(
        cache.arena.anchor_q4,
        cache.arena.anchor_scale,
        cache.arena.anchor_min,
        cache.arena.curve_q4,
        cache.arena.curve_scale,
        cache.arena.curve_min,
        raw_hidden,
        raw_valid_len,
        weight_k_gemm,
        weight_v_gemm,
        query_states,
        cos,
        sin,
        token_positions,
        batch_size,
        block_tokens,
        int(cache.hidden_dim),
        int(cache.quant_group_size),
        int(cache.num_anchor_slots),
        int(cache.num_segments),
        int(num_compressed_blocks),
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
    )
