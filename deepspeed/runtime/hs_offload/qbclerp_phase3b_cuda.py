import math
from typing import Optional

import torch

from .qbclerp import QBCLERPCache
from .qbclerp_fused_cuda import load_qbclerp_fused_cuda


def default_num_splits(device: torch.device, batch_size: int, num_kv_heads: int, total_kv_blocks: int) -> int:
    """§3.3 3b: "沿 KV 序列切 split 補滿 block 數" -- aim for at least one block
    per SM across the whole grid (batch * num_kv_heads * num_splits), capped
    at one split per KV block (no point splitting finer than that)."""
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    current_blocks = max(1, batch_size * num_kv_heads)
    return max(1, min(total_kv_blocks, math.ceil(sm_count / current_blocks)))


def qbclerp_phase3b_attention(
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
    num_splits: int = None,
    token_positions: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Phase 3b fully fused decode attention (§3.3 3b): same K-dim tiled
    dequant+LERP -> tensor-core projection -> smem K/V -> in-kernel RoPE
    structure as Phase 3a, but with (1) attention parallelized across a warp
    per q_head (instead of a single thread, cutting register pressure) and
    (2) the KV-block sequence split across `num_splits` blocks per
    (batch, kv_head) to better fill the GPU, merged by a second reduction
    kernel. If ``num_splits`` is omitted, a default is picked from the
    device's SM count (see ``default_num_splits``).

    Same argument contract as ``qbclerp_phase3a_cuda.qbclerp_phase3a_attention``.
    """
    module = load_qbclerp_fused_cuda(verbose=True)
    if module is None:
        raise RuntimeError("[QBCLERPPhase3b] CUDA extension _qbclerp_fused_cuda is not available.")
    cache.validate()
    device = cache.device
    info = cache.layer_to_decode_info.get(int(layer_idx))
    if info is None:
        raise RuntimeError(f"[QBCLERPPhase3b] layer {layer_idx} is not covered by decode metadata.")

    batch_size = int(cache.batch_size)
    block_tokens = int(cache.block_tokens)
    encoded_len = int(cache.seq_len)
    num_compressed_blocks = encoded_len // block_tokens if block_tokens > 0 else 0
    total_kv_blocks = num_compressed_blocks + 1

    if num_splits is None:
        num_splits = default_num_splits(device, batch_size, int(num_key_value_heads), total_kv_blocks)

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

    return module.qbclerp_phase3b_attn(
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
        int(num_splits),
    )


def qbclerp_phase3b_attention_with_projected_current(
    cache: QBCLERPCache,
    *,
    layer_idx: int,
    tail_hidden: torch.Tensor,
    tail_lens: torch.Tensor,
    current_key_rope: torch.Tensor,
    current_value: torch.Tensor,
    weight_k_gemm: torch.Tensor,
    weight_v_gemm: torch.Tensor,
    query_states: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_heads: int,
    num_key_value_heads: int,
    head_dim: int,
    scale: float,
    num_splits: int = None,
    token_positions: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Runtime-integration variant of ``qbclerp_phase3b_attention``.

    The toy/real-D test fixtures feed a *raw* ``current_hidden`` because they
    build the whole decode step from scratch; in the actual HSOffloadRuntime
    integration, the current token's hidden has already gone through the
    model's own ``k_proj``/``v_proj`` (plus RoPE, via the model's
    ``rope_apply_fn``) before HS offload code ever runs -- there is no raw
    current hidden available to re-project, and re-deriving it would be a
    much larger, unrelated change to the model-patch plumbing. So this
    variant projects only the *tail* (the still-uncompressed, never-yet-K/V
    -projected suffix) through the fused kernel, computes the current
    token's contribution directly from its already-projected
    ``current_key_rope``/``current_value`` (a single-token online-softmax
    state is trivial: ``m=score, l=1, out=value``), and folds it in as one
    extra "split" via the same cross-split reduction kernel the multi-split
    path already uses -- exactly the standard flash-decoding "merge one more
    chunk" rule, no new numerics.

    ``current_key_rope``/``current_value``: ``[B, num_kv_heads, 1, head_dim]``,
    fp16. ``current_key_rope`` must already be RoPE'd at the current token's
    position (mirroring how the rebuild path applies RoPE after projection).

    ``token_positions``: optional ``[B, encoded_len + active_len]`` long
    tensor of each past token's real RoPE position (e.g.
    ``self.position_ids_history[:, :past_len]``) -- required for padded
    batches; see ``qbclerp_phase3a_cuda.qbclerp_phase3a_attention``'s
    docstring for why. Does not cover the current token (handled above via
    the already-RoPE'd ``current_key_rope``).
    """
    module = load_qbclerp_fused_cuda(verbose=True)
    if module is None:
        raise RuntimeError("[QBCLERPPhase3b] CUDA extension _qbclerp_fused_cuda is not available.")
    cache.validate()
    device = cache.device
    info = cache.layer_to_decode_info.get(int(layer_idx))
    if info is None:
        raise RuntimeError(f"[QBCLERPPhase3b] layer {layer_idx} is not covered by decode metadata.")

    batch_size = int(cache.batch_size)
    block_tokens = int(cache.block_tokens)
    encoded_len = int(cache.seq_len)
    num_compressed_blocks = encoded_len // block_tokens if block_tokens > 0 else 0
    total_kv_blocks = num_compressed_blocks + 1  # +1: tail-only raw pseudo-block (no current appended here)

    if num_splits is None:
        num_splits = default_num_splits(device, batch_size, int(num_key_value_heads), total_kv_blocks)

    weight_k_gemm = weight_k_gemm.to(device=device, dtype=torch.float16).contiguous()
    weight_v_gemm = weight_v_gemm.to(device=device, dtype=torch.float16).contiguous()
    query_states = query_states.to(device=device, dtype=torch.float16).contiguous()
    cos = cos.to(device=device, dtype=torch.float16).contiguous()
    sin = sin.to(device=device, dtype=torch.float16).contiguous()
    tail_lens = tail_lens.to(device=device, dtype=torch.long)

    max_tail_tokens = int(tail_hidden.size(1))
    raw_hidden = torch.zeros((batch_size, block_tokens, cache.hidden_dim), dtype=torch.float16, device=device)
    raw_hidden[:, :max_tail_tokens, :] = tail_hidden.to(device=device, dtype=torch.float16)
    raw_valid_len = tail_lens.clamp(max=block_tokens).contiguous()

    if token_positions is None:
        token_positions_arg = torch.empty((0,), dtype=torch.long, device=device)
    else:
        token_positions_arg = token_positions.to(device=device, dtype=torch.long).contiguous()

    m_partial, l_partial, out_partial = module.qbclerp_phase3b_project(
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
        token_positions_arg,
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
        int(num_splits),
    )

    kv_group_size = int(num_heads) // int(num_key_value_heads)
    current_key_rope = current_key_rope.to(device=device, dtype=torch.float32)
    current_value = current_value.to(device=device, dtype=torch.float32)
    # [B, num_kv_heads, 1, head_dim] -> [B, num_heads, head_dim]
    k_cur = current_key_rope.squeeze(2).repeat_interleave(kv_group_size, dim=1)
    v_cur = current_value.squeeze(2).repeat_interleave(kv_group_size, dim=1)
    q_f32 = query_states.to(torch.float32)
    score_cur = (q_f32 * k_cur).sum(dim=-1) * float(scale)  # [B, num_heads]

    # Single-token online-softmax base case: m=score, l=1, out=value.
    m_cur = score_cur.unsqueeze(-1)  # [B, num_heads, 1]
    l_cur = torch.ones_like(score_cur).unsqueeze(-1)  # [B, num_heads, 1]
    out_cur = v_cur.unsqueeze(2)  # [B, num_heads, 1, head_dim]

    m_all = torch.cat([m_partial, m_cur], dim=-1).contiguous()
    l_all = torch.cat([l_partial, l_cur], dim=-1).contiguous()
    out_all = torch.cat([out_partial, out_cur], dim=2).contiguous()

    return module.qbclerp_phase3b_reduce(m_all, l_all, out_all, int(num_heads))
