from typing import Optional, Tuple

import torch

from .qbclerp import QBCLERPCache
from .qbclerp_fused_cuda import load_qbclerp_fused_cuda
from .triton_decode import accumulate_attention_chunk


def _apply_rope_rotate_half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
    """rotate-half RoPE, matching §2.4 of QBCLERP_FUSE_PLAN.md / ash_fused_attn_ref's k_rope formula.

    x: [..., T, head_dim]; cos/sin: [max_pos, head_dim]; position_ids: [..., T] (broadcastable to x's leading dims).
    """
    head_dim = x.size(-1)
    half = head_dim // 2
    cos_sel = cos[position_ids].to(x.dtype)
    sin_sel = sin[position_ids].to(x.dtype)
    x1 = x[..., :half]
    x2 = x[..., half:]
    rotated = torch.cat([-x2, x1], dim=-1)
    return x * cos_sel + rotated * sin_sel


def qbclerp_fuse_kv_project(
    cache: QBCLERPCache,
    *,
    layer_idx: int,
    raw_hidden: torch.Tensor,
    valid_lens: torch.Tensor,
    weight_k_gemm: torch.Tensor,
    weight_v_gemm: torch.Tensor,
    is_compressed: bool,
    num_blocks: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Low-level binding for the Phase 2 fuse_kv projection kernel (§3.2).

    Fuses INT4 dequant + LERP reconstruction (``is_compressed=True``, reading
    ``cache``'s arena for ``layer_idx``) -- or a plain fp16 passthrough for
    tail/current tokens (``is_compressed=False``, reading ``raw_hidden``) --
    with the KV projection GEMM (tensor cores, fp32 accumulate). The
    reconstructed hidden tile never leaves shared memory/registers; only the
    projected, pre-RoPE K and V tiles (fp32) are written to global memory.

    ``weight_k_gemm``/``weight_v_gemm`` must already be laid out as
    ``[hidden_dim, num_kv_heads*head_dim]`` (i.e. already-dequantized fp16,
    transposed from the usual nn.Linear ``[out, in]`` layout -- see §2.5/§4).

    Returns ``(k_pre_rope_fp32, v_fp32)``, each ``[B, num_blocks*block_tokens, D_kv]``.
    Rows beyond a given batch's ``valid_lens[b]`` (within the last/only block)
    are garbage and must be discarded by the caller.
    """
    module = load_qbclerp_fused_cuda(verbose=True)
    if module is None:
        raise RuntimeError("[QBCLERPFuseKV] CUDA extension _qbclerp_fused_cuda is not available.")
    cache.validate()
    device = cache.device
    info = cache.layer_to_decode_info.get(int(layer_idx))
    if info is None:
        raise RuntimeError(f"[QBCLERPFuseKV] layer {layer_idx} is not covered by decode metadata.")

    raw_hidden = raw_hidden.to(device=device, dtype=torch.float16).contiguous()
    valid_lens = valid_lens.to(device=device, dtype=torch.long).contiguous()
    weight_k_gemm = weight_k_gemm.to(device=device, dtype=torch.float16).contiguous()
    weight_v_gemm = weight_v_gemm.to(device=device, dtype=torch.float16).contiguous()

    k_out, v_out = module.qbclerp_fuse_kv_project(
        cache.arena.anchor_q4,
        cache.arena.anchor_scale,
        cache.arena.anchor_min,
        cache.arena.curve_q4,
        cache.arena.curve_scale,
        cache.arena.curve_min,
        raw_hidden,
        valid_lens,
        weight_k_gemm,
        weight_v_gemm,
        int(cache.batch_size),
        int(cache.block_tokens),
        int(cache.hidden_dim),
        int(cache.quant_group_size),
        int(cache.num_anchor_slots),
        int(cache.num_segments),
        int(num_blocks),
        bool(is_compressed),
        int(bool(info.is_anchor)),
        int(info.anchor_slot) if info.anchor_slot is not None else 0,
        int(info.segment_id) if info.segment_id is not None else 0,
        int(info.left_anchor_slot) if info.left_anchor_slot is not None else 0,
        int(info.right_anchor_slot) if info.right_anchor_slot is not None else 0,
        float(info.alpha) if info.alpha is not None else 0.0,
        float(info.gamma) if info.gamma is not None else 0.0,
    )
    return k_out, v_out


def qbclerp_fuse_kv_decode_attention(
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
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Phase 2 end-to-end decode attention (§3.2): fuse_kv projection (tensor
    core GEMM) for the compressed prefix and for the tail+current tokens,
    RoPE applied to K post-projection (matching the rebuild path's order,
    §7.2), then attention via the existing triton
    ``chunked_decode_attention_kernel`` (FMA-based, no tensor core -- §4).

    ``tail_hidden``: [B, max_tail_tokens, D] fp16 (the layer's uncompressed
    active-block suffix, §1.2). ``tail_lens``: [B] long, valid tail length per
    batch. ``current_hidden``: [B, 1, D] fp16, the new token about to be
    decoded. ``query_states``: [B, num_heads, 1, head_dim] fp16, already
    RoPE'd (projected outside this function, decode q_len=1).
    """
    device = cache.device
    batch_size = int(cache.batch_size)
    block_tokens = int(cache.block_tokens)
    dkv = int(num_key_value_heads * head_dim)
    encoded_len = int(cache.seq_len)
    full_blocks = encoded_len // block_tokens if block_tokens > 0 else 0

    valid_compressed = torch.full((batch_size,), block_tokens, dtype=torch.long, device=device)
    k_chunks = []
    v_chunks = []
    if full_blocks > 0:
        k_enc, v_enc = qbclerp_fuse_kv_project(
            cache,
            layer_idx=layer_idx,
            raw_hidden=torch.empty((batch_size, 0, cache.hidden_dim), dtype=torch.float16, device=device),
            valid_lens=valid_compressed,
            weight_k_gemm=weight_k_gemm,
            weight_v_gemm=weight_v_gemm,
            is_compressed=True,
            num_blocks=full_blocks,
        )
        k_chunks.append(k_enc)
        v_chunks.append(v_enc)

    max_tail_tokens = int(tail_hidden.size(1))
    raw_len = max_tail_tokens + 1
    raw_hidden = torch.zeros((batch_size, raw_len, cache.hidden_dim), dtype=torch.float16, device=device)
    raw_hidden[:, :max_tail_tokens, :] = tail_hidden.to(device=device, dtype=torch.float16)
    tail_lens = tail_lens.to(device=device, dtype=torch.long)
    for b in range(batch_size):
        t = int(tail_lens[b].item())
        raw_hidden[b, t, :] = current_hidden[b, 0, :].to(device=device, dtype=torch.float16)
    raw_valid_lens = (tail_lens + 1).clamp(max=raw_len)
    # block_tokens-sized launch grid (kernel always tiles in units of block_tokens);
    # pad raw_hidden's token dim up to block_tokens so the projection kernel's smem
    # fill loop (which assumes a block_tokens-row tile) stays in-bounds.
    if raw_len < block_tokens:
        pad = torch.zeros((batch_size, block_tokens - raw_len, cache.hidden_dim), dtype=torch.float16, device=device)
        raw_hidden = torch.cat([raw_hidden, pad], dim=1)

    k_raw, v_raw = qbclerp_fuse_kv_project(
        cache,
        layer_idx=layer_idx,
        raw_hidden=raw_hidden,
        valid_lens=raw_valid_lens,
        weight_k_gemm=weight_k_gemm,
        weight_v_gemm=weight_v_gemm,
        is_compressed=False,
        num_blocks=1,
    )

    # RoPE (post-projection, fp16) + concatenation per batch, since tail_lens can
    # differ across the batch even though encoded_len is shared.
    half_dim = head_dim // 2
    cos_half = cos[:, :half_dim] if cos.dim() == 2 else cos
    sin_half = sin[:, :half_dim] if sin.dim() == 2 else sin
    cos_full = torch.cat([cos_half, cos_half], dim=-1) if cos_half.size(-1) == half_dim else cos
    sin_full = torch.cat([sin_half, sin_half], dim=-1) if sin_half.size(-1) == half_dim else sin

    output = torch.empty((batch_size, num_heads, 1, head_dim), device=device, dtype=query_states.dtype)
    q_scaled_all = (query_states[:, :, 0, :].to(torch.float16) * scale).contiguous()

    for b in range(batch_size):
        past_len = encoded_len + int(tail_lens[b].item())
        k_parts = []
        v_parts = []
        if full_blocks > 0:
            k_parts.append(k_chunks[0][b, :encoded_len, :])
            v_parts.append(v_chunks[0][b, :encoded_len, :])
        tail_len_b = int(tail_lens[b].item())
        k_parts.append(k_raw[b, :tail_len_b, :])
        v_parts.append(v_raw[b, :tail_len_b, :])
        k_past = torch.cat(k_parts, dim=0).view(past_len, num_key_value_heads, head_dim)
        v_past = torch.cat(v_parts, dim=0).view(past_len, num_key_value_heads, head_dim)

        positions = torch.arange(past_len, device=device, dtype=torch.long)
        k_past = _apply_rope_rotate_half(
            k_past.to(torch.float16).transpose(0, 1), cos_full, sin_full, positions.unsqueeze(0)
        ).transpose(0, 1).contiguous()  # [past_len, num_kv_heads, head_dim], fp16, post-RoPE
        v_past = v_past.to(torch.float16).contiguous()

        k_cur = k_raw[b, tail_len_b, :].view(1, num_key_value_heads, head_dim).to(torch.float16)
        cur_position = torch.full((1, 1), past_len, device=device, dtype=torch.long)
        k_cur = _apply_rope_rotate_half(k_cur.transpose(0, 1), cos_full, sin_full, cur_position).transpose(0, 1).contiguous()
        v_cur = v_raw[b, tail_len_b, :].view(1, num_key_value_heads, head_dim).to(torch.float16).contiguous()

        base_mask = None
        if attention_mask is not None:
            base_mask = attention_mask[b, 0, 0, : past_len + 1].contiguous()

        m_run = torch.full((num_heads,), float("-inf"), device=device, dtype=torch.float32)
        l_run = torch.zeros((num_heads,), device=device, dtype=torch.float32)
        out_run = torch.zeros((num_heads, head_dim), device=device, dtype=torch.float32)

        q_scaled = q_scaled_all[b].contiguous()
        if past_len > 0:
            mask_chunk = None if base_mask is None else base_mask[:past_len].contiguous()
            accumulate_attention_chunk(q_scaled, k_past, v_past, mask_chunk, m_run, l_run, out_run)
        mask_cur = None if base_mask is None else base_mask[past_len : past_len + 1].contiguous()
        accumulate_attention_chunk(q_scaled, k_cur, v_cur, mask_cur, m_run, l_run, out_run)

        output[b, :, 0, :] = (out_run / l_run.clamp_min(1e-9).unsqueeze(-1)).to(query_states.dtype)

    return output
