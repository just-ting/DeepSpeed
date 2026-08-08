import math
from typing import Optional

import torch

from .qbclerp_fused_cuda import load_qbclerp_fused_cuda


def default_num_splits(device: torch.device, batch_size: int, num_kv_heads: int, past_len: int) -> int:
    """Same intent as qbclerp_phase3b_cuda.default_num_splits: aim for at
    least one block per SM across the whole grid (batch * num_kv_heads *
    num_splits), capped at one split per past token (no point splitting
    finer than that)."""
    if past_len <= 0:
        return 1
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    current_blocks = max(1, batch_size * num_kv_heads)
    return max(1, min(past_len, math.ceil(sm_count / current_blocks)))


def qbclerp_vdelayed_attention_with_current(
    *,
    h_past: torch.Tensor,
    k_past: torch.Tensor,
    query_rope: torch.Tensor,
    h_cur: torch.Tensor,
    current_key_rope: torch.Tensor,
    weight_v_gemm: torch.Tensor,
    num_heads: int,
    num_key_value_heads: int,
    head_dim: int,
    hidden_dim: int,
    scale: float,
    mask_bias_past: Optional[torch.Tensor] = None,
    mask_bias_cur: Optional[torch.Tensor] = None,
    num_splits: Optional[int] = None,
) -> torch.Tensor:
    """rebuild_vdelayed runtime-integration entry point.

    K is already fully realized: ``k_past`` is rebuild's existing
    ``k_proj``-projected, RoPE'd past keys (``[B, num_kv_heads, past_len,
    head_dim]``), and ``current_key_rope`` is the current token's already
    -projected, already-RoPE'd key (``[B, num_kv_heads, 1, head_dim]``) --
    exactly the same inputs rebuild's own attention would consume. ``h_past``
    (``[B, past_len, hidden_dim]``) and ``h_cur`` (``[B, 1, hidden_dim]``) are
    the *un-V-projected* hidden states; V-projection through ``weight_v_gemm``
    (``[hidden_dim, num_kv_heads*head_dim]``, i.e. ``v_proj.weight.t()``) is
    deferred until after the online-softmax normalize, which is exact by
    associativity of matmul:
        softmax(QK^T) @ (H @ W_V) == (softmax(QK^T) @ H) @ W_V

    ``mask_bias_past``/``mask_bias_cur``: optional additive float bias
    (``[B, past_len]`` / ``[B]``), 0 for valid positions and a large negative
    value (e.g. dtype min) for masked ones -- rebuild's own fallback never
    masks internally (it hands raw K/V back to the model's generic attention,
    which applies the caller's attention_mask), but this path computes
    attn_output itself and must replicate that masking explicitly.

    Returns ``attn_output`` shaped ``[B, num_heads, head_dim]``, fp16.
    """
    module = load_qbclerp_fused_cuda(verbose=True)
    if module is None:
        raise RuntimeError("[QBCLERPVDelayed] CUDA extension _qbclerp_fused_cuda is not available.")

    device = h_past.device
    batch_size = int(h_past.size(0))
    past_len = int(h_past.size(1))

    if num_splits is None:
        num_splits = default_num_splits(device, batch_size, int(num_key_value_heads), past_len)

    h_past = h_past.to(device=device, dtype=torch.float16).contiguous()
    k_past = k_past.to(device=device, dtype=torch.float16).contiguous()
    query_rope = query_rope.to(device=device, dtype=torch.float16).contiguous()

    if mask_bias_past is None:
        mask_bias_arg = torch.empty((0,), dtype=torch.float32, device=device)
    else:
        mask_bias_arg = mask_bias_past.to(device=device, dtype=torch.float32).contiguous()

    m_partial, l_partial, u_h_partial = module.qbclerp_vdelayed_project(
        h_past,
        k_past,
        query_rope,
        mask_bias_arg,
        float(scale),
        int(num_heads),
        int(num_key_value_heads),
        int(head_dim),
        int(hidden_dim),
        int(num_splits),
    )

    kv_group_size = int(num_heads) // int(num_key_value_heads)
    # [B, num_kv_heads, 1, head_dim] -> [B, num_heads, head_dim]
    k_cur = current_key_rope.to(device=device, dtype=torch.float32).squeeze(2).repeat_interleave(kv_group_size, dim=1)
    q_f32 = query_rope.to(torch.float32)
    score_cur = (q_f32 * k_cur).sum(dim=-1) * float(scale)  # [B, num_heads]
    if mask_bias_cur is not None:
        score_cur = score_cur + mask_bias_cur.to(device=device, dtype=torch.float32).unsqueeze(-1)

    # Current token folded into the *same* online-softmax as one more split,
    # using h_cur (not an already-projected v_cur) -- the whole point of
    # delayed projection is that nothing gets V-projected before the final
    # GEMV below, including the current token.
    h_cur_f32 = h_cur.to(device=device, dtype=torch.float32).reshape(batch_size, hidden_dim)
    h_cur_per_head = h_cur_f32.unsqueeze(1).expand(batch_size, int(num_heads), hidden_dim)  # broadcast, no copy of data semantics

    m_cur = score_cur.unsqueeze(-1)  # [B, num_heads, 1]
    l_cur = torch.ones_like(score_cur).unsqueeze(-1)  # [B, num_heads, 1]
    u_h_cur = h_cur_per_head.unsqueeze(2).contiguous()  # [B, num_heads, 1, hidden_dim]

    m_all = torch.cat([m_partial, m_cur], dim=-1).contiguous()
    l_all = torch.cat([l_partial, l_cur], dim=-1).contiguous()
    u_h_all = torch.cat([u_h_partial, u_h_cur], dim=2).contiguous()

    u_h_g = module.qbclerp_vdelayed_reduce(m_all, l_all, u_h_all, int(num_heads))  # [B, num_heads, hidden_dim] fp32

    # Final, one-shot V-projection (§ task spec: "投影只在 merge+normalize 之後做
    # 一次"). GQA: each q_head's normalized accumulator is projected through
    # its kv_head's W_V slice. T-independent and cheap -- plain batched GEMM,
    # no custom kernel needed here.
    weight_v_gemm = weight_v_gemm.to(device=device, dtype=torch.float32)
    out = torch.empty((batch_size, int(num_heads), int(head_dim)), dtype=torch.float32, device=device)
    for kv_head in range(int(num_key_value_heads)):
        q_lo = kv_head * kv_group_size
        q_hi = q_lo + kv_group_size
        weight_slice = weight_v_gemm[:, kv_head * int(head_dim):(kv_head + 1) * int(head_dim)]  # [hidden_dim, head_dim]
        out[:, q_lo:q_hi, :] = torch.matmul(u_h_g[:, q_lo:q_hi, :], weight_slice)

    return out.to(torch.float16)


def qbclerp_vdelayed_attention_with_projected_current_value(
    *,
    h_past: torch.Tensor,
    k_past: torch.Tensor,
    query_rope: torch.Tensor,
    current_key_rope: torch.Tensor,
    current_value: torch.Tensor,
    weight_v_gemm: torch.Tensor,
    num_heads: int,
    num_key_value_heads: int,
    head_dim: int,
    hidden_dim: int,
    scale: float,
    mask_bias_past: Optional[torch.Tensor] = None,
    mask_bias_cur: Optional[torch.Tensor] = None,
    num_splits: Optional[int] = None,
) -> torch.Tensor:
    """Runtime-integration variant: the current decode token's hidden state
    is not available in HSOffloadRuntime's call chain (the model patch has
    already run its own k_proj/v_proj before HS offload code sees anything),
    only its already-projected ``current_value`` -- mirroring
    qbclerp_phase3b_attention_with_projected_current's same constraint. This
    is still exact: rather than folding the current token into the same
    hidden-space accumulator (impossible without h_cur), it merges the
    *past-only* online-softmax state with the current token's trivial
    single-step state (``m=score_cur, l=1, out=current_value``) in head_dim
    space *after* projecting the (rescaled) past accumulator through W_V --
    matmul associativity + linearity of the online-softmax merge make this
    identical to folding h_cur in and projecting once at the very end:
        out = (u_h_past_rescaled @ W_V + p_cur * v_cur) / l_g

    Returns ``attn_output`` shaped ``[B, num_heads, head_dim]``, fp16.
    """
    module = load_qbclerp_fused_cuda(verbose=True)
    if module is None:
        raise RuntimeError("[QBCLERPVDelayed] CUDA extension _qbclerp_fused_cuda is not available.")

    device = h_past.device
    batch_size = int(h_past.size(0))
    past_len = int(h_past.size(1))

    if num_splits is None:
        num_splits = default_num_splits(device, batch_size, int(num_key_value_heads), past_len)

    h_past = h_past.to(device=device, dtype=torch.float16).contiguous()
    k_past = k_past.to(device=device, dtype=torch.float16).contiguous()
    query_rope = query_rope.to(device=device, dtype=torch.float16).contiguous()

    if mask_bias_past is None:
        mask_bias_arg = torch.empty((0,), dtype=torch.float32, device=device)
    else:
        mask_bias_arg = mask_bias_past.to(device=device, dtype=torch.float32).contiguous()

    m_partial, l_partial, u_h_partial = module.qbclerp_vdelayed_project(
        h_past,
        k_past,
        query_rope,
        mask_bias_arg,
        float(scale),
        int(num_heads),
        int(num_key_value_heads),
        int(head_dim),
        int(hidden_dim),
        int(num_splits),
    )

    # Cross-split merge over PAST ONLY, left unnormalized (no division by l
    # yet) -- cheap in plain PyTorch since it's only num_splits wide, not
    # past_len wide. Symmetric rescale of l and u_h by the same w_s, exactly
    # like the kernel's own per-token update and qbclerp_vdelayed_reduce_cuda.
    m_g_past = m_partial.amax(dim=-1)  # [B, num_heads]
    w_s = torch.exp(m_partial - m_g_past.unsqueeze(-1))  # [B, num_heads, num_splits]
    l_g_past = (l_partial * w_s).sum(dim=-1)  # [B, num_heads]
    u_h_g_past = (u_h_partial * w_s.unsqueeze(-1)).sum(dim=2)  # [B, num_heads, hidden_dim], fp32

    kv_group_size = int(num_heads) // int(num_key_value_heads)
    # [B, num_kv_heads, 1, head_dim] -> [B, num_heads, head_dim]
    k_cur = current_key_rope.to(device=device, dtype=torch.float32).squeeze(2).repeat_interleave(kv_group_size, dim=1)
    v_cur = current_value.to(device=device, dtype=torch.float32).squeeze(2).repeat_interleave(kv_group_size, dim=1)
    q_f32 = query_rope.to(torch.float32)
    score_cur = (q_f32 * k_cur).sum(dim=-1) * float(scale)  # [B, num_heads]
    if mask_bias_cur is not None:
        score_cur = score_cur + mask_bias_cur.to(device=device, dtype=torch.float32).unsqueeze(1)

    m_g = torch.maximum(m_g_past, score_cur)  # [B, num_heads]
    alpha_past = torch.exp(m_g_past - m_g)
    p_cur = torch.exp(score_cur - m_g)  # current always unmasked -> always > 0, no l_g==0 guard needed
    l_g = l_g_past * alpha_past + p_cur  # [B, num_heads]
    u_h_g_rescaled = u_h_g_past * alpha_past.unsqueeze(-1)  # [B, num_heads, hidden_dim]

    weight_v_gemm = weight_v_gemm.to(device=device, dtype=torch.float32)
    out = torch.empty((batch_size, int(num_heads), int(head_dim)), dtype=torch.float32, device=device)
    for kv_head in range(int(num_key_value_heads)):
        q_lo = kv_head * kv_group_size
        q_hi = q_lo + kv_group_size
        weight_slice = weight_v_gemm[:, kv_head * int(head_dim):(kv_head + 1) * int(head_dim)]  # [hidden_dim, head_dim]
        out[:, q_lo:q_hi, :] = torch.matmul(u_h_g_rescaled[:, q_lo:q_hi, :], weight_slice)

    out = out + p_cur.unsqueeze(-1) * v_cur
    out = out / l_g.unsqueeze(-1)
    return out.to(torch.float16)
