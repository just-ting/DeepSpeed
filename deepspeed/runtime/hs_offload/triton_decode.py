import torch
import triton
import triton.language as tl

@triton.jit
def chunked_decode_attention_kernel(
    Q, K, V, mask_ptr,            
    m_in, l_in, out_in,           
    m_out, l_out, out_out,        
    stride_q_h, stride_q_d,
    stride_k_n, stride_k_h, stride_k_d,
    stride_v_n, stride_v_h, stride_v_d,
    stride_out_h, stride_out_d,
    stride_mask_n,
    chunk_len, 
    head_dim: tl.constexpr, 
    num_kv_groups: tl.constexpr, 
    BLOCK_N: tl.constexpr,
    HAS_MASK: tl.constexpr
):
    head_idx = tl.program_id(0)
    kv_head_idx = head_idx // num_kv_groups 

    # Q + Offset_H + Offset_D
    q_ptrs = Q + head_idx * stride_q_h + tl.arange(0, head_dim) * stride_q_d
    # O + Offset_H + Offset_D
    out_ptrs = out_in + head_idx * stride_out_h + tl.arange(0, head_dim) * stride_out_d

    q = tl.load(q_ptrs)
    m_i = tl.load(m_in + head_idx) # the current max (used in softmax)
    l_i = tl.load(l_in + head_idx) # the sum of denominator (used in softmax)
    out_i = tl.load(out_ptrs)

    for start_n in range(0, chunk_len, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < chunk_len

        k_ptrs = K + offs_n[:, None] * stride_k_n + kv_head_idx * stride_k_h + tl.arange(0, head_dim)[None, :] * stride_k_d
        v_ptrs = V + offs_n[:, None] * stride_v_n + kv_head_idx * stride_v_h + tl.arange(0, head_dim)[None, :] * stride_v_d

        k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)
        v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)

        # Compute attention score: [BLOCK_N]
        scores = tl.sum(q[None, :] * k, axis=1)

        # Mask: e.g. padding
        if HAS_MASK:
            attn_mask = tl.load(mask_ptr + offs_n * stride_mask_n, mask=mask_n, other=float('-inf'))
            scores = scores + attn_mask
        
        scores = tl.where(mask_n, scores, float('-inf'))

        # Online Softmax Accumulation
        m_block = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_block)

        alpha = tl.exp(m_i - m_new)
        beta = tl.exp(scores - m_new)

        l_new = l_i * alpha + tl.sum(beta, axis=0)
        out_new = out_i * alpha + tl.sum(beta[:, None] * v, axis=0)

        m_i = m_new
        l_i = l_new
        out_i = out_new

    tl.store(m_out + head_idx, m_i)
    tl.store(l_out + head_idx, l_i)
    
    out_out_ptrs = out_out + head_idx * stride_out_h + tl.arange(0, head_dim) * stride_out_d
    tl.store(out_out_ptrs, out_i)


def accumulate_attention_chunk(q_scaled, k_chunk, v_chunk, mask_chunk, m_run, l_run, out_run):
    num_heads = q_scaled.shape[0]
    num_kv_heads = k_chunk.shape[1]
    chunk_len = k_chunk.shape[0]
    head_dim = q_scaled.shape[1]
    num_kv_groups = num_heads // num_kv_heads

    BLOCK_N = 64
    grid = (num_heads,)
    
    HAS_MASK = mask_chunk is not None
    mask_ptr = mask_chunk if HAS_MASK else None
    stride_mask_n = mask_chunk.stride(0) if HAS_MASK else 0

    chunked_decode_attention_kernel[grid](
        q_scaled, k_chunk, v_chunk, mask_ptr,
        m_run, l_run, out_run, 
        m_run, l_run, out_run, 
        q_scaled.stride(0), q_scaled.stride(1),
        k_chunk.stride(0), k_chunk.stride(1), k_chunk.stride(2),
        v_chunk.stride(0), v_chunk.stride(1), v_chunk.stride(2),
        out_run.stride(0), out_run.stride(1),
        stride_mask_n,
        chunk_len, 
        head_dim, 
        num_kv_groups, 
        BLOCK_N,
        HAS_MASK
    )

@triton.jit
def fused_chunked_decode_attention_kernel(
    Q, H_past, W_k, W_v, cos_ptr, sin_ptr, mask_ptr,
    m_in, l_in, out_in,
    m_out, l_out, out_out,
    # Strides
    stride_q_h, stride_q_d,
    stride_h_n, stride_h_d,
    stride_wk_d, stride_wk_h, stride_wk_hd,
    stride_wv_d, stride_wv_h, stride_wv_hd,
    stride_cos_n, stride_cos_d,
    stride_sin_n, stride_sin_d,
    stride_out_h, stride_out_d,
    stride_mask_n,
    # Constants
    chunk_len, hidden_dim: tl.constexpr, 
    head_dim: tl.constexpr, HALF_DIM: tl.constexpr, # <--- 傳入編譯期常數 HALF_DIM
    num_kv_groups: tl.constexpr, 
    BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
    HAS_MASK: tl.constexpr
):
    head_idx = tl.program_id(0)
    kv_head_idx = head_idx // num_kv_groups

    # Part Q to q1, q2
    q1_ptrs = Q + head_idx * stride_q_h + tl.arange(0, HALF_DIM) * stride_q_d
    q2_ptrs = Q + head_idx * stride_q_h + (HALF_DIM + tl.arange(0, HALF_DIM)) * stride_q_d
    out_ptrs = out_in + head_idx * stride_out_h + tl.arange(0, head_dim) * stride_out_d
    
    q1 = tl.load(q1_ptrs)
    q2 = tl.load(q2_ptrs)

    m_i = tl.load(m_in + head_idx)
    l_i = tl.load(l_in + head_idx)
    out_i = tl.load(out_ptrs)

    for start_n in range(0, chunk_len, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < chunk_len

        # Initialize accumulate block
        acc_k1 = tl.zeros((BLOCK_N, HALF_DIM), dtype=tl.float32)
        acc_k2 = tl.zeros((BLOCK_N, HALF_DIM), dtype=tl.float32)
        acc_v  = tl.zeros((BLOCK_N, head_dim), dtype=tl.float32)

        for start_d in range(0, hidden_dim, BLOCK_D):
            # Load H
            offs_d = start_d + tl.arange(0, BLOCK_D)
            h_ptrs = H_past + offs_n[:, None] * stride_h_n + offs_d[None, :] * stride_h_d
            h_block = tl.load(h_ptrs, mask=mask_n[:, None], other=0.0)
            
            # Load W_k1, W_k2, W_v
            wk1_ptrs = W_k + offs_d[:, None] * stride_wk_d + kv_head_idx * stride_wk_h + tl.arange(0, HALF_DIM)[None, :] * stride_wk_hd
            wk2_ptrs = W_k + offs_d[:, None] * stride_wk_d + kv_head_idx * stride_wk_h + (HALF_DIM + tl.arange(0, HALF_DIM))[None, :] * stride_wk_hd
            wv_ptrs  = W_v + offs_d[:, None] * stride_wv_d + kv_head_idx * stride_wv_h + tl.arange(0, head_dim)[None, :] * stride_wv_hd
            wk1_block = tl.load(wk1_ptrs)
            wk2_block = tl.load(wk2_ptrs)
            wv_block  = tl.load(wv_ptrs)

            # Dot
            acc_k1 += tl.dot(h_block, wk1_block)
            acc_k2 += tl.dot(h_block, wk2_block)
            acc_v  += tl.dot(h_block, wv_block)

        # RoPE
        cos_ptrs = cos_ptr + offs_n[:, None] * stride_cos_n + tl.arange(0, HALF_DIM)[None, :] * stride_cos_d
        sin_ptrs = sin_ptr + offs_n[:, None] * stride_sin_n + tl.arange(0, HALF_DIM)[None, :] * stride_sin_d

        cos = tl.load(cos_ptrs, mask=mask_n[:, None], other=1.0)
        sin = tl.load(sin_ptrs, mask=mask_n[:, None], other=0.0)

        k_rot_1 = acc_k1 * cos - acc_k2 * sin
        k_rot_2 = acc_k2 * cos + acc_k1 * sin

        # Attention (q1@k1^T + q2@k2^T)
        scores = tl.sum(q1[None, :] * k_rot_1, axis=1) + tl.sum(q2[None, :] * k_rot_2, axis=1)

        if HAS_MASK:
            attn_mask = tl.load(mask_ptr + offs_n * stride_mask_n, mask=mask_n, other=float('-inf'))
            scores = scores + attn_mask
            
        scores = tl.where(mask_n, scores, float('-inf'))

        # Online Softmax Accumulation
        m_block = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_block)

        alpha = tl.exp(m_i - m_new)
        beta = tl.exp(scores - m_new)

        l_new = l_i * alpha + tl.sum(beta, axis=0)
        out_new = out_i * alpha + tl.sum(beta[:, None] * acc_v, axis=0)

        m_i = m_new
        l_i = l_new
        out_i = out_new

    # Write back
    tl.store(m_out + head_idx, m_i)
    tl.store(l_out + head_idx, l_i)
    
    out_out_ptrs = out_out + head_idx * stride_out_h + tl.arange(0, head_dim) * stride_out_d
    tl.store(out_out_ptrs, out_i)

def accumulate_fused_attention_chunk(q_scaled, h_chunk, W_k, W_v, cos, sin, mask_chunk, m_run, l_run, out_run):
    num_heads = q_scaled.shape[0]
    head_dim = q_scaled.shape[1]
    chunk_len = h_chunk.shape[0]
    hidden_dim = h_chunk.shape[1]
    
    num_kv_heads = W_k.shape[1] // head_dim
    num_kv_groups = num_heads // num_kv_heads

    W_k_view = W_k.view(hidden_dim, num_kv_heads, head_dim)
    W_v_view = W_v.view(hidden_dim, num_kv_heads, head_dim)

    # BLOCK_N = 64  
    # BLOCK_D = 128
    BLOCK_N = 32   # Process ? tokens one time
    BLOCK_D = 64   # Process ? dimention one time
    HALF_DIM = head_dim // 2
    grid = (num_heads,)
    
    HAS_MASK = mask_chunk is not None
    mask_ptr = mask_chunk if HAS_MASK else None
    stride_mask_n = mask_chunk.stride(0) if HAS_MASK else 0

    fused_chunked_decode_attention_kernel[grid](
        q_scaled, h_chunk, W_k_view, W_v_view, cos, sin, mask_ptr,
        m_run, l_run, out_run, 
        m_run, l_run, out_run, 
        q_scaled.stride(0), q_scaled.stride(1),
        h_chunk.stride(0), h_chunk.stride(1),
        W_k_view.stride(0), W_k_view.stride(1), W_k_view.stride(2),
        W_v_view.stride(0), W_v_view.stride(1), W_v_view.stride(2),
        cos.stride(0), cos.stride(1),
        sin.stride(0), sin.stride(1),
        out_run.stride(0), out_run.stride(1),
        stride_mask_n,
        chunk_len, hidden_dim, 
        head_dim, HALF_DIM,
        num_kv_groups, 
        BLOCK_N, BLOCK_D, HAS_MASK
    )


def decode_attention_fused_batched(
    query_states,
    key_states,
    value_states,
    hidden_states_past,
    past_lens,
    position_ids_history,
    attention_mask,
    W_k,
    W_v,
    cos_2d,
    sin_2d,
    chunk_size=128,
):
    bsz, num_heads, q_len, head_dim = query_states.shape
    if q_len != 1:
        raise ValueError(f"[HSOffload] Triton fused decode expects q_len=1, got {q_len}.")
    if hidden_states_past.dim() != 3:
        raise ValueError(
            f"[HSOffload] hidden_states_past must have shape [batch, seq, hidden], got {tuple(hidden_states_past.shape)}."
        )
    if past_lens.numel() != bsz:
        raise ValueError(f"[HSOffload] past_lens batch mismatch. Expected {bsz}, got {past_lens.numel()}.")
    if position_ids_history.size(0) != bsz:
        raise ValueError(
            f"[HSOffload] position_ids_history batch mismatch. Expected {bsz}, got {position_ids_history.size(0)}."
        )

    output = torch.empty((bsz, num_heads, q_len, head_dim), device=query_states.device, dtype=query_states.dtype)
    scale = 1.0 / (head_dim ** 0.5)
    half_dim = head_dim // 2

    for batch_idx in range(bsz):
        past_len = int(past_lens[batch_idx].item())
        base_mask = None
        if attention_mask is not None:
            base_mask = attention_mask[batch_idx, 0, 0, : past_len + q_len].contiguous()

        q_scaled = (query_states[batch_idx, :, 0, :].contiguous() * scale)

        m_run = torch.full((num_heads,), float("-inf"), device=query_states.device, dtype=torch.float32)
        l_run = torch.zeros((num_heads,), device=query_states.device, dtype=torch.float32)
        out_run = torch.zeros((num_heads, head_dim), device=query_states.device, dtype=torch.float32)

        if past_len > 0:
            h_past = hidden_states_past[batch_idx, :past_len, :].contiguous()
            batch_position_ids = position_ids_history[batch_idx, :past_len].to(
                device=cos_2d.device, dtype=torch.long
            )
            batch_cos = cos_2d.index_select(0, batch_position_ids).contiguous()[:, :half_dim]
            batch_sin = sin_2d.index_select(0, batch_position_ids).contiguous()[:, :half_dim]

            for start_idx in range(0, past_len, chunk_size):
                end_idx = min(start_idx + chunk_size, past_len)
                mask_chunk = None if base_mask is None else base_mask[start_idx:end_idx].contiguous()
                accumulate_fused_attention_chunk(
                    q_scaled,
                    h_past[start_idx:end_idx],
                    W_k,
                    W_v,
                    batch_cos[start_idx:end_idx],
                    batch_sin[start_idx:end_idx],
                    mask_chunk,
                    m_run,
                    l_run,
                    out_run,
                )

        k_cur = key_states[batch_idx].transpose(0, 1).contiguous()
        v_cur = value_states[batch_idx].transpose(0, 1).contiguous()
        mask_cur = None if base_mask is None else base_mask[past_len : past_len + q_len].contiguous()
        accumulate_attention_chunk(q_scaled, k_cur, v_cur, mask_cur, m_run, l_run, out_run)

        output[batch_idx, :, 0, :] = (out_run / l_run.clamp_min(1e-9).unsqueeze(-1)).to(query_states.dtype)

    return output
