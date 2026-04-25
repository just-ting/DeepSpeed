"""Testing-only replay helpers for HS offload attention paths.

Usage:
    Import these helpers from pytest or standalone forensic scripts when you
    need a dense reference path or a replayable explicit-KV attention path.

Example:
    from deepspeed.runtime.hs_offload.testing.replay_attention import (
        reference_hidden_decode_attention_batched,
        replay_explicit_kv_attention_paths,
    )
"""

from __future__ import annotations

from typing import Dict, Optional

import torch


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half_dim = x.shape[-1] // 2
    x1 = x[..., :half_dim]
    x2 = x[..., half_dim:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope_to_past_k(k_past: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (k_past * cos) + (rotate_half(k_past) * sin)


def repeat_kv_heads(k_states: torch.Tensor, num_heads: int) -> torch.Tensor:
    repeat_factor = num_heads // k_states.shape[0]
    if repeat_factor == 1:
        return k_states
    return k_states.repeat_interleave(repeat_factor, dim=0)


def repeat_kv_llama(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def normalize_replay_attention_mask_1d(
    attention_mask: Optional[torch.Tensor],
    total_kv_len: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Optional[torch.Tensor]:
    if attention_mask is None:
        return None
    if attention_mask.dim() == 4:
        if attention_mask.size(0) != 1 or attention_mask.size(1) != 1 or attention_mask.size(2) != 1:
            raise ValueError(
                f"[HSOffload] Expected replay attention_mask with shape [1,1,1,kv], got {tuple(attention_mask.shape)}."
            )
        attention_mask = attention_mask[0, 0, 0]
    elif attention_mask.dim() != 1:
        raise ValueError(
            f"[HSOffload] Expected replay attention_mask with rank 1 or 4, got shape {tuple(attention_mask.shape)}."
        )
    return attention_mask[:total_kv_len].to(device=device, dtype=dtype).contiguous()


def reference_hidden_decode_attention_single(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    hidden_states_past: torch.Tensor,
    past_len: int,
    position_ids_history: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    W_k: torch.Tensor,
    W_v: torch.Tensor,
    cos_2d: torch.Tensor,
    sin_2d: torch.Tensor,
) -> torch.Tensor:
    num_heads, q_len, head_dim = query_states.shape
    if q_len != 1:
        raise ValueError(f"[HSOffload] Reference fused decode expects q_len=1, got {q_len}.")

    num_kv_heads = key_states.shape[0]
    num_kv_groups = num_heads // num_kv_heads
    compute_dtype = query_states.dtype
    h_past = hidden_states_past[:past_len].to(dtype=compute_dtype)
    W_k = W_k.to(dtype=compute_dtype)
    W_v = W_v.to(dtype=compute_dtype)
    query_states = query_states.unsqueeze(0)
    key_states = key_states.unsqueeze(0).to(dtype=compute_dtype)
    value_states = value_states.unsqueeze(0).to(dtype=compute_dtype)

    if past_len > 0:
        k_past = torch.matmul(h_past, W_k).view(1, past_len, num_kv_heads, head_dim).transpose(1, 2).contiguous()
        v_past = torch.matmul(h_past, W_v).view(1, past_len, num_kv_heads, head_dim).transpose(1, 2).contiguous()
        batch_position_ids = position_ids_history[:past_len].to(device=cos_2d.device, dtype=torch.long)
        batch_cos = (
            cos_2d.index_select(0, batch_position_ids).contiguous().unsqueeze(0).unsqueeze(0).to(k_past.device, dtype=k_past.dtype)
        )
        batch_sin = (
            sin_2d.index_select(0, batch_position_ids).contiguous().unsqueeze(0).unsqueeze(0).to(k_past.device, dtype=k_past.dtype)
        )
        k_past = apply_rope_to_past_k(k_past, batch_cos, batch_sin)
        full_k = torch.cat([k_past, key_states], dim=2)
        full_v = torch.cat([v_past, value_states], dim=2)
    else:
        full_k = key_states
        full_v = value_states

    full_k = repeat_kv_llama(full_k, num_kv_groups)
    full_v = repeat_kv_llama(full_v, num_kv_groups)
    attn_weights = torch.matmul(query_states, full_k.transpose(2, 3)) / (head_dim ** 0.5)
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask[: past_len + q_len].view(1, 1, q_len, past_len + q_len).to(
            device=attn_weights.device, dtype=attn_weights.dtype
        )
    attn_weights = torch.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
    attn_output = torch.matmul(attn_weights, full_v)
    return attn_output.squeeze(0)


def reference_hidden_decode_attention_batched(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    hidden_states_past: torch.Tensor,
    past_lens: torch.Tensor,
    position_ids_history: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    W_k: torch.Tensor,
    W_v: torch.Tensor,
    cos_2d: torch.Tensor,
    sin_2d: torch.Tensor,
) -> torch.Tensor:
    bsz = query_states.size(0)
    output = torch.empty_like(query_states)
    for batch_idx in range(bsz):
        base_mask = None
        if attention_mask is not None:
            total_len = int(past_lens[batch_idx].item()) + query_states.shape[2]
            base_mask = attention_mask[batch_idx, 0, 0, :total_len].contiguous()
        output[batch_idx] = reference_hidden_decode_attention_single(
            query_states=query_states[batch_idx].contiguous(),
            key_states=key_states[batch_idx].contiguous(),
            value_states=value_states[batch_idx].contiguous(),
            hidden_states_past=hidden_states_past[batch_idx].contiguous(),
            past_len=int(past_lens[batch_idx].item()),
            position_ids_history=position_ids_history[batch_idx],
            attention_mask=base_mask,
            W_k=W_k,
            W_v=W_v,
            cos_2d=cos_2d,
            sin_2d=sin_2d,
        )
    return output


def reference_explicit_kv_attention_single(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    k_past: torch.Tensor,
    v_past: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
) -> torch.Tensor:
    num_heads, q_len, head_dim = query_states.shape
    if q_len != 1:
        raise ValueError(f"[HSOffload] Explicit-KV reference expects q_len=1, got {q_len}.")

    full_k = torch.cat([k_past, key_states], dim=1)
    full_v = torch.cat([v_past, value_states], dim=1)
    attn_weights = torch.matmul(query_states.unsqueeze(0), full_k.unsqueeze(0).transpose(2, 3)) / (head_dim ** 0.5)
    mask_1d = normalize_replay_attention_mask_1d(attention_mask, full_k.size(1), attn_weights.device, attn_weights.dtype)
    if mask_1d is not None:
        attn_weights = attn_weights + mask_1d.view(1, 1, q_len, full_k.size(1))
    attn_weights = torch.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
    attn_output = torch.matmul(attn_weights, full_v.unsqueeze(0))
    return attn_output.squeeze(0)


def torch_chunked_attention_step(
    q_scaled: torch.Tensor,
    k_chunk: torch.Tensor,
    v_chunk: torch.Tensor,
    mask_chunk: Optional[torch.Tensor],
    m_run: torch.Tensor,
    l_run: torch.Tensor,
    out_run: torch.Tensor,
):
    num_heads = q_scaled.shape[0]
    q_scaled = q_scaled.float()
    k_heads = repeat_kv_heads(k_chunk.permute(1, 0, 2).contiguous(), num_heads).float()
    v_heads = repeat_kv_heads(v_chunk.permute(1, 0, 2).contiguous(), num_heads).float()
    scores = torch.sum(q_scaled[:, None, :] * k_heads, dim=-1)
    if mask_chunk is not None:
        scores = scores + mask_chunk.view(1, -1).to(device=scores.device, dtype=scores.dtype)

    m_block = scores.max(dim=1).values
    m_new = torch.maximum(m_run, m_block)
    alpha = torch.exp(m_run - m_new)
    beta = torch.exp(scores - m_new.unsqueeze(-1))
    l_new = l_run * alpha + beta.sum(dim=1)
    out_new = out_run * alpha.unsqueeze(-1) + torch.einsum("hn,hnd->hd", beta, v_heads)
    return m_new, l_new, out_new


def replay_explicit_kv_attention_paths(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    k_past: torch.Tensor,
    v_past: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    chunk_size: int = 128,
) -> Dict[str, object]:
    from deepspeed.runtime.hs_offload.triton_decode import accumulate_attention_chunk

    num_heads, q_len, head_dim = query_states.shape
    if q_len != 1:
        raise ValueError(f"[HSOffload] Replay helper expects q_len=1, got {q_len}.")
    past_len = int(k_past.shape[1])
    total_kv_len = past_len + q_len
    mask_1d = normalize_replay_attention_mask_1d(attention_mask, total_kv_len, query_states.device, query_states.dtype)

    reference = reference_explicit_kv_attention_single(
        query_states=query_states,
        key_states=key_states,
        value_states=value_states,
        k_past=k_past,
        v_past=v_past,
        attention_mask=mask_1d,
    )

    q_scaled = query_states[:, 0, :].contiguous() * (1.0 / (head_dim ** 0.5))
    past_k_chunkable = k_past.transpose(0, 1).contiguous()
    past_v_chunkable = v_past.transpose(0, 1).contiguous()
    cur_k_chunk = key_states.transpose(0, 1).contiguous()
    cur_v_chunk = value_states.transpose(0, 1).contiguous()

    def _run_chunked(accumulate_fn):
        m_run = torch.full((num_heads,), float("-inf"), device=query_states.device, dtype=torch.float32)
        l_run = torch.zeros((num_heads,), device=query_states.device, dtype=torch.float32)
        out_run = torch.zeros((num_heads, head_dim), device=query_states.device, dtype=torch.float32)
        for start_idx in range(0, past_len, chunk_size):
            end_idx = min(start_idx + chunk_size, past_len)
            chunk_mask = None if mask_1d is None else mask_1d[start_idx:end_idx].contiguous()
            result = accumulate_fn(
                q_scaled,
                past_k_chunkable[start_idx:end_idx],
                past_v_chunkable[start_idx:end_idx],
                chunk_mask,
                m_run,
                l_run,
                out_run,
            )
            if result is not None:
                m_run, l_run, out_run = result
        cur_mask = None if mask_1d is None else mask_1d[past_len:total_kv_len].contiguous()
        result = accumulate_fn(q_scaled, cur_k_chunk, cur_v_chunk, cur_mask, m_run, l_run, out_run)
        if result is not None:
            m_run, l_run, out_run = result
        return (out_run / l_run.clamp_min(1e-9).unsqueeze(-1)).to(query_states.dtype).unsqueeze(1)

    chunked_torch = _run_chunked(torch_chunked_attention_step)

    def _triton_accumulate(q_scaled, k_chunk, v_chunk, mask_chunk, m_run, l_run, out_run):
        accumulate_attention_chunk(q_scaled, k_chunk, v_chunk, mask_chunk, m_run, l_run, out_run)
        return None

    chunked_triton = _run_chunked(_triton_accumulate)

    return {
        "reference": reference,
        "chunked_torch": chunked_torch,
        "chunked_triton": chunked_triton,
        "diff_reference_vs_chunked_torch": float(torch.max(torch.abs(reference.float() - chunked_torch.float())).item()),
        "diff_chunked_torch_vs_triton": float(
            torch.max(torch.abs(chunked_torch.float() - chunked_triton.float())).item()
        ),
        "diff_reference_vs_triton": float(torch.max(torch.abs(reference.float() - chunked_triton.float())).item()),
    }
