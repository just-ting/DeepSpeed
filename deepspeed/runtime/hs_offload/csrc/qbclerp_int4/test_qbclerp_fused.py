"""Phase 1 fixture for QBCLERP_FUSE_PLAN.md: qbclerp_fused_attn_ref (naive oracle).

Small case (seconds, not a sweep): builds a tiny QBCLERPCache, fills it with
random hidden blocks, encodes it, then checks that the fused CUDA reference
kernel's final attention output matches a plain PyTorch rebuild path
(``qbclerp_decode_layer`` -> KV projection -> RoPE -> softmax attention) built
directly from the same cache. A second, kernel-free test checks the dequant +
LERP formula itself (§2.2/§2.3 of the plan) against ``qbclerp_decode_layer``.
"""

import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[7]
DEEPSPEED_ROOT = REPO_ROOT / "third-party" / "DeepSpeed"
if str(DEEPSPEED_ROOT) not in sys.path:
    sys.path.insert(0, str(DEEPSPEED_ROOT))

from deepspeed.runtime.hs_offload import qbclerp  # noqa: E402
from deepspeed.runtime.hs_offload.qbclerp_fused_cuda import (  # noqa: E402
    load_qbclerp_fused_cuda,
    qbclerp_fused_attn_ref,
)
from deepspeed.runtime.hs_offload.qbclerp_fuse_kv_cuda import (  # noqa: E402
    qbclerp_fuse_kv_decode_attention,
    qbclerp_fuse_kv_project,
)
from deepspeed.runtime.hs_offload.qbclerp_phase3a_cuda import qbclerp_phase3a_attention  # noqa: E402
from deepspeed.runtime.hs_offload.qbclerp_phase3b_cuda import (  # noqa: E402
    qbclerp_phase3b_attention,
    qbclerp_phase3b_attention_with_projected_current,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="QBCLERP fused kernel requires CUDA")

ATOL = 2e-2
RTOL = 2e-2

# Cache geometry: small enough to encode/decode in a few seconds, but large
# enough to exercise both anchor and interior (LERP) layers and a non-full-block
# tail. build_qbclerp_schedule(8, prefix_layers=2, stride=3) -> anchors
# {0,1,4,7}, segments (1,4) and (4,7), so layers {2,3,5,6} are interior.
NUM_LAYERS = 8
PREFIX_LAYERS = 2
STRIDE = 3
HIDDEN_DIM = 64
QUANT_GROUP_SIZE = 32
BLOCK_TOKENS = 64
BATCH_SIZE = 2
NUM_FULL_BLOCKS = 2
TAIL_TOKENS = 5
NUM_HEADS = 8
NUM_KV_HEADS = 4
HEAD_DIM = HIDDEN_DIM // NUM_KV_HEADS  # 16
ENCODED_LEN = NUM_FULL_BLOCKS * BLOCK_TOKENS  # 128
PAST_LEN = ENCODED_LEN + TAIL_TOKENS  # 133


def _build_cache(device):
    torch.manual_seed(0)
    cache = qbclerp.initialize_qbclerp_cache(
        batch_size=BATCH_SIZE,
        num_layers=NUM_LAYERS,
        seq_len=ENCODED_LEN,
        hidden_dim=HIDDEN_DIM,
        stride=STRIDE,
        prefix_layers=PREFIX_LAYERS,
        quant_group_size=QUANT_GROUP_SIZE,
        block_tokens=BLOCK_TOKENS,
        max_seq_len=ENCODED_LEN,
        device=device,
    )
    for block_idx in range(NUM_FULL_BLOCKS):
        for layer_idx in range(NUM_LAYERS):
            hidden_block = torch.randn(BATCH_SIZE, BLOCK_TOKENS, HIDDEN_DIM, dtype=torch.float16, device=device)
            cache.append_layer_block(layer_idx, block_idx, hidden_block)
    cache.finalize_encoded_len(ENCODED_LEN)

    active_blocks = {
        layer_idx: torch.randn(BATCH_SIZE, TAIL_TOKENS, HIDDEN_DIM, dtype=torch.float16, device=device)
        for layer_idx in range(NUM_LAYERS)
    }
    return cache, active_blocks


def _rope_cache(max_pos: int, head_dim: int, device, base: float = 10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    positions = torch.arange(max_pos, dtype=torch.float32, device=device)
    freqs = torch.outer(positions, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
    # x: [B, num_heads, T, head_dim] fp32; cos/sin: [max_pos, head_dim] fp32; position_ids: [B, T].
    # rotate-half convention, matching qbclerp_fused_attn_ref_cuda.cu's k_rope formula.
    head_dim = x.size(-1)
    half = head_dim // 2
    cos_sel = cos[position_ids].unsqueeze(1)
    sin_sel = sin[position_ids].unsqueeze(1)
    x1 = x[..., :half]
    x2 = x[..., half:]
    rotated = torch.cat([-x2, x1], dim=-1)
    return x * cos_sel + rotated * sin_sel


def _reference_attention_output(cache, active_blocks, layer_idx, *, q, k_weight, v_weight, cos, sin, current_hidden):
    device = cache.device
    h_encoded = qbclerp.qbclerp_decode_layer(cache, layer_idx, output_dtype=torch.float16)  # [B, encoded_len, D]
    h_tail = active_blocks[layer_idx]  # [B, tail_tokens, D]
    h_full = torch.cat([h_encoded, h_tail], dim=1).to(torch.float32)  # [B, past_len, D]

    k_full = torch.matmul(h_full, k_weight.to(torch.float32).t())  # [B, past_len, num_kv_heads*head_dim]
    v_full = torch.matmul(h_full, v_weight.to(torch.float32).t())
    k_full = k_full.view(BATCH_SIZE, PAST_LEN, NUM_KV_HEADS, HEAD_DIM).permute(0, 2, 1, 3)  # [B, kvH, T, Dh]
    v_full = v_full.view(BATCH_SIZE, PAST_LEN, NUM_KV_HEADS, HEAD_DIM).permute(0, 2, 1, 3)

    past_positions = torch.arange(PAST_LEN, device=device).unsqueeze(0).expand(BATCH_SIZE, -1)
    k_full = _apply_rope(k_full, cos, sin, past_positions)

    k_cur = torch.matmul(current_hidden.to(torch.float32), k_weight.to(torch.float32).t())
    v_cur = torch.matmul(current_hidden.to(torch.float32), v_weight.to(torch.float32).t())
    k_cur = k_cur.view(BATCH_SIZE, 1, NUM_KV_HEADS, HEAD_DIM).permute(0, 2, 1, 3)  # [B, kvH, 1, Dh]
    v_cur = v_cur.view(BATCH_SIZE, 1, NUM_KV_HEADS, HEAD_DIM).permute(0, 2, 1, 3)
    cur_position = torch.full((BATCH_SIZE, 1), PAST_LEN, device=device, dtype=torch.long)
    k_cur = _apply_rope(k_cur, cos, sin, cur_position)

    k_seq = torch.cat([k_full, k_cur], dim=2)  # [B, kvH, past_len+1, Dh]
    v_seq = torch.cat([v_full, v_cur], dim=2)

    kv_group_size = NUM_HEADS // NUM_KV_HEADS
    k_seq = k_seq.repeat_interleave(kv_group_size, dim=1)  # [B, num_heads, past_len+1, Dh]
    v_seq = v_seq.repeat_interleave(kv_group_size, dim=1)

    scale = 1.0 / (HEAD_DIM ** 0.5)
    scores = torch.matmul(q.to(torch.float32), k_seq.transpose(-1, -2)) * scale  # [B, num_heads, 1, past_len+1]
    attn = torch.softmax(scores, dim=-1)
    out = torch.matmul(attn, v_seq)  # [B, num_heads, 1, Dh]
    return out.to(torch.float16)


def _reference_kv_fp16(cache, active_blocks, layer_idx, *, k_weight, v_weight, cos16, sin16, current_hidden):
    """Production-dtype-aligned rebuild of past+current K/V (§7.2): the KV
    projection itself runs as a real fp16xfp16 matmul (matching
    ``project_and_reshape_past_kv``'s ``target_dtype=compute_dtype`` cast
    *before* projecting), and RoPE is applied to K *after* projection, in
    fp16 -- both ``cos16``/``sin16`` and ``k_weight``/``v_weight`` must
    already be fp16."""
    device = cache.device
    h_encoded = qbclerp.qbclerp_decode_layer(cache, layer_idx, output_dtype=torch.float16)
    h_tail = active_blocks[layer_idx]
    h_full = torch.cat([h_encoded, h_tail], dim=1)  # fp16, NOT upcast to fp32.

    k_full = torch.matmul(h_full, k_weight.t())  # real fp16 x fp16 matmul
    v_full = torch.matmul(h_full, v_weight.t())
    k_full = k_full.view(BATCH_SIZE, PAST_LEN, NUM_KV_HEADS, HEAD_DIM).permute(0, 2, 1, 3)
    v_full = v_full.view(BATCH_SIZE, PAST_LEN, NUM_KV_HEADS, HEAD_DIM).permute(0, 2, 1, 3)

    past_positions = torch.arange(PAST_LEN, device=device).unsqueeze(0).expand(BATCH_SIZE, -1)
    k_full = _apply_rope(k_full, cos16, sin16, past_positions)  # post-projection RoPE, fp16

    k_cur = torch.matmul(current_hidden, k_weight.t())
    v_cur = torch.matmul(current_hidden, v_weight.t())
    k_cur = k_cur.view(BATCH_SIZE, 1, NUM_KV_HEADS, HEAD_DIM).permute(0, 2, 1, 3)
    v_cur = v_cur.view(BATCH_SIZE, 1, NUM_KV_HEADS, HEAD_DIM).permute(0, 2, 1, 3)
    cur_position = torch.full((BATCH_SIZE, 1), PAST_LEN, device=device, dtype=torch.long)
    k_cur = _apply_rope(k_cur, cos16, sin16, cur_position)

    return k_full, v_full, k_cur, v_cur


def _reference_attention_output_fp16(cache, active_blocks, layer_idx, *, q, k_weight, v_weight, cos, sin, current_hidden):
    cos16, sin16 = cos.to(torch.float16), sin.to(torch.float16)
    k_full, v_full, k_cur, v_cur = _reference_kv_fp16(
        cache, active_blocks, layer_idx,
        k_weight=k_weight, v_weight=v_weight, cos16=cos16, sin16=sin16, current_hidden=current_hidden,
    )
    k_seq = torch.cat([k_full, k_cur], dim=2)  # [B, kvH, past_len+1, Dh]
    v_seq = torch.cat([v_full, v_cur], dim=2)

    kv_group_size = NUM_HEADS // NUM_KV_HEADS
    k_seq = k_seq.repeat_interleave(kv_group_size, dim=1)
    v_seq = v_seq.repeat_interleave(kv_group_size, dim=1)

    scale = 1.0 / (HEAD_DIM ** 0.5)
    scores = torch.matmul(q.to(torch.float32), k_seq.to(torch.float32).transpose(-1, -2)) * scale
    attn = torch.softmax(scores, dim=-1)
    out = torch.matmul(attn, v_seq.to(torch.float32))
    return out.to(torch.float16)


@pytest.fixture(scope="module")
def fused_module():
    module = load_qbclerp_fused_cuda(verbose=True)
    if module is None:
        pytest.skip("[QBCLERPFused] _qbclerp_fused_cuda extension is not built; run setup.py build_ext --inplace first.")
    return module


@pytest.mark.parametrize("layer_idx", list(range(NUM_LAYERS)))
def test_qbclerp_fused_attn_ref_matches_rebuild(fused_module, layer_idx):
    device = torch.device("cuda")
    cache, active_blocks = _build_cache(device)
    info = cache.layer_to_decode_info[layer_idx]

    torch.manual_seed(100 + layer_idx)
    k_weight = torch.randn(NUM_KV_HEADS * HEAD_DIM, HIDDEN_DIM, dtype=torch.float16, device=device) * 0.05
    v_weight = torch.randn(NUM_KV_HEADS * HEAD_DIM, HIDDEN_DIM, dtype=torch.float16, device=device) * 0.05
    q = torch.randn(BATCH_SIZE, NUM_HEADS, 1, HEAD_DIM, dtype=torch.float16, device=device)
    current_hidden = torch.randn(BATCH_SIZE, 1, HIDDEN_DIM, dtype=torch.float16, device=device)

    cos, sin = _rope_cache(PAST_LEN + 1, HEAD_DIM, device)
    cur_position = torch.full((BATCH_SIZE, 1), PAST_LEN, device=device, dtype=torch.long)
    q_roped = _apply_rope(q.to(torch.float32), cos, sin, cur_position).to(torch.float16)

    ref_out = _reference_attention_output(
        cache,
        active_blocks,
        layer_idx,
        q=q_roped,
        k_weight=k_weight,
        v_weight=v_weight,
        cos=cos,
        sin=sin,
        current_hidden=current_hidden,
    )

    current_k = torch.matmul(current_hidden.to(torch.float32), k_weight.to(torch.float32).t())
    current_k = current_k.view(BATCH_SIZE, 1, NUM_KV_HEADS, HEAD_DIM).permute(0, 2, 1, 3)
    current_k = _apply_rope(current_k, cos, sin, cur_position).to(torch.float16)
    current_v = torch.matmul(current_hidden.to(torch.float32), v_weight.to(torch.float32).t())
    current_v = current_v.view(BATCH_SIZE, 1, NUM_KV_HEADS, HEAD_DIM).permute(0, 2, 1, 3).to(torch.float16)

    seq_lens = torch.full((BATCH_SIZE,), PAST_LEN, dtype=torch.long, device=device)

    kernel_out = qbclerp_fused_attn_ref(
        cache,
        layer_idx=layer_idx,
        active_blocks=active_blocks[layer_idx],
        query_states=q_roped,
        k_weight=k_weight,
        v_weight=v_weight,
        cos=cos,
        sin=sin,
        num_heads=NUM_HEADS,
        num_key_value_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        scale=1.0 / (HEAD_DIM ** 0.5),
        seq_lens=seq_lens,
        current_key_states=current_k,
        current_value_states=current_v,
    )

    assert kernel_out.shape == ref_out.shape
    assert torch.allclose(kernel_out, ref_out, atol=ATOL, rtol=RTOL), (
        f"layer={layer_idx} is_anchor={info.is_anchor} "
        f"max_abs_diff={(kernel_out.float() - ref_out.float()).abs().max().item()}"
    )


@pytest.mark.parametrize("layer_idx", list(range(NUM_LAYERS)))
def test_qbclerp_dequant_lerp_matches_decode_layer(layer_idx):
    """Kernel-free sanity check: re-derive §2.2/§2.3's formula in plain PyTorch
    straight from the raw arena tensors and confirm it reproduces
    ``qbclerp_decode_layer`` exactly. This pins down the formula the CUDA
    kernel is implementing, independent of the compiled extension."""
    device = torch.device("cuda")
    cache, _ = _build_cache(device)
    info = cache.layer_to_decode_info[layer_idx]
    expected = qbclerp.qbclerp_decode_layer(cache, layer_idx, output_dtype=torch.float16)

    if info.is_anchor:
        actual = qbclerp._decode_anchor_slot(cache, info.anchor_slot, output_dtype=torch.float16)
    else:
        h_left = qbclerp._decode_anchor_slot(cache, info.left_anchor_slot, output_dtype=torch.float32)
        h_right = qbclerp._decode_anchor_slot(cache, info.right_anchor_slot, output_dtype=torch.float32)
        curve = qbclerp._decode_curve_slot(cache, info.segment_id, output_dtype=torch.float32)
        actual = ((1.0 - info.alpha) * h_left + info.alpha * h_right + info.gamma * curve).to(torch.float16)

    assert torch.equal(actual, expected)


@pytest.mark.parametrize("layer_idx", list(range(NUM_LAYERS)))
def test_qbclerp_fuse_kv_matches_project_and_reshape_past_kv(fused_module, layer_idx):
    """Phase 2 pass gate 1 (§3.2/§7.2): K/V produced by the fuse_kv tensor-core
    projection kernel (dequant+LERP fused for the compressed prefix, plain
    fp16 passthrough for tail+current) must match a fp16-projection rebuild
    -- the same dtype convention ``project_and_reshape_past_kv`` uses in
    production -- with RoPE applied to K after projection on both sides."""
    device = torch.device("cuda")
    cache, active_blocks = _build_cache(device)

    torch.manual_seed(200 + layer_idx)
    k_weight = torch.randn(NUM_KV_HEADS * HEAD_DIM, HIDDEN_DIM, dtype=torch.float16, device=device) * 0.05
    v_weight = torch.randn(NUM_KV_HEADS * HEAD_DIM, HIDDEN_DIM, dtype=torch.float16, device=device) * 0.05
    current_hidden = torch.randn(BATCH_SIZE, 1, HIDDEN_DIM, dtype=torch.float16, device=device)
    cos, sin = _rope_cache(PAST_LEN + 1, HEAD_DIM, device)
    cos16, sin16 = cos.to(torch.float16), sin.to(torch.float16)

    k_full_ref, v_full_ref, k_cur_ref, v_cur_ref = _reference_kv_fp16(
        cache, active_blocks, layer_idx,
        k_weight=k_weight, v_weight=v_weight, cos16=cos16, sin16=sin16, current_hidden=current_hidden,
    )

    weight_k_gemm = k_weight.t().contiguous()  # [hidden_dim, D_kv], as the kernel expects (§4).
    weight_v_gemm = v_weight.t().contiguous()

    valid_compressed = torch.full((BATCH_SIZE,), BLOCK_TOKENS, dtype=torch.long, device=device)
    k_enc_raw, v_enc_raw = qbclerp_fuse_kv_project(
        cache,
        layer_idx=layer_idx,
        raw_hidden=torch.empty((BATCH_SIZE, 0, HIDDEN_DIM), dtype=torch.float16, device=device),
        valid_lens=valid_compressed,
        weight_k_gemm=weight_k_gemm,
        weight_v_gemm=weight_v_gemm,
        is_compressed=True,
        num_blocks=NUM_FULL_BLOCKS,
    )
    k_enc = k_enc_raw[:, :ENCODED_LEN, :].to(torch.float16)
    v_enc = v_enc_raw[:, :ENCODED_LEN, :].to(torch.float16)

    raw_hidden = torch.zeros((BATCH_SIZE, BLOCK_TOKENS, HIDDEN_DIM), dtype=torch.float16, device=device)
    raw_hidden[:, :TAIL_TOKENS, :] = active_blocks[layer_idx]
    raw_hidden[:, TAIL_TOKENS, :] = current_hidden[:, 0, :]
    raw_valid_lens = torch.full((BATCH_SIZE,), TAIL_TOKENS + 1, dtype=torch.long, device=device)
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
    k_tail = k_raw[:, :TAIL_TOKENS, :].to(torch.float16)
    v_tail = v_raw[:, :TAIL_TOKENS, :].to(torch.float16)
    k_cur_kernel = k_raw[:, TAIL_TOKENS, :].to(torch.float16)
    v_cur_kernel = v_raw[:, TAIL_TOKENS, :].to(torch.float16)

    k_past_kernel = torch.cat([k_enc, k_tail], dim=1).view(BATCH_SIZE, PAST_LEN, NUM_KV_HEADS, HEAD_DIM).permute(0, 2, 1, 3)
    v_past_kernel = torch.cat([v_enc, v_tail], dim=1).view(BATCH_SIZE, PAST_LEN, NUM_KV_HEADS, HEAD_DIM).permute(0, 2, 1, 3)

    past_positions = torch.arange(PAST_LEN, device=device).unsqueeze(0).expand(BATCH_SIZE, -1)
    k_past_kernel = _apply_rope(k_past_kernel, cos16, sin16, past_positions)

    k_cur_kernel = k_cur_kernel.view(BATCH_SIZE, 1, NUM_KV_HEADS, HEAD_DIM).permute(0, 2, 1, 3)
    v_cur_kernel = v_cur_kernel.view(BATCH_SIZE, 1, NUM_KV_HEADS, HEAD_DIM).permute(0, 2, 1, 3)
    cur_position = torch.full((BATCH_SIZE, 1), PAST_LEN, device=device, dtype=torch.long)
    k_cur_kernel = _apply_rope(k_cur_kernel, cos16, sin16, cur_position)

    k_past_diff = (k_past_kernel.float() - k_full_ref.float()).abs().max().item()
    v_past_diff = (v_past_kernel.float() - v_full_ref.float()).abs().max().item()
    k_cur_diff = (k_cur_kernel.float() - k_cur_ref.float()).abs().max().item()
    v_cur_diff = (v_cur_kernel.float() - v_cur_ref.float()).abs().max().item()

    assert torch.allclose(k_past_kernel, k_full_ref, atol=ATOL, rtol=RTOL), f"K past max_abs_diff={k_past_diff}"
    assert torch.allclose(v_past_kernel, v_full_ref, atol=ATOL, rtol=RTOL), f"V past max_abs_diff={v_past_diff}"
    assert torch.allclose(k_cur_kernel, k_cur_ref, atol=ATOL, rtol=RTOL), f"K cur max_abs_diff={k_cur_diff}"
    assert torch.allclose(v_cur_kernel, v_cur_ref, atol=ATOL, rtol=RTOL), f"V cur max_abs_diff={v_cur_diff}"


@pytest.mark.parametrize("layer_idx", list(range(NUM_LAYERS)))
def test_qbclerp_fuse_kv_attention_matches_rebuild(fused_module, layer_idx):
    """Phase 2 pass gate 2 (§3.2): final attention output through the fuse_kv
    projection kernel + the existing triton chunked_decode_attention_kernel
    must match the fp16-projection rebuild path."""
    device = torch.device("cuda")
    cache, active_blocks = _build_cache(device)

    torch.manual_seed(300 + layer_idx)
    k_weight = torch.randn(NUM_KV_HEADS * HEAD_DIM, HIDDEN_DIM, dtype=torch.float16, device=device) * 0.05
    v_weight = torch.randn(NUM_KV_HEADS * HEAD_DIM, HIDDEN_DIM, dtype=torch.float16, device=device) * 0.05
    q = torch.randn(BATCH_SIZE, NUM_HEADS, 1, HEAD_DIM, dtype=torch.float16, device=device)
    current_hidden = torch.randn(BATCH_SIZE, 1, HIDDEN_DIM, dtype=torch.float16, device=device)

    cos, sin = _rope_cache(PAST_LEN + 1, HEAD_DIM, device)
    cur_position = torch.full((BATCH_SIZE, 1), PAST_LEN, device=device, dtype=torch.long)
    q_roped = _apply_rope(q.to(torch.float32), cos, sin, cur_position).to(torch.float16)

    ref_out = _reference_attention_output_fp16(
        cache, active_blocks, layer_idx,
        q=q_roped, k_weight=k_weight, v_weight=v_weight, cos=cos, sin=sin, current_hidden=current_hidden,
    )

    weight_k_gemm = k_weight.t().contiguous()
    weight_v_gemm = v_weight.t().contiguous()
    tail_lens = torch.full((BATCH_SIZE,), TAIL_TOKENS, dtype=torch.long, device=device)

    kernel_out = qbclerp_fuse_kv_decode_attention(
        cache,
        layer_idx=layer_idx,
        tail_hidden=active_blocks[layer_idx],
        tail_lens=tail_lens,
        current_hidden=current_hidden,
        weight_k_gemm=weight_k_gemm,
        weight_v_gemm=weight_v_gemm,
        query_states=q_roped,
        cos=cos,
        sin=sin,
        num_heads=NUM_HEADS,
        num_key_value_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        scale=1.0 / (HEAD_DIM ** 0.5),
    )

    assert kernel_out.shape == ref_out.shape
    diff = (kernel_out.float() - ref_out.float()).abs().max().item()
    assert torch.allclose(kernel_out, ref_out, atol=ATOL, rtol=RTOL), f"layer={layer_idx} max_abs_diff={diff}"


# ---------------------------------------------------------------------------
# §7.3: real-D smem blocker probe (Phase 3 prerequisite).
#
# Phase 2's fuse_kv projection kernel stages the WHOLE H[block_tokens, D] tile
# in dynamic shared memory. At toy D=64 (the suite above) that's 8KB and is
# invisible. At a real model's D this is the §3.3 hard blocker that Phase 3a's
# K-dim tiling exists to remove. This test deliberately runs the *current*
# (untiled) fuse_kv kernel at a real D and compares against the §7.1
# fp16-accum reference -- until tiling lands, it is expected to fail at
# kernel launch (smem request exceeds the device's per-block budget).
# ---------------------------------------------------------------------------

REAL_D_HIDDEN_DIM = 4096  # Llama-2-7b hidden_dim
REAL_D_NUM_KV_HEADS = 32
REAL_D_HEAD_DIM = 128  # Llama-2-7b: D_kv = 32*128 = 4096
REAL_D_NUM_HEADS = 32
REAL_D_QUANT_GROUP_SIZE = 128
REAL_D_BLOCK_TOKENS = 64
REAL_D_NUM_LAYERS = 2
REAL_D_PREFIX_LAYERS = 2  # both layers are anchors -> no interior/segment plumbing needed for this probe.
REAL_D_BATCH_SIZE = 1
REAL_D_NUM_FULL_BLOCKS = 1
REAL_D_ENCODED_LEN = REAL_D_NUM_FULL_BLOCKS * REAL_D_BLOCK_TOKENS

# Mirrors qbclerp_fuse_kv_project_kernel's smem_bytes calculation exactly
# (qbclerp_fuse_kv_project_cuda.cu): the whole H[block_tokens, hidden_dim]
# fp16 tile, no K-dim tiling yet.
REAL_D_REQUESTED_SMEM_BYTES = REAL_D_BLOCK_TOKENS * REAL_D_HIDDEN_DIM * 2


def _build_real_d_cache(device):
    torch.manual_seed(0)
    cache = qbclerp.initialize_qbclerp_cache(
        batch_size=REAL_D_BATCH_SIZE,
        num_layers=REAL_D_NUM_LAYERS,
        seq_len=REAL_D_ENCODED_LEN,
        hidden_dim=REAL_D_HIDDEN_DIM,
        stride=1,
        prefix_layers=REAL_D_PREFIX_LAYERS,
        quant_group_size=REAL_D_QUANT_GROUP_SIZE,
        block_tokens=REAL_D_BLOCK_TOKENS,
        max_seq_len=REAL_D_ENCODED_LEN,
        device=device,
    )
    for block_idx in range(REAL_D_NUM_FULL_BLOCKS):
        for layer_idx in range(REAL_D_NUM_LAYERS):
            hidden_block = torch.randn(
                REAL_D_BATCH_SIZE, REAL_D_BLOCK_TOKENS, REAL_D_HIDDEN_DIM, dtype=torch.float16, device=device
            )
            cache.append_layer_block(layer_idx, block_idx, hidden_block)
    cache.finalize_encoded_len(REAL_D_ENCODED_LEN)
    return cache


@pytest.mark.xfail(
    strict=True,
    reason="§3.3 blocker: Phase 2's fuse_kv stages the whole H[block_tokens,D] tile in smem "
    "(512KB at D=4096) and exceeds this device's 99KB opt-in cap at kernel launch -- this is "
    "exactly the blocker Phase 3a's K-dim tiling exists to remove. Kept as a permanent xfail "
    "record so the suite's all-green signal stays meaningful (it would XPASS if Phase 2 were "
    "ever changed to no longer hit this, which should not happen without a deliberate redesign).",
)
def test_qbclerp_fuse_kv_real_dim_smem_blocker(fused_module):
    """§7.3 pass gate: fuse_kv projection at a real D=4096, vs. a fp16-accum
    (real fp16xfp16 matmul, §7.1) reference. No RoPE/tail/current here --
    those are already covered by the toy-D suite above; this probe isolates
    the smem sizing issue §3.3 flags. Expected to fail at kernel launch until
    Phase 3a's K-dim tiling lands; once it lands this should go green with
    K/V max abs diff around the same ~1e-3 ballpark as the toy-D Phase 2 test."""
    device = torch.device("cuda")
    cache = _build_real_d_cache(device)

    props = torch.cuda.get_device_properties(device)
    max_optin_smem = int(getattr(props, "shared_memory_per_block_optin", props.shared_memory_per_block))
    print(
        f"\n[QBCLERPFuseKV][real-D] requested smem = {REAL_D_REQUESTED_SMEM_BYTES} bytes "
        f"({REAL_D_REQUESTED_SMEM_BYTES / 1024:.0f} KB); "
        f"device max opt-in smem/block = {max_optin_smem} bytes ({max_optin_smem / 1024:.0f} KB)"
    )

    torch.manual_seed(400)
    k_weight = torch.randn(
        REAL_D_NUM_KV_HEADS * REAL_D_HEAD_DIM, REAL_D_HIDDEN_DIM, dtype=torch.float16, device=device
    ) * 0.01
    v_weight = torch.randn_like(k_weight) * 0.01
    weight_k_gemm = k_weight.t().contiguous()
    weight_v_gemm = v_weight.t().contiguous()

    h_encoded = qbclerp.qbclerp_decode_layer(cache, 0, output_dtype=torch.float16)  # [B, encoded_len, D] fp16
    k_ref = torch.matmul(h_encoded, k_weight.t())  # real fp16 x fp16 matmul, §7.1 fp16-accum reference
    v_ref = torch.matmul(h_encoded, v_weight.t())
    k_ref = k_ref.view(REAL_D_BATCH_SIZE, REAL_D_ENCODED_LEN, REAL_D_NUM_KV_HEADS, REAL_D_HEAD_DIM)
    v_ref = v_ref.view(REAL_D_BATCH_SIZE, REAL_D_ENCODED_LEN, REAL_D_NUM_KV_HEADS, REAL_D_HEAD_DIM)

    valid_lens = torch.full((REAL_D_BATCH_SIZE,), REAL_D_BLOCK_TOKENS, dtype=torch.long, device=device)
    k_out, v_out = qbclerp_fuse_kv_project(
        cache,
        layer_idx=0,
        raw_hidden=torch.empty((REAL_D_BATCH_SIZE, 0, REAL_D_HIDDEN_DIM), dtype=torch.float16, device=device),
        valid_lens=valid_lens,
        weight_k_gemm=weight_k_gemm,
        weight_v_gemm=weight_v_gemm,
        is_compressed=True,
        num_blocks=REAL_D_NUM_FULL_BLOCKS,
    )
    k_out = k_out[:, :REAL_D_ENCODED_LEN, :].view(
        REAL_D_BATCH_SIZE, REAL_D_ENCODED_LEN, REAL_D_NUM_KV_HEADS, REAL_D_HEAD_DIM
    ).to(torch.float16)
    v_out = v_out[:, :REAL_D_ENCODED_LEN, :].view(
        REAL_D_BATCH_SIZE, REAL_D_ENCODED_LEN, REAL_D_NUM_KV_HEADS, REAL_D_HEAD_DIM
    ).to(torch.float16)

    k_diff = (k_out.float() - k_ref.float()).abs().max().item()
    v_diff = (v_out.float() - v_ref.float()).abs().max().item()
    assert torch.allclose(k_out, k_ref, atol=ATOL, rtol=RTOL), f"K real-D max_abs_diff={k_diff}"
    assert torch.allclose(v_out, v_ref, atol=ATOL, rtol=RTOL), f"V real-D max_abs_diff={v_diff}"


# ---------------------------------------------------------------------------
# Phase 3a (§3.3, Step B): K-dim tiled, fully fused decode attention.
# Hidden and K/V never touch global memory; one kernel launch per layer,
# grid (batch, kv_head), serial over KV blocks + in-kernel online softmax.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layer_idx", list(range(NUM_LAYERS)))
def test_qbclerp_phase3a_matches_rebuild(fused_module, layer_idx):
    """toy-D pass gate: Phase 3a output vs. both the §7.1 fp16-accum reference
    (expect ~1e-3) and the Phase 1 fp32 oracle (expect ~1e-2, not a
    regression -- see §7.1's "don't chase the phantom regression" note)."""
    device = torch.device("cuda")
    cache, active_blocks = _build_cache(device)

    torch.manual_seed(500 + layer_idx)
    k_weight = torch.randn(NUM_KV_HEADS * HEAD_DIM, HIDDEN_DIM, dtype=torch.float16, device=device) * 0.05
    v_weight = torch.randn(NUM_KV_HEADS * HEAD_DIM, HIDDEN_DIM, dtype=torch.float16, device=device) * 0.05
    q = torch.randn(BATCH_SIZE, NUM_HEADS, 1, HEAD_DIM, dtype=torch.float16, device=device)
    current_hidden = torch.randn(BATCH_SIZE, 1, HIDDEN_DIM, dtype=torch.float16, device=device)

    cos, sin = _rope_cache(PAST_LEN + 1, HEAD_DIM, device)
    cur_position = torch.full((BATCH_SIZE, 1), PAST_LEN, device=device, dtype=torch.long)
    q_roped = _apply_rope(q.to(torch.float32), cos, sin, cur_position).to(torch.float16)

    ref_fp32 = _reference_attention_output(
        cache, active_blocks, layer_idx,
        q=q_roped, k_weight=k_weight, v_weight=v_weight, cos=cos, sin=sin, current_hidden=current_hidden,
    )
    ref_fp16 = _reference_attention_output_fp16(
        cache, active_blocks, layer_idx,
        q=q_roped, k_weight=k_weight, v_weight=v_weight, cos=cos, sin=sin, current_hidden=current_hidden,
    )

    weight_k_gemm = k_weight.t().contiguous()
    weight_v_gemm = v_weight.t().contiguous()
    tail_lens = torch.full((BATCH_SIZE,), TAIL_TOKENS, dtype=torch.long, device=device)

    kernel_out = qbclerp_phase3a_attention(
        cache,
        layer_idx=layer_idx,
        tail_hidden=active_blocks[layer_idx],
        tail_lens=tail_lens,
        current_hidden=current_hidden,
        weight_k_gemm=weight_k_gemm,
        weight_v_gemm=weight_v_gemm,
        query_states=q_roped[:, :, 0, :],
        cos=cos,
        sin=sin,
        num_heads=NUM_HEADS,
        num_key_value_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        scale=1.0 / (HEAD_DIM ** 0.5),
    ).view(BATCH_SIZE, NUM_HEADS, 1, HEAD_DIM)

    diff_fp32 = (kernel_out.float() - ref_fp32.float()).abs().max().item()
    diff_fp16 = (kernel_out.float() - ref_fp16.float()).abs().max().item()
    assert torch.allclose(kernel_out, ref_fp32, atol=ATOL, rtol=RTOL), f"layer={layer_idx} vs fp32 oracle max_abs_diff={diff_fp32}"
    assert torch.allclose(kernel_out, ref_fp16, atol=ATOL, rtol=RTOL), f"layer={layer_idx} vs fp16-accum ref max_abs_diff={diff_fp16}"


REAL_D_TAIL_TOKENS = 3
REAL_D_PAST_LEN = REAL_D_ENCODED_LEN + REAL_D_TAIL_TOKENS


def test_qbclerp_phase3a_real_dim_matches_fp16_reference(fused_module):
    """§7.3 pass gate (Phase 3a): the K-dim tiled, fully fused kernel must run
    at a real D=4096 -- exactly where Phase 2's untiled fuse_kv kernel fails
    at launch (test_qbclerp_fuse_kv_real_dim_smem_blocker above, kept as a
    permanent record of that blocker) -- and match the §7.1 fp16-accum
    reference, including the tail+current raw-tiling path."""
    device = torch.device("cuda")
    cache = _build_real_d_cache(device)

    torch.manual_seed(401)
    k_weight = torch.randn(
        REAL_D_NUM_KV_HEADS * REAL_D_HEAD_DIM, REAL_D_HIDDEN_DIM, dtype=torch.float16, device=device
    ) * 0.01
    v_weight = torch.randn_like(k_weight) * 0.01
    tail_hidden = torch.randn(
        REAL_D_BATCH_SIZE, REAL_D_TAIL_TOKENS, REAL_D_HIDDEN_DIM, dtype=torch.float16, device=device
    )
    current_hidden = torch.randn(REAL_D_BATCH_SIZE, 1, REAL_D_HIDDEN_DIM, dtype=torch.float16, device=device)
    q = torch.randn(REAL_D_BATCH_SIZE, REAL_D_NUM_HEADS, 1, REAL_D_HEAD_DIM, dtype=torch.float16, device=device)

    cos, sin = _rope_cache(REAL_D_PAST_LEN + 1, REAL_D_HEAD_DIM, device)
    cos16, sin16 = cos.to(torch.float16), sin.to(torch.float16)
    cur_position = torch.full((REAL_D_BATCH_SIZE, 1), REAL_D_PAST_LEN, device=device, dtype=torch.long)
    q_roped = _apply_rope(q.to(torch.float32), cos, sin, cur_position).to(torch.float16)

    # §7.1 fp16-accum reference, written out directly (the toy-D helpers above
    # are hard-coded to BATCH_SIZE/NUM_KV_HEADS/etc.): real fp16xfp16 matmul
    # projection, RoPE applied post-projection, softmax accumulated in fp32.
    h_encoded = qbclerp.qbclerp_decode_layer(cache, 0, output_dtype=torch.float16)
    h_full = torch.cat([h_encoded, tail_hidden], dim=1)
    k_full = torch.matmul(h_full, k_weight.t()).view(
        REAL_D_BATCH_SIZE, REAL_D_PAST_LEN, REAL_D_NUM_KV_HEADS, REAL_D_HEAD_DIM
    ).permute(0, 2, 1, 3)
    v_full = torch.matmul(h_full, v_weight.t()).view(
        REAL_D_BATCH_SIZE, REAL_D_PAST_LEN, REAL_D_NUM_KV_HEADS, REAL_D_HEAD_DIM
    ).permute(0, 2, 1, 3)
    past_positions = torch.arange(REAL_D_PAST_LEN, device=device).unsqueeze(0).expand(REAL_D_BATCH_SIZE, -1)
    k_full = _apply_rope(k_full, cos16, sin16, past_positions)

    k_cur = torch.matmul(current_hidden, k_weight.t()).view(
        REAL_D_BATCH_SIZE, 1, REAL_D_NUM_KV_HEADS, REAL_D_HEAD_DIM
    ).permute(0, 2, 1, 3)
    v_cur = torch.matmul(current_hidden, v_weight.t()).view(
        REAL_D_BATCH_SIZE, 1, REAL_D_NUM_KV_HEADS, REAL_D_HEAD_DIM
    ).permute(0, 2, 1, 3)
    k_cur = _apply_rope(k_cur, cos16, sin16, cur_position)

    kv_group_size = REAL_D_NUM_HEADS // REAL_D_NUM_KV_HEADS
    k_seq = torch.cat([k_full, k_cur], dim=2).repeat_interleave(kv_group_size, dim=1)
    v_seq = torch.cat([v_full, v_cur], dim=2).repeat_interleave(kv_group_size, dim=1)
    scale = 1.0 / (REAL_D_HEAD_DIM ** 0.5)
    scores = torch.matmul(q_roped.to(torch.float32), k_seq.to(torch.float32).transpose(-1, -2)) * scale
    attn = torch.softmax(scores, dim=-1)
    ref_out = torch.matmul(attn, v_seq.to(torch.float32)).to(torch.float16)  # [B, num_heads, 1, head_dim]

    weight_k_gemm = k_weight.t().contiguous()
    weight_v_gemm = v_weight.t().contiguous()
    tail_lens = torch.full((REAL_D_BATCH_SIZE,), REAL_D_TAIL_TOKENS, dtype=torch.long, device=device)

    kernel_out = qbclerp_phase3a_attention(
        cache,
        layer_idx=0,
        tail_hidden=tail_hidden,
        tail_lens=tail_lens,
        current_hidden=current_hidden,
        weight_k_gemm=weight_k_gemm,
        weight_v_gemm=weight_v_gemm,
        query_states=q_roped[:, :, 0, :],
        cos=cos,
        sin=sin,
        num_heads=REAL_D_NUM_HEADS,
        num_key_value_heads=REAL_D_NUM_KV_HEADS,
        head_dim=REAL_D_HEAD_DIM,
        scale=scale,
    ).view(REAL_D_BATCH_SIZE, REAL_D_NUM_HEADS, 1, REAL_D_HEAD_DIM)

    diff = (kernel_out.float() - ref_out.float()).abs().max().item()
    assert torch.allclose(kernel_out, ref_out, atol=ATOL, rtol=RTOL), f"real-D Phase3a max_abs_diff={diff}"


# ---------------------------------------------------------------------------
# Phase 3b (§3.3 3b): warp-parallel attention + split-K over the KV-block
# sequence with a reduction kernel. Same hidden/K/V-never-touch-global
# contract as 3a; pass gate is unchanged (§7.1 fp16-accum reference), this
# just needs to stay correct while spreading work across more blocks.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layer_idx", list(range(NUM_LAYERS)))
def test_qbclerp_phase3b_matches_rebuild(fused_module, layer_idx):
    """toy-D pass gate, same references as test_qbclerp_phase3a_matches_rebuild.
    With only 3 total KV blocks (2 compressed + 1 raw) the default split-K
    heuristic still picks num_splits>1 here, so this also exercises the
    reduction kernel on toy-D, not just real-D."""
    device = torch.device("cuda")
    cache, active_blocks = _build_cache(device)

    torch.manual_seed(600 + layer_idx)
    k_weight = torch.randn(NUM_KV_HEADS * HEAD_DIM, HIDDEN_DIM, dtype=torch.float16, device=device) * 0.05
    v_weight = torch.randn(NUM_KV_HEADS * HEAD_DIM, HIDDEN_DIM, dtype=torch.float16, device=device) * 0.05
    q = torch.randn(BATCH_SIZE, NUM_HEADS, 1, HEAD_DIM, dtype=torch.float16, device=device)
    current_hidden = torch.randn(BATCH_SIZE, 1, HIDDEN_DIM, dtype=torch.float16, device=device)

    cos, sin = _rope_cache(PAST_LEN + 1, HEAD_DIM, device)
    cur_position = torch.full((BATCH_SIZE, 1), PAST_LEN, device=device, dtype=torch.long)
    q_roped = _apply_rope(q.to(torch.float32), cos, sin, cur_position).to(torch.float16)

    ref_fp32 = _reference_attention_output(
        cache, active_blocks, layer_idx,
        q=q_roped, k_weight=k_weight, v_weight=v_weight, cos=cos, sin=sin, current_hidden=current_hidden,
    )
    ref_fp16 = _reference_attention_output_fp16(
        cache, active_blocks, layer_idx,
        q=q_roped, k_weight=k_weight, v_weight=v_weight, cos=cos, sin=sin, current_hidden=current_hidden,
    )

    weight_k_gemm = k_weight.t().contiguous()
    weight_v_gemm = v_weight.t().contiguous()
    tail_lens = torch.full((BATCH_SIZE,), TAIL_TOKENS, dtype=torch.long, device=device)

    kernel_out = qbclerp_phase3b_attention(
        cache,
        layer_idx=layer_idx,
        tail_hidden=active_blocks[layer_idx],
        tail_lens=tail_lens,
        current_hidden=current_hidden,
        weight_k_gemm=weight_k_gemm,
        weight_v_gemm=weight_v_gemm,
        query_states=q_roped[:, :, 0, :],
        cos=cos,
        sin=sin,
        num_heads=NUM_HEADS,
        num_key_value_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        scale=1.0 / (HEAD_DIM ** 0.5),
    ).view(BATCH_SIZE, NUM_HEADS, 1, HEAD_DIM)

    diff_fp32 = (kernel_out.float() - ref_fp32.float()).abs().max().item()
    diff_fp16 = (kernel_out.float() - ref_fp16.float()).abs().max().item()
    assert torch.allclose(kernel_out, ref_fp32, atol=ATOL, rtol=RTOL), f"layer={layer_idx} vs fp32 oracle max_abs_diff={diff_fp32}"
    assert torch.allclose(kernel_out, ref_fp16, atol=ATOL, rtol=RTOL), f"layer={layer_idx} vs fp16-accum ref max_abs_diff={diff_fp16}"


def test_qbclerp_phase3b_real_dim_matches_fp16_reference(fused_module):
    """§7.3 pass gate carried into Phase 3b: same real-D=4096 case as
    test_qbclerp_phase3a_real_dim_matches_fp16_reference, through the
    warp-parallel + split-K kernel instead."""
    device = torch.device("cuda")
    cache = _build_real_d_cache(device)

    torch.manual_seed(402)
    k_weight = torch.randn(
        REAL_D_NUM_KV_HEADS * REAL_D_HEAD_DIM, REAL_D_HIDDEN_DIM, dtype=torch.float16, device=device
    ) * 0.01
    v_weight = torch.randn_like(k_weight) * 0.01
    tail_hidden = torch.randn(
        REAL_D_BATCH_SIZE, REAL_D_TAIL_TOKENS, REAL_D_HIDDEN_DIM, dtype=torch.float16, device=device
    )
    current_hidden = torch.randn(REAL_D_BATCH_SIZE, 1, REAL_D_HIDDEN_DIM, dtype=torch.float16, device=device)
    q = torch.randn(REAL_D_BATCH_SIZE, REAL_D_NUM_HEADS, 1, REAL_D_HEAD_DIM, dtype=torch.float16, device=device)

    cos, sin = _rope_cache(REAL_D_PAST_LEN + 1, REAL_D_HEAD_DIM, device)
    cos16, sin16 = cos.to(torch.float16), sin.to(torch.float16)
    cur_position = torch.full((REAL_D_BATCH_SIZE, 1), REAL_D_PAST_LEN, device=device, dtype=torch.long)
    q_roped = _apply_rope(q.to(torch.float32), cos, sin, cur_position).to(torch.float16)

    h_encoded = qbclerp.qbclerp_decode_layer(cache, 0, output_dtype=torch.float16)
    h_full = torch.cat([h_encoded, tail_hidden], dim=1)
    k_full = torch.matmul(h_full, k_weight.t()).view(
        REAL_D_BATCH_SIZE, REAL_D_PAST_LEN, REAL_D_NUM_KV_HEADS, REAL_D_HEAD_DIM
    ).permute(0, 2, 1, 3)
    v_full = torch.matmul(h_full, v_weight.t()).view(
        REAL_D_BATCH_SIZE, REAL_D_PAST_LEN, REAL_D_NUM_KV_HEADS, REAL_D_HEAD_DIM
    ).permute(0, 2, 1, 3)
    past_positions = torch.arange(REAL_D_PAST_LEN, device=device).unsqueeze(0).expand(REAL_D_BATCH_SIZE, -1)
    k_full = _apply_rope(k_full, cos16, sin16, past_positions)

    k_cur = torch.matmul(current_hidden, k_weight.t()).view(
        REAL_D_BATCH_SIZE, 1, REAL_D_NUM_KV_HEADS, REAL_D_HEAD_DIM
    ).permute(0, 2, 1, 3)
    v_cur = torch.matmul(current_hidden, v_weight.t()).view(
        REAL_D_BATCH_SIZE, 1, REAL_D_NUM_KV_HEADS, REAL_D_HEAD_DIM
    ).permute(0, 2, 1, 3)
    k_cur = _apply_rope(k_cur, cos16, sin16, cur_position)

    kv_group_size = REAL_D_NUM_HEADS // REAL_D_NUM_KV_HEADS
    k_seq = torch.cat([k_full, k_cur], dim=2).repeat_interleave(kv_group_size, dim=1)
    v_seq = torch.cat([v_full, v_cur], dim=2).repeat_interleave(kv_group_size, dim=1)
    scale = 1.0 / (REAL_D_HEAD_DIM ** 0.5)
    scores = torch.matmul(q_roped.to(torch.float32), k_seq.to(torch.float32).transpose(-1, -2)) * scale
    attn = torch.softmax(scores, dim=-1)
    ref_out = torch.matmul(attn, v_seq.to(torch.float32)).to(torch.float16)

    weight_k_gemm = k_weight.t().contiguous()
    weight_v_gemm = v_weight.t().contiguous()
    tail_lens = torch.full((REAL_D_BATCH_SIZE,), REAL_D_TAIL_TOKENS, dtype=torch.long, device=device)

    kernel_out = qbclerp_phase3b_attention(
        cache,
        layer_idx=0,
        tail_hidden=tail_hidden,
        tail_lens=tail_lens,
        current_hidden=current_hidden,
        weight_k_gemm=weight_k_gemm,
        weight_v_gemm=weight_v_gemm,
        query_states=q_roped[:, :, 0, :],
        cos=cos,
        sin=sin,
        num_heads=REAL_D_NUM_HEADS,
        num_key_value_heads=REAL_D_NUM_KV_HEADS,
        head_dim=REAL_D_HEAD_DIM,
        scale=scale,
    ).view(REAL_D_BATCH_SIZE, REAL_D_NUM_HEADS, 1, REAL_D_HEAD_DIM)

    diff = (kernel_out.float() - ref_out.float()).abs().max().item()
    assert torch.allclose(kernel_out, ref_out, atol=ATOL, rtol=RTOL), f"real-D Phase3b max_abs_diff={diff}"


# ---------------------------------------------------------------------------
# Phase 3c prerequisite: the runtime integration cannot re-project the
# current decode token (the model's own k_proj/v_proj + RoPE already ran on
# it before HS offload code sees it) -- it has to fold in an
# already-projected current_key_rope/current_value as one extra split. This
# validates that "project tail-only + fold in current" reproduces the exact
# same toy-D fp16-accum reference as the unified tail+current path above.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layer_idx", list(range(NUM_LAYERS)))
def test_qbclerp_phase3b_with_projected_current_matches_rebuild(fused_module, layer_idx):
    device = torch.device("cuda")
    cache, active_blocks = _build_cache(device)

    torch.manual_seed(700 + layer_idx)
    k_weight = torch.randn(NUM_KV_HEADS * HEAD_DIM, HIDDEN_DIM, dtype=torch.float16, device=device) * 0.05
    v_weight = torch.randn(NUM_KV_HEADS * HEAD_DIM, HIDDEN_DIM, dtype=torch.float16, device=device) * 0.05
    q = torch.randn(BATCH_SIZE, NUM_HEADS, 1, HEAD_DIM, dtype=torch.float16, device=device)
    current_hidden = torch.randn(BATCH_SIZE, 1, HIDDEN_DIM, dtype=torch.float16, device=device)

    cos, sin = _rope_cache(PAST_LEN + 1, HEAD_DIM, device)
    cur_position = torch.full((BATCH_SIZE, 1), PAST_LEN, device=device, dtype=torch.long)
    q_roped = _apply_rope(q.to(torch.float32), cos, sin, cur_position).to(torch.float16)

    ref_fp16 = _reference_attention_output_fp16(
        cache, active_blocks, layer_idx,
        q=q_roped, k_weight=k_weight, v_weight=v_weight, cos=cos, sin=sin, current_hidden=current_hidden,
    )

    # Mimic what the model's own k_proj/v_proj + rope_apply_fn would have
    # already produced for the current token, *before* HS offload sees it.
    cos16, sin16 = cos.to(torch.float16), sin.to(torch.float16)
    current_k_proj = torch.matmul(current_hidden, k_weight.t()).view(BATCH_SIZE, 1, NUM_KV_HEADS, HEAD_DIM).permute(0, 2, 1, 3)
    current_v_proj = torch.matmul(current_hidden, v_weight.t()).view(BATCH_SIZE, 1, NUM_KV_HEADS, HEAD_DIM).permute(0, 2, 1, 3)
    current_key_rope = _apply_rope(current_k_proj, cos16, sin16, cur_position)

    weight_k_gemm = k_weight.t().contiguous()
    weight_v_gemm = v_weight.t().contiguous()
    tail_lens = torch.full((BATCH_SIZE,), TAIL_TOKENS, dtype=torch.long, device=device)

    kernel_out = qbclerp_phase3b_attention_with_projected_current(
        cache,
        layer_idx=layer_idx,
        tail_hidden=active_blocks[layer_idx],
        tail_lens=tail_lens,
        current_key_rope=current_key_rope,
        current_value=current_v_proj,
        weight_k_gemm=weight_k_gemm,
        weight_v_gemm=weight_v_gemm,
        query_states=q_roped[:, :, 0, :],
        cos=cos,
        sin=sin,
        num_heads=NUM_HEADS,
        num_key_value_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        scale=1.0 / (HEAD_DIM ** 0.5),
    ).view(BATCH_SIZE, NUM_HEADS, 1, HEAD_DIM)

    diff = (kernel_out.float() - ref_fp16.float()).abs().max().item()
    assert torch.allclose(kernel_out, ref_fp16, atol=ATOL, rtol=RTOL), f"layer={layer_idx} max_abs_diff={diff}"


# ---------------------------------------------------------------------------
# Phase 3c regression guard: real decode batches are commonly left-padded
# (tokenizer padding_side="left" to a fixed prompt_len), which means a past
# token's RoPE position is its `position_ids` value, NOT its index within
# the past sequence. The kernels default to "index == position" when no
# token_positions is supplied (every test above relies on that, since none
# of them pad) -- this test explicitly supplies a non-arange position map
# (mimicking left padding: the first few tail slots all repeat position 0)
# to confirm the token_positions override actually takes effect and is wired
# correctly end to end. This is exactly the bug Phase 3c's runtime
# integration hit against a real left-padded prompt.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layer_idx", list(range(NUM_LAYERS)))
def test_qbclerp_phase3b_with_padded_token_positions_matches_rebuild(fused_module, layer_idx):
    device = torch.device("cuda")
    cache, active_blocks = _build_cache(device)

    torch.manual_seed(800 + layer_idx)
    k_weight = torch.randn(NUM_KV_HEADS * HEAD_DIM, HIDDEN_DIM, dtype=torch.float16, device=device) * 0.05
    v_weight = torch.randn(NUM_KV_HEADS * HEAD_DIM, HIDDEN_DIM, dtype=torch.float16, device=device) * 0.05
    q = torch.randn(BATCH_SIZE, NUM_HEADS, 1, HEAD_DIM, dtype=torch.float16, device=device)
    current_hidden = torch.randn(BATCH_SIZE, 1, HIDDEN_DIM, dtype=torch.float16, device=device)

    # Left-padding stand-in: the first PAD_LEN of the PAST_LEN past tokens all
    # sit at position 0 (padding), and only the remaining tokens get real,
    # incrementing positions -- i.e. NOT torch.arange(PAST_LEN).
    pad_len = PAST_LEN // 2
    real_len = PAST_LEN - pad_len
    past_positions_row = torch.cat([
        torch.zeros(pad_len, dtype=torch.long, device=device),
        torch.arange(real_len, dtype=torch.long, device=device),
    ])
    past_positions = past_positions_row.unsqueeze(0).expand(BATCH_SIZE, -1).contiguous()
    current_position_value = int(real_len)  # one past the last real position
    cur_position = torch.full((BATCH_SIZE, 1), current_position_value, device=device, dtype=torch.long)

    cos, sin = _rope_cache(current_position_value + 2, HEAD_DIM, device)
    cos16, sin16 = cos.to(torch.float16), sin.to(torch.float16)
    q_roped = _apply_rope(q.to(torch.float32), cos, sin, cur_position).to(torch.float16)

    # fp16-accum reference with the SAME custom (padded) positions.
    h_encoded = qbclerp.qbclerp_decode_layer(cache, layer_idx, output_dtype=torch.float16)
    h_full = torch.cat([h_encoded, active_blocks[layer_idx]], dim=1)
    k_full = torch.matmul(h_full, k_weight.t()).view(BATCH_SIZE, PAST_LEN, NUM_KV_HEADS, HEAD_DIM).permute(0, 2, 1, 3)
    v_full = torch.matmul(h_full, v_weight.t()).view(BATCH_SIZE, PAST_LEN, NUM_KV_HEADS, HEAD_DIM).permute(0, 2, 1, 3)
    k_full = _apply_rope(k_full, cos16, sin16, past_positions)

    current_k_proj = torch.matmul(current_hidden, k_weight.t()).view(BATCH_SIZE, 1, NUM_KV_HEADS, HEAD_DIM).permute(0, 2, 1, 3)
    current_v_proj = torch.matmul(current_hidden, v_weight.t()).view(BATCH_SIZE, 1, NUM_KV_HEADS, HEAD_DIM).permute(0, 2, 1, 3)
    current_key_rope = _apply_rope(current_k_proj, cos16, sin16, cur_position)

    kv_group_size = NUM_HEADS // NUM_KV_HEADS
    k_seq = torch.cat([k_full, current_key_rope], dim=2).repeat_interleave(kv_group_size, dim=1)
    v_seq = torch.cat([v_full, current_v_proj], dim=2).repeat_interleave(kv_group_size, dim=1)
    scale = 1.0 / (HEAD_DIM ** 0.5)
    scores = torch.matmul(q_roped.to(torch.float32), k_seq.to(torch.float32).transpose(-1, -2)) * scale
    attn_w = torch.softmax(scores, dim=-1)
    ref_fp16 = torch.matmul(attn_w, v_seq.to(torch.float32)).to(torch.float16)

    weight_k_gemm = k_weight.t().contiguous()
    weight_v_gemm = v_weight.t().contiguous()
    tail_lens = torch.full((BATCH_SIZE,), TAIL_TOKENS, dtype=torch.long, device=device)

    kernel_out = qbclerp_phase3b_attention_with_projected_current(
        cache,
        layer_idx=layer_idx,
        tail_hidden=active_blocks[layer_idx],
        tail_lens=tail_lens,
        current_key_rope=current_key_rope,
        current_value=current_v_proj,
        weight_k_gemm=weight_k_gemm,
        weight_v_gemm=weight_v_gemm,
        query_states=q_roped[:, :, 0, :],
        cos=cos,
        sin=sin,
        num_heads=NUM_HEADS,
        num_key_value_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        scale=scale,
        token_positions=past_positions,
    ).view(BATCH_SIZE, NUM_HEADS, 1, HEAD_DIM)

    diff = (kernel_out.float() - ref_fp16.float()).abs().max().item()
    assert torch.allclose(kernel_out, ref_fp16, atol=ATOL, rtol=RTOL), f"layer={layer_idx} max_abs_diff={diff}"
