"""rebuild_vdelayed correctness tests.

Unlike test_qbclerp_fused.py's phase3a/3b suite, there is no qbclerp arena
here at all -- rebuild_vdelayed is a hybrid with the plain *rebuild* decode
path: K is rebuild's existing k_proj-projected, RoPE'd past keys, and h_past
is rebuild's existing full hidden restore. The only new compute is delaying
V-projection until after the online-softmax normalize. Reference is plain
PyTorch: softmax(QK^T) @ H, then one V-projection -- which is exactly the
"delayed projection" identity the kernel is supposed to reproduce bit-for-bit
(up to fp accumulation order).
"""

import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[7]
DEEPSPEED_ROOT = REPO_ROOT / "third-party" / "DeepSpeed"
if str(DEEPSPEED_ROOT) not in sys.path:
    sys.path.insert(0, str(DEEPSPEED_ROOT))

from deepspeed.runtime.hs_offload.qbclerp_fused_cuda import load_qbclerp_fused_cuda  # noqa: E402
from deepspeed.runtime.hs_offload.qbclerp_vdelayed_cuda import (  # noqa: E402
    qbclerp_vdelayed_attention_with_current,
    qbclerp_vdelayed_attention_with_projected_current_value,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="QBCLERP vdelayed kernel requires CUDA")

ATOL = 2e-2
RTOL = 2e-2

BATCH_SIZE = 2
HIDDEN_DIM = 64
NUM_HEADS = 8
NUM_KV_HEADS = 4
HEAD_DIM = HIDDEN_DIM // NUM_KV_HEADS  # 16
PAST_LEN = 37
SCALE = 1.0 / (HEAD_DIM ** 0.5)


@pytest.fixture(scope="module")
def fused_module():
    module = load_qbclerp_fused_cuda(verbose=True)
    if module is None:
        pytest.skip("_qbclerp_fused_cuda extension is not built")
    return module


def _rope_cache(seq_len, head_dim, device):
    inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def _apply_rope(x, cos, sin, position_ids):
    # x: [B, H, T, D]; cos/sin: [seq_len, D]; position_ids: [B, T]
    cos_sel = cos[position_ids].unsqueeze(1)  # [B, 1, T, D]
    sin_sel = sin[position_ids].unsqueeze(1)
    d = x.shape[-1]
    x1, x2 = x[..., : d // 2], x[..., d // 2:]
    rotated = torch.cat([-x2, x1], dim=-1)
    return x * cos_sel + rotated * sin_sel


def _reference(h_past, k_past, h_cur, current_key_rope, query_rope, weight_v_gemm, mask_bias_past=None, mask_bias_cur=None):
    """softmax(QK^T) @ H, then one V-projection -- the ground truth identity."""
    kv_group_size = NUM_HEADS // NUM_KV_HEADS
    k_seq = torch.cat([k_past, current_key_rope], dim=2).repeat_interleave(kv_group_size, dim=1)  # [B,H,T+1,Dh]
    scores = torch.matmul(query_rope.to(torch.float32), k_seq.to(torch.float32).transpose(-1, -2)) * SCALE  # [B,H,1,T+1]
    if mask_bias_past is not None:
        bias = torch.cat([mask_bias_past, mask_bias_cur.unsqueeze(-1)], dim=-1)  # [B, T+1]
        scores = scores + bias.unsqueeze(1).unsqueeze(2)
    attn_w = torch.softmax(scores, dim=-1)  # [B,H,1,T+1]
    h_seq = torch.cat([h_past, h_cur], dim=1).to(torch.float32)  # [B,T+1,D]
    # out_in_hidden_space[b,h,t] = sum_t attn_w * h_seq[b,t,:]  (broadcast over heads)
    out_in_hidden_space = torch.einsum("bhqt,btd->bhqd", attn_w, h_seq).squeeze(2)  # [B,H,D]
    weight_v_gemm_f32 = weight_v_gemm.to(torch.float32)
    out = torch.empty(BATCH_SIZE, NUM_HEADS, HEAD_DIM, dtype=torch.float32, device=h_past.device)
    for kv_head in range(NUM_KV_HEADS):
        q_lo, q_hi = kv_head * kv_group_size, (kv_head + 1) * kv_group_size
        w_slice = weight_v_gemm_f32[:, kv_head * HEAD_DIM:(kv_head + 1) * HEAD_DIM]
        out[:, q_lo:q_hi, :] = torch.matmul(out_in_hidden_space[:, q_lo:q_hi, :], w_slice)
    return out.to(torch.float16)


def _build_case(seed, device):
    torch.manual_seed(seed)
    h_past = torch.randn(BATCH_SIZE, PAST_LEN, HIDDEN_DIM, dtype=torch.float16, device=device) * 0.5
    h_cur = torch.randn(BATCH_SIZE, 1, HIDDEN_DIM, dtype=torch.float16, device=device) * 0.5
    k_weight = torch.randn(NUM_KV_HEADS * HEAD_DIM, HIDDEN_DIM, dtype=torch.float16, device=device) * 0.05
    v_weight = torch.randn(NUM_KV_HEADS * HEAD_DIM, HIDDEN_DIM, dtype=torch.float16, device=device) * 0.05
    q = torch.randn(BATCH_SIZE, NUM_HEADS, 1, HEAD_DIM, dtype=torch.float16, device=device)

    weight_k_gemm = k_weight.t().contiguous()
    weight_v_gemm = v_weight.t().contiguous()

    k_past_proj = torch.matmul(h_past, weight_k_gemm).view(BATCH_SIZE, PAST_LEN, NUM_KV_HEADS, HEAD_DIM).permute(0, 2, 1, 3)
    k_cur_proj = torch.matmul(h_cur, weight_k_gemm).view(BATCH_SIZE, 1, NUM_KV_HEADS, HEAD_DIM).permute(0, 2, 1, 3)

    cos, sin = _rope_cache(PAST_LEN + 1, HEAD_DIM, device)
    past_positions = torch.arange(PAST_LEN, device=device).unsqueeze(0).expand(BATCH_SIZE, -1).contiguous()
    cur_position = torch.full((BATCH_SIZE, 1), PAST_LEN, device=device, dtype=torch.long)

    k_past_rope = _apply_rope(k_past_proj, cos, sin, past_positions).to(torch.float16)
    k_cur_rope = _apply_rope(k_cur_proj, cos, sin, cur_position).to(torch.float16)
    q_rope = _apply_rope(q.to(torch.float32), cos, sin, cur_position).to(torch.float16)

    return dict(
        h_past=h_past, h_cur=h_cur, k_past_rope=k_past_rope, k_cur_rope=k_cur_rope, q_rope=q_rope,
        weight_v_gemm=weight_v_gemm,
    )


def test_qbclerp_vdelayed_matches_reference(fused_module):
    device = torch.device("cuda")
    case = _build_case(1234, device)

    ref = _reference(
        case["h_past"], case["k_past_rope"], case["h_cur"], case["k_cur_rope"], case["q_rope"], case["weight_v_gemm"],
    )

    kernel_out = qbclerp_vdelayed_attention_with_current(
        h_past=case["h_past"],
        k_past=case["k_past_rope"],
        query_rope=case["q_rope"][:, :, 0, :],
        h_cur=case["h_cur"],
        current_key_rope=case["k_cur_rope"],
        weight_v_gemm=case["weight_v_gemm"],
        num_heads=NUM_HEADS,
        num_key_value_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        hidden_dim=HIDDEN_DIM,
        scale=SCALE,
    ).view(BATCH_SIZE, NUM_HEADS, HEAD_DIM)

    diff = (kernel_out.float() - ref.float()).abs().max().item()
    assert torch.allclose(kernel_out, ref, atol=ATOL, rtol=RTOL), f"max_abs_diff={diff}"


def test_qbclerp_vdelayed_with_padding_mask_matches_reference(fused_module):
    """Left-padded batch: row 0 has only `real_len` real past tokens, the
    rest masked out via an additive bias -- exactly what rebuild's own
    attention_mask-based softmax would do, which this path must replicate
    internally since it computes attn_output itself (no caller fallback)."""
    device = torch.device("cuda")
    case = _build_case(5678, device)

    real_len = PAST_LEN // 2
    mask_bias_past = torch.zeros(BATCH_SIZE, PAST_LEN, dtype=torch.float32, device=device)
    mask_bias_past[0, :PAST_LEN - real_len] = -1e9  # row 0: first half is padding
    mask_bias_cur = torch.zeros(BATCH_SIZE, dtype=torch.float32, device=device)

    ref = _reference(
        case["h_past"], case["k_past_rope"], case["h_cur"], case["k_cur_rope"], case["q_rope"], case["weight_v_gemm"],
        mask_bias_past=mask_bias_past, mask_bias_cur=mask_bias_cur,
    )

    kernel_out = qbclerp_vdelayed_attention_with_current(
        h_past=case["h_past"],
        k_past=case["k_past_rope"],
        query_rope=case["q_rope"][:, :, 0, :],
        h_cur=case["h_cur"],
        current_key_rope=case["k_cur_rope"],
        weight_v_gemm=case["weight_v_gemm"],
        num_heads=NUM_HEADS,
        num_key_value_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        hidden_dim=HIDDEN_DIM,
        scale=SCALE,
        mask_bias_past=mask_bias_past,
        mask_bias_cur=mask_bias_cur,
    ).view(BATCH_SIZE, NUM_HEADS, HEAD_DIM)

    diff = (kernel_out.float() - ref.float()).abs().max().item()
    assert torch.allclose(kernel_out, ref, atol=ATOL, rtol=RTOL), f"max_abs_diff={diff}"


def test_qbclerp_vdelayed_num_splits_invariant(fused_module):
    """Splitting the past range differently must not change the result
    (the most error-prone spot per the task spec: symmetric rescale of l and
    u_h, both per-token and in the cross-split merge)."""
    device = torch.device("cuda")
    case = _build_case(999, device)

    kwargs = dict(
        h_past=case["h_past"],
        k_past=case["k_past_rope"],
        query_rope=case["q_rope"][:, :, 0, :],
        h_cur=case["h_cur"],
        current_key_rope=case["k_cur_rope"],
        weight_v_gemm=case["weight_v_gemm"],
        num_heads=NUM_HEADS,
        num_key_value_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        hidden_dim=HIDDEN_DIM,
        scale=SCALE,
    )

    out_split1 = qbclerp_vdelayed_attention_with_current(**kwargs, num_splits=1).view(BATCH_SIZE, NUM_HEADS, HEAD_DIM)
    out_split7 = qbclerp_vdelayed_attention_with_current(**kwargs, num_splits=7).view(BATCH_SIZE, NUM_HEADS, HEAD_DIM)
    out_split_max = qbclerp_vdelayed_attention_with_current(**kwargs, num_splits=PAST_LEN).view(BATCH_SIZE, NUM_HEADS, HEAD_DIM)

    diff_7 = (out_split1.float() - out_split7.float()).abs().max().item()
    diff_max = (out_split1.float() - out_split_max.float()).abs().max().item()
    assert torch.allclose(out_split1, out_split7, atol=ATOL, rtol=RTOL), f"split1 vs split7 max_abs_diff={diff_7}"
    assert torch.allclose(out_split1, out_split_max, atol=ATOL, rtol=RTOL), f"split1 vs split_max max_abs_diff={diff_max}"


# ---------------------------------------------------------------------------
# Runtime-integration contract: HSOffloadRuntime never has the current
# token's raw hidden state (the model patch already ran k_proj/v_proj before
# HS offload code sees anything) -- only current_value (already V-projected).
# qbclerp_vdelayed_attention_with_projected_current_value handles this by
# merging the past-only accumulator with current's trivial single-step state
# in head_dim space *after* projecting the (rescaled) past accumulator,
# instead of folding h_cur into the same hidden-space accumulator. Reference
# here mirrors test_qbclerp_phase3b_with_projected_current_matches_rebuild:
# standard softmax attention over [k_past, current_key_rope] / [v_past,
# current_value], with v_past = h_past @ weight_v_gemm (the thing
# rebuild_vdelayed is supposed to avoid doing per-token, but the reference is
# allowed to do it directly since it's just establishing ground truth).
# ---------------------------------------------------------------------------


def _reference_with_projected_current_value(h_past, k_past, current_key_rope, current_value, query_rope, weight_v_gemm,
                                              mask_bias_past=None, mask_bias_cur=None):
    kv_group_size = NUM_HEADS // NUM_KV_HEADS
    v_past = torch.matmul(h_past.to(torch.float32), weight_v_gemm.to(torch.float32))
    v_past = v_past.view(BATCH_SIZE, PAST_LEN, NUM_KV_HEADS, HEAD_DIM).permute(0, 2, 1, 3)

    k_seq = torch.cat([k_past, current_key_rope], dim=2).repeat_interleave(kv_group_size, dim=1)
    v_seq = torch.cat([v_past.to(torch.float16), current_value], dim=2).repeat_interleave(kv_group_size, dim=1)
    scores = torch.matmul(query_rope.to(torch.float32), k_seq.to(torch.float32).transpose(-1, -2)) * SCALE
    if mask_bias_past is not None:
        bias = torch.cat([mask_bias_past, mask_bias_cur.unsqueeze(-1)], dim=-1)
        scores = scores + bias.unsqueeze(1).unsqueeze(2)
    attn_w = torch.softmax(scores, dim=-1)
    out = torch.matmul(attn_w, v_seq.to(torch.float32))
    return out.squeeze(2).to(torch.float16)


def _build_case_with_current_value(seed, device):
    case = _build_case(seed, device)
    v_weight_t = case["weight_v_gemm"]  # already [hidden_dim, num_kv_heads*head_dim]
    h_cur = case["h_cur"]
    current_value = torch.matmul(h_cur, v_weight_t).view(BATCH_SIZE, 1, NUM_KV_HEADS, HEAD_DIM).permute(0, 2, 1, 3).to(torch.float16)
    case["current_value"] = current_value
    return case


def test_qbclerp_vdelayed_with_projected_current_value_matches_reference(fused_module):
    device = torch.device("cuda")
    case = _build_case_with_current_value(2024, device)

    ref = _reference_with_projected_current_value(
        case["h_past"], case["k_past_rope"], case["k_cur_rope"], case["current_value"], case["q_rope"], case["weight_v_gemm"],
    )

    kernel_out = qbclerp_vdelayed_attention_with_projected_current_value(
        h_past=case["h_past"],
        k_past=case["k_past_rope"],
        query_rope=case["q_rope"][:, :, 0, :],
        current_key_rope=case["k_cur_rope"],
        current_value=case["current_value"],
        weight_v_gemm=case["weight_v_gemm"],
        num_heads=NUM_HEADS,
        num_key_value_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        hidden_dim=HIDDEN_DIM,
        scale=SCALE,
    ).view(BATCH_SIZE, NUM_HEADS, HEAD_DIM)

    diff = (kernel_out.float() - ref.float()).abs().max().item()
    assert torch.allclose(kernel_out, ref, atol=ATOL, rtol=RTOL), f"max_abs_diff={diff}"


def test_qbclerp_vdelayed_with_projected_current_value_and_padding_mask_matches_reference(fused_module):
    device = torch.device("cuda")
    case = _build_case_with_current_value(4321, device)

    real_len = PAST_LEN // 3
    mask_bias_past = torch.zeros(BATCH_SIZE, PAST_LEN, dtype=torch.float32, device=device)
    mask_bias_past[1, :PAST_LEN - real_len] = -1e9  # row 1 this time: first chunk is padding
    mask_bias_cur = torch.zeros(BATCH_SIZE, dtype=torch.float32, device=device)

    ref = _reference_with_projected_current_value(
        case["h_past"], case["k_past_rope"], case["k_cur_rope"], case["current_value"], case["q_rope"], case["weight_v_gemm"],
        mask_bias_past=mask_bias_past, mask_bias_cur=mask_bias_cur,
    )

    kernel_out = qbclerp_vdelayed_attention_with_projected_current_value(
        h_past=case["h_past"],
        k_past=case["k_past_rope"],
        query_rope=case["q_rope"][:, :, 0, :],
        current_key_rope=case["k_cur_rope"],
        current_value=case["current_value"],
        weight_v_gemm=case["weight_v_gemm"],
        num_heads=NUM_HEADS,
        num_key_value_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        hidden_dim=HIDDEN_DIM,
        scale=SCALE,
        mask_bias_past=mask_bias_past,
        mask_bias_cur=mask_bias_cur,
    ).view(BATCH_SIZE, NUM_HEADS, HEAD_DIM)

    diff = (kernel_out.float() - ref.float()).abs().max().item()
    assert torch.allclose(kernel_out, ref, atol=ATOL, rtol=RTOL), f"max_abs_diff={diff}"
