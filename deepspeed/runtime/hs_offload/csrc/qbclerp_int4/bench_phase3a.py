"""Microbench: Phase 3a fully fused decode attention, direct kernel call (no
runtime/staging integration yet -- see QBCLERP_FUSE_PLAN.md §3.3 3b's "two
misc items before 3b"). Llama-2-7b-shaped (D=4096, MHA head_dim=128,
num_heads=num_kv_heads=32), single layer, varying context length, batch=1.
"""

import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[7]
DEEPSPEED_ROOT = REPO_ROOT / "third-party" / "DeepSpeed"
if str(DEEPSPEED_ROOT) not in sys.path:
    sys.path.insert(0, str(DEEPSPEED_ROOT))

from deepspeed.runtime.hs_offload import qbclerp  # noqa: E402
from deepspeed.runtime.hs_offload.qbclerp_phase3a_cuda import qbclerp_phase3a_attention  # noqa: E402

HIDDEN_DIM = 4096
NUM_KV_HEADS = 32
HEAD_DIM = 128
NUM_HEADS = 32
QUANT_GROUP_SIZE = 128
BLOCK_TOKENS = 64
BATCH_SIZE = 1
NUM_LAYERS = 2
PREFIX_LAYERS = 2


def _rope_cache(max_pos, head_dim, device, base=10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    positions = torch.arange(max_pos, dtype=torch.float32, device=device)
    freqs = torch.outer(positions, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def build_cache(device, num_full_blocks):
    torch.manual_seed(0)
    encoded_len = num_full_blocks * BLOCK_TOKENS
    cache = qbclerp.initialize_qbclerp_cache(
        batch_size=BATCH_SIZE,
        num_layers=NUM_LAYERS,
        seq_len=encoded_len,
        hidden_dim=HIDDEN_DIM,
        stride=1,
        prefix_layers=PREFIX_LAYERS,
        quant_group_size=QUANT_GROUP_SIZE,
        block_tokens=BLOCK_TOKENS,
        max_seq_len=encoded_len,
        device=device,
    )
    for block_idx in range(num_full_blocks):
        for layer_idx in range(NUM_LAYERS):
            hidden_block = torch.randn(BATCH_SIZE, BLOCK_TOKENS, HIDDEN_DIM, dtype=torch.float16, device=device)
            cache.append_layer_block(layer_idx, block_idx, hidden_block)
    cache.finalize_encoded_len(encoded_len)
    return cache


def bench(num_full_blocks, tail_tokens, iters=200, warmup=20):
    device = torch.device("cuda")
    cache = build_cache(device, num_full_blocks)
    past_len = num_full_blocks * BLOCK_TOKENS + tail_tokens

    torch.manual_seed(123)
    k_weight = torch.randn(NUM_KV_HEADS * HEAD_DIM, HIDDEN_DIM, dtype=torch.float16, device=device) * 0.01
    v_weight = torch.randn_like(k_weight) * 0.01
    weight_k_gemm = k_weight.t().contiguous()
    weight_v_gemm = v_weight.t().contiguous()
    tail_hidden = torch.randn(BATCH_SIZE, tail_tokens, HIDDEN_DIM, dtype=torch.float16, device=device)
    current_hidden = torch.randn(BATCH_SIZE, 1, HIDDEN_DIM, dtype=torch.float16, device=device)
    tail_lens = torch.full((BATCH_SIZE,), tail_tokens, dtype=torch.long, device=device)
    q = torch.randn(BATCH_SIZE, NUM_HEADS, HEAD_DIM, dtype=torch.float16, device=device)
    cos, sin = _rope_cache(past_len + 1, HEAD_DIM, device)
    scale = 1.0 / (HEAD_DIM ** 0.5)

    def call():
        return qbclerp_phase3a_attention(
            cache,
            layer_idx=0,
            tail_hidden=tail_hidden,
            tail_lens=tail_lens,
            current_hidden=current_hidden,
            weight_k_gemm=weight_k_gemm,
            weight_v_gemm=weight_v_gemm,
            query_states=q,
            cos=cos,
            sin=sin,
            num_heads=NUM_HEADS,
            num_key_value_heads=NUM_KV_HEADS,
            head_dim=HEAD_DIM,
            scale=scale,
        )

    for _ in range(warmup):
        call()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        call()
    end.record()
    torch.cuda.synchronize()
    ms_total = start.elapsed_time(end)
    ms_per_call = ms_total / iters
    print(f"past_len={past_len:6d} (blocks={num_full_blocks}, tail={tail_tokens})  "
          f"mean latency = {ms_per_call*1000:.1f} us/call  ({iters} iters)")
    return ms_per_call


if __name__ == "__main__":
    print("[Phase 3a baseline] Llama-2-7b-shaped: D=4096, MHA head_dim=128, num_heads=num_kv_heads=32, B=1")
    for blocks in (4, 16, 32, 64):
        bench(num_full_blocks=blocks, tail_tokens=10)
