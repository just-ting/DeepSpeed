"""Microbench: Phase 3b vs Phase 3a, same Llama-2-7b-shaped config as
bench_phase3a.py, direct kernel calls."""

import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[7]
DEEPSPEED_ROOT = REPO_ROOT / "third-party" / "DeepSpeed"
if str(DEEPSPEED_ROOT) not in sys.path:
    sys.path.insert(0, str(DEEPSPEED_ROOT))

from deepspeed.runtime.hs_offload.qbclerp_phase3a_cuda import qbclerp_phase3a_attention  # noqa: E402
from deepspeed.runtime.hs_offload.qbclerp_phase3b_cuda import default_num_splits, qbclerp_phase3b_attention  # noqa: E402

import bench_phase3a as a  # noqa: E402


def bench_variant(fn, num_full_blocks, tail_tokens, iters=200, warmup=20, **extra):
    device = torch.device("cuda")
    cache = a.build_cache(device, num_full_blocks)
    past_len = num_full_blocks * a.BLOCK_TOKENS + tail_tokens

    torch.manual_seed(123)
    k_weight = torch.randn(a.NUM_KV_HEADS * a.HEAD_DIM, a.HIDDEN_DIM, dtype=torch.float16, device=device) * 0.01
    v_weight = torch.randn_like(k_weight) * 0.01
    weight_k_gemm = k_weight.t().contiguous()
    weight_v_gemm = v_weight.t().contiguous()
    tail_hidden = torch.randn(a.BATCH_SIZE, tail_tokens, a.HIDDEN_DIM, dtype=torch.float16, device=device)
    current_hidden = torch.randn(a.BATCH_SIZE, 1, a.HIDDEN_DIM, dtype=torch.float16, device=device)
    tail_lens = torch.full((a.BATCH_SIZE,), tail_tokens, dtype=torch.long, device=device)
    q = torch.randn(a.BATCH_SIZE, a.NUM_HEADS, a.HEAD_DIM, dtype=torch.float16, device=device)
    cos, sin = a._rope_cache(past_len + 1, a.HEAD_DIM, device)
    scale = 1.0 / (a.HEAD_DIM ** 0.5)

    def call():
        return fn(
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
            num_heads=a.NUM_HEADS,
            num_key_value_heads=a.NUM_KV_HEADS,
            head_dim=a.HEAD_DIM,
            scale=scale,
            **extra,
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
    return (start.elapsed_time(end) / iters) * 1000.0  # us/call


if __name__ == "__main__":
    device = torch.device("cuda")
    print("[Phase 3a vs 3b] Llama-2-7b-shaped: D=4096, MHA head_dim=128, num_heads=num_kv_heads=32, B=1")
    for blocks in (4, 16, 32, 64):
        total_kv_blocks = blocks + 1
        num_splits = default_num_splits(device, a.BATCH_SIZE, a.NUM_KV_HEADS, total_kv_blocks)
        t3a = bench_variant(qbclerp_phase3a_attention, blocks, 10)
        t3b = bench_variant(qbclerp_phase3b_attention, blocks, 10, num_splits=num_splits)
        speedup = t3a / t3b
        print(f"blocks={blocks:3d} (past_len~{blocks*64+10:6d})  num_splits={num_splits:2d}  "
              f"3a={t3a:9.1f}us  3b={t3b:9.1f}us  speedup={speedup:5.2f}x")
