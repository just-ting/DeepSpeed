"""Phase 5A/5B production-style HOT INT4 integer-dot score prototypes.

This is a benchmark/correctness prototype only. It compares:

A_existing: existing isolated hot score path
    project_query_wk_hidden + scores_hot_from_hidden_coeffs
B_debug_cuda: Phase 4 one-output-per-CTA CUDA debug integer-dot backend
B_tiled_v1: Phase 5A tiled integer-dot prototype that scans dense dim groups
B_compact_v1: Phase 5B compact-hot-list prototype with W_K qsum and hidden qsum

Only hot INT4 score contribution is included. No cold INT2, rescue, tail, bias,
softmax, value path, or final logits are computed here.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Dict, Tuple

import torch


TEST_DIR = Path(__file__).resolve().parent
DEEPSPEED_ROOT = Path(__file__).resolve().parents[4]
if str(TEST_DIR) not in sys.path:
    sys.path.insert(0, str(TEST_DIR))
if str(DEEPSPEED_ROOT) not in sys.path:
    sys.path.insert(0, str(DEEPSPEED_ROOT))

from deepspeed.inference.quantization.utils import Quantizer  # noqa: E402
from deepspeed.runtime.hs_offload.block_w4a2 import (  # noqa: E402
    build_block_w4a2_batch_metadata,
    build_reordered_ds_int4_descriptor,
    load_block_w4a2_cuda_module,
)
from deepspeed.runtime.hs_offload.codecs import (  # noqa: E402
    BlockAsymINT2Inner64DenseOutlierInt4Inner64TokenTop1FP16RescueCodec,
)
PROTOTYPE_ENV = "HS_BLOCK_W4A2_HOT_INT4_INTDOT_PROTOTYPE"
PROTOTYPE_BACKEND_ENV = "HS_BLOCK_W4A2_HOT_INT4_INTDOT_PROTOTYPE_BACKEND"


from test_hot_int4_integer_dot_production_layout import (  # noqa: E402
    GROUP_SIZE,
    _quantizer_config,
    _unpack_uint4_even_high_odd_low,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark Phase 5A/5B HOT INT4 int-dot score prototypes.")
    parser.add_argument("--heads", type=int, default=32)
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--hidden-dim", type=int, default=4096)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--hot-groups", type=int, default=1)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--backend", choices=("tiled_v1", "compact_v1"), default=os.environ.get(PROTOTYPE_BACKEND_ENV, "compact_v1"))
    parser.add_argument("--seed", type=int, default=20260612)
    parser.add_argument("--atol", type=float, default=1e-3)
    parser.add_argument("--rtol", type=float, default=1e-3)
    return parser.parse_args()


def _make_model_like_groups(
    num_groups: int,
    group_size: int,
    *,
    generator: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    centers = torch.empty((num_groups, 1), dtype=torch.float32).uniform_(-0.05, 0.05, generator=generator)
    amplitudes = torch.pow(
        10.0,
        torch.empty((num_groups, 1), dtype=torch.float32).uniform_(-2.0, -0.2, generator=generator),
    )
    values = centers + amplitudes * torch.randn((num_groups, group_size), dtype=torch.float32, generator=generator)
    return values.to(device=device, dtype=torch.float16)


def _make_wk_descriptor_pair(
    *,
    hidden_dim: int,
    num_key_value_heads: int,
    head_dim: int,
    generator: torch.Generator,
    device: torch.device,
):
    out_dim = num_key_value_heads * head_dim
    num_groups = hidden_dim // GROUP_SIZE
    weights = _make_model_like_groups(out_dim * num_groups, GROUP_SIZE, generator=generator, device=device)
    weights = weights.view(out_dim, hidden_dim).contiguous()
    quantizer = Quantizer(_quantizer_config())
    q_packed, q_scale, q_min = quantizer.quantize(weights)
    q_packed = q_packed.contiguous().view(out_dim, num_groups * (GROUP_SIZE // 2))
    q_scale = q_scale.contiguous().view(out_dim, num_groups).to(torch.float16)
    q_min = q_min.contiguous().view(out_dim, num_groups).to(torch.float16)
    q_unpacked = _unpack_uint4_even_high_odd_low(q_packed.reshape(-1, GROUP_SIZE // 2)).view(
        out_dim,
        num_groups,
        GROUP_SIZE,
    )
    qsum = q_unpacked.to(torch.int32).sum(dim=-1).to(torch.int32).contiguous()
    reordered = build_reordered_ds_int4_descriptor(
        q_packed=q_packed,
        q_scale=q_scale,
        q_min=q_min,
        qsum=qsum,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        group_size=GROUP_SIZE,
    )
    if reordered is None:
        raise AssertionError("Failed to build reordered W_K descriptor.")
    return (q_packed, q_scale, q_min, qsum), reordered


def _make_metadata(
    *,
    hidden_dim: int,
    tokens: int,
    hot_groups: int,
    generator: torch.Generator,
    device: torch.device,
):
    if tokens % GROUP_SIZE != 0:
        raise ValueError("tokens must be divisible by 64 for this prototype benchmark.")
    if hidden_dim % GROUP_SIZE != 0:
        raise ValueError("hidden_dim must be divisible by 64.")
    chunk_tokens = GROUP_SIZE
    chunks = []
    codec = BlockAsymINT2Inner64DenseOutlierInt4Inner64TokenTop1FP16RescueCodec(
        hidden_dim=hidden_dim,
        chunk_tokens=chunk_tokens,
        num_layers=1,
        group_size=GROUP_SIZE,
        token_block_size=GROUP_SIZE,
        outlier_k=hot_groups,
        rescue_k=1,
    )
    for chunk_idx, token_start in enumerate(range(0, tokens, chunk_tokens)):
        hidden = _make_model_like_groups(
            chunk_tokens * (hidden_dim // GROUP_SIZE),
            GROUP_SIZE,
            generator=generator,
            device=device,
        ).view(chunk_tokens, hidden_dim).contiguous()
        encoded = codec.encode(hidden, layer_idx=0, global_block_id=chunk_idx)
        chunks.append(
            SimpleNamespace(
                payload=encoded.payload.contiguous(),
                actual_bytes=int(encoded.actual_bytes),
                token_start=token_start,
                token_len=chunk_tokens,
            )
        )
    metadata = build_block_w4a2_batch_metadata(
        batch_chunks=chunks,
        hidden_dim=hidden_dim,
        chunk_tokens=chunk_tokens,
        outlier_k=hot_groups,
        device=device,
        rescue_k=1,
        token_block_size=GROUP_SIZE,
        dim_block_size=GROUP_SIZE,
    )
    if metadata is None:
        raise AssertionError("Failed to build BlockW4A2 metadata.")
    return metadata



def _build_compact_hot_lists(metadata, *, device: torch.device):
    """Build compact hot descriptors from production-style int4_block_ordinals.

    The compact list is indexed by [chunk, token_block, hot_slot]. Each slot stores
    the dense dim group and corresponding hot payload ordinal. hidden_qsum is
    indexed by [chunk, token_block, hot_slot, token_in_block] and is parsed from
    the packed hot INT4 payload bytes once during debug setup.
    """
    ordinals_cpu = metadata.int4_block_ordinals.detach().cpu().to(torch.int32).contiguous()
    if ordinals_cpu.dim() != 3:
        raise AssertionError("int4_block_ordinals must be [num_chunks, num_token_blocks, num_dim_blocks]")
    num_chunks, num_token_blocks, num_dim_blocks = [int(v) for v in ordinals_cpu.shape]
    counts = (ordinals_cpu >= 0).sum(dim=-1)
    hot_count = int(counts.max().item()) if int(counts.numel()) else 0
    if hot_count <= 0:
        raise AssertionError("compact_v1 requires at least one hot INT4 group")

    hot_dim_group_list = torch.full((num_chunks, num_token_blocks, hot_count), -1, dtype=torch.int32)
    hot_ordinal_list = torch.full_like(hot_dim_group_list, -1)
    hidden_qsum = torch.zeros((num_chunks, num_token_blocks, hot_count, GROUP_SIZE), dtype=torch.int32)

    arena_cpu = metadata.payload_view.arena.detach().cpu().contiguous()
    payload_offsets_cpu = metadata.payload_offsets.detach().cpu().to(torch.long).contiguous()
    int4_payload_offsets_cpu = metadata.int4_payload_offsets.detach().cpu().to(torch.long).contiguous()
    group_bytes = GROUP_SIZE // 2
    hot_group_token_block_bytes = GROUP_SIZE * group_bytes

    for chunk in range(num_chunks):
        payload_base = int(payload_offsets_cpu[chunk].item())
        hot_payload_base = payload_base + int(int4_payload_offsets_cpu[chunk].item())
        for token_block in range(num_token_blocks):
            hot_dim_groups = torch.nonzero(ordinals_cpu[chunk, token_block] >= 0, as_tuple=False).flatten().tolist()
            for hot_slot, dim_group in enumerate(hot_dim_groups):
                if hot_slot >= hot_count:
                    raise AssertionError("more hot slots than compact hot_count")
                hot_ordinal = int(ordinals_cpu[chunk, token_block, dim_group].item())
                if hot_ordinal < 0:
                    continue
                hot_dim_group_list[chunk, token_block, hot_slot] = int(dim_group)
                hot_ordinal_list[chunk, token_block, hot_slot] = hot_ordinal
                group_base = hot_payload_base + hot_ordinal * hot_group_token_block_bytes
                for token_in_block in range(GROUP_SIZE):
                    start = group_base + token_in_block * group_bytes
                    packed = arena_cpu[start : start + group_bytes].to(torch.int32)
                    hidden_qsum[chunk, token_block, hot_slot, token_in_block] = int(
                        ((packed >> 4) + (packed & 0x0F)).sum().item()
                    )

    return (
        hot_dim_group_list.to(device=device, non_blocking=True).contiguous(),
        hot_ordinal_list.to(device=device, non_blocking=True).contiguous(),
        hidden_qsum.to(device=device, non_blocking=True).contiguous(),
        hot_count,
    )


def _prepare_case(args: argparse.Namespace, device: torch.device) -> Dict[str, object]:
    if args.hidden_dim % GROUP_SIZE != 0:
        raise ValueError("--hidden-dim must be divisible by 64")
    if args.tokens % GROUP_SIZE != 0:
        raise ValueError("--tokens must be divisible by 64")
    if args.hot_groups <= 0 or args.hot_groups > args.hidden_dim // GROUP_SIZE:
        raise ValueError("--hot-groups must be in [1, hidden_dim/64]")

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(args.seed))
    num_key_value_heads = int(args.heads)
    metadata = _make_metadata(
        hidden_dim=int(args.hidden_dim),
        tokens=int(args.tokens),
        hot_groups=int(args.hot_groups),
        generator=generator,
        device=device,
    )
    wk_desc, wk_reordered = _make_wk_descriptor_pair(
        hidden_dim=int(args.hidden_dim),
        num_key_value_heads=num_key_value_heads,
        head_dim=int(args.head_dim),
        generator=generator,
        device=device,
    )
    q = (0.25 * torch.randn((int(args.heads), int(args.head_dim)), dtype=torch.float32, generator=generator)).to(
        device=device,
        dtype=torch.float16,
    ).contiguous()
    sampled_heads = torch.arange(int(args.heads), device=device, dtype=torch.long)
    sampled_tokens = torch.arange(int(args.tokens), device=device, dtype=torch.long)
    actual_hot_per_block = float((metadata.int4_block_ordinals >= 0).sum().item()) / max(
        1,
        int(metadata.int4_block_ordinals.size(0)) * int(metadata.int4_block_ordinals.size(1)),
    )
    hot_dim_group_list, hot_ordinal_list, hidden_qsum, compact_hot_count = _build_compact_hot_lists(
        metadata,
        device=device,
    )
    ext = load_block_w4a2_cuda_module()
    required = (
        "project_query_wk_hidden",
        "scores_hot_from_hidden_coeffs",
        "hot_int4_score_tensor_ab_cuda_debug",
        "hot_int4_score_intdot_tiled_v1_debug",
        "hot_int4_score_intdot_compact_v1_debug",
    )
    for fn_name in required:
        if not hasattr(ext, fn_name):
            raise RuntimeError(f"Missing extension function {fn_name}; rebuild the BlockW4A2 extension.")
    return {
        "ext": ext,
        "metadata": metadata,
        "q": q,
        "wk_desc": wk_desc,
        "wk_reordered": wk_reordered,
        "sampled_heads": sampled_heads,
        "sampled_tokens": sampled_tokens,
        "hot_dim_group_list": hot_dim_group_list,
        "hot_ordinal_list": hot_ordinal_list,
        "hidden_qsum": hidden_qsum,
        "compact_hot_count": compact_hot_count,
        "num_key_value_heads": num_key_value_heads,
        "actual_hot_per_block": actual_hot_per_block,
    }


def _call_a_existing(case: Dict[str, object], args: argparse.Namespace) -> torch.Tensor:
    ext = case["ext"]
    metadata = case["metadata"]
    q = case["q"]
    wk_q_packed, wk_scale, wk_min, _wk_qsum = case["wk_desc"]
    hidden_coeffs = ext.project_query_wk_hidden(
        q,
        wk_q_packed,
        wk_scale,
        wk_min,
        int(args.hidden_dim),
        int(args.heads),
        int(case["num_key_value_heads"]),
        int(args.head_dim),
        int(GROUP_SIZE),
    )
    return ext.scores_hot_from_hidden_coeffs(
        metadata.payload_view.arena,
        metadata.payload_offsets,
        metadata.payload_lengths,
        metadata.token_chunk_indices,
        metadata.token_local_indices,
        metadata.rescue_indices_offsets,
        metadata.rescue_values_offsets,
        metadata.int4_scale_offsets,
        metadata.int4_min_offsets,
        metadata.int4_payload_offsets,
        metadata.int2_scale_offsets,
        metadata.int2_min_offsets,
        metadata.int2_payload_offsets,
        metadata.int4_block_ordinals,
        metadata.int2_block_ordinals,
        hidden_coeffs,
        int(metadata.hidden_dim),
        int(metadata.chunk_tokens),
        int(metadata.outlier_k),
        int(metadata.encoded_len),
    )


def _call_b_debug_cuda(case: Dict[str, object], args: argparse.Namespace) -> torch.Tensor:
    ext = case["ext"]
    metadata = case["metadata"]
    wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, _wk_qsum_reordered = case["wk_reordered"]
    return ext.hot_int4_score_tensor_ab_cuda_debug(
        metadata.payload_view.arena,
        metadata.payload_offsets,
        metadata.token_chunk_indices,
        metadata.token_local_indices,
        metadata.int4_scale_offsets,
        metadata.int4_min_offsets,
        metadata.int4_payload_offsets,
        metadata.int4_block_ordinals,
        case["q"],
        wk_q_packed_reordered,
        wk_scale_reordered,
        wk_min_reordered,
        case["sampled_heads"],
        case["sampled_tokens"],
        int(metadata.hidden_dim),
        int(metadata.chunk_tokens),
        int(metadata.encoded_len),
        int(args.heads),
        int(case["num_key_value_heads"]),
        int(args.head_dim),
    )


def _call_b_tiled_v1(case: Dict[str, object], args: argparse.Namespace) -> torch.Tensor:
    ext = case["ext"]
    metadata = case["metadata"]
    wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, _wk_qsum_reordered = case["wk_reordered"]
    return ext.hot_int4_score_intdot_tiled_v1_debug(
        metadata.payload_view.arena,
        metadata.payload_offsets,
        metadata.token_chunk_indices,
        metadata.token_local_indices,
        metadata.int4_scale_offsets,
        metadata.int4_min_offsets,
        metadata.int4_payload_offsets,
        metadata.int4_block_ordinals,
        case["q"],
        wk_q_packed_reordered,
        wk_scale_reordered,
        wk_min_reordered,
        case["sampled_heads"],
        case["sampled_tokens"],
        int(metadata.hidden_dim),
        int(metadata.chunk_tokens),
        int(metadata.encoded_len),
        int(args.heads),
        int(case["num_key_value_heads"]),
        int(args.head_dim),
    )



def _call_b_compact_v1(case: Dict[str, object], args: argparse.Namespace) -> torch.Tensor:
    ext = case["ext"]
    metadata = case["metadata"]
    wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered = case["wk_reordered"]
    return ext.hot_int4_score_intdot_compact_v1_debug(
        metadata.payload_view.arena,
        metadata.payload_offsets,
        metadata.token_chunk_indices,
        metadata.token_local_indices,
        metadata.int4_scale_offsets,
        metadata.int4_min_offsets,
        metadata.int4_payload_offsets,
        case["hot_dim_group_list"],
        case["hot_ordinal_list"],
        case["hidden_qsum"],
        case["q"],
        wk_q_packed_reordered,
        wk_scale_reordered,
        wk_min_reordered,
        wk_qsum_reordered,
        case["sampled_heads"],
        case["sampled_tokens"],
        int(metadata.hidden_dim),
        int(metadata.chunk_tokens),
        int(metadata.encoded_len),
        int(args.heads),
        int(case["num_key_value_heads"]),
        int(args.head_dim),
    )


def _stats(name: str, ref: torch.Tensor, got: torch.Tensor, *, atol: float, rtol: float) -> Dict[str, float]:
    abs_err = (got.float() - ref.float()).abs()
    rel_err = abs_err / torch.clamp(ref.float().abs(), min=1e-6)
    passed = bool(torch.allclose(got.float(), ref.float(), atol=atol, rtol=rtol))
    result = {
        "passed": float(passed),
        "compared": float(abs_err.numel()),
        "max_abs": float(abs_err.max().item()) if int(abs_err.numel()) else 0.0,
        "mean_abs": float(abs_err.mean().item()) if int(abs_err.numel()) else 0.0,
        "p95_abs": float(torch.quantile(abs_err.float(), 0.95).item()) if int(abs_err.numel()) else 0.0,
        "p99_abs": float(torch.quantile(abs_err.float(), 0.99).item()) if int(abs_err.numel()) else 0.0,
        "max_rel": float(rel_err.max().item()) if int(rel_err.numel()) else 0.0,
        "p99_rel": float(torch.quantile(rel_err.float(), 0.99).item()) if int(rel_err.numel()) else 0.0,
    }
    print(
        f"{name}: compared={int(result['compared'])} "
        f"max_abs={result['max_abs']:.10e} mean_abs={result['mean_abs']:.10e} "
        f"p95_abs={result['p95_abs']:.10e} p99_abs={result['p99_abs']:.10e} "
        f"max_rel={result['max_rel']:.10e} p99_rel={result['p99_rel']:.10e} "
        f"passed={int(result['passed'])}"
    )
    return result


def _time_cuda(fn: Callable[[], torch.Tensor], *, warmup: int, iters: int) -> Tuple[float, torch.Tensor]:
    last = None
    for _ in range(int(warmup)):
        last = fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(int(iters)):
        last = fn()
    end.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(end)) / float(max(1, int(iters))), last


def main() -> None:
    args = _parse_args()
    if os.environ.get(PROTOTYPE_ENV, "1") != "1":
        raise RuntimeError(f"{PROTOTYPE_ENV}=0 disables the Phase 5 prototype benchmark.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Phase 5 benchmark requires CUDA.")
    case = _prepare_case(args, device)
    torch.cuda.synchronize()

    a_existing = _call_a_existing(case, args)
    b_debug = _call_b_debug_cuda(case, args)
    b_tiled = _call_b_tiled_v1(case, args)
    b_compact = _call_b_compact_v1(case, args)
    torch.cuda.synchronize()

    stats_a_tiled = _stats("A_existing_vs_B_tiled_v1", a_existing, b_tiled, atol=args.atol, rtol=args.rtol)
    stats_a_compact = _stats("A_existing_vs_B_compact_v1", a_existing, b_compact, atol=args.atol, rtol=args.rtol)
    stats_tiled_compact = _stats("B_tiled_v1_vs_B_compact_v1", b_tiled, b_compact, atol=args.atol, rtol=args.rtol)
    stats_debug_compact = _stats("B_debug_cuda_vs_B_compact_v1", b_debug, b_compact, atol=args.atol, rtol=args.rtol)
    correctness_passed = bool(
        stats_a_tiled["passed"]
        and stats_a_compact["passed"]
        and stats_tiled_compact["passed"]
        and stats_debug_compact["passed"]
    )

    a_ms, _ = _time_cuda(lambda: _call_a_existing(case, args), warmup=args.warmup, iters=args.iters)
    debug_ms, _ = _time_cuda(lambda: _call_b_debug_cuda(case, args), warmup=args.warmup, iters=args.iters)
    tiled_ms, _ = _time_cuda(lambda: _call_b_tiled_v1(case, args), warmup=args.warmup, iters=args.iters)
    compact_ms, _ = _time_cuda(lambda: _call_b_compact_v1(case, args), warmup=args.warmup, iters=args.iters)

    tiled_ratio_vs_a = tiled_ms / a_ms if a_ms > 0.0 else float("inf")
    tiled_ratio_vs_debug = tiled_ms / debug_ms if debug_ms > 0.0 else float("inf")
    compact_ratio_vs_a = compact_ms / a_ms if a_ms > 0.0 else float("inf")
    compact_ratio_vs_tiled = compact_ms / tiled_ms if tiled_ms > 0.0 else float("inf")
    compact_ratio_vs_debug = compact_ms / debug_ms if debug_ms > 0.0 else float("inf")
    case_name = f"synthetic_hg{args.hot_groups}_h{args.heads}_t{args.tokens}_hd{args.hidden_dim}_d{args.head_dim}"

    print("HOT INT4 int-dot tiled/compact prototype benchmark")
    print(f"case: {case_name}")
    print(f"prototype_env: {os.environ.get(PROTOTYPE_ENV, 'standalone-default-enabled')}")
    print(f"backend: {args.backend}")
    print(f"heads: {args.heads}")
    print(f"tokens: {args.tokens}")
    print(f"hidden_dim: {args.hidden_dim}")
    print(f"head_dim: {args.head_dim}")
    print(f"requested_hot_groups: {args.hot_groups}")
    print(f"actual_hot_groups_per_token_block: {case['actual_hot_per_block']:.4f}")
    print(f"compact_hot_count: {int(case['compact_hot_count'])}")
    print("compact_list_source: int4_block_ordinals")
    print("compact_cuda_scans: hot_count_only")
    print("uses_wk_qsum: yes")
    print("hidden_qsum: precomputed_from_packed_hot_payload")
    print("B_tiled_v1_shape: " + str(tuple(b_tiled.shape)))
    print("B_compact_v1_shape: " + str(tuple(b_compact.shape)))
    print("contribution: hot_int4_only")
    print("production_default_path_changed: no")
    print(f"A_existing_ms: {a_ms:.6f}")
    print(f"B_debug_cuda_ms: {debug_ms:.6f}")
    print(f"B_tiled_v1_ms: {tiled_ms:.6f}")
    print(f"B_compact_v1_ms: {compact_ms:.6f}")
    print(f"B_tiled_v1_vs_A_existing_ratio: {tiled_ratio_vs_a:.6f}")
    print(f"B_tiled_v1_vs_B_debug_cuda_ratio: {tiled_ratio_vs_debug:.6f}")
    print(f"compact_v1_vs_A_existing_ratio: {compact_ratio_vs_a:.6f}")
    print(f"compact_v1_vs_tiled_v1_ratio: {compact_ratio_vs_tiled:.6f}")
    print(f"compact_v1_vs_debug_cuda_ratio: {compact_ratio_vs_debug:.6f}")
    print(f"correctness_passed: {int(correctness_passed)}")


if __name__ == "__main__":
    main()
