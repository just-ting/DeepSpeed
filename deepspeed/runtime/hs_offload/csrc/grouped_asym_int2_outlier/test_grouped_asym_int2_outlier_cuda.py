import argparse
import sys
from pathlib import Path

import torch

import _grouped_asym_int2_outlier_cuda as ext

REPO_ROOT = Path(__file__).resolve().parents[7]
DEEPSPEED_ROOT = REPO_ROOT / "third-party" / "DeepSpeed"
if str(DEEPSPEED_ROOT) not in sys.path:
    sys.path.insert(0, str(DEEPSPEED_ROOT))

from deepspeed.inference.quantization.utils import DeQuantizer, Quantizer  # noqa: E402


def pack_uint2_sequential(codes: torch.Tensor) -> torch.Tensor:
    q_u = codes.to(torch.uint8) & 0x03
    return (
        ((q_u[:, 0::4] & 0x03) << 6)
        | ((q_u[:, 1::4] & 0x03) << 4)
        | ((q_u[:, 2::4] & 0x03) << 2)
        | (q_u[:, 3::4] & 0x03)
    )


def extract_token_outliers(x: torch.Tensor, outlier_k: int):
    if outlier_k == 0:
        return (
            x,
            torch.empty(x.size(0), 0, dtype=torch.int16, device=x.device),
            torch.empty(x.size(0), 0, dtype=torch.float16, device=x.device),
        )

    _, idx = torch.topk(x.abs(), outlier_k, dim=1)
    vals = torch.gather(x, 1, idx).to(torch.float16)

    body = x.clone()
    body.scatter_(1, idx, 0.0)

    return body, idx.to(torch.int16), vals


def encode_ref(
    x: torch.Tensor,
    group_size: int,
    outlier_k: int,
) -> torch.Tensor:
    assert x.dtype == torch.float16
    assert x.is_cuda
    assert x.dim() == 2

    chunk_tokens, hidden_dim = x.shape
    assert hidden_dim % 4 == 0
    assert hidden_dim % group_size == 0

    num_groups = hidden_dim // group_size

    body, outlier_indices, outlier_vals = extract_token_outliers(
        x,
        outlier_k,
    )

    body_grouped = body.view(chunk_tokens, num_groups, group_size)

    min_val = body_grouped.amin(dim=-1, keepdim=True).to(torch.float16)
    max_val = body_grouped.amax(dim=-1, keepdim=True).to(torch.float16)

    scale = ((max_val - min_val) / 3.0).clamp(min=1e-5).to(torch.float16)

    q_grouped = torch.round(
        (body_grouped - min_val) / scale
    ).clamp(0, 3).to(torch.uint8)

    q_flat = q_grouped.view(chunk_tokens, hidden_dim)
    packed = pack_uint2_sequential(q_flat)

    payload = torch.cat(
        [
            scale.contiguous().view(torch.uint8).reshape(-1),
            min_val.contiguous().view(torch.uint8).reshape(-1),
            outlier_indices.contiguous().view(torch.uint8).reshape(-1),
            outlier_vals.contiguous().view(torch.uint8).reshape(-1),
            packed.contiguous().view(torch.uint8).reshape(-1),
        ],
        dim=0,
    )

    return payload.contiguous()


def decode_ref(
    payload: torch.Tensor,
    chunk_tokens: int,
    hidden_dim: int,
    group_size: int,
    outlier_k: int,
) -> torch.Tensor:
    num_groups = hidden_dim // group_size

    scale_bytes_len = chunk_tokens * num_groups * 2
    min_bytes_len = chunk_tokens * num_groups * 2
    idx_bytes_len = chunk_tokens * outlier_k * 2
    val_bytes_len = chunk_tokens * outlier_k * 2
    packed_bytes_len = chunk_tokens * (hidden_dim // 4)

    p_scale = scale_bytes_len
    p_min = p_scale + min_bytes_len
    p_idx = p_min + idx_bytes_len
    p_val = p_idx + val_bytes_len

    scale = payload[:p_scale].contiguous().view(torch.float16).reshape(
        chunk_tokens,
        num_groups,
        1,
    )

    min_val = payload[p_scale:p_min].contiguous().view(torch.float16).reshape(
        chunk_tokens,
        num_groups,
        1,
    )

    outlier_indices = payload[p_min:p_idx].contiguous().view(torch.int16).reshape(
        chunk_tokens,
        outlier_k,
    )

    outlier_vals = payload[p_idx:p_val].contiguous().view(torch.float16).reshape(
        chunk_tokens,
        outlier_k,
    )

    packed = payload[p_val : p_val + packed_bytes_len].contiguous().view(
        torch.uint8
    ).reshape(
        chunk_tokens,
        hidden_dim // 4,
    )

    q0 = (packed >> 6) & 0x03
    q1 = (packed >> 4) & 0x03
    q2 = (packed >> 2) & 0x03
    q3 = packed & 0x03

    q_flat = torch.empty(
        (chunk_tokens, hidden_dim),
        dtype=torch.float16,
        device=payload.device,
    )

    q_flat[:, 0::4] = q0.to(torch.float16)
    q_flat[:, 1::4] = q1.to(torch.float16)
    q_flat[:, 2::4] = q2.to(torch.float16)
    q_flat[:, 3::4] = q3.to(torch.float16)

    out = (
        q_flat.view(chunk_tokens, num_groups, group_size) * scale + min_val
    ).view(
        chunk_tokens,
        hidden_dim,
    )

    if outlier_k > 0:
        out.scatter_(1, outlier_indices.to(torch.int64), outlier_vals)

    return out


def _pack_ds_int4_descriptor(weight: torch.Tensor, group_size: int):
    quant_config = {
        "num_bits": 4,
        "group_size": group_size,
        "group_dim": 1,
        "symmetric": False,
    }
    quantizer = Quantizer(quant_config)
    dequantizer = DeQuantizer(quant_config, dtype=torch.float16)

    q_packed, q_scale, q_min = quantizer.quantize(weight)
    out_dim, hidden_dim = weight.shape
    num_groups = hidden_dim // group_size

    q_packed = q_packed.contiguous().view(torch.uint8).reshape(out_dim, hidden_dim // 2)
    q_scale = q_scale.contiguous().view(out_dim, num_groups).to(torch.float16)
    q_min = q_min.contiguous().view(out_dim, num_groups).to(torch.float16)
    return q_packed, q_scale, q_min, dequantizer


def _metrics(new: torch.Tensor, ref: torch.Tensor):
    diff = (new.float() - ref.float()).abs()
    return {
        "max_abs": float(diff.max().item()) if diff.numel() > 0 else 0.0,
        "mean_abs": float(diff.mean().item()) if diff.numel() > 0 else 0.0,
    }


def _build_token_lookup(
    token_starts: torch.Tensor,
    token_lens: torch.Tensor,
    encoded_len: int,
):
    token_chunk_indices = torch.full(
        (int(encoded_len),),
        -1,
        device=token_starts.device,
        dtype=torch.int32,
    )
    token_local_indices = torch.full(
        (int(encoded_len),),
        -1,
        device=token_starts.device,
        dtype=torch.int32,
    )
    for chunk_idx in range(int(token_starts.numel())):
        start = int(token_starts[chunk_idx].item())
        length = int(token_lens[chunk_idx].item())
        if length <= 0:
            continue
        end = start + length
        token_chunk_indices[start:end] = int(chunk_idx)
        token_local_indices[start:end] = torch.arange(
            length,
            device=token_starts.device,
            dtype=torch.int32,
        )
    return token_chunk_indices.contiguous(), token_local_indices.contiguous()


def _make_score_payloads(
    chunk_tokens: int,
    hidden_dim: int,
    hidden_group_size: int,
    outlier_k: int,
    num_chunks: int,
    seed: int,
):
    torch.manual_seed(seed)

    payload_list = []
    decoded_chunks = []
    for chunk_idx in range(num_chunks):
        x = torch.randn(
            chunk_tokens,
            hidden_dim,
            device="cuda",
            dtype=torch.float16,
        )
        if outlier_k > 0:
            cols = torch.arange(min(outlier_k, hidden_dim), device="cuda")
            x[:, cols] = (100.0 + cols.float() + float(chunk_idx)).to(torch.float16)
        payload = encode_ref(
            x=x,
            group_size=hidden_group_size,
            outlier_k=outlier_k,
        )
        payload_list.append(payload)
        decoded_chunks.append(
            decode_ref(payload, chunk_tokens, hidden_dim, hidden_group_size, outlier_k)
        )

    payloads = torch.stack(payload_list, dim=0).contiguous()
    token_starts = torch.tensor(
        [chunk_idx * chunk_tokens for chunk_idx in range(num_chunks)],
        device="cuda",
        dtype=torch.int32,
    )
    token_lens = torch.tensor(
        [chunk_tokens for _ in range(num_chunks)],
        device="cuda",
        dtype=torch.int32,
    )
    encoded_len = int(chunk_tokens * num_chunks)
    decoded_full = torch.cat(decoded_chunks, dim=0).float()
    return payloads, token_starts, token_lens, encoded_len, decoded_full


def assert_parity(
    chunk_tokens: int,
    hidden_dim: int,
    group_size: int,
    outlier_k: int,
    seed: int,
):
    torch.manual_seed(seed)

    x = torch.randn(
        chunk_tokens,
        hidden_dim,
        device="cuda",
        dtype=torch.float16,
    )

    if outlier_k > 0:
        cols = torch.arange(min(outlier_k, hidden_dim), device="cuda")
        x[:, cols] = (100.0 + cols.float()).to(torch.float16)

    payload = encode_ref(
        x=x,
        group_size=group_size,
        outlier_k=outlier_k,
    )

    y_ref = decode_ref(
        payload=payload,
        chunk_tokens=chunk_tokens,
        hidden_dim=hidden_dim,
        group_size=group_size,
        outlier_k=outlier_k,
    )

    y_cuda = ext.decode(
        payload,
        chunk_tokens,
        hidden_dim,
        group_size,
        outlier_k,
    )

    y_into = torch.empty_like(y_ref)

    ext.decode_into(
        payload,
        y_into,
        chunk_tokens,
        hidden_dim,
        group_size,
        outlier_k,
    )

    torch.cuda.synchronize()

    diff = (y_cuda - y_ref).abs()
    diff_into = (y_into - y_ref).abs()

    max_abs = diff.max().item()
    max_abs_into = diff_into.max().item()

    atol = 4e-3

    if max_abs > atol or max_abs_into > atol:
        flat_idx = int(diff.argmax().item())
        token = flat_idx // hidden_dim
        dim = flat_idx % hidden_dim

        print("\nworst decode mismatch")
        print(f"  token      = {token}")
        print(f"  dim        = {dim}")
        print(f"  y_ref      = {float(y_ref[token, dim].item())}")
        print(f"  y_cuda     = {float(y_cuda[token, dim].item())}")
        print(f"  abs diff   = {float(diff[token, dim].item())}")

    assert max_abs <= atol, max_abs
    assert max_abs_into <= atol, max_abs_into


def assert_score_parity(
    chunk_tokens: int,
    hidden_dim: int,
    hidden_group_size: int,
    outlier_k: int,
    num_heads: int,
    num_key_value_heads: int,
    head_dim: int,
    wk_group_size: int,
    seed: int,
    score_atol: float,
    num_chunks: int = 1,
):
    payloads, token_starts, token_lens, encoded_len, decoded_full = _make_score_payloads(
        chunk_tokens=chunk_tokens,
        hidden_dim=hidden_dim,
        hidden_group_size=hidden_group_size,
        outlier_k=outlier_k,
        num_chunks=num_chunks,
        seed=seed,
    )
    token_chunk_indices, token_local_indices = _build_token_lookup(
        token_starts,
        token_lens,
        encoded_len,
    )

    torch.manual_seed(seed + 17)
    q = torch.randn(
        num_heads,
        head_dim,
        device="cuda",
        dtype=torch.float16,
    )
    wk = torch.randn(
        num_key_value_heads * head_dim,
        hidden_dim,
        device="cuda",
        dtype=torch.float16,
    )
    wk_q_packed, wk_scale, wk_min, wk_dequantizer = _pack_ds_int4_descriptor(wk, wk_group_size)

    softmax_scale = 0.75
    score_dequant = ext.score_ds_int4_wk_asym_no_rope(
        payloads,
        token_starts,
        token_lens,
        q,
        wk_q_packed,
        wk_scale,
        wk_min,
        encoded_len,
        hidden_dim,
        hidden_group_size,
        outlier_k,
        num_heads,
        num_key_value_heads,
        head_dim,
        wk_group_size,
        softmax_scale,
    )
    score_coeff_ref = ext.score_ds_int4_wk_asym_no_rope_coeff_int2(
        payloads,
        token_starts,
        token_lens,
        q,
        wk_q_packed,
        wk_scale,
        wk_min,
        encoded_len,
        hidden_dim,
        hidden_group_size,
        outlier_k,
        num_heads,
        num_key_value_heads,
        head_dim,
        wk_group_size,
        softmax_scale,
    )

    wk_ref = wk_dequantizer.dequantize(wk_q_packed, wk_scale, wk_min).to(torch.float32)
    head_to_kv = torch.arange(num_heads, device="cuda", dtype=torch.long) // max(1, num_heads // num_key_value_heads)
    wk_rows_per_head = (
        wk_ref.view(num_key_value_heads, head_dim, hidden_dim)
        .index_select(0, head_to_kv)
        .contiguous()
    )
    hidden_coeff_ref = torch.einsum("hd,hdi->hi", q.float(), wk_rows_per_head.float())
    score_ref = torch.einsum("ti,hi->ht", decoded_full.float(), hidden_coeff_ref.float()) * float(softmax_scale)

    coeff_vs_dequant = _metrics(score_coeff_ref, score_dequant)
    coeff_vs_ref = _metrics(score_coeff_ref, score_ref)
    print(
        "score_no_rope_compare "
        f"shape=[{encoded_len},{hidden_dim}] outlier_k={outlier_k} num_chunks={num_chunks} "
        f"coeff_vs_dequant_max_abs={coeff_vs_dequant['max_abs']:.6e} "
        f"coeff_vs_ref_max_abs={coeff_vs_ref['max_abs']:.6e}"
    )
    if not torch.allclose(score_coeff_ref, score_dequant, atol=float(score_atol), rtol=0.0):
        raise AssertionError(
            "grouped_asym_int2_outlier coeff-int2 reference mismatch exceeds tolerance: "
            f"max_abs={coeff_vs_dequant['max_abs']:.6e}, score_atol={float(score_atol):.6e}"
        )

    score_profiled_ref, timing_ref = ext.score_ds_int4_wk_asym_no_rope_coeff_int2_profiled(
        payloads,
        token_starts,
        token_lens,
        token_chunk_indices,
        token_local_indices,
        q,
        wk_q_packed,
        wk_scale,
        wk_min,
        encoded_len,
        hidden_dim,
        hidden_group_size,
        outlier_k,
        num_heads,
        num_key_value_heads,
        head_dim,
        wk_group_size,
        softmax_scale,
        0,
    )
    if not torch.allclose(score_profiled_ref, score_coeff_ref, atol=float(score_atol), rtol=0.0):
        raise AssertionError("profiled grouped coeff reference output mismatch")

    required_timing_keys = {
        "grouped_coeff_total_ms",
        "grouped_coeff_hidden_coeff_ms",
        "grouped_coeff_int2_body_ms",
        "grouped_coeff_outlier_correction_ms",
        "grouped_coeff_add_scale_ms",
        "grouped_coeff_lookup_ms",
    }
    if not required_timing_keys.issubset(set(timing_ref.keys())):
        raise AssertionError(f"missing timing keys: {required_timing_keys - set(timing_ref.keys())}")
    for key in required_timing_keys:
        if float(timing_ref[key]) < 0.0:
            raise AssertionError(f"timing key {key} must be >= 0, got {timing_ref[key]}")

    body_scores, outlier_scores = ext.score_ds_int4_wk_asym_no_rope_coeff_int2_split(
        payloads,
        token_starts,
        token_lens,
        token_chunk_indices,
        token_local_indices,
        q,
        wk_q_packed,
        wk_scale,
        wk_min,
        encoded_len,
        hidden_dim,
        hidden_group_size,
        outlier_k,
        num_heads,
        num_key_value_heads,
        head_dim,
        wk_group_size,
    )
    score_split = (body_scores + outlier_scores) * float(softmax_scale)
    split_vs_ref = _metrics(score_split, score_coeff_ref)
    if not torch.allclose(score_split, score_coeff_ref, atol=float(score_atol), rtol=0.0):
        raise AssertionError(
            "grouped coeff split body+outlier mismatch exceeds tolerance: "
            f"max_abs={split_vs_ref['max_abs']:.6e}, score_atol={float(score_atol):.6e}"
        )

    if outlier_k == 0:
        score_backend = ext.score_ds_int4_wk_asym_no_rope_coeff_int2_backend(
            payloads,
            token_starts,
            token_lens,
            token_chunk_indices,
            token_local_indices,
            q,
            wk_q_packed,
            wk_scale,
            wk_min,
            encoded_len,
            hidden_dim,
            hidden_group_size,
            outlier_k,
            num_heads,
            num_key_value_heads,
            head_dim,
            wk_group_size,
            softmax_scale,
            2,
        )
        score_profiled_backend, timing_backend = ext.score_ds_int4_wk_asym_no_rope_coeff_int2_profiled(
            payloads,
            token_starts,
            token_lens,
            token_chunk_indices,
            token_local_indices,
            q,
            wk_q_packed,
            wk_scale,
            wk_min,
            encoded_len,
            hidden_dim,
            hidden_group_size,
            outlier_k,
            num_heads,
            num_key_value_heads,
            head_dim,
            wk_group_size,
            softmax_scale,
            2,
        )
        backend_label = "fast-k0"
    else:
        score_backend = ext.score_ds_int4_wk_asym_no_rope_coeff_int2_backend(
            payloads,
            token_starts,
            token_lens,
            token_chunk_indices,
            token_local_indices,
            q,
            wk_q_packed,
            wk_scale,
            wk_min,
            encoded_len,
            hidden_dim,
            hidden_group_size,
            outlier_k,
            num_heads,
            num_key_value_heads,
            head_dim,
            wk_group_size,
            softmax_scale,
            1,
        )
        score_profiled_backend, timing_backend = ext.score_ds_int4_wk_asym_no_rope_coeff_int2_profiled(
            payloads,
            token_starts,
            token_lens,
            token_chunk_indices,
            token_local_indices,
            q,
            wk_q_packed,
            wk_scale,
            wk_min,
            encoded_len,
            hidden_dim,
            hidden_group_size,
            outlier_k,
            num_heads,
            num_key_value_heads,
            head_dim,
            wk_group_size,
            softmax_scale,
            1,
        )
        backend_label = "body-split"

    backend_vs_ref = _metrics(score_backend, score_coeff_ref)
    print(
        "score_no_rope_backend_compare "
        f"backend={backend_label} shape=[{encoded_len},{hidden_dim}] outlier_k={outlier_k} num_chunks={num_chunks} "
        f"max_abs={backend_vs_ref['max_abs']:.6e}"
    )
    if not torch.allclose(score_backend, score_coeff_ref, atol=float(score_atol), rtol=0.0):
        raise AssertionError(
            f"grouped coeff backend={backend_label} mismatch exceeds tolerance: "
            f"max_abs={backend_vs_ref['max_abs']:.6e}, score_atol={float(score_atol):.6e}"
        )
    if not torch.allclose(score_profiled_backend, score_backend, atol=float(score_atol), rtol=0.0):
        raise AssertionError(f"profiled grouped coeff backend={backend_label} output mismatch")
    if not required_timing_keys.issubset(set(timing_backend.keys())):
        raise AssertionError(
            f"missing backend timing keys: {required_timing_keys - set(timing_backend.keys())}"
        )
    for key in required_timing_keys:
        if float(timing_backend[key]) < 0.0:
            raise AssertionError(f"backend timing key {key} must be >= 0, got {timing_backend[key]}")




def bench(
    chunk_tokens: int,
    hidden_dim: int,
    group_size: int,
    outlier_k: int,
    iters: int,
):
    x = torch.randn(
        chunk_tokens,
        hidden_dim,
        device="cuda",
        dtype=torch.float16,
    )

    payload = encode_ref(
        x=x,
        group_size=group_size,
        outlier_k=outlier_k,
    )

    for _ in range(20):
        _ = ext.decode(
            payload,
            chunk_tokens,
            hidden_dim,
            group_size,
            outlier_k,
        )
        _ = decode_ref(
            payload,
            chunk_tokens,
            hidden_dim,
            group_size,
            outlier_k,
        )

    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    for _ in range(iters):
        _ = ext.decode(
            payload,
            chunk_tokens,
            hidden_dim,
            group_size,
            outlier_k,
        )
    end.record()

    torch.cuda.synchronize()
    cuda_ms = start.elapsed_time(end) / iters

    start.record()
    for _ in range(iters):
        _ = decode_ref(
            payload,
            chunk_tokens,
            hidden_dim,
            group_size,
            outlier_k,
        )
    end.record()

    torch.cuda.synchronize()
    torch_ms = start.elapsed_time(end) / iters

    payload_mb = payload.numel() / 1e6
    out_mb = chunk_tokens * hidden_dim * 2 / 1e6

    print("\nbenchmark")
    print(f"  shape       = [{chunk_tokens}, {hidden_dim}]")
    print(f"  group_size  = {group_size}")
    print(f"  outlier_k   = {outlier_k}")
    print(f"  payload MB  = {payload_mb:.3f}")
    print(f"  output MB   = {out_mb:.3f}")
    print(f"  cuda ext ms = {cuda_ms:.4f}")
    print(f"  torch ms    = {torch_ms:.4f}")
    print(f"  speedup     = {torch_ms / max(cuda_ms, 1e-9):.2f}x")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--hidden-dim", type=int, default=4096)
    parser.add_argument("--chunk-tokens", type=int, default=64)
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--outlier-k", type=int, default=8)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-kv-heads", type=int, default=2)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--wk-group-size", type=int, default=64)
    parser.add_argument("--score-atol", type=float, default=2e-3)

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    required_ext_symbols = [
        "score_ds_int4_wk_asym_no_rope_coeff_int2",
        "score_ds_int4_wk_asym_no_rope_coeff_int2_backend",
        "score_ds_int4_wk_asym_no_rope_coeff_int2_profiled",
        "score_ds_int4_wk_asym_no_rope_coeff_int2_split",
    ]
    missing_symbols = [name for name in required_ext_symbols if not hasattr(ext, name)]
    if missing_symbols:
        raise RuntimeError(
            "Expected grouped coeff-int2 symbols in grouped_asym_int2_outlier CUDA extension. "
            f"Missing: {missing_symbols}. Please rebuild the extension."
        )
    if args.num_heads <= 0 or args.num_kv_heads <= 0 or args.head_dim <= 0:
        raise ValueError("num_heads, num_kv_heads, and head_dim must be > 0")
    if args.num_heads % args.num_kv_heads != 0:
        raise ValueError("num_heads must be divisible by num_kv_heads")

    for hidden_dim in [128, 512, args.hidden_dim]:
        if hidden_dim % args.group_size != 0:
            continue

        for chunk_tokens in [1, 7, args.chunk_tokens]:
            for outlier_k in [
                0,
                min(args.outlier_k, hidden_dim),
                min(64, hidden_dim),
            ]:
                assert_parity(
                    chunk_tokens=chunk_tokens,
                    hidden_dim=hidden_dim,
                    group_size=args.group_size,
                    outlier_k=outlier_k,
                    seed=1234 + hidden_dim + chunk_tokens + outlier_k,
                )

    for hidden_dim in [128, args.hidden_dim]:
        if hidden_dim % args.group_size != 0 or hidden_dim % args.wk_group_size != 0:
            continue

        for chunk_tokens in [1, args.chunk_tokens]:
            for outlier_k in [0, min(args.outlier_k, hidden_dim)]:
                assert_score_parity(
                    chunk_tokens=chunk_tokens,
                    hidden_dim=hidden_dim,
                    hidden_group_size=args.group_size,
                    outlier_k=outlier_k,
                    num_heads=args.num_heads,
                    num_key_value_heads=args.num_kv_heads,
                    head_dim=args.head_dim,
                    wk_group_size=args.wk_group_size,
                    seed=4321 + hidden_dim + chunk_tokens + outlier_k,
                    score_atol=args.score_atol,
                    num_chunks=1,
                )

    if args.hidden_dim % args.group_size == 0 and args.hidden_dim % args.wk_group_size == 0:
        assert_score_parity(
            chunk_tokens=min(7, args.chunk_tokens),
            hidden_dim=args.hidden_dim,
            hidden_group_size=args.group_size,
            outlier_k=min(args.outlier_k, args.hidden_dim),
            num_heads=args.num_heads,
            num_key_value_heads=args.num_kv_heads,
            head_dim=args.head_dim,
            wk_group_size=args.wk_group_size,
            seed=8765 + args.hidden_dim + args.chunk_tokens,
            score_atol=args.score_atol,
            num_chunks=2,
        )

    bench(
        chunk_tokens=args.chunk_tokens,
        hidden_dim=args.hidden_dim,
        group_size=args.group_size,
        outlier_k=args.outlier_k,
        iters=args.iters,
    )


if __name__ == "__main__":
    main()
