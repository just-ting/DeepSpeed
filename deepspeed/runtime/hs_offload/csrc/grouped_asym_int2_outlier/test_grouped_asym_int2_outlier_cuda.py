import argparse

import torch

import _grouped_asym_int2_outlier_cuda as ext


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
    mean_abs = diff.mean().item()

    num_bad_2e3 = int((diff > 2e-3).sum().item())
    num_bad_4e3 = int((diff > 4e-3).sum().item())
    total = diff.numel()

    ATOL = 4e-3

    if max_abs > ATOL or max_abs_into > ATOL:
        flat_idx = int(diff.argmax().item())
        token = flat_idx // hidden_dim
        dim = flat_idx % hidden_dim

        print("\nworst mismatch")
        print(f"  token      = {token}")
        print(f"  dim        = {dim}")
        print(f"  y_ref      = {float(y_ref[token, dim].item())}")
        print(f"  y_cuda     = {float(y_cuda[token, dim].item())}")
        print(f"  abs diff   = {float(diff[token, dim].item())}")

    assert max_abs <= ATOL, max_abs
    assert max_abs_into <= ATOL, max_abs_into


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

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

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

    bench(
        chunk_tokens=args.chunk_tokens,
        hidden_dim=args.hidden_dim,
        group_size=args.group_size,
        outlier_k=args.outlier_k,
        iters=args.iters,
    )


if __name__ == "__main__":
    main()