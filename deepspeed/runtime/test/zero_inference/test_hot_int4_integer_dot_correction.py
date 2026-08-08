"""Verification-only prototype for hot INT4 hidden-group x INT4 W_K-group correction.

This script does not modify the production inference path. It validates that the
expanded integer-dot correction formula matches the current explicit dequantized
dot product for one asymmetric INT4 hidden group and one asymmetric INT4 weight
group of length K=64.

DeepSpeed's current INT4 helper stores a reciprocal-style scale:

  stored_scale = 15 / (max - min)
  dequant(x_q) = x_q / stored_scale + min

The user-facing formula below is validated in equivalent direct-step form, where
step = 1 / stored_scale:

  h = qh * sh + mh
  w = qw * sw + mw

  dot =
      sh * sw * sum(qh * qw)
    + sh * mw * sum(qh)
    + mh * sw * sum(qw)
    + mh * mw * K

This is a formula-level validation against the current on-the-fly explicit
dequantized dot product derived from the stored DeepSpeed-style scale/min
parameters. No CUDA microkernel is added here on purpose.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import torch


GROUP_SIZE = 64
QMAX = 15.0


@dataclass
class QuantizedGroups:
    q: torch.Tensor
    stored_scale: torch.Tensor
    min_value: torch.Tensor


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify hot INT4 integer-dot + scale/min correction against explicit dequantized dots."
    )
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--vector-cases", type=int, default=4096)
    parser.add_argument("--block-cases", type=int, default=256)
    parser.add_argument("--group-size", type=int, default=GROUP_SIZE)
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--rtol", type=float, default=1e-6)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--benchmark-cases", type=int, default=65536)
    parser.add_argument("--benchmark-iters", type=int, default=100)
    parser.add_argument("--benchmark-warmup", type=int, default=20)
    parser.add_argument("--skip-benchmark", action="store_true")
    return parser.parse_args()


def _resolve_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")
        return torch.device("cuda")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _make_random_groups(
    num_groups: int,
    group_size: int,
    *,
    generator: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    centers = torch.empty((num_groups, 1), dtype=torch.float32).uniform_(-6.0, 6.0, generator=generator)
    amplitudes = torch.pow(
        10.0,
        torch.empty((num_groups, 1), dtype=torch.float32).uniform_(-1.0, 2.0, generator=generator),
    )

    gaussian = centers + amplitudes * torch.randn((num_groups, group_size), dtype=torch.float32, generator=generator)
    uniform = centers + amplitudes * torch.empty((num_groups, group_size), dtype=torch.float32).uniform_(
        -1.0,
        1.0,
        generator=generator,
    )

    ramp = torch.linspace(-1.0, 1.0, group_size, dtype=torch.float32).view(1, group_size)
    ramp = ramp.expand(num_groups, group_size)
    ramp_noise = 0.02 * torch.randn((num_groups, group_size), dtype=torch.float32, generator=generator)
    ramp_case = centers + amplitudes * (ramp + ramp_noise)

    near_constant = centers + amplitudes * 2e-2 * torch.randn(
        (num_groups, group_size),
        dtype=torch.float32,
        generator=generator,
    )

    mode = torch.randint(0, 4, (num_groups, 1), generator=generator, dtype=torch.int64)
    values = torch.where(mode == 0, gaussian, uniform)
    values = torch.where(mode == 2, ramp_case, values)
    values = torch.where(mode == 3, near_constant, values)
    return values.to(device=device, dtype=torch.float16)


def _quantize_ds_style_asym_int4(groups: torch.Tensor) -> QuantizedGroups:
    if groups.dim() != 2:
        raise ValueError(f"Expected [num_groups, group_size], got shape={tuple(groups.shape)}")

    min_value = groups.amin(dim=-1, keepdim=True).to(torch.float16)
    max_value = groups.amax(dim=-1, keepdim=True).to(torch.float16)

    group_range = (max_value.float() - min_value.float()).abs()
    safe_range = torch.where(group_range > 0, group_range, torch.ones_like(group_range))
    stored_scale = (QMAX / safe_range).to(torch.float16)

    q = torch.round((groups.float() - min_value.float()) * stored_scale.float()).clamp_(0.0, QMAX).to(torch.uint8)
    return QuantizedGroups(q=q.contiguous(), stored_scale=stored_scale.contiguous(), min_value=min_value.contiguous())


def _dequantize_from_stored_params(quantized: QuantizedGroups, *, dtype: torch.dtype) -> torch.Tensor:
    return quantized.q.to(dtype=dtype) / quantized.stored_scale.to(dtype=dtype) + quantized.min_value.to(dtype=dtype)


def _correction_dot(
    hidden_q: QuantizedGroups,
    weight_q: QuantizedGroups,
    *,
    dtype: torch.dtype,
) -> torch.Tensor:
    qh = hidden_q.q.to(dtype=dtype)
    qw = weight_q.q.to(dtype=dtype)
    sh = hidden_q.stored_scale.to(dtype=dtype).reciprocal()
    sw = weight_q.stored_scale.to(dtype=dtype).reciprocal()
    mh = hidden_q.min_value.to(dtype=dtype)
    mw = weight_q.min_value.to(dtype=dtype)
    k = float(hidden_q.q.size(-1))

    int_dot = (qh * qw).sum(dim=-1)
    qh_sum = qh.sum(dim=-1)
    qw_sum = qw.sum(dim=-1)

    return (
        sh.squeeze(-1) * sw.squeeze(-1) * int_dot
        + sh.squeeze(-1) * mw.squeeze(-1) * qh_sum
        + mh.squeeze(-1) * sw.squeeze(-1) * qw_sum
        + mh.squeeze(-1) * mw.squeeze(-1) * k
    )


def _collect_correctness_inputs(args: argparse.Namespace, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.seed)

    vector_hidden = _make_random_groups(args.vector_cases, args.group_size, generator=generator, device=device)
    vector_weight = _make_random_groups(args.vector_cases, args.group_size, generator=generator, device=device)

    block_group_count = args.block_cases * args.group_size
    block_hidden = _make_random_groups(block_group_count, args.group_size, generator=generator, device=device)
    block_weight = _make_random_groups(block_group_count, args.group_size, generator=generator, device=device)

    hidden = torch.cat((vector_hidden, block_hidden), dim=0)
    weight = torch.cat((vector_weight, block_weight), dim=0)
    return hidden, weight


def _verify_formula(
    hidden_groups: torch.Tensor,
    weight_groups: torch.Tensor,
    *,
    atol: float,
    rtol: float,
) -> tuple[float, float, int]:
    hidden_q = _quantize_ds_style_asym_int4(hidden_groups)
    weight_q = _quantize_ds_style_asym_int4(weight_groups)

    ref = (_dequantize_from_stored_params(hidden_q, dtype=torch.float64) * _dequantize_from_stored_params(weight_q, dtype=torch.float64)).sum(dim=-1)
    corr = _correction_dot(hidden_q, weight_q, dtype=torch.float64)

    abs_err = (corr - ref).abs()
    max_abs = float(abs_err.max().item()) if abs_err.numel() else 0.0
    mean_abs = float(abs_err.mean().item()) if abs_err.numel() else 0.0

    if not torch.allclose(corr, ref, atol=atol, rtol=rtol):
        worst = int(abs_err.argmax().item())
        raise AssertionError(
            "Integer-dot correction mismatch: "
            f"worst_group={worst}, ref={ref[worst].item():.10f}, corr={corr[worst].item():.10f}, "
            f"abs_err={abs_err[worst].item():.10f}, atol={atol}, rtol={rtol}"
        )

    return max_abs, mean_abs, int(abs_err.numel())


def _benchmark_ms(
    fn,
    *,
    device: torch.device,
    warmup: int,
    iters: int,
) -> float:
    if device.type == "cuda":
        for _ in range(max(0, warmup)):
            fn()
        torch.cuda.synchronize(device=device)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(max(1, iters)):
            fn()
        end.record()
        end.synchronize()
        return float(start.elapsed_time(end) / max(1, iters))

    for _ in range(max(0, warmup)):
        fn()
    start_t = time.perf_counter()
    for _ in range(max(1, iters)):
        fn()
    elapsed_s = time.perf_counter() - start_t
    return 1000.0 * elapsed_s / max(1, iters)


def _run_benchmark(args: argparse.Namespace, device: torch.device) -> tuple[float, float]:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.seed + 1)

    hidden_groups = _make_random_groups(args.benchmark_cases, args.group_size, generator=generator, device=device)
    weight_groups = _make_random_groups(args.benchmark_cases, args.group_size, generator=generator, device=device)
    hidden_q = _quantize_ds_style_asym_int4(hidden_groups)
    weight_q = _quantize_ds_style_asym_int4(weight_groups)

    def explicit_dequant_dot() -> torch.Tensor:
        hidden = _dequantize_from_stored_params(hidden_q, dtype=torch.float32)
        weight = _dequantize_from_stored_params(weight_q, dtype=torch.float32)
        return (hidden * weight).sum(dim=-1)

    def correction_dot() -> torch.Tensor:
        return _correction_dot(hidden_q, weight_q, dtype=torch.float32)

    explicit_ms = _benchmark_ms(
        explicit_dequant_dot,
        device=device,
        warmup=args.benchmark_warmup,
        iters=args.benchmark_iters,
    )
    correction_ms = _benchmark_ms(
        correction_dot,
        device=device,
        warmup=args.benchmark_warmup,
        iters=args.benchmark_iters,
    )
    return explicit_ms, correction_ms


def main() -> None:
    args = _parse_args()
    if args.group_size != GROUP_SIZE:
        raise ValueError(f"This prototype is scoped to K={GROUP_SIZE}; got group_size={args.group_size}.")

    device = _resolve_device(args.device)
    hidden_groups, weight_groups = _collect_correctness_inputs(args, device)
    max_abs, mean_abs, compared_groups = _verify_formula(
        hidden_groups,
        weight_groups,
        atol=args.atol,
        rtol=args.rtol,
    )

    timing = None
    if not args.skip_benchmark:
        timing = _run_benchmark(args, device)

    print("Hot INT4 integer-dot correction verification")
    print(f"device: {device}")
    print(f"vector_cases: {args.vector_cases}")
    print(f"block_cases: {args.block_cases} (each contributes 64 inner64 groups)")
    print(f"compared_groups: {compared_groups}")
    print("quantization_rule: local DeepSpeed-style asymmetric INT4 (stored_scale = 15 / (max - min), dequant = q / stored_scale + min)")
    print("cuda_microkernel: skipped")
    print(f"max_abs_error: {max_abs:.10e}")
    print(f"mean_abs_error: {mean_abs:.10e}")

    if timing is None:
        print("timing: skipped")
    else:
        explicit_ms, correction_ms = timing
        print(f"benchmark_cases: {args.benchmark_cases}")
        print(f"explicit_dequant_dot_ms: {explicit_ms:.6f}")
        print(f"integer_dot_plus_correction_ms: {correction_ms:.6f}")


if __name__ == "__main__":
    main()
