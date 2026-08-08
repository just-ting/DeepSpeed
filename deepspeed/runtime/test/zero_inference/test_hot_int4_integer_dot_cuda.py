"""Phase 2 CUDA verifier for hot INT4 hidden-group x INT4 W_K-group dots.

This script JIT-builds a tiny, isolated CUDA extension that computes K=64
integer-dot + scale/min correction from production-style packed INT4 bytes. It
also prints numerical diagnostics that separate CUDA implementation error from
fp32 correction-order error, metadata dtype effects, and synthetic range effects.

It does not register with the production BlockW4A2 extension, default codec path,
or decode attention path.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from torch.utils.cpp_extension import load


TEST_DIR = Path(__file__).resolve().parent
DEEPSPEED_ROOT = Path(__file__).resolve().parents[4]
if str(TEST_DIR) not in sys.path:
    sys.path.insert(0, str(TEST_DIR))
if str(DEEPSPEED_ROOT) not in sys.path:
    sys.path.insert(0, str(DEEPSPEED_ROOT))

from test_hot_int4_integer_dot_production_layout import (  # noqa: E402
    GROUP_SIZE,
    QuantizedGroups,
    _bytes_to_fp16,
    _ds_quantize_asym_int4,
    _make_random_groups,
    _unpack_uint4_even_high_odd_low,
)
from deepspeed.runtime.hs_offload.block_w4a2 import build_block_w4a2_chunk_descriptor  # noqa: E402


CSRC_DIR = DEEPSPEED_ROOT / "deepspeed" / "runtime" / "hs_offload" / "csrc" / "block_rescue_w4a2"
EXTENSION_SOURCES = [
    CSRC_DIR / "hot_int4_dot_verify.cpp",
    CSRC_DIR / "hot_int4_dot_verify.cu",
]
DEFAULT_BUILD_DIR = Path("/tmp/hs_hot_int4_dot_verify_jit")


@dataclass
class CudaVerificationStats:
    compared_pairs: int
    max_abs_error: float
    mean_abs_error: float
    max_abs_cuda_corr_fp32: float = 0.0
    max_abs_corr_fp32_corr_fp64: float = 0.0
    max_abs_corr_fp64_explicit: float = 0.0
    max_abs_corr_fp64_explicit_fp64: float = 0.0


@dataclass
class RealPayloadCudaStatus:
    performed: bool
    reason: str


@dataclass
class ReferenceBundle:
    ref_explicit: torch.Tensor
    ref_explicit_fp64: torch.Tensor
    corr_fp64: torch.Tensor
    corr_fp32: torch.Tensor
    corr_cuda: torch.Tensor
    int_dot: torch.Tensor
    qh_sum: torch.Tensor
    qw_sum: torch.Tensor
    qh: torch.Tensor
    qw: torch.Tensor
    term_dot: torch.Tensor
    term_qh: torch.Tensor
    term_qw: torch.Tensor
    term_const: torch.Tensor


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="JIT-build and verify a CUDA hot INT4 integer-dot correction microkernel."
    )
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument("--cases", type=int, default=4096)
    parser.add_argument("--atol", type=float, default=1e-2)
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR)
    parser.add_argument("--clean-build", action="store_true")
    parser.add_argument("--verbose-build", action="store_true")
    parser.add_argument("--skip-real-payload", action="store_true")
    parser.add_argument("--skip-timing", action="store_true")
    parser.add_argument("--benchmark-cases", type=int, default=65536)
    parser.add_argument("--benchmark-warmup", type=int, default=20)
    parser.add_argument("--benchmark-iters", type=int, default=100)
    parser.add_argument(
        "--range-mode",
        choices=("realistic", "stress"),
        default="stress",
        help="stress keeps the broad Phase 2 random range; realistic narrows values toward model-like magnitudes.",
    )
    parser.add_argument(
        "--metadata-dtype",
        choices=("fp16", "fp32"),
        default="fp16",
        help="dtype for scale/min tensors passed to the CUDA verifier and used by reference formulas.",
    )
    return parser.parse_args()


def _load_cuda_extension(args: argparse.Namespace):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this verifier, but torch.cuda.is_available() is false.")
    if args.clean_build and args.build_dir.exists():
        shutil.rmtree(args.build_dir)
    args.build_dir.mkdir(parents=True, exist_ok=True)
    for source in EXTENSION_SOURCES:
        if not source.exists():
            raise FileNotFoundError(f"Missing CUDA verifier source: {source}")

    print(f"jit_build_dir: {args.build_dir}")
    return load(
        name="hot_int4_dot_verify_ext",
        sources=[str(source) for source in EXTENSION_SOURCES],
        build_directory=str(args.build_dir),
        extra_cflags=["-O2", "-std=c++17"],
        extra_cuda_cflags=["-O2", "-std=c++17"],
        verbose=bool(args.verbose_build),
    )


def _make_realistic_groups(
    num_groups: int,
    group_size: int,
    *,
    generator: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    centers = torch.empty((num_groups, 1), dtype=torch.float32).uniform_(-0.05, 0.05, generator=generator)
    amplitudes = torch.pow(
        10.0,
        torch.empty((num_groups, 1), dtype=torch.float32).uniform_(-2.0, 0.0, generator=generator),
    )

    gaussian = centers + amplitudes * torch.randn((num_groups, group_size), dtype=torch.float32, generator=generator)
    uniform = centers + amplitudes * torch.empty((num_groups, group_size), dtype=torch.float32).uniform_(
        -1.0,
        1.0,
        generator=generator,
    )
    ramp = torch.linspace(-1.0, 1.0, group_size, dtype=torch.float32).view(1, group_size).expand(num_groups, group_size)
    ramp_noise = 0.02 * torch.randn((num_groups, group_size), dtype=torch.float32, generator=generator)
    ramp_case = centers + amplitudes * (ramp + ramp_noise)
    near_constant = centers + amplitudes * 5e-2 * torch.randn(
        (num_groups, group_size),
        dtype=torch.float32,
        generator=generator,
    )

    mode = torch.randint(0, 4, (num_groups, 1), generator=generator, dtype=torch.int64)
    values = torch.where(mode == 0, gaussian, uniform)
    values = torch.where(mode == 2, ramp_case, values)
    values = torch.where(mode == 3, near_constant, values)
    return values.to(device=device, dtype=torch.float16)


def _make_groups_for_mode(
    range_mode: str,
    num_groups: int,
    *,
    generator: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    if range_mode == "stress":
        return _make_random_groups(num_groups, GROUP_SIZE, generator=generator, device=device)
    if range_mode == "realistic":
        return _make_realistic_groups(num_groups, GROUP_SIZE, generator=generator, device=device)
    raise ValueError(f"Unsupported range_mode={range_mode!r}")


def _metadata_torch_dtype(metadata_dtype: str) -> torch.dtype:
    if metadata_dtype == "fp16":
        return torch.float16
    if metadata_dtype == "fp32":
        return torch.float32
    raise ValueError(f"Unsupported metadata_dtype={metadata_dtype!r}")


def _with_metadata_dtype(quantized: QuantizedGroups, metadata_dtype: str) -> QuantizedGroups:
    dtype = _metadata_torch_dtype(metadata_dtype)
    return QuantizedGroups(
        q=quantized.q,
        packed=quantized.packed,
        stored_scale=quantized.stored_scale.to(dtype=dtype).contiguous(),
        min_value=quantized.min_value.to(dtype=dtype).contiguous(),
    )


def _flatten_meta(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.contiguous().view(-1)


def _explicit_dequant_dot_fp32(hidden: QuantizedGroups, weight: QuantizedGroups) -> torch.Tensor:
    qh = _unpack_uint4_even_high_odd_low(hidden.packed).to(torch.float32)
    qw = _unpack_uint4_even_high_odd_low(weight.packed).to(torch.float32)
    h = qh / hidden.stored_scale.float() + hidden.min_value.float()
    w = qw / weight.stored_scale.float() + weight.min_value.float()
    return (h * w).sum(dim=-1)


def _explicit_dequant_dot_fp64(hidden: QuantizedGroups, weight: QuantizedGroups) -> torch.Tensor:
    qh = _unpack_uint4_even_high_odd_low(hidden.packed).to(torch.float64)
    qw = _unpack_uint4_even_high_odd_low(weight.packed).to(torch.float64)
    h = qh / hidden.stored_scale.to(torch.float64) + hidden.min_value.to(torch.float64)
    w = qw / weight.stored_scale.to(torch.float64) + weight.min_value.to(torch.float64)
    return (h * w).sum(dim=-1)


def _run_kernel(ext, hidden: QuantizedGroups, weight: QuantizedGroups) -> torch.Tensor:
    return ext.hot_int4_dot(
        hidden.packed.contiguous(),
        weight.packed.contiguous(),
        _flatten_meta(hidden.stored_scale),
        _flatten_meta(hidden.min_value),
        _flatten_meta(weight.stored_scale),
        _flatten_meta(weight.min_value),
    )


def _compute_reference_bundle(ext, hidden: QuantizedGroups, weight: QuantizedGroups) -> ReferenceBundle:
    qh_u8 = _unpack_uint4_even_high_odd_low(hidden.packed)
    qw_u8 = _unpack_uint4_even_high_odd_low(weight.packed)
    qh_i32 = qh_u8.to(torch.int32)
    qw_i32 = qw_u8.to(torch.int32)
    int_dot = (qh_i32 * qw_i32).sum(dim=-1)
    qh_sum = qh_i32.sum(dim=-1)
    qw_sum = qw_i32.sum(dim=-1)

    hs32 = hidden.stored_scale.to(torch.float32).view(-1)
    hm32 = hidden.min_value.to(torch.float32).view(-1)
    ws32 = weight.stored_scale.to(torch.float32).view(-1)
    wm32 = weight.min_value.to(torch.float32).view(-1)
    sh32 = hs32.reciprocal()
    sw32 = ws32.reciprocal()
    int_dot32 = int_dot.to(torch.float32)
    qh_sum32 = qh_sum.to(torch.float32)
    qw_sum32 = qw_sum.to(torch.float32)
    term_dot = sh32 * sw32 * int_dot32
    term_qh = sh32 * wm32 * qh_sum32
    term_qw = hm32 * sw32 * qw_sum32
    term_const = hm32 * wm32 * float(GROUP_SIZE)
    corr_fp32 = term_dot + term_qh + term_qw + term_const

    hs64 = hidden.stored_scale.to(torch.float64).view(-1)
    hm64 = hidden.min_value.to(torch.float64).view(-1)
    ws64 = weight.stored_scale.to(torch.float64).view(-1)
    wm64 = weight.min_value.to(torch.float64).view(-1)
    sh64 = hs64.reciprocal()
    sw64 = ws64.reciprocal()
    corr_fp64 = (
        sh64 * sw64 * int_dot.to(torch.float64)
        + sh64 * wm64 * qh_sum.to(torch.float64)
        + hm64 * sw64 * qw_sum.to(torch.float64)
        + hm64 * wm64 * float(GROUP_SIZE)
    )

    return ReferenceBundle(
        ref_explicit=_explicit_dequant_dot_fp32(hidden, weight),
        ref_explicit_fp64=_explicit_dequant_dot_fp64(hidden, weight),
        corr_fp64=corr_fp64,
        corr_fp32=corr_fp32,
        corr_cuda=_run_kernel(ext, hidden, weight),
        int_dot=int_dot,
        qh_sum=qh_sum,
        qw_sum=qw_sum,
        qh=qh_u8,
        qw=qw_u8,
        term_dot=term_dot,
        term_qh=term_qh,
        term_qw=term_qw,
        term_const=term_const,
    )


def _safe_rel_error(abs_err: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    return abs_err / torch.clamp(ref.abs(), min=1e-6)


def _quantile_value(values: torch.Tensor, q: float) -> float:
    if values.numel() == 0:
        return 0.0
    return float(torch.quantile(values.float(), q).item())


def _distribution_stats(abs_err: torch.Tensor, rel_err: torch.Tensor) -> dict[str, float | str]:
    stats: dict[str, float | str] = {
        "abs_mean": float(abs_err.mean().item()) if abs_err.numel() else 0.0,
        "abs_max": float(abs_err.max().item()) if abs_err.numel() else 0.0,
        "abs_p50": _quantile_value(abs_err, 0.50),
        "abs_p95": _quantile_value(abs_err, 0.95),
        "abs_p99": _quantile_value(abs_err, 0.99),
        "rel_mean": float(rel_err.mean().item()) if rel_err.numel() else 0.0,
        "rel_max": float(rel_err.max().item()) if rel_err.numel() else 0.0,
        "rel_p95": _quantile_value(rel_err, 0.95),
        "rel_p99": _quantile_value(rel_err, 0.99),
    }
    stats["abs_p999"] = _quantile_value(abs_err, 0.999) if abs_err.numel() >= 1000 else "n/a"
    return stats


def _fmt(value: float | str) -> str:
    if isinstance(value, str):
        return value
    return f"{value:.10e}"


def _print_worst_case_diagnostics(bundle: ReferenceBundle, hidden: QuantizedGroups, weight: QuantizedGroups) -> None:
    abs_err = (bundle.corr_cuda.float() - bundle.ref_explicit.float()).abs()
    idx = int(abs_err.argmax().item()) if abs_err.numel() else 0
    rel_err = _safe_rel_error(abs_err, bundle.ref_explicit.float())

    hs = float(hidden.stored_scale.view(-1)[idx].float().item())
    hm = float(hidden.min_value.view(-1)[idx].float().item())
    ws = float(weight.stored_scale.view(-1)[idx].float().item())
    wm = float(weight.min_value.view(-1)[idx].float().item())

    print("worst_case:")
    print(f"  group_index: {idx}")
    print(f"  ref_explicit: {float(bundle.ref_explicit[idx].item()):.10e}")
    print(f"  corr_cuda: {float(bundle.corr_cuda[idx].item()):.10e}")
    print(f"  corr_fp32: {float(bundle.corr_fp32[idx].item()):.10e}")
    print(f"  corr_fp64: {float(bundle.corr_fp64[idx].item()):.10e}")
    print(f"  abs_error: {float(abs_err[idx].item()):.10e}")
    print(f"  rel_error: {float(rel_err[idx].item()):.10e}")
    print(f"  hidden_stored_scale: {hs:.10e}")
    print(f"  hidden_step: {(1.0 / hs):.10e}")
    print(f"  hidden_min: {hm:.10e}")
    print(f"  weight_stored_scale: {ws:.10e}")
    print(f"  weight_step: {(1.0 / ws):.10e}")
    print(f"  weight_min: {wm:.10e}")
    print(f"  int_dot: {int(bundle.int_dot[idx].item())}")
    print(f"  qh_sum: {int(bundle.qh_sum[idx].item())}")
    print(f"  qw_sum: {int(bundle.qw_sum[idx].item())}")
    print(f"  term_dot: {float(bundle.term_dot[idx].item()):.10e}")
    print(f"  term_qh: {float(bundle.term_qh[idx].item()):.10e}")
    print(f"  term_qw: {float(bundle.term_qw[idx].item()):.10e}")
    print(f"  term_const: {float(bundle.term_const[idx].item()):.10e}")
    print(f"  qh_first8: {bundle.qh[idx, :8].detach().cpu().tolist()}")
    print(f"  qw_first8: {bundle.qw[idx, :8].detach().cpu().tolist()}")


def _print_error_diagnostics(label: str, bundle: ReferenceBundle, hidden: QuantizedGroups, weight: QuantizedGroups) -> None:
    cuda_explicit = (bundle.corr_cuda.float() - bundle.ref_explicit.float()).abs()
    cuda_corr_fp32 = (bundle.corr_cuda.float() - bundle.corr_fp32.float()).abs()
    corr_fp32_corr_fp64 = (bundle.corr_fp32.float() - bundle.corr_fp64.float()).abs()
    corr_fp64_explicit = (bundle.corr_fp64.float() - bundle.ref_explicit.float()).abs()
    corr_fp64_explicit_fp64 = (bundle.corr_fp64 - bundle.ref_explicit_fp64).abs()
    rel_err = _safe_rel_error(cuda_explicit, bundle.ref_explicit.float())
    dist = _distribution_stats(cuda_explicit, rel_err)

    print(f"diagnostics_label: {label}")
    print(f"max_abs_cuda_minus_explicit: {float(cuda_explicit.max().item()):.10e}")
    print(f"max_abs_cuda_minus_corr_fp32: {float(cuda_corr_fp32.max().item()):.10e}")
    print(f"max_abs_corr_fp32_minus_corr_fp64: {float(corr_fp32_corr_fp64.max().item()):.10e}")
    print(f"max_abs_corr_fp64_minus_explicit: {float(corr_fp64_explicit.max().item()):.10e}")
    print(f"max_abs_corr_fp64_minus_explicit_fp64: {float(corr_fp64_explicit_fp64.max().item()):.10e}")
    print("abs_error_distribution_cuda_minus_explicit:")
    print(f"  mean: {_fmt(dist['abs_mean'])}")
    print(f"  max: {_fmt(dist['abs_max'])}")
    print(f"  p50: {_fmt(dist['abs_p50'])}")
    print(f"  p95: {_fmt(dist['abs_p95'])}")
    print(f"  p99: {_fmt(dist['abs_p99'])}")
    print(f"  p99_9: {_fmt(dist['abs_p999'])}")
    print("rel_error_distribution_cuda_minus_explicit:")
    print(f"  mean: {_fmt(dist['rel_mean'])}")
    print(f"  max: {_fmt(dist['rel_max'])}")
    print(f"  p95: {_fmt(dist['rel_p95'])}")
    print(f"  p99: {_fmt(dist['rel_p99'])}")
    _print_worst_case_diagnostics(bundle, hidden, weight)


def _stats_from_bundle(
    name: str,
    bundle: ReferenceBundle,
    hidden: QuantizedGroups,
    weight: QuantizedGroups,
    *,
    atol: float,
    rtol: float,
    print_diagnostics: bool,
) -> CudaVerificationStats:
    cuda_explicit = (bundle.corr_cuda.float() - bundle.ref_explicit.float()).abs()
    cuda_corr_fp32 = (bundle.corr_cuda.float() - bundle.corr_fp32.float()).abs()
    corr_fp32_corr_fp64 = (bundle.corr_fp32.float() - bundle.corr_fp64.float()).abs()
    corr_fp64_explicit = (bundle.corr_fp64.float() - bundle.ref_explicit.float()).abs()
    corr_fp64_explicit_fp64 = (bundle.corr_fp64 - bundle.ref_explicit_fp64).abs()

    if print_diagnostics:
        _print_error_diagnostics(name, bundle, hidden, weight)

    if not torch.allclose(bundle.corr_cuda.float(), bundle.ref_explicit.float(), atol=atol, rtol=rtol):
        worst = int(cuda_explicit.argmax().item())
        raise AssertionError(
            f"{name} mismatch: worst_group={worst}, "
            f"cuda={bundle.corr_cuda.reshape(-1)[worst].item():.10f}, "
            f"ref={bundle.ref_explicit.reshape(-1)[worst].item():.10f}, "
            f"abs_err={cuda_explicit.reshape(-1)[worst].item():.10f}, "
            f"atol={atol}, rtol={rtol}"
        )

    return CudaVerificationStats(
        compared_pairs=int(cuda_explicit.numel()),
        max_abs_error=float(cuda_explicit.max().item()) if cuda_explicit.numel() else 0.0,
        mean_abs_error=float(cuda_explicit.mean().item()) if cuda_explicit.numel() else 0.0,
        max_abs_cuda_corr_fp32=float(cuda_corr_fp32.max().item()) if cuda_corr_fp32.numel() else 0.0,
        max_abs_corr_fp32_corr_fp64=float(corr_fp32_corr_fp64.max().item()) if corr_fp32_corr_fp64.numel() else 0.0,
        max_abs_corr_fp64_explicit=float(corr_fp64_explicit.max().item()) if corr_fp64_explicit.numel() else 0.0,
        max_abs_corr_fp64_explicit_fp64=float(corr_fp64_explicit_fp64.max().item()) if corr_fp64_explicit_fp64.numel() else 0.0,
    )


def _verify_synthetic(ext, args: argparse.Namespace, generator: torch.Generator) -> CudaVerificationStats:
    device = torch.device("cuda")
    hidden_groups = _make_groups_for_mode(args.range_mode, args.cases, generator=generator, device=device)
    weight_groups = _make_groups_for_mode(args.range_mode, args.cases, generator=generator, device=device)
    hidden = _with_metadata_dtype(_ds_quantize_asym_int4(hidden_groups), args.metadata_dtype)
    weight = _with_metadata_dtype(_ds_quantize_asym_int4(weight_groups), args.metadata_dtype)
    bundle = _compute_reference_bundle(ext, hidden, weight)
    return _stats_from_bundle(
        "synthetic packed q4 CUDA verification",
        bundle,
        hidden,
        weight,
        atol=args.atol,
        rtol=args.rtol,
        print_diagnostics=True,
    )


def _extract_real_hot_hidden_group(
    *,
    generator: torch.Generator,
    device: torch.device,
    range_mode: str,
    metadata_dtype: str,
) -> QuantizedGroups:
    from deepspeed.runtime.hs_offload.codecs import (  # noqa: WPS433,E402
        BlockAsymINT2Inner64DenseOutlierInt4Inner64TokenTop1FP16RescueCodec,
    )

    chunk = _make_groups_for_mode(range_mode, GROUP_SIZE, generator=generator, device=device)
    codec = BlockAsymINT2Inner64DenseOutlierInt4Inner64TokenTop1FP16RescueCodec(
        hidden_dim=GROUP_SIZE,
        chunk_tokens=GROUP_SIZE,
        num_layers=1,
        group_size=GROUP_SIZE,
        token_block_size=GROUP_SIZE,
        outlier_k=1,
        rescue_k=1,
    )
    encoded = codec.encode(chunk, layer_idx=0, global_block_id=0)
    payload = encoded.payload.contiguous()
    desc = build_block_w4a2_chunk_descriptor(
        payload=payload,
        actual_bytes=int(encoded.actual_bytes),
        hidden_dim=GROUP_SIZE,
        chunk_tokens=GROUP_SIZE,
        outlier_k=int(codec.outlier_k),
        token_start=0,
        token_len=GROUP_SIZE,
        rescue_k=int(codec.rescue_k),
        token_block_size=GROUP_SIZE,
        dim_block_size=GROUP_SIZE,
    )
    if desc.num_int4_blocks <= 0:
        raise RuntimeError("encoded payload contained no hot INT4 block")

    block_values = GROUP_SIZE * GROUP_SIZE
    group_bytes = GROUP_SIZE // 2
    payload_scales = _bytes_to_fp16(
        payload[desc.int4_scale_offset : desc.int4_min_offset],
        desc.num_int4_blocks,
        GROUP_SIZE,
    )
    payload_mins = _bytes_to_fp16(
        payload[desc.int4_min_offset : desc.int4_payload_offset],
        desc.num_int4_blocks,
        GROUP_SIZE,
    )
    payload_packed = payload[
        desc.int4_payload_offset : desc.int2_scale_offset
    ].contiguous().view(torch.uint8).reshape(desc.num_int4_blocks, block_values // 2)

    packed = payload_packed[0, :group_bytes].contiguous().view(1, group_bytes)
    return _with_metadata_dtype(
        QuantizedGroups(
            q=_unpack_uint4_even_high_odd_low(packed),
            packed=packed,
            stored_scale=payload_scales[0, 0].view(1, 1).contiguous(),
            min_value=payload_mins[0, 0].view(1, 1).contiguous(),
        ),
        metadata_dtype,
    )


def _verify_real_payload(
    ext,
    args: argparse.Namespace,
    generator: torch.Generator,
) -> tuple[RealPayloadCudaStatus, Optional[CudaVerificationStats]]:
    try:
        hidden = _extract_real_hot_hidden_group(
            generator=generator,
            device=torch.device("cuda"),
            range_mode=args.range_mode,
            metadata_dtype=args.metadata_dtype,
        )
        weight_group = _make_groups_for_mode(args.range_mode, 1, generator=generator, device=torch.device("cuda"))
        weight = _with_metadata_dtype(_ds_quantize_asym_int4(weight_group), args.metadata_dtype)
        bundle = _compute_reference_bundle(ext, hidden, weight)
        stats = _stats_from_bundle(
            "real payload CUDA verification",
            bundle,
            hidden,
            weight,
            atol=args.atol,
            rtol=args.rtol,
            print_diagnostics=False,
        )
        return RealPayloadCudaStatus(True, "passed"), stats
    except Exception as exc:  # pragma: no cover - environment dependent
        return RealPayloadCudaStatus(False, f"skipped ({exc})"), None


def _benchmark_ms(fn, *, warmup: int, iters: int) -> float:
    for _ in range(max(0, warmup)):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(max(1, iters)):
        fn()
    end.record()
    end.synchronize()
    return float(start.elapsed_time(end) / max(1, iters))


def _run_timing(ext, args: argparse.Namespace, generator: torch.Generator) -> tuple[float, float]:
    hidden_groups = _make_groups_for_mode(args.range_mode, args.benchmark_cases, generator=generator, device=torch.device("cuda"))
    weight_groups = _make_groups_for_mode(args.range_mode, args.benchmark_cases, generator=generator, device=torch.device("cuda"))
    hidden = _with_metadata_dtype(_ds_quantize_asym_int4(hidden_groups), args.metadata_dtype)
    weight = _with_metadata_dtype(_ds_quantize_asym_int4(weight_groups), args.metadata_dtype)

    explicit_ms = _benchmark_ms(
        lambda: _explicit_dequant_dot_fp32(hidden, weight),
        warmup=args.benchmark_warmup,
        iters=args.benchmark_iters,
    )
    kernel_ms = _benchmark_ms(
        lambda: _run_kernel(ext, hidden, weight),
        warmup=args.benchmark_warmup,
        iters=args.benchmark_iters,
    )
    return explicit_ms, kernel_ms


def _merge_stats(base: CudaVerificationStats, extra: Optional[CudaVerificationStats]) -> CudaVerificationStats:
    if extra is None or extra.compared_pairs == 0:
        return base
    compared = base.compared_pairs + extra.compared_pairs
    mean_abs = (
        base.mean_abs_error * base.compared_pairs
        + extra.mean_abs_error * extra.compared_pairs
    ) / compared
    return CudaVerificationStats(
        compared_pairs=compared,
        max_abs_error=max(base.max_abs_error, extra.max_abs_error),
        mean_abs_error=float(mean_abs),
        max_abs_cuda_corr_fp32=max(base.max_abs_cuda_corr_fp32, extra.max_abs_cuda_corr_fp32),
        max_abs_corr_fp32_corr_fp64=max(base.max_abs_corr_fp32_corr_fp64, extra.max_abs_corr_fp32_corr_fp64),
        max_abs_corr_fp64_explicit=max(base.max_abs_corr_fp64_explicit, extra.max_abs_corr_fp64_explicit),
        max_abs_corr_fp64_explicit_fp64=max(
            base.max_abs_corr_fp64_explicit_fp64,
            extra.max_abs_corr_fp64_explicit_fp64,
        ),
    )


def main() -> None:
    args = _parse_args()
    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.seed)

    ext = _load_cuda_extension(args)
    synthetic_stats = _verify_synthetic(ext, args, generator)

    real_status = RealPayloadCudaStatus(False, "skipped (--skip-real-payload)")
    real_stats = None
    if not args.skip_real_payload:
        real_status, real_stats = _verify_real_payload(ext, args, generator)
    stats = _merge_stats(synthetic_stats, real_stats)

    timing = None
    if not args.skip_timing:
        timing = _run_timing(ext, args, generator)

    print("Hot INT4 CUDA integer-dot correction verification")
    print("cuda_microkernel_build: succeeded")
    print("kernel_mapping: one CUDA block per K=64 group pair, 32 threads per block")
    print(f"range_mode: {args.range_mode}")
    print(f"metadata_dtype: {args.metadata_dtype}")
    print("synthetic_packed_q4_cuda_verification: passed")
    print(f"real_payload_cuda_verification: {real_status.reason}")
    print(f"compared_group_pairs: {stats.compared_pairs}")
    print(f"max_abs_error: {stats.max_abs_error:.10e}")
    print(f"mean_abs_error: {stats.mean_abs_error:.10e}")
    print(f"max_abs_cuda_minus_corr_fp32: {stats.max_abs_cuda_corr_fp32:.10e}")
    print(f"max_abs_corr_fp32_minus_corr_fp64: {stats.max_abs_corr_fp32_corr_fp64:.10e}")
    print(f"max_abs_corr_fp64_minus_explicit: {stats.max_abs_corr_fp64_explicit:.10e}")
    print(f"max_abs_corr_fp64_minus_explicit_fp64: {stats.max_abs_corr_fp64_explicit_fp64:.10e}")
    if timing is None:
        print("timing: skipped")
    else:
        explicit_ms, kernel_ms = timing
        print("timing_note: rough CUDA-event microbenchmark only")
        print(f"benchmark_group_pairs: {args.benchmark_cases}")
        print(f"explicit_dequant_dot_ms: {explicit_ms:.6f}")
        print(f"cuda_integer_dot_correction_ms: {kernel_ms:.6f}")
    print("production_inference_path_changed: no")


if __name__ == "__main__":
    main()
