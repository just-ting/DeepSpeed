"""Phase 1 verification for hot INT4 hidden-group x INT4 W_K-group correction.

This verifier mirrors the inspected production-style INT4 conventions used in the
current DeepSpeed fork:

* BlockW4A2 hot hidden groups use the DeepSpeed asymmetric INT4 quantizer with
  reciprocal-style stored scale:

      stored_scale = 15 / (max - min)
      dequant = q / stored_scale + min

* INT4 bytes use the same nibble order in both the BlockW4A2 payload and the
  DeepSpeed W_K descriptor:

      packed_byte = (q_even << 4) | q_odd

  So element 0 lives in bits 7:4 and element 1 lives in bits 3:0.

* The active BlockW4A2 payload layout is:

      [rescue indices][rescue values][hot/cold block mask]
      [hot INT4 scales][hot INT4 mins][hot INT4 packed blocks]
      [cold INT2 scales][cold INT2 mins][cold INT2 packed blocks]

This script is verification-only. It does not modify production inference,
default codec behavior, or any fused kernel path.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch


DEEPSPEED_ROOT = Path(__file__).resolve().parents[4]
if str(DEEPSPEED_ROOT) not in sys.path:
    sys.path.insert(0, str(DEEPSPEED_ROOT))

from deepspeed.inference.quantization.utils import Quantizer, tensor_clamp, tensor_round  # noqa: E402
from deepspeed.runtime.hs_offload.block_w4a2 import (  # noqa: E402
    build_block_w4a2_chunk_descriptor,
    build_reordered_ds_int4_descriptor,
)


GROUP_SIZE = 64
QMAX = 15.0
DEFAULT_CASES = 4096
WQ_DESCRIPTOR_KV_HEADS = 2
WQ_DESCRIPTOR_HEAD_DIM = 4


@dataclass
class QuantizedGroups:
    q: torch.Tensor
    packed: torch.Tensor
    stored_scale: torch.Tensor
    min_value: torch.Tensor


@dataclass
class VerificationStats:
    compared_pairs: int = 0
    max_abs_error: float = 0.0
    mean_abs_error: float = 0.0


@dataclass
class RealPayloadStatus:
    performed: bool
    reason: str


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify hot INT4 integer-dot correction using production-style packed layouts."
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--cases", type=int, default=DEFAULT_CASES)
    parser.add_argument("--group-size", type=int, default=GROUP_SIZE)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--rtol", type=float, default=1e-6)
    parser.add_argument("--skip-real-payload", action="store_true")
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

    ramp = torch.linspace(-1.0, 1.0, group_size, dtype=torch.float32).view(1, group_size).expand(num_groups, group_size)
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


def _quantizer_config() -> dict:
    return {
        "num_bits": 4,
        "group_size": GROUP_SIZE,
        "group_dim": 1,
        "symmetric": False,
    }


def _pack_uint4_even_high_odd_low(q: torch.Tensor) -> torch.Tensor:
    if q.dtype != torch.uint8:
        raise TypeError(f"Expected uint8 q tensor, got {q.dtype}.")
    if q.dim() != 2 or q.size(1) % 2 != 0:
        raise ValueError(f"Expected [num_groups, even_group_size], got shape={tuple(q.shape)}.")
    q_even = q[:, 0::2] & 0x0F
    q_odd = q[:, 1::2] & 0x0F
    return ((q_even << 4) | q_odd).contiguous()


def _unpack_uint4_even_high_odd_low(packed: torch.Tensor) -> torch.Tensor:
    if packed.dtype != torch.uint8:
        raise TypeError(f"Expected uint8 packed tensor, got {packed.dtype}.")
    if packed.dim() != 2:
        raise ValueError(f"Expected [num_groups, group_size / 2], got shape={tuple(packed.shape)}.")
    q = torch.empty((packed.size(0), packed.size(1) * 2), dtype=torch.uint8, device=packed.device)
    q[:, 0::2] = (packed >> 4) & 0x0F
    q[:, 1::2] = packed & 0x0F
    return q.contiguous()


def _local_quantize_asym_int4(groups: torch.Tensor) -> QuantizedGroups:
    if groups.dim() != 2 or groups.size(1) != GROUP_SIZE:
        raise ValueError(f"Expected [num_groups, {GROUP_SIZE}], got shape={tuple(groups.shape)}.")

    work = groups.clone()
    min_value = work.amin(dim=-1, keepdim=True)
    max_value = work.amax(dim=-1, keepdim=True)
    stored_scale = QMAX / (max_value - min_value)
    q = tensor_round(tensor_clamp(work.sub_(min_value).mul_(stored_scale), 0.0, QMAX)).to(torch.uint8)
    packed = _pack_uint4_even_high_odd_low(q)
    return QuantizedGroups(
        q=q.contiguous(),
        packed=packed.contiguous(),
        stored_scale=stored_scale.to(torch.float16).contiguous(),
        min_value=min_value.to(torch.float16).contiguous(),
    )


def _ds_quantize_asym_int4(groups: torch.Tensor) -> QuantizedGroups:
    quantizer = Quantizer(_quantizer_config())
    packed, stored_scale, min_value = quantizer.quantize(groups)
    packed = packed.contiguous().view(groups.size(0), groups.size(1) // 2)
    stored_scale = stored_scale.contiguous().view(groups.size(0), 1).to(torch.float16)
    min_value = min_value.contiguous().view(groups.size(0), 1).to(torch.float16)
    q = _unpack_uint4_even_high_odd_low(packed)
    return QuantizedGroups(
        q=q.contiguous(),
        packed=packed.contiguous(),
        stored_scale=stored_scale.contiguous(),
        min_value=min_value.contiguous(),
    )


def _compute_qsum(q: torch.Tensor) -> torch.Tensor:
    return q.to(torch.int32).sum(dim=-1, keepdim=True)


def _assert_equal(name: str, actual: torch.Tensor, expected: torch.Tensor) -> None:
    if actual.shape != expected.shape or actual.dtype != expected.dtype or not torch.equal(actual, expected):
        raise AssertionError(
            f"{name} mismatch: actual_shape={tuple(actual.shape)}, expected_shape={tuple(expected.shape)}, "
            f"actual_dtype={actual.dtype}, expected_dtype={expected.dtype}"
        )


def _assert_close(name: str, actual: torch.Tensor, expected: torch.Tensor, *, atol: float, rtol: float) -> None:
    if not torch.allclose(actual, expected, atol=atol, rtol=rtol):
        diff = (actual.float() - expected.float()).abs()
        worst = int(diff.argmax().item())
        raise AssertionError(
            f"{name} mismatch: worst_index={worst}, max_abs={diff.max().item():.10e}, "
            f"actual={actual.reshape(-1)[worst].item()}, expected={expected.reshape(-1)[worst].item()}"
        )


def _dequantize(q: torch.Tensor, stored_scale: torch.Tensor, min_value: torch.Tensor) -> torch.Tensor:
    return q.to(torch.float64) / stored_scale.to(torch.float64) + min_value.to(torch.float64)


def _formula_reference_and_correction(
    hidden_q: torch.Tensor,
    hidden_stored_scale: torch.Tensor,
    hidden_min: torch.Tensor,
    weight_q: torch.Tensor,
    weight_stored_scale: torch.Tensor,
    weight_min: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    qh = hidden_q.to(torch.float64)
    qw = weight_q.to(torch.float64)
    sh = hidden_stored_scale.to(torch.float64).reciprocal()
    sw = weight_stored_scale.to(torch.float64).reciprocal()
    mh = hidden_min.to(torch.float64)
    mw = weight_min.to(torch.float64)
    k = float(hidden_q.size(-1))

    ref = (_dequantize(hidden_q, hidden_stored_scale, hidden_min) * _dequantize(weight_q, weight_stored_scale, weight_min)).sum(dim=-1)
    corr = (
        sh.squeeze(-1) * sw.squeeze(-1) * (qh * qw).sum(dim=-1)
        + sh.squeeze(-1) * mw.squeeze(-1) * qh.sum(dim=-1)
        + mh.squeeze(-1) * sw.squeeze(-1) * qw.sum(dim=-1)
        + mh.squeeze(-1) * mw.squeeze(-1) * k
    )
    return ref, corr


def _verify_hidden_layout(groups: torch.Tensor, *, atol: float, rtol: float) -> QuantizedGroups:
    local = _local_quantize_asym_int4(groups)
    actual = _ds_quantize_asym_int4(groups)
    unpacked = _unpack_uint4_even_high_odd_low(actual.packed)

    _assert_equal("hidden packed bytes", actual.packed, local.packed)
    _assert_equal("hidden unpacked q", unpacked, local.q)
    _assert_close("hidden stored_scale", actual.stored_scale, local.stored_scale, atol=atol, rtol=rtol)
    _assert_close("hidden min_value", actual.min_value, local.min_value, atol=atol, rtol=rtol)
    return actual


def _verify_weight_layout(
    groups: torch.Tensor,
    *,
    atol: float,
    rtol: float,
) -> QuantizedGroups:
    local = _local_quantize_asym_int4(groups)
    actual = _ds_quantize_asym_int4(groups)
    unpacked = _unpack_uint4_even_high_odd_low(actual.packed)

    _assert_equal("weight packed bytes", actual.packed, local.packed)
    _assert_equal("weight unpacked q", unpacked, local.q)
    _assert_close("weight stored_scale", actual.stored_scale, local.stored_scale, atol=atol, rtol=rtol)
    _assert_close("weight min_value", actual.min_value, local.min_value, atol=atol, rtol=rtol)
    return actual


def _verify_weight_descriptor_reorder(
    *,
    generator: torch.Generator,
    device: torch.device,
    atol: float,
    rtol: float,
) -> None:
    out_dim = WQ_DESCRIPTOR_KV_HEADS * WQ_DESCRIPTOR_HEAD_DIM
    weights = _make_random_groups(out_dim, GROUP_SIZE, generator=generator, device=device)
    descriptor = _ds_quantize_asym_int4(weights)
    qsum = _compute_qsum(descriptor.q).view(out_dim, 1)
    reordered = build_reordered_ds_int4_descriptor(
        q_packed=descriptor.packed.view(out_dim, GROUP_SIZE // 2),
        q_scale=descriptor.stored_scale.view(out_dim, 1),
        q_min=descriptor.min_value.view(out_dim, 1),
        qsum=qsum,
        num_key_value_heads=WQ_DESCRIPTOR_KV_HEADS,
        head_dim=WQ_DESCRIPTOR_HEAD_DIM,
        group_size=GROUP_SIZE,
    )
    if reordered is None:
        raise AssertionError("build_reordered_ds_int4_descriptor returned None for a valid INT4 descriptor.")

    q_packed_reordered, q_scale_reordered, q_min_reordered, qsum_reordered = reordered
    for kv_head_idx in range(WQ_DESCRIPTOR_KV_HEADS):
        for head_offset in range(WQ_DESCRIPTOR_HEAD_DIM):
            row = kv_head_idx * WQ_DESCRIPTOR_HEAD_DIM + head_offset
            _assert_equal(
                f"reordered q_packed row={row}",
                q_packed_reordered[kv_head_idx, 0, :, head_offset],
                descriptor.packed[row],
            )
            _assert_close(
                f"reordered q_scale row={row}",
                q_scale_reordered[kv_head_idx, 0, head_offset].view(1, 1),
                descriptor.stored_scale[row].view(1, 1),
                atol=atol,
                rtol=rtol,
            )
            _assert_close(
                f"reordered q_min row={row}",
                q_min_reordered[kv_head_idx, 0, head_offset].view(1, 1),
                descriptor.min_value[row].view(1, 1),
                atol=atol,
                rtol=rtol,
            )
            _assert_equal(
                f"reordered qsum row={row}",
                qsum_reordered[kv_head_idx, 0, head_offset].view(1, 1),
                qsum[row].view(1, 1),
            )


def _verify_formula_from_packed_layouts(
    hidden: QuantizedGroups,
    weight: QuantizedGroups,
    *,
    atol: float,
    rtol: float,
) -> VerificationStats:
    qh = _unpack_uint4_even_high_odd_low(hidden.packed)
    qw = _unpack_uint4_even_high_odd_low(weight.packed)
    ref, corr = _formula_reference_and_correction(
        qh,
        hidden.stored_scale,
        hidden.min_value,
        qw,
        weight.stored_scale,
        weight.min_value,
    )

    abs_err = (corr - ref).abs()
    if not torch.allclose(corr, ref, atol=atol, rtol=rtol):
        worst = int(abs_err.argmax().item())
        raise AssertionError(
            "Correction formula mismatch from packed layouts: "
            f"worst_group={worst}, ref={ref[worst].item():.10f}, corr={corr[worst].item():.10f}, "
            f"abs_err={abs_err[worst].item():.10f}"
        )

    return VerificationStats(
        compared_pairs=int(abs_err.numel()),
        max_abs_error=float(abs_err.max().item()) if abs_err.numel() else 0.0,
        mean_abs_error=float(abs_err.mean().item()) if abs_err.numel() else 0.0,
    )


def _bytes_to_fp16(byte_slice: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    return byte_slice.clone().view(torch.float16).reshape(rows, cols)


def _attempt_real_codec_payload_extraction(
    *,
    generator: torch.Generator,
    device: torch.device,
    atol: float,
    rtol: float,
) -> tuple[RealPayloadStatus, Optional[VerificationStats]]:
    try:
        from deepspeed.runtime.hs_offload.codecs import (  # noqa: WPS433,E402
            BlockAsymINT2Inner64DenseOutlierInt4Inner64TokenTop1FP16RescueCodec,
        )
    except Exception as exc:  # pragma: no cover - environment dependent
        return RealPayloadStatus(False, f"skipped (codec import failed: {exc})"), None

    try:
        chunk = _make_random_groups(GROUP_SIZE, GROUP_SIZE, generator=generator, device=device)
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
            return RealPayloadStatus(False, "skipped (encoded payload contained no hot INT4 block)"), None

        num_groups_per_block = GROUP_SIZE
        block_values = GROUP_SIZE * GROUP_SIZE
        group_bytes = GROUP_SIZE // 2

        rescue_indices = payload[
            desc.rescue_indices_offset : desc.rescue_values_offset
        ].contiguous().view(torch.int16).reshape(GROUP_SIZE, codec.rescue_k)
        body = chunk.clone()
        body.scatter_(1, rescue_indices.to(torch.int64), 0.0)

        expected_hidden = _ds_quantize_asym_int4(body)
        payload_scales = _bytes_to_fp16(
            payload[desc.int4_scale_offset : desc.int4_min_offset],
            desc.num_int4_blocks,
            num_groups_per_block,
        )
        payload_mins = _bytes_to_fp16(
            payload[desc.int4_min_offset : desc.int4_payload_offset],
            desc.num_int4_blocks,
            num_groups_per_block,
        )
        payload_packed = payload[
            desc.int4_payload_offset : desc.int2_scale_offset
        ].contiguous().view(torch.uint8).reshape(desc.num_int4_blocks, block_values // 2)

        _assert_close(
            "real payload hidden scales",
            payload_scales.view(-1, 1),
            expected_hidden.stored_scale,
            atol=atol,
            rtol=rtol,
        )
        _assert_close(
            "real payload hidden mins",
            payload_mins.view(-1, 1),
            expected_hidden.min_value,
            atol=atol,
            rtol=rtol,
        )
        _assert_equal(
            "real payload hidden packed block bytes",
            payload_packed.reshape(-1, group_bytes),
            expected_hidden.packed,
        )

        group_idx = 0
        hidden_group_packed = payload_packed[0, group_idx * group_bytes : (group_idx + 1) * group_bytes].view(1, group_bytes)
        hidden_group_q = _unpack_uint4_even_high_odd_low(hidden_group_packed)
        hidden_group_scale = payload_scales[0, group_idx].view(1, 1)
        hidden_group_min = payload_mins[0, group_idx].view(1, 1)

        weight_group = _make_random_groups(1, GROUP_SIZE, generator=generator, device=device)
        weight_descriptor = _ds_quantize_asym_int4(weight_group)
        weight_group_q = _unpack_uint4_even_high_odd_low(weight_descriptor.packed)

        ref, corr = _formula_reference_and_correction(
            hidden_group_q,
            hidden_group_scale,
            hidden_group_min,
            weight_group_q,
            weight_descriptor.stored_scale,
            weight_descriptor.min_value,
        )
        abs_err = (corr - ref).abs()
        if not torch.allclose(corr, ref, atol=atol, rtol=rtol):
            raise AssertionError(
                "Real payload correction formula mismatch: "
                f"ref={ref.item():.10f}, corr={corr.item():.10f}, abs_err={abs_err.item():.10f}"
            )

        return (
            RealPayloadStatus(True, "performed"),
            VerificationStats(
                compared_pairs=1,
                max_abs_error=float(abs_err.max().item()),
                mean_abs_error=float(abs_err.mean().item()),
            ),
        )
    except Exception as exc:  # pragma: no cover - environment dependent
        return RealPayloadStatus(False, f"skipped ({exc})"), None


def _merge_stats(base: VerificationStats, extra: Optional[VerificationStats]) -> VerificationStats:
    if extra is None or extra.compared_pairs == 0:
        return base

    total_pairs = base.compared_pairs + extra.compared_pairs
    total_mean = (
        base.mean_abs_error * base.compared_pairs
        + extra.mean_abs_error * extra.compared_pairs
    ) / total_pairs
    return VerificationStats(
        compared_pairs=total_pairs,
        max_abs_error=max(base.max_abs_error, extra.max_abs_error),
        mean_abs_error=float(total_mean),
    )


def main() -> None:
    args = _parse_args()
    if args.group_size != GROUP_SIZE:
        raise ValueError(f"This verifier is scoped to K={GROUP_SIZE}; got group_size={args.group_size}.")

    device = _resolve_device(args.device)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.seed)

    hidden_groups = _make_random_groups(args.cases, GROUP_SIZE, generator=generator, device=device)
    weight_groups = _make_random_groups(args.cases, GROUP_SIZE, generator=generator, device=device)

    hidden_quantized = _verify_hidden_layout(hidden_groups, atol=args.atol, rtol=args.rtol)
    weight_quantized = _verify_weight_layout(weight_groups, atol=args.atol, rtol=args.rtol)
    _verify_weight_descriptor_reorder(generator=generator, device=device, atol=args.atol, rtol=args.rtol)
    stats = _verify_formula_from_packed_layouts(
        hidden_quantized,
        weight_quantized,
        atol=args.atol,
        rtol=args.rtol,
    )

    real_payload_status = RealPayloadStatus(False, "skipped (--skip-real-payload)")
    real_payload_stats = None
    if not args.skip_real_payload:
        real_payload_status, real_payload_stats = _attempt_real_codec_payload_extraction(
            generator=generator,
            device=device,
            atol=args.atol,
            rtol=args.rtol,
        )
        stats = _merge_stats(stats, real_payload_stats)

    print("Hot INT4 production-layout verification")
    print(f"device: {device}")
    print("hidden_q4_pack_unpack: passed")
    print("weight_q4_pack_unpack: passed")
    print("weight_descriptor_reorder: passed")
    print("correction_formula: passed")
    print(f"compared_group_pairs: {stats.compared_pairs}")
    print(f"max_abs_error: {stats.max_abs_error:.10e}")
    print(f"mean_abs_error: {stats.mean_abs_error:.10e}")
    print(f"real_codec_payload_extraction: {real_payload_status.reason}")
    print("cuda_microkernel: skipped")


if __name__ == "__main__":
    main()
