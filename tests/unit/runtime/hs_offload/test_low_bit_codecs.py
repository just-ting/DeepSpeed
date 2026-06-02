"""Tests for HS-offload-only INT2/INT1 codecs and kernels.

Usage:
    PYTHONPATH=third-party/DeepSpeed:third-party/transformers/src \
    python -m pytest third-party/DeepSpeed/tests/unit/runtime/hs_offload/test_low_bit_codecs.py -q
"""

from __future__ import annotations

import pytest
import torch


if not torch.cuda.is_available():
    pytest.skip("HS low-bit codec tests require CUDA.", allow_module_level=True)

pytest.importorskip("cupy")
try:
    from nvidia import nvcomp as _nvcomp  # noqa: F401
except ImportError:
    pytest.skip("HS low-bit codec tests require nvidia-nvcomp.", allow_module_level=True)

import deepspeed
from deepspeed.ops.op_builder import QuantizerBuilder
from deepspeed.runtime.hs_offload import codecs as hs_codecs
from deepspeed.runtime.hs_offload.config import HSOffloadConfig
from deepspeed.runtime.hs_offload.hidden_store import CPUHiddenStore
from deepspeed.runtime.hs_offload.staging import GPUStageManager


if not deepspeed.ops.__compatible_ops__[QuantizerBuilder.NAME]:
    pytest.skip("Quantizer op is not available on this system.", allow_module_level=True)


pytestmark = pytest.mark.inference_ops

LOW_BIT_SYMBOLS = (
    "dequantize_sym_int2_to_half_experimental",
    "dequantize_asym_int2_to_half_experimental",
    "dequantize_sign_int1_to_half_experimental",
)

LOW_BIT_CODEC_CASES = (
    ("SymINT2Codec", hs_codecs.SymINT2Codec, "sym_int2", None),
    ("AsymINT2Codec", hs_codecs.AsymINT2Codec, "asym_int2", None),
    ("SymINT2OutlierCodec", hs_codecs.SymINT2OutlierCodec, "sym_int2", 2),
    ("AsymINT2OutlierCodec", hs_codecs.AsymINT2OutlierCodec, "asym_int2", 2),
    ("SignCodec", hs_codecs.SignCodec, "sign", None),
    ("SignOutlierCodec", hs_codecs.SignOutlierCodec, "sign", 2),
)

LOW_BIT_CODEC_NAMES = (
    "sym_int2",
    "asym_int2",
    "sym_int2_outlier",
    "asym_int2_outlier",
    "sign",
    "sign_outlier",
)


def _make_chunk(chunk_tokens: int, hidden_dim: int) -> torch.Tensor:
    base = torch.linspace(-2.5, 2.75, steps=hidden_dim, device="cuda", dtype=torch.float32)
    rows = []
    for row_idx in range(chunk_tokens):
        row = base.roll(row_idx) * (1.0 + 0.125 * row_idx)
        row = row + (0.03125 * row_idx)
        if hidden_dim >= 8:
            row[row_idx % hidden_dim] = 0.0
        rows.append(row)
    return torch.stack(rows, dim=0).to(torch.float16).contiguous()


def _make_codec(codec_cls, hidden_dim: int, chunk_tokens: int, outlier_k: int | None):
    if outlier_k is None:
        return codec_cls(hidden_dim, chunk_tokens, 32)
    return codec_cls(hidden_dim, chunk_tokens, 32, outlier_k=outlier_k)


def _expected_payload_bytes(kind: str, chunk_tokens: int, hidden_dim: int, outlier_k: int | None) -> int:
    scale_bytes = chunk_tokens * 2
    min_bytes = chunk_tokens * 2 if kind == "asym_int2" else 0
    packed_bytes = chunk_tokens * (hidden_dim // (8 if kind == "sign" else 4))

    if outlier_k is None:
        return scale_bytes + min_bytes + packed_bytes

    index_bytes = chunk_tokens * outlier_k * 2
    value_bytes = chunk_tokens * outlier_k * 2
    return scale_bytes + min_bytes + index_bytes + value_bytes + packed_bytes


def _zero_outliers(chunk: torch.Tensor, outlier_k: int | None):
    if outlier_k is None:
        return chunk, None, None

    _, indices = torch.topk(chunk.abs(), outlier_k, dim=1)
    values = torch.gather(chunk, 1, indices).to(torch.float16)
    body = chunk.clone()
    body.scatter_(1, indices, 0.0)
    return body, indices, values


def _reference_dequantized(kind: str, chunk: torch.Tensor, outlier_k: int | None) -> torch.Tensor:
    body, indices, values = _zero_outliers(chunk, outlier_k)

    if kind == "sym_int2":
        scale = body.abs().amax(dim=1, keepdim=True).clamp(min=1e-5).to(torch.float16)
        quantized = torch.round(body / scale).clamp(-1, 1).to(torch.float16)
        dequantized = quantized * scale
    elif kind == "asym_int2":
        min_value = body.amin(dim=1, keepdim=True).to(torch.float16)
        max_value = body.amax(dim=1, keepdim=True).to(torch.float16)
        scale = ((max_value - min_value) / 3.0).clamp(min=1e-5).to(torch.float16)
        quantized = torch.round((body - min_value) / scale).clamp(0, 3).to(torch.float16)
        dequantized = quantized * scale + min_value
    elif kind == "sign":
        scale = body.abs().amax(dim=1, keepdim=True).clamp(min=1e-5).to(torch.float16)
        sign = torch.where(body >= 0, torch.ones_like(body), -torch.ones_like(body)).to(torch.float16)
        dequantized = sign * scale
    else:
        raise AssertionError(f"Unhandled codec kind: {kind}")

    if indices is not None:
        dequantized.scatter_(1, indices, values)

    return dequantized


def _assert_outliers_restored(decoded: torch.Tensor, chunk: torch.Tensor, outlier_k: int | None):
    if outlier_k is None:
        return

    _, indices = torch.topk(chunk.abs(), outlier_k, dim=1)
    restored = torch.gather(decoded, 1, indices)
    original = torch.gather(chunk, 1, indices)
    torch.testing.assert_close(restored, original, rtol=0, atol=0)


def _decode_group_mask(payload: torch.Tensor, chunk_tokens: int, num_groups: int) -> torch.Tensor:
    mask_bytes_len = chunk_tokens * num_groups
    return payload[:mask_bytes_len].contiguous().view(torch.uint8).reshape(chunk_tokens, num_groups).to(torch.bool)


def _expected_global_group_mask(chunk: torch.Tensor, group_size: int, outlier_k: int) -> torch.Tensor:
    chunk_tokens = chunk.size(0)
    num_groups = chunk.size(1) // group_size
    group_mse = hs_codecs._grouped_asym_int2_group_mse(chunk, group_size)
    _, expected_indices = torch.topk(group_mse.reshape(-1), outlier_k)
    expected_mask = torch.zeros(chunk_tokens * num_groups, dtype=torch.bool, device=chunk.device)
    expected_mask.scatter_(0, expected_indices, True)
    return expected_mask.view(chunk_tokens, num_groups)


def test_grouped_dense_outlier_fp16_global_topk_selects_chunk_global_topk_groups():
    chunk_tokens = 2
    group_size = 4
    num_groups = 4
    hidden_dim = group_size * num_groups
    outlier_k = 2
    chunk = torch.tensor(
        [
            [-3.0, -1.25, 0.25, 2.75, 0.0, 0.125, 0.25, 0.375, -0.75, -0.5, -0.25, 0.0, 1.0, 1.125, 1.25, 1.375],
            [-6.0, -2.5, 1.5, 5.25, -1.0, -0.25, 0.5, 1.25, 2.0, 2.125, 2.25, 2.375, -2.25, -1.5, 0.0, 2.75],
        ],
        device="cuda",
        dtype=torch.float16,
    )

    global_codec = hs_codecs.GroupedAsymINT2DenseOutlierFP16GlobalTopkCodec(
        hidden_dim,
        chunk_tokens,
        32,
        outlier_k=outlier_k,
        group_size=group_size,
    )
    per_token_codec = hs_codecs.GroupedAsymINT2DenseOutlierFP16Codec(
        hidden_dim,
        chunk_tokens,
        32,
        outlier_k=outlier_k,
        group_size=group_size,
    )

    global_encoded = global_codec.encode(chunk, layer_idx=0, global_block_id=0)
    decoded = global_codec.decode(global_encoded.payload, global_encoded.anchor, layer_idx=0, global_block_id=0)
    per_token_encoded = per_token_codec.encode(chunk, layer_idx=0, global_block_id=0)
    torch.cuda.synchronize()

    global_mask = _decode_group_mask(global_encoded.payload, chunk_tokens, num_groups)
    per_token_mask = _decode_group_mask(per_token_encoded.payload, chunk_tokens, num_groups)
    expected_mask = _expected_global_group_mask(chunk, group_size, outlier_k)

    assert torch.equal(global_mask, expected_mask)
    assert int(global_mask.sum().item()) == outlier_k
    expected_per_token_counts = torch.full((chunk_tokens,), outlier_k, device=chunk.device, dtype=torch.int64)
    assert torch.equal(per_token_mask.sum(dim=1), expected_per_token_counts)
    assert int(per_token_mask.sum().item()) == chunk_tokens * outlier_k

    grouped_chunk = chunk.view(chunk_tokens, num_groups, group_size)
    grouped_decoded = decoded.view(chunk_tokens, num_groups, group_size)
    torch.testing.assert_close(grouped_decoded[global_mask], grouped_chunk[global_mask], rtol=0, atol=0)

    num_int2_groups = chunk_tokens * num_groups - outlier_k
    expected_payload_bytes = (
        chunk_tokens * num_groups
        + outlier_k * group_size * 2
        + num_int2_groups * 2
        + num_int2_groups * 2
        + num_int2_groups * (group_size // 4)
    )
    assert global_encoded.actual_bytes == expected_payload_bytes
    assert global_encoded.payload.numel() == expected_payload_bytes


def test_grouped_dense_outlier_int4_global_topk_selects_chunk_global_topk_groups(monkeypatch):
    class FakeQuantizer:
        def __init__(self, config):
            self.group_size = config["group_size"]

        def quantize(self, groups: torch.Tensor):
            min_val = groups.amin(dim=-1, keepdim=True).to(torch.float16)
            max_val = groups.amax(dim=-1, keepdim=True).to(torch.float16)
            scale = ((max_val - min_val) / 15.0).clamp(min=1e-5).to(torch.float16)
            quantized = torch.round((groups - min_val) / scale).clamp(0, 15).to(torch.uint8)
            packed = ((quantized[:, 0::2] & 0x0F) << 4) | (quantized[:, 1::2] & 0x0F)
            return packed, scale, min_val

    class FakeDeQuantizer:
        def __init__(self, config, dtype=torch.float16):
            self.group_size = config["group_size"]
            self.dtype = dtype

        def dequantize(self, packed: torch.Tensor, scale: torch.Tensor, min_val: torch.Tensor) -> torch.Tensor:
            q0 = ((packed >> 4) & 0x0F).to(self.dtype)
            q1 = (packed & 0x0F).to(self.dtype)
            quantized = torch.empty((packed.size(0), self.group_size), dtype=self.dtype, device=packed.device)
            quantized[:, 0::2] = q0
            quantized[:, 1::2] = q1
            return quantized * scale.to(self.dtype) + min_val.to(self.dtype)

    monkeypatch.setattr(hs_codecs, "Quantizer", FakeQuantizer)
    monkeypatch.setattr(hs_codecs, "DeQuantizer", FakeDeQuantizer)

    chunk_tokens = 2
    group_size = 4
    num_groups = 4
    hidden_dim = group_size * num_groups
    outlier_k = 2
    chunk = torch.tensor(
        [
            [-3.0, -1.25, 0.25, 2.75, 0.0, 0.125, 0.25, 0.375, -0.75, -0.5, -0.25, 0.0, 1.0, 1.125, 1.25, 1.375],
            [-6.0, -2.5, 1.5, 5.25, -1.0, -0.25, 0.5, 1.25, 2.0, 2.125, 2.25, 2.375, -2.25, -1.5, 0.0, 2.75],
        ],
        device="cuda",
        dtype=torch.float16,
    )

    global_codec = hs_codecs.GroupedAsymINT2DenseOutlierInt4GlobalTopkCodec(
        hidden_dim,
        chunk_tokens,
        32,
        outlier_k=outlier_k,
        group_size=group_size,
    )
    per_token_codec = hs_codecs.GroupedAsymINT2DenseOutlierDSInt4Codec(
        hidden_dim,
        chunk_tokens,
        32,
        outlier_k=outlier_k,
        group_size=group_size,
    )

    global_encoded = global_codec.encode(chunk, layer_idx=0, global_block_id=0)
    decoded = global_codec.decode(global_encoded.payload, global_encoded.anchor, layer_idx=0, global_block_id=0)
    per_token_encoded = per_token_codec.encode(chunk, layer_idx=0, global_block_id=0)
    torch.cuda.synchronize()

    global_mask = _decode_group_mask(global_encoded.payload, chunk_tokens, num_groups)
    per_token_mask = _decode_group_mask(per_token_encoded.payload, chunk_tokens, num_groups)
    expected_mask = _expected_global_group_mask(chunk, group_size, outlier_k)

    assert torch.equal(global_mask, expected_mask)
    assert int(global_mask.sum().item()) == outlier_k
    expected_per_token_counts = torch.full((chunk_tokens,), outlier_k, device=chunk.device, dtype=torch.int64)
    assert torch.equal(per_token_mask.sum(dim=1), expected_per_token_counts)
    assert int(per_token_mask.sum().item()) == chunk_tokens * outlier_k

    assert decoded.shape == chunk.shape
    assert decoded.dtype == torch.float16
    assert torch.all(torch.isfinite(decoded))

    grouped_chunk = chunk.view(chunk_tokens, num_groups, group_size)
    grouped_decoded = decoded.view(chunk_tokens, num_groups, group_size)
    fake_quantizer = FakeQuantizer({"group_size": group_size})
    fake_dequantizer = FakeDeQuantizer({"group_size": group_size})
    expected_packed, expected_scale, expected_min = fake_quantizer.quantize(grouped_chunk[global_mask])
    expected_int4_groups = fake_dequantizer.dequantize(expected_packed, expected_scale, expected_min)
    torch.testing.assert_close(grouped_decoded[global_mask], expected_int4_groups, rtol=0, atol=0)

    num_int2_groups = chunk_tokens * num_groups - outlier_k
    expected_payload_bytes = (
        chunk_tokens * num_groups
        + outlier_k * 2
        + outlier_k * 2
        + outlier_k * (group_size // 2)
        + num_int2_groups * 2
        + num_int2_groups * 2
        + num_int2_groups * (group_size // 4)
    )
    assert global_encoded.actual_bytes == expected_payload_bytes
    assert global_encoded.payload.numel() == expected_payload_bytes


def _make_block_dense_outlier_chunk() -> torch.Tensor:
    return torch.tensor(
        [
            [-4.0, -1.5, 0.75, 3.25, 0.0, 0.125, 0.25, 0.375, -0.75, -0.5, -0.25, 0.0, 1.0, 1.125, 1.25, 1.375],
            [-6.0, -2.0, 1.5, 5.5, -0.125, 0.0, 0.125, 0.25, 1.5, 1.625, 1.75, 1.875, -1.25, -0.5, 0.25, 1.0],
            [0.0, 0.125, 0.25, 0.375, -5.0, -2.0, 1.0, 4.5, 1.0, 1.125, 1.25, 1.375, -0.5, -0.25, 0.0, 0.25],
            [0.25, 0.375, 0.5, 0.625, -6.5, -2.5, 1.5, 5.75, 1.5, 1.625, 1.75, 1.875, -0.25, 0.0, 0.25, 0.5],
        ],
        device="cuda",
        dtype=torch.float16,
    )


def _expected_block_mask(chunk: torch.Tensor, group_size: int, token_block_size: int, outlier_k: int) -> torch.Tensor:
    num_token_blocks = chunk.size(0) // token_block_size
    num_dim_blocks = chunk.size(1) // group_size
    block_mse = hs_codecs._block_asym_int2_block_mse(chunk, group_size, token_block_size)
    _, expected_indices = torch.topk(block_mse, outlier_k, dim=1)
    expected_mask = torch.zeros((num_token_blocks, num_dim_blocks), dtype=torch.bool, device=chunk.device)
    expected_mask.scatter_(1, expected_indices, True)
    return expected_mask


def _make_wkv_block_chunk(chunk_tokens: int = 16, hidden_dim: int = 32) -> torch.Tensor:
    base = torch.linspace(-2.75, 3.25, steps=hidden_dim, device="cuda", dtype=torch.float32)
    rows = []
    for row_idx in range(chunk_tokens):
        row = base.roll(row_idx % hidden_dim) * (1.0 + 0.125 * (row_idx % 4))
        row[(row_idx * 3) % hidden_dim] *= 2.5
        row[(row_idx * 5 + 1) % hidden_dim] *= -1.75
        row[(row_idx * 7 + 2) % hidden_dim] += 1.0
        rows.append(row)
    return torch.stack(rows, dim=0).to(torch.float16).contiguous()


def _make_token_top1_rescue_chunk() -> torch.Tensor:
    chunk = torch.tensor(
        [
            [0.25, -7.5, 0.5, 1.0, -0.25, 0.75, 0.125, 0.0, 0.25, 0.5, -0.75, 0.875, -0.5, 0.125, 0.0, 0.375],
            [0.0, 0.25, -0.5, 0.75, -1.0, 1.25, -1.5, 8.5, 0.375, -0.25, 0.125, 0.5, -0.625, 0.875, -0.75, 0.25],
            [-0.125, 0.0, 0.25, -0.5, 0.75, -1.0, 6.25, 0.5, -0.25, 0.125, 0.875, -0.75, 0.625, -0.375, 0.25, 0.0],
            [0.5, -0.25, 0.125, 0.75, -0.625, 0.25, 0.0, -0.125, 0.375, -0.5, 0.875, -9.25, 0.625, -0.75, 0.5, -0.25],
        ],
        device="cuda",
        dtype=torch.float16,
    )
    return chunk.contiguous()


def _decode_block_mask(payload: torch.Tensor, num_token_blocks: int, num_dim_blocks: int) -> torch.Tensor:
    total_blocks = num_token_blocks * num_dim_blocks
    return payload[:total_blocks].reshape(num_token_blocks, num_dim_blocks).to(torch.bool)


def _clear_wkv_sensitivity_cache() -> None:
    hs_codecs._WKV_BLOCK_SENSITIVITY_CACHE.clear()


def test_block_dense_outlier_fp16_selects_topk_mse_blocks():
    chunk_tokens = 4
    hidden_dim = 16
    group_size = 4
    token_block_size = 2
    num_token_blocks = chunk_tokens // token_block_size
    num_dim_blocks = hidden_dim // group_size
    outlier_k = 1
    chunk = _make_block_dense_outlier_chunk()

    codec = hs_codecs.BlockAsymINT2DenseOutlierFP16Codec(
        hidden_dim,
        chunk_tokens,
        32,
        group_size=group_size,
        token_block_size=token_block_size,
        outlier_k=outlier_k,
    )
    encoded = codec.encode(chunk, layer_idx=0, global_block_id=0)
    decoded = codec.decode(encoded.payload, encoded.anchor, layer_idx=0, global_block_id=0)
    torch.cuda.synchronize()

    block_mask = encoded.payload[: num_token_blocks * num_dim_blocks].reshape(num_token_blocks, num_dim_blocks).to(torch.bool)
    expected_mask = _expected_block_mask(chunk, group_size, token_block_size, outlier_k)

    assert torch.equal(block_mask, expected_mask)
    assert torch.equal(block_mask.sum(dim=1), torch.full((num_token_blocks,), outlier_k, device=chunk.device, dtype=torch.int64))

    blocks = chunk.view(num_token_blocks, token_block_size, num_dim_blocks, group_size).permute(0, 2, 1, 3).contiguous()
    decoded_blocks = decoded.view(num_token_blocks, token_block_size, num_dim_blocks, group_size).permute(0, 2, 1, 3).contiguous()
    torch.testing.assert_close(decoded_blocks[block_mask], blocks[block_mask], rtol=0, atol=0)

    num_fp16_blocks = num_token_blocks * outlier_k
    num_int2_blocks = num_token_blocks * num_dim_blocks - num_fp16_blocks
    block_values = token_block_size * group_size
    expected_payload_bytes = (
        num_token_blocks * num_dim_blocks
        + num_fp16_blocks * block_values * 2
        + num_int2_blocks * 2
        + num_int2_blocks * 2
        + num_int2_blocks * (block_values // 4)
    )
    assert encoded.actual_bytes == expected_payload_bytes
    assert encoded.payload.numel() == expected_payload_bytes


class _FakeInt4Quantizer:
    def __init__(self, config):
        self.group_size = config["group_size"]

    def quantize(self, groups: torch.Tensor):
        assert groups.size(1) % self.group_size == 0
        num_inner_groups = groups.size(1) // self.group_size
        grouped = groups.reshape(groups.size(0), num_inner_groups, self.group_size)
        min_val = grouped.amin(dim=-1).to(torch.float16)
        max_val = grouped.amax(dim=-1).to(torch.float16)
        scale = ((max_val - min_val) / 15.0).clamp(min=1e-5).to(torch.float16)
        quantized = torch.round((grouped - min_val.unsqueeze(-1)) / scale.unsqueeze(-1)).clamp(0, 15).to(torch.uint8)
        quantized = quantized.reshape(groups.size(0), -1)
        packed = ((quantized[:, 0::2] & 0x0F) << 4) | (quantized[:, 1::2] & 0x0F)
        return packed, scale, min_val


class _FakeInt4DeQuantizer:
    def __init__(self, config, dtype=torch.float16):
        self.group_size = config["group_size"]
        self.dtype = dtype

    def dequantize(self, packed: torch.Tensor, scale: torch.Tensor, min_val: torch.Tensor) -> torch.Tensor:
        total_values = packed.size(1) * 2
        num_inner_groups = total_values // self.group_size
        q0 = ((packed >> 4) & 0x0F).to(self.dtype)
        q1 = (packed & 0x0F).to(self.dtype)
        quantized = torch.empty((packed.size(0), total_values), dtype=self.dtype, device=packed.device)
        quantized[:, 0::2] = q0
        quantized[:, 1::2] = q1
        grouped = quantized.reshape(packed.size(0), num_inner_groups, self.group_size)
        scale = scale.to(self.dtype).reshape(packed.size(0), num_inner_groups, 1)
        min_val = min_val.to(self.dtype).reshape(packed.size(0), num_inner_groups, 1)
        return (grouped * scale + min_val).reshape(packed.size(0), total_values)



def _expected_block_dense_outlier_payload_bytes(
    total_blocks: int,
    num_int4_blocks: int,
    block_values: int,
    num_int4_inner_groups_per_block: int,
    num_int2_inner_groups_per_block: int,
) -> int:
    num_int2_blocks = total_blocks - num_int4_blocks
    return (
        total_blocks
        + num_int4_blocks * num_int4_inner_groups_per_block * 2
        + num_int4_blocks * num_int4_inner_groups_per_block * 2
        + num_int4_blocks * (block_values // 2)
        + num_int2_blocks * num_int2_inner_groups_per_block * 2
        + num_int2_blocks * num_int2_inner_groups_per_block * 2
        + num_int2_blocks * (block_values // 4)
    )



def _reference_asym_int2_inner_group_dequantized_blocks(
    flat_blocks: torch.Tensor,
    inner_group_size: int,
) -> torch.Tensor:
    num_inner_groups = flat_blocks.size(1) // inner_group_size
    grouped_blocks = flat_blocks.reshape(flat_blocks.size(0), num_inner_groups, inner_group_size)
    min_val = grouped_blocks.amin(dim=-1).to(torch.float16)
    max_val = grouped_blocks.amax(dim=-1).to(torch.float16)
    scale = ((max_val - min_val) / 3.0).clamp(min=1e-5).to(torch.float16)
    quantized = torch.round(
        (grouped_blocks - min_val.unsqueeze(-1)) / scale.unsqueeze(-1)
    ).clamp(0, 3).to(torch.float16)
    return (quantized * scale.unsqueeze(-1) + min_val.unsqueeze(-1)).reshape(flat_blocks.size(0), flat_blocks.size(1))



def test_block_dense_outlier_int4_selects_topk_mse_blocks(monkeypatch):
    monkeypatch.setattr(hs_codecs, "Quantizer", _FakeInt4Quantizer)
    monkeypatch.setattr(hs_codecs, "DeQuantizer", _FakeInt4DeQuantizer)

    chunk_tokens = 4
    hidden_dim = 16
    group_size = 4
    token_block_size = 2
    num_token_blocks = chunk_tokens // token_block_size
    num_dim_blocks = hidden_dim // group_size
    total_blocks = num_token_blocks * num_dim_blocks
    outlier_k = 1
    block_values = token_block_size * group_size
    chunk = _make_block_dense_outlier_chunk()

    codec = hs_codecs.BlockAsymINT2DenseOutlierInt4Codec(
        hidden_dim,
        chunk_tokens,
        32,
        group_size=group_size,
        token_block_size=token_block_size,
        outlier_k=outlier_k,
    )
    encoded = codec.encode(chunk, layer_idx=0, global_block_id=0)
    decoded = codec.decode(encoded.payload, encoded.anchor, layer_idx=0, global_block_id=0)
    torch.cuda.synchronize()

    block_mask = encoded.payload[:total_blocks].reshape(num_token_blocks, num_dim_blocks).to(torch.bool)
    expected_mask = _expected_block_mask(chunk, group_size, token_block_size, outlier_k)

    assert torch.equal(block_mask, expected_mask)
    assert torch.equal(block_mask.sum(dim=1), torch.full((num_token_blocks,), outlier_k, device=chunk.device, dtype=torch.int64))
    assert codec.int4_inner_group_size == block_values
    assert codec.int2_inner_group_size == block_values
    assert codec.num_int4_inner_groups_per_block == 1
    assert codec.num_int2_inner_groups_per_block == 1
    assert decoded.shape == chunk.shape
    assert decoded.dtype == torch.float16
    assert torch.all(torch.isfinite(decoded))

    blocks = chunk.view(num_token_blocks, token_block_size, num_dim_blocks, group_size).permute(0, 2, 1, 3).contiguous()
    decoded_blocks = decoded.view(num_token_blocks, token_block_size, num_dim_blocks, group_size).permute(0, 2, 1, 3).contiguous()
    fake_quantizer = _FakeInt4Quantizer({"group_size": block_values})
    fake_dequantizer = _FakeInt4DeQuantizer({"group_size": block_values})
    expected_packed, expected_scale, expected_min = fake_quantizer.quantize(blocks[block_mask].reshape(-1, block_values))
    expected_int4_blocks = fake_dequantizer.dequantize(expected_packed, expected_scale, expected_min).reshape(-1, token_block_size, group_size)
    torch.testing.assert_close(decoded_blocks[block_mask], expected_int4_blocks, rtol=0, atol=0)

    num_int4_blocks = num_token_blocks * outlier_k
    expected_payload_bytes = _expected_block_dense_outlier_payload_bytes(
        total_blocks=total_blocks,
        num_int4_blocks=num_int4_blocks,
        block_values=block_values,
        num_int4_inner_groups_per_block=codec.num_int4_inner_groups_per_block,
        num_int2_inner_groups_per_block=codec.num_int2_inner_groups_per_block,
    )
    assert encoded.actual_bytes == expected_payload_bytes
    assert encoded.payload.numel() == expected_payload_bytes



def test_block_dense_outlier_int4_inner_groups_selects_topk_mse_blocks(monkeypatch):
    monkeypatch.setattr(hs_codecs, "Quantizer", _FakeInt4Quantizer)
    monkeypatch.setattr(hs_codecs, "DeQuantizer", _FakeInt4DeQuantizer)

    chunk_tokens = 4
    hidden_dim = 16
    group_size = 4
    token_block_size = 2
    int4_inner_group_size = 4
    num_token_blocks = chunk_tokens // token_block_size
    num_dim_blocks = hidden_dim // group_size
    total_blocks = num_token_blocks * num_dim_blocks
    outlier_k = 1
    block_values = token_block_size * group_size
    chunk = _make_block_dense_outlier_chunk()

    codec = hs_codecs.BlockAsymINT2DenseOutlierInt4Codec(
        hidden_dim,
        chunk_tokens,
        32,
        group_size=group_size,
        token_block_size=token_block_size,
        outlier_k=outlier_k,
        int4_inner_group_size=int4_inner_group_size,
    )
    encoded = codec.encode(chunk, layer_idx=0, global_block_id=0)
    decoded = codec.decode(encoded.payload, encoded.anchor, layer_idx=0, global_block_id=0)
    torch.cuda.synchronize()

    block_mask = encoded.payload[:total_blocks].reshape(num_token_blocks, num_dim_blocks).to(torch.bool)
    expected_mask = _expected_block_mask(chunk, group_size, token_block_size, outlier_k)

    assert torch.equal(block_mask, expected_mask)
    assert codec.int4_inner_group_size == int4_inner_group_size
    assert codec.int2_inner_group_size == block_values
    assert codec.num_int4_inner_groups_per_block == block_values // int4_inner_group_size
    assert codec.num_int2_inner_groups_per_block == 1
    assert decoded.shape == chunk.shape
    assert decoded.dtype == torch.float16
    assert torch.all(torch.isfinite(decoded))

    blocks = chunk.view(num_token_blocks, token_block_size, num_dim_blocks, group_size).permute(0, 2, 1, 3).contiguous()
    decoded_blocks = decoded.view(num_token_blocks, token_block_size, num_dim_blocks, group_size).permute(0, 2, 1, 3).contiguous()
    fake_quantizer = _FakeInt4Quantizer({"group_size": int4_inner_group_size})
    fake_dequantizer = _FakeInt4DeQuantizer({"group_size": int4_inner_group_size})
    expected_packed, expected_scale, expected_min = fake_quantizer.quantize(blocks[block_mask].reshape(-1, block_values))
    expected_int4_blocks = fake_dequantizer.dequantize(expected_packed, expected_scale, expected_min).reshape(-1, token_block_size, group_size)
    torch.testing.assert_close(decoded_blocks[block_mask], expected_int4_blocks, rtol=0, atol=0)

    num_int4_blocks = num_token_blocks * outlier_k
    expected_payload_bytes = _expected_block_dense_outlier_payload_bytes(
        total_blocks=total_blocks,
        num_int4_blocks=num_int4_blocks,
        block_values=block_values,
        num_int4_inner_groups_per_block=codec.num_int4_inner_groups_per_block,
        num_int2_inner_groups_per_block=codec.num_int2_inner_groups_per_block,
    )
    assert encoded.actual_bytes == expected_payload_bytes
    assert encoded.payload.numel() == expected_payload_bytes



def test_block_dense_outlier_int2_inner_groups_decode_matches_reference(monkeypatch):
    monkeypatch.setattr(hs_codecs, "Quantizer", _FakeInt4Quantizer)
    monkeypatch.setattr(hs_codecs, "DeQuantizer", _FakeInt4DeQuantizer)

    chunk_tokens = 4
    hidden_dim = 16
    group_size = 4
    token_block_size = 2
    int2_inner_group_size = 4
    num_token_blocks = chunk_tokens // token_block_size
    num_dim_blocks = hidden_dim // group_size
    total_blocks = num_token_blocks * num_dim_blocks
    block_values = token_block_size * group_size
    chunk = _make_block_dense_outlier_chunk()

    codec = hs_codecs.BlockAsymINT2DenseOutlierInt4Codec(
        hidden_dim,
        chunk_tokens,
        32,
        group_size=group_size,
        token_block_size=token_block_size,
        outlier_k=0,
        int2_inner_group_size=int2_inner_group_size,
    )
    encoded = codec.encode(chunk, layer_idx=0, global_block_id=0)
    decoded = codec.decode(encoded.payload, encoded.anchor, layer_idx=0, global_block_id=0)
    torch.cuda.synchronize()

    block_mask = encoded.payload[:total_blocks].reshape(num_token_blocks, num_dim_blocks).to(torch.bool)
    assert not block_mask.any()
    assert codec.int4_inner_group_size == block_values
    assert codec.int2_inner_group_size == int2_inner_group_size
    assert codec.num_int4_inner_groups_per_block == 1
    assert codec.num_int2_inner_groups_per_block == block_values // int2_inner_group_size
    assert decoded.shape == chunk.shape
    assert decoded.dtype == torch.float16
    assert torch.all(torch.isfinite(decoded))

    blocks = chunk.view(num_token_blocks, token_block_size, num_dim_blocks, group_size).permute(0, 2, 1, 3).contiguous()
    decoded_blocks = decoded.view(num_token_blocks, token_block_size, num_dim_blocks, group_size).permute(0, 2, 1, 3).contiguous()
    expected_int2_blocks = _reference_asym_int2_inner_group_dequantized_blocks(
        blocks.reshape(-1, block_values),
        inner_group_size=int2_inner_group_size,
    ).reshape(-1, token_block_size, group_size)
    torch.testing.assert_close(decoded_blocks.reshape(-1, token_block_size, group_size), expected_int2_blocks, rtol=0, atol=0)

    expected_payload_bytes = _expected_block_dense_outlier_payload_bytes(
        total_blocks=total_blocks,
        num_int4_blocks=0,
        block_values=block_values,
        num_int4_inner_groups_per_block=codec.num_int4_inner_groups_per_block,
        num_int2_inner_groups_per_block=codec.num_int2_inner_groups_per_block,
    )
    assert encoded.actual_bytes == expected_payload_bytes
    assert encoded.payload.numel() == expected_payload_bytes


@pytest.mark.parametrize("outlier_k", (0, 1, 8, 50, 64))
def test_block_dense_outlier_int4_inner64_smoke(outlier_k):
    hidden_dim = 4096
    chunk_tokens = 64
    group_size = 64
    token_block_size = 64

    assert hs_codecs.CODEC_REGISTRY["block_asym_int2_dense_outlier_int4_inner64"] is hs_codecs.BlockAsymINT2DenseOutlierInt4Inner64Codec

    codec = hs_codecs.BlockAsymINT2DenseOutlierInt4Inner64Codec(
        hidden_dim,
        chunk_tokens,
        32,
        group_size=group_size,
        token_block_size=token_block_size,
        outlier_k=outlier_k,
    )
    x = torch.randn(chunk_tokens, hidden_dim, device="cuda", dtype=torch.float16)
    encoded = codec.encode(x, layer_idx=0, global_block_id=0)
    decoded = codec.decode(encoded.payload, encoded.anchor, layer_idx=0, global_block_id=0)
    torch.cuda.synchronize()

    total_blocks = codec.num_token_blocks * codec.num_dim_blocks
    block_mask = encoded.payload[:total_blocks].reshape(codec.num_token_blocks, codec.num_dim_blocks).to(torch.bool)
    num_int4_blocks = int(block_mask.sum().item())
    expected_bytes = _expected_block_dense_outlier_payload_bytes(
        total_blocks=total_blocks,
        num_int4_blocks=num_int4_blocks,
        block_values=codec.block_values,
        num_int4_inner_groups_per_block=codec.num_int4_inner_groups_per_block,
        num_int2_inner_groups_per_block=codec.num_int2_inner_groups_per_block,
    )

    assert codec.int4_inner_group_size == 64
    assert codec.int2_inner_group_size == codec.block_values
    assert decoded.shape == x.shape
    assert decoded.dtype == torch.float16
    assert torch.all(torch.isfinite(decoded))
    assert encoded.actual_bytes == encoded.payload.numel()
    assert encoded.actual_bytes == expected_bytes


@pytest.mark.parametrize("outlier_k", (0, 1, 8, 50, 60, 64))
def test_block_dense_outlier_int2_inner64_int4_inner64_smoke(outlier_k):
    hidden_dim = 4096
    chunk_tokens = 64
    group_size = 64
    token_block_size = 64

    assert (
        hs_codecs.CODEC_REGISTRY["block_asym_int2_inner64_dense_outlier_int4_inner64"]
        is hs_codecs.BlockAsymINT2Inner64DenseOutlierInt4Inner64Codec
    )

    codec = hs_codecs.BlockAsymINT2Inner64DenseOutlierInt4Inner64Codec(
        hidden_dim,
        chunk_tokens,
        32,
        group_size=group_size,
        token_block_size=token_block_size,
        outlier_k=outlier_k,
    )
    x = torch.randn(chunk_tokens, hidden_dim, device="cuda", dtype=torch.float16)
    encoded = codec.encode(x, layer_idx=0, global_block_id=0)
    decoded = codec.decode(encoded.payload, encoded.anchor, layer_idx=0, global_block_id=0)
    torch.cuda.synchronize()

    total_blocks = codec.num_token_blocks * codec.num_dim_blocks
    block_mask = encoded.payload[:total_blocks].reshape(codec.num_token_blocks, codec.num_dim_blocks).to(torch.bool)
    num_int4_blocks = int(block_mask.sum().item())
    expected_bytes = _expected_block_dense_outlier_payload_bytes(
        total_blocks=total_blocks,
        num_int4_blocks=num_int4_blocks,
        block_values=codec.block_values,
        num_int4_inner_groups_per_block=codec.num_int4_inner_groups_per_block,
        num_int2_inner_groups_per_block=codec.num_int2_inner_groups_per_block,
    )

    assert codec.int4_inner_group_size == 64
    assert codec.int2_inner_group_size == 64
    assert decoded.shape == x.shape
    assert decoded.dtype == torch.float16
    assert torch.all(torch.isfinite(decoded))
    assert encoded.actual_bytes == encoded.payload.numel()
    assert encoded.actual_bytes == expected_bytes



def test_block_dense_outlier_gain_inner_selects_expected_blocks():
    chunk_tokens = 4
    hidden_dim = 16
    group_size = 4
    token_block_size = 2
    outlier_k = 1
    num_token_blocks = chunk_tokens // token_block_size
    num_dim_blocks = hidden_dim // group_size
    total_blocks = num_token_blocks * num_dim_blocks
    chunk = _make_block_dense_outlier_chunk()

    codec = hs_codecs.BlockAsymINT2DenseOutlierInt4Codec(
        hidden_dim,
        chunk_tokens,
        32,
        group_size=group_size,
        token_block_size=token_block_size,
        outlier_k=outlier_k,
        int4_inner_group_size=group_size,
        int2_inner_group_size=group_size,
        block_outlier_score="int4_gain_inner_mse",
    )
    encoded = codec.encode(chunk, layer_idx=0, global_block_id=0)
    block_mask = encoded.payload[:total_blocks].reshape(num_token_blocks, num_dim_blocks).to(torch.bool)
    expected_mask = hs_codecs._select_dense_outlier_blocks_gain_inner(
        chunk,
        group_size=group_size,
        token_block_size=token_block_size,
        outlier_block_k=outlier_k,
        int2_inner_group_size=group_size,
        int4_inner_group_size=group_size,
    )

    assert codec.block_outlier_score == "int4_gain_inner_mse"
    assert torch.equal(block_mask, expected_mask)



def test_block_dense_outlier_gain_inner_edge_masks():
    chunk_tokens = 4
    hidden_dim = 16
    group_size = 4
    token_block_size = 2
    num_token_blocks = chunk_tokens // token_block_size
    num_dim_blocks = hidden_dim // group_size
    total_blocks = num_token_blocks * num_dim_blocks
    chunk = _make_block_dense_outlier_chunk()

    zero_codec = hs_codecs.BlockAsymINT2DenseOutlierInt4Codec(
        hidden_dim,
        chunk_tokens,
        32,
        group_size=group_size,
        token_block_size=token_block_size,
        outlier_k=0,
        int4_inner_group_size=group_size,
        int2_inner_group_size=group_size,
        block_outlier_score="int4_gain_inner_mse",
    )
    zero_encoded = zero_codec.encode(chunk, layer_idx=0, global_block_id=0)
    zero_mask = zero_encoded.payload[:total_blocks].reshape(num_token_blocks, num_dim_blocks).to(torch.bool)
    assert not zero_mask.any()

    all_codec = hs_codecs.BlockAsymINT2DenseOutlierInt4Codec(
        hidden_dim,
        chunk_tokens,
        32,
        group_size=group_size,
        token_block_size=token_block_size,
        outlier_k=num_dim_blocks,
        int4_inner_group_size=group_size,
        int2_inner_group_size=group_size,
        block_outlier_score="int4_gain_inner_mse",
    )
    all_encoded = all_codec.encode(chunk, layer_idx=0, global_block_id=0)
    all_mask = all_encoded.payload[:total_blocks].reshape(num_token_blocks, num_dim_blocks).to(torch.bool)
    assert torch.equal(all_mask, torch.ones_like(all_mask))


@pytest.mark.parametrize("outlier_k", (0, 1, 20, 30, 40, 60, 64))
def test_block_dense_outlier_int2_inner64_int4_inner64_gain_smoke(outlier_k):
    hidden_dim = 4096
    chunk_tokens = 64
    group_size = 64
    token_block_size = 64

    assert (
        hs_codecs.CODEC_REGISTRY["block_asym_int2_inner64_dense_outlier_int4_inner64_gain"]
        is hs_codecs.BlockAsymINT2Inner64DenseOutlierInt4Inner64GainCodec
    )

    codec = hs_codecs.BlockAsymINT2Inner64DenseOutlierInt4Inner64GainCodec(
        hidden_dim,
        chunk_tokens,
        32,
        group_size=group_size,
        token_block_size=token_block_size,
        outlier_k=outlier_k,
    )
    x = torch.randn(chunk_tokens, hidden_dim, device="cuda", dtype=torch.float16)
    encoded = codec.encode(x, layer_idx=0, global_block_id=0)
    decoded = codec.decode(encoded.payload, encoded.anchor, layer_idx=0, global_block_id=0)
    torch.cuda.synchronize()

    total_blocks = codec.num_token_blocks * codec.num_dim_blocks
    block_mask = encoded.payload[:total_blocks].reshape(codec.num_token_blocks, codec.num_dim_blocks).to(torch.bool)
    num_int4_blocks = int(block_mask.sum().item())
    expected_bytes = _expected_block_dense_outlier_payload_bytes(
        total_blocks=total_blocks,
        num_int4_blocks=num_int4_blocks,
        block_values=codec.block_values,
        num_int4_inner_groups_per_block=codec.num_int4_inner_groups_per_block,
        num_int2_inner_groups_per_block=codec.num_int2_inner_groups_per_block,
    )

    assert codec.block_outlier_score == "int4_gain_inner_mse"
    assert codec.int4_inner_group_size == 64
    assert codec.int2_inner_group_size == 64
    assert decoded.shape == x.shape
    assert decoded.dtype == torch.float16
    assert torch.all(torch.isfinite(decoded))
    assert encoded.actual_bytes == encoded.payload.numel()
    assert encoded.actual_bytes == expected_bytes


def test_load_wkv_block_sensitivity_accepts_tensor_and_dict_and_clamps(tmp_path, monkeypatch):
    tensor_path = tmp_path / "wkv_tensor.pt"
    dict_path = tmp_path / "wkv_dict.pt"

    torch.save(torch.full((3, 4), 2.0, dtype=torch.float32), tensor_path)
    monkeypatch.setenv("HS_WKV_BLOCK_SENSITIVITY_PATH", str(tensor_path))
    _clear_wkv_sensitivity_cache()
    loaded_tensor = hs_codecs._load_wkv_block_sensitivity(3, 4, torch.device("cuda"))

    assert loaded_tensor.dtype == torch.float32
    assert loaded_tensor.device.type == "cuda"
    torch.testing.assert_close(
        loaded_tensor,
        torch.full((3, 4), 2.0, device="cuda", dtype=torch.float32),
        rtol=0,
        atol=0,
    )

    torch.save({"wkv_sensitivity": -torch.ones(3, 4, dtype=torch.float32)}, dict_path)
    monkeypatch.setenv("HS_WKV_BLOCK_SENSITIVITY_PATH", str(dict_path))
    _clear_wkv_sensitivity_cache()
    loaded_dict = hs_codecs._load_wkv_block_sensitivity(3, 4, torch.device("cuda"))

    assert loaded_dict.dtype == torch.float32
    assert loaded_dict.device.type == "cuda"
    assert torch.count_nonzero(loaded_dict) == 0


def test_block_dense_outlier_wkv_masks_fallback_to_non_wkv(monkeypatch):
    monkeypatch.setattr(hs_codecs, "Quantizer", _FakeInt4Quantizer)
    monkeypatch.setattr(hs_codecs, "DeQuantizer", _FakeInt4DeQuantizer)
    monkeypatch.delenv("HS_WKV_BLOCK_SENSITIVITY_PATH", raising=False)
    _clear_wkv_sensitivity_cache()

    chunk = _make_wkv_block_chunk()
    hidden_dim = chunk.size(1)
    chunk_tokens = chunk.size(0)
    num_layers = 4
    layer_idx = 1
    group_size = 8
    token_block_size = 8
    outlier_k = 2
    block_values = group_size * token_block_size

    base_mse_codec = hs_codecs.BlockAsymINT2DenseOutlierInt4Codec(
        hidden_dim,
        chunk_tokens,
        num_layers,
        group_size=group_size,
        token_block_size=token_block_size,
        outlier_k=outlier_k,
        int4_inner_group_size=block_values,
        int2_inner_group_size=block_values,
        block_outlier_score="int2_full_block_mse",
    )
    base_gain_codec = hs_codecs.BlockAsymINT2DenseOutlierInt4Codec(
        hidden_dim,
        chunk_tokens,
        num_layers,
        group_size=group_size,
        token_block_size=token_block_size,
        outlier_k=outlier_k,
        int4_inner_group_size=block_values,
        int2_inner_group_size=block_values,
        block_outlier_score="int4_gain_inner_mse",
    )
    wkv_mse_codec = hs_codecs.BlockAsymINT2Inner64DenseOutlierInt4Inner64WKVMSECodec(
        hidden_dim,
        chunk_tokens,
        num_layers,
        group_size=group_size,
        token_block_size=token_block_size,
        outlier_k=outlier_k,
    )
    wkv_gain_codec = hs_codecs.BlockAsymINT2Inner64DenseOutlierInt4Inner64WKVGainCodec(
        hidden_dim,
        chunk_tokens,
        num_layers,
        group_size=group_size,
        token_block_size=token_block_size,
        outlier_k=outlier_k,
    )

    base_mse_mask = base_mse_codec._select_int4_block_mask(chunk, layer_idx=layer_idx)
    base_gain_mask = base_gain_codec._select_int4_block_mask(chunk, layer_idx=layer_idx)
    wkv_mse_mask = wkv_mse_codec._select_int4_block_mask(chunk, layer_idx=layer_idx)
    wkv_gain_mask = wkv_gain_codec._select_int4_block_mask(chunk, layer_idx=layer_idx)

    assert torch.equal(wkv_mse_mask, base_mse_mask)
    assert torch.equal(wkv_gain_mask, base_gain_mask)


def test_block_dense_outlier_wkv_masks_match_base_with_all_ones(tmp_path, monkeypatch):
    monkeypatch.setattr(hs_codecs, "Quantizer", _FakeInt4Quantizer)
    monkeypatch.setattr(hs_codecs, "DeQuantizer", _FakeInt4DeQuantizer)

    sensitivity_path = tmp_path / "wkv_ones.pt"
    torch.save(torch.ones(4, 4, dtype=torch.float32), sensitivity_path)
    monkeypatch.setenv("HS_WKV_BLOCK_SENSITIVITY_PATH", str(sensitivity_path))
    _clear_wkv_sensitivity_cache()

    chunk = _make_wkv_block_chunk()
    hidden_dim = chunk.size(1)
    chunk_tokens = chunk.size(0)
    num_layers = 4
    layer_idx = 2
    group_size = 8
    token_block_size = 8
    outlier_k = 2
    block_values = group_size * token_block_size

    base_mse_codec = hs_codecs.BlockAsymINT2DenseOutlierInt4Codec(
        hidden_dim,
        chunk_tokens,
        num_layers,
        group_size=group_size,
        token_block_size=token_block_size,
        outlier_k=outlier_k,
        int4_inner_group_size=block_values,
        int2_inner_group_size=block_values,
        block_outlier_score="int2_full_block_mse",
    )
    base_gain_codec = hs_codecs.BlockAsymINT2DenseOutlierInt4Codec(
        hidden_dim,
        chunk_tokens,
        num_layers,
        group_size=group_size,
        token_block_size=token_block_size,
        outlier_k=outlier_k,
        int4_inner_group_size=block_values,
        int2_inner_group_size=block_values,
        block_outlier_score="int4_gain_inner_mse",
    )
    wkv_mse_codec = hs_codecs.BlockAsymINT2Inner64DenseOutlierInt4Inner64WKVMSECodec(
        hidden_dim,
        chunk_tokens,
        num_layers,
        group_size=group_size,
        token_block_size=token_block_size,
        outlier_k=outlier_k,
    )
    wkv_gain_codec = hs_codecs.BlockAsymINT2Inner64DenseOutlierInt4Inner64WKVGainCodec(
        hidden_dim,
        chunk_tokens,
        num_layers,
        group_size=group_size,
        token_block_size=token_block_size,
        outlier_k=outlier_k,
    )

    assert torch.equal(
        wkv_mse_codec._select_int4_block_mask(chunk, layer_idx=layer_idx),
        base_mse_codec._select_int4_block_mask(chunk, layer_idx=layer_idx),
    )
    assert torch.equal(
        wkv_gain_codec._select_int4_block_mask(chunk, layer_idx=layer_idx),
        base_gain_codec._select_int4_block_mask(chunk, layer_idx=layer_idx),
    )


def test_block_dense_outlier_wkv_invalid_layer_idx_raises(monkeypatch):
    monkeypatch.setattr(hs_codecs, "Quantizer", _FakeInt4Quantizer)
    monkeypatch.setattr(hs_codecs, "DeQuantizer", _FakeInt4DeQuantizer)
    monkeypatch.delenv("HS_WKV_BLOCK_SENSITIVITY_PATH", raising=False)
    _clear_wkv_sensitivity_cache()

    chunk = _make_wkv_block_chunk()
    codec = hs_codecs.BlockAsymINT2Inner64DenseOutlierInt4Inner64WKVMSECodec(
        chunk.size(1),
        chunk.size(0),
        4,
        group_size=8,
        token_block_size=8,
        outlier_k=2,
    )

    with pytest.raises(ValueError, match="layer_idx"):
        codec.encode(chunk, layer_idx=4, global_block_id=0)


@pytest.mark.parametrize(
    "codec_name,codec_cls",
    (
        (
            "block_asym_int2_inner64_dense_outlier_int4_inner64_wkv_mse",
            hs_codecs.BlockAsymINT2Inner64DenseOutlierInt4Inner64WKVMSECodec,
        ),
        (
            "block_asym_int2_inner64_dense_outlier_int4_inner64_wkv_gain",
            hs_codecs.BlockAsymINT2Inner64DenseOutlierInt4Inner64WKVGainCodec,
        ),
    ),
)
def test_block_dense_outlier_wkv_codecs_roundtrip_and_registry(tmp_path, monkeypatch, codec_name, codec_cls):
    sensitivity_path = tmp_path / f"{codec_name}.pt"
    torch.save({"sensitivity": torch.ones(6, 4, dtype=torch.float32)}, sensitivity_path)
    monkeypatch.setenv("HS_WKV_BLOCK_SENSITIVITY_PATH", str(sensitivity_path))
    _clear_wkv_sensitivity_cache()

    assert hs_codecs.CODEC_REGISTRY[codec_name] is codec_cls

    hidden_dim = 256
    chunk_tokens = 64
    codec = codec_cls(hidden_dim, chunk_tokens, 6, outlier_k=2)
    x = torch.randn(chunk_tokens, hidden_dim, device="cuda", dtype=torch.float16)

    encoded = codec.encode(x, layer_idx=3, global_block_id=0)
    decoded = codec.decode(encoded.payload, encoded.anchor, layer_idx=3, global_block_id=0)
    torch.cuda.synchronize()

    block_mask = _decode_block_mask(encoded.payload, codec.num_token_blocks, codec.num_dim_blocks)
    num_int4_blocks = int(block_mask.sum().item())
    expected_bytes = _expected_block_dense_outlier_payload_bytes(
        total_blocks=codec.num_token_blocks * codec.num_dim_blocks,
        num_int4_blocks=num_int4_blocks,
        block_values=codec.block_values,
        num_int4_inner_groups_per_block=codec.num_int4_inner_groups_per_block,
        num_int2_inner_groups_per_block=codec.num_int2_inner_groups_per_block,
    )

    assert decoded.shape == x.shape
    assert decoded.dtype == torch.float16
    assert torch.all(torch.isfinite(decoded))
    assert encoded.actual_bytes == encoded.payload.numel()
    assert encoded.actual_bytes == expected_bytes
    assert encoded.actual_bytes > 0


def test_extract_token_topk_fp16_rescue_zeroes_selected_channels():
    chunk = _make_token_top1_rescue_chunk()

    body, rescue_indices, rescue_values = hs_codecs._extract_token_topk_fp16_rescue(chunk, rescue_k=1)
    expected_indices = torch.tensor([[1], [7], [6], [11]], device="cuda", dtype=torch.int16)
    expected_values = torch.tensor([[-7.5], [8.5], [6.25], [-9.25]], device="cuda", dtype=torch.float16)

    assert rescue_indices.dtype == torch.int16
    assert rescue_values.dtype == torch.float16
    assert torch.equal(rescue_indices, expected_indices)
    torch.testing.assert_close(rescue_values, expected_values, rtol=0, atol=0)
    assert torch.count_nonzero(torch.gather(body, 1, rescue_indices.to(torch.int64))) == 0


def test_block_dense_outlier_token_top1_fp16_rescue_roundtrip(monkeypatch):
    monkeypatch.setattr(hs_codecs, "Quantizer", _FakeInt4Quantizer)
    monkeypatch.setattr(hs_codecs, "DeQuantizer", _FakeInt4DeQuantizer)

    hidden_dim = 128
    chunk_tokens = 64
    outlier_k = 1
    rescue_k = 1
    codec_name = "block_asym_int2_inner64_dense_outlier_int4_inner64_token_top1_fp16_rescue"

    assert hs_codecs.CODEC_REGISTRY[codec_name] is hs_codecs.BlockAsymINT2Inner64DenseOutlierInt4Inner64TokenTop1FP16RescueCodec

    codec = hs_codecs.BlockAsymINT2Inner64DenseOutlierInt4Inner64TokenTop1FP16RescueCodec(
        hidden_dim,
        chunk_tokens,
        32,
        outlier_k=outlier_k,
        rescue_k=rescue_k,
    )
    x = torch.randn(chunk_tokens, hidden_dim, device="cuda", dtype=torch.float16)
    body, rescue_indices, rescue_values = hs_codecs._extract_token_topk_fp16_rescue(x, rescue_k=rescue_k)
    base_encoded = codec.base_codec.encode(body, layer_idx=0, global_block_id=0)
    header_bytes = chunk_tokens * rescue_k * 4

    encoded = codec.encode(x, layer_idx=0, global_block_id=0)
    decoded = codec.decode(encoded.payload, encoded.anchor, layer_idx=0, global_block_id=0)
    torch.cuda.synchronize()

    assert encoded.actual_bytes == header_bytes + base_encoded.actual_bytes
    assert encoded.payload.numel() == header_bytes + base_encoded.payload.numel()
    assert torch.equal(encoded.payload[header_bytes:], base_encoded.payload)
    assert decoded.shape == x.shape
    assert decoded.dtype == torch.float16
    assert torch.all(torch.isfinite(decoded))

    header_indices = encoded.payload[: chunk_tokens * rescue_k * 2].contiguous().view(torch.int16).reshape(chunk_tokens, rescue_k)
    header_values = encoded.payload[
        chunk_tokens * rescue_k * 2:header_bytes
    ].contiguous().view(torch.float16).reshape(chunk_tokens, rescue_k)
    assert torch.equal(header_indices, rescue_indices)
    torch.testing.assert_close(header_values, rescue_values, rtol=0, atol=0)

    restored = torch.gather(decoded, 1, rescue_indices.to(torch.int64))
    original = torch.gather(x, 1, rescue_indices.to(torch.int64))
    torch.testing.assert_close(restored, original, rtol=0, atol=0)


@pytest.mark.parametrize("outlier_k", (1, 2))
def test_block_dense_outlier_token_top1_fp16_rescue_smoke(monkeypatch, outlier_k):
    monkeypatch.setattr(hs_codecs, "Quantizer", _FakeInt4Quantizer)
    monkeypatch.setattr(hs_codecs, "DeQuantizer", _FakeInt4DeQuantizer)

    hidden_dim = 128
    chunk_tokens = 64
    rescue_k = 1
    codec = hs_codecs.BlockAsymINT2Inner64DenseOutlierInt4Inner64TokenTop1FP16RescueCodec(
        hidden_dim,
        chunk_tokens,
        32,
        outlier_k=outlier_k,
        rescue_k=rescue_k,
    )
    x = torch.randn(chunk_tokens, hidden_dim, device="cuda", dtype=torch.float16)
    body, rescue_indices, _ = hs_codecs._extract_token_topk_fp16_rescue(x, rescue_k=rescue_k)
    base_encoded = codec.base_codec.encode(body, layer_idx=0, global_block_id=0)
    header_bytes = chunk_tokens * rescue_k * 4

    encoded = codec.encode(x, layer_idx=0, global_block_id=0)
    decoded = codec.decode(encoded.payload, encoded.anchor, layer_idx=0, global_block_id=0)
    torch.cuda.synchronize()

    assert encoded.actual_bytes == header_bytes + base_encoded.actual_bytes
    assert encoded.payload.numel() == header_bytes + base_encoded.payload.numel()
    assert decoded.shape == x.shape
    assert decoded.dtype == torch.float16
    assert torch.all(torch.isfinite(decoded))

    restored = torch.gather(decoded, 1, rescue_indices.to(torch.int64))
    original = torch.gather(x, 1, rescue_indices.to(torch.int64))
    torch.testing.assert_close(restored, original, rtol=0, atol=0)


def test_quantizer_module_exports_low_bit_hs_symbols():
    module = hs_codecs.get_quantizer_module()
    missing = [symbol for symbol in LOW_BIT_SYMBOLS if not hasattr(module, symbol)]
    assert missing == []


def test_low_bit_kernel_bit_order_direct():
    module = hs_codecs.get_quantizer_module()

    scale = torch.tensor([2.0], device="cuda", dtype=torch.float16)
    sym_packed = torch.tensor([[0b00011011, 0b10010011]], device="cuda", dtype=torch.uint8)
    sym_decoded = module.dequantize_sym_int2_to_half_experimental(sym_packed, scale, 1, 8)
    sym_expected = torch.tensor([[-2.0, 0.0, 2.0, 0.0, 2.0, 0.0, -2.0, 0.0]],
                                device="cuda",
                                dtype=torch.float16)
    torch.testing.assert_close(sym_decoded, sym_expected, rtol=0, atol=0)

    asym_scale = torch.tensor([0.5], device="cuda", dtype=torch.float16)
    asym_min = torch.tensor([-1.0], device="cuda", dtype=torch.float16)
    asym_packed = torch.tensor([[0b00011011, 0b11100100]], device="cuda", dtype=torch.uint8)
    asym_decoded = module.dequantize_asym_int2_to_half_experimental(asym_packed, asym_scale, asym_min, 1, 8)
    asym_expected = torch.tensor([[-1.0, -0.5, 0.0, 0.5, 0.5, 0.0, -0.5, -1.0]],
                                 device="cuda",
                                 dtype=torch.float16)
    torch.testing.assert_close(asym_decoded, asym_expected, rtol=0, atol=0)

    sign_scale = torch.tensor([3.0], device="cuda", dtype=torch.float16)
    sign_packed = torch.tensor([[0b10100101]], device="cuda", dtype=torch.uint8)
    sign_decoded = module.dequantize_sign_int1_to_half_experimental(sign_packed, sign_scale, 1, 8)
    sign_expected = torch.tensor([[3.0, -3.0, 3.0, -3.0, -3.0, 3.0, -3.0, 3.0]],
                                 device="cuda",
                                 dtype=torch.float16)
    torch.testing.assert_close(sign_decoded, sign_expected, rtol=0, atol=0)


@pytest.mark.parametrize("case_name,codec_cls,kind,outlier_k", LOW_BIT_CODEC_CASES)
def test_low_bit_codec_round_trip_matches_reference(monkeypatch,
                                                    case_name,
                                                    codec_cls,
                                                    kind,
                                                    outlier_k):
    def _fail_generic_quantizer(*args, **kwargs):
        raise AssertionError(f"{case_name} must not instantiate generic Quantizer/DeQuantizer")

    monkeypatch.setattr(hs_codecs, "Quantizer", _fail_generic_quantizer)
    monkeypatch.setattr(hs_codecs, "DeQuantizer", _fail_generic_quantizer)

    chunk_tokens = 2
    hidden_dim = 16
    chunk = _make_chunk(chunk_tokens, hidden_dim)
    codec = _make_codec(codec_cls, hidden_dim, chunk_tokens, outlier_k)
    expected_payload_bytes = _expected_payload_bytes(kind, chunk_tokens, hidden_dim, outlier_k)

    encoded = codec.encode(chunk, layer_idx=0, global_block_id=7)
    assert encoded.payload.dtype == torch.uint8
    assert encoded.anchor is None
    assert encoded.actual_bytes == expected_payload_bytes
    assert encoded.payload.numel() == expected_payload_bytes

    decoded = codec.decode(encoded.payload, encoded.anchor, layer_idx=0, global_block_id=7)
    torch.cuda.synchronize()

    assert decoded.shape == chunk.shape
    assert decoded.dtype == torch.float16
    assert torch.all(torch.isfinite(decoded))

    expected = _reference_dequantized(kind, chunk, outlier_k)
    torch.testing.assert_close(decoded, expected, rtol=0, atol=2e-3)
    _assert_outliers_restored(decoded, chunk, outlier_k)


@pytest.mark.parametrize("codec_name", LOW_BIT_CODEC_NAMES)
def test_hidden_store_staging_restore_with_low_bit_codecs(codec_name):
    config = HSOffloadConfig(
        enabled=True,
        max_gen_len=4,
        store_dtype=torch.float16,
        device="cpu",
        block_size=4,
        codec_name=codec_name,
        hidden_dim=64,
        stage_slots=2,
    )
    store = CPUHiddenStore(config)
    stage = GPUStageManager(config)

    hidden = _make_chunk(config.block_size, config.hidden_dim).unsqueeze(0).repeat(2, 1, 1)
    store.append_prefill(layer_idx=0, h_norm_seq=hidden)

    past_hiddens = store.get_past_hiddens(layer_idx=0)
    restored = stage.async_restore_and_decode(past_hiddens, store.codec)
    stage.sync_compute_stream(restored.slot_idx)
    torch.cuda.current_stream().synchronize()

    assert restored.restored_hidden.shape == hidden.shape
    assert restored.past_lens.tolist() == [config.block_size, config.block_size]
    assert torch.all(torch.isfinite(restored.restored_hidden))
