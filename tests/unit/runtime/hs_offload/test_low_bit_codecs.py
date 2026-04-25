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
