import importlib.util
import os
import sys
import warnings
from pathlib import Path

import torch
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple
import cupy as cp
from nvidia import nvcomp
from deepspeed.inference.quantization.utils import Quantizer, DeQuantizer, get_quantizer_module
from .anchor_delta import (
    AD_HEADER_BYTES,
    AD_SCALE_DTYPE_FP16,
    ANCHOR_DELTA_INT4_CODEC_NAME,
    AnchorDeltaLayerPolicy,
    AnchorDeltaPayloadMeta,
    build_payload_header,
    dequantize_delta_int4,
    parse_payload_metadata,
    quantize_delta_int4,
    validate_same_shape,
)
from .profiler import enabled as hs_profile_enabled
from .profiler import set_value as hs_profile_set_value
from .qbi import (
    QBI_ADAPTIVE_CODEC_NAME,
    QBI_CODEC_NAME,
    QBI_PREFIX_LAYERS,
    qbi_anchor_layer_ids,
    qbi_layer_ids_csv,
    qbi_segment_pairs,
    qbi_segment_specs,
)
from .qbc import (
    QBC_FP16_CODEC_NAME,
    QBC_INT4_CODEC_NAME,
    QBC_SCHEMES,
    QBC_INT4_BACKEND_DEEPSPEED_GROUP_ASYM,
    normalize_qbc_int4_backend,
    build_qbc_schedule,
    qbc_exact_prefix_layer_ids,
    qbc_layer_ids_csv,
    qbc_segment_specs,
)

from .qbclerp import QBCLERP_CODEC_NAME, build_qbclerp_schedule, qbclerp_layer_ids_csv

@dataclass
class EncodedChunk:
    payload: torch.Tensor       # 1D uint8 byte array
    actual_bytes: int
    anchor: Optional[torch.Tensor] = None
    codec_metadata: Optional[Dict[str, Any]] = None

class Codec:
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int):
        self.hidden_dim = hidden_dim
        self.chunk_tokens = chunk_tokens
        self.num_layers = num_layers

    def encode(
        self,
        chunk_to_compress: torch.Tensor,
        layer_idx: int,
        global_block_id: int,
        ref_chunk: Optional[torch.Tensor] = None,
        ref_layer_idx: Optional[int] = None,
        **kwargs,
    ) -> EncodedChunk:
        raise NotImplementedError

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        raise NotImplementedError

    def reset(self):
        for attr in (
            "encode_prev_states",
            "decode_prev_states",
            "encode_quantized_states",
            "decode_quantized_states",
        ):
            state = getattr(self, attr, None)
            if isinstance(state, dict):
                state.clear()


def _record_adjacent_layer_cosine_metrics(
    metrics: Dict[str, float],
    metric_prefix: str,
    store: Dict[Tuple[int, int], Dict[str, float]],
) -> None:
    key_prefix = f"{metric_prefix}_adjacent_layer_"
    for key, value in metrics.items():
        key_text = str(key)
        if not key_text.startswith(key_prefix):
            continue
        remainder = key_text[len(key_prefix):]
        left_text, separator, remainder = remainder.partition("_")
        if not separator:
            continue
        right_text, separator, metric_name = remainder.partition("_")
        if not separator:
            continue
        try:
            pair = (int(left_text), int(right_text))
        except ValueError:
            continue
        pair_stats = store.setdefault(pair, {})
        pair_stats[metric_name] = pair_stats.get(metric_name, 0.0) + float(value)


def _safe_cosine(dot: float, left_sq: float, right_sq: float) -> float:
    left_sq = max(float(left_sq), 0.0)
    right_sq = max(float(right_sq), 0.0)
    denom = (left_sq * right_sq) ** 0.5
    if denom <= 1e-12:
        return 0.0
    return float(dot) / denom


def _adjacent_layer_cosine_profile_summary(
    metric_prefix: str,
    store: Dict[Tuple[int, int], Dict[str, float]],
) -> Dict[str, float]:
    summary: Dict[str, float] = {}
    fp16_values = []
    recon_values = []
    delta_values = []
    abs_delta_values = []
    total_compare_count = 0.0

    for (left_layer, right_layer) in sorted(store):
        stats = store[(left_layer, right_layer)]
        compare_count = float(stats.get("compare_count", 0.0))
        if compare_count <= 0.0:
            continue
        fp16_cosine = _safe_cosine(
            stats.get("fp16_dot", 0.0),
            stats.get("fp16_left_sq", 0.0),
            stats.get("fp16_right_sq", 0.0),
        )
        recon_cosine = _safe_cosine(
            stats.get("recon_dot", 0.0),
            stats.get("recon_left_sq", 0.0),
            stats.get("recon_right_sq", 0.0),
        )
        delta = float(recon_cosine - fp16_cosine)
        abs_delta = abs(delta)
        key = f"{metric_prefix}_adjacent_layer_{left_layer}_{right_layer}"
        summary[f"{key}_compare_count"] = float(compare_count)
        summary[f"{key}_fp16_cosine"] = float(fp16_cosine)
        summary[f"{key}_recon_cosine"] = float(recon_cosine)
        summary[f"{key}_cosine_delta"] = float(delta)
        summary[f"{key}_cosine_abs_delta"] = float(abs_delta)
        fp16_values.append(float(fp16_cosine))
        recon_values.append(float(recon_cosine))
        delta_values.append(float(delta))
        abs_delta_values.append(float(abs_delta))
        total_compare_count += float(compare_count)

    def mean(values) -> float:
        return float(sum(values) / len(values)) if values else 0.0

    summary.update(
        {
            f"{metric_prefix}_adjacent_layer_cosine_pair_count": float(len(abs_delta_values)),
            f"{metric_prefix}_adjacent_layer_cosine_compare_count": float(total_compare_count),
            f"{metric_prefix}_adjacent_layer_fp16_cosine_mean": mean(fp16_values),
            f"{metric_prefix}_adjacent_layer_recon_cosine_mean": mean(recon_values),
            f"{metric_prefix}_adjacent_layer_cosine_delta_mean": mean(delta_values),
            f"{metric_prefix}_adjacent_layer_cosine_abs_delta_mean": mean(abs_delta_values),
            f"{metric_prefix}_adjacent_layer_cosine_abs_delta_max": float(max(abs_delta_values) if abs_delta_values else 0.0),
        }
    )
    return summary


_GROUPED_ASYM_INT2_CUDA_MOD = None
_GROUPED_ASYM_INT2_CUDA_IMPORT_ERROR = None
_GROUPED_ASYM_INT2_CUDA_MODULE_NAME = "_grouped_asym_int2_outlier_cuda"
_WKV_BLOCK_SENSITIVITY_CACHE: Dict[Tuple[str, str, int, int, Optional[int]], torch.Tensor] = {}
_FALSE_ENV_VALUES = {"", "0", "false", "no", "off"}


def _grouped_asym_int2_local_binary_path() -> Optional[Path]:
    base_dir = Path(__file__).resolve().parent / "csrc" / "grouped_asym_int2_outlier"
    for pattern in ("_grouped_asym_int2_outlier_cuda*.so", "_grouped_asym_int2_outlier_cuda*.pyd"):
        candidates = sorted(base_dir.glob(pattern))
        if candidates:
            return candidates[0].resolve()
        build_candidates = sorted((base_dir / "build").rglob(pattern))
        if build_candidates:
            return build_candidates[0].resolve()
    return None


def _load_grouped_asym_int2_cuda_module():
    global _GROUPED_ASYM_INT2_CUDA_MOD
    global _GROUPED_ASYM_INT2_CUDA_IMPORT_ERROR

    local_binary = _grouped_asym_int2_local_binary_path()
    existing = sys.modules.get(_GROUPED_ASYM_INT2_CUDA_MODULE_NAME)
    if existing is not None:
        existing_path = getattr(existing, "__file__", None)
        if existing_path is None:
            _GROUPED_ASYM_INT2_CUDA_MOD = existing
            _GROUPED_ASYM_INT2_CUDA_IMPORT_ERROR = None
            return existing

    if _GROUPED_ASYM_INT2_CUDA_MOD is not None:
        cached_path = getattr(_GROUPED_ASYM_INT2_CUDA_MOD, "__file__", None)
        if local_binary is None or cached_path is None or Path(cached_path).resolve() == local_binary:
            return _GROUPED_ASYM_INT2_CUDA_MOD

    if _GROUPED_ASYM_INT2_CUDA_IMPORT_ERROR is not None:
        raise _GROUPED_ASYM_INT2_CUDA_IMPORT_ERROR

    if existing is not None:
        existing_path = getattr(existing, "__file__", None)
        if local_binary is None or existing_path is None or Path(existing_path).resolve() == local_binary:
            _GROUPED_ASYM_INT2_CUDA_MOD = existing
            _GROUPED_ASYM_INT2_CUDA_IMPORT_ERROR = None
            return existing

    try:
        first_exc = None
        if local_binary is not None:
            try:
                spec = importlib.util.spec_from_file_location(
                    _GROUPED_ASYM_INT2_CUDA_MODULE_NAME,
                    str(local_binary),
                )
                if spec is None or spec.loader is None:
                    raise ImportError(f"Unable to create module spec for {local_binary}.")
                mod = importlib.util.module_from_spec(spec)
                sys.modules[_GROUPED_ASYM_INT2_CUDA_MODULE_NAME] = mod
                spec.loader.exec_module(mod)
            except Exception as exc:
                first_exc = exc
                sys.modules.pop(_GROUPED_ASYM_INT2_CUDA_MODULE_NAME, None)
                mod = None
        else:
            mod = None

        if mod is None:
            try:
                import _grouped_asym_int2_outlier_cuda as mod
            except Exception as exc:
                if first_exc is not None:
                    raise RuntimeError(
                        "Failed to import repo-local grouped_asym_int2_outlier CUDA extension and fallback import also failed. "
                        f"local_error={first_exc!r}, fallback_error={exc!r}"
                    ) from exc
                raise
    except Exception as exc:
        _GROUPED_ASYM_INT2_CUDA_IMPORT_ERROR = exc
        raise

    _GROUPED_ASYM_INT2_CUDA_MOD = mod
    return mod


def load_grouped_asym_int2_cuda_module():
    return _load_grouped_asym_int2_cuda_module()


def _decode_grouped_asym_int2_outlier_cuda(
    compressed: torch.Tensor,
    chunk_tokens: int,
    hidden_dim: int,
    group_size: int,
    outlier_k: int,
) -> torch.Tensor:
    mod = _load_grouped_asym_int2_cuda_module()

    return mod.decode(
        compressed.contiguous(),
        int(chunk_tokens),
        int(hidden_dim),
        int(group_size),
        int(outlier_k),
    )

def lz4_compress(int8_tensor: torch.Tensor) -> torch.Tensor:
    lz4_codec = nvcomp.Codec(algorithm="lz4", level=3)
    compressed_cp = lz4_codec.encode(cp.asarray(int8_tensor))
    compressed_pt = torch.from_dlpack(compressed_cp.to_dlpack()).clone()
    return compressed_pt.contiguous().view(torch.uint8).reshape(-1)

def lz4_decompress(compressed_tensor: torch.Tensor) -> torch.Tensor:
    lz4_codec = nvcomp.Codec(algorithm="lz4", level=3)
    decompressed_cp = lz4_codec.decode(cp.asarray(compressed_tensor))
    decompressed_pt = torch.from_dlpack(decompressed_cp.to_dlpack()).clone()
    return decompressed_pt.view(torch.int8)

def zstd_compress(int8_tensor: torch.Tensor) -> torch.Tensor:
    zstd_codec = nvcomp.Codec(algorithm="zstd", level=3)
    compressed_cp = zstd_codec.encode(cp.asarray(int8_tensor))
    compressed_pt = torch.from_dlpack(compressed_cp.to_dlpack()).clone()
    return compressed_pt.contiguous().view(torch.uint8).reshape(-1)

def zstd_decompress(compressed_tensor: torch.Tensor) -> torch.Tensor:
    zstd_codec = nvcomp.Codec(algorithm="zstd", level=3)
    decompressed_cp = zstd_codec.decode(cp.asarray(compressed_tensor))
    decompressed_pt = torch.from_dlpack(decompressed_cp.to_dlpack()).clone()
    return decompressed_pt.view(torch.int8)


def _pack_uint2_sequential(codes: torch.Tensor) -> torch.Tensor:
    # Four 2-bit codes per byte: columns 4*j+0..3 map to bits 7:6, 5:4, 3:2, 1:0.
    q_u = codes.to(torch.uint8) & 0x03
    return ((q_u[:, 0::4] & 0x03) << 6) | ((q_u[:, 1::4] & 0x03) << 4) | \
        ((q_u[:, 2::4] & 0x03) << 2) | (q_u[:, 3::4] & 0x03)


def _pack_sign_int1_sequential(bits: torch.Tensor) -> torch.Tensor:
    # Eight sign bits per byte: columns 8*j+0..7 map to bits 7, 6, ..., 0.
    q_u = bits.to(torch.uint8) & 0x01
    return ((q_u[:, 0::8] & 0x01) << 7) | ((q_u[:, 1::8] & 0x01) << 6) | \
        ((q_u[:, 2::8] & 0x01) << 5) | ((q_u[:, 3::8] & 0x01) << 4) | \
        ((q_u[:, 4::8] & 0x01) << 3) | ((q_u[:, 5::8] & 0x01) << 2) | \
        ((q_u[:, 6::8] & 0x01) << 1) | (q_u[:, 7::8] & 0x01)


def _block_mask_packed_nbytes(num_blocks: int) -> int:
    return (int(num_blocks) + 7) // 8


def _pack_block_mask_1bit(mask_dense: torch.Tensor) -> torch.Tensor:
    flat_mask = mask_dense.reshape(-1).to(torch.uint8)
    num_blocks = int(flat_mask.numel())
    if num_blocks == 0:
        return torch.empty((0,), dtype=torch.uint8, device=mask_dense.device)

    packed_nbytes = _block_mask_packed_nbytes(num_blocks)
    padded_num_blocks = packed_nbytes * 8
    if padded_num_blocks != num_blocks:
        padding = torch.zeros(
            (padded_num_blocks - num_blocks,),
            dtype=torch.uint8,
            device=mask_dense.device,
        )
        flat_mask = torch.cat((flat_mask, padding), dim=0)

    bit_weights = (1 << torch.arange(8, device=mask_dense.device, dtype=torch.int16)).view(1, 8)
    return (flat_mask.to(torch.int16).view(-1, 8) * bit_weights).sum(dim=1).to(torch.uint8).contiguous()


def _unpack_block_mask_1bit(mask_packed: torch.Tensor, num_blocks: int) -> torch.Tensor:
    num_blocks = int(num_blocks)
    if num_blocks == 0:
        return torch.empty((0,), dtype=torch.uint8, device=mask_packed.device)

    bit_offsets = torch.arange(8, device=mask_packed.device, dtype=torch.int16).view(1, 8)
    unpacked = ((mask_packed.reshape(-1).to(torch.int16).unsqueeze(1) >> bit_offsets) & 0x01).reshape(-1)
    return unpacked[:num_blocks].to(torch.uint8).contiguous()


def _extract_token_outliers(tensor: torch.Tensor, outlier_k: int):
    if outlier_k == 0:
        empty_indices = torch.empty(tensor.size(0), 0, dtype=torch.int16, device=tensor.device)
        empty_values = torch.empty(tensor.size(0), 0, dtype=torch.float16, device=tensor.device)
        return tensor, empty_indices, empty_values

    _, outlier_indices = torch.topk(tensor.abs(), outlier_k, dim=1)
    outlier_vals = torch.gather(tensor, 1, outlier_indices).to(torch.float16)
    body = tensor.clone()
    body.scatter_(1, outlier_indices, 0.0)
    return body, outlier_indices.to(torch.int16), outlier_vals


def _extract_token_topk_fp16_rescue(tensor: torch.Tensor, rescue_k: int):
    if rescue_k <= 0:
        empty_indices = torch.empty(tensor.size(0), 0, dtype=torch.int16, device=tensor.device)
        empty_values = torch.empty(tensor.size(0), 0, dtype=torch.float16, device=tensor.device)
        return tensor, empty_indices, empty_values

    hidden_dim = tensor.size(1)
    if hidden_dim > torch.iinfo(torch.int16).max:
        raise ValueError(
            f"hidden_dim={hidden_dim} exceeds int16 index capacity for token-topk rescue payload."
        )

    _, rescue_indices = torch.topk(tensor.abs(), rescue_k, dim=1)
    rescue_values = torch.gather(tensor, 1, rescue_indices).to(torch.float16)
    body = tensor.clone()
    body.scatter_(1, rescue_indices, 0.0)
    return body, rescue_indices.to(torch.int16), rescue_values


def _reinterpret_byte_slice_aligned(byte_slice: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    if byte_slice.dtype != torch.uint8:
        raise TypeError(f"Expected uint8 byte slice, got {byte_slice.dtype}.")
    item_size = torch.empty((), dtype=dtype).element_size()
    if byte_slice.numel() % item_size != 0:
        raise ValueError(
            f"Byte slice with numel={byte_slice.numel()} is not divisible by item_size={item_size} for dtype={dtype}."
        )
    # Some block-rescue payload sections start at byte offsets that are not naturally
    # aligned for FP16/INT16 views. Clone into fresh storage before reinterpretation so
    # rebuild/reference decode paths remain valid on CUDA.
    return byte_slice.contiguous().clone().view(dtype)


def _env_flag_enabled(name: str, default: str = "0") -> bool:
    return str(os.environ.get(name, default)).strip().lower() not in _FALSE_ENV_VALUES


def _grouped_asym_int2_group_mse(tensor: torch.Tensor, group_size: int) -> torch.Tensor:
    hidden_dim = tensor.size(1)
    assert hidden_dim % group_size == 0, "hidden_dim must be divisible by group_size"

    num_groups = hidden_dim // group_size
    grouped = tensor.view(tensor.size(0), num_groups, group_size)
    grouped_fp32 = grouped.to(torch.float32)

    # Match grouped asymmetric INT2 quantization exactly enough for scoring:
    # quantize each group independently, dequantize it, then compute group MSE.
    min_val = grouped.amin(dim=-1, keepdim=True).to(torch.float16)
    max_val = grouped.amax(dim=-1, keepdim=True).to(torch.float16)
    scale = ((max_val - min_val) / 3.0).clamp(min=1e-5).to(torch.float16)

    min_val_fp32 = min_val.to(torch.float32)
    scale_fp32 = scale.to(torch.float32)
    quantized = torch.round(((grouped_fp32 - min_val_fp32) / scale_fp32).clamp(0, 3))
    dequantized = quantized * scale_fp32 + min_val_fp32
    return (grouped_fp32 - dequantized).pow(2).mean(dim=-1)


def _select_dense_outlier_groups(
    tensor: torch.Tensor,
    group_size: int,
    outlier_group_k: int,
) -> torch.Tensor:
    hidden_dim = tensor.size(1)
    assert hidden_dim % group_size == 0, "hidden_dim must be divisible by group_size"

    num_groups = hidden_dim // group_size
    if outlier_group_k <= 0:
        return torch.zeros((tensor.size(0), num_groups), dtype=torch.bool, device=tensor.device)
    if outlier_group_k >= num_groups:
        return torch.ones((tensor.size(0), num_groups), dtype=torch.bool, device=tensor.device)

    group_mse = _grouped_asym_int2_group_mse(tensor, group_size)
    _, topk_indices = torch.topk(group_mse, outlier_group_k, dim=1)

    group_mask = torch.zeros((tensor.size(0), num_groups), dtype=torch.bool, device=tensor.device)
    group_mask.scatter_(1, topk_indices, True)
    return group_mask


def _select_dense_outlier_groups_global(
    tensor: torch.Tensor,
    group_size: int,
    outlier_group_k: int,
) -> torch.Tensor:
    hidden_dim = tensor.size(1)
    assert hidden_dim % group_size == 0, "hidden_dim must be divisible by group_size"

    chunk_tokens = tensor.size(0)
    num_groups = hidden_dim // group_size
    total_groups = chunk_tokens * num_groups
    if outlier_group_k <= 0:
        return torch.zeros((chunk_tokens, num_groups), dtype=torch.bool, device=tensor.device)
    if outlier_group_k >= total_groups:
        return torch.ones((chunk_tokens, num_groups), dtype=torch.bool, device=tensor.device)

    group_mse = _grouped_asym_int2_group_mse(tensor, group_size)
    _, topk_indices = torch.topk(group_mse.reshape(-1), outlier_group_k)

    group_mask = torch.zeros(total_groups, dtype=torch.bool, device=tensor.device)
    group_mask.scatter_(0, topk_indices, True)
    return group_mask.view(chunk_tokens, num_groups)


def _block_asym_int2_block_mse(
    tensor: torch.Tensor,
    group_size: int,
    token_block_size: int,
) -> torch.Tensor:
    return _block_asym_inner_group_quant_mse(
        tensor,
        group_size=group_size,
        token_block_size=token_block_size,
        inner_group_size=token_block_size * group_size,
        num_bits=2,
    )



def _wkv_sensitivity_cache_key(
    path_value: Optional[str],
    device: torch.device,
    num_layers: int,
    num_dim_blocks: int,
) -> Tuple[Tuple[str, str, int, int, Optional[int]], Optional[Path]]:
    if device.index is None:
        device_key = device.type
    else:
        device_key = f"{device.type}:{device.index}"

    if not path_value:
        return ("__missing_env__", device_key, int(num_layers), int(num_dim_blocks), None), None

    path = Path(path_value).expanduser()
    resolved_path = str(path.resolve()) if path.exists() else str(path)
    mtime_ns = path.stat().st_mtime_ns if path.is_file() else None
    return (resolved_path, device_key, int(num_layers), int(num_dim_blocks), mtime_ns), path


def _all_ones_wkv_block_sensitivity(
    num_layers: int,
    num_dim_blocks: int,
    device: torch.device,
) -> torch.Tensor:
    return torch.ones((num_layers, num_dim_blocks), dtype=torch.float32, device=device)


def _load_wkv_block_sensitivity(
    num_layers: int,
    num_dim_blocks: int,
    device,
) -> torch.Tensor:
    device = torch.device(device)
    cache_key, path = _wkv_sensitivity_cache_key(
        os.environ.get("HS_WKV_BLOCK_SENSITIVITY_PATH"),
        device,
        num_layers,
        num_dim_blocks,
    )
    cached = _WKV_BLOCK_SENSITIVITY_CACHE.get(cache_key)
    if cached is not None:
        return cached

    if path is None:
        warnings.warn(
            "[HSOffload] HS_WKV_BLOCK_SENSITIVITY_PATH is not set; using all-ones WKV block sensitivity.",
            stacklevel=2,
        )
        sensitivity = _all_ones_wkv_block_sensitivity(num_layers, num_dim_blocks, device)
        _WKV_BLOCK_SENSITIVITY_CACHE[cache_key] = sensitivity
        return sensitivity

    if not path.is_file():
        warnings.warn(
            f"[HSOffload] WKV block sensitivity file not found at {path}; using all-ones WKV block sensitivity.",
            stacklevel=2,
        )
        sensitivity = _all_ones_wkv_block_sensitivity(num_layers, num_dim_blocks, device)
        _WKV_BLOCK_SENSITIVITY_CACHE[cache_key] = sensitivity
        return sensitivity

    loaded = torch.load(path, map_location="cpu")
    if torch.is_tensor(loaded):
        sensitivity = loaded
    elif isinstance(loaded, dict):
        if "sensitivity" in loaded:
            sensitivity = loaded["sensitivity"]
        elif "wkv_sensitivity" in loaded:
            sensitivity = loaded["wkv_sensitivity"]
        else:
            raise ValueError(
                f"[HSOffload] WKV block sensitivity file {path} must contain "
                "'sensitivity' or 'wkv_sensitivity'."
            )
    else:
        raise ValueError(
            f"[HSOffload] Unsupported WKV block sensitivity payload type: {type(loaded)!r} from {path}."
        )

    if not torch.is_tensor(sensitivity):
        raise ValueError(f"[HSOffload] Loaded WKV sensitivity from {path} is not a tensor.")

    expected_shape = (int(num_layers), int(num_dim_blocks))
    sensitivity = sensitivity.to(dtype=torch.float32)
    if tuple(sensitivity.shape) != expected_shape:
        raise ValueError(
            f"[HSOffload] WKV sensitivity shape mismatch for {path}: "
            f"expected {expected_shape}, got {tuple(sensitivity.shape)}."
        )

    sensitivity = sensitivity.clamp(min=0).to(device=device)
    _WKV_BLOCK_SENSITIVITY_CACHE[cache_key] = sensitivity
    return sensitivity


def _block_asym_inner_group_quant_mse(
    tensor: torch.Tensor,
    group_size: int,
    token_block_size: int,
    inner_group_size: int,
    num_bits: int,
) -> torch.Tensor:
    chunk_tokens, hidden_dim = tensor.shape
    assert chunk_tokens % token_block_size == 0, "chunk_tokens must be divisible by token_block_size"
    assert hidden_dim % group_size == 0, "hidden_dim must be divisible by group_size"
    assert inner_group_size > 0, "inner_group_size must be > 0"

    num_token_blocks = chunk_tokens // token_block_size
    num_dim_blocks = hidden_dim // group_size
    block_values = token_block_size * group_size
    assert block_values % inner_group_size == 0, "block_values must be divisible by inner_group_size"

    blocks = tensor.view(
        num_token_blocks,
        token_block_size,
        num_dim_blocks,
        group_size,
    ).permute(0, 2, 1, 3).contiguous()
    flat_blocks = blocks.reshape(num_token_blocks, num_dim_blocks, block_values)
    num_inner_groups_per_block = block_values // inner_group_size
    grouped = flat_blocks.view(
        num_token_blocks,
        num_dim_blocks,
        num_inner_groups_per_block,
        inner_group_size,
    )

    qmax = (1 << num_bits) - 1
    min_val = grouped.amin(dim=-1, keepdim=True).to(torch.float16)
    max_val = grouped.amax(dim=-1, keepdim=True).to(torch.float16)
    scale = ((max_val - min_val) / qmax).clamp(min=1e-5).to(torch.float16)

    grouped_fp32 = grouped.to(torch.float32)
    min_fp32 = min_val.to(torch.float32)
    scale_fp32 = scale.to(torch.float32)
    quantized = torch.round((grouped_fp32 - min_fp32) / scale_fp32).clamp(0, qmax)
    dequantized = quantized * scale_fp32 + min_fp32
    return (grouped_fp32 - dequantized).pow(2).mean(dim=(-1, -2))


def _select_dense_outlier_blocks_from_scores(
    score: torch.Tensor,
    outlier_block_k: int,
) -> torch.Tensor:
    if score.dim() != 2:
        raise ValueError(f"Expected block score with rank 2, got shape {tuple(score.shape)}.")

    num_token_blocks, num_dim_blocks = score.shape
    if outlier_block_k <= 0:
        return torch.zeros((num_token_blocks, num_dim_blocks), dtype=torch.bool, device=score.device)
    if outlier_block_k >= num_dim_blocks:
        return torch.ones((num_token_blocks, num_dim_blocks), dtype=torch.bool, device=score.device)

    _, topk_indices = torch.topk(score, outlier_block_k, dim=1)
    block_mask = torch.zeros((num_token_blocks, num_dim_blocks), dtype=torch.bool, device=score.device)
    block_mask.scatter_(1, topk_indices, True)
    return block_mask


def _quantize_int2_inner_groups_flat_blocks(
    flat_blocks: torch.Tensor,
    num_inner_groups_per_block: int,
    inner_group_size: int,
    *,
    compute_mse: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    grouped_blocks = flat_blocks.view(-1, num_inner_groups_per_block, inner_group_size)
    int2_min = grouped_blocks.amin(dim=-1).to(torch.float16)
    int2_max = grouped_blocks.amax(dim=-1).to(torch.float16)
    int2_scale = ((int2_max - int2_min) / 3.0).clamp(min=1e-5).to(torch.float16)
    int2_quantized_grouped = torch.round(
        (grouped_blocks - int2_min.unsqueeze(-1)) / int2_scale.unsqueeze(-1)
    ).clamp(0, 3).to(torch.uint8)
    int2_packed = _pack_uint2_sequential(int2_quantized_grouped.reshape(flat_blocks.size(0), -1))

    int2_mse = None
    if compute_mse:
        grouped_blocks_fp32 = grouped_blocks.to(torch.float32)
        dequantized = (
            int2_quantized_grouped.to(torch.float32)
            * int2_scale.to(torch.float32).unsqueeze(-1)
            + int2_min.to(torch.float32).unsqueeze(-1)
        )
        int2_mse = (grouped_blocks_fp32 - dequantized).pow(2).mean(dim=(-1, -2))

    return int2_scale, int2_min, int2_packed, int2_mse


def _gather_cold_int2_payload_from_precomputed(
    int4_block_mask: torch.Tensor,
    int2_scale_all: torch.Tensor,
    int2_min_all: torch.Tensor,
    int2_packed_all: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cold_mask_flat = (~int4_block_mask).reshape(-1)
    return (
        int2_scale_all[cold_mask_flat],
        int2_min_all[cold_mask_flat],
        int2_packed_all[cold_mask_flat],
    )



def _select_dense_outlier_blocks(
    tensor: torch.Tensor,
    group_size: int,
    token_block_size: int,
    outlier_block_k: int,
) -> torch.Tensor:
    chunk_tokens, hidden_dim = tensor.shape
    assert chunk_tokens % token_block_size == 0, "chunk_tokens must be divisible by token_block_size"
    assert hidden_dim % group_size == 0, "hidden_dim must be divisible by group_size"

    num_token_blocks = chunk_tokens // token_block_size
    num_dim_blocks = hidden_dim // group_size
    if outlier_block_k <= 0:
        return torch.zeros((num_token_blocks, num_dim_blocks), dtype=torch.bool, device=tensor.device)
    if outlier_block_k >= num_dim_blocks:
        return torch.ones((num_token_blocks, num_dim_blocks), dtype=torch.bool, device=tensor.device)

    block_mse = _block_asym_int2_block_mse(tensor, group_size, token_block_size)
    _, topk_indices = torch.topk(block_mse, outlier_block_k, dim=1)

    block_mask = torch.zeros((num_token_blocks, num_dim_blocks), dtype=torch.bool, device=tensor.device)
    block_mask.scatter_(1, topk_indices, True)
    return block_mask


def _select_dense_outlier_blocks_gain_inner(
    tensor: torch.Tensor,
    group_size: int,
    token_block_size: int,
    outlier_block_k: int,
    int2_inner_group_size: int,
    int4_inner_group_size: int,
) -> torch.Tensor:
    chunk_tokens, hidden_dim = tensor.shape
    assert chunk_tokens % token_block_size == 0, "chunk_tokens must be divisible by token_block_size"
    assert hidden_dim % group_size == 0, "hidden_dim must be divisible by group_size"

    num_token_blocks = chunk_tokens // token_block_size
    num_dim_blocks = hidden_dim // group_size
    if outlier_block_k <= 0:
        return torch.zeros((num_token_blocks, num_dim_blocks), dtype=torch.bool, device=tensor.device)
    if outlier_block_k >= num_dim_blocks:
        return torch.ones((num_token_blocks, num_dim_blocks), dtype=torch.bool, device=tensor.device)

    mse_int2 = _block_asym_inner_group_quant_mse(
        tensor,
        group_size=group_size,
        token_block_size=token_block_size,
        inner_group_size=int2_inner_group_size,
        num_bits=2,
    )
    mse_int4 = _block_asym_inner_group_quant_mse(
        tensor,
        group_size=group_size,
        token_block_size=token_block_size,
        inner_group_size=int4_inner_group_size,
        num_bits=4,
    )
    gain = mse_int2 - mse_int4
    _, topk_indices = torch.topk(gain, outlier_block_k, dim=1)

    block_mask = torch.zeros((num_token_blocks, num_dim_blocks), dtype=torch.bool, device=tensor.device)
    block_mask.scatter_(1, topk_indices, True)
    return block_mask


def _select_dense_outlier_blocks_wkv_mse(
    tensor: torch.Tensor,
    layer_idx: int,
    group_size: int,
    token_block_size: int,
    outlier_block_k: int,
    int2_inner_group_size: int,
    sensitivity: torch.Tensor,
) -> torch.Tensor:
    chunk_tokens, hidden_dim = tensor.shape
    assert chunk_tokens % token_block_size == 0, "chunk_tokens must be divisible by token_block_size"
    assert hidden_dim % group_size == 0, "hidden_dim must be divisible by group_size"

    num_token_blocks = chunk_tokens // token_block_size
    num_dim_blocks = hidden_dim // group_size
    if outlier_block_k <= 0:
        return torch.zeros((num_token_blocks, num_dim_blocks), dtype=torch.bool, device=tensor.device)
    if outlier_block_k >= num_dim_blocks:
        return torch.ones((num_token_blocks, num_dim_blocks), dtype=torch.bool, device=tensor.device)
    if layer_idx < 0 or layer_idx >= sensitivity.size(0):
        raise ValueError(
            f"[HSOffload] layer_idx={layer_idx} is out of bounds for WKV sensitivity with "
            f"num_layers={sensitivity.size(0)}."
        )
    if sensitivity.size(1) != num_dim_blocks:
        raise ValueError(
            f"[HSOffload] WKV sensitivity dim-block mismatch: expected {num_dim_blocks}, got {sensitivity.size(1)}."
        )

    mse_int2 = _block_asym_inner_group_quant_mse(
        tensor,
        group_size=group_size,
        token_block_size=token_block_size,
        inner_group_size=int2_inner_group_size,
        num_bits=2,
    )
    score = mse_int2 * sensitivity[layer_idx].view(1, num_dim_blocks)
    _, topk_indices = torch.topk(score, outlier_block_k, dim=1)

    block_mask = torch.zeros((num_token_blocks, num_dim_blocks), dtype=torch.bool, device=tensor.device)
    block_mask.scatter_(1, topk_indices, True)
    return block_mask


def _select_dense_outlier_blocks_wkv_gain(
    tensor: torch.Tensor,
    layer_idx: int,
    group_size: int,
    token_block_size: int,
    outlier_block_k: int,
    int2_inner_group_size: int,
    int4_inner_group_size: int,
    sensitivity: torch.Tensor,
) -> torch.Tensor:
    chunk_tokens, hidden_dim = tensor.shape
    assert chunk_tokens % token_block_size == 0, "chunk_tokens must be divisible by token_block_size"
    assert hidden_dim % group_size == 0, "hidden_dim must be divisible by group_size"

    num_token_blocks = chunk_tokens // token_block_size
    num_dim_blocks = hidden_dim // group_size
    if outlier_block_k <= 0:
        return torch.zeros((num_token_blocks, num_dim_blocks), dtype=torch.bool, device=tensor.device)
    if outlier_block_k >= num_dim_blocks:
        return torch.ones((num_token_blocks, num_dim_blocks), dtype=torch.bool, device=tensor.device)
    if layer_idx < 0 or layer_idx >= sensitivity.size(0):
        raise ValueError(
            f"[HSOffload] layer_idx={layer_idx} is out of bounds for WKV sensitivity with "
            f"num_layers={sensitivity.size(0)}."
        )
    if sensitivity.size(1) != num_dim_blocks:
        raise ValueError(
            f"[HSOffload] WKV sensitivity dim-block mismatch: expected {num_dim_blocks}, got {sensitivity.size(1)}."
        )

    mse_int2 = _block_asym_inner_group_quant_mse(
        tensor,
        group_size=group_size,
        token_block_size=token_block_size,
        inner_group_size=int2_inner_group_size,
        num_bits=2,
    )
    mse_int4 = _block_asym_inner_group_quant_mse(
        tensor,
        group_size=group_size,
        token_block_size=token_block_size,
        inner_group_size=int4_inner_group_size,
        num_bits=4,
    )
    gain = (mse_int2 - mse_int4).clamp(min=0)
    score = gain * sensitivity[layer_idx].view(1, num_dim_blocks)
    _, topk_indices = torch.topk(score, outlier_block_k, dim=1)

    block_mask = torch.zeros((num_token_blocks, num_dim_blocks), dtype=torch.bool, device=tensor.device)
    block_mask.scatter_(1, topk_indices, True)
    return block_mask


MULTI_LAYER_NLERP_CODEC_NAME = "multi_layer_nlerp"
ML_NLERP_PAYLOAD_MAGIC = 0x504C4E4D  # "MNLP" in little-endian byte order.
ML_NLERP_PAYLOAD_VERSION = 1
ML_NLERP_HEADER_INT32S = 24
ML_NLERP_HEADER_BYTES = ML_NLERP_HEADER_INT32S * 4
ML_NLERP_KIND_EXACT_FP16 = 0
ML_NLERP_KIND_LEADER = 1
ML_NLERP_KIND_FOLLOWER = 2


@dataclass(frozen=True)
class MultiLayerNLERPPayloadMeta:
    kind: int
    layer_idx: int
    group_start: int
    group_end_exclusive: int
    leader_layer_idx: int
    token_count: int
    hidden_dim: int
    norm_offset: int
    norm_bytes: int
    direction_offset: int
    direction_bytes: int
    fp16_offset: int
    fp16_bytes: int
    total_bytes: int

    def to_dict(self) -> Dict[str, int]:
        return {
            "codec_name": MULTI_LAYER_NLERP_CODEC_NAME,
            "kind": int(self.kind),
            "layer_idx": int(self.layer_idx),
            "group_start": int(self.group_start),
            "group_end_exclusive": int(self.group_end_exclusive),
            "leader_layer_idx": int(self.leader_layer_idx),
            "token_count": int(self.token_count),
            "hidden_dim": int(self.hidden_dim),
            "norm_offset": int(self.norm_offset),
            "norm_bytes": int(self.norm_bytes),
            "direction_offset": int(self.direction_offset),
            "direction_bytes": int(self.direction_bytes),
            "fp16_offset": int(self.fp16_offset),
            "fp16_bytes": int(self.fp16_bytes),
            "total_bytes": int(self.total_bytes),
        }


def build_nlerp_payload_header(meta: MultiLayerNLERPPayloadMeta, device) -> torch.Tensor:
    header = torch.tensor(
        [
            ML_NLERP_PAYLOAD_MAGIC,
            ML_NLERP_PAYLOAD_VERSION,
            int(meta.kind),
            int(meta.layer_idx),
            int(meta.group_start),
            int(meta.group_end_exclusive),
            int(meta.leader_layer_idx),
            int(meta.token_count),
            int(meta.hidden_dim),
            int(meta.norm_offset),
            int(meta.norm_bytes),
            int(meta.direction_offset),
            int(meta.direction_bytes),
            int(meta.fp16_offset),
            int(meta.fp16_bytes),
            int(meta.total_bytes),
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ],
        dtype=torch.int32,
        device=device,
    )
    return header.view(torch.uint8)


def parse_nlerp_payload_metadata(payload: torch.Tensor) -> MultiLayerNLERPPayloadMeta:
    if payload is None:
        raise ValueError("[MultiLayerNLERP] Cannot parse metadata from a missing payload.")
    if payload.dtype != torch.uint8:
        raise TypeError(f"[MultiLayerNLERP] Payload must be uint8, got {payload.dtype}.")
    if int(payload.numel()) < ML_NLERP_HEADER_BYTES:
        raise ValueError(
            f"[MultiLayerNLERP] Payload is too small for header: {payload.numel()} < {ML_NLERP_HEADER_BYTES}."
        )

    header = payload[:ML_NLERP_HEADER_BYTES].contiguous().view(torch.int32).detach().cpu().tolist()
    if int(header[0]) != ML_NLERP_PAYLOAD_MAGIC:
        raise ValueError(
            f"[MultiLayerNLERP] Bad payload magic: {int(header[0])} != {ML_NLERP_PAYLOAD_MAGIC}."
        )
    if int(header[1]) != ML_NLERP_PAYLOAD_VERSION:
        raise ValueError(f"[MultiLayerNLERP] Unsupported payload version: {int(header[1])}.")

    total_bytes = int(header[15])
    if total_bytes > int(payload.numel()):
        raise ValueError(
            f"[MultiLayerNLERP] Payload metadata total_bytes={total_bytes} exceeds payload length={payload.numel()}."
        )

    return MultiLayerNLERPPayloadMeta(
        kind=int(header[2]),
        layer_idx=int(header[3]),
        group_start=int(header[4]),
        group_end_exclusive=int(header[5]),
        leader_layer_idx=int(header[6]),
        token_count=int(header[7]),
        hidden_dim=int(header[8]),
        norm_offset=int(header[9]),
        norm_bytes=int(header[10]),
        direction_offset=int(header[11]),
        direction_bytes=int(header[12]),
        fp16_offset=int(header[13]),
        fp16_bytes=int(header[14]),
        total_bytes=total_bytes,
    )


class MultiLayerNLERPCodec(Codec):
    def __init__(
        self,
        hidden_dim: int,
        chunk_tokens: int,
        num_layers: int,
        layer_group_size: int = 4,
        prefix_layers: int = 0,
        eps: float = 1e-6,
    ):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        self.codec_name = MULTI_LAYER_NLERP_CODEC_NAME
        self.layer_group_size = int(layer_group_size)
        self.prefix_layers = int(prefix_layers)
        self.eps = float(eps)
        if self.num_layers is None or int(self.num_layers) <= 0:
            raise ValueError("[MultiLayerNLERP] num_layers must be a positive integer.")
        if self.layer_group_size <= 0:
            raise ValueError(f"[MultiLayerNLERP] layer_group_size must be positive, got {layer_group_size}.")
        if self.prefix_layers < 0:
            raise ValueError(f"[MultiLayerNLERP] prefix_layers must be non-negative, got {prefix_layers}.")
        if self.prefix_layers > int(self.num_layers):
            raise ValueError(
                f"[MultiLayerNLERP] prefix_layers={self.prefix_layers} exceeds num_layers={self.num_layers}."
            )

    def _validate_layer_idx(self, layer_idx: int) -> int:
        layer_idx = int(layer_idx)
        if layer_idx < 0 or layer_idx >= int(self.num_layers):
            raise ValueError(f"[MultiLayerNLERP] layer_idx out of range: {layer_idx} for num_layers={self.num_layers}.")
        return layer_idx

    def _shape_check(self, chunk: torch.Tensor, layer_idx: int) -> torch.Tensor:
        if chunk.dim() != 2:
            raise ValueError(
                f"[MultiLayerNLERP] Expected chunk [tokens, hidden] for layer {layer_idx}, got {tuple(chunk.shape)}."
            )
        if int(chunk.size(1)) != int(self.hidden_dim):
            raise ValueError(
                f"[MultiLayerNLERP] Hidden dim mismatch for layer {layer_idx}: "
                f"expected {self.hidden_dim}, got {chunk.size(1)}."
            )
        return chunk.contiguous().to(dtype=torch.float16)

    def is_exact_layer(self, layer_idx: int) -> bool:
        layer_idx = self._validate_layer_idx(layer_idx)
        return layer_idx < self.prefix_layers

    def group_start(self, layer_idx: int) -> int:
        layer_idx = self._validate_layer_idx(layer_idx)
        if self.is_exact_layer(layer_idx):
            return layer_idx
        relative = layer_idx - self.prefix_layers
        return self.prefix_layers + (relative // self.layer_group_size) * self.layer_group_size

    def group_layers(self, layer_idx: int) -> Tuple[int, ...]:
        layer_idx = self._validate_layer_idx(layer_idx)
        start = self.group_start(layer_idx)
        if self.is_exact_layer(layer_idx):
            return (layer_idx,)
        end = min(int(self.num_layers), start + self.layer_group_size)
        return tuple(range(start, end))

    def group_leader_layer(self, layer_idx: int) -> int:
        return self.group_start(layer_idx)

    @staticmethod
    def payload_metadata(payload: torch.Tensor) -> MultiLayerNLERPPayloadMeta:
        return parse_nlerp_payload_metadata(payload)

    def _build_meta(
        self,
        *,
        kind: int,
        layer_idx: int,
        token_count: int,
        norm_offset: int = 0,
        norm_bytes: int = 0,
        direction_offset: int = 0,
        direction_bytes: int = 0,
        fp16_offset: int = 0,
        fp16_bytes: int = 0,
        total_bytes: int = 0,
    ) -> MultiLayerNLERPPayloadMeta:
        layer_idx = self._validate_layer_idx(layer_idx)
        group_layers = self.group_layers(layer_idx)
        return MultiLayerNLERPPayloadMeta(
            kind=int(kind),
            layer_idx=int(layer_idx),
            group_start=int(group_layers[0]),
            group_end_exclusive=int(group_layers[-1] + 1),
            leader_layer_idx=int(self.group_leader_layer(layer_idx)),
            token_count=int(token_count),
            hidden_dim=int(self.hidden_dim),
            norm_offset=int(norm_offset),
            norm_bytes=int(norm_bytes),
            direction_offset=int(direction_offset),
            direction_bytes=int(direction_bytes),
            fp16_offset=int(fp16_offset),
            fp16_bytes=int(fp16_bytes),
            total_bytes=int(total_bytes),
        )

    def _pack_payload(self, meta: MultiLayerNLERPPayloadMeta, parts: Tuple[torch.Tensor, ...]) -> EncodedChunk:
        if not parts:
            raise ValueError("[MultiLayerNLERP] Payload must include at least one byte segment after the header.")
        header = build_nlerp_payload_header(meta, device=parts[0].device)
        payload = torch.cat((header, *parts), dim=0).contiguous()
        return EncodedChunk(payload=payload, actual_bytes=int(payload.numel()), anchor=None, codec_metadata=meta.to_dict())

    def _encode_exact(self, chunk: torch.Tensor, layer_idx: int) -> EncodedChunk:
        token_count = int(chunk.size(0))
        fp16_bytes = chunk.contiguous().view(torch.uint8).reshape(-1)
        fp16_offset = ML_NLERP_HEADER_BYTES
        total_bytes = fp16_offset + int(fp16_bytes.numel())
        meta = self._build_meta(
            kind=ML_NLERP_KIND_EXACT_FP16,
            layer_idx=layer_idx,
            token_count=token_count,
            fp16_offset=fp16_offset,
            fp16_bytes=int(fp16_bytes.numel()),
            total_bytes=total_bytes,
        )
        return self._pack_payload(meta, (fp16_bytes,))

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int, **kwargs) -> EncodedChunk:
        del global_block_id, kwargs
        layer_idx = self._validate_layer_idx(layer_idx)
        chunk = self._shape_check(chunk_to_compress, layer_idx)
        if not self.is_exact_layer(layer_idx):
            raise RuntimeError(
                "[MultiLayerNLERP] HSHiddenStore must call encode_layer_group for grouped NLERP layers."
            )
        return self._encode_exact(chunk, layer_idx)

    def encode_layer_group(
        self,
        chunks_by_layer: Dict[int, torch.Tensor],
        global_block_id: Optional[int] = None,
    ) -> Dict[int, EncodedChunk]:
        del global_block_id
        if not chunks_by_layer:
            raise ValueError("[MultiLayerNLERP] encode_layer_group requires at least one layer chunk.")
        layers = tuple(sorted(int(layer) for layer in chunks_by_layer.keys()))
        expected_layers = self.group_layers(layers[0])
        if layers != expected_layers:
            raise ValueError(
                f"[MultiLayerNLERP] encode_layer_group got layers={layers}, expected full group={expected_layers}."
            )
        if any(self.is_exact_layer(layer) for layer in layers):
            raise ValueError(f"[MultiLayerNLERP] Exact prefix layers must use encode(), got group={layers}.")

        chunks = {layer: self._shape_check(chunks_by_layer[layer], layer) for layer in layers}
        shapes = {tuple(chunk.shape) for chunk in chunks.values()}
        if len(shapes) != 1:
            raise ValueError(f"[MultiLayerNLERP] Group chunks must have identical shape, got {sorted(shapes)}.")

        token_count = int(next(iter(chunks.values())).size(0))
        dirs = [
            torch.nn.functional.normalize(chunk.to(torch.float32), p=2, dim=-1, eps=self.eps)
            for chunk in chunks.values()
        ]
        shared = torch.nn.functional.normalize(sum(dirs) / len(dirs), p=2, dim=-1, eps=self.eps).to(torch.float16).contiguous()
        shared_bytes = shared.view(torch.uint8).reshape(-1)
        leader = int(expected_layers[0])

        encoded_by_layer: Dict[int, EncodedChunk] = {}
        for layer in layers:
            chunk = chunks[layer]
            norm = torch.linalg.vector_norm(chunk.to(torch.float32), ord=2, dim=-1).to(torch.float16).contiguous()
            norm_bytes = norm.view(torch.uint8).reshape(-1)
            norm_offset = ML_NLERP_HEADER_BYTES
            if int(layer) == leader:
                direction_offset = norm_offset + int(norm_bytes.numel())
                total_bytes = direction_offset + int(shared_bytes.numel())
                meta = self._build_meta(
                    kind=ML_NLERP_KIND_LEADER,
                    layer_idx=layer,
                    token_count=token_count,
                    norm_offset=norm_offset,
                    norm_bytes=int(norm_bytes.numel()),
                    direction_offset=direction_offset,
                    direction_bytes=int(shared_bytes.numel()),
                    total_bytes=total_bytes,
                )
                encoded_by_layer[layer] = self._pack_payload(meta, (norm_bytes, shared_bytes))
            else:
                total_bytes = norm_offset + int(norm_bytes.numel())
                meta = self._build_meta(
                    kind=ML_NLERP_KIND_FOLLOWER,
                    layer_idx=layer,
                    token_count=token_count,
                    norm_offset=norm_offset,
                    norm_bytes=int(norm_bytes.numel()),
                    total_bytes=total_bytes,
                )
                encoded_by_layer[layer] = self._pack_payload(meta, (norm_bytes,))
        return encoded_by_layer

    @staticmethod
    def _read_fp16_slice(payload: torch.Tensor, offset: int, nbytes: int, shape: Tuple[int, ...]) -> torch.Tensor:
        start = int(offset)
        end = start + int(nbytes)
        if start < 0 or end > int(payload.numel()):
            raise ValueError("[MultiLayerNLERP] Payload offsets exceed compressed payload length.")
        return payload[start:end].contiguous().view(torch.float16).reshape(*shape)

    def _decode_direction_from_payload(self, payload: torch.Tensor, expected: MultiLayerNLERPPayloadMeta) -> torch.Tensor:
        leader_meta = parse_nlerp_payload_metadata(payload)
        if int(leader_meta.kind) != ML_NLERP_KIND_LEADER:
            raise ValueError(
                f"[MultiLayerNLERP] Follower anchor must be a leader payload, got kind={leader_meta.kind}."
            )
        if int(leader_meta.leader_layer_idx) != int(expected.leader_layer_idx):
            raise ValueError(
                f"[MultiLayerNLERP] Anchor leader mismatch: payload leader {leader_meta.leader_layer_idx}, "
                f"expected {expected.leader_layer_idx}."
            )
        if int(leader_meta.token_count) != int(expected.token_count) or int(leader_meta.hidden_dim) != int(expected.hidden_dim):
            raise ValueError("[MultiLayerNLERP] Anchor direction shape does not match follower metadata.")
        return self._read_fp16_slice(
            payload,
            leader_meta.direction_offset,
            leader_meta.direction_bytes,
            (leader_meta.token_count, leader_meta.hidden_dim),
        )

    def decode(
        self,
        compressed: torch.Tensor,
        anchor: Optional[torch.Tensor],
        layer_idx: int,
        global_block_id: int,
    ) -> torch.Tensor:
        del global_block_id
        meta = parse_nlerp_payload_metadata(compressed)
        if int(meta.layer_idx) != int(layer_idx):
            raise ValueError(
                f"[MultiLayerNLERP] Decode layer mismatch: payload layer {meta.layer_idx}, requested {layer_idx}."
            )
        if int(meta.hidden_dim) != int(self.hidden_dim):
            raise ValueError(
                f"[MultiLayerNLERP] Decode hidden dim mismatch: payload {meta.hidden_dim}, codec {self.hidden_dim}."
            )

        if int(meta.kind) == ML_NLERP_KIND_EXACT_FP16:
            return self._read_fp16_slice(
                compressed,
                meta.fp16_offset,
                meta.fp16_bytes,
                (meta.token_count, meta.hidden_dim),
            ).contiguous()

        norm = self._read_fp16_slice(compressed, meta.norm_offset, meta.norm_bytes, (meta.token_count,))
        if int(meta.kind) == ML_NLERP_KIND_LEADER:
            direction = self._read_fp16_slice(
                compressed,
                meta.direction_offset,
                meta.direction_bytes,
                (meta.token_count, meta.hidden_dim),
            )
        elif int(meta.kind) == ML_NLERP_KIND_FOLLOWER:
            if anchor is None:
                raise ValueError(
                    f"[MultiLayerNLERP] Decode for follower layer {layer_idx} requires leader payload anchor."
                )
            if anchor.dtype == torch.uint8:
                direction = self._decode_direction_from_payload(anchor, meta)
            else:
                direction = anchor.to(device=compressed.device, dtype=torch.float16)
                if direction.dim() != 2 or tuple(direction.shape) != (meta.token_count, meta.hidden_dim):
                    raise ValueError(
                        "[MultiLayerNLERP] Anchor direction shape mismatch: "
                        f"expected {(meta.token_count, meta.hidden_dim)}, got {tuple(direction.shape)}."
                    )
        else:
            raise ValueError(f"[MultiLayerNLERP] Unsupported payload kind: {meta.kind}.")

        return (norm.to(torch.float32)[:, None] * direction.to(torch.float32)).to(torch.float16).contiguous()


ADAPTIVE_SHARED_HIDDEN_INT4_CODEC_NAME = "adaptive_shared_hidden_int4"


class AdaptiveSharedHiddenInt4Codec(Codec):
    """Policy-only facade for the canonical static GPU ASH layout.

    adaptive_shared_hidden_int4 no longer owns byte payload headers, leader
    chunks, or follower references. HSHiddenStore writes raw hidden blocks
    directly into ASHStaticLayout tensors and staging decodes from that layout.
    """

    def __init__(
        self,
        hidden_dim: int,
        chunk_tokens: int,
        num_layers: int,
        prefix_layers: int = 4,
        base_group_size: int = 4,
        split_group_size: int = 2,
        split_topk: int = 2,
        quant_group_size: int = 64,
        prefix_fp16: bool = False,
        direction_fp16: bool = False,
        eps: float = 1e-6,
    ):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        self.codec_name = ADAPTIVE_SHARED_HIDDEN_INT4_CODEC_NAME
        self.prefix_layers = int(prefix_layers)
        self.base_group_size = int(base_group_size)
        self.split_group_size = int(split_group_size)
        self.split_topk = int(split_topk)
        self.quant_group_size = int(quant_group_size)
        self.prefix_fp16 = bool(prefix_fp16)
        self.direction_fp16 = bool(direction_fp16)
        self.eps = float(eps)
        if self.num_layers is None or int(self.num_layers) <= 0:
            raise ValueError("[AdaptiveSharedHiddenInt4] num_layers must be a positive integer.")
        if self.prefix_layers < 0:
            raise ValueError(f"[AdaptiveSharedHiddenInt4] prefix_layers must be non-negative, got {prefix_layers}.")
        if self.prefix_layers > int(self.num_layers):
            raise ValueError(
                f"[AdaptiveSharedHiddenInt4] prefix_layers={self.prefix_layers} exceeds num_layers={self.num_layers}."
            )
        if self.base_group_size <= 0:
            raise ValueError(f"[AdaptiveSharedHiddenInt4] base_group_size must be positive, got {base_group_size}.")
        if self.split_group_size <= 0:
            raise ValueError(f"[AdaptiveSharedHiddenInt4] split_group_size must be positive, got {split_group_size}.")
        if self.split_group_size > self.base_group_size:
            raise ValueError(
                "[AdaptiveSharedHiddenInt4] split_group_size must be <= base_group_size, "
                f"got split_group_size={split_group_size}, base_group_size={base_group_size}."
            )
        if self.split_topk < 0:
            raise ValueError(f"[AdaptiveSharedHiddenInt4] split_topk must be non-negative, got {split_topk}.")
        if self.quant_group_size <= 0:
            raise ValueError(f"[AdaptiveSharedHiddenInt4] quant_group_size must be positive, got {quant_group_size}.")
        if int(self.hidden_dim) % int(self.quant_group_size) != 0:
            raise ValueError(
                "[AdaptiveSharedHiddenInt4] hidden_dim must be divisible by quant_group_size: "
                f"{self.hidden_dim} % {self.quant_group_size} != 0."
            )
        if int(self.hidden_dim) % 2 != 0:
            raise ValueError("[AdaptiveSharedHiddenInt4] hidden_dim must be even for INT4 packing.")
        self.reset_profile_counters()

    def reset_profile_counters(self):
        self._ash_static_blocks_encoded = 0.0
        self._ash_static_prefix_blocks_encoded = 0.0
        self._ash_static_normal_groups_encoded = 0.0
        self._ash_static_split_groups_encoded = 0.0
        self._ash_static_decode_layer_calls = 0.0
        self._ash_static_decode_all_layers_calls = 0.0
        self._ash_static_storage_bytes = 0.0
        self._ash_static_input_hidden_bytes = 0.0
        self._ash_static_compare_count = 0.0
        self._ash_static_compare_failures = 0.0
        self._ash_static_compare_max_abs = 0.0
        self._ash_static_compare_rel_l2 = 0.0

    def reset(self):
        super().reset()
        self.reset_profile_counters()

    def _validate_layer_idx(self, layer_idx: int) -> int:
        layer_idx = int(layer_idx)
        if layer_idx < 0 or layer_idx >= int(self.num_layers):
            raise ValueError(
                f"[AdaptiveSharedHiddenInt4] layer_idx out of range: {layer_idx} for num_layers={self.num_layers}."
            )
        return layer_idx

    def is_prefix_layer(self, layer_idx: int) -> bool:
        layer_idx = self._validate_layer_idx(layer_idx)
        return layer_idx < self.prefix_layers

    def base_group_starts(self) -> Tuple[int, ...]:
        if self.prefix_layers >= int(self.num_layers):
            return tuple()
        return tuple(range(self.prefix_layers, int(self.num_layers), self.base_group_size))

    def base_group_start(self, layer_idx: int) -> int:
        layer_idx = self._validate_layer_idx(layer_idx)
        if self.is_prefix_layer(layer_idx):
            return layer_idx
        relative = layer_idx - self.prefix_layers
        return self.prefix_layers + (relative // self.base_group_size) * self.base_group_size

    def base_group_layers(self, layer_idx: int) -> Tuple[int, ...]:
        layer_idx = self._validate_layer_idx(layer_idx)
        if self.is_prefix_layer(layer_idx):
            return (layer_idx,)
        return self.base_group_layers_from_start(self.base_group_start(layer_idx))

    def base_group_layers_from_start(self, group_start: int) -> Tuple[int, ...]:
        group_start = int(group_start)
        if group_start < self.prefix_layers or group_start >= int(self.num_layers):
            raise ValueError(f"[AdaptiveSharedHiddenInt4] Invalid base group start: {group_start}.")
        group_end = min(int(self.num_layers), group_start + self.base_group_size)
        return tuple(range(group_start, group_end))

    def split_candidate_layers_for_base(self, group_start: int) -> Tuple[Tuple[int, ...], ...]:
        base_layers = self.base_group_layers_from_start(group_start)
        candidates = []
        for split_start in range(base_layers[0], base_layers[-1] + 1, self.split_group_size):
            split_end = min(base_layers[-1] + 1, split_start + self.split_group_size)
            candidates.append(tuple(range(split_start, split_end)))
        return tuple(candidates)

    def record_ash_static_block_metrics(self, metrics: Dict[str, float]) -> None:
        self._ash_static_blocks_encoded += float(metrics.get("ash_static_blocks_encoded", 0.0))
        self._ash_static_prefix_blocks_encoded += float(metrics.get("ash_static_prefix_blocks_encoded", 0.0))
        self._ash_static_normal_groups_encoded += float(metrics.get("ash_static_normal_groups_encoded", 0.0))
        self._ash_static_split_groups_encoded += float(metrics.get("ash_static_split_groups_encoded", 0.0))

    def record_ash_static_storage(self, *, storage_bytes: int, input_hidden_bytes: int) -> None:
        self._ash_static_storage_bytes = float(int(storage_bytes))
        self._ash_static_input_hidden_bytes = float(int(input_hidden_bytes))

    def record_ash_static_decode_layer(self) -> None:
        self._ash_static_decode_layer_calls += 1.0

    def record_ash_static_decode_all_layers(self) -> None:
        self._ash_static_decode_all_layers_calls += 1.0

    def record_ash_static_compare(self, *, max_abs: float, rel_l2: float, failed: bool = False) -> None:
        self._ash_static_compare_count += 1.0
        if bool(failed):
            self._ash_static_compare_failures += 1.0
        self._ash_static_compare_max_abs = max(self._ash_static_compare_max_abs, float(max_abs))
        self._ash_static_compare_rel_l2 = max(self._ash_static_compare_rel_l2, float(rel_l2))

    def compression_profile_summary(self) -> Dict[str, float]:
        ratio = (
            float(self._ash_static_input_hidden_bytes) / float(self._ash_static_storage_bytes)
            if self._ash_static_storage_bytes > 0.0
            else 0.0
        )
        return {
            "ash_static_blocks_encoded": float(self._ash_static_blocks_encoded),
            "ash_static_prefix_blocks_encoded": float(self._ash_static_prefix_blocks_encoded),
            "ash_static_normal_groups_encoded": float(self._ash_static_normal_groups_encoded),
            "ash_static_split_groups_encoded": float(self._ash_static_split_groups_encoded),
            "ash_static_decode_layer_calls": float(self._ash_static_decode_layer_calls),
            "ash_static_decode_all_layers_calls": float(self._ash_static_decode_all_layers_calls),
            "ash_static_storage_bytes": float(self._ash_static_storage_bytes),
            "ash_static_input_hidden_bytes": float(self._ash_static_input_hidden_bytes),
            "ash_static_compression_ratio": float(ratio),
            "ash_static_compare_count": float(self._ash_static_compare_count),
            "ash_static_compare_failures": float(self._ash_static_compare_failures),
            "ash_static_compare_max_abs": float(self._ash_static_compare_max_abs),
            "ash_static_compare_rel_l2": float(self._ash_static_compare_rel_l2),
        }

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int, **kwargs) -> EncodedChunk:
        del chunk_to_compress, layer_idx, global_block_id, kwargs
        raise RuntimeError(
            "[AdaptiveSharedHiddenInt4] legacy byte-payload encode has been removed. "
            "Use HSHiddenStore native ASH static encode/update APIs."
        )

    def decode(
        self,
        compressed: torch.Tensor,
        anchor: Optional[torch.Tensor],
        layer_idx: int,
        global_block_id: int,
    ) -> torch.Tensor:
        del compressed, anchor, layer_idx, global_block_id
        raise RuntimeError(
            "[AdaptiveSharedHiddenInt4] legacy byte-payload decode has been removed. "
            "Use ash_static_decode_layer/all_layers on ASHStaticLayout."
        )


class QBIInt4Codec(Codec):
    """Policy/profiling facade for the static Quantized Boundary Interpolation cache."""

    def __init__(
        self,
        hidden_dim: int,
        chunk_tokens: int,
        num_layers: int,
        layer_group_size: int = 4,
        quant_group_size: int = 64,
        eps: float = 1e-6,
        stride: Optional[int] = None,
    ):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        self.codec_name = QBI_CODEC_NAME
        self.prefix_layers = min(QBI_PREFIX_LAYERS, int(num_layers))
        self.stride = int(layer_group_size if stride is None else stride)
        self.layer_group_size = self.stride
        self.quant_group_size = int(quant_group_size)
        self.eps = float(eps)
        if int(num_layers) <= 0:
            raise ValueError("[QBI] num_layers must be positive.")
        if self.stride <= 0:
            raise ValueError(f"[QBI] stride must be positive, got {self.stride}.")
        if self.quant_group_size <= 0:
            raise ValueError(f"[QBI] quant_group_size must be positive, got {quant_group_size}.")
        if int(hidden_dim) % 2 != 0 or int(hidden_dim) % self.quant_group_size != 0:
            raise ValueError(
                "[QBI] hidden_dim must be even and divisible by quant_group_size: "
                f"hidden_dim={hidden_dim}, quant_group_size={quant_group_size}."
            )
        self.reset_profile_counters()

    def reset_profile_counters(self):
        self._qbi_blocks_encoded = 0.0
        self._qbi_anchors_encoded = 0.0
        self._qbi_prefix_anchors_encoded = 0.0
        self._qbi_boundary_groups_encoded = 0.0
        self._qbi_segments_encoded = 0.0
        anchor_layer_ids = self._qbi_profile_anchor_layer_ids()
        self._qbi_anchor_count = float(len(anchor_layer_ids))
        self._qbi_segment_count = float(len(qbi_segment_pairs(anchor_layer_ids)))
        self._qbi_decode_layer_calls = 0.0
        self._qbi_decode_all_layers_calls = 0.0
        self._qbi_storage_bytes = 0.0
        self._qbi_tail_storage_bytes = 0.0
        self._qbi_total_storage_bytes = 0.0
        self._qbi_allocated_storage_bytes = 0.0
        self._qbi_input_hidden_bytes = 0.0
        self._qbi_anchor_quant_compare_count = 0.0
        self._qbi_anchor_quant_error_sq = 0.0
        self._qbi_anchor_quant_reference_sq = 0.0
        self._qbi_anchor_quant_max_abs = 0.0
        self._qbi_total_compare_count = 0.0
        self._qbi_total_error_sq = 0.0
        self._qbi_total_reference_sq = 0.0
        self._qbi_total_max_abs = 0.0
        self._qbi_per_layer_compare: Dict[int, Dict[str, float]] = {}
        self._qbi_adjacent_layer_cosine: Dict[Tuple[int, int], Dict[str, float]] = {}

    def reset(self):
        super().reset()
        self.reset_profile_counters()

    def record_qbi_block_metrics(self, metrics: Dict[str, float]) -> None:
        self._qbi_blocks_encoded += float(metrics.get("qbi_blocks_encoded", 0.0))
        self._qbi_anchors_encoded += float(metrics.get("qbi_anchors_encoded", 0.0))
        self._qbi_prefix_anchors_encoded += float(metrics.get("qbi_prefix_anchors_encoded", 0.0))
        self._qbi_boundary_groups_encoded += float(metrics.get("qbi_boundary_groups_encoded", 0.0))
        self._qbi_segments_encoded += float(metrics.get("qbi_segments_encoded", 0.0))
        if "qbi_anchor_count" in metrics:
            self._qbi_anchor_count = float(metrics["qbi_anchor_count"])
        if "qbi_segment_count" in metrics:
            self._qbi_segment_count = float(metrics["qbi_segment_count"])

    def record_qbi_compare(self, metrics: Dict[str, float]) -> None:
        self._qbi_anchor_quant_compare_count += float(metrics.get("qbi_anchor_quant_compare_count", 0.0))
        self._qbi_anchor_quant_error_sq += float(metrics.get("qbi_anchor_quant_error_sq", 0.0))
        self._qbi_anchor_quant_reference_sq += float(metrics.get("qbi_anchor_quant_reference_sq", 0.0))
        self._qbi_anchor_quant_max_abs = max(
            self._qbi_anchor_quant_max_abs,
            float(metrics.get("qbi_anchor_quant_max_abs", 0.0)),
        )
        self._qbi_total_compare_count += float(metrics.get("qbi_total_compare_count", 0.0))
        self._qbi_total_error_sq += float(metrics.get("qbi_total_error_sq", 0.0))
        self._qbi_total_reference_sq += float(metrics.get("qbi_total_reference_sq", 0.0))
        self._qbi_total_max_abs = max(
            self._qbi_total_max_abs,
            float(metrics.get("qbi_total_max_abs", 0.0)),
        )

        for key, value in metrics.items():
            if not key.startswith("qbi_layer_"):
                continue
            layer_and_metric = key[len("qbi_layer_"):]
            layer_text, separator, metric_name = layer_and_metric.partition("_")
            if not separator:
                continue
            try:
                layer_id = int(layer_text)
            except ValueError:
                continue
            layer_stats = self._qbi_per_layer_compare.setdefault(layer_id, {})
            if metric_name.endswith("_max_abs"):
                layer_stats[metric_name] = max(layer_stats.get(metric_name, 0.0), float(value))
            else:
                layer_stats[metric_name] = layer_stats.get(metric_name, 0.0) + float(value)
        _record_adjacent_layer_cosine_metrics(metrics, "qbi", self._qbi_adjacent_layer_cosine)



    def record_qbi_storage(
        self,
        *,
        storage_bytes: int,
        input_hidden_bytes: int,
        tail_storage_bytes: int = 0,
        allocated_storage_bytes: int = 0,
    ) -> None:
        self._qbi_storage_bytes = float(storage_bytes)
        self._qbi_tail_storage_bytes = float(tail_storage_bytes)
        self._qbi_total_storage_bytes = float(int(storage_bytes) + int(tail_storage_bytes))
        self._qbi_allocated_storage_bytes = float(allocated_storage_bytes)
        self._qbi_input_hidden_bytes = float(input_hidden_bytes)

    def record_qbi_decode_layer(self) -> None:
        self._qbi_decode_layer_calls += 1.0

    def record_qbi_decode_all_layers(self) -> None:
        self._qbi_decode_all_layers_calls += 1.0

    def _qbi_profile_anchor_layer_ids(self) -> Tuple[int, ...]:
        return qbi_anchor_layer_ids(int(self.num_layers), int(self.prefix_layers), int(self.stride))

    def _qbi_segment_specs(self) -> str:
        return qbi_segment_specs(self._qbi_profile_anchor_layer_ids())

    def _qbi_per_layer_profile_summary(self) -> Dict[str, float]:
        summary: Dict[str, float] = {}
        for layer_id in sorted(self._qbi_per_layer_compare):
            stats = self._qbi_per_layer_compare[layer_id]
            for kind in ("anchor_quant", "total"):
                compare_count = float(stats.get(f"{kind}_compare_count", 0.0))
                if compare_count <= 0.0:
                    continue
                error_sq = float(stats.get(f"{kind}_error_sq", 0.0))
                reference_sq = float(stats.get(f"{kind}_reference_sq", 0.0))
                rel_l2 = (error_sq / max(reference_sq, 1e-12)) ** 0.5
                prefix = f"qbi_layer_{layer_id}_{kind}"
                summary[f"{prefix}_compare_count"] = compare_count
                summary[f"{prefix}_max_abs"] = float(stats.get(f"{kind}_max_abs", 0.0))
                summary[f"{prefix}_rel_l2"] = float(rel_l2)
        return summary


    def compression_profile_summary(self) -> Dict[str, float]:
        cache_storage = float(self._qbi_storage_bytes)
        total_storage = float(self._qbi_total_storage_bytes)
        ratio = self._qbi_input_hidden_bytes / total_storage if total_storage > 0 else 0.0
        cache_ratio = self._qbi_input_hidden_bytes / cache_storage if cache_storage > 0 else 0.0
        anchor_rel_l2 = (
            self._qbi_anchor_quant_error_sq / max(self._qbi_anchor_quant_reference_sq, 1e-12)
        ) ** 0.5 if self._qbi_anchor_quant_compare_count > 0.0 else 0.0
        total_rel_l2 = (
            self._qbi_total_error_sq / max(self._qbi_total_reference_sq, 1e-12)
        ) ** 0.5 if self._qbi_total_compare_count > 0.0 else 0.0
        anchor_layer_ids = self._qbi_profile_anchor_layer_ids()
        return {
            "qbi_stride": float(self.stride),
            "qbi_prefix_layers": float(self.prefix_layers),
            "qbi_block_tokens": float(self.chunk_tokens),
            "qbi_quant_group_size": float(self.quant_group_size),
            "qbi_anchor_layer_ids": qbi_layer_ids_csv(anchor_layer_ids),
            "qbi_anchor_layer_ids_1idx": qbi_layer_ids_csv(anchor_layer_ids, one_indexed=True),
            "qbi_anchor_count": float(self._qbi_anchor_count),
            "qbi_segment_count": float(self._qbi_segment_count),
            "qbi_segment_specs": self._qbi_segment_specs(),
            "qbi_blocks_encoded": self._qbi_blocks_encoded,
            "qbi_anchors_encoded": self._qbi_anchors_encoded,
            "qbi_prefix_anchors_encoded": self._qbi_prefix_anchors_encoded,
            "qbi_boundary_groups_encoded": self._qbi_boundary_groups_encoded,
            "qbi_segments_encoded": self._qbi_segments_encoded,
            "qbi_decode_layer_calls": self._qbi_decode_layer_calls,
            "qbi_decode_all_layers_calls": self._qbi_decode_all_layers_calls,
            "qbi_anchor_quant_compare_count": self._qbi_anchor_quant_compare_count,
            "qbi_anchor_quant_max_abs": self._qbi_anchor_quant_max_abs,
            "qbi_anchor_quant_rel_l2": float(anchor_rel_l2),
            "qbi_total_compare_count": self._qbi_total_compare_count,
            "qbi_total_max_abs": self._qbi_total_max_abs,
            "qbi_total_rel_l2": float(total_rel_l2),
            **self._qbi_per_layer_profile_summary(),
            **_adjacent_layer_cosine_profile_summary("qbi", self._qbi_adjacent_layer_cosine),
            "qbi_storage_bytes": self._qbi_storage_bytes,
            "qbi_tail_storage_bytes": self._qbi_tail_storage_bytes,
            "qbi_total_storage_bytes": float(total_storage),
            "qbi_allocated_storage_bytes": self._qbi_allocated_storage_bytes,
            "qbi_input_hidden_bytes": self._qbi_input_hidden_bytes,
            "qbi_compression_ratio": float(ratio),
            "qbi_cache_compression_ratio": float(cache_ratio),
        }

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int, **kwargs) -> EncodedChunk:
        del chunk_to_compress, layer_idx, global_block_id, kwargs
        raise RuntimeError("[QBI] Use HSHiddenStore native QBI static encode/update APIs.")

    def decode(
        self,
        compressed: torch.Tensor,
        anchor: Optional[torch.Tensor],
        layer_idx: int,
        global_block_id: int,
    ) -> torch.Tensor:
        del compressed, anchor, layer_idx, global_block_id
        raise RuntimeError("[QBI] Use qbi_decode_layer/all_layers on QBICache.")




class QBIAdaptiveInt4Codec(QBIInt4Codec):
    """QBI with explicit/error-selected exact INT4 layers and nearest-anchor LERP."""

    def __init__(
        self,
        hidden_dim: int,
        chunk_tokens: int,
        num_layers: int,
        layer_group_size: int = 4,
        quant_group_size: int = 64,
        exact_layer=None,
        exact_layers=None,
        rel_l2_threshold=None,
        eps: float = 1e-6,
        stride: Optional[int] = None,
    ):
        super().__init__(
            hidden_dim,
            chunk_tokens,
            num_layers,
            layer_group_size=layer_group_size,
            quant_group_size=quant_group_size,
            eps=eps,
            stride=stride,
        )
        self.codec_name = QBI_ADAPTIVE_CODEC_NAME
        self.exact_layers = tuple(sorted(
            set(self._normalize_exact_layers(exact_layer)).union(
                self._normalize_exact_layers(exact_layers)
            )
        ))
        self.exact_layer = self.exact_layers
        self.rel_l2_threshold = self._normalize_rel_l2_threshold(rel_l2_threshold)
        self._reset_adaptive_selection_profile()

    def _normalize_exact_layers(self, value) -> Tuple[int, ...]:
        if value is None or value == "":
            return tuple()
        if isinstance(value, str):
            normalized = value
            for separator in (";", "|", ":"):
                normalized = normalized.replace(separator, ",")
            values = [item.strip() for item in normalized.split(",") if item.strip()]
        elif isinstance(value, int):
            values = [value]
        else:
            values = list(value)
        layers = tuple(sorted(set(int(item) for item in values)))
        invalid = [layer for layer in layers if layer < 0 or layer >= int(self.num_layers)]
        if invalid:
            raise ValueError(
                f"[QBIAdaptive] exact_layers contains out-of-range layers {invalid}; "
                f"valid range is [0, {int(self.num_layers) - 1}]."
            )
        return layers

    @staticmethod
    def _normalize_rel_l2_threshold(value):
        if value is None or value == "":
            return None
        threshold = float(value)
        if threshold < 0.0:
            raise ValueError(f"[QBIAdaptive] rel_l2_threshold must be non-negative, got {threshold}.")
        return threshold

    def _reset_adaptive_selection_profile(self) -> None:
        self._qbi_adaptive_anchor_layer_ids: Tuple[int, ...] = tuple()
        self._qbi_adaptive_selected_exact_layer_ids: Tuple[int, ...] = tuple()
        self._qbi_adaptive_threshold_promoted_layer_ids: Tuple[int, ...] = tuple()
        self._qbi_adaptive_baseline_rel_l2_by_layer: Dict[int, float] = {}

    def reset(self):
        super().reset()
        self._reset_adaptive_selection_profile()

    def record_qbi_adaptive_selection(
        self,
        *,
        anchor_layer_ids: Tuple[int, ...],
        selected_exact_layer_ids: Tuple[int, ...],
        threshold_promoted_layer_ids: Tuple[int, ...],
        baseline_rel_l2_by_layer: Dict[int, float],
    ) -> None:
        self._qbi_adaptive_anchor_layer_ids = tuple(int(x) for x in anchor_layer_ids)
        self._qbi_adaptive_selected_exact_layer_ids = tuple(int(x) for x in selected_exact_layer_ids)
        self._qbi_adaptive_threshold_promoted_layer_ids = tuple(
            int(x) for x in threshold_promoted_layer_ids
        )
        self._qbi_adaptive_baseline_rel_l2_by_layer = {
            int(layer): float(value) for layer, value in baseline_rel_l2_by_layer.items()
        }

    def _qbi_profile_anchor_layer_ids(self) -> Tuple[int, ...]:
        anchor_ids = getattr(self, "_qbi_adaptive_anchor_layer_ids", tuple())
        if anchor_ids:
            return tuple(int(x) for x in anchor_ids)
        return super()._qbi_profile_anchor_layer_ids()

    def compression_profile_summary(self) -> Dict[str, float]:
        summary = super().compression_profile_summary()
        selected = set(self._qbi_adaptive_selected_exact_layer_ids)
        explicit = set(self.exact_layers)
        promoted = set(self._qbi_adaptive_threshold_promoted_layer_ids)
        summary.update(
            {
                "qbi_adaptive_enabled": 1.0,
                "qbi_adaptive_exact_layers_requested_count": float(len(explicit)),
                "qbi_adaptive_threshold_enabled": float(self.rel_l2_threshold is not None),
                "qbi_adaptive_rel_l2_threshold": (
                    float(self.rel_l2_threshold) if self.rel_l2_threshold is not None else -1.0
                ),
                "qbi_adaptive_anchor_count": float(len(self._qbi_adaptive_anchor_layer_ids)),
                "qbi_adaptive_selected_exact_count": float(len(selected)),
                "qbi_adaptive_threshold_promoted_count": float(len(promoted)),
            }
        )
        for layer in range(int(self.prefix_layers), int(self.num_layers)):
            prefix = f"qbi_selection_layer_{layer}"
            summary[f"{prefix}_explicit"] = float(layer in explicit)
            summary[f"{prefix}_threshold_promoted"] = float(layer in promoted)
            summary[f"{prefix}_selected_exact"] = float(layer in selected)
            if layer in self._qbi_adaptive_baseline_rel_l2_by_layer:
                summary[f"{prefix}_baseline_rel_l2"] = float(
                    self._qbi_adaptive_baseline_rel_l2_by_layer[layer]
                )
        return summary

class QBCBaseCodec(Codec):
    """Policy/profiling facade for the static QBC cache."""

    def __init__(
        self,
        hidden_dim: int,
        chunk_tokens: int,
        num_layers: int,
        group_size: int = 8,
        scheme: str = "single",
        split: int = 0,
        prefix_layers: int = 0,
        quant_group_size: int = 64,
        int4_backend: str = QBC_INT4_BACKEND_DEEPSPEED_GROUP_ASYM,
        storage_bits: int = 16,
        eps: float = 1e-6,
    ):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        self.group_size = int(group_size)
        self.scheme = str(scheme).strip().lower()
        self.split = int(split)
        self.prefix_layers = max(0, min(int(prefix_layers), int(num_layers)))
        self.quant_group_size = int(quant_group_size)
        self.int4_backend = normalize_qbc_int4_backend(int4_backend)
        self.storage_bits = int(storage_bits)
        self.eps = float(eps)
        if int(num_layers) <= 0:
            raise ValueError("[QBC] num_layers must be positive.")
        if self.group_size < 2:
            raise ValueError(f"[QBC] group_size must be >= 2, got {group_size}.")
        if self.scheme not in QBC_SCHEMES:
            raise ValueError(f"[QBC] unsupported scheme={scheme!r}; expected one of {sorted(QBC_SCHEMES)}.")
        if self.scheme in {"two_segment", "middle_two_segment"} and self.group_size < 4:
            raise ValueError(f"[QBC] {self.scheme} requires group_size >= 4, got {self.group_size}.")
        if self.split < 0:
            raise ValueError(f"[QBC] split must be non-negative, got {split}.")
        if int(prefix_layers) < 0:
            raise ValueError(f"[QBC] prefix_layers must be non-negative, got {prefix_layers}.")
        if self.quant_group_size <= 0:
            raise ValueError(f"[QBC] quant_group_size must be positive, got {quant_group_size}.")
        if self.storage_bits not in (4, 16):
            raise ValueError(f"[QBC] storage_bits must be 4 or 16, got {storage_bits}.")
        if self.storage_bits == 4:
            if int(hidden_dim) % 2 != 0:
                raise ValueError(f"[QBC] qbc_int4 requires even hidden_dim, got {hidden_dim}.")
            if (
                self.int4_backend == QBC_INT4_BACKEND_DEEPSPEED_GROUP_ASYM
                and int(hidden_dim) % self.quant_group_size != 0
            ):
                raise ValueError(
                    "[QBC] qbc_int4 requires hidden_dim to be divisible by quant_group_size for "
                    "deepspeed_group_asym storage: "
                    f"hidden_dim={hidden_dim}, quant_group_size={quant_group_size}, "
                    f"int4_backend={self.int4_backend}."
                )
        self.anchor_layer_ids, self.segments, self.split = build_qbc_schedule(
            int(num_layers), self.group_size, self.scheme, self.split, prefix_layers=self.prefix_layers
        )
        self.exact_prefix_layer_ids = qbc_exact_prefix_layer_ids(int(num_layers), self.prefix_layers)
        self.reset_profile_counters()

    def reset_profile_counters(self):
        self._qbc_blocks_encoded = 0.0
        self._qbc_anchor_count = float(len(getattr(self, "anchor_layer_ids", ())))
        self._qbc_curvature_count = float(len(getattr(self, "segments", ())))
        self._qbc_decode_layer_calls = 0.0
        self._qbc_decode_all_layers_calls = 0.0
        self._qbc_storage_bytes = 0.0
        self._qbc_input_hidden_bytes = 0.0
        self._qbc_anchor_quant_compare_count = 0.0
        self._qbc_anchor_quant_error_sq = 0.0
        self._qbc_anchor_quant_reference_sq = 0.0
        self._qbc_total_compare_count = 0.0
        self._qbc_total_error_sq = 0.0
        self._qbc_total_reference_sq = 0.0
        self._qbc_total_dot = 0.0
        self._qbc_total_actual_sq = 0.0
        self._qbc_per_layer_compare: Dict[int, Dict[str, float]] = {}

    def reset(self):
        super().reset()
        self.reset_profile_counters()

    def record_qbc_block_metrics(self, metrics: Dict[str, float]) -> None:
        self._qbc_blocks_encoded += float(metrics.get("qbc_blocks_encoded", 0.0))
        if "qbc_anchor_count" in metrics:
            self._qbc_anchor_count = float(metrics["qbc_anchor_count"])
        if "qbc_curvature_count" in metrics:
            self._qbc_curvature_count = float(metrics["qbc_curvature_count"])

    def record_qbc_storage(self, *, storage_bytes: int, input_hidden_bytes: int) -> None:
        self._qbc_storage_bytes = float(storage_bytes)
        self._qbc_input_hidden_bytes = float(input_hidden_bytes)

    def record_qbc_decode_layer(self) -> None:
        self._qbc_decode_layer_calls += 1.0

    def record_qbc_decode_all_layers(self) -> None:
        self._qbc_decode_all_layers_calls += 1.0

    def record_qbc_compare(self, metrics: Dict[str, float]) -> None:
        self._qbc_anchor_quant_compare_count += float(metrics.get("qbc_anchor_quant_compare_count", 0.0))
        self._qbc_anchor_quant_error_sq += float(metrics.get("qbc_anchor_quant_error_sq", 0.0))
        self._qbc_anchor_quant_reference_sq += float(metrics.get("qbc_anchor_quant_reference_sq", 0.0))
        self._qbc_total_compare_count += float(metrics.get("qbc_total_compare_count", 0.0))
        self._qbc_total_error_sq += float(metrics.get("qbc_total_error_sq", 0.0))
        self._qbc_total_reference_sq += float(metrics.get("qbc_total_reference_sq", 0.0))
        self._qbc_total_dot += float(metrics.get("qbc_total_dot", 0.0))
        self._qbc_total_actual_sq += float(metrics.get("qbc_total_actual_sq", 0.0))

        for key, value in metrics.items():
            if not key.startswith("qbc_layer_"):
                continue
            layer_and_metric = key[len("qbc_layer_"):]
            layer_text, separator, metric_name = layer_and_metric.partition("_")
            if not separator:
                continue
            try:
                layer_id = int(layer_text)
            except ValueError:
                continue
            layer_stats = self._qbc_per_layer_compare.setdefault(layer_id, {})
            layer_stats[metric_name] = layer_stats.get(metric_name, 0.0) + float(value)

    def _qbc_per_layer_profile_summary(self) -> Dict[str, float]:
        summary: Dict[str, float] = {}
        for layer_id in sorted(self._qbc_per_layer_compare):
            stats = self._qbc_per_layer_compare[layer_id]
            compare_count = float(stats.get("total_compare_count", 0.0))
            if compare_count <= 0.0:
                continue
            error_sq = float(stats.get("total_error_sq", 0.0))
            reference_sq = float(stats.get("total_reference_sq", 0.0))
            dot = float(stats.get("total_dot", 0.0))
            actual_sq = float(stats.get("total_actual_sq", 0.0))
            rel_l2 = (error_sq / max(reference_sq, 1e-12)) ** 0.5
            cosine = dot / max((actual_sq * reference_sq) ** 0.5, 1e-12)
            prefix = f"qbc_layer_{layer_id}_total"
            summary[f"{prefix}_compare_count"] = compare_count
            summary[f"{prefix}_rel_l2"] = float(rel_l2)
            summary[f"{prefix}_cosine"] = float(cosine)
        return summary

    def compression_profile_summary(self) -> Dict[str, float]:
        ratio = self._qbc_input_hidden_bytes / self._qbc_storage_bytes if self._qbc_storage_bytes > 0 else 0.0
        anchor_rel_l2 = (
            self._qbc_anchor_quant_error_sq / max(self._qbc_anchor_quant_reference_sq, 1e-12)
        ) ** 0.5 if self._qbc_anchor_quant_compare_count > 0.0 else 0.0
        total_rel_l2 = (
            self._qbc_total_error_sq / max(self._qbc_total_reference_sq, 1e-12)
        ) ** 0.5 if self._qbc_total_compare_count > 0.0 else 0.0
        total_cosine = (
            self._qbc_total_dot / max((self._qbc_total_actual_sq * self._qbc_total_reference_sq) ** 0.5, 1e-12)
            if self._qbc_total_compare_count > 0.0 else 0.0
        )
        return {
            "qbc_blocks_encoded": self._qbc_blocks_encoded,
            "qbc_cache_group_size": float(self.group_size),
            "qbc_cache_scheme": str(self.scheme),
            "qbc_cache_split": float(self.split),
            "qbc_int4_backend": str(self.int4_backend),
            "qbc_prefix_layers": float(self.prefix_layers),
            "qbc_exact_prefix_count": float(len(self.exact_prefix_layer_ids)),
            "qbc_exact_prefix_layer_ids": qbc_layer_ids_csv(self.exact_prefix_layer_ids),
            "qbc_exact_prefix_layer_ids_1idx": qbc_layer_ids_csv(self.exact_prefix_layer_ids, one_indexed=True),
            "qbc_anchor_layer_ids": qbc_layer_ids_csv(self.anchor_layer_ids),
            "qbc_anchor_layer_ids_1idx": qbc_layer_ids_csv(self.anchor_layer_ids, one_indexed=True),
            "qbc_segment_count": float(len(self.segments)),
            "qbc_segment_specs": qbc_segment_specs(self.segments),
            "qbc_anchor_count": self._qbc_anchor_count,
            "qbc_curvature_count": self._qbc_curvature_count,
            "qbc_decode_layer_calls": self._qbc_decode_layer_calls,
            "qbc_decode_all_layers_calls": self._qbc_decode_all_layers_calls,
            "qbc_anchor_quant_compare_count": self._qbc_anchor_quant_compare_count,
            "qbc_anchor_quant_rel_l2": float(anchor_rel_l2),
            "qbc_total_compare_count": self._qbc_total_compare_count,
            "qbc_total_rel_l2": float(total_rel_l2),
            "qbc_total_cosine": float(total_cosine),
            **self._qbc_per_layer_profile_summary(),
            "qbc_storage_bytes": self._qbc_storage_bytes,
            "qbc_input_hidden_bytes": self._qbc_input_hidden_bytes,
            "qbc_compression_ratio": float(ratio),
        }

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int, **kwargs) -> EncodedChunk:
        del chunk_to_compress, layer_idx, global_block_id, kwargs
        raise RuntimeError("[QBC] Use HSHiddenStore native QBC static encode/update APIs.")

    def decode(
        self,
        compressed: torch.Tensor,
        anchor: Optional[torch.Tensor],
        layer_idx: int,
        global_block_id: int,
    ) -> torch.Tensor:
        del compressed, anchor, layer_idx, global_block_id
        raise RuntimeError("[QBC] Use qbc_decode_layer/all_layers on QBCCache.")


class QBCFP16Codec(QBCBaseCodec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int, **kwargs):
        super().__init__(hidden_dim, chunk_tokens, num_layers, storage_bits=16, **kwargs)
        self.codec_name = QBC_FP16_CODEC_NAME


class QBCInt4Codec(QBCBaseCodec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int, **kwargs):
        super().__init__(hidden_dim, chunk_tokens, num_layers, storage_bits=4, **kwargs)
        self.codec_name = QBC_INT4_CODEC_NAME


class QBCLERPCodec(Codec):
    """Policy/profiling facade for the native QBCLERP static cache."""

    def __init__(
        self,
        hidden_dim: int,
        chunk_tokens: int,
        num_layers: int,
        stride: int = 3,
        prefix_layers: int = 4,
        quant_group_size: int = 32,
        block_tokens: int = 64,
        eps: float = 1e-6,
    ):
        del chunk_tokens
        super().__init__(hidden_dim, int(block_tokens), num_layers)
        self.codec_name = QBCLERP_CODEC_NAME
        self.stride = int(stride)
        self.prefix_layers = max(0, min(int(prefix_layers), int(num_layers)))
        self.quant_group_size = int(quant_group_size)
        self.block_tokens = int(block_tokens)
        self.eps = float(eps)
        if int(num_layers) <= 0:
            raise ValueError("[QBCLERP] num_layers must be positive.")
        if self.stride < 1:
            raise ValueError(f"[QBCLERP] stride must be >= 1, got {stride}.")
        if int(prefix_layers) < 0:
            raise ValueError(f"[QBCLERP] prefix_layers must be non-negative, got {prefix_layers}.")
        if self.quant_group_size <= 0:
            raise ValueError(f"[QBCLERP] quant_group_size must be positive, got {quant_group_size}.")
        if self.block_tokens <= 0:
            raise ValueError(f"[QBCLERP] block_tokens must be positive, got {block_tokens}.")
        if int(hidden_dim) % 2 != 0 or int(hidden_dim) % self.quant_group_size != 0:
            raise ValueError(
                "[QBCLERP] hidden_dim must be even and divisible by quant_group_size for group-wise INT4: "
                f"hidden_dim={hidden_dim}, quant_group_size={self.quant_group_size}."
            )
        self.anchor_layer_ids, self._raw_segments = build_qbclerp_schedule(
            int(num_layers), self.prefix_layers, self.stride
        )
        self.reset_profile_counters()

    def reset_profile_counters(self):
        self._qbclerp_blocks_encoded = 0.0
        self._qbclerp_full_blocks = 0.0
        self._qbclerp_stored_tensor_blocks = 0.0
        self._qbclerp_anchor_count = float(len(getattr(self, "anchor_layer_ids", ())))
        self._qbclerp_segment_count = float(len(getattr(self, "_raw_segments", ())))
        self._qbclerp_curvature_count = float(len(getattr(self, "_raw_segments", ())))
        self._qbclerp_decode_layer_calls = 0.0
        self._qbclerp_anchor_storage_bytes = 0.0
        self._qbclerp_curvature_storage_bytes = 0.0
        self._qbclerp_tail_storage_bytes = 0.0
        self._qbclerp_total_storage_bytes = 0.0
        self._qbclerp_input_hidden_bytes = 0.0
        self._qbclerp_cache_allocated_bytes = 0.0
        self._qbclerp_anchor_quant_compare_count = 0.0
        self._qbclerp_anchor_quant_error_sq = 0.0
        self._qbclerp_anchor_quant_reference_sq = 0.0
        self._qbclerp_total_compare_count = 0.0
        self._qbclerp_total_error_sq = 0.0
        self._qbclerp_total_reference_sq = 0.0
        self._qbclerp_per_layer_compare: Dict[int, Dict[str, float]] = {}
        self._qbclerp_adjacent_layer_cosine: Dict[Tuple[int, int], Dict[str, float]] = {}
        self._qbclerp_performance: Dict[str, float] = {}

    def reset(self):
        super().reset()
        self.reset_profile_counters()

    def record_qbclerp_block_metrics(self, metrics: Dict[str, float]) -> None:
        if "qbclerp_blocks_encoded" in metrics:
            self._qbclerp_blocks_encoded = max(
                float(self._qbclerp_blocks_encoded),
                float(metrics.get("qbclerp_blocks_encoded", 0.0)),
            )
        if "qbclerp_full_blocks" in metrics:
            self._qbclerp_full_blocks = float(metrics["qbclerp_full_blocks"])
        if "qbclerp_stored_tensor_blocks" in metrics:
            self._qbclerp_stored_tensor_blocks = float(metrics["qbclerp_stored_tensor_blocks"])
        if "qbclerp_anchor_count" in metrics:
            self._qbclerp_anchor_count = float(metrics["qbclerp_anchor_count"])
        if "qbclerp_segment_count" in metrics:
            self._qbclerp_segment_count = float(metrics["qbclerp_segment_count"])
        if "qbclerp_curvature_count" in metrics:
            self._qbclerp_curvature_count = float(metrics["qbclerp_curvature_count"])

    def record_qbclerp_storage(
        self,
        *,
        anchor_storage_bytes: int,
        curvature_storage_bytes: int,
        tail_storage_bytes: int,
        total_storage_bytes: int,
        input_hidden_bytes: int,
        cache_allocated_bytes: int = 0,
    ) -> None:
        self._qbclerp_anchor_storage_bytes = float(anchor_storage_bytes)
        self._qbclerp_curvature_storage_bytes = float(curvature_storage_bytes)
        self._qbclerp_tail_storage_bytes = float(tail_storage_bytes)
        self._qbclerp_total_storage_bytes = float(total_storage_bytes)
        self._qbclerp_input_hidden_bytes = float(input_hidden_bytes)
        self._qbclerp_cache_allocated_bytes = float(cache_allocated_bytes)

    def record_qbclerp_performance(self, metrics: Dict[str, float]) -> None:
        for key, value in metrics.items():
            if str(key).startswith("qbclerp_"):
                self._qbclerp_performance[str(key)] = float(value)

    def record_qbclerp_decode_layer(self) -> None:
        self._qbclerp_decode_layer_calls += 1.0

    def record_qbclerp_compare(self, metrics: Dict[str, float]) -> None:
        self._qbclerp_anchor_quant_compare_count += float(metrics.get("qbclerp_anchor_quant_compare_count", 0.0))
        self._qbclerp_anchor_quant_error_sq += float(metrics.get("qbclerp_anchor_quant_error_sq", 0.0))
        self._qbclerp_anchor_quant_reference_sq += float(metrics.get("qbclerp_anchor_quant_reference_sq", 0.0))
        self._qbclerp_total_compare_count += float(metrics.get("qbclerp_total_compare_count", 0.0))
        self._qbclerp_total_error_sq += float(metrics.get("qbclerp_total_error_sq", 0.0))
        self._qbclerp_total_reference_sq += float(metrics.get("qbclerp_total_reference_sq", 0.0))
        for key, value in metrics.items():
            if not str(key).startswith("qbclerp_layer_"):
                continue
            layer_and_metric = str(key)[len("qbclerp_layer_"):]
            layer_text, separator, metric_name = layer_and_metric.partition("_")
            if not separator:
                continue
            try:
                layer_id = int(layer_text)
            except ValueError:
                continue
            layer_stats = self._qbclerp_per_layer_compare.setdefault(layer_id, {})
            layer_stats[metric_name] = layer_stats.get(metric_name, 0.0) + float(value)
        _record_adjacent_layer_cosine_metrics(metrics, "qbclerp", self._qbclerp_adjacent_layer_cosine)

    def _qbclerp_segment_specs(self) -> str:
        return ";".join(f"{int(left)}-{int(right)}:single" for left, right in self._raw_segments)

    def _qbclerp_compare_summary(self) -> Dict[str, float]:
        anchor_rel_l2 = (
            self._qbclerp_anchor_quant_error_sq / max(self._qbclerp_anchor_quant_reference_sq, 1e-12)
        ) ** 0.5 if self._qbclerp_anchor_quant_compare_count > 0.0 else 0.0
        total_rel_l2 = (
            self._qbclerp_total_error_sq / max(self._qbclerp_total_reference_sq, 1e-12)
        ) ** 0.5 if self._qbclerp_total_compare_count > 0.0 else 0.0
        layer_rel_l2_values = []
        summary: Dict[str, float] = {}
        for layer_id in sorted(self._qbclerp_per_layer_compare):
            stats = self._qbclerp_per_layer_compare[layer_id]
            compare_count = float(stats.get("compare_count", 0.0))
            if compare_count <= 0.0:
                continue
            error_sq = float(stats.get("error_sq", 0.0))
            reference_sq = float(stats.get("reference_sq", 0.0))
            rel_l2 = (error_sq / max(reference_sq, 1e-12)) ** 0.5
            layer_rel_l2_values.append(float(rel_l2))
            summary[f"qbclerp_layer_{layer_id}_rel_l2"] = float(rel_l2)
            summary[f"qbclerp_layer_{layer_id}_compare_count"] = compare_count
        mean_rel_l2 = sum(layer_rel_l2_values) / len(layer_rel_l2_values) if layer_rel_l2_values else 0.0
        max_rel_l2 = max(layer_rel_l2_values) if layer_rel_l2_values else 0.0
        summary.update(
            {
                "qbclerp_anchor_quant_compare_count": float(self._qbclerp_anchor_quant_compare_count),
                "qbclerp_anchor_quant_rel_l2": float(anchor_rel_l2),
                "qbclerp_total_compare_count": float(self._qbclerp_total_compare_count),
                "qbclerp_total_rel_l2": float(total_rel_l2),
                "qbclerp_layer_rel_l2_mean": float(mean_rel_l2),
                "qbclerp_layer_rel_l2_max": float(max_rel_l2),
            }
        )
        summary.update(_adjacent_layer_cosine_profile_summary("qbclerp", self._qbclerp_adjacent_layer_cosine))
        return summary

    def compression_profile_summary(self) -> Dict[str, float]:
        cache_storage = float(self._qbclerp_anchor_storage_bytes + self._qbclerp_curvature_storage_bytes)
        total_storage = float(self._qbclerp_total_storage_bytes)
        ratio = self._qbclerp_input_hidden_bytes / total_storage if total_storage > 0 else 0.0
        cache_ratio = self._qbclerp_input_hidden_bytes / cache_storage if cache_storage > 0 else 0.0
        summary: Dict[str, float] = {
            "qbclerp_stride": float(self.stride),
            "qbclerp_prefix_layers": float(self.prefix_layers),
            "qbclerp_block_tokens": float(self.block_tokens),
            "qbclerp_quant_group_size": float(self.quant_group_size),
            "qbclerp_anchor_layer_ids": qbclerp_layer_ids_csv(self.anchor_layer_ids),
            "qbclerp_anchor_layer_ids_1idx": qbclerp_layer_ids_csv(self.anchor_layer_ids, one_indexed=True),
            "qbclerp_anchor_count": float(self._qbclerp_anchor_count),
            "qbclerp_segment_count": float(self._qbclerp_segment_count),
            "qbclerp_curvature_count": float(self._qbclerp_curvature_count),
            "qbclerp_segment_specs": self._qbclerp_segment_specs(),
            "qbclerp_full_blocks": float(self._qbclerp_full_blocks),
            "qbclerp_blocks_encoded": float(self._qbclerp_blocks_encoded),
            "qbclerp_stored_tensor_blocks": float(self._qbclerp_stored_tensor_blocks),
            "qbclerp_anchor_storage_bytes": float(self._qbclerp_anchor_storage_bytes),
            "qbclerp_curvature_storage_bytes": float(self._qbclerp_curvature_storage_bytes),
            "qbclerp_tail_storage_bytes": float(self._qbclerp_tail_storage_bytes),
            "qbclerp_total_storage_bytes": float(total_storage),
            "qbclerp_input_hidden_bytes": float(self._qbclerp_input_hidden_bytes),
            "qbclerp_compression_ratio": float(ratio),
            "qbclerp_cache_compression_ratio": float(cache_ratio),
            "qbclerp_cache_allocated_bytes": float(self._qbclerp_cache_allocated_bytes),
            "qbclerp_decode_layer_calls": float(self._qbclerp_decode_layer_calls),
        }
        summary.update(self._qbclerp_compare_summary())
        summary.update(self._qbclerp_performance)
        return summary

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int, **kwargs) -> EncodedChunk:
        del chunk_to_compress, layer_idx, global_block_id, kwargs
        raise RuntimeError("[QBCLERP] Use HSHiddenStore native QBCLERP static encode/update APIs.")

    def decode(
        self,
        compressed: torch.Tensor,
        anchor: Optional[torch.Tensor],
        layer_idx: int,
        global_block_id: int,
    ) -> torch.Tensor:
        del compressed, anchor, layer_idx, global_block_id
        raise RuntimeError("[QBCLERP] Use qbclerp_decode_layer on QBCLERPCache.")


"""
FP16 (Baseline)
"""
class FP16Codec(Codec):
    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        payload_1d = chunk_to_compress.contiguous().view(torch.uint8).reshape(-1)
        return EncodedChunk(payload=payload_1d, actual_bytes=payload_1d.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        return compressed.contiguous().view(torch.float16).reshape(self.chunk_tokens, self.hidden_dim)

"""
INT8
"""
class Int8Codec(Codec):
    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        # chunk_to_compress: [chunk_tokens, hidden_dim] fp16
        abs_max = chunk_to_compress.abs().amax(dim=1, keepdim=True)
        scale = (abs_max / 127.0).clamp(min=1e-5)
        quantized = torch.round(chunk_to_compress / scale).clamp(-128, 127).to(torch.int8)

        # Packing scale (FP16, 2 bytes) and quantized (INT8, 1 byte)
        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        quantized_bytes = quantized.contiguous().view(torch.uint8).reshape(-1)

        payload = torch.cat([scale_bytes, quantized_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        scale_bytes_len = self.chunk_tokens * 2 # FP16 occupies 2 bytes

        # Unpacking
        scale = compressed[:scale_bytes_len].contiguous().view(torch.float16).reshape(self.chunk_tokens, 1)
        quantized = compressed[scale_bytes_len:].contiguous().view(torch.int8).reshape(self.chunk_tokens, self.hidden_dim)

        # Dequantization
        dequantized = quantized.to(torch.float16) * scale
        return dequantized

"""
INT4
"""
class Int4Codec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        assert hidden_dim % 2 == 0, "hidden_dim must be even for INT4 packing"

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        abs_max = chunk_to_compress.abs().amax(dim=1, keepdim=True)
        scale = (abs_max / 7.0).clamp(min=1e-5)
        quantized = torch.round(chunk_to_compress / scale).clamp(-8, 7).to(torch.int8)

        high_4 = (quantized[:, :self.hidden_dim // 2].to(torch.uint8) & 0x0F) << 4
        low_4 = (quantized[:, self.hidden_dim // 2:].to(torch.uint8) & 0x0F)
        packed = high_4 | low_4

        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        packed_bytes = packed.contiguous().view(torch.uint8).reshape(-1)
        payload = torch.cat([scale_bytes, packed_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        scale_bytes_len = self.chunk_tokens * 2
        packed_bytes_len = self.chunk_tokens * (self.hidden_dim // 2)

        scale = compressed[:scale_bytes_len].contiguous().view(torch.float16).reshape(self.chunk_tokens, 1)
        packed = compressed[scale_bytes_len : scale_bytes_len + packed_bytes_len].contiguous().view(torch.uint8).reshape(self.chunk_tokens, self.hidden_dim // 2)

        high_unsigned = packed >> 4
        low_unsigned = packed & 0x0F
        high_signed = (high_unsigned.to(torch.int8) << 4) >> 4
        low_signed = (low_unsigned.to(torch.int8) << 4) >> 4

        quantized = torch.cat([high_signed, low_signed], dim=-1)
        return quantized.to(torch.float16) * scale

"""
Residual INT8
"""
class ResidualInt8Codec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        self.encode_prev_states = {}
        self.decode_prev_states = {}

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        state_key = int(global_block_id)
        if layer_idx == 0:
            self.encode_prev_states[state_key] = chunk_to_compress.clone()
            payload_1d = chunk_to_compress.contiguous().view(torch.uint8).reshape(-1)
            return EncodedChunk(payload=payload_1d, actual_bytes=payload_1d.numel())

        residual = chunk_to_compress - self.encode_prev_states[state_key]
        abs_max = residual.abs().amax(dim=1, keepdim=True)
        scale = (abs_max / 127.0).clamp(min=1e-5)
        quantized = torch.round(residual / scale).clamp(-128, 127).to(torch.int8)

        self.encode_prev_states[state_key] = chunk_to_compress.clone()

        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        quantized_bytes = quantized.contiguous().view(torch.uint8).reshape(-1)
        payload = torch.cat([scale_bytes, quantized_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        state_key = int(global_block_id)
        if layer_idx == 0:
            reconstructed = compressed.contiguous().view(torch.float16).reshape(self.chunk_tokens, self.hidden_dim)
            self.decode_prev_states[state_key] = reconstructed.clone()
            return reconstructed

        scale_bytes_len = self.chunk_tokens * 2
        scale = compressed[:scale_bytes_len].contiguous().view(torch.float16).reshape(self.chunk_tokens, 1)
        quantized = compressed[scale_bytes_len:].contiguous().view(torch.int8).reshape(self.chunk_tokens, self.hidden_dim)

        residual = quantized.to(torch.float16) * scale
        reconstructed = self.decode_prev_states[state_key] + residual
        self.decode_prev_states[state_key] = reconstructed.clone()
        return reconstructed

"""
Residual INT4
"""
class ResidualInt4Codec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int):
        super().__init__(hidden_dim, chunk_tokens, num_layers)

        # Ensure hidden_dim is even because we need to pack two 4-bit halves into one 8-bit byte
        assert hidden_dim % 2 == 0, "hidden_dim must be even for INT4 packing"

        self.encode_prev_states = {}
        self.decode_prev_states = {}

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        """
        將 FP16 Tensor 轉為 INT4 Residual 並使用 Bit-packing 壓縮
        """
        state_key = int(global_block_id)

        # -----------------------------------------------------
        # Layer 0: Anchor Layer (不壓縮，存 FP16 當基準)
        # -----------------------------------------------------
        if layer_idx == 0:
            self.encode_prev_states[state_key] = chunk_to_compress.clone()
            payload_1d = chunk_to_compress.contiguous().view(torch.uint8).reshape(-1)

            return EncodedChunk(
                payload=payload_1d,
                actual_bytes=payload_1d.numel(),
                anchor=None
            )

        # -----------------------------------------------------
        # Layer > 0: Residual Layer
        # -----------------------------------------------------
        # 1. 算 Residual
        residual = chunk_to_compress - self.encode_prev_states[state_key]

        # 2. INT4 Quantization (-8 to 7)
        abs_max = residual.abs().amax(dim=1, keepdim=True)
        scale = (abs_max / 7.0).clamp(min=1e-5)
        quantized = torch.round(residual / scale).clamp(-8, 7).to(torch.int8)

        # 更新 prev_state 給下一層使用 (存原本真實的數值，避免量化誤差累積)
        self.encode_prev_states[state_key] = chunk_to_compress.clone()

        # 3. Bit-Packing (將左半部與右半部合併成 UINT8)
        half_dim = self.hidden_dim // 2
        high_4 = (quantized[:, :half_dim].to(torch.uint8) & 0x0F) << 4
        low_4 = (quantized[:, half_dim:].to(torch.uint8) & 0x0F)
        packed = high_4 | low_4

        # 4. 打包 Payload
        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        packed_bytes = packed.contiguous().view(torch.uint8).reshape(-1)
        payload = torch.cat([scale_bytes, packed_bytes], dim=0)

        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        state_key = int(global_block_id)

        # -----------------------------------------------------
        # Layer 0: Anchor Layer (解回 FP16 基準)
        # -----------------------------------------------------
        if layer_idx == 0:
            reconstructed = compressed.contiguous().view(torch.float16).reshape(self.chunk_tokens, self.hidden_dim)
            self.decode_prev_states[state_key] = reconstructed.clone()
            return reconstructed

        # -----------------------------------------------------
        # Layer > 0: Residual Layer
        # -----------------------------------------------------
        scale_bytes_len = self.chunk_tokens * 2
        packed_bytes_len = self.chunk_tokens * (self.hidden_dim // 2)

        # 1. 解析 Scale 與 Packed INT4 資料
        scale = compressed[:scale_bytes_len].contiguous().view(torch.float16).reshape(self.chunk_tokens, 1)
        packed = compressed[scale_bytes_len : scale_bytes_len + packed_bytes_len].contiguous().view(torch.uint8).reshape(self.chunk_tokens, self.hidden_dim // 2)

        # 2. Bit-Unpacking & Sign Extension (轉回有符號的 INT8)
        high_unsigned = packed >> 4
        low_unsigned = packed & 0x0F

        # 利用 shift 技巧將最高位視為 sign bit 延伸
        high_signed = (high_unsigned.to(torch.int8) << 4) >> 4
        low_signed = (low_unsigned.to(torch.int8) << 4) >> 4

        # 將左右兩半接回來
        quantized = torch.cat([high_signed, low_signed], dim=-1)

        # 3. Dequantization
        residual = quantized.to(torch.float16) * scale

        # 4. 加上前一層的基準值
        reconstructed = self.decode_prev_states[state_key] + residual

        # 更新狀態字典
        self.decode_prev_states[state_key] = reconstructed.clone()

        return reconstructed

"""
Residual INT8 Zstd
"""
class ResidualInt8ZstdCodec(ResidualInt8Codec):
    """繼承 ResidualInt8，只在 Payload 打包前套用 ZSTD"""
    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        state_key = int(global_block_id)
        if layer_idx == 0:
            self.encode_prev_states[state_key] = chunk_to_compress.clone()
            payload_1d = chunk_to_compress.contiguous().view(torch.uint8).reshape(-1)
            return EncodedChunk(payload=payload_1d, actual_bytes=payload_1d.numel())

        residual = chunk_to_compress - self.encode_prev_states[state_key]
        abs_max = residual.abs().amax(dim=1, keepdim=True)
        scale = (abs_max / 127.0).clamp(min=1e-5)
        quantized = torch.round(residual / scale).clamp(-128, 127).to(torch.int8)

        self.encode_prev_states[state_key] = chunk_to_compress.clone()

        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        zstd_payload = zstd_compress(quantized)
        payload = torch.cat([scale_bytes, zstd_payload], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        state_key = int(global_block_id)
        if layer_idx == 0:
            reconstructed = compressed.contiguous().view(torch.float16).reshape(self.chunk_tokens, self.hidden_dim)
            self.decode_prev_states[state_key] = reconstructed.clone()
            return reconstructed

        scale_bytes_len = self.chunk_tokens * 2
        scale = compressed[:scale_bytes_len].contiguous().view(torch.float16).reshape(self.chunk_tokens, 1)

        # Decompress ZSTD
        zstd_payload = compressed[scale_bytes_len:]
        quantized = zstd_decompress(zstd_payload).reshape(self.chunk_tokens, self.hidden_dim)

        residual = quantized.to(torch.float16) * scale
        reconstructed = self.decode_prev_states[state_key] + residual
        self.decode_prev_states[state_key] = reconstructed.clone()
        return reconstructed

"""
Residual INT8 LZ4
"""
class ResidualInt8LZ4Codec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int):
        super().__init__(hidden_dim, chunk_tokens, num_layers)

        # 狀態字典：儲存上一層的基準值
        self.encode_prev_states = {}
        self.decode_prev_states = {}

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        state_key = int(global_block_id)

        # -----------------------------------------------------
        # Layer 0: Anchor Layer (存 FP16 當基準)
        # -----------------------------------------------------
        if layer_idx == 0:
            self.encode_prev_states[state_key] = chunk_to_compress.clone()
            payload_1d = chunk_to_compress.contiguous().view(torch.uint8).reshape(-1)

            return EncodedChunk(
                payload=payload_1d,
                actual_bytes=payload_1d.numel(),
                anchor=None
            )

        # -----------------------------------------------------
        # Layer > 0: Residual -> INT8 Quantize -> LZ4 Compress
        # -----------------------------------------------------
        # 1. 算 Residual
        residual = chunk_to_compress - self.encode_prev_states[state_key]

        # 2. 量化為 INT8
        abs_max = residual.abs().amax(dim=1, keepdim=True)
        scale = (abs_max / 127.0).clamp(min=1e-5)
        quantized = torch.round(residual / scale).clamp(-128, 127).to(torch.int8)

        # 刷新 prev_state 供下一層使用
        self.encode_prev_states[state_key] = chunk_to_compress.clone()

        # 3. 使用 NVCOMP 進行 LZ4 硬體壓縮
        lz4_payload = lz4_compress(quantized)

        # 4. 拼接 Scale 與 LZ4 Payload
        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        payload = torch.cat([scale_bytes, lz4_payload], dim=0)

        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        state_key = int(global_block_id)

        # -----------------------------------------------------
        # Layer 0: Anchor Layer (解回 FP16)
        # -----------------------------------------------------
        if layer_idx == 0:
            reconstructed = compressed.contiguous().view(torch.float16).reshape(self.chunk_tokens, self.hidden_dim)
            self.decode_prev_states[state_key] = reconstructed.clone()
            return reconstructed

        # -----------------------------------------------------
        # Layer > 0: LZ4 Decompress -> Dequantize -> Add Residual
        # -----------------------------------------------------
        scale_bytes_len = self.chunk_tokens * 2

        # 1. 取出 Scale
        scale = compressed[:scale_bytes_len].contiguous().view(torch.float16).reshape(self.chunk_tokens, 1)

        # 2. 取出並解壓縮 LZ4 Payload
        lz4_payload = compressed[scale_bytes_len:]
        decompressed_lz4_1d = lz4_decompress(lz4_payload)
        quantized = decompressed_lz4_1d.reshape(self.chunk_tokens, self.hidden_dim)

        # 3. 反量化 (Dequantize)
        residual = quantized.to(torch.float16) * scale

        # 4. 加上上一層的基準值重建矩陣
        reconstructed = self.decode_prev_states[state_key] + residual

        # 刷新狀態
        self.decode_prev_states[state_key] = reconstructed.clone()

        return reconstructed

"""
Residual INT8 XOR ZSTD
"""
class ResidualInt8XORZstdCodec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int):
        super().__init__(hidden_dim, chunk_tokens, num_layers)

        # Encoder 狀態字典 (儲存 FP16 基準 與 INT8 量化基準)
        self.encode_prev_states = {}
        self.encode_quantized_states = {}

        # Decoder 狀態字典
        self.decode_prev_states = {}
        self.decode_quantized_states = {}

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        state_key = int(global_block_id)

        # -----------------------------------------------------
        # Layer 0: Anchor Layer (存 FP16 基準，並初始化全 0 的 INT8 矩陣)
        # -----------------------------------------------------
        if layer_idx == 0:
            self.encode_prev_states[state_key] = chunk_to_compress.clone()
            self.encode_quantized_states[state_key] = torch.zeros(
                self.chunk_tokens, self.hidden_dim,
                dtype=torch.int8, device=chunk_to_compress.device
            )

            payload_1d = chunk_to_compress.contiguous().view(torch.uint8).reshape(-1)
            return EncodedChunk(payload=payload_1d, actual_bytes=payload_1d.numel(), anchor=None)

        # -----------------------------------------------------
        # Layer > 0: Residual -> Quantize -> XOR -> ZSTD
        # -----------------------------------------------------
        # 1. 算 Residual
        residual = chunk_to_compress - self.encode_prev_states[state_key]

        # 2. 量化為 INT8
        abs_max = residual.abs().amax(dim=1, keepdim=True)
        scale = (abs_max / 127.0).clamp(min=1e-5)
        quantized = torch.round(residual / scale).clamp(-128, 127).to(torch.int8)

        # 3. XOR 神技：與上一層的量化結果進行位元互斥或 (製造大量 0)
        xor_quantized = torch.bitwise_xor(quantized, self.encode_quantized_states[state_key])

        # 更新狀態 (供下一層使用)
        self.encode_prev_states[state_key] = chunk_to_compress.clone()
        self.encode_quantized_states[state_key] = quantized.clone()

        # 4. ZSTD 壓縮 (ZSTD 對連續的 0 壓縮率極高)
        zstd_payload = zstd_compress(xor_quantized)

        # 5. 拼接 Scale 與 ZSTD Payload
        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        payload = torch.cat([scale_bytes, zstd_payload], dim=0)

        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        state_key = int(global_block_id)

        # -----------------------------------------------------
        # Layer 0: Anchor Layer (解回 FP16 基準)
        # -----------------------------------------------------
        if layer_idx == 0:
            reconstructed = compressed.contiguous().view(torch.float16).reshape(self.chunk_tokens, self.hidden_dim)
            self.decode_prev_states[state_key] = reconstructed.clone()
            self.decode_quantized_states[state_key] = torch.zeros(
                self.chunk_tokens, self.hidden_dim,
                dtype=torch.int8, device=compressed.device
            )
            return reconstructed

        # -----------------------------------------------------
        # Layer > 0: ZSTD Decompress -> XOR Undo -> Dequantize -> Add
        # -----------------------------------------------------
        scale_bytes_len = self.chunk_tokens * 2

        # 1. 取出 Scale
        scale = compressed[:scale_bytes_len].contiguous().view(torch.float16).reshape(self.chunk_tokens, 1)

        # 2. ZSTD 解壓縮
        zstd_payload = compressed[scale_bytes_len:]
        decompressed_zstd_1d = zstd_decompress(zstd_payload)
        xor_quantized = decompressed_zstd_1d.reshape(self.chunk_tokens, self.hidden_dim)

        # 3. 反轉 XOR (再度與上一層的 quantized XOR，就會還原本層的 quantized 值)
        quantized = torch.bitwise_xor(xor_quantized, self.decode_quantized_states[state_key])

        # 4. 反量化 (Dequantize)
        residual = quantized.to(torch.float16) * scale

        # 5. 加上上一層基準值
        reconstructed = self.decode_prev_states[state_key] + residual

        # 刷新狀態
        self.decode_prev_states[state_key] = reconstructed.clone()
        self.decode_quantized_states[state_key] = quantized.clone()

        return reconstructed

"""
DeepSpeed original INT8
"""
class DSInt8Codec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int, group_size: int = None):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        if group_size is None:
            group_size = self.hidden_dim
        assert hidden_dim % group_size == 0, "hidden_dim must be divisible by group_size"
        self.quant_config = {
            'num_bits': 8,
            'group_size': group_size,
            'group_dim': 1,
            'symmetric': False
        }
        self.quantizer = Quantizer(self.quant_config)
        self.dequantizer = DeQuantizer(self.quant_config, dtype=torch.float16)

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        quantized, scale, quant_min = self.quantizer.quantize(chunk_to_compress)

        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        min_bytes = quant_min.contiguous().view(torch.uint8).reshape(-1)
        quantized_bytes = quantized.contiguous().view(torch.uint8).reshape(-1)

        payload = torch.cat([scale_bytes, min_bytes, quantized_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        num_groups = self.hidden_dim // self.quant_config['group_size']
        scale_bytes_len = self.chunk_tokens * num_groups * 2
        min_bytes_len = self.chunk_tokens * num_groups * 2

        p_scale = scale_bytes_len
        p_min = p_scale + min_bytes_len

        scale = compressed[:p_scale].contiguous().view(torch.float16).reshape(self.chunk_tokens, num_groups)
        quant_min = compressed[p_scale:p_min].contiguous().view(torch.float16).reshape(self.chunk_tokens, num_groups)
        quantized = compressed[p_min:].contiguous().reshape(self.chunk_tokens, self.hidden_dim)

        return self.dequantizer.dequantize(quantized, scale, quant_min)

"""
DeepSpeed original INT4
"""
class DSInt4Codec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int, group_size: int = 128):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        assert hidden_dim % group_size == 0, "hidden_dim must be divisible by group_size"
        self.quant_config = {
            'num_bits': 4,
            'group_size': group_size,
            'group_dim': 1,
            'symmetric': False
        }
        self.quantizer = Quantizer(self.quant_config)
        self.dequantizer = DeQuantizer(self.quant_config, dtype=torch.float16)

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        quantized, scale, quant_min = self.quantizer.quantize(chunk_to_compress)

        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        min_bytes = quant_min.contiguous().view(torch.uint8).reshape(-1)
        quantized_bytes = quantized.contiguous().view(torch.uint8).reshape(-1)

        payload = torch.cat([scale_bytes, min_bytes, quantized_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        num_groups = self.hidden_dim // self.quant_config['group_size']
        scale_bytes_len = self.chunk_tokens * num_groups * 2
        min_bytes_len = self.chunk_tokens * num_groups * 2

        p_scale = scale_bytes_len
        p_min = p_scale + min_bytes_len

        scale = compressed[:p_scale].contiguous().view(torch.float16).reshape(self.chunk_tokens, num_groups)
        quant_min = compressed[p_scale:p_min].contiguous().view(torch.float16).reshape(self.chunk_tokens, num_groups)

        quantized_dim = self.hidden_dim // 2
        quantized = compressed[p_min:].contiguous().reshape(self.chunk_tokens, quantized_dim)

        return self.dequantizer.dequantize(quantized, scale, quant_min)

"""
DeepSpeed original Residual INT8
"""
class DSResidualInt8Codec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int, group_size: int = None):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        if group_size is None:
            group_size = self.hidden_dim
        assert hidden_dim % group_size == 0, "hidden_dim must be divisible by group_size"
        self.quant_config = {
            'num_bits': 8,
            'group_size': group_size,
            'group_dim': 1,
            'symmetric': False
        }
        self.quantizer = Quantizer(self.quant_config)
        self.dequantizer = DeQuantizer(self.quant_config, dtype=torch.float16)

        self.encode_prev_states = {}
        self.decode_prev_states = {}

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        state_key = int(global_block_id)
        if layer_idx == 0:
            self.encode_prev_states[state_key] = chunk_to_compress.clone()
            payload_1d = chunk_to_compress.contiguous().view(torch.uint8).reshape(-1)
            return EncodedChunk(payload=payload_1d, actual_bytes=payload_1d.numel())

        residual = chunk_to_compress - self.encode_prev_states[state_key]
        quantized, scale, quant_min = self.quantizer.quantize(residual)
        self.encode_prev_states[state_key] = chunk_to_compress.clone()

        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        min_bytes = quant_min.contiguous().view(torch.uint8).reshape(-1)
        quantized_bytes = quantized.contiguous().view(torch.uint8).reshape(-1)

        payload = torch.cat([scale_bytes, min_bytes, quantized_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        state_key = int(global_block_id)
        if layer_idx == 0:
            reconstructed = compressed.contiguous().view(torch.float16).reshape(self.chunk_tokens, self.hidden_dim)
            self.decode_prev_states[state_key] = reconstructed.clone()
            return reconstructed

        num_groups = self.hidden_dim // self.quant_config['group_size']
        scale_bytes_len = self.chunk_tokens * num_groups * 2
        min_bytes_len = self.chunk_tokens * num_groups * 2

        p_scale = scale_bytes_len
        p_min = p_scale + min_bytes_len

        scale = compressed[:p_scale].contiguous().view(torch.float16).reshape(self.chunk_tokens, num_groups)
        quant_min = compressed[p_scale:p_min].contiguous().view(torch.float16).reshape(self.chunk_tokens, num_groups)
        quantized = compressed[p_min:].contiguous().reshape(self.chunk_tokens, self.hidden_dim)

        residual = self.dequantizer.dequantize(quantized, scale, quant_min)
        reconstructed = self.decode_prev_states[state_key] + residual
        self.decode_prev_states[state_key] = reconstructed.clone()

        return reconstructed

"""
DeepSpeed original Residual INT4
"""
class DSResidualInt4Codec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int, group_size: int = 128):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        assert hidden_dim % group_size == 0, "hidden_dim must be divisible by group_size"
        self.quant_config = {
            'num_bits': 4,
            'group_size': group_size,
            'group_dim': 1,
            'symmetric': False
        }
        self.quantizer = Quantizer(self.quant_config)
        self.dequantizer = DeQuantizer(self.quant_config, dtype=torch.float16)

        self.encode_prev_states = {}
        self.decode_prev_states = {}

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        state_key = int(global_block_id)
        if layer_idx == 0:
            self.encode_prev_states[state_key] = chunk_to_compress.clone()
            payload_1d = chunk_to_compress.contiguous().view(torch.uint8).reshape(-1)
            return EncodedChunk(payload=payload_1d, actual_bytes=payload_1d.numel())

        residual = chunk_to_compress - self.encode_prev_states[state_key]
        quantized, scale, quant_min = self.quantizer.quantize(residual)
        self.encode_prev_states[state_key] = chunk_to_compress.clone()

        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        min_bytes = quant_min.contiguous().view(torch.uint8).reshape(-1)
        quantized_bytes = quantized.contiguous().view(torch.uint8).reshape(-1)

        payload = torch.cat([scale_bytes, min_bytes, quantized_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        state_key = int(global_block_id)
        if layer_idx == 0:
            reconstructed = compressed.contiguous().view(torch.float16).reshape(self.chunk_tokens, self.hidden_dim)
            self.decode_prev_states[state_key] = reconstructed.clone()
            return reconstructed

        num_groups = self.hidden_dim // self.quant_config['group_size']
        scale_bytes_len = self.chunk_tokens * num_groups * 2
        min_bytes_len = self.chunk_tokens * num_groups * 2

        p_scale = scale_bytes_len
        p_min = p_scale + min_bytes_len

        scale = compressed[:p_scale].contiguous().view(torch.float16).reshape(self.chunk_tokens, num_groups)
        quant_min = compressed[p_scale:p_min].contiguous().view(torch.float16).reshape(self.chunk_tokens, num_groups)

        quantized_dim = self.hidden_dim // 2
        quantized = compressed[p_min:].contiguous().reshape(self.chunk_tokens, quantized_dim)

        residual = self.dequantizer.dequantize(quantized, scale, quant_min)
        reconstructed = self.decode_prev_states[state_key] + residual
        self.decode_prev_states[state_key] = reconstructed.clone()

        return reconstructed

"""
DeepSpeed original Outlier INT4
"""
class DSOutlierInt4Codec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int, outlier_k: int = 32, group_size: int = 128):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        assert hidden_dim % group_size == 0, "hidden_dim must be divisible by group_size"
        self.outlier_k = outlier_k
        self.quant_config = {
            'num_bits': 4,
            'group_size': group_size,
            'group_dim': 1,
            'symmetric': False
        }
        self.quantizer = Quantizer(self.quant_config)
        self.dequantizer = DeQuantizer(self.quant_config, dtype=torch.float16)

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        # 1. 抓出 Outlier
        abs_vals = chunk_to_compress.abs()
        _, outlier_indices = torch.topk(abs_vals, self.outlier_k, dim=1)
        outlier_vals = torch.gather(chunk_to_compress, 1, outlier_indices)

        # 2. 將 Outlier 的位置設為 0
        chunk_zeroed = chunk_to_compress.clone()
        chunk_zeroed.scatter_(1, outlier_indices, 0.0)

        # 3. 剩餘部分做 DeepSpeed INT4 量化
        quantized, scale, quant_min = self.quantizer.quantize(chunk_zeroed)

        # 4. 序列化打包
        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        min_bytes = quant_min.contiguous().view(torch.uint8).reshape(-1)
        idx_bytes = outlier_indices.to(torch.int16).contiguous().view(torch.uint8).reshape(-1)
        val_bytes = outlier_vals.contiguous().view(torch.uint8).reshape(-1)
        quantized_bytes = quantized.contiguous().view(torch.uint8).reshape(-1)

        payload = torch.cat([scale_bytes, min_bytes, idx_bytes, val_bytes, quantized_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        num_groups = self.hidden_dim // self.quant_config['group_size']
        scale_bytes_len = self.chunk_tokens * num_groups * 2
        min_bytes_len = self.chunk_tokens * num_groups * 2
        idx_bytes_len = self.chunk_tokens * self.outlier_k * 2  # INT16 = 2 bytes
        val_bytes_len = self.chunk_tokens * self.outlier_k * 2  # FP16 = 2 bytes

        # 標定切點
        p_scale = scale_bytes_len
        p_min = p_scale + min_bytes_len
        p_idx = p_min + idx_bytes_len
        p_val = p_idx + val_bytes_len

        scale = compressed[:p_scale].contiguous().view(torch.float16).reshape(self.chunk_tokens, num_groups)
        quant_min = compressed[p_scale:p_min].contiguous().view(torch.float16).reshape(self.chunk_tokens, num_groups)
        outlier_indices = compressed[p_min:p_idx].contiguous().view(torch.int16).reshape(self.chunk_tokens, self.outlier_k)
        outlier_vals = compressed[p_idx:p_val].contiguous().view(torch.float16).reshape(self.chunk_tokens, self.outlier_k)

        quantized_dim = self.hidden_dim // 2
        quantized = compressed[p_val:].contiguous().reshape(self.chunk_tokens, quantized_dim)

        # 1. Dequantize 主體
        dequantized = self.dequantizer.dequantize(quantized, scale, quant_min)

        # 2. 補回 Outliers
        dequantized.scatter_(1, outlier_indices.to(torch.int64), outlier_vals)

        return dequantized

"""
DeepSpeed Original Residual Outlier INT4
"""
import torch
from typing import Optional
from deepspeed.inference.quantization.utils import Quantizer, DeQuantizer

class DSResidualOutlierInt4Codec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int, outlier_k: int = 32, group_size: int = 128):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        assert hidden_dim % group_size == 0, "hidden_dim must be divisible by group_size"

        self.outlier_k = outlier_k
        self.quant_config = {
            'num_bits': 4,
            'group_size': group_size,
            'group_dim': 1,
            'symmetric': False
        }

        self.quantizer = Quantizer(self.quant_config)
        self.dequantizer = DeQuantizer(self.quant_config, dtype=torch.float16)

        self.encode_prev_states = {}
        self.decode_prev_states = {}

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        state_key = int(global_block_id)

        if layer_idx == 0:
            self.encode_prev_states[state_key] = chunk_to_compress.clone()
            payload_1d = chunk_to_compress.contiguous().view(torch.uint8).reshape(-1)
            return EncodedChunk(payload=payload_1d, actual_bytes=payload_1d.numel())

        # 1. 算殘差
        residual = chunk_to_compress - self.encode_prev_states[state_key]

        # 2. 抓出 Outlier (離群值)
        abs_vals = residual.abs()
        _, outlier_indices = torch.topk(abs_vals, self.outlier_k, dim=1)
        outlier_vals = torch.gather(residual, 1, outlier_indices)

        # 3. 將 Outlier 挖空為 0
        residual_zeroed = residual.clone()
        residual_zeroed.scatter_(1, outlier_indices, 0.0)

        # 4. 針對挖空後的資料進行 DeepSpeed INT4 量化
        quantized, scale, quant_min = self.quantizer.quantize(residual_zeroed)
        self.encode_prev_states[state_key] = chunk_to_compress.clone()

        # 5. 打包序列化
        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        min_bytes = quant_min.contiguous().view(torch.uint8).reshape(-1)
        idx_bytes = outlier_indices.to(torch.int16).contiguous().view(torch.uint8).reshape(-1)
        val_bytes = outlier_vals.contiguous().view(torch.uint8).reshape(-1)
        quantized_bytes = quantized.contiguous().view(torch.uint8).reshape(-1)

        payload = torch.cat([scale_bytes, min_bytes, idx_bytes, val_bytes, quantized_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        state_key = int(global_block_id)

        if layer_idx == 0:
            reconstructed = compressed.contiguous().view(torch.float16).reshape(self.chunk_tokens, self.hidden_dim)
            self.decode_prev_states[state_key] = reconstructed.clone()
            return reconstructed

        num_groups = self.hidden_dim // self.quant_config['group_size']
        scale_bytes_len = self.chunk_tokens * num_groups * 2
        min_bytes_len = self.chunk_tokens * num_groups * 2
        idx_bytes_len = self.chunk_tokens * self.outlier_k * 2  # INT16 (2 bytes)
        val_bytes_len = self.chunk_tokens * self.outlier_k * 2  # FP16 (2 bytes)

        p_scale = scale_bytes_len
        p_min = p_scale + min_bytes_len
        p_idx = p_min + idx_bytes_len
        p_val = p_idx + val_bytes_len

        scale = compressed[:p_scale].contiguous().view(torch.float16).reshape(self.chunk_tokens, num_groups)
        quant_min = compressed[p_scale:p_min].contiguous().view(torch.float16).reshape(self.chunk_tokens, num_groups)

        outlier_indices = compressed[p_min:p_idx].contiguous().view(torch.int16).reshape(self.chunk_tokens, self.outlier_k)
        outlier_vals = compressed[p_idx:p_val].contiguous().view(torch.float16).reshape(self.chunk_tokens, self.outlier_k)

        quantized_dim = self.hidden_dim // 2
        quantized = compressed[p_val:].contiguous().reshape(self.chunk_tokens, quantized_dim)

        # 1. DeepSpeed 反量化
        residual = self.dequantizer.dequantize(quantized, scale, quant_min)

        # 2. 補回 Outlier (離群值)
        residual.scatter_(1, outlier_indices.to(torch.int64), outlier_vals)

        # 3. 加上上一層的基準值
        reconstructed = self.decode_prev_states[state_key] + residual
        self.decode_prev_states[state_key] = reconstructed.clone()

        return reconstructed

"""
Deepspeed Original Residual INT8 LZ4
"""
class DSResidualInt8LZ4Codec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int, group_size: int = None):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        if group_size is None:
            group_size = self.hidden_dim
        assert hidden_dim % group_size == 0, "hidden_dim must be divisible by group_size"

        self.quant_config = {
            'num_bits': 8,
            'group_size': group_size,
            'group_dim': 1,
            'symmetric': False
        }

        self.quantizer = Quantizer(self.quant_config)
        self.dequantizer = DeQuantizer(self.quant_config, dtype=torch.float16)

        self.encode_prev_states = {}
        self.decode_prev_states = {}

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        state_key = int(global_block_id)

        if layer_idx == 0:
            self.encode_prev_states[state_key] = chunk_to_compress.clone()
            payload_1d = chunk_to_compress.contiguous().view(torch.uint8).reshape(-1)
            return EncodedChunk(payload=payload_1d, actual_bytes=payload_1d.numel())

        # 1. 計算殘差 (Residual)
        residual = chunk_to_compress - self.encode_prev_states[state_key]

        # 2. DeepSpeed INT8 量化
        quantized, scale, quant_min = self.quantizer.quantize(residual)
        self.encode_prev_states[state_key] = chunk_to_compress.clone()

        # 3. LZ4 壓縮 Quantized INT8
        lz4_payload = lz4_compress(quantized)

        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        min_bytes = quant_min.contiguous().view(torch.uint8).reshape(-1)

        # 打包: Scale + Min + LZ4 Payload
        payload = torch.cat([scale_bytes, min_bytes, lz4_payload], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        state_key = int(global_block_id)

        if layer_idx == 0:
            reconstructed = compressed.contiguous().view(torch.float16).reshape(self.chunk_tokens, self.hidden_dim)
            self.decode_prev_states[state_key] = reconstructed.clone()
            return reconstructed

        num_groups = self.hidden_dim // self.quant_config['group_size']
        scale_bytes_len = self.chunk_tokens * num_groups * 2
        min_bytes_len = self.chunk_tokens * num_groups * 2

        p_scale = scale_bytes_len
        p_min = p_scale + min_bytes_len

        scale = compressed[:p_scale].contiguous().view(torch.float16).reshape(self.chunk_tokens, num_groups)
        quant_min = compressed[p_scale:p_min].contiguous().view(torch.float16).reshape(self.chunk_tokens, num_groups)

        # 1. 解壓 LZ4
        lz4_payload = compressed[p_min:]
        decompressed_q_1d = lz4_decompress(lz4_payload)
        quantized = decompressed_q_1d.reshape(self.chunk_tokens, self.hidden_dim)

        # 2. DeepSpeed 反量化
        residual = self.dequantizer.dequantize(quantized, scale, quant_min)

        # 3. 加上上一層的基準值
        reconstructed = self.decode_prev_states[state_key] + residual
        self.decode_prev_states[state_key] = reconstructed.clone()

        return reconstructed

"""
DeepSpeed Original Residual INT8 + ZSTD Codec
"""
class DSResidualInt8ZstdCodec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int, group_size: int = None):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        if group_size is None:
            group_size = self.hidden_dim
        assert hidden_dim % group_size == 0, "hidden_dim must be divisible by group_size"

        self.quant_config = {
            'num_bits': 8,
            'group_size': group_size,
            'group_dim': 1,
            'symmetric': False
        }
        self.quantizer = Quantizer(self.quant_config)
        self.dequantizer = DeQuantizer(self.quant_config, dtype=torch.float16)

        self.encode_prev_states = {}
        self.decode_prev_states = {}

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        state_key = int(global_block_id)

        if layer_idx == 0:
            self.encode_prev_states[state_key] = chunk_to_compress.clone()
            payload_1d = chunk_to_compress.contiguous().view(torch.uint8).reshape(-1)
            return EncodedChunk(payload=payload_1d, actual_bytes=payload_1d.numel())

        # 1. 算殘差
        residual = chunk_to_compress - self.encode_prev_states[state_key]

        # 2. DeepSpeed INT8 量化
        quantized, scale, quant_min = self.quantizer.quantize(residual)
        self.encode_prev_states[state_key] = chunk_to_compress.clone()

        # 3. ZSTD 壓縮 Quantized INT8
        zstd_payload = zstd_compress(quantized)

        # 4. 序列化打包
        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        min_bytes = quant_min.contiguous().view(torch.uint8).reshape(-1)
        payload = torch.cat([scale_bytes, min_bytes, zstd_payload], dim=0)

        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        state_key = int(global_block_id)

        if layer_idx == 0:
            reconstructed = compressed.contiguous().view(torch.float16).reshape(self.chunk_tokens, self.hidden_dim)
            self.decode_prev_states[state_key] = reconstructed.clone()
            return reconstructed

        num_groups = self.hidden_dim // self.quant_config['group_size']
        scale_bytes_len = self.chunk_tokens * num_groups * 2
        min_bytes_len = self.chunk_tokens * num_groups * 2

        p_scale = scale_bytes_len
        p_min = p_scale + min_bytes_len

        scale = compressed[:p_scale].contiguous().view(torch.float16).reshape(self.chunk_tokens, num_groups)
        quant_min = compressed[p_scale:p_min].contiguous().view(torch.float16).reshape(self.chunk_tokens, num_groups)

        # 1. ZSTD 解壓縮
        zstd_payload = compressed[p_min:]
        decompressed_q_1d = zstd_decompress(zstd_payload)
        quantized = decompressed_q_1d.reshape(self.chunk_tokens, self.hidden_dim)

        # 2. DeepSpeed 反量化
        residual = self.dequantizer.dequantize(quantized, scale, quant_min)

        # 3. 加上上一層的基準值
        reconstructed = self.decode_prev_states[state_key] + residual
        self.decode_prev_states[state_key] = reconstructed.clone()

        return reconstructed

"""
DeepSpeed Original Residual INT8 + XOR + ZSTD Codec
"""
class DSResidualInt8XORZstdCodec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int, group_size: int = None):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        if group_size is None:
            group_size = self.hidden_dim
        assert hidden_dim % group_size == 0, "hidden_dim must be divisible by group_size"

        self.quant_config = {
            'num_bits': 8,
            'group_size': group_size,
            'group_dim': 1,
            'symmetric': False
        }
        self.quantizer = Quantizer(self.quant_config)
        self.dequantizer = DeQuantizer(self.quant_config, dtype=torch.float16)

        # 狀態管理字典 (記錄 FP16 基準與 INT8 量化結果)
        self.encode_prev_states = {}
        self.encode_quantized_states = {}

        self.decode_prev_states = {}
        self.decode_quantized_states = {}

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        state_key = int(global_block_id)

        if layer_idx == 0:
            self.encode_prev_states[state_key] = chunk_to_compress.clone()
            self.encode_quantized_states[state_key] = torch.zeros(
                self.chunk_tokens, self.hidden_dim,
                dtype=torch.int8, device=chunk_to_compress.device
            )

            payload_1d = chunk_to_compress.contiguous().view(torch.uint8).reshape(-1)
            return EncodedChunk(payload=payload_1d, actual_bytes=payload_1d.numel())

        # 1. 算殘差
        residual = chunk_to_compress - self.encode_prev_states[state_key]

        # 2. DeepSpeed INT8 量化
        quantized, scale, quant_min = self.quantizer.quantize(residual)

        # 3. XOR 神技：跟上一層的 INT8 做 XOR，大量刷 0
        xor_quantized = torch.bitwise_xor(quantized, self.encode_quantized_states[state_key])

        # 更新下一層要用的狀態
        self.encode_prev_states[state_key] = chunk_to_compress.clone()
        self.encode_quantized_states[state_key] = quantized.clone()

        # 4. ZSTD 壓縮 XOR 過後的資料
        zstd_payload = zstd_compress(xor_quantized)

        # 5. 打包序列化
        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        min_bytes = quant_min.contiguous().view(torch.uint8).reshape(-1)
        payload = torch.cat([scale_bytes, min_bytes, zstd_payload], dim=0)

        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        state_key = int(global_block_id)

        if layer_idx == 0:
            reconstructed = compressed.contiguous().view(torch.float16).reshape(self.chunk_tokens, self.hidden_dim)
            self.decode_prev_states[state_key] = reconstructed.clone()
            self.decode_quantized_states[state_key] = torch.zeros(
                self.chunk_tokens, self.hidden_dim,
                dtype=torch.int8, device=compressed.device
            )
            return reconstructed

        num_groups = self.hidden_dim // self.quant_config['group_size']
        scale_bytes_len = self.chunk_tokens * num_groups * 2
        min_bytes_len = self.chunk_tokens * num_groups * 2

        p_scale = scale_bytes_len
        p_min = p_scale + min_bytes_len

        scale = compressed[:p_scale].contiguous().view(torch.float16).reshape(self.chunk_tokens, num_groups)
        quant_min = compressed[p_scale:p_min].contiguous().view(torch.float16).reshape(self.chunk_tokens, num_groups)

        # 1. ZSTD 解壓縮
        zstd_payload = compressed[p_min:]
        decompressed_zstd_1d = zstd_decompress(zstd_payload)
        xor_quantized = decompressed_zstd_1d.reshape(self.chunk_tokens, self.hidden_dim)

        # 2. 反轉 XOR：再跟上一層的 INT8 XOR 一次，還原回真實的 INT8 量化結果
        quantized = torch.bitwise_xor(xor_quantized, self.decode_quantized_states[state_key])

        # 3. DeepSpeed 反量化
        residual = self.dequantizer.dequantize(quantized, scale, quant_min)

        # 4. 加上上一層的基準值
        reconstructed = self.decode_prev_states[state_key] + residual

        # 刷新狀態
        self.decode_prev_states[state_key] = reconstructed.clone()
        self.decode_quantized_states[state_key] = quantized.clone()

        return reconstructed

"""
Custom Outlier INT2
"""
class OutlierInt2Codec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int, outlier_k: int = 32):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        # 為了將 4 個 2-bit 塞進 1 個 byte，確保 hidden_dim 可以被 4 整除
        assert hidden_dim % 4 == 0, "hidden_dim must be divisible by 4 for INT2 packing"
        self.outlier_k = outlier_k

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        # 1. 抓出 Outlier
        abs_vals = chunk_to_compress.abs()
        _, outlier_indices = torch.topk(abs_vals, self.outlier_k, dim=1)
        outlier_vals = torch.gather(chunk_to_compress, 1, outlier_indices)

        # 2. 將 Outlier 的位置設為 0
        chunk_zeroed = chunk_to_compress.clone()
        chunk_zeroed.scatter_(1, outlier_indices, 0.0)

        # 3. 剩餘部分做 INT2 量化 (範圍為 -2 到 1)
        abs_max = chunk_zeroed.abs().amax(dim=1, keepdim=True)
        scale = (abs_max / 1.0).clamp(min=1e-5)
        quantized = torch.round(chunk_zeroed / scale).clamp(-2, 1).to(torch.int8)

        # 4. Bit-Packing (將 4 個 2-bit 合併成 1 個 UINT8)
        q_u = quantized.to(torch.uint8) & 0x03
        p0 = (q_u[:, 0::4] & 0x03) << 6
        p1 = (q_u[:, 1::4] & 0x03) << 4
        p2 = (q_u[:, 2::4] & 0x03) << 2
        p3 = (q_u[:, 3::4] & 0x03)
        packed = p0 | p1 | p2 | p3

        # 5. 打包 Payload
        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        idx_bytes = outlier_indices.to(torch.int16).contiguous().view(torch.uint8).reshape(-1)
        val_bytes = outlier_vals.contiguous().view(torch.uint8).reshape(-1)
        packed_bytes = packed.contiguous().view(torch.uint8).reshape(-1)

        payload = torch.cat([scale_bytes, idx_bytes, val_bytes, packed_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        scale_bytes_len = self.chunk_tokens * 2
        idx_bytes_len = self.chunk_tokens * self.outlier_k * 2  # INT16
        val_bytes_len = self.chunk_tokens * self.outlier_k * 2  # FP16
        packed_bytes_len = self.chunk_tokens * (self.hidden_dim // 4)

        p_scale = scale_bytes_len
        p_idx = p_scale + idx_bytes_len
        p_val = p_idx + val_bytes_len

        scale = compressed[:p_scale].contiguous().view(torch.float16).reshape(self.chunk_tokens, 1)
        outlier_indices = compressed[p_scale:p_idx].contiguous().view(torch.int16).reshape(self.chunk_tokens, self.outlier_k)
        outlier_vals = compressed[p_idx:p_val].contiguous().view(torch.float16).reshape(self.chunk_tokens, self.outlier_k)
        packed = compressed[p_val : p_val + packed_bytes_len].contiguous().view(torch.uint8).reshape(self.chunk_tokens, self.hidden_dim // 4)

        # 1. Bit-Unpacking
        p0 = (packed >> 6) & 0x03
        p1 = (packed >> 4) & 0x03
        p2 = (packed >> 2) & 0x03
        p3 = packed & 0x03

        # 2. Sign Extension (將無符號 2-bit 轉回有符號 INT8，利用 shift 技巧)
        q0 = (p0.to(torch.int8) << 6) >> 6
        q1 = (p1.to(torch.int8) << 6) >> 6
        q2 = (p2.to(torch.int8) << 6) >> 6
        q3 = (p3.to(torch.int8) << 6) >> 6

        # 將拆解出來的 4 組數值依序交錯疊合回去
        quantized = torch.stack([q0, q1, q2, q3], dim=-1).reshape(self.chunk_tokens, self.hidden_dim)

        # 3. Dequantization 主體
        dequantized = quantized.to(torch.float16) * scale

        # 4. 補回 Outliers
        dequantized.scatter_(1, outlier_indices.to(torch.int64), outlier_vals)

        return dequantized

"""
Custom Outlier INT1 (Binary Quantization)
"""
class OutlierInt1Codec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int, outlier_k: int = 32):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        # 為了將 8 個 1-bit 塞進 1 個 byte，確保 hidden_dim 可以被 8 整除
        assert hidden_dim % 8 == 0, "hidden_dim must be divisible by 8 for INT1 packing"
        self.outlier_k = outlier_k

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        # 1. 抓出 Outlier
        abs_vals = chunk_to_compress.abs()
        _, outlier_indices = torch.topk(abs_vals, self.outlier_k, dim=1)
        outlier_vals = torch.gather(chunk_to_compress, 1, outlier_indices)

        # 2. 將 Outlier 的位置設為 0
        chunk_zeroed = chunk_to_compress.clone()
        chunk_zeroed.scatter_(1, outlier_indices, 0.0)

        # 3. 剩餘部分做 INT1 變換 (二元量化: >= 0 記為 1，< 0 記為 0)
        abs_max = chunk_zeroed.abs().amax(dim=1, keepdim=True)
        scale = abs_max.clamp(min=1e-5)
        quantized = (chunk_zeroed >= 0).to(torch.uint8)

        # 4. Bit-Packing (將 8 個 1-bit 合併成 1 個 UINT8)
        p0 = (quantized[:, 0::8] & 0x01) << 7
        p1 = (quantized[:, 1::8] & 0x01) << 6
        p2 = (quantized[:, 2::8] & 0x01) << 5
        p3 = (quantized[:, 3::8] & 0x01) << 4
        p4 = (quantized[:, 4::8] & 0x01) << 3
        p5 = (quantized[:, 5::8] & 0x01) << 2
        p6 = (quantized[:, 6::8] & 0x01) << 1
        p7 = (quantized[:, 7::8] & 0x01)
        packed = p0 | p1 | p2 | p3 | p4 | p5 | p6 | p7

        # 5. 打包 Payload
        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        idx_bytes = outlier_indices.to(torch.int16).contiguous().view(torch.uint8).reshape(-1)
        val_bytes = outlier_vals.contiguous().view(torch.uint8).reshape(-1)
        packed_bytes = packed.contiguous().view(torch.uint8).reshape(-1)

        payload = torch.cat([scale_bytes, idx_bytes, val_bytes, packed_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        scale_bytes_len = self.chunk_tokens * 2
        idx_bytes_len = self.chunk_tokens * self.outlier_k * 2  # INT16
        val_bytes_len = self.chunk_tokens * self.outlier_k * 2  # FP16
        packed_bytes_len = self.chunk_tokens * (self.hidden_dim // 8)

        p_scale = scale_bytes_len
        p_idx = p_scale + idx_bytes_len
        p_val = p_idx + val_bytes_len

        scale = compressed[:p_scale].contiguous().view(torch.float16).reshape(self.chunk_tokens, 1)
        outlier_indices = compressed[p_scale:p_idx].contiguous().view(torch.int16).reshape(self.chunk_tokens, self.outlier_k)
        outlier_vals = compressed[p_idx:p_val].contiguous().view(torch.float16).reshape(self.chunk_tokens, self.outlier_k)
        packed = compressed[p_val : p_val + packed_bytes_len].contiguous().view(torch.uint8).reshape(self.chunk_tokens, self.hidden_dim // 8)

        # 1. Bit-Unpacking (逐個 bit 拆解回來)
        q0 = (packed >> 7) & 0x01
        q1 = (packed >> 6) & 0x01
        q2 = (packed >> 5) & 0x01
        q3 = (packed >> 4) & 0x01
        q4 = (packed >> 3) & 0x01
        q5 = (packed >> 2) & 0x01
        q6 = (packed >> 1) & 0x01
        q7 = packed & 0x01

        # 2. 將拆解出來的 8 組數值依序交錯疊合回去
        quantized = torch.stack([q0, q1, q2, q3, q4, q5, q6, q7], dim=-1).reshape(self.chunk_tokens, self.hidden_dim)

        # 3. Dequantization 主體 (1-bit 還原：0 對應 -scale，1 對應 +scale)
        # 公式推導： quantized * 2.0 - 1.0 => (0 * 2 - 1 = -1), (1 * 2 - 1 = 1)
        dequantized = (quantized.to(torch.float16) * 2.0 - 1.0) * scale

        # 4. 補回 Outliers
        dequantized.scatter_(1, outlier_indices.to(torch.int64), outlier_vals)

        return dequantized

"""
HS Symmetric INT2
"""
class SymINT2Codec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        assert hidden_dim % 4 == 0, "hidden_dim must be divisible by 4 for INT2 packing"

    def _encode_body(self, body: torch.Tensor):
        scale = body.abs().amax(dim=1, keepdim=True).clamp(min=1e-5).to(torch.float16)
        ternary = torch.round(body / scale).clamp(-1, 1).to(torch.int8)

        # Ternary code map: 00 -> -1, 01 -> 0, 10 -> +1, 11 is reserved and never emitted.
        codes = (ternary + 1).to(torch.uint8)
        packed = _pack_uint2_sequential(codes)
        return scale, packed

    def _decode_body(self, scale: torch.Tensor, packed: torch.Tensor) -> torch.Tensor:
        return get_quantizer_module().dequantize_sym_int2_to_half_experimental(
            packed, scale, self.chunk_tokens, self.hidden_dim)

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        scale, packed = self._encode_body(chunk_to_compress)

        # Payload: [chunk_tokens FP16 scales][packed ternary INT2 body].
        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        packed_bytes = packed.contiguous().view(torch.uint8).reshape(-1)
        payload = torch.cat([scale_bytes, packed_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        scale_bytes_len = self.chunk_tokens * 2
        packed_bytes_len = self.chunk_tokens * (self.hidden_dim // 4)

        scale = compressed[:scale_bytes_len].contiguous().view(torch.float16).reshape(self.chunk_tokens)
        packed = compressed[scale_bytes_len : scale_bytes_len + packed_bytes_len].contiguous().view(
            torch.uint8).reshape(self.chunk_tokens, self.hidden_dim // 4)

        return self._decode_body(scale, packed)

"""
HS Asymmetric INT2
"""
class AsymINT2Codec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        assert hidden_dim % 4 == 0, "hidden_dim must be divisible by 4 for INT2 packing"

    def _encode_body(self, body: torch.Tensor):
        min_value = body.amin(dim=1, keepdim=True).to(torch.float16)
        max_value = body.amax(dim=1, keepdim=True).to(torch.float16)
        scale = ((max_value - min_value) / 3.0).clamp(min=1e-5).to(torch.float16)
        quantized = torch.round((body - min_value) / scale).clamp(0, 3).to(torch.uint8)
        packed = _pack_uint2_sequential(quantized)
        return scale, min_value, packed

    def _decode_body(self, scale: torch.Tensor, min_value: torch.Tensor, packed: torch.Tensor) -> torch.Tensor:
        return get_quantizer_module().dequantize_asym_int2_to_half_experimental(
            packed, scale, min_value, self.chunk_tokens, self.hidden_dim)

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        scale, min_value, packed = self._encode_body(chunk_to_compress)

        # Payload: [chunk_tokens FP16 scales][chunk_tokens FP16 mins][packed uint2 body].
        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        min_bytes = min_value.contiguous().view(torch.uint8).reshape(-1)
        packed_bytes = packed.contiguous().view(torch.uint8).reshape(-1)
        payload = torch.cat([scale_bytes, min_bytes, packed_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        scale_bytes_len = self.chunk_tokens * 2
        min_bytes_len = self.chunk_tokens * 2
        packed_bytes_len = self.chunk_tokens * (self.hidden_dim // 4)

        p_scale = scale_bytes_len
        p_min = p_scale + min_bytes_len

        scale = compressed[:p_scale].contiguous().view(torch.float16).reshape(self.chunk_tokens)
        min_value = compressed[p_scale:p_min].contiguous().view(torch.float16).reshape(self.chunk_tokens)
        packed = compressed[p_min : p_min + packed_bytes_len].contiguous().view(torch.uint8).reshape(
            self.chunk_tokens, self.hidden_dim // 4)

        return self._decode_body(scale, min_value, packed)

"""
HS Symmetric INT2 With Outliers
"""
class SymINT2OutlierCodec(SymINT2Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int, outlier_k: int = 64):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        assert 0 <= outlier_k <= hidden_dim, "outlier_k must be in [0, hidden_dim]"
        assert hidden_dim <= torch.iinfo(torch.int16).max, "hidden_dim must fit int16 outlier indices"
        self.outlier_k = outlier_k

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        body, outlier_indices, outlier_vals = _extract_token_outliers(chunk_to_compress, self.outlier_k)
        scale, packed = self._encode_body(body)

        # Payload: [FP16 scale][INT16 outlier indices][FP16 outlier values][packed ternary INT2 body].
        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        idx_bytes = outlier_indices.contiguous().view(torch.uint8).reshape(-1)
        val_bytes = outlier_vals.contiguous().view(torch.uint8).reshape(-1)
        packed_bytes = packed.contiguous().view(torch.uint8).reshape(-1)
        payload = torch.cat([scale_bytes, idx_bytes, val_bytes, packed_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        scale_bytes_len = self.chunk_tokens * 2
        idx_bytes_len = self.chunk_tokens * self.outlier_k * 2
        val_bytes_len = self.chunk_tokens * self.outlier_k * 2
        packed_bytes_len = self.chunk_tokens * (self.hidden_dim // 4)

        p_scale = scale_bytes_len
        p_idx = p_scale + idx_bytes_len
        p_val = p_idx + val_bytes_len

        scale = compressed[:p_scale].contiguous().view(torch.float16).reshape(self.chunk_tokens)
        outlier_indices = compressed[p_scale:p_idx].contiguous().view(torch.int16).reshape(
            self.chunk_tokens, self.outlier_k)
        outlier_vals = compressed[p_idx:p_val].contiguous().view(torch.float16).reshape(
            self.chunk_tokens, self.outlier_k)
        packed = compressed[p_val : p_val + packed_bytes_len].contiguous().view(torch.uint8).reshape(
            self.chunk_tokens, self.hidden_dim // 4)

        dequantized = self._decode_body(scale, packed)
        dequantized.scatter_(1, outlier_indices.to(torch.int64), outlier_vals)
        return dequantized

"""
HS Symmetric INT2 With Outliers, Last 4 layers symmetric INT8
"""
class SymINT2OutlierLast4Int8Codec(Codec):
    def __init__(
        self,
        hidden_dim: int,
        chunk_tokens: int,
        num_layers: int,
        outlier_k: int = 32,
        last_n_int8: int = 4,
    ):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        assert 0 <= last_n_int8 <= num_layers, "last_n_int8 must be in [0, num_layers]"

        self.last_n_int8 = last_n_int8

        # 大多數層：sym int2 + outlier
        self.int2_codec = SymINT2OutlierCodec(
            hidden_dim=hidden_dim,
            chunk_tokens=chunk_tokens,
            num_layers=num_layers,
            outlier_k=outlier_k,
        )

        # 最後幾層：sym int8
        self.int8_codec = DSSymInt8Codec(
            hidden_dim=hidden_dim,
            chunk_tokens=chunk_tokens,
            num_layers=num_layers,
        )

    def _use_int8(self, layer_idx: int) -> bool:
        return layer_idx >= (self.num_layers - self.last_n_int8)

    def encode(
        self,
        chunk_to_compress: torch.Tensor,
        layer_idx: int,
        global_block_id: int,
    ) -> EncodedChunk:
        if self._use_int8(layer_idx):
            return self.int8_codec.encode(chunk_to_compress, layer_idx, global_block_id)
        return self.int2_codec.encode(chunk_to_compress, layer_idx, global_block_id)

    def decode(
        self,
        compressed: torch.Tensor,
        anchor: Optional[torch.Tensor],
        layer_idx: int,
        global_block_id: int,
    ) -> torch.Tensor:
        if self._use_int8(layer_idx):
            return self.int8_codec.decode(compressed, anchor, layer_idx, global_block_id)
        return self.int2_codec.decode(compressed, anchor, layer_idx, global_block_id)

"""
HS Symmetric INT2 With Outliers, Layer 0 FP16
"""
class SymINT2OutlierLayer0FP16Codec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        self.fp16_codec = FP16Codec(hidden_dim, chunk_tokens, num_layers)
        self.int2_codec = SymINT2OutlierCodec(
            hidden_dim=hidden_dim,
            chunk_tokens=chunk_tokens,
            num_layers=num_layers,
            outlier_k=8,
        )

    def _use_fp16(self, layer_idx: int) -> bool:
        return layer_idx == 0

    def encode(
        self,
        chunk_to_compress: torch.Tensor,
        layer_idx: int,
        global_block_id: int,
    ) -> EncodedChunk:
        if self._use_fp16(layer_idx):
            return self.fp16_codec.encode(chunk_to_compress, layer_idx, global_block_id)
        return self.int2_codec.encode(chunk_to_compress, layer_idx, global_block_id)

    def decode(
        self,
        compressed: torch.Tensor,
        anchor: Optional[torch.Tensor],
        layer_idx: int,
        global_block_id: int,
    ) -> torch.Tensor:
        if self._use_fp16(layer_idx):
            return self.fp16_codec.decode(compressed, anchor, layer_idx, global_block_id)
        return self.int2_codec.decode(compressed, anchor, layer_idx, global_block_id)

"""
HS Asymmetric INT2 With Outliers
"""
class AsymINT2OutlierCodec(AsymINT2Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int, outlier_k: int = 64):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        assert 0 <= outlier_k <= hidden_dim, "outlier_k must be in [0, hidden_dim]"
        assert hidden_dim <= torch.iinfo(torch.int16).max, "hidden_dim must fit int16 outlier indices"
        self.outlier_k = outlier_k

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        body, outlier_indices, outlier_vals = _extract_token_outliers(chunk_to_compress, self.outlier_k)
        scale, min_value, packed = self._encode_body(body)

        # Payload: [FP16 scale][FP16 min][INT16 outlier indices][FP16 outlier values][packed uint2 body].
        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        min_bytes = min_value.contiguous().view(torch.uint8).reshape(-1)
        idx_bytes = outlier_indices.contiguous().view(torch.uint8).reshape(-1)
        val_bytes = outlier_vals.contiguous().view(torch.uint8).reshape(-1)
        packed_bytes = packed.contiguous().view(torch.uint8).reshape(-1)
        payload = torch.cat([scale_bytes, min_bytes, idx_bytes, val_bytes, packed_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        scale_bytes_len = self.chunk_tokens * 2
        min_bytes_len = self.chunk_tokens * 2
        idx_bytes_len = self.chunk_tokens * self.outlier_k * 2
        val_bytes_len = self.chunk_tokens * self.outlier_k * 2
        packed_bytes_len = self.chunk_tokens * (self.hidden_dim // 4)

        p_scale = scale_bytes_len
        p_min = p_scale + min_bytes_len
        p_idx = p_min + idx_bytes_len
        p_val = p_idx + val_bytes_len

        scale = compressed[:p_scale].contiguous().view(torch.float16).reshape(self.chunk_tokens)
        min_value = compressed[p_scale:p_min].contiguous().view(torch.float16).reshape(self.chunk_tokens)
        outlier_indices = compressed[p_min:p_idx].contiguous().view(torch.int16).reshape(
            self.chunk_tokens, self.outlier_k)
        outlier_vals = compressed[p_idx:p_val].contiguous().view(torch.float16).reshape(
            self.chunk_tokens, self.outlier_k)
        packed = compressed[p_val : p_val + packed_bytes_len].contiguous().view(torch.uint8).reshape(
            self.chunk_tokens, self.hidden_dim // 4)

        dequantized = self._decode_body(scale, min_value, packed)
        dequantized.scatter_(1, outlier_indices.to(torch.int64), outlier_vals)
        return dequantized

"""
HS Asymmetric INT2 With Outliers, Layer 0 FP16
"""
class AsymINT2OutlierLayer0FP16Codec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        self.fp16_codec = FP16Codec(hidden_dim, chunk_tokens, num_layers)
        self.int2_codec = AsymINT2OutlierCodec(
            hidden_dim=hidden_dim,
            chunk_tokens=chunk_tokens,
            num_layers=num_layers,
            outlier_k=8,
        )

    def _use_fp16(self, layer_idx: int) -> bool:
        return layer_idx == 0

    def encode(
        self,
        chunk_to_compress: torch.Tensor,
        layer_idx: int,
        global_block_id: int,
    ) -> EncodedChunk:
        if self._use_fp16(layer_idx):
            return self.fp16_codec.encode(chunk_to_compress, layer_idx, global_block_id)
        return self.int2_codec.encode(chunk_to_compress, layer_idx, global_block_id)

    def decode(
        self,
        compressed: torch.Tensor,
        anchor: Optional[torch.Tensor],
        layer_idx: int,
        global_block_id: int,
    ) -> torch.Tensor:
        if self._use_fp16(layer_idx):
            return self.fp16_codec.decode(compressed, anchor, layer_idx, global_block_id)
        return self.int2_codec.decode(compressed, anchor, layer_idx, global_block_id)

"""
HS Asymmetric INT2 with Outliers + Last 4 Layers FP16 with Outliers
"""
class AsymINT2OutlierLast4FP16Codec(AsymINT2Codec):
    def __init__(
        self,
        hidden_dim: int,
        chunk_tokens: int,
        num_layers: int,
        outlier_k: int = 32,
        last_n_fp16: int = 4,
    ):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        assert 0 <= outlier_k <= hidden_dim, "outlier_k must be in [0, hidden_dim]"
        assert hidden_dim <= torch.iinfo(torch.int16).max, "hidden_dim must fit int16 outlier indices"
        assert 0 <= last_n_fp16 <= num_layers, "last_n_fp16 must be in [0, num_layers]"

        self.outlier_k = outlier_k
        self.last_n_fp16 = last_n_fp16
        self.fp16_fallback = FP16Codec(hidden_dim, chunk_tokens, num_layers) if last_n_fp16 > 0 else None

    def _use_fp16(self, layer_idx: int) -> bool:
        return self.last_n_fp16 > 0 and layer_idx >= (self.num_layers - self.last_n_fp16)

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        if self._use_fp16(layer_idx):
            return self.fp16_fallback.encode(chunk_to_compress, layer_idx, global_block_id)

        body, outlier_indices, outlier_vals = _extract_token_outliers(chunk_to_compress, self.outlier_k)
        scale, min_value, packed = self._encode_body(body)

        # Payload: [FP16 scale][FP16 min][INT16 outlier indices][FP16 outlier values][packed uint2 body].
        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        min_bytes = min_value.contiguous().view(torch.uint8).reshape(-1)
        idx_bytes = outlier_indices.contiguous().view(torch.uint8).reshape(-1)
        val_bytes = outlier_vals.contiguous().view(torch.uint8).reshape(-1)
        packed_bytes = packed.contiguous().view(torch.uint8).reshape(-1)
        payload = torch.cat([scale_bytes, min_bytes, idx_bytes, val_bytes, packed_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        if self._use_fp16(layer_idx):
            return self.fp16_fallback.decode(compressed, anchor, layer_idx, global_block_id)

        scale_bytes_len = self.chunk_tokens * 2
        min_bytes_len = self.chunk_tokens * 2
        idx_bytes_len = self.chunk_tokens * self.outlier_k * 2
        val_bytes_len = self.chunk_tokens * self.outlier_k * 2
        packed_bytes_len = self.chunk_tokens * (self.hidden_dim // 4)

        p_scale = scale_bytes_len
        p_min = p_scale + min_bytes_len
        p_idx = p_min + idx_bytes_len
        p_val = p_idx + val_bytes_len

        scale = compressed[:p_scale].contiguous().view(torch.float16).reshape(self.chunk_tokens)
        min_value = compressed[p_scale:p_min].contiguous().view(torch.float16).reshape(self.chunk_tokens)
        outlier_indices = compressed[p_min:p_idx].contiguous().view(torch.int16).reshape(
            self.chunk_tokens, self.outlier_k
        )
        outlier_vals = compressed[p_idx:p_val].contiguous().view(torch.float16).reshape(
            self.chunk_tokens, self.outlier_k
        )
        packed = compressed[p_val:p_val + packed_bytes_len].contiguous().view(torch.uint8).reshape(
            self.chunk_tokens, self.hidden_dim // 4
        )

        dequantized = self._decode_body(scale, min_value, packed)
        dequantized.scatter_(1, outlier_indices.to(torch.int64), outlier_vals)
        return dequantized
"""
HS Sign INT1
"""
class SignCodec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        assert hidden_dim % 8 == 0, "hidden_dim must be divisible by 8 for INT1 packing"

    def _encode_body(self, body: torch.Tensor):
        scale = body.abs().amax(dim=1, keepdim=True).clamp(min=1e-5).to(torch.float16)

        # Sign bit map: 0 -> -1, 1 -> +1.
        bits = (body >= 0).to(torch.uint8)
        packed = _pack_sign_int1_sequential(bits)
        return scale, packed

    def _decode_body(self, scale: torch.Tensor, packed: torch.Tensor) -> torch.Tensor:
        return get_quantizer_module().dequantize_sign_int1_to_half_experimental(
            packed, scale, self.chunk_tokens, self.hidden_dim)

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        scale, packed = self._encode_body(chunk_to_compress)

        # Payload: [chunk_tokens FP16 scales][packed sign INT1 body].
        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        packed_bytes = packed.contiguous().view(torch.uint8).reshape(-1)
        payload = torch.cat([scale_bytes, packed_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        scale_bytes_len = self.chunk_tokens * 2
        packed_bytes_len = self.chunk_tokens * (self.hidden_dim // 8)

        scale = compressed[:scale_bytes_len].contiguous().view(torch.float16).reshape(self.chunk_tokens)
        packed = compressed[scale_bytes_len : scale_bytes_len + packed_bytes_len].contiguous().view(
            torch.uint8).reshape(self.chunk_tokens, self.hidden_dim // 8)

        return self._decode_body(scale, packed)

"""
HS Sign INT1 With Outliers
"""
class SignOutlierCodec(SignCodec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int, outlier_k: int = 32):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        assert 0 <= outlier_k <= hidden_dim, "outlier_k must be in [0, hidden_dim]"
        assert hidden_dim <= torch.iinfo(torch.int16).max, "hidden_dim must fit int16 outlier indices"
        self.outlier_k = outlier_k

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        body, outlier_indices, outlier_vals = _extract_token_outliers(chunk_to_compress, self.outlier_k)
        scale, packed = self._encode_body(body)

        # Payload: [FP16 scale][INT16 outlier indices][FP16 outlier values][packed sign INT1 body].
        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        idx_bytes = outlier_indices.contiguous().view(torch.uint8).reshape(-1)
        val_bytes = outlier_vals.contiguous().view(torch.uint8).reshape(-1)
        packed_bytes = packed.contiguous().view(torch.uint8).reshape(-1)
        payload = torch.cat([scale_bytes, idx_bytes, val_bytes, packed_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        scale_bytes_len = self.chunk_tokens * 2
        idx_bytes_len = self.chunk_tokens * self.outlier_k * 2
        val_bytes_len = self.chunk_tokens * self.outlier_k * 2
        packed_bytes_len = self.chunk_tokens * (self.hidden_dim // 8)

        p_scale = scale_bytes_len
        p_idx = p_scale + idx_bytes_len
        p_val = p_idx + val_bytes_len

        scale = compressed[:p_scale].contiguous().view(torch.float16).reshape(self.chunk_tokens)
        outlier_indices = compressed[p_scale:p_idx].contiguous().view(torch.int16).reshape(
            self.chunk_tokens, self.outlier_k)
        outlier_vals = compressed[p_idx:p_val].contiguous().view(torch.float16).reshape(
            self.chunk_tokens, self.outlier_k)
        packed = compressed[p_val : p_val + packed_bytes_len].contiguous().view(torch.uint8).reshape(
            self.chunk_tokens, self.hidden_dim // 8)

        dequantized = self._decode_body(scale, packed)
        dequantized.scatter_(1, outlier_indices.to(torch.int64), outlier_vals)
        return dequantized

"""
DeepSpeed Symmetric INT8
"""
class DSSymInt8Codec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int):
        super().__init__(hidden_dim, chunk_tokens, num_layers)

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        abs_max = chunk_to_compress.abs().amax(dim=1, keepdim=True)
        scale = (abs_max / 127.0).clamp(min=1e-5).to(torch.float16)
        quantized = torch.round(chunk_to_compress / scale).clamp(-128, 127).to(torch.int8)

        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        quantized_bytes = quantized.contiguous().view(torch.uint8).reshape(-1)

        # Payload: [chunk_tokens FP16 scales][chunk_tokens * hidden_dim signed INT8 values].
        payload = torch.cat([scale_bytes, quantized_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        scale_bytes_len = self.chunk_tokens * 2

        scale = compressed[:scale_bytes_len].contiguous().view(torch.float16).reshape(self.chunk_tokens)
        quantized = compressed[scale_bytes_len:].contiguous().view(torch.int8).reshape(self.chunk_tokens,
                                                                                       self.hidden_dim)

        return get_quantizer_module().dequantize_symmetric_int8_to_half_experimental(
            quantized, scale, self.chunk_tokens, self.hidden_dim)

"""
DeepSpeed Symmetric INT4
"""
class DSSymInt4Codec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        assert hidden_dim % 2 == 0, "hidden_dim must be even for INT4 packing"

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        abs_max = chunk_to_compress.abs().amax(dim=1, keepdim=True)
        scale = (abs_max / 7.0).clamp(min=1e-5).to(torch.float16)
        quantized = torch.round(chunk_to_compress / scale).clamp(-8, 7).to(torch.int8)

        half_dim = self.hidden_dim // 2
        # Packed signed INT4 layout per token:
        # byte j high nibble = q[j], low nibble = q[j + hidden_dim / 2].
        q_u = quantized.to(torch.uint8) & 0x0F
        packed = ((q_u[:, :half_dim] & 0x0F) << 4) | (q_u[:, half_dim:] & 0x0F)

        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        packed_bytes = packed.contiguous().view(torch.uint8).reshape(-1)

        payload = torch.cat([scale_bytes, packed_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        scale_bytes_len = self.chunk_tokens * 2
        packed_bytes_len = self.chunk_tokens * (self.hidden_dim // 2)

        scale = compressed[:scale_bytes_len].contiguous().view(torch.float16).reshape(self.chunk_tokens)
        packed = compressed[scale_bytes_len : scale_bytes_len + packed_bytes_len].contiguous().view(
            torch.uint8).reshape(self.chunk_tokens, self.hidden_dim // 2)

        return get_quantizer_module().dequantize_symmetric_int4_to_half_experimental(
            packed, scale, self.chunk_tokens, self.hidden_dim)

"""
HS Per-Channel Asymmetric INT4
"""
class ChannelAsymINT4Codec(Codec):
    """Quantize each hidden channel across all tokens in a chunk to uint4."""

    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        assert hidden_dim % 2 == 0, "hidden_dim must be even for INT4 packing"

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        assert tuple(chunk_to_compress.shape) == (self.chunk_tokens, self.hidden_dim), (
            f"expected chunk shape {(self.chunk_tokens, self.hidden_dim)}, "
            f"got {tuple(chunk_to_compress.shape)}"
        )

        # Each channel shares one range across every token in this chunk. Compute
        # the codes from the stored FP16 metadata so encode and decode use exactly
        # the same quantization grid.
        values = chunk_to_compress.to(torch.float32)
        min_value = values.amin(dim=0, keepdim=True).to(torch.float16)
        max_value = values.amax(dim=0, keepdim=True).to(torch.float16)
        scale = ((max_value - min_value) / 15.0).clamp(min=1e-5).to(torch.float16)
        quantized = torch.round(
            (values - min_value.to(torch.float32)) / scale.to(torch.float32)
        ).clamp(0, 15).to(torch.uint8)

        packed = (quantized[:, 0::2] << 4) | quantized[:, 1::2]
        min_bytes = min_value.contiguous().view(torch.uint8).reshape(-1)
        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        packed_bytes = packed.contiguous().view(torch.uint8).reshape(-1)

        # Payload: [hidden_dim FP16 mins][hidden_dim FP16 scales][packed uint4 values].
        payload = torch.cat([min_bytes, scale_bytes, packed_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        min_bytes_len = self.hidden_dim * 2
        scale_bytes_len = self.hidden_dim * 2
        packed_bytes_len = self.chunk_tokens * (self.hidden_dim // 2)

        p_min = min_bytes_len
        p_scale = p_min + scale_bytes_len
        min_value = compressed[:p_min].contiguous().view(torch.float16).reshape(1, self.hidden_dim)
        scale = compressed[p_min:p_scale].contiguous().view(torch.float16).reshape(1, self.hidden_dim)
        packed = compressed[p_scale:p_scale + packed_bytes_len].contiguous().view(torch.uint8).reshape(
            self.chunk_tokens, self.hidden_dim // 2)

        quantized = torch.empty(
            (self.chunk_tokens, self.hidden_dim), dtype=torch.float16, device=compressed.device)
        quantized[:, 0::2] = (packed >> 4).to(torch.float16)
        quantized[:, 1::2] = (packed & 0x0F).to(torch.float16)
        return quantized * scale + min_value

"""
HS Per-Channel Asymmetric INT2 With Outliers
"""
class PerChannelAsymINT2OutlierCodec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int, outlier_k: int = 8):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        assert hidden_dim % 4 == 0, "hidden_dim must be divisible by 4 for INT2 packing"
        assert 0 <= outlier_k <= hidden_dim, "outlier_k must be in [0, hidden_dim]"
        assert hidden_dim <= torch.iinfo(torch.int16).max, "hidden_dim must fit int16 outlier indices"
        self.outlier_k = outlier_k

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        body, outlier_indices, outlier_vals = _extract_token_outliers(chunk_to_compress, self.outlier_k)

        min_value = body.amin(dim=0, keepdim=True).to(torch.float16)
        max_value = body.amax(dim=0, keepdim=True).to(torch.float16)
        scale = ((max_value - min_value) / 3.0).clamp(min=1e-5).to(torch.float16)

        quantized = torch.round((body - min_value) / scale).clamp(0, 3).to(torch.uint8)
        packed = _pack_uint2_sequential(quantized)

        min_bytes = min_value.contiguous().view(torch.uint8).reshape(-1)
        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        idx_bytes = outlier_indices.contiguous().view(torch.uint8).reshape(-1)
        val_bytes = outlier_vals.contiguous().view(torch.uint8).reshape(-1)
        packed_bytes = packed.contiguous().view(torch.uint8).reshape(-1)

        # Payload: [hidden_dim FP16 mins][hidden_dim FP16 scales][INT16 outlier indices][FP16 outlier values][packed uint2 body].
        payload = torch.cat([min_bytes, scale_bytes, idx_bytes, val_bytes, packed_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        min_bytes_len = self.hidden_dim * 2
        scale_bytes_len = self.hidden_dim * 2
        idx_bytes_len = self.chunk_tokens * self.outlier_k * 2
        val_bytes_len = self.chunk_tokens * self.outlier_k * 2
        packed_bytes_len = self.chunk_tokens * (self.hidden_dim // 4)

        p_min = min_bytes_len
        p_scale = p_min + scale_bytes_len
        p_idx = p_scale + idx_bytes_len
        p_val = p_idx + val_bytes_len

        min_value = compressed[:p_min].contiguous().view(torch.float16).reshape(1, self.hidden_dim)
        scale = compressed[p_min:p_scale].contiguous().view(torch.float16).reshape(1, self.hidden_dim)
        outlier_indices = compressed[p_scale:p_idx].contiguous().view(torch.int16).reshape(self.chunk_tokens, self.outlier_k)
        outlier_vals = compressed[p_idx:p_val].contiguous().view(torch.float16).reshape(self.chunk_tokens, self.outlier_k)
        packed = compressed[p_val:p_val + packed_bytes_len].contiguous().view(torch.uint8).reshape(
            self.chunk_tokens, self.hidden_dim // 4)

        q0 = (packed >> 6) & 0x03
        q1 = (packed >> 4) & 0x03
        q2 = (packed >> 2) & 0x03
        q3 = packed & 0x03

        quantized = torch.empty((self.chunk_tokens, self.hidden_dim), dtype=torch.float16, device=packed.device)
        quantized[:, 0::4] = q0.to(torch.float16)
        quantized[:, 1::4] = q1.to(torch.float16)
        quantized[:, 2::4] = q2.to(torch.float16)
        quantized[:, 3::4] = q3.to(torch.float16)

        dequantized = quantized * scale + min_value
        if self.outlier_k > 0:
            dequantized.scatter_(1, outlier_indices.to(torch.int64), outlier_vals)
        return dequantized

"""
HS Grouped Asymmetric INT2 With Per-Token Top-k INT2-Error Groups Quantized To DS INT4
"""
class GroupedAsymINT2DenseOutlierDSInt4Codec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int, outlier_k: int = 1, group_size: int = 64):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        assert hidden_dim % 4 == 0, "hidden_dim must be divisible by 4 for INT2 packing"
        assert group_size % 4 == 0, "group_size must be divisible by 4 for INT2 packing"
        assert hidden_dim % group_size == 0, "hidden_dim must be divisible by group_size"
        assert outlier_k >= 0, "outlier_k must be >= 0"
        self.outlier_k = outlier_k
        self.group_size = group_size
        self.num_groups = hidden_dim // group_size
        self.int4_quant_config = {
            'num_bits': 4,
            'group_size': group_size,
            'group_dim': 1,
            'symmetric': False,
        }
        self.int4_quantizer = Quantizer(self.int4_quant_config)
        self.int4_dequantizer = DeQuantizer(self.int4_quant_config, dtype=torch.float16)

    def _select_int4_group_mask(self, chunk_to_compress: torch.Tensor) -> torch.Tensor:
        return _select_dense_outlier_groups(
            chunk_to_compress,
            self.group_size,
            outlier_group_k=self.outlier_k,
        )

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        grouped = chunk_to_compress.view(self.chunk_tokens, self.num_groups, self.group_size)
        int4_group_mask = self._select_int4_group_mask(chunk_to_compress)

        int4_groups = grouped[int4_group_mask]
        int2_groups = grouped[~int4_group_mask]

        if int4_groups.numel() > 0:
            int4_quantized, int4_scale, int4_min = self.int4_quantizer.quantize(int4_groups)
        else:
            int4_quantized = torch.empty(0, self.group_size // 2, dtype=torch.uint8, device=chunk_to_compress.device)
            int4_scale = torch.empty(0, 1, dtype=torch.float16, device=chunk_to_compress.device)
            int4_min = torch.empty(0, 1, dtype=torch.float16, device=chunk_to_compress.device)

        if int2_groups.numel() > 0:
            int2_min = int2_groups.amin(dim=-1, keepdim=True).to(torch.float16)
            int2_max = int2_groups.amax(dim=-1, keepdim=True).to(torch.float16)
            int2_scale = ((int2_max - int2_min) / 3.0).clamp(min=1e-5).to(torch.float16)
            int2_quantized = torch.round((int2_groups - int2_min) / int2_scale).clamp(0, 3).to(torch.uint8)
            int2_packed = _pack_uint2_sequential(int2_quantized)
        else:
            int2_min = torch.empty(0, 1, dtype=torch.float16, device=chunk_to_compress.device)
            int2_scale = torch.empty(0, 1, dtype=torch.float16, device=chunk_to_compress.device)
            int2_packed = torch.empty(0, self.group_size // 4, dtype=torch.uint8, device=chunk_to_compress.device)

        group_mask_bytes = int4_group_mask.to(torch.uint8).reshape(-1)
        int4_scale_bytes = int4_scale.contiguous().view(torch.uint8).reshape(-1)
        int4_min_bytes = int4_min.contiguous().view(torch.uint8).reshape(-1)
        int4_quantized_bytes = int4_quantized.contiguous().view(torch.uint8).reshape(-1)
        int2_scale_bytes = int2_scale.contiguous().view(torch.uint8).reshape(-1)
        int2_min_bytes = int2_min.contiguous().view(torch.uint8).reshape(-1)
        int2_packed_bytes = int2_packed.contiguous().view(torch.uint8).reshape(-1)

        # Payload: [group INT4 mask][INT4 scales][INT4 mins][INT4 packed groups][INT2 scales][INT2 mins][INT2 packed groups].
        payload = torch.cat([
            group_mask_bytes,
            int4_scale_bytes,
            int4_min_bytes,
            int4_quantized_bytes,
            int2_scale_bytes,
            int2_min_bytes,
            int2_packed_bytes,
        ], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        mask_bytes_len = self.chunk_tokens * self.num_groups
        int4_group_mask = compressed[:mask_bytes_len].contiguous().view(torch.uint8).reshape(
            self.chunk_tokens, self.num_groups).to(torch.bool)

        num_int4_groups = int(int4_group_mask.sum().item())
        num_int2_groups = self.chunk_tokens * self.num_groups - num_int4_groups

        int4_scale_bytes_len = num_int4_groups * 2
        int4_min_bytes_len = num_int4_groups * 2
        int4_packed_bytes_len = num_int4_groups * (self.group_size // 2)
        int2_scale_bytes_len = num_int2_groups * 2
        int2_min_bytes_len = num_int2_groups * 2
        int2_packed_bytes_len = num_int2_groups * (self.group_size // 4)

        p_mask = mask_bytes_len
        p_int4_scale = p_mask + int4_scale_bytes_len
        p_int4_min = p_int4_scale + int4_min_bytes_len
        p_int4_packed = p_int4_min + int4_packed_bytes_len
        p_int2_scale = p_int4_packed + int2_scale_bytes_len
        p_int2_min = p_int2_scale + int2_min_bytes_len

        grouped = torch.empty(
            (self.chunk_tokens, self.num_groups, self.group_size),
            dtype=torch.float16,
            device=compressed.device,
        )

        if num_int4_groups > 0:
            int4_scale = compressed[p_mask:p_int4_scale].contiguous().view(torch.float16).reshape(num_int4_groups, 1)
            int4_min = compressed[p_int4_scale:p_int4_min].contiguous().view(torch.float16).reshape(num_int4_groups, 1)
            int4_quantized = compressed[p_int4_min:p_int4_packed].contiguous().reshape(num_int4_groups, self.group_size // 2)
            grouped[int4_group_mask] = self.int4_dequantizer.dequantize(int4_quantized, int4_scale, int4_min)

        if num_int2_groups > 0:
            int2_scale = compressed[p_int4_packed:p_int2_scale].contiguous().view(torch.float16).reshape(num_int2_groups, 1)
            int2_min = compressed[p_int2_scale:p_int2_min].contiguous().view(torch.float16).reshape(num_int2_groups, 1)
            int2_packed = compressed[p_int2_min:p_int2_min + int2_packed_bytes_len].contiguous().view(torch.uint8).reshape(
                num_int2_groups, self.group_size // 4)

            q0 = (int2_packed >> 6) & 0x03
            q1 = (int2_packed >> 4) & 0x03
            q2 = (int2_packed >> 2) & 0x03
            q3 = int2_packed & 0x03

            int2_quantized = torch.empty((num_int2_groups, self.group_size), dtype=torch.float16, device=int2_packed.device)
            int2_quantized[:, 0::4] = q0.to(torch.float16)
            int2_quantized[:, 1::4] = q1.to(torch.float16)
            int2_quantized[:, 2::4] = q2.to(torch.float16)
            int2_quantized[:, 3::4] = q3.to(torch.float16)

            grouped[~int4_group_mask] = int2_quantized * int2_scale + int2_min

        return grouped.view(self.chunk_tokens, self.hidden_dim)

"""
HS Grouped Asymmetric INT2 With Chunk-Global Top-k INT2-Error Groups Quantized To DS INT4
"""
class GroupedAsymINT2DenseOutlierInt4GlobalTopkCodec(GroupedAsymINT2DenseOutlierDSInt4Codec):
    def _select_int4_group_mask(self, chunk_to_compress: torch.Tensor) -> torch.Tensor:
        return _select_dense_outlier_groups_global(
            chunk_to_compress,
            self.group_size,
            outlier_group_k=self.outlier_k,
        )

"""
HS Grouped Asymmetric INT2 With Per-Token Top-k INT2-Error Groups Kept In FP16
"""
class GroupedAsymINT2DenseOutlierFP16Codec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int, outlier_k: int = 1, group_size: int = 64):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        assert hidden_dim % 4 == 0, "hidden_dim must be divisible by 4 for INT2 packing"
        assert group_size % 4 == 0, "group_size must be divisible by 4 for INT2 packing"
        assert hidden_dim % group_size == 0, "hidden_dim must be divisible by group_size"
        assert outlier_k >= 0, "outlier_k must be >= 0"
        self.outlier_k = outlier_k
        self.group_size = group_size
        self.num_groups = hidden_dim // group_size

    def _select_fp16_group_mask(self, chunk_to_compress: torch.Tensor) -> torch.Tensor:
        return _select_dense_outlier_groups(
            chunk_to_compress,
            self.group_size,
            outlier_group_k=self.outlier_k,
        )

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        grouped = chunk_to_compress.view(self.chunk_tokens, self.num_groups, self.group_size)
        fp16_group_mask = self._select_fp16_group_mask(chunk_to_compress)

        fp16_groups = grouped[fp16_group_mask]
        int2_groups = grouped[~fp16_group_mask]

        if int2_groups.numel() > 0:
            min_val = int2_groups.amin(dim=-1, keepdim=True).to(torch.float16)
            max_val = int2_groups.amax(dim=-1, keepdim=True).to(torch.float16)
            scale = ((max_val - min_val) / 3.0).clamp(min=1e-5).to(torch.float16)
            quantized = torch.round((int2_groups - min_val) / scale).clamp(0, 3).to(torch.uint8)
            packed = _pack_uint2_sequential(quantized)
        else:
            min_val = torch.empty(0, 1, dtype=torch.float16, device=chunk_to_compress.device)
            scale = torch.empty(0, 1, dtype=torch.float16, device=chunk_to_compress.device)
            packed = torch.empty(0, self.group_size // 4, dtype=torch.uint8, device=chunk_to_compress.device)

        group_mask_bytes = fp16_group_mask.to(torch.uint8).reshape(-1)
        fp16_bytes = fp16_groups.contiguous().view(torch.uint8).reshape(-1)
        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        min_bytes = min_val.contiguous().view(torch.uint8).reshape(-1)
        packed_bytes = packed.contiguous().view(torch.uint8).reshape(-1)

        # Payload: [group FP16 mask][FP16 groups][FP16 scales][FP16 mins][packed uint2 groups].
        payload = torch.cat([group_mask_bytes, fp16_bytes, scale_bytes, min_bytes, packed_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        mask_bytes_len = self.chunk_tokens * self.num_groups
        fp16_group_mask = compressed[:mask_bytes_len].contiguous().view(torch.uint8).reshape(
            self.chunk_tokens, self.num_groups).to(torch.bool)

        num_fp16_groups = int(fp16_group_mask.sum().item())
        num_int2_groups = self.chunk_tokens * self.num_groups - num_fp16_groups

        fp16_bytes_len = num_fp16_groups * self.group_size * 2
        scale_bytes_len = num_int2_groups * 2
        min_bytes_len = num_int2_groups * 2
        packed_bytes_len = num_int2_groups * (self.group_size // 4)

        p_mask = mask_bytes_len
        p_fp16 = p_mask + fp16_bytes_len
        p_scale = p_fp16 + scale_bytes_len
        p_min = p_scale + min_bytes_len

        grouped = torch.empty(
            (self.chunk_tokens, self.num_groups, self.group_size),
            dtype=torch.float16,
            device=compressed.device,
        )

        if num_fp16_groups > 0:
            fp16_groups = compressed[p_mask:p_fp16].contiguous().view(torch.float16).reshape(
                num_fp16_groups, self.group_size)
            grouped[fp16_group_mask] = fp16_groups

        if num_int2_groups > 0:
            scale = compressed[p_fp16:p_scale].contiguous().view(torch.float16).reshape(num_int2_groups, 1)
            min_val = compressed[p_scale:p_min].contiguous().view(torch.float16).reshape(num_int2_groups, 1)
            packed = compressed[p_min:p_min + packed_bytes_len].contiguous().view(torch.uint8).reshape(
                num_int2_groups, self.group_size // 4)

            q0 = (packed >> 6) & 0x03
            q1 = (packed >> 4) & 0x03
            q2 = (packed >> 2) & 0x03
            q3 = packed & 0x03

            quantized = torch.empty((num_int2_groups, self.group_size), dtype=torch.float16, device=packed.device)
            quantized[:, 0::4] = q0.to(torch.float16)
            quantized[:, 1::4] = q1.to(torch.float16)
            quantized[:, 2::4] = q2.to(torch.float16)
            quantized[:, 3::4] = q3.to(torch.float16)

            grouped[~fp16_group_mask] = quantized * scale + min_val

        return grouped.view(self.chunk_tokens, self.hidden_dim)

"""
HS Grouped Asymmetric INT2 With Chunk-Global Top-k INT2-Error Groups Kept In FP16
Use outlier_k to choose the total top-k INT2-error groups across the full [chunk_tokens, hidden_dim / group_size] grid.
"""
class GroupedAsymINT2DenseOutlierFP16GlobalTopkCodec(GroupedAsymINT2DenseOutlierFP16Codec):
    def _select_fp16_group_mask(self, chunk_to_compress: torch.Tensor) -> torch.Tensor:
        return _select_dense_outlier_groups_global(
            chunk_to_compress,
            self.group_size,
            outlier_group_k=self.outlier_k,
        )

"""
HS Block-Wise Asymmetric INT2 With Per-Token-Block Top-k INT2-Error Blocks Quantized To DS INT4
"""
class BlockAsymINT2DenseOutlierInt4Codec(Codec):
    def __init__(
        self,
        hidden_dim: int,
        chunk_tokens: int,
        num_layers: int,
        group_size: int = 64,
        token_block_size: int = 64,
        outlier_k: int = 1,
        int4_inner_group_size: Optional[int] = None,
        int2_inner_group_size: Optional[int] = None,
        block_outlier_score: str = "int2_full_block_mse",
    ):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        self.group_size = group_size
        self.token_block_size = token_block_size
        self.outlier_k = outlier_k
        self.num_token_blocks = chunk_tokens // token_block_size
        self.num_dim_blocks = hidden_dim // group_size
        self.block_values = token_block_size * group_size
        if int4_inner_group_size is None:
            int4_inner_group_size = self.block_values
        if int2_inner_group_size is None:
            int2_inner_group_size = self.block_values
        self.int4_inner_group_size = int4_inner_group_size
        self.int2_inner_group_size = int2_inner_group_size
        self.block_outlier_score = block_outlier_score
        assert self.outlier_k >= 0, "outlier_k must be >= 0"
        assert self.int4_inner_group_size > 0, "int4_inner_group_size must be > 0"
        assert self.int2_inner_group_size > 0, "int2_inner_group_size must be > 0"
        assert self.block_values % self.int4_inner_group_size == 0, "block_values must be divisible by int4_inner_group_size"
        assert self.block_values % self.int2_inner_group_size == 0, "block_values must be divisible by int2_inner_group_size"
        assert self.int4_inner_group_size % 2 == 0, "int4_inner_group_size must be divisible by 2 for INT4 packing"
        assert self.int2_inner_group_size % 4 == 0, "int2_inner_group_size must be divisible by 4 for INT2 packing"
        assert self.group_size % 4 == 0, "group_size must be divisible by 4 for INT2 packing"
        assert self.chunk_tokens % self.token_block_size == 0, "chunk_tokens must be divisible by token_block_size"
        assert self.hidden_dim % self.group_size == 0, "hidden_dim must be divisible by group_size"
        assert self.block_outlier_score in (
            "int2_full_block_mse",
            "int4_gain_inner_mse",
            "wkv_weighted_int2_mse",
            "wkv_weighted_int4_gain",
        ), "block_outlier_score must be one of: int2_full_block_mse, int4_gain_inner_mse, wkv_weighted_int2_mse, wkv_weighted_int4_gain"
        self.num_int4_inner_groups_per_block = self.block_values // self.int4_inner_group_size
        self.num_int2_inner_groups_per_block = self.block_values // self.int2_inner_group_size
        self.int4_quant_config = {
            'num_bits': 4,
            'group_size': self.int4_inner_group_size,
            'group_dim': 1,
            'symmetric': False,
        }
        self.int4_quantizer = Quantizer(self.int4_quant_config)
        self.int4_dequantizer = DeQuantizer(self.int4_quant_config, dtype=torch.float16)
        # Experimental opt-in path: reuse final inner64 INT2 quantization for selection scoring and cold payloads.
        # Set HS_BLOCK_W4A2_INT2_REUSE_SELECTION=1 to enable it; leave unset or set to 0 for the baseline path.
        self.int2_reuse_selection_requested = _env_flag_enabled("HS_BLOCK_W4A2_INT2_REUSE_SELECTION", "0")
        self._int2_selection_mse_event_pairs = []
        self._int2_final_encode_event_pairs = []
        self._int2_reuse_gather_event_pairs = []
        self._int2_selection_baseline_count = 0
        self._int2_reuse_enabled_count = 0
        self._int2_reuse_hot_blocks = 0
        self._int2_reuse_cold_blocks = 0

    @staticmethod
    def _timing_pair(device: torch.device):
        device = torch.device(device)
        if not hs_profile_enabled() or device.type != "cuda":
            return None
        return torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    @staticmethod
    def _record_timing_start(pair, device: torch.device) -> None:
        if pair is not None:
            pair[0].record(torch.cuda.current_stream(device=device))

    @staticmethod
    def _record_timing_end(pair, device: torch.device, sink) -> None:
        if pair is not None:
            pair[1].record(torch.cuda.current_stream(device=device))
            sink.append(pair)

    @staticmethod
    def _event_pairs_time_seconds(event_pairs) -> float:
        total_ms = 0.0
        for start_event, end_event in event_pairs:
            end_event.synchronize()
            total_ms += float(start_event.elapsed_time(end_event))
        return total_ms / 1000.0

    def _int2_reuse_selection_supported(self) -> bool:
        return self.block_outlier_score in ("int2_full_block_mse", "wkv_weighted_int2_mse")

    def _int2_reuse_selection_enabled(self) -> bool:
        return self.int2_reuse_selection_requested and self._int2_reuse_selection_supported()

    def _select_int4_block_mask_from_reused_int2(
        self,
        blocks: torch.Tensor,
        layer_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        flat_blocks = blocks.reshape(-1, self.block_values)
        int2_scale_all, int2_min_all, int2_packed_all, int2_mse = _quantize_int2_inner_groups_flat_blocks(
            flat_blocks,
            self.num_int2_inner_groups_per_block,
            self.int2_inner_group_size,
            compute_mse=True,
        )
        if int2_mse is None:
            raise AssertionError("INT2 reuse selection expected MSE output from precomputed quantization.")

        int2_score = int2_mse.view(self.num_token_blocks, self.num_dim_blocks)
        if self.block_outlier_score == "wkv_weighted_int2_mse":
            if layer_idx < 0 or layer_idx >= self.num_layers:
                raise ValueError(
                    f"[HSOffload] layer_idx={layer_idx} is out of bounds for codec configured with num_layers={self.num_layers}."
                )
            sensitivity = _load_wkv_block_sensitivity(
                self.num_layers,
                self.num_dim_blocks,
                blocks.device,
            )
            int2_score = int2_score * sensitivity[layer_idx].view(1, self.num_dim_blocks)

        int4_block_mask = _select_dense_outlier_blocks_from_scores(int2_score, self.outlier_k)
        return int4_block_mask, int2_scale_all, int2_min_all, int2_packed_all

    def compression_profile_summary(self) -> Dict[str, float]:
        return {
            "block_w4a2_int2_selection_mode_is_reuse": float(self._int2_reuse_selection_enabled()),
            "block_w4a2_int2_selection_mse_time": float(self._event_pairs_time_seconds(self._int2_selection_mse_event_pairs)),
            "block_w4a2_int2_final_encode_time": float(self._event_pairs_time_seconds(self._int2_final_encode_event_pairs)),
            "block_w4a2_int2_reuse_gather_time": float(self._event_pairs_time_seconds(self._int2_reuse_gather_event_pairs)),
            "block_w4a2_int2_reuse_enabled_count": float(self._int2_reuse_enabled_count),
            "block_w4a2_int2_selection_baseline_count": float(self._int2_selection_baseline_count),
            "block_w4a2_int2_reuse_cold_blocks": float(self._int2_reuse_cold_blocks),
            "block_w4a2_int2_reuse_hot_blocks": float(self._int2_reuse_hot_blocks),
        }

    def reset(self):
        super().reset()
        self._int2_selection_mse_event_pairs.clear()
        self._int2_final_encode_event_pairs.clear()
        self._int2_reuse_gather_event_pairs.clear()
        self._int2_selection_baseline_count = 0
        self._int2_reuse_enabled_count = 0
        self._int2_reuse_hot_blocks = 0
        self._int2_reuse_cold_blocks = 0

    def _select_int4_block_mask(self, chunk_to_compress: torch.Tensor, layer_idx: int) -> torch.Tensor:
        if self.block_outlier_score == "int2_full_block_mse":
            return _select_dense_outlier_blocks(
                chunk_to_compress,
                self.group_size,
                self.token_block_size,
                outlier_block_k=self.outlier_k,
            )
        if self.block_outlier_score == "int4_gain_inner_mse":
            return _select_dense_outlier_blocks_gain_inner(
                chunk_to_compress,
                group_size=self.group_size,
                token_block_size=self.token_block_size,
                outlier_block_k=self.outlier_k,
                int2_inner_group_size=self.int2_inner_group_size,
                int4_inner_group_size=self.int4_inner_group_size,
            )
        if self.block_outlier_score in ("wkv_weighted_int2_mse", "wkv_weighted_int4_gain"):
            if layer_idx < 0 or layer_idx >= self.num_layers:
                raise ValueError(
                    f"[HSOffload] layer_idx={layer_idx} is out of bounds for codec configured with num_layers={self.num_layers}."
                )
            sensitivity = _load_wkv_block_sensitivity(
                self.num_layers,
                self.num_dim_blocks,
                chunk_to_compress.device,
            )
            if self.block_outlier_score == "wkv_weighted_int2_mse":
                return _select_dense_outlier_blocks_wkv_mse(
                    chunk_to_compress,
                    layer_idx=layer_idx,
                    group_size=self.group_size,
                    token_block_size=self.token_block_size,
                    outlier_block_k=self.outlier_k,
                    int2_inner_group_size=self.int2_inner_group_size,
                    sensitivity=sensitivity,
                )
            return _select_dense_outlier_blocks_wkv_gain(
                chunk_to_compress,
                layer_idx=layer_idx,
                group_size=self.group_size,
                token_block_size=self.token_block_size,
                outlier_block_k=self.outlier_k,
                int2_inner_group_size=self.int2_inner_group_size,
                int4_inner_group_size=self.int4_inner_group_size,
                sensitivity=sensitivity,
            )
        raise AssertionError(f"Unsupported block_outlier_score: {self.block_outlier_score}")

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        blocks = chunk_to_compress.view(
            self.num_token_blocks,
            self.token_block_size,
            self.num_dim_blocks,
            self.group_size,
        ).permute(0, 2, 1, 3).contiguous()
        reuse_selection_enabled = self._int2_reuse_selection_enabled()
        hs_profile_set_value(
            "block_w4a2_int2_selection_mode",
            "reuse" if reuse_selection_enabled else "baseline",
        )

        selection_pair = self._timing_pair(chunk_to_compress.device)
        self._record_timing_start(selection_pair, chunk_to_compress.device)
        if reuse_selection_enabled:
            int4_block_mask, int2_scale_all, int2_min_all, int2_packed_all = self._select_int4_block_mask_from_reused_int2(
                blocks,
                layer_idx,
            )
        else:
            int2_scale_all = None
            int2_min_all = None
            int2_packed_all = None
            int4_block_mask = self._select_int4_block_mask(chunk_to_compress, layer_idx)
        self._record_timing_end(selection_pair, chunk_to_compress.device, self._int2_selection_mse_event_pairs)

        int4_blocks = blocks[int4_block_mask]
        num_int4_blocks = int(int4_blocks.size(0))
        num_total_blocks = self.num_token_blocks * self.num_dim_blocks
        num_int2_blocks = num_total_blocks - num_int4_blocks

        if reuse_selection_enabled:
            self._int2_reuse_enabled_count += 1
            self._int2_reuse_hot_blocks += num_int4_blocks
            self._int2_reuse_cold_blocks += num_int2_blocks
        else:
            self._int2_selection_baseline_count += 1

        if int4_blocks.numel() > 0:
            flat_int4_blocks = int4_blocks.reshape(-1, self.block_values)
            int4_quantized, int4_scale, int4_min = self.int4_quantizer.quantize(flat_int4_blocks)
        else:
            int4_quantized = torch.empty(0, self.block_values // 2, dtype=torch.uint8, device=chunk_to_compress.device)
            int4_scale = torch.empty(
                0,
                self.num_int4_inner_groups_per_block,
                dtype=torch.float16,
                device=chunk_to_compress.device,
            )
            int4_min = torch.empty(
                0,
                self.num_int4_inner_groups_per_block,
                dtype=torch.float16,
                device=chunk_to_compress.device,
            )

        if reuse_selection_enabled and int2_scale_all is not None and int2_min_all is not None and int2_packed_all is not None:
            gather_pair = self._timing_pair(chunk_to_compress.device)
            self._record_timing_start(gather_pair, chunk_to_compress.device)
            int2_scale, int2_min, int2_packed = _gather_cold_int2_payload_from_precomputed(
                int4_block_mask,
                int2_scale_all,
                int2_min_all,
                int2_packed_all,
            )
            self._record_timing_end(gather_pair, chunk_to_compress.device, self._int2_reuse_gather_event_pairs)
        elif num_int2_blocks > 0:
            final_encode_pair = self._timing_pair(chunk_to_compress.device)
            self._record_timing_start(final_encode_pair, chunk_to_compress.device)
            int2_blocks = blocks[~int4_block_mask]
            flat_int2_blocks = int2_blocks.reshape(-1, self.block_values)
            int2_scale, int2_min, int2_packed, _ = _quantize_int2_inner_groups_flat_blocks(
                flat_int2_blocks,
                self.num_int2_inner_groups_per_block,
                self.int2_inner_group_size,
                compute_mse=False,
            )
            self._record_timing_end(final_encode_pair, chunk_to_compress.device, self._int2_final_encode_event_pairs)
        else:
            int2_min = torch.empty(
                0,
                self.num_int2_inner_groups_per_block,
                dtype=torch.float16,
                device=chunk_to_compress.device,
            )
            int2_scale = torch.empty(
                0,
                self.num_int2_inner_groups_per_block,
                dtype=torch.float16,
                device=chunk_to_compress.device,
            )
            int2_packed = torch.empty(0, self.block_values // 4, dtype=torch.uint8, device=chunk_to_compress.device)

        block_mask_bytes = _pack_block_mask_1bit(int4_block_mask)
        int4_scale_bytes = int4_scale.contiguous().view(torch.uint8).reshape(-1)
        int4_min_bytes = int4_min.contiguous().view(torch.uint8).reshape(-1)
        int4_quantized_bytes = int4_quantized.contiguous().view(torch.uint8).reshape(-1)
        int2_scale_bytes = int2_scale.contiguous().view(torch.uint8).reshape(-1)
        int2_min_bytes = int2_min.contiguous().view(torch.uint8).reshape(-1)
        int2_packed_bytes = int2_packed.contiguous().view(torch.uint8).reshape(-1)

        # Payload: [block INT4 mask][INT4 scales][INT4 mins][INT4 packed blocks][INT2 scales][INT2 mins][INT2 packed blocks].
        payload = torch.cat([
            block_mask_bytes,
            int4_scale_bytes,
            int4_min_bytes,
            int4_quantized_bytes,
            int2_scale_bytes,
            int2_min_bytes,
            int2_packed_bytes,
        ], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        total_blocks = self.num_token_blocks * self.num_dim_blocks
        mask_bytes_len = _block_mask_packed_nbytes(total_blocks)
        int4_block_mask = _unpack_block_mask_1bit(compressed[:mask_bytes_len], total_blocks).reshape(
            self.num_token_blocks, self.num_dim_blocks).to(torch.bool)

        num_int4_blocks = int(int4_block_mask.sum().item())
        num_int2_blocks = total_blocks - num_int4_blocks

        int4_scale_bytes_len = num_int4_blocks * self.num_int4_inner_groups_per_block * 2
        int4_min_bytes_len = num_int4_blocks * self.num_int4_inner_groups_per_block * 2
        int4_packed_bytes_len = num_int4_blocks * (self.block_values // 2)
        int2_scale_bytes_len = num_int2_blocks * self.num_int2_inner_groups_per_block * 2
        int2_min_bytes_len = num_int2_blocks * self.num_int2_inner_groups_per_block * 2
        int2_packed_bytes_len = num_int2_blocks * (self.block_values // 4)

        p_mask = mask_bytes_len
        p_int4_scale = p_mask + int4_scale_bytes_len
        p_int4_min = p_int4_scale + int4_min_bytes_len
        p_int4_packed = p_int4_min + int4_packed_bytes_len
        p_int2_scale = p_int4_packed + int2_scale_bytes_len
        p_int2_min = p_int2_scale + int2_min_bytes_len

        blocks = torch.empty(
            (self.num_token_blocks, self.num_dim_blocks, self.token_block_size, self.group_size),
            dtype=torch.float16,
            device=compressed.device,
        )

        if num_int4_blocks > 0:
            int4_scale = _reinterpret_byte_slice_aligned(compressed[p_mask:p_int4_scale], torch.float16).reshape(
                num_int4_blocks, self.num_int4_inner_groups_per_block)
            int4_min = _reinterpret_byte_slice_aligned(compressed[p_int4_scale:p_int4_min], torch.float16).reshape(
                num_int4_blocks, self.num_int4_inner_groups_per_block)
            int4_quantized = compressed[p_int4_min:p_int4_packed].contiguous().reshape(num_int4_blocks, self.block_values // 2)
            int4_q_hi = (int4_quantized >> 4) & 0x0F
            int4_q_lo = int4_quantized & 0x0F
            int4_q_flat = torch.empty(
                (num_int4_blocks, self.block_values),
                dtype=torch.float16,
                device=int4_quantized.device,
            )
            int4_q_flat[:, 0::2] = int4_q_hi.to(torch.float16)
            int4_q_flat[:, 1::2] = int4_q_lo.to(torch.float16)
            int4_q_grouped = int4_q_flat.view(
                num_int4_blocks,
                self.num_int4_inner_groups_per_block,
                self.int4_inner_group_size,
            )
            int4_dequantized = (
                int4_q_grouped / int4_scale.unsqueeze(-1) + int4_min.unsqueeze(-1)
            ).reshape(num_int4_blocks, self.token_block_size, self.group_size)
            blocks[int4_block_mask] = int4_dequantized

        if num_int2_blocks > 0:
            int2_scale = _reinterpret_byte_slice_aligned(compressed[p_int4_packed:p_int2_scale], torch.float16).reshape(
                num_int2_blocks, self.num_int2_inner_groups_per_block)
            int2_min = _reinterpret_byte_slice_aligned(compressed[p_int2_scale:p_int2_min], torch.float16).reshape(
                num_int2_blocks, self.num_int2_inner_groups_per_block)
            int2_packed = compressed[p_int2_min:p_int2_min + int2_packed_bytes_len].contiguous().view(torch.uint8).reshape(
                num_int2_blocks, self.block_values // 4)

            q0 = (int2_packed >> 6) & 0x03
            q1 = (int2_packed >> 4) & 0x03
            q2 = (int2_packed >> 2) & 0x03
            q3 = int2_packed & 0x03

            int2_quantized = torch.empty((num_int2_blocks, self.block_values), dtype=torch.float16, device=int2_packed.device)
            int2_quantized[:, 0::4] = q0.to(torch.float16)
            int2_quantized[:, 1::4] = q1.to(torch.float16)
            int2_quantized[:, 2::4] = q2.to(torch.float16)
            int2_quantized[:, 3::4] = q3.to(torch.float16)
            int2_quantized_grouped = int2_quantized.view(
                num_int2_blocks,
                self.num_int2_inner_groups_per_block,
                self.int2_inner_group_size,
            )
            int2_dequantized = (
                int2_quantized_grouped * int2_scale.unsqueeze(-1) + int2_min.unsqueeze(-1)
            ).reshape(num_int2_blocks, self.token_block_size, self.group_size)

            blocks[~int4_block_mask] = int2_dequantized

        return blocks.permute(0, 2, 1, 3).contiguous().view(self.chunk_tokens, self.hidden_dim)

"""
HS Block-Wise Asymmetric INT2 With Per-Token-Block Top-k INT2-Error Blocks Quantized To DS INT4
using an INT4 inner group size of 64 within each outlier block.
"""
class BlockAsymINT2DenseOutlierInt4Inner64Codec(BlockAsymINT2DenseOutlierInt4Codec):
    def __init__(
        self,
        hidden_dim: int,
        chunk_tokens: int,
        num_layers: int,
        group_size: int = 64,
        token_block_size: int = 64,
        outlier_k: int = 1,
    ):
        super().__init__(
            hidden_dim,
            chunk_tokens,
            num_layers,
            group_size=group_size,
            token_block_size=token_block_size,
            outlier_k=outlier_k,
            int4_inner_group_size=64,
        )

"""
HS Block-Wise Asymmetric INT2 With Per-Token-Block Top-k INT2-Error Blocks
using an INT2 inner group size of 64 and an INT4 inner group size of 64.
"""
class BlockAsymINT2Inner64DenseOutlierInt4Inner64Codec(BlockAsymINT2DenseOutlierInt4Codec):
    def __init__(
        self,
        hidden_dim: int,
        chunk_tokens: int,
        num_layers: int,
        group_size: int = 64,
        token_block_size: int = 64,
        outlier_k: int = 1,
    ):
        super().__init__(
            hidden_dim,
            chunk_tokens,
            num_layers,
            group_size=group_size,
            token_block_size=token_block_size,
            outlier_k=outlier_k,
            int4_inner_group_size=64,
            int2_inner_group_size=64,
        )

"""
HS Block-Wise Asymmetric INT2 With Per-Token-Block Top-k INT2-error blocks selected
by inner-group gain: MSE(INT2 inner64) - MSE(INT4 inner64).
"""
class BlockAsymINT2Inner64DenseOutlierInt4Inner64GainCodec(BlockAsymINT2DenseOutlierInt4Codec):
    def __init__(
        self,
        hidden_dim: int,
        chunk_tokens: int,
        num_layers: int,
        group_size: int = 64,
        token_block_size: int = 64,
        outlier_k: int = 1,
    ):
        super().__init__(
            hidden_dim,
            chunk_tokens,
            num_layers,
            group_size=group_size,
            token_block_size=token_block_size,
            outlier_k=outlier_k,
            int4_inner_group_size=64,
            int2_inner_group_size=64,
            block_outlier_score="int4_gain_inner_mse",
        )

"""
HS Block-Wise Asymmetric INT2 With Per-Token-Block Top-k INT2-error blocks selected
by W_K/W_V-weighted INT2 block MSE.
"""
class BlockAsymINT2Inner64DenseOutlierInt4Inner64WKVMSECodec(BlockAsymINT2DenseOutlierInt4Codec):
    def __init__(
        self,
        hidden_dim: int,
        chunk_tokens: int,
        num_layers: int,
        group_size: int = 64,
        token_block_size: int = 64,
        outlier_k: int = 1,
    ):
        super().__init__(
            hidden_dim,
            chunk_tokens,
            num_layers,
            group_size=group_size,
            token_block_size=token_block_size,
            outlier_k=outlier_k,
            int4_inner_group_size=64,
            int2_inner_group_size=64,
            block_outlier_score="wkv_weighted_int2_mse",
        )

"""
HS Block-Wise Asymmetric INT2 With Per-Token-Block Top-k INT2-error blocks selected
by W_K/W_V-weighted INT4 gain.
"""
class BlockAsymINT2Inner64DenseOutlierInt4Inner64WKVGainCodec(BlockAsymINT2DenseOutlierInt4Codec):
    def __init__(
        self,
        hidden_dim: int,
        chunk_tokens: int,
        num_layers: int,
        group_size: int = 64,
        token_block_size: int = 64,
        outlier_k: int = 1,
    ):
        super().__init__(
            hidden_dim,
            chunk_tokens,
            num_layers,
            group_size=group_size,
            token_block_size=token_block_size,
            outlier_k=outlier_k,
            int4_inner_group_size=64,
            int2_inner_group_size=64,
            block_outlier_score="wkv_weighted_int4_gain",
        )

"""
HS Block-Wise Asymmetric INT2/INT4 With Per-Token Top-k Channels Rescued In FP16.
The rescued channels are zeroed before block quantization, then restored exactly on decode.
"""
class BlockAsymINT2Inner64DenseOutlierInt4Inner64TokenTop1FP16RescueCodec(Codec):
    def __init__(
        self,
        hidden_dim: int,
        chunk_tokens: int,
        num_layers: int,
        group_size: int = 64,
        token_block_size: int = 64,
        outlier_k: int = 1,
        rescue_k: int = 1,
    ):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        assert rescue_k >= 0, "rescue_k must be >= 0"
        self.group_size = group_size
        self.token_block_size = token_block_size
        self.outlier_k = outlier_k
        self.rescue_k = rescue_k
        self.base_codec = BlockAsymINT2DenseOutlierInt4Codec(
            hidden_dim,
            chunk_tokens,
            num_layers,
            group_size=group_size,
            token_block_size=token_block_size,
            outlier_k=outlier_k,
            int4_inner_group_size=64,
            int2_inner_group_size=64,
            block_outlier_score="int2_full_block_mse",
        )

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        body, rescue_indices, rescue_values = _extract_token_topk_fp16_rescue(chunk_to_compress, self.rescue_k)
        base_encoded = self.base_codec.encode(body, layer_idx, global_block_id)

        rescue_indices_bytes = rescue_indices.contiguous().view(torch.uint8).reshape(-1)
        rescue_values_bytes = rescue_values.contiguous().view(torch.uint8).reshape(-1)
        payload = torch.cat([rescue_indices_bytes, rescue_values_bytes, base_encoded.payload], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel(), anchor=base_encoded.anchor)

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        index_bytes_len = self.chunk_tokens * self.rescue_k * 2
        value_bytes_len = self.chunk_tokens * self.rescue_k * 2
        p_values = index_bytes_len
        p_base = p_values + value_bytes_len

        rescue_indices = _reinterpret_byte_slice_aligned(compressed[:p_values], torch.int16).reshape(self.chunk_tokens, self.rescue_k)
        rescue_values = _reinterpret_byte_slice_aligned(compressed[p_values:p_base], torch.float16).reshape(self.chunk_tokens, self.rescue_k)
        decoded_body = self.base_codec.decode(compressed[p_base:], anchor, layer_idx, global_block_id)

        if self.rescue_k > 0:
            decoded_body.scatter_(1, rescue_indices.to(torch.int64), rescue_values)
        return decoded_body

    def reset(self):
        super().reset()
        self.base_codec.reset()

    def compression_profile_summary(self) -> Dict[str, float]:
        if hasattr(self.base_codec, "compression_profile_summary"):
            return self.base_codec.compression_profile_summary()
        return {}

"""
HS Block-Wise Asymmetric INT2 With Per-Token-Block Top-k INT2-Error Blocks Kept In FP16
"""
class BlockAsymINT2DenseOutlierFP16Codec(Codec):
    def __init__(
        self,
        hidden_dim: int,
        chunk_tokens: int,
        num_layers: int,
        group_size: int = 64,
        token_block_size: int = 64,
        outlier_k: int = 1,
    ):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        assert group_size % 4 == 0, "group_size must be divisible by 4 for INT2 packing"
        assert hidden_dim % group_size == 0, "hidden_dim must be divisible by group_size"
        assert chunk_tokens % token_block_size == 0, "chunk_tokens must be divisible by token_block_size"
        assert outlier_k >= 0, "outlier_k must be >= 0"
        self.group_size = group_size
        self.token_block_size = token_block_size
        self.outlier_k = outlier_k
        self.num_token_blocks = chunk_tokens // token_block_size
        self.num_dim_blocks = hidden_dim // group_size
        self.block_values = token_block_size * group_size

    def _select_fp16_block_mask(self, chunk_to_compress: torch.Tensor) -> torch.Tensor:
        return _select_dense_outlier_blocks(
            chunk_to_compress,
            self.group_size,
            self.token_block_size,
            outlier_block_k=self.outlier_k,
        )

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        blocks = chunk_to_compress.view(
            self.num_token_blocks,
            self.token_block_size,
            self.num_dim_blocks,
            self.group_size,
        ).permute(0, 2, 1, 3).contiguous()
        fp16_block_mask = self._select_fp16_block_mask(chunk_to_compress)

        fp16_blocks = blocks[fp16_block_mask]
        int2_blocks = blocks[~fp16_block_mask]

        if int2_blocks.numel() > 0:
            flat_int2_blocks = int2_blocks.reshape(-1, self.block_values)
            min_val = flat_int2_blocks.amin(dim=-1, keepdim=True).to(torch.float16)
            max_val = flat_int2_blocks.amax(dim=-1, keepdim=True).to(torch.float16)
            scale = ((max_val - min_val) / 3.0).clamp(min=1e-5).to(torch.float16)
            quantized = torch.round((flat_int2_blocks - min_val) / scale).clamp(0, 3).to(torch.uint8)
            packed = _pack_uint2_sequential(quantized)
        else:
            min_val = torch.empty(0, 1, dtype=torch.float16, device=chunk_to_compress.device)
            scale = torch.empty(0, 1, dtype=torch.float16, device=chunk_to_compress.device)
            packed = torch.empty(0, self.block_values // 4, dtype=torch.uint8, device=chunk_to_compress.device)

        block_mask_bytes = fp16_block_mask.to(torch.uint8).reshape(-1)
        fp16_bytes = fp16_blocks.contiguous().view(torch.uint8).reshape(-1)
        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        min_bytes = min_val.contiguous().view(torch.uint8).reshape(-1)
        packed_bytes = packed.contiguous().view(torch.uint8).reshape(-1)

        # Payload: [block FP16 mask][FP16 blocks][INT2 scales][INT2 mins][packed uint2 blocks].
        payload = torch.cat([block_mask_bytes, fp16_bytes, scale_bytes, min_bytes, packed_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        mask_bytes_len = self.num_token_blocks * self.num_dim_blocks
        fp16_block_mask = compressed[:mask_bytes_len].contiguous().view(torch.uint8).reshape(
            self.num_token_blocks, self.num_dim_blocks).to(torch.bool)

        total_blocks = self.num_token_blocks * self.num_dim_blocks
        num_fp16_blocks = int(fp16_block_mask.sum().item())
        num_int2_blocks = total_blocks - num_fp16_blocks

        fp16_bytes_len = num_fp16_blocks * self.block_values * 2
        scale_bytes_len = num_int2_blocks * 2
        min_bytes_len = num_int2_blocks * 2
        packed_bytes_len = num_int2_blocks * (self.block_values // 4)

        p_mask = mask_bytes_len
        p_fp16 = p_mask + fp16_bytes_len
        p_scale = p_fp16 + scale_bytes_len
        p_min = p_scale + min_bytes_len

        blocks = torch.empty(
            (self.num_token_blocks, self.num_dim_blocks, self.token_block_size, self.group_size),
            dtype=torch.float16,
            device=compressed.device,
        )

        if num_fp16_blocks > 0:
            fp16_blocks = compressed[p_mask:p_fp16].contiguous().view(torch.float16).reshape(
                num_fp16_blocks, self.token_block_size, self.group_size)
            blocks[fp16_block_mask] = fp16_blocks

        if num_int2_blocks > 0:
            scale = compressed[p_fp16:p_scale].contiguous().view(torch.float16).reshape(num_int2_blocks, 1)
            min_val = compressed[p_scale:p_min].contiguous().view(torch.float16).reshape(num_int2_blocks, 1)
            packed = compressed[p_min:p_min + packed_bytes_len].contiguous().view(torch.uint8).reshape(
                num_int2_blocks, self.block_values // 4)

            q0 = (packed >> 6) & 0x03
            q1 = (packed >> 4) & 0x03
            q2 = (packed >> 2) & 0x03
            q3 = packed & 0x03

            quantized = torch.empty((num_int2_blocks, self.block_values), dtype=torch.float16, device=packed.device)
            quantized[:, 0::4] = q0.to(torch.float16)
            quantized[:, 1::4] = q1.to(torch.float16)
            quantized[:, 2::4] = q2.to(torch.float16)
            quantized[:, 3::4] = q3.to(torch.float16)

            blocks[~fp16_block_mask] = (quantized * scale + min_val).reshape(
                num_int2_blocks, self.token_block_size, self.group_size)

        return blocks.permute(0, 2, 1, 3).contiguous().view(self.chunk_tokens, self.hidden_dim)

"""
HS Grouped Symmetric INT2 With Outliers
"""
class GroupedSymINT2OutlierCodec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int, outlier_k: int = 64, group_size: int = 64):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        assert hidden_dim % 4 == 0, "hidden_dim must be divisible by 4 for INT2 packing"
        assert 0 <= outlier_k <= hidden_dim, "outlier_k must be in [0, hidden_dim]"
        assert hidden_dim <= torch.iinfo(torch.int16).max, "hidden_dim must fit int16 outlier indices"
        assert hidden_dim % group_size == 0, "hidden_dim must be divisible by group_size"
        self.outlier_k = outlier_k
        self.group_size = group_size
        self.num_groups = hidden_dim // group_size

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        body, outlier_indices, outlier_vals = _extract_token_outliers(chunk_to_compress, self.outlier_k)

        body_grouped = body.view(self.chunk_tokens, self.num_groups, self.group_size)
        scale = body_grouped.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5).to(torch.float16)
        ternary_grouped = torch.round(body_grouped / scale).clamp(-1, 1).to(torch.int8)

        codes = (ternary_grouped + 1).to(torch.uint8).view(self.chunk_tokens, self.hidden_dim)
        packed = _pack_uint2_sequential(codes)

        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        idx_bytes = outlier_indices.contiguous().view(torch.uint8).reshape(-1)
        val_bytes = outlier_vals.contiguous().view(torch.uint8).reshape(-1)
        packed_bytes = packed.contiguous().view(torch.uint8).reshape(-1)

        # Payload structure: [Scale][Outlier_Idx][Outlier_Val][Packed_INT2].
        payload = torch.cat([scale_bytes, idx_bytes, val_bytes, packed_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        scale_bytes_len = self.chunk_tokens * self.num_groups * 2   # FP16
        idx_bytes_len = self.chunk_tokens * self.outlier_k * 2      # INT16
        val_bytes_len = self.chunk_tokens * self.outlier_k * 2      # FP16
        packed_bytes_len = self.chunk_tokens * (self.hidden_dim // 4)

        p_scale = scale_bytes_len
        p_idx = p_scale + idx_bytes_len
        p_val = p_idx + val_bytes_len

        scale = compressed[:p_scale].contiguous().view(torch.float16).reshape(self.chunk_tokens, self.num_groups, 1)
        outlier_indices = compressed[p_scale:p_idx].contiguous().view(torch.int16).reshape(self.chunk_tokens, self.outlier_k)
        outlier_vals = compressed[p_idx:p_val].contiguous().view(torch.float16).reshape(self.chunk_tokens, self.outlier_k)
        packed = compressed[p_val : p_val + packed_bytes_len].contiguous().view(torch.uint8).reshape(
            self.chunk_tokens, self.hidden_dim // 4)

        q0 = (packed >> 6) & 0x03
        q1 = (packed >> 4) & 0x03
        q2 = (packed >> 2) & 0x03
        q3 = packed & 0x03

        codes = torch.empty((self.chunk_tokens, self.hidden_dim), dtype=torch.float16, device=packed.device)
        codes[:, 0::4] = q0.to(torch.float16)
        codes[:, 1::4] = q1.to(torch.float16)
        codes[:, 2::4] = q2.to(torch.float16)
        codes[:, 3::4] = q3.to(torch.float16)

        ternary_grouped = (codes - 1.0).view(self.chunk_tokens, self.num_groups, self.group_size)
        dequantized = (ternary_grouped * scale).view(self.chunk_tokens, self.hidden_dim)

        if self.outlier_k > 0:
            dequantized.scatter_(1, outlier_indices.to(torch.int64), outlier_vals)

        return dequantized

"""
HS Grouped Asymmetric INT2 With Outliers
"""
class GroupedAsymINT2OutlierCodec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int, outlier_k: int = 64, group_size: int = 64):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        assert hidden_dim % 4 == 0, "hidden_dim must be divisible by 4 for INT2 packing"
        assert hidden_dim % group_size == 0, "hidden_dim must be divisible by group_size"
        self.outlier_k = outlier_k
        self.group_size = group_size
        self.num_groups = hidden_dim // group_size

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        body, outlier_indices, outlier_vals = _extract_token_outliers(chunk_to_compress, self.outlier_k)

        # body shape: [chunk_tokens, num_groups, group_size]
        body_grouped = body.view(self.chunk_tokens, self.num_groups, self.group_size)

        min_val = body_grouped.amin(dim=-1, keepdim=True).to(torch.float16)
        max_val = body_grouped.amax(dim=-1, keepdim=True).to(torch.float16)
        # INT2 range is 0~3, so divide by 3.0
        scale = ((max_val - min_val) / 3.0).clamp(min=1e-5).to(torch.float16)

        quantized_grouped = torch.round((body_grouped - min_val) / scale).clamp(0, 3).to(torch.uint8)

        quantized_flat = quantized_grouped.view(self.chunk_tokens, self.hidden_dim)
        packed = _pack_uint2_sequential(quantized_flat)

        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        min_bytes = min_val.contiguous().view(torch.uint8).reshape(-1)
        idx_bytes = outlier_indices.contiguous().view(torch.uint8).reshape(-1)
        val_bytes = outlier_vals.contiguous().view(torch.uint8).reshape(-1)
        packed_bytes = packed.contiguous().view(torch.uint8).reshape(-1)

        # Payload structure: [Scale][Min][Outlier_Idx][Outlier_Val][Packed_INT2]
        payload = torch.cat([scale_bytes, min_bytes, idx_bytes, val_bytes, packed_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        if (
            compressed.is_cuda
            and os.environ.get("HS_GROUPED_ASYM_INT2_CUDA_DECODE", "1") != "0"
        ):
            try:
                return _decode_grouped_asym_int2_outlier_cuda(
                    compressed=compressed,
                    chunk_tokens=self.chunk_tokens,
                    hidden_dim=self.hidden_dim,
                    group_size=self.group_size,
                    outlier_k=self.outlier_k,
                )
            except Exception as exc:
                if os.environ.get("HS_GROUPED_ASYM_INT2_CUDA_STRICT", "0") == "1":
                    raise RuntimeError(
                        "[HSOffload] grouped_asym_int2_outlier CUDA decode failed. "
                        "Set --no-hs-grouped-asym-int2-cuda-decode or unset "
                        "--hs-grouped-asym-int2-cuda-strict to fall back to the PyTorch decoder."
                    ) from exc
        # Calculate byte lengths for each section
        scale_bytes_len = self.chunk_tokens * self.num_groups * 2   # FP16
        min_bytes_len = self.chunk_tokens * self.num_groups * 2     # FP16
        idx_bytes_len = self.chunk_tokens * self.outlier_k * 2      # INT16
        val_bytes_len = self.chunk_tokens * self.outlier_k * 2      # FP16
        packed_bytes_len = self.chunk_tokens * (self.hidden_dim // 4)

        p_scale = scale_bytes_len
        p_min = p_scale + min_bytes_len
        p_idx = p_min + idx_bytes_len
        p_val = p_idx + val_bytes_len

        # 1. Parse Payload
        # [chunk_tokens, num_groups, 1]
        scale = compressed[:p_scale].contiguous().view(torch.float16).reshape(self.chunk_tokens, self.num_groups, 1)
        min_val = compressed[p_scale:p_min].contiguous().view(torch.float16).reshape(self.chunk_tokens, self.num_groups, 1)
        outlier_indices = compressed[p_min:p_idx].contiguous().view(torch.int16).reshape(self.chunk_tokens, self.outlier_k)
        outlier_vals = compressed[p_idx:p_val].contiguous().view(torch.float16).reshape(self.chunk_tokens, self.outlier_k)
        packed = compressed[p_val : p_val + packed_bytes_len].contiguous().view(torch.uint8).reshape(self.chunk_tokens, self.hidden_dim // 4)

        # 2. Bit-Unpacking
        q0 = (packed >> 6) & 0x03
        q1 = (packed >> 4) & 0x03
        q2 = (packed >> 2) & 0x03
        q3 = packed & 0x03

        quantized_flat = torch.empty((self.chunk_tokens, self.hidden_dim), dtype=torch.float16, device=packed.device)
        quantized_flat[:, 0::4] = q0.to(torch.float16)
        quantized_flat[:, 1::4] = q1.to(torch.float16)
        quantized_flat[:, 2::4] = q2.to(torch.float16)
        quantized_flat[:, 3::4] = q3.to(torch.float16)

        # 3. Dequantize
        quantized_grouped = quantized_flat.view(self.chunk_tokens, self.num_groups, self.group_size)
        dequantized_grouped = quantized_grouped * scale + min_val
        dequantized = dequantized_grouped.view(self.chunk_tokens, self.hidden_dim)

        # 4. Outliers
        if self.outlier_k > 0:
            dequantized.scatter_(1, outlier_indices.to(torch.int64), outlier_vals)

        return dequantized


class AnchorDeltaInt4Codec(Codec):
    """Layer-anchor FP16 plus block-shared signed INT4 delta codec."""

    codec_name = ANCHOR_DELTA_INT4_CODEC_NAME

    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        self.token_block_size = int(os.environ.get("HS_AD_TOKEN_BLOCK_SIZE", "64"))
        self.dim_block_size = int(os.environ.get("HS_AD_DIM_BLOCK_SIZE", "64"))
        if self.token_block_size <= 0 or self.dim_block_size <= 0:
            raise ValueError("[AnchorDeltaInt4] HS_AD_TOKEN_BLOCK_SIZE and HS_AD_DIM_BLOCK_SIZE must be positive.")
        self.policy = AnchorDeltaLayerPolicy.from_env(num_layers)

    def is_anchor_layer(self, layer_idx: int) -> bool:
        return self.policy.is_anchor_layer(int(layer_idx))

    def ref_layer_idx(self, layer_idx: int) -> int:
        return self.policy.ref_layer_idx(int(layer_idx))

    @property
    def anchor_layers(self) -> Tuple[int, ...]:
        return self.policy.anchor_layers()

    @staticmethod
    def payload_metadata(payload: torch.Tensor) -> AnchorDeltaPayloadMeta:
        return parse_payload_metadata(payload)

    def _shape_check(self, chunk: torch.Tensor, layer_idx: int) -> torch.Tensor:
        if chunk.dim() != 2:
            raise ValueError(
                f"[AnchorDeltaInt4] Expected chunk [tokens, hidden] for layer {layer_idx}, got {tuple(chunk.shape)}."
            )
        if int(chunk.size(1)) != int(self.hidden_dim):
            raise ValueError(
                f"[AnchorDeltaInt4] Hidden dim mismatch for layer {layer_idx}: "
                f"expected {self.hidden_dim}, got {chunk.size(1)}."
            )
        return chunk.contiguous().to(dtype=torch.float16)

    def _base_meta(self, layer_idx: int, ref_layer_idx: int, is_anchor: bool, token_count: int) -> AnchorDeltaPayloadMeta:
        num_token_blocks = (int(token_count) + self.token_block_size - 1) // self.token_block_size
        num_dim_blocks = (int(self.hidden_dim) + self.dim_block_size - 1) // self.dim_block_size
        return AnchorDeltaPayloadMeta(
            layer_idx=int(layer_idx),
            ref_layer_idx=int(ref_layer_idx),
            is_anchor=bool(is_anchor),
            token_count=int(token_count),
            hidden_dim=int(self.hidden_dim),
            token_block_size=int(self.token_block_size),
            dim_block_size=int(self.dim_block_size),
            num_token_blocks=int(num_token_blocks),
            num_dim_blocks=int(num_dim_blocks),
            scale_dtype_code=AD_SCALE_DTYPE_FP16,
            original_rank=2,
            original_shape=(int(token_count), int(self.hidden_dim)),
            scale_offset=0,
            scale_bytes=0,
            q4_offset=0,
            q4_bytes=0,
            anchor_offset=0,
            anchor_bytes=0,
            total_bytes=0,
        )

    def _encode_anchor(self, chunk: torch.Tensor, layer_idx: int) -> EncodedChunk:
        token_count = int(chunk.size(0))
        anchor_bytes = chunk.contiguous().view(torch.uint8).reshape(-1)
        total_bytes = AD_HEADER_BYTES + int(anchor_bytes.numel())
        meta0 = self._base_meta(layer_idx, layer_idx, True, token_count)
        meta = AnchorDeltaPayloadMeta(
            **{
                **meta0.__dict__,
                "anchor_offset": AD_HEADER_BYTES,
                "anchor_bytes": int(anchor_bytes.numel()),
                "total_bytes": int(total_bytes),
            }
        )
        header = build_payload_header(meta, chunk.device)
        payload = torch.cat((header, anchor_bytes), dim=0).contiguous()
        return EncodedChunk(payload=payload, actual_bytes=int(payload.numel()), anchor=None, codec_metadata=meta.to_dict())

    def _encode_delta(
        self,
        chunk: torch.Tensor,
        layer_idx: int,
        ref_chunk: torch.Tensor,
        ref_layer_idx: int,
    ) -> EncodedChunk:
        token_count = int(chunk.size(0))
        validate_same_shape(chunk, ref_chunk, layer_idx, ref_layer_idx)
        ref_chunk = ref_chunk.contiguous().to(device=chunk.device, dtype=torch.float16)
        delta = chunk.to(torch.float32) - ref_chunk.to(torch.float32)
        packed, scales = quantize_delta_int4(
            delta,
            token_block_size=self.token_block_size,
            dim_block_size=self.dim_block_size,
        )
        scale_bytes = scales.contiguous().view(torch.uint8).reshape(-1)
        q4_bytes = packed.contiguous().view(torch.uint8).reshape(-1)
        scale_offset = AD_HEADER_BYTES
        q4_offset = scale_offset + int(scale_bytes.numel())
        total_bytes = q4_offset + int(q4_bytes.numel())
        meta0 = self._base_meta(layer_idx, ref_layer_idx, False, token_count)
        meta = AnchorDeltaPayloadMeta(
            **{
                **meta0.__dict__,
                "scale_offset": int(scale_offset),
                "scale_bytes": int(scale_bytes.numel()),
                "q4_offset": int(q4_offset),
                "q4_bytes": int(q4_bytes.numel()),
                "total_bytes": int(total_bytes),
            }
        )
        header = build_payload_header(meta, chunk.device)
        payload = torch.cat((header, scale_bytes, q4_bytes), dim=0).contiguous()
        return EncodedChunk(payload=payload, actual_bytes=int(payload.numel()), anchor=None, codec_metadata=meta.to_dict())

    def encode(
        self,
        chunk_to_compress: torch.Tensor,
        layer_idx: int,
        global_block_id: int,
        ref_chunk: Optional[torch.Tensor] = None,
        ref_layer_idx: Optional[int] = None,
        **kwargs,
    ) -> EncodedChunk:
        del global_block_id, kwargs
        layer_idx = int(layer_idx)
        chunk = self._shape_check(chunk_to_compress, layer_idx)
        if self.is_anchor_layer(layer_idx):
            if ref_chunk is not None:
                raise ValueError(f"[AnchorDeltaInt4] Anchor layer {layer_idx} must not receive ref_chunk.")
            return self._encode_anchor(chunk, layer_idx)

        expected_ref = self.ref_layer_idx(layer_idx)
        if ref_layer_idx is None:
            ref_layer_idx = expected_ref
        if int(ref_layer_idx) != expected_ref:
            raise ValueError(
                f"[AnchorDeltaInt4] Wrong reference layer for layer {layer_idx}: "
                f"got {ref_layer_idx}, expected nearest previous anchor {expected_ref}."
            )
        if ref_chunk is None:
            raise ValueError(
                f"[AnchorDeltaInt4] Non-anchor layer {layer_idx} requires ref_chunk from anchor layer {expected_ref}."
            )
        return self._encode_delta(chunk, layer_idx, ref_chunk, int(ref_layer_idx))

    def _decode_anchor_payload(self, compressed: torch.Tensor, meta: AnchorDeltaPayloadMeta) -> torch.Tensor:
        start = int(meta.anchor_offset)
        end = start + int(meta.anchor_bytes)
        if end > int(compressed.numel()):
            raise ValueError("[AnchorDeltaInt4] Anchor payload offsets exceed compressed payload length.")
        return compressed[start:end].contiguous().view(torch.float16).reshape(meta.token_count, meta.hidden_dim)

    def decode_delta(self, compressed: torch.Tensor) -> torch.Tensor:
        meta = parse_payload_metadata(compressed)
        if meta.is_anchor:
            return torch.zeros((meta.token_count, meta.hidden_dim), device=compressed.device, dtype=torch.float16)
        scale_start = int(meta.scale_offset)
        scale_end = scale_start + int(meta.scale_bytes)
        q4_start = int(meta.q4_offset)
        q4_end = q4_start + int(meta.q4_bytes)
        if scale_end > int(compressed.numel()) or q4_end > int(compressed.numel()):
            raise ValueError("[AnchorDeltaInt4] Delta payload offsets exceed compressed payload length.")
        if int(meta.scale_dtype_code) != AD_SCALE_DTYPE_FP16:
            raise ValueError(f"[AnchorDeltaInt4] Unsupported scale dtype code {meta.scale_dtype_code}.")
        scales = compressed[scale_start:scale_end].contiguous().view(torch.float16).reshape(
            meta.num_token_blocks,
            meta.num_dim_blocks,
        )
        packed = compressed[q4_start:q4_end].contiguous().view(torch.uint8)
        return dequantize_delta_int4(
            packed,
            scales,
            token_count=meta.token_count,
            hidden_dim=meta.hidden_dim,
            token_block_size=meta.token_block_size,
            dim_block_size=meta.dim_block_size,
            dtype=torch.float16,
        )

    def decode(
        self,
        compressed: torch.Tensor,
        anchor: Optional[torch.Tensor],
        layer_idx: int,
        global_block_id: int,
    ) -> torch.Tensor:
        del global_block_id
        meta = parse_payload_metadata(compressed)
        if int(meta.layer_idx) != int(layer_idx):
            raise ValueError(
                f"[AnchorDeltaInt4] Decode layer mismatch: payload layer {meta.layer_idx}, requested {layer_idx}."
            )
        if meta.hidden_dim != int(self.hidden_dim):
            raise ValueError(
                f"[AnchorDeltaInt4] Decode hidden dim mismatch: payload {meta.hidden_dim}, codec {self.hidden_dim}."
            )
        if meta.is_anchor:
            return self._decode_anchor_payload(compressed, meta).contiguous()

        if anchor is None:
            raise ValueError(
                f"[AnchorDeltaInt4] Decode for non-anchor layer {layer_idx} requires anchor hidden layer {meta.ref_layer_idx}."
            )
        if anchor.dtype == torch.uint8:
            anchor = self.decode(anchor, None, meta.ref_layer_idx, 0)
        if anchor.dim() != 2 or tuple(anchor.shape) != (meta.token_count, meta.hidden_dim):
            raise ValueError(
                "[AnchorDeltaInt4] Decode anchor shape mismatch: "
                f"expected {(meta.token_count, meta.hidden_dim)}, got {tuple(anchor.shape)}."
            )
        delta = self.decode_delta(compressed)
        return (anchor.to(device=delta.device, dtype=torch.float16) + delta).contiguous()

CODEC_REGISTRY = {
    ANCHOR_DELTA_INT4_CODEC_NAME: AnchorDeltaInt4Codec,
    MULTI_LAYER_NLERP_CODEC_NAME: MultiLayerNLERPCodec,
    ADAPTIVE_SHARED_HIDDEN_INT4_CODEC_NAME: AdaptiveSharedHiddenInt4Codec,
    QBI_CODEC_NAME: QBIInt4Codec,
    QBI_ADAPTIVE_CODEC_NAME: QBIAdaptiveInt4Codec,
    QBC_FP16_CODEC_NAME: QBCFP16Codec,
    QBC_INT4_CODEC_NAME: QBCInt4Codec,
    QBCLERP_CODEC_NAME: QBCLERPCodec,
    "fp16": FP16Codec,
    "int8": Int8Codec,
    "int4": Int4Codec,
    "residual_int8": ResidualInt8Codec,
    "residual_int4": ResidualInt4Codec,
    "residual_int8_zstd": ResidualInt8ZstdCodec,
    "residual_int8_lz4": ResidualInt8LZ4Codec,
    "residual_int8_xor_zstd": ResidualInt8XORZstdCodec,
    "ds_int8": DSInt8Codec,
    "ds_int4": DSInt4Codec,
    "ds_residual_int8": DSResidualInt8Codec,
    "ds_residual_int4": DSResidualInt4Codec,
    "ds_outlier_int4": DSOutlierInt4Codec,
    "ds_residual_outlier_int4": DSResidualOutlierInt4Codec,
    "ds_residual_int8_lz4": DSResidualInt8LZ4Codec,
    "ds_residual_int8_zstd": DSResidualInt8ZstdCodec,
    "ds_residual_int8_xor_zstd": DSResidualInt8XORZstdCodec,
    "outlier_int2": OutlierInt2Codec,
    "outlier_int1": OutlierInt1Codec,
    "sym_int2": SymINT2Codec,
    "asym_int2": AsymINT2Codec,
    "sym_int2_outlier": SymINT2OutlierCodec,
    "asym_int2_outlier": AsymINT2OutlierCodec,
    "sign": SignCodec,
    "sign_outlier": SignOutlierCodec,
    "ds_sym_int8": DSSymInt8Codec,
    "ds_sym_int4": DSSymInt4Codec,
    "channel_asym_int4": ChannelAsymINT4Codec,
    "sym_int2_outlier_last4_int8": SymINT2OutlierLast4Int8Codec,
    "sym_int2_outlier_layer0_fp16": SymINT2OutlierLayer0FP16Codec,
    "asym_int2_outlier_layer0_fp16": AsymINT2OutlierLayer0FP16Codec,
    "asym_int2_outlier_last4_fp16": AsymINT2OutlierLast4FP16Codec,
    "per_channel_asym_int2_outlier": PerChannelAsymINT2OutlierCodec,
    "grouped_asym_int2_dense_outlier_ds_int4": GroupedAsymINT2DenseOutlierDSInt4Codec,
    "grouped_asym_int2_dense_outlier_int4_global_topk": GroupedAsymINT2DenseOutlierInt4GlobalTopkCodec,
    "grouped_asym_int2_dense_outlier_fp16": GroupedAsymINT2DenseOutlierFP16Codec,
    "grouped_asym_int2_dense_outlier_fp16_global_topk": GroupedAsymINT2DenseOutlierFP16GlobalTopkCodec,
    "block_asym_int2_dense_outlier_int4": BlockAsymINT2DenseOutlierInt4Codec,
    "block_asym_int2_dense_outlier_int4_inner64": BlockAsymINT2DenseOutlierInt4Inner64Codec,
    "block_asym_int2_inner64_dense_outlier_int4_inner64": BlockAsymINT2Inner64DenseOutlierInt4Inner64Codec,
    "block_asym_int2_inner64_dense_outlier_int4_inner64_gain": BlockAsymINT2Inner64DenseOutlierInt4Inner64GainCodec,
    "block_asym_int2_inner64_dense_outlier_int4_inner64_wkv_mse": BlockAsymINT2Inner64DenseOutlierInt4Inner64WKVMSECodec,
    "block_asym_int2_inner64_dense_outlier_int4_inner64_wkv_gain": BlockAsymINT2Inner64DenseOutlierInt4Inner64WKVGainCodec,
    "block_asym_int2_inner64_dense_outlier_int4_inner64_token_top1_fp16_rescue": BlockAsymINT2Inner64DenseOutlierInt4Inner64TokenTop1FP16RescueCodec,
    "block_asym_int2_dense_outlier_fp16": BlockAsymINT2DenseOutlierFP16Codec,
    "grouped_sym_int2_outlier": GroupedSymINT2OutlierCodec,
    "grouped_asym_int2_outlier": GroupedAsymINT2OutlierCodec,
}
