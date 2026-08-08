"""Quantized Boundary Interpolation (QBI) static hidden-state cache."""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
from deepspeed.inference.quantization.utils import DeQuantizer, Quantizer


QBI_CODEC_NAME = "qbi"
QBI_ADAPTIVE_CODEC_NAME = "qbi_adaptive"
QBI_PREFIX_LAYERS = 0
_QBI_TEST_BITS = 4

@dataclass
class QuantTensor4:
    """Packed asymmetric INT4 tensor and its per-token group metadata."""

    q: torch.Tensor
    scale: torch.Tensor
    quant_min: torch.Tensor

    def storage_bytes(self, *, used_blocks: Optional[int] = None) -> int:
        if used_blocks is None:
            tensors = (self.q, self.scale, self.quant_min)
        else:
            used_blocks = max(0, min(int(used_blocks), int(self.q.size(1))))
            tensors = (
                self.q[:, :used_blocks],
                self.scale[:, :used_blocks],
                self.quant_min[:, :used_blocks],
            )
        return sum(int(t.numel() * t.element_size()) for t in tensors)


@dataclass
class QBICache:
    num_layers: int
    prefix_layers: int
    stride: int
    quant_group_size: int
    hidden_dim: int
    block_tokens: int
    seq_len: int
    batch_size: int
    num_blocks: int
    # Sorted global anchors. Prefix anchors are exact; non-prefix spans share
    # their boundary anchors, e.g. 0,1,2,3,7,11,...
    anchor_tensors: List[QuantTensor4]
    anchor_layer_ids: Tuple[int, ...]
    debug_metrics: Dict[str, float] = field(default_factory=dict)

    interpolation_mode: str = "group"
    selected_exact_layer_ids: Tuple[int, ...] = field(default_factory=tuple)
    explicit_exact_layer_ids: Tuple[int, ...] = field(default_factory=tuple)
    threshold_promoted_layer_ids: Tuple[int, ...] = field(default_factory=tuple)
    baseline_rel_l2_by_layer: Dict[int, float] = field(default_factory=dict)

    @property
    def device(self) -> torch.device:
        if not self.anchor_tensors:
            return torch.device("cpu")
        return self.anchor_tensors[0].q.device

    def encoded_block_count(self) -> int:
        if self.seq_len <= 0:
            return 0
        return min(int(self.num_blocks), math.ceil(int(self.seq_len) / int(self.block_tokens)))

    def storage_bytes(self) -> int:
        used_blocks = self.encoded_block_count()
        return sum(anchor.storage_bytes(used_blocks=used_blocks) for anchor in self.anchor_tensors)

    def allocated_storage_bytes(self) -> int:
        return sum(anchor.storage_bytes() for anchor in self.anchor_tensors)

    def storage_breakdown(self, *, tail_bytes: int = 0) -> Dict[str, int]:
        anchor_bytes = int(self.storage_bytes())
        allocated_bytes = int(self.allocated_storage_bytes())
        tail_bytes = int(tail_bytes)
        return {
            "anchor": int(anchor_bytes),
            "tail": int(tail_bytes),
            "total": int(anchor_bytes + tail_bytes),
            "allocated": int(allocated_bytes),
            "used_blocks": int(self.encoded_block_count()),
            "allocated_blocks": int(self.num_blocks),
        }

    def validate(self, *, require_cuda: bool = False) -> None:
        if self.num_layers <= 0:
            raise ValueError("[QBI] num_layers must be positive.")
        if self.prefix_layers != min(QBI_PREFIX_LAYERS, self.num_layers):
            raise ValueError("[QBI] prefix layers must be layers 0, 1, 2, 3 (clamped for a smaller model).")
        if self.stride <= 0 or self.quant_group_size <= 0:
            raise ValueError("[QBI] stride and quant_group_size must be positive.")
        if self.hidden_dim % 2 != 0 or self.hidden_dim % self.quant_group_size != 0:
            raise ValueError("[QBI] hidden_dim must be even and divisible by quant_group_size.")
        base_ids = qbi_anchor_layer_ids(self.num_layers, self.prefix_layers, self.stride)
        if self.interpolation_mode == "group":
            if tuple(self.anchor_layer_ids) != base_ids:
                raise ValueError(f"[QBI] anchor order {self.anchor_layer_ids} != expected {base_ids}.")
        elif self.interpolation_mode == "nearest":
            expected_order = tuple(sorted(set(int(x) for x in self.anchor_layer_ids)))
            if tuple(self.anchor_layer_ids) != expected_order:
                raise ValueError("[QBIAdaptive] nearest-mode anchors must be sorted and unique.")
            missing = sorted(set(base_ids).difference(self.anchor_layer_ids))
            if missing:
                raise ValueError(f"[QBIAdaptive] nearest-mode cache is missing base QBI anchors: {missing}.")
        else:
            raise ValueError(f"[QBI] unsupported interpolation_mode={self.interpolation_mode!r}.")
        if any(layer < 0 or layer >= self.num_layers for layer in self.anchor_layer_ids):
            raise ValueError("[QBI] anchor layer ids must be inside the model layer range.")
        if len(self.anchor_tensors) != len(self.anchor_layer_ids):
            raise ValueError("[QBI] anchor tensor count does not match the QBI layer policy.")
        expected_q = (self.batch_size, self.num_blocks, self.block_tokens, _qbi_q_width(self.hidden_dim))
        expected_meta = (
            self.batch_size,
            self.num_blocks,
            self.block_tokens,
            self.hidden_dim // self.quant_group_size,
            1,
        )
        for idx, anchor in enumerate(self.anchor_tensors):
            if require_cuda and anchor.q.device.type != "cuda":
                raise ValueError("[QBI] cache tensors must be CUDA-resident.")
            if anchor.q.dtype != torch.uint8 or tuple(anchor.q.shape) != expected_q:
                raise ValueError(f"[QBI] anchor {idx} packed tensor has an invalid dtype or shape.")
            for name, tensor in (("scale", anchor.scale), ("quant_min", anchor.quant_min)):
                if tensor.dtype != torch.float16 or tuple(tensor.shape) != expected_meta:
                    raise ValueError(f"[QBI] anchor {idx} {name} has an invalid dtype or shape.")
                if tensor.device != anchor.q.device:
                    raise ValueError(f"[QBI] anchor {idx} tensors must share one device.")
            if not anchor.q.is_contiguous() or not anchor.scale.is_contiguous() or not anchor.quant_min.is_contiguous():
                raise ValueError(f"[QBI] anchor {idx} tensors must be contiguous.")
        capacity = self.num_blocks * self.block_tokens
        if self.seq_len < 0 or self.seq_len > capacity:
            raise ValueError(f"[QBI] seq_len={self.seq_len} exceeds cache capacity={capacity}.")


    @property
    def group_size(self) -> int:
        return int(self.stride)


def qbi_anchor_layer_ids(num_layers: int, prefix_layers: int, stride: int) -> Tuple[int, ...]:
    num_layers = int(num_layers)
    prefix_layers = max(0, min(int(prefix_layers), num_layers))
    stride = int(stride)
    if num_layers < 1:
        raise ValueError(f"[QBI] num_layers must be >= 1, got {num_layers}.")
    if stride < 1:
        raise ValueError(f"[QBI] stride must be >= 1, got {stride}.")

    anchors = set(range(prefix_layers))
    cur = 0 if prefix_layers <= 1 else prefix_layers - 1
    anchors.add(int(cur))
    while cur < num_layers - 1:
        cur = min(cur + stride, num_layers - 1)
        anchors.add(int(cur))
    anchors.add(num_layers - 1)
    return tuple(sorted(anchors))


def qbi_layer_ids_csv(layer_ids, *, one_indexed: bool = False) -> str:
    offset = 1 if one_indexed else 0
    return ",".join(str(int(layer_id) + offset) for layer_id in layer_ids)


def qbi_segment_pairs(anchor_layer_ids) -> Tuple[Tuple[int, int], ...]:
    ids = [int(layer_id) for layer_id in anchor_layer_ids]
    return tuple(
        (int(left), int(right))
        for left, right in zip(ids[:-1], ids[1:])
        if int(right) - int(left) >= 2
    )


def qbi_segment_specs(anchor_layer_ids) -> str:
    return ";".join(f"{left}-{right}:linear" for left, right in qbi_segment_pairs(anchor_layer_ids))


def _qbi_int4_config(quant_group_size: int) -> Dict[str, object]:
    return {
        "num_bits": _QBI_TEST_BITS,
        "group_size": int(quant_group_size),
        "group_dim": 1,
        "symmetric": False,
    }

def _qbi_q_width(hidden_dim: int) -> int:
    if _QBI_TEST_BITS == 4:
        return int(hidden_dim) // 2
    if _QBI_TEST_BITS == 8:
        return int(hidden_dim)
    raise ValueError(f"unsupported QBI test bits: {_QBI_TEST_BITS}")


def quantize_int4(tensor: torch.Tensor, quant_group_size: int, eps: float = 1e-6) -> QuantTensor4:
    """Quantize the last dimension with the same backend/layout as DSInt4Codec."""
    del eps
    hidden_dim = int(tensor.size(-1))

    if hidden_dim % int(quant_group_size) != 0:
        raise ValueError("[QBI] input width must be divisible by quant_group_size.")
    if _QBI_TEST_BITS == 4 and hidden_dim % 2 != 0:
        raise ValueError("[QBI] INT4 input width must be even.")

    leading_shape = tuple(int(v) for v in tensor.shape[:-1])
    num_groups = hidden_dim // int(quant_group_size)
    flattened = tensor.contiguous().reshape(-1, hidden_dim)

    quantized, scale, quant_min = Quantizer(_qbi_int4_config(quant_group_size)).quantize(flattened)

    q_width = int(quantized.size(-1))
    expected_q_width = _qbi_q_width(hidden_dim)
    if q_width != expected_q_width:
        raise ValueError(
            f"[QBI] quantized width mismatch: got {q_width}, expected {expected_q_width}, "
            f"bits={_QBI_TEST_BITS}, hidden_dim={hidden_dim}."
        )

    return QuantTensor4(
        q=quantized.reshape(*leading_shape, q_width).contiguous(),
        scale=scale.reshape(*leading_shape, num_groups, 1).to(torch.float16).contiguous(),
        quant_min=quant_min.reshape(*leading_shape, num_groups, 1).to(torch.float16).contiguous(),
    )


def dequant_int4(
    quant: QuantTensor4,
    *,
    hidden_dim: int,
    quant_group_size: int,
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    leading_shape = tuple(int(v) for v in quant.q.shape[:-1])
    num_groups = int(hidden_dim) // int(quant_group_size)

    q_width = int(quant.q.size(-1))
    expected_q_width = _qbi_q_width(hidden_dim)
    if q_width != expected_q_width:
        raise ValueError(
            f"[QBI] q width mismatch: got {q_width}, expected {expected_q_width}, "
            f"bits={_QBI_TEST_BITS}, hidden_dim={hidden_dim}."
        )

    flattened_q = quant.q.contiguous().reshape(-1, q_width)
    flattened_scale = quant.scale.contiguous().reshape(-1, num_groups, 1)
    flattened_min = quant.quant_min.contiguous().reshape(-1, num_groups, 1)

    decoded = DeQuantizer(
        _qbi_int4_config(quant_group_size),
        dtype=torch.float16,
    ).dequantize(
        flattened_q,
        flattened_scale,
        flattened_min,
    )

    return decoded.reshape(*leading_shape, int(hidden_dim)).to(dtype=dtype).contiguous()

def initialize_qbi_cache(
    *,
    batch_size: int,
    num_layers: int,
    seq_len: int,
    hidden_dim: int,
    stride: int = 4,
    block_tokens: int = 64,
    quant_group_size: int = 64,
    max_seq_len: int = 0,
    device=None,
    anchor_layer_ids: Optional[Tuple[int, ...]] = None,
    interpolation_mode: str = "group",
    selected_exact_layer_ids: Tuple[int, ...] = tuple(),
    explicit_exact_layer_ids: Tuple[int, ...] = tuple(),
    threshold_promoted_layer_ids: Tuple[int, ...] = tuple(),
    baseline_rel_l2_by_layer: Optional[Dict[int, float]] = None,
    group_size: Optional[int] = None,
) -> QBICache:
    if group_size is not None:
        stride = int(group_size)
    prefix_layers = min(QBI_PREFIX_LAYERS, int(num_layers))
    capacity = max(int(seq_len), int(max_seq_len))
    num_blocks = max(1, math.ceil(capacity / int(block_tokens)))
    anchor_ids = (
        qbi_anchor_layer_ids(num_layers, prefix_layers, stride)
        if anchor_layer_ids is None else tuple(int(x) for x in anchor_layer_ids)
    )
    q_shape = (int(batch_size), num_blocks, int(block_tokens), _qbi_q_width(hidden_dim))
    meta_shape = (
        int(batch_size),
        num_blocks,
        int(block_tokens),
        int(hidden_dim) // int(quant_group_size),
        1,
    )
    anchors = [
        QuantTensor4(
            q=torch.zeros(q_shape, dtype=torch.uint8, device=device),
            # One avoids division by zero in unused padding positions.
            scale=torch.ones(meta_shape, dtype=torch.float16, device=device),
            quant_min=torch.zeros(meta_shape, dtype=torch.float16, device=device),
        )
        for _ in anchor_ids
    ]
    cache = QBICache(
        num_layers=int(num_layers),
        prefix_layers=prefix_layers,
        stride=int(stride),
        quant_group_size=int(quant_group_size),
        hidden_dim=int(hidden_dim),
        block_tokens=int(block_tokens),
        seq_len=int(seq_len),
        batch_size=int(batch_size),
        num_blocks=num_blocks,
        anchor_tensors=anchors,
        anchor_layer_ids=anchor_ids,
        interpolation_mode=str(interpolation_mode),
        selected_exact_layer_ids=tuple(int(x) for x in selected_exact_layer_ids),
        explicit_exact_layer_ids=tuple(int(x) for x in explicit_exact_layer_ids),
        threshold_promoted_layer_ids=tuple(int(x) for x in threshold_promoted_layer_ids),
        baseline_rel_l2_by_layer=dict(baseline_rel_l2_by_layer or {}),
    )
    cache.validate()
    return cache


def update_qbi_block(
    cache: QBICache,
    hidden_block: torch.Tensor,
    *,
    block_idx: int,
    valid_tokens: int,
    eps: float = 1e-6,
) -> Dict[str, float]:
    """Quantize the QBI anchors from [B, L, valid_tokens, hidden_dim]."""
    cache.validate()
    if hidden_block.dim() != 4:
        raise ValueError(f"[QBI] hidden_block must be [B, L, T, D], got {tuple(hidden_block.shape)}.")
    if tuple(hidden_block.shape[:2]) != (cache.batch_size, cache.num_layers):
        raise ValueError("[QBI] hidden block batch/layer shape does not match the cache.")
    if int(hidden_block.size(3)) != cache.hidden_dim:
        raise ValueError("[QBI] hidden block width does not match the cache.")
    if block_idx < 0 or block_idx >= cache.num_blocks:
        raise ValueError(f"[QBI] block_idx={block_idx} is outside cache capacity.")
    valid_tokens = int(valid_tokens)
    if valid_tokens <= 0 or valid_tokens > cache.block_tokens or valid_tokens > int(hidden_block.size(2)):
        raise ValueError(f"[QBI] invalid valid_tokens={valid_tokens}.")

    for anchor, layer_id in zip(cache.anchor_tensors, cache.anchor_layer_ids):
        quant = quantize_int4(
            hidden_block[:, int(layer_id), :valid_tokens].contiguous(),
            cache.quant_group_size,
            eps=eps,
        )
        anchor.q[:, block_idx].zero_()
        anchor.scale[:, block_idx].fill_(1.0)
        anchor.quant_min[:, block_idx].zero_()
        anchor.q[:, block_idx, :valid_tokens].copy_(quant.q)
        anchor.scale[:, block_idx, :valid_tokens].copy_(quant.scale)
        anchor.quant_min[:, block_idx, :valid_tokens].copy_(quant.quant_min)

    prefix_count = cache.prefix_layers
    segment_count = len(qbi_segment_pairs(cache.anchor_layer_ids))
    metrics = {
        "qbi_blocks_encoded": float(cache.batch_size),
        "qbi_anchors_encoded": float(cache.batch_size * len(cache.anchor_tensors)),
        "qbi_prefix_anchors_encoded": float(cache.batch_size * prefix_count),
        "qbi_boundary_groups_encoded": float(cache.batch_size * segment_count),
        "qbi_segments_encoded": float(cache.batch_size * segment_count),
        "qbi_anchor_count": float(len(cache.anchor_tensors)),
        "qbi_segment_count": float(segment_count),
    }
    cache.debug_metrics.update(metrics)
    return metrics


def encode_hidden_into_qbi_cache(
    cache: QBICache,
    hidden_states: torch.Tensor,
    *,
    seq_len: int = None,
    eps: float = 1e-6,
) -> Dict[str, float]:
    if hidden_states.dim() != 4:
        raise ValueError(f"[QBI] hidden_states must be [B, L, T, D], got {tuple(hidden_states.shape)}.")
    effective_len = int(hidden_states.size(2) if seq_len is None else seq_len)
    totals: Dict[str, float] = {}
    for block_idx in range(math.ceil(effective_len / cache.block_tokens)):
        start = block_idx * cache.block_tokens
        valid = min(cache.block_tokens, effective_len - start)
        metrics = update_qbi_block(
            cache,
            hidden_states[:, :, start:start + valid],
            block_idx=block_idx,
            valid_tokens=valid,
            eps=eps,
        )
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + float(value)
    cache.seq_len = effective_len
    return totals


def _decode_anchor(cache: QBICache, anchor_idx: int, dtype: torch.dtype) -> torch.Tensor:
    if cache.seq_len == 0:
        return torch.empty(
            (cache.batch_size, 0, cache.hidden_dim),
            dtype=dtype,
            device=cache.device,
        )
    encoded_blocks = math.ceil(cache.seq_len / cache.block_tokens)
    anchor = cache.anchor_tensors[int(anchor_idx)]
    decoded = dequant_int4(
        QuantTensor4(
            q=anchor.q[:, :encoded_blocks],
            scale=anchor.scale[:, :encoded_blocks],
            quant_min=anchor.quant_min[:, :encoded_blocks],
        ),
        hidden_dim=cache.hidden_dim,
        quant_group_size=cache.quant_group_size,
        dtype=dtype,
    )
    return decoded.reshape(cache.batch_size, encoded_blocks * cache.block_tokens, cache.hidden_dim)[:, :cache.seq_len]






def qbi_layer_anchor_indices(cache: QBICache, layer_id: int) -> Tuple[int, int, int, int]:
    """Return left/right anchor tensor indices and their layer ids."""
    layer_id = int(layer_id)
    if layer_id < 0 or layer_id >= cache.num_layers:
        raise ValueError(f"[QBI] layer_id={layer_id} is outside [0, {cache.num_layers}).")
    if cache.interpolation_mode not in {"group", "nearest"}:
        raise ValueError(f"[QBI] unsupported interpolation_mode={cache.interpolation_mode!r}.")

    anchor_ids = cache.anchor_layer_ids
    if layer_id in anchor_ids:
        idx = anchor_ids.index(layer_id)
        return idx, idx, layer_id, layer_id

    right_idx = next((idx for idx, anchor_layer in enumerate(anchor_ids) if anchor_layer > layer_id), None)
    if right_idx is None or right_idx <= 0:
        raise RuntimeError(f"[QBIAdaptive] layer {layer_id} is not bracketed by stored anchors {anchor_ids}.")
    left_idx = right_idx - 1
    return left_idx, right_idx, int(anchor_ids[left_idx]), int(anchor_ids[right_idx])

def qbi_compare_block(
    cache: QBICache,
    hidden_block: torch.Tensor,
    *,
    block_idx: int,
    token_start: int = 0,
    token_end: int = None,
) -> Dict[str, float]:
    """Compare one encoded QBI block with its raw hidden-state reference.

    Anchor error covers unique non-prefix first/last boundary layers only.
    Total error covers every non-prefix layer after boundary dequantization
    and interpolation.
    """
    cache.validate()
    if hidden_block.dim() != 4:
        raise ValueError(f"[QBICompare] hidden_block must be [B, L, T, D], got {tuple(hidden_block.shape)}.")
    if tuple(hidden_block.shape[:2]) != (cache.batch_size, cache.num_layers):
        raise ValueError("[QBICompare] hidden block batch/layer shape does not match the cache.")
    if int(hidden_block.size(3)) != cache.hidden_dim:
        raise ValueError("[QBICompare] hidden block width does not match the cache.")
    block_idx = int(block_idx)
    if block_idx < 0 or block_idx >= cache.num_blocks:
        raise ValueError(f"[QBICompare] invalid block_idx={block_idx}.")

    token_start = int(token_start)
    token_end = int(hidden_block.size(2) if token_end is None else token_end)
    if token_start < 0 or token_end <= token_start or token_end > int(hidden_block.size(2)):
        raise ValueError(
            f"[QBICompare] invalid token range [{token_start}, {token_end}) "
            f"for hidden block length {int(hidden_block.size(2))}."
        )

    device = hidden_block.device
    accumulators = {
        "anchor_error_sq": torch.zeros((), dtype=torch.float32, device=device),
        "anchor_reference_sq": torch.zeros((), dtype=torch.float32, device=device),
        "anchor_max_abs": torch.zeros((), dtype=torch.float32, device=device),
        "total_error_sq": torch.zeros((), dtype=torch.float32, device=device),
        "total_reference_sq": torch.zeros((), dtype=torch.float32, device=device),
        "total_max_abs": torch.zeros((), dtype=torch.float32, device=device),
    }
    anchor_compare_count = 0
    total_compare_count = 0
    per_layer_metrics: Dict[int, Dict[str, Dict[str, object]]] = {}

    def accumulate(prefix: str, actual: torch.Tensor, reference: torch.Tensor):
        diff = actual.to(torch.float32) - reference.to(torch.float32)
        reference_f = reference.to(torch.float32)
        error_sq = torch.sum(diff * diff)
        reference_sq = torch.sum(reference_f * reference_f)
        max_abs = diff.abs().amax()
        compare_count = int(actual.numel()) // cache.hidden_dim
        accumulators[f"{prefix}_error_sq"] += error_sq
        accumulators[f"{prefix}_reference_sq"] += reference_sq
        accumulators[f"{prefix}_max_abs"] = torch.maximum(
            accumulators[f"{prefix}_max_abs"],
            max_abs,
        )
        return error_sq, reference_sq, max_abs, compare_count

    def adjacent_cosine_stats(
        fp16_left: torch.Tensor,
        fp16_right: torch.Tensor,
        recon_left: torch.Tensor,
        recon_right: torch.Tensor,
    ) -> Dict[str, float]:
        fp16_left_f = fp16_left.to(torch.float32)
        fp16_right_f = fp16_right.to(torch.float32)
        recon_left_f = recon_left.to(torch.float32)
        recon_right_f = recon_right.to(torch.float32)
        compare_count = int(fp16_left.numel()) // cache.hidden_dim
        return {
            "compare_count": float(compare_count),
            "fp16_dot": float(torch.sum(fp16_left_f * fp16_right_f).item()),
            "fp16_left_sq": float(torch.sum(fp16_left_f * fp16_left_f).item()),
            "fp16_right_sq": float(torch.sum(fp16_right_f * fp16_right_f).item()),
            "recon_dot": float(torch.sum(recon_left_f * recon_right_f).item()),
            "recon_left_sq": float(torch.sum(recon_left_f * recon_left_f).item()),
            "recon_right_sq": float(torch.sum(recon_right_f * recon_right_f).item()),
        }

    decoded_boundaries: Dict[int, torch.Tensor] = {}
    for anchor_idx, layer_id in enumerate(cache.anchor_layer_ids):
        layer_id = int(layer_id)
        if layer_id in decoded_boundaries:
            continue
        anchor = cache.anchor_tensors[anchor_idx]
        quant_slice = QuantTensor4(
            q=anchor.q[:, block_idx, token_start:token_end],
            scale=anchor.scale[:, block_idx, token_start:token_end],
            quant_min=anchor.quant_min[:, block_idx, token_start:token_end],
        )
        decoded = dequant_int4(
            quant_slice,
            hidden_dim=cache.hidden_dim,
            quant_group_size=cache.quant_group_size,
            dtype=torch.float32,
        )
        decoded_boundaries[layer_id] = decoded
        if layer_id >= cache.prefix_layers:
            reference = hidden_block[:, layer_id, token_start:token_end]
            error_sq, reference_sq, max_abs, compare_count = accumulate("anchor", decoded, reference)
            per_layer_metrics.setdefault(layer_id, {})["anchor_quant"] = {
                "error_sq": error_sq,
                "reference_sq": reference_sq,
                "max_abs": max_abs,
                "compare_count": compare_count,
            }
            anchor_compare_count += compare_count

    reconstructed_layers: Dict[int, torch.Tensor] = {}

    def reconstruct_layer(layer_id: int) -> torch.Tensor:
        layer_id = int(layer_id)
        if layer_id in reconstructed_layers:
            return reconstructed_layers[layer_id]
        _, _, start, end = qbi_layer_anchor_indices(cache, layer_id)
        left = decoded_boundaries[start]
        if start == end:
            reconstructed = left
        else:
            right = decoded_boundaries[end]
            t = float(layer_id - start) / float(end - start)
            reconstructed = torch.lerp(left, right, t)
        reconstructed_layers[layer_id] = reconstructed
        return reconstructed

    for layer_id in range(cache.prefix_layers, cache.num_layers):
        reconstructed = reconstruct_layer(layer_id)
        reference = hidden_block[:, layer_id, token_start:token_end]
        error_sq, reference_sq, max_abs, compare_count = accumulate("total", reconstructed, reference)
        per_layer_metrics.setdefault(layer_id, {})["total"] = {
            "error_sq": error_sq,
            "reference_sq": reference_sq,
            "max_abs": max_abs,
            "compare_count": compare_count,
        }
        total_compare_count += compare_count

    adjacent_layer_metrics: Dict[Tuple[int, int], Dict[str, float]] = {}
    for left_layer in range(cache.num_layers - 1):
        right_layer = left_layer + 1
        adjacent_layer_metrics[(left_layer, right_layer)] = adjacent_cosine_stats(
            hidden_block[:, left_layer, token_start:token_end],
            hidden_block[:, right_layer, token_start:token_end],
            reconstruct_layer(left_layer),
            reconstruct_layer(right_layer),
        )

    metrics = {
        "qbi_anchor_quant_compare_count": float(anchor_compare_count),
        "qbi_anchor_quant_error_sq": float(accumulators["anchor_error_sq"].item()),
        "qbi_anchor_quant_reference_sq": float(accumulators["anchor_reference_sq"].item()),
        "qbi_anchor_quant_max_abs": float(accumulators["anchor_max_abs"].item()),
        "qbi_total_compare_count": float(total_compare_count),
        "qbi_total_error_sq": float(accumulators["total_error_sq"].item()),
        "qbi_total_reference_sq": float(accumulators["total_reference_sq"].item()),
        "qbi_total_max_abs": float(accumulators["total_max_abs"].item()),
    }
    for layer_id, layer_kinds in per_layer_metrics.items():
        for kind, values in layer_kinds.items():
            prefix = f"qbi_layer_{layer_id}_{kind}"
            metrics[f"{prefix}_compare_count"] = float(values["compare_count"])
            metrics[f"{prefix}_error_sq"] = float(values["error_sq"].item())
            metrics[f"{prefix}_reference_sq"] = float(values["reference_sq"].item())
            metrics[f"{prefix}_max_abs"] = float(values["max_abs"].item())
    for (left_layer, right_layer), values in adjacent_layer_metrics.items():
        prefix = f"qbi_adjacent_layer_{left_layer}_{right_layer}"
        for name, value in values.items():
            metrics[f"{prefix}_{name}"] = float(value)
    return metrics

def qbi_decode_layer(cache: QBICache, layer_id: int, *, output_dtype=torch.float16) -> torch.Tensor:
    cache.validate()
    layer_id = int(layer_id)
    left_anchor_idx, right_anchor_idx, start, end = qbi_layer_anchor_indices(cache, layer_id)
    left = _decode_anchor(cache, left_anchor_idx, output_dtype)
    if layer_id == start or start == end:
        return left
    right = _decode_anchor(cache, right_anchor_idx, output_dtype)
    if layer_id == end:
        return right
    t = float(layer_id - start) / float(end - start)
    return torch.lerp(left.to(torch.float32), right.to(torch.float32), t).to(output_dtype).contiguous()


def qbi_decode_all_layers(cache: QBICache, *, output_dtype=torch.float16) -> torch.Tensor:
    return torch.stack(
        [qbi_decode_layer(cache, layer_id, output_dtype=output_dtype) for layer_id in range(cache.num_layers)],
        dim=1,
    )


def select_qbi_threshold_exact_layers(
    hidden_states: torch.Tensor,
    *,
    stride: int = 4,
    block_tokens: int = 64,
    quant_group_size: int,
    rel_l2_threshold: float,
    eps: float = 1e-6,
    group_size: Optional[int] = None,
) -> Tuple[Tuple[int, ...], Dict[int, float]]:
    """Select additional exact layers from baseline-QBI prefill reconstruction error."""
    if group_size is not None:
        stride = int(group_size)
    if hidden_states.dim() != 4:
        raise ValueError(
            f"[QBIAdaptive] hidden_states must be [B, L, T, D], got {tuple(hidden_states.shape)}."
        )
    threshold = float(rel_l2_threshold)
    if threshold < 0.0:
        raise ValueError(f"[QBIAdaptive] rel_l2_threshold must be non-negative, got {threshold}.")

    batch_size, num_layers, seq_len, hidden_dim = (int(v) for v in hidden_states.shape)
    baseline = initialize_qbi_cache(
        batch_size=batch_size,
        num_layers=num_layers,
        seq_len=seq_len,
        hidden_dim=hidden_dim,
        stride=int(stride),
        block_tokens=int(block_tokens),
        quant_group_size=int(quant_group_size),
        max_seq_len=seq_len,
        device=hidden_states.device,
    )
    encode_hidden_into_qbi_cache(baseline, hidden_states, seq_len=seq_len, eps=float(eps))

    base_anchor_ids = set(qbi_anchor_layer_ids(num_layers, baseline.prefix_layers, stride))
    promoted = []
    rel_l2_by_layer: Dict[int, float] = {}
    for layer_id in range(baseline.prefix_layers, num_layers):
        reconstructed = qbi_decode_layer(baseline, layer_id, output_dtype=torch.float32)
        reference = hidden_states[:, layer_id, :seq_len].to(torch.float32)
        diff = reconstructed - reference
        error_sq = float(torch.sum(diff * diff).item())
        reference_sq = float(torch.sum(reference * reference).item())
        rel_l2 = (error_sq / max(reference_sq, 1e-12)) ** 0.5
        rel_l2_by_layer[layer_id] = float(rel_l2)
        if rel_l2 > threshold and layer_id not in base_anchor_ids:
            promoted.append(layer_id)

    return tuple(promoted), rel_l2_by_layer

