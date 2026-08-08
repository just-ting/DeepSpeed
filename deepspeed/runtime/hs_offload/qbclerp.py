"""QBCLERP hidden-state cache: Quantized Boundary-Curvature LERP.

This module is intentionally independent from the older boundary-curvature codecs. It implements one codec,
``qbclerp``, with group-wise asymmetric INT4 storage for both anchors and
endpoint-curvature tensors.
"""

import math
import os
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import ClassVar, Dict, List, Optional, Tuple

import torch


QBCLERP_CODEC_NAME = "qbclerp"
_QBCLERP_SCRATCH_ROLES = ("left", "left_adj", "right_prev", "right")


def _tensor_nbytes(tensor: torch.Tensor) -> int:
    return int(tensor.numel() * tensor.element_size())


def _event_pairs_ms(event_pairs) -> float:
    total_ms = 0.0
    kept = []
    for start, end in event_pairs:
        try:
            end.synchronize()
            total_ms += float(start.elapsed_time(end))
        except Exception:
            kept.append((start, end))
    event_pairs[:] = kept
    return float(total_ms)


def _cuda_timing_pair(enabled: bool, device: torch.device):
    if not enabled or device.type != "cuda" or not torch.cuda.is_available():
        return None
    return torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)


def _env_flag_enabled(name: str, default: str = "0") -> bool:
    raw = os.environ.get(name, default)
    return str(raw).strip().lower() not in ("", "0", "false", "no", "off")


def qbclerp_layer_ids_csv(layer_ids, *, one_indexed: bool = False) -> str:
    offset = 1 if one_indexed else 0
    return ",".join(str(int(layer_id) + offset) for layer_id in layer_ids)


def curvature_gamma(k, n):
    k = int(k)
    n = int(n)
    if n <= 1:
        return 0.0
    return float(k * (k - 1)) / float(2 * (n - 1)) - float(k) / 2.0


def _segments_from_anchor_layer_ids(anchor_layer_ids: List[int]) -> List[Tuple[int, int]]:
    """Derive the (left, right) interpolated-segment pairs implied by a sorted
    anchor layer list. A gap of exactly 1 between consecutive anchors needs no
    interpolation (both endpoints are already stored), so it is not a segment.
    """
    segments = []
    for left, right in zip(anchor_layer_ids[:-1], anchor_layer_ids[1:]):
        if int(right) - int(left) >= 2:
            segments.append((int(left), int(right)))
    return segments


def qbclerp_validate_custom_anchor_layer_ids(anchor_layer_ids: List[int], num_layers: int) -> List[int]:
    """Validate and normalize an explicit (e.g. curvature-derived, non-uniform-stride)
    anchor layer list before it is used to build a QBCLERPCache. Raises ValueError on
    any structural problem so a malformed override fails fast instead of silently
    decoding garbage.
    """
    num_layers = int(num_layers)
    anchors = sorted(int(x) for x in anchor_layer_ids)
    if len(anchors) != len(set(anchors)):
        raise ValueError(f"[QBCLERP] custom anchor_layer_ids has duplicates: {anchors}.")
    if any(a < 0 or a >= num_layers for a in anchors):
        raise ValueError(f"[QBCLERP] custom anchor_layer_ids out of range for num_layers={num_layers}: {anchors}.")
    if not anchors or anchors[0] != 0:
        raise ValueError(f"[QBCLERP] custom anchor_layer_ids must include layer 0, got {anchors}.")
    if anchors[-1] != num_layers - 1:
        raise ValueError(
            f"[QBCLERP] custom anchor_layer_ids must include the last layer ({num_layers - 1}), got {anchors}."
        )
    return anchors


def _percentile(values: List[float], pct: float) -> float:
    """Linear-interpolated percentile over a list of floats (numpy 'linear' method).
    Kept dependency-free so it can run inside the decode hot path.
    """
    if not values:
        raise ValueError("[QBCLERP] percentile of empty sequence.")
    s = sorted(float(v) for v in values)
    if len(s) == 1:
        return s[0]
    idx = (float(pct) / 100.0) * (len(s) - 1)
    lo = int(math.floor(idx))
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def qbclerp_adjacent_layer_curvature(hidden_by_layer: List[torch.Tensor]) -> List[float]:
    """Runtime curvature profile from real fp16 prefill hidden states.

    hidden_by_layer[l] is layer l's hidden block, any shape, treated as one
    flattened vector per layer. Returns curvature[l] = 1 - cosine(layer l, l+1)
    for l in [0, num_layers-2], matching the offline
    ``qbclerp_adjacent_layer_{l}_{l+1}_fp16_cosine`` definition (a single global
    cosine over all tokens x dims, not a per-token mean).
    """
    num_layers = len(hidden_by_layer)
    if num_layers < 2:
        raise ValueError(f"[QBCLERP] curvature needs >= 2 layers, got {num_layers}.")
    flats = [h.detach().to(torch.float32).reshape(-1) for h in hidden_by_layer]
    curvature: List[float] = []
    for left, right in zip(flats[:-1], flats[1:]):
        dot = float(torch.dot(left, right).item())
        left_sq = float(torch.dot(left, left).item())
        right_sq = float(torch.dot(right, right).item())
        denom = (left_sq * right_sq) ** 0.5
        cosine = dot / denom if denom > 1e-12 else 0.0
        curvature.append(1.0 - cosine)
    return curvature


def qbclerp_runtime_curvature_anchors(
    curvature: List[float],
    *,
    n_mult: float,
    budget_pct: float = 70.0,
    outlier_pct: float = 99.0,
    force_prefix_layers: int = 0,
) -> List[int]:
    """Decide anchor layers at runtime from a curvature profile, with no offline
    calibration. Single left-to-right greedy pass with two rules:

    * outlier rule: a single gap whose curvature exceeds the ``outlier_pct``
      percentile (of the whole profile) forces an anchor boundary regardless of
      how much budget is left. This auto-protects the sharpest layers (e.g. the
      early prefix layers whose curvature is an outlier) without a separate
      prefix step.
    * budget rule: otherwise accumulate curvature and cut once the running sum
      exceeds ``n_mult * percentile(non_outliers, budget_pct)``. The percentile
      is taken over the non-outlier gaps so the extreme early gaps do not inflate
      the "typical" curvature used as the budget unit.

    ``force_prefix_layers`` (default 0 = pure curvature, as validated) optionally
    pins layers 0..force_prefix_layers-1 as literal anchors before the greedy
    pass, for models where the true danger layers are NOT curvature outliers
    (e.g. opt, where layers 2-3 must be anchors but look locally flat).

    curvature[i] is the gap between layer i and i+1; returns a sorted anchor
    layer-id list including layer 0 and the last layer.
    """
    n_gaps = len(curvature)
    num_layers = n_gaps + 1
    if num_layers < 2:
        raise ValueError(f"[QBCLERP] runtime curvature needs >= 2 layers, got {num_layers}.")
    force_prefix_layers = max(0, min(int(force_prefix_layers), num_layers))

    outlier_threshold = _percentile(curvature, outlier_pct)
    non_outliers = [c for c in curvature if c <= outlier_threshold] or list(curvature)
    budget = float(n_mult) * _percentile(non_outliers, budget_pct)

    anchors = set(range(force_prefix_layers))  # pinned prefix anchors (may be empty)
    anchors.add(0)
    cur_start = max(0, force_prefix_layers - 1)
    cur_sum = 0.0
    for i in range(cur_start, n_gaps):
        c = curvature[i]
        if c > outlier_threshold and i > cur_start:
            anchors.add(i)
            cur_start = i
            cur_sum = 0.0
        elif cur_sum + c > budget and i > cur_start:
            anchors.add(i)
            cur_start = i
            cur_sum = 0.0
        cur_sum += c
    anchors.add(num_layers - 1)
    return sorted(anchors)


def qbclerp_segment_rel_l2(hidden_by_layer: List[torch.Tensor], left_layer: int, right_layer: int) -> float:
    """Worst inner-layer QBCLERP reconstruction rel-L2 for one anchor gap.

    The runtime scheduler only needs to decide whether a candidate ``left`` ->
    ``right`` gap is safe to interpolate. This matches the production QBCLERP
    formula before INT4 quantization and returns the max per-layer rel-L2 across
    the segment's inner layers so a single bad layer cannot be diluted by the
    rest of the segment.
    """
    num_layers = len(hidden_by_layer)
    left_layer = int(left_layer)
    right_layer = int(right_layer)
    if num_layers < 2:
        raise ValueError(f"[QBCLERP] runtime rel-l2 needs >= 2 layers, got {num_layers}.")
    if left_layer < 0 or right_layer >= num_layers or right_layer <= left_layer:
        raise ValueError(
            f"[QBCLERP] invalid rel-l2 segment [{left_layer}, {right_layer}] for num_layers={num_layers}."
        )
    if right_layer - left_layer < 2:
        return 0.0

    base_shape = tuple(hidden_by_layer[0].shape)
    for layer_idx, hidden in enumerate(hidden_by_layer):
        if tuple(hidden.shape) != base_shape:
            raise ValueError(
                "[QBCLERP] runtime rel-l2 requires equal hidden shapes across layers: "
                f"layer0={base_shape}, layer{layer_idx}={tuple(hidden.shape)}."
            )

    n = int(right_layer) - int(left_layer)
    max_rel_l2 = 0.0
    with torch.no_grad():
        h_left = hidden_by_layer[left_layer].detach().to(torch.float32)
        h_left_adj = hidden_by_layer[left_layer + 1].detach().to(torch.float32)
        h_right_prev = hidden_by_layer[right_layer - 1].detach().to(torch.float32)
        h_right = hidden_by_layer[right_layer].detach().to(torch.float32)
        curvature = (h_right - h_right_prev) - (h_left_adj - h_left)

        for layer_idx in range(left_layer + 1, right_layer):
            k = int(layer_idx) - int(left_layer)
            reference = hidden_by_layer[layer_idx].detach().to(torch.float32)
            recon = torch.lerp(h_left, h_right, float(k) / float(n)).add(
                curvature,
                alpha=float(curvature_gamma(k, n)),
            )
            diff = recon - reference
            error_sq = float(torch.sum(diff * diff).item())
            reference_sq = float(torch.sum(reference * reference).item())
            if reference_sq <= 1e-12:
                rel_l2 = 0.0 if error_sq <= 1e-12 else float("inf")
            else:
                rel_l2 = float(math.sqrt(error_sq / reference_sq))
            max_rel_l2 = max(max_rel_l2, rel_l2)

    return float(max_rel_l2)


def qbclerp_segment_rel_l2_matrix(
    hidden_by_layer: List[torch.Tensor],
    *,
    n_mult: Optional[float] = None,
    budget_pct: float = 70.0,
    outlier_pct: float = 99.0,
    force_prefix_layers: int = 0,
) -> Dict[str, object]:
    """Compute the full upper-triangular QBCLERP window-error matrix.

    ``matrix[left][right]`` is the same worst-inner-layer rel-L2 score used by
    the runtime rel-L2 anchor scheduler when layers ``left`` and ``right`` are
    treated as anchors. Diagonal/lower-triangle entries are ``None`` so the JSON
    dump can be plotted directly as an upper-triangular heatmap.
    """
    num_layers = len(hidden_by_layer)
    if num_layers < 2:
        raise ValueError(f"[QBCLERP] window-error matrix needs >= 2 layers, got {num_layers}.")

    matrix: List[List[Optional[float]]] = [[None for _ in range(num_layers)] for _ in range(num_layers)]
    records: List[Dict[str, float]] = []
    for left in range(num_layers):
        for right in range(left + 1, num_layers):
            rel_l2 = float(qbclerp_segment_rel_l2(hidden_by_layer, left, right))
            matrix[left][right] = rel_l2
            records.append(
                {
                    "start_layer": int(left),
                    "end_layer": int(right),
                    "gap": int(right - left),
                    "rel_l2": rel_l2,
                }
            )

    payload: Dict[str, object] = {
        "num_layers": int(num_layers),
        "score": "qbclerp_worst_inner_layer_rel_l2",
        "matrix_layout": "upper_triangular_start_layer_by_end_layer",
        "matrix": matrix,
        "records": records,
    }

    if n_mult is not None:
        target_gap = max(2, min(int(round(float(n_mult))), num_layers - 1))
        window_records: List[Dict[str, float]] = []
        for left in range(0, num_layers - target_gap):
            right = left + target_gap
            rel_l2 = float(matrix[left][right])
            window_records.append(
                {
                    "start_layer": int(left),
                    "end_layer": int(right),
                    "gap": int(target_gap),
                    "rel_l2": rel_l2,
                }
            )
        if not window_records:
            rel_l2 = float(matrix[0][num_layers - 1])
            window_records.append(
                {
                    "start_layer": 0,
                    "end_layer": int(num_layers - 1),
                    "gap": int(num_layers - 1),
                    "rel_l2": rel_l2,
                }
            )

        window_errors = [float(record["rel_l2"]) for record in window_records]
        outlier_threshold = _percentile(window_errors, outlier_pct)
        non_outliers = [err for err in window_errors if err <= outlier_threshold] or list(window_errors)
        budget = _percentile(non_outliers, budget_pct)
        payload["calibration"] = {
            "runtime_n": float(n_mult),
            "target_gap": int(target_gap),
            "budget_pct": float(budget_pct),
            "outlier_pct": float(outlier_pct),
            "force_prefix_layers": int(force_prefix_layers),
            "outlier_threshold": float(outlier_threshold),
            "budget": float(budget),
            "window_errors": window_records,
        }

    return payload



def qbclerp_runtime_rel_l2_anchors(
    hidden_by_layer: List[torch.Tensor],
    *,
    n_mult: float,
    budget_pct: float = 70.0,
    outlier_pct: float = 99.0,
    force_prefix_layers: int = 0,
) -> List[int]:
    """Decide runtime anchors from direct QBCLERP reconstruction rel-L2.

    ``n_mult`` is kept for compatibility with ``HS_QBCLERP_RUNTIME_N``. In this
    rel-L2 scheduler it acts as the target calibration gap: we measure worst
    inner-layer rel-L2 on windows of roughly N layers, take ``budget_pct`` over
    non-outlier windows, then greedily extend each segment while its worst
    inner-layer rel-L2 stays within that budget. Smaller N therefore remains
    more conservative.
    """
    num_layers = len(hidden_by_layer)
    if num_layers < 2:
        raise ValueError(f"[QBCLERP] runtime rel-l2 needs >= 2 layers, got {num_layers}.")
    force_prefix_layers = max(0, min(int(force_prefix_layers), num_layers))
    target_gap = max(2, min(int(round(float(n_mult))), num_layers - 1))

    window_errors: List[float] = []
    for left in range(0, num_layers - target_gap):
        right = left + target_gap
        window_errors.append(qbclerp_segment_rel_l2(hidden_by_layer, left, right))
    if not window_errors:
        window_errors.append(qbclerp_segment_rel_l2(hidden_by_layer, 0, num_layers - 1))

    outlier_threshold = _percentile(window_errors, outlier_pct)
    non_outliers = [err for err in window_errors if err <= outlier_threshold] or list(window_errors)
    budget = _percentile(non_outliers, budget_pct)

    anchors = set(range(force_prefix_layers))
    anchors.add(0)
    cur_start = max(0, force_prefix_layers - 1)
    right = cur_start + 1
    while right < num_layers:
        rel_l2 = qbclerp_segment_rel_l2(hidden_by_layer, cur_start, right)
        if right > cur_start + 1 and rel_l2 > budget:
            anchor = right - 1
            anchors.add(anchor)
            cur_start = anchor
            right = cur_start + 1
            continue
        right += 1

    anchors.add(num_layers - 1)
    return sorted(anchors)


def build_qbclerp_schedule(num_layers: int, prefix_layers: int, stride: int):
    num_layers = int(num_layers)
    prefix_layers = max(0, min(int(prefix_layers), num_layers))
    stride = int(stride)
    if num_layers < 1:
        raise ValueError(f"[QBCLERP] num_layers must be >= 1, got {num_layers}.")
    if stride < 1:
        raise ValueError(f"[QBCLERP] stride must be >= 1, got {stride}.")

    anchors = set()
    for layer in range(prefix_layers):
        anchors.add(int(layer))

    cur = 0 if prefix_layers <= 1 else prefix_layers - 1
    anchors.add(int(cur))
    while cur < num_layers - 1:
        nxt = min(cur + stride, num_layers - 1)
        anchors.add(int(nxt))
        cur = nxt
    anchors.add(num_layers - 1)

    anchor_layer_ids = sorted(anchors)
    segments = _segments_from_anchor_layer_ids(anchor_layer_ids)
    return anchor_layer_ids, segments


@dataclass(frozen=True)
class QBCLERPSegment:
    segment_id: int
    left_layer: int
    right_layer: int
    left_anchor_slot: int
    right_anchor_slot: int
    n: int


@dataclass(frozen=True)
class QBCLERPDecodeInfo:
    layer: int
    is_anchor: bool
    anchor_slot: Optional[int]
    segment_id: Optional[int]
    left_anchor_slot: Optional[int]
    right_anchor_slot: Optional[int]
    k: Optional[int]
    n: Optional[int]
    alpha: Optional[float]
    gamma: Optional[float]


@dataclass
class QBCLERPQuantizedArena:
    anchor_q4: torch.Tensor
    anchor_scale: torch.Tensor
    anchor_min: torch.Tensor
    curve_q4: torch.Tensor
    curve_scale: torch.Tensor
    curve_min: torch.Tensor

    @classmethod
    def allocate(
        cls,
        *,
        num_blocks: int,
        num_anchor_slots: int,
        num_segments: int,
        batch_size: int,
        block_tokens: int,
        hidden_dim: int,
        quant_group_size: int,
        device,
    ):
        num_blocks = int(num_blocks)
        num_anchor_slots = int(num_anchor_slots)
        num_segments = int(num_segments)
        batch_size = int(batch_size)
        block_tokens = int(block_tokens)
        hidden_dim = int(hidden_dim)
        quant_group_size = int(quant_group_size)
        packed_dim = hidden_dim // 2
        num_groups = hidden_dim // quant_group_size
        return cls(
            anchor_q4=torch.zeros(
                (num_blocks, num_anchor_slots, batch_size, block_tokens, packed_dim),
                dtype=torch.uint8,
                device=device,
            ),
            anchor_scale=torch.ones(
                (num_blocks, num_anchor_slots, batch_size, block_tokens, num_groups),
                dtype=torch.float16,
                device=device,
            ),
            anchor_min=torch.zeros(
                (num_blocks, num_anchor_slots, batch_size, block_tokens, num_groups),
                dtype=torch.float16,
                device=device,
            ),
            curve_q4=torch.zeros(
                (num_blocks, num_segments, batch_size, block_tokens, packed_dim),
                dtype=torch.uint8,
                device=device,
            ),
            curve_scale=torch.ones(
                (num_blocks, num_segments, batch_size, block_tokens, num_groups),
                dtype=torch.float16,
                device=device,
            ),
            curve_min=torch.zeros(
                (num_blocks, num_segments, batch_size, block_tokens, num_groups),
                dtype=torch.float16,
                device=device,
            ),
        )

    def reorder_batch(self, beam_idx_cpu: torch.LongTensor) -> None:
        if self.anchor_q4.numel() > 0:
            idx = beam_idx_cpu.to(device=self.anchor_q4.device, dtype=torch.long)
            self.anchor_q4 = self.anchor_q4.index_select(2, idx).contiguous()
            self.anchor_scale = self.anchor_scale.index_select(2, idx).contiguous()
            self.anchor_min = self.anchor_min.index_select(2, idx).contiguous()
        if self.curve_q4.numel() > 0:
            idx = beam_idx_cpu.to(device=self.curve_q4.device, dtype=torch.long)
            self.curve_q4 = self.curve_q4.index_select(2, idx).contiguous()
            self.curve_scale = self.curve_scale.index_select(2, idx).contiguous()
            self.curve_min = self.curve_min.index_select(2, idx).contiguous()


def _validate_quant_shape(tensor: torch.Tensor, quant_group_size: int) -> Tuple[int, int, int]:
    if tensor.dim() != 3:
        raise ValueError(f"[QBCLERP] INT4 tensor must be [B, T, D], got {tuple(tensor.shape)}.")
    hidden_dim = int(tensor.size(-1))
    quant_group_size = int(quant_group_size)
    if quant_group_size <= 0:
        raise ValueError(f"[QBCLERP] quant_group_size must be positive, got {quant_group_size}.")
    if hidden_dim % 2 != 0:
        raise ValueError(f"[QBCLERP] hidden_dim must be even for INT4 packing, got {hidden_dim}.")
    if hidden_dim % quant_group_size != 0:
        raise ValueError(
            "[QBCLERP] hidden_dim must be divisible by quant_group_size for group-wise INT4: "
            f"hidden_dim={hidden_dim}, quant_group_size={quant_group_size}."
        )
    return int(tensor.size(0)), int(tensor.size(1)), hidden_dim


def quantize_qbclerp_int4(tensor: torch.Tensor, quant_group_size: int, eps: float = 1e-6):
    batch_size, token_len, hidden_dim = _validate_quant_shape(tensor, quant_group_size)
    quant_group_size = int(quant_group_size)
    num_groups = hidden_dim // quant_group_size
    values = tensor.contiguous().to(torch.float32).reshape(batch_size, token_len, num_groups, quant_group_size)
    x_min = values.amin(dim=-1)
    x_max = values.amax(dim=-1)
    span = x_max - x_min
    scale = torch.where(span > 0.0, span / 15.0, torch.ones_like(span) * float(eps))
    q = torch.round((values - x_min.unsqueeze(-1)) / scale.unsqueeze(-1)).clamp(0, 15).to(torch.uint8)
    q = q.reshape(batch_size, token_len, hidden_dim)
    packed = ((q[..., 0::2] & 0x0F) << 4) | (q[..., 1::2] & 0x0F)
    return packed.contiguous(), scale.to(torch.float16).contiguous(), x_min.to(torch.float16).contiguous()


def dequantize_qbclerp_int4(
    q4: torch.Tensor,
    scale: torch.Tensor,
    quant_min: torch.Tensor,
    *,
    hidden_dim: int,
    quant_group_size: int,
    output_dtype=torch.float16,
) -> torch.Tensor:
    hidden_dim = int(hidden_dim)
    quant_group_size = int(quant_group_size)
    if q4.size(-1) != hidden_dim // 2:
        raise ValueError(
            f"[QBCLERP] packed q4 width mismatch: got {int(q4.size(-1))}, expected {hidden_dim // 2}."
        )
    leading = tuple(int(v) for v in q4.shape[:-1])
    quantized = torch.empty((*leading, hidden_dim), dtype=torch.float16, device=q4.device)
    quantized[..., 0::2] = (q4 >> 4).to(torch.float16)
    quantized[..., 1::2] = (q4 & 0x0F).to(torch.float16)
    num_groups = hidden_dim // quant_group_size
    q_grouped = quantized.reshape(*leading, num_groups, quant_group_size)
    decoded = q_grouped * scale.to(torch.float16).unsqueeze(-1) + quant_min.to(torch.float16).unsqueeze(-1)
    return decoded.reshape(*leading, hidden_dim).to(dtype=output_dtype).contiguous()


def qbclerp_segment_specs(segments: List[QBCLERPSegment]) -> str:
    return ";".join(
        f"{int(segment.left_layer)}-{int(segment.right_layer)}:single" for segment in segments
    )


def _build_segments_and_decode_info(num_layers: int, anchor_layer_ids: List[int], raw_segments: List[Tuple[int, int]]):
    layer_to_anchor_slot = {int(layer): int(slot) for slot, layer in enumerate(anchor_layer_ids)}
    segments: List[QBCLERPSegment] = []
    segment_by_pair: Dict[Tuple[int, int], int] = {}
    for segment_id, (left, right) in enumerate(raw_segments):
        segment = QBCLERPSegment(
            segment_id=int(segment_id),
            left_layer=int(left),
            right_layer=int(right),
            left_anchor_slot=int(layer_to_anchor_slot[int(left)]),
            right_anchor_slot=int(layer_to_anchor_slot[int(right)]),
            n=int(right) - int(left),
        )
        segments.append(segment)
        segment_by_pair[(int(left), int(right))] = int(segment_id)

    layer_to_decode_info: Dict[int, QBCLERPDecodeInfo] = {}
    for layer in range(int(num_layers)):
        if layer in layer_to_anchor_slot:
            layer_to_decode_info[layer] = QBCLERPDecodeInfo(
                layer=int(layer),
                is_anchor=True,
                anchor_slot=int(layer_to_anchor_slot[layer]),
                segment_id=None,
                left_anchor_slot=None,
                right_anchor_slot=None,
                k=None,
                n=None,
                alpha=None,
                gamma=None,
            )
            continue
        found = None
        for segment in segments:
            if int(segment.left_layer) < layer < int(segment.right_layer):
                found = segment
                break
        if found is None:
            raise ValueError(f"[QBCLERP] layer {layer} is not covered by the anchor schedule.")
        k = int(layer) - int(found.left_layer)
        n = int(found.n)
        layer_to_decode_info[layer] = QBCLERPDecodeInfo(
            layer=int(layer),
            is_anchor=False,
            anchor_slot=None,
            segment_id=int(found.segment_id),
            left_anchor_slot=int(found.left_anchor_slot),
            right_anchor_slot=int(found.right_anchor_slot),
            k=int(k),
            n=int(n),
            alpha=float(k) / float(n),
            gamma=float(curvature_gamma(k, n)),
        )
    return segments, layer_to_anchor_slot, layer_to_decode_info


def _build_segment_role_map(num_layers: int, segments: List[QBCLERPSegment]):
    role_map: Dict[int, List[Tuple[int, str]]] = {layer: [] for layer in range(int(num_layers))}
    for segment in segments:
        left = int(segment.left_layer)
        right = int(segment.right_layer)
        role_map[left].append((int(segment.segment_id), "left"))
        role_map[left + 1].append((int(segment.segment_id), "left_adj"))
        role_map[right - 1].append((int(segment.segment_id), "right_prev"))
        role_map[right].append((int(segment.segment_id), "right"))
    return role_map


@dataclass
class QBCLERPCache:
    num_layers: int
    hidden_dim: int
    block_tokens: int
    stride: int
    prefix_layers: int
    quant_group_size: int
    batch_size: int
    seq_len: int
    anchor_layer_ids: List[int]
    segments: List[QBCLERPSegment]
    layer_to_anchor_slot: Dict[int, int]
    layer_to_decode_info: Dict[int, QBCLERPDecodeInfo]
    segment_role_map: Dict[int, List[Tuple[int, str]]]
    arena: QBCLERPQuantizedArena
    pending_events: Dict[Tuple[int, str, int], torch.cuda.Event] = field(default_factory=dict)
    _wait_confirmed: Dict[Tuple[str, int, int], int] = field(default_factory=dict)
    _decode_value_cache: "OrderedDict[Tuple[str, int, object], torch.Tensor]" = field(default_factory=OrderedDict)
    _decode_cache_epoch: int = -1
    # A segment always needs exactly 3 concurrently-live decode results to
    # combine (left anchor, right anchor, curve); measured across multiple
    # stride/prefix_layers configs, hit rate is flat from cap=3 upward and only
    # jumps further by caching across the whole 64-step block epoch (cap >=
    # ~num_anchors+num_segments), which costs GBs at large batch/long context
    # and is not worth it -- see measure_decode_cache.py results.
    _DECODE_CACHE_MAX_ENTRIES: ClassVar[int] = 3
    decode_cache_hit_count: int = 0
    decode_cache_miss_count: int = 0
    decode_cache_live_bytes: int = 0
    decode_cache_peak_bytes: int = 0
    anchor_submitted: set = field(default_factory=set)
    curve_submitted: set = field(default_factory=set)
    segment_scratch: Dict[Tuple[int, int], Dict[str, torch.Tensor]] = field(default_factory=dict)
    compression_stream: Optional[torch.cuda.Stream] = None
    full_blocks: int = 0
    tail_tokens: int = 0
    scratch_live_bytes: int = 0
    scratch_peak_bytes: int = 0
    anchor_quant_event_pairs: List[Tuple[torch.cuda.Event, torch.cuda.Event]] = field(default_factory=list)
    curvature_quant_event_pairs: List[Tuple[torch.cuda.Event, torch.cuda.Event]] = field(default_factory=list)
    compress_event_pairs: List[Tuple[torch.cuda.Event, torch.cuda.Event]] = field(default_factory=list)
    decode_event_pairs: List[Tuple[torch.cuda.Event, torch.cuda.Event]] = field(default_factory=list)
    decode_time_ms: float = 0.0
    # True when anchor_layer_ids/segments came from an explicit override (e.g. a
    # curvature-derived, non-uniform-stride schedule) rather than from
    # build_qbclerp_schedule(num_layers, prefix_layers, stride). validate() skips
    # the stride-schedule recomputation-and-comparison in that case, since stride
    # is not meaningful for a custom schedule.
    schedule_is_custom: bool = False

    @property
    def num_blocks(self) -> int:
        return int(self.arena.anchor_q4.size(0))

    @property
    def device(self) -> torch.device:
        return self.arena.anchor_q4.device

    @property
    def num_anchor_slots(self) -> int:
        return len(self.anchor_layer_ids)

    @property
    def num_segments(self) -> int:
        return len(self.segments)

    def validate(self) -> None:
        if int(self.num_layers) < 1:
            raise ValueError("[QBCLERP] num_layers must be >= 1.")
        if not self.schedule_is_custom and int(self.stride) < 1:
            raise ValueError("[QBCLERP] stride must be >= 1.")
        if int(self.block_tokens) <= 0:
            raise ValueError("[QBCLERP] block_tokens must be positive.")
        if int(self.quant_group_size) <= 0:
            raise ValueError("[QBCLERP] quant_group_size must be positive.")
        if int(self.hidden_dim) % 2 != 0 or int(self.hidden_dim) % int(self.quant_group_size) != 0:
            raise ValueError(
                "[QBCLERP] hidden_dim must be even and divisible by quant_group_size: "
                f"hidden_dim={self.hidden_dim}, quant_group_size={self.quant_group_size}."
            )
        if self.schedule_is_custom:
            qbclerp_validate_custom_anchor_layer_ids(list(self.anchor_layer_ids), int(self.num_layers))
            expected_segments = _segments_from_anchor_layer_ids(list(self.anchor_layer_ids))
        else:
            expected_anchors, expected_segments = build_qbclerp_schedule(
                int(self.num_layers), int(self.prefix_layers), int(self.stride)
            )
            if list(self.anchor_layer_ids) != list(expected_anchors):
                raise ValueError(
                    f"[QBCLERP] anchor schedule mismatch: {self.anchor_layer_ids} != {expected_anchors}."
                )
        if [(s.left_layer, s.right_layer) for s in self.segments] != list(expected_segments):
            raise ValueError("[QBCLERP] segment schedule mismatch.")

    def _stream_enabled(self) -> bool:
        return self.device.type == "cuda" and torch.cuda.is_available()

    def _ensure_compression_stream(self):
        if not self._stream_enabled():
            return None
        if self.compression_stream is None:
            self.compression_stream = torch.cuda.Stream(device=self.device)
        return self.compression_stream

    def _slot_submitted(self, kind: str, block_idx: int, slot: int) -> bool:
        target = self.anchor_submitted if kind == "anchor" else self.curve_submitted
        return (int(block_idx), int(slot)) in target

    def _mark_slot_submitted(self, kind: str, block_idx: int, slot: int, event=None) -> None:
        target = self.anchor_submitted if kind == "anchor" else self.curve_submitted
        target.add((int(block_idx), int(slot)))
        if event is not None:
            self.pending_events[(int(block_idx), str(kind), int(slot))] = event

    def _record_scratch_add(self, tensor: torch.Tensor) -> None:
        self.scratch_live_bytes += _tensor_nbytes(tensor)
        self.scratch_peak_bytes = max(int(self.scratch_peak_bytes), int(self.scratch_live_bytes))

    def _record_scratch_release(self, scratch: Dict[str, torch.Tensor]) -> None:
        released = sum(_tensor_nbytes(t) for t in scratch.values())
        self.scratch_live_bytes = max(0, int(self.scratch_live_bytes) - int(released))

    def wait_slot(self, block_idx: int, kind: str, slot: int) -> None:
        event = self.pending_events.get((int(block_idx), str(kind), int(slot)))
        if event is None:
            return
        if self._stream_enabled():
            torch.cuda.current_stream(device=self.device).wait_event(event)

    def wait_slot_range(self, kind: str, slot: int, encoded_blocks: int) -> None:
        """Wait on pending events for blocks [0, encoded_blocks) of (kind, slot).
        Once a stream has waited on a block's event, all later work submitted to
        that same stream is already ordered after it, so re-waiting on every
        decode step is redundant -- only the newly-encoded tail (since the last
        call on this stream) needs a fresh wait_event() call.
        """
        if not self._stream_enabled():
            return
        encoded_blocks = int(encoded_blocks)
        stream = torch.cuda.current_stream(device=self.device)
        key = (str(kind), int(slot), int(stream.cuda_stream))
        start = self._wait_confirmed.get(key, 0)
        if start >= encoded_blocks:
            return
        for block_idx in range(start, encoded_blocks):
            event = self.pending_events.get((block_idx, str(kind), int(slot)))
            if event is not None:
                stream.wait_event(event)
        self._wait_confirmed[key] = encoded_blocks

    def wait_all_pending(self) -> None:
        if not self._stream_enabled():
            return
        current = torch.cuda.current_stream(device=self.device)
        for event in self.pending_events.values():
            current.wait_event(event)

    def decode_cache_get(self, kind: str, slot: int, encoded_blocks: int, output_dtype) -> Optional[torch.Tensor]:
        """Look up a previously-dequantized anchor/curve tensor for (kind, slot).
        Interpolated layers sharing the same anchor/curve within a short run of
        decoder layers would otherwise each re-run the full INT4 dequantize from
        scratch; this lets the first caller's result be reused by the rest.
        Scoped to the current encoded_blocks value (the cache is wiped whenever
        the compressed prefix grows, i.e. a new block is finalized) and bounded
        to a small LRU so it only covers the anchors/segments actually in flight
        around the current layer, not the whole schedule's history.
        """
        encoded_blocks = int(encoded_blocks)
        if encoded_blocks != self._decode_cache_epoch:
            self._decode_value_cache.clear()
            self.decode_cache_live_bytes = 0
            self._decode_cache_epoch = encoded_blocks
            self.decode_cache_miss_count += 1
            return None
        key = (str(kind), int(slot), output_dtype)
        value = self._decode_value_cache.get(key)
        if value is not None:
            self._decode_value_cache.move_to_end(key)
            self.decode_cache_hit_count += 1
        else:
            self.decode_cache_miss_count += 1
        return value

    def decode_cache_put(self, kind: str, slot: int, output_dtype, value: torch.Tensor) -> None:
        key = (str(kind), int(slot), output_dtype)
        self._decode_value_cache[key] = value
        self._decode_value_cache.move_to_end(key)
        self.decode_cache_live_bytes += _tensor_nbytes(value)
        self.decode_cache_peak_bytes = max(int(self.decode_cache_peak_bytes), int(self.decode_cache_live_bytes))
        while len(self._decode_value_cache) > self._DECODE_CACHE_MAX_ENTRIES:
            _, evicted = self._decode_value_cache.popitem(last=False)
            self.decode_cache_live_bytes -= _tensor_nbytes(evicted)

    def invalidate_decode_cache(self) -> None:
        """Must be called whenever the arena's underlying data/batch layout can
        change without encoded_blocks changing (e.g. beam-search reorder), since
        cached entries are otherwise indistinguishable from still-valid ones.
        """
        self._decode_value_cache.clear()
        self.decode_cache_live_bytes = 0
        self._decode_cache_epoch = -1

    def submit_anchor(self, block_idx: int, anchor_slot: int, hidden_block: torch.Tensor) -> Dict[str, float]:
        block_idx = int(block_idx)
        anchor_slot = int(anchor_slot)
        if self._slot_submitted("anchor", block_idx, anchor_slot):
            return {"qbclerp_anchor_blocks_encoded": 0.0}
        if tuple(hidden_block.shape) != (int(self.batch_size), int(self.block_tokens), int(self.hidden_dim)):
            raise ValueError(
                f"[QBCLERP] anchor block shape mismatch: got {tuple(hidden_block.shape)}, "
                f"expected {(int(self.batch_size), int(self.block_tokens), int(self.hidden_dim))}."
            )
        source = hidden_block.detach().to(torch.float16).contiguous().clone()
        stream = self._ensure_compression_stream()
        done_event = None
        if stream is None:
            q4, scale, qmin = quantize_qbclerp_int4(source, int(self.quant_group_size))
            self.arena.anchor_q4[block_idx, anchor_slot].copy_(q4, non_blocking=False)
            self.arena.anchor_scale[block_idx, anchor_slot].copy_(scale, non_blocking=False)
            self.arena.anchor_min[block_idx, anchor_slot].copy_(qmin, non_blocking=False)
        else:
            main_event = torch.cuda.Event()
            main_event.record(torch.cuda.current_stream(device=self.device))
            source.record_stream(stream)
            with torch.cuda.stream(stream):
                stream.wait_event(main_event)
                timing = _cuda_timing_pair(True, self.device)
                if timing is not None:
                    timing[0].record(stream)
                q4, scale, qmin = quantize_qbclerp_int4(source, int(self.quant_group_size))
                self.arena.anchor_q4[block_idx, anchor_slot].copy_(q4, non_blocking=True)
                self.arena.anchor_scale[block_idx, anchor_slot].copy_(scale, non_blocking=True)
                self.arena.anchor_min[block_idx, anchor_slot].copy_(qmin, non_blocking=True)
                if timing is not None:
                    timing[1].record(stream)
                    self.anchor_quant_event_pairs.append(timing)
                    self.compress_event_pairs.append(timing)
                done_event = torch.cuda.Event()
                done_event.record(stream)
        self._mark_slot_submitted("anchor", block_idx, anchor_slot, done_event)
        return {"qbclerp_anchor_blocks_encoded": float(int(self.batch_size))}

    def submit_segment(self, block_idx: int, segment: QBCLERPSegment, scratch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        block_idx = int(block_idx)
        segment_id = int(segment.segment_id)
        if self._slot_submitted("curve", block_idx, segment_id):
            return {"qbclerp_curvature_blocks_encoded": 0.0}
        missing = [role for role in _QBCLERP_SCRATCH_ROLES if role not in scratch]
        if missing:
            raise RuntimeError(f"[QBCLERP] segment {segment_id} missing scratch roles {missing}.")
        h_left = scratch["left"].detach().to(torch.float16).contiguous()
        h_left_adj = scratch["left_adj"].detach().to(torch.float16).contiguous()
        h_right_prev = scratch["right_prev"].detach().to(torch.float16).contiguous()
        h_right = scratch["right"].detach().to(torch.float16).contiguous()
        stream = self._ensure_compression_stream()
        done_event = None
        if stream is None:
            curvature = (h_right - h_right_prev) - (h_left_adj - h_left)
            q4, scale, qmin = quantize_qbclerp_int4(curvature, int(self.quant_group_size))
            self.arena.curve_q4[block_idx, segment_id].copy_(q4, non_blocking=False)
            self.arena.curve_scale[block_idx, segment_id].copy_(scale, non_blocking=False)
            self.arena.curve_min[block_idx, segment_id].copy_(qmin, non_blocking=False)
        else:
            main_event = torch.cuda.Event()
            main_event.record(torch.cuda.current_stream(device=self.device))
            for tensor in (h_left, h_left_adj, h_right_prev, h_right):
                tensor.record_stream(stream)
            with torch.cuda.stream(stream):
                stream.wait_event(main_event)
                timing = _cuda_timing_pair(True, self.device)
                if timing is not None:
                    timing[0].record(stream)
                curvature = (h_right - h_right_prev) - (h_left_adj - h_left)
                q4, scale, qmin = quantize_qbclerp_int4(curvature, int(self.quant_group_size))
                self.arena.curve_q4[block_idx, segment_id].copy_(q4, non_blocking=True)
                self.arena.curve_scale[block_idx, segment_id].copy_(scale, non_blocking=True)
                self.arena.curve_min[block_idx, segment_id].copy_(qmin, non_blocking=True)
                if timing is not None:
                    timing[1].record(stream)
                    self.curvature_quant_event_pairs.append(timing)
                    self.compress_event_pairs.append(timing)
                done_event = torch.cuda.Event()
                done_event.record(stream)
        self._mark_slot_submitted("curve", block_idx, segment_id, done_event)
        self._record_scratch_release(scratch)
        return {"qbclerp_curvature_blocks_encoded": float(int(self.batch_size))}

    def append_layer_block(self, layer_idx: int, block_idx: int, hidden_block: torch.Tensor) -> Dict[str, float]:
        self.validate()
        layer_idx = int(layer_idx)
        block_idx = int(block_idx)
        if block_idx < 0 or block_idx >= self.num_blocks:
            raise ValueError(f"[QBCLERP] block_idx={block_idx} exceeds cache capacity={self.num_blocks}.")
        if tuple(hidden_block.shape) != (int(self.batch_size), int(self.block_tokens), int(self.hidden_dim)):
            raise ValueError(
                f"[QBCLERP] hidden block shape mismatch: got {tuple(hidden_block.shape)}, "
                f"expected {(int(self.batch_size), int(self.block_tokens), int(self.hidden_dim))}."
            )
        metrics: Dict[str, float] = {}
        if layer_idx in self.layer_to_anchor_slot:
            m = self.submit_anchor(block_idx, int(self.layer_to_anchor_slot[layer_idx]), hidden_block)
            for key, value in m.items():
                metrics[key] = metrics.get(key, 0.0) + float(value)
        for segment_id, role in self.segment_role_map.get(layer_idx, []):
            key = (int(block_idx), int(segment_id))
            scratch = self.segment_scratch.setdefault(key, {})
            if role not in scratch:
                scratch[role] = hidden_block.detach().clone()
                self._record_scratch_add(scratch[role])
            if all(role_name in scratch for role_name in _QBCLERP_SCRATCH_ROLES):
                segment = self.segments[int(segment_id)]
                if not self._slot_submitted("anchor", block_idx, int(segment.left_anchor_slot)):
                    self.submit_anchor(block_idx, int(segment.left_anchor_slot), scratch["left"])
                if not self._slot_submitted("anchor", block_idx, int(segment.right_anchor_slot)):
                    self.submit_anchor(block_idx, int(segment.right_anchor_slot), scratch["right"])
                m = self.submit_segment(block_idx, segment, scratch)
                for key_name, value in m.items():
                    metrics[key_name] = metrics.get(key_name, 0.0) + float(value)
                self.segment_scratch.pop(key, None)
        return metrics

    def finalize_encoded_len(self, full_len: int) -> Dict[str, float]:
        full_len = int(full_len)
        if full_len % int(self.block_tokens) != 0:
            raise ValueError(
                f"[QBCLERP] finalized length must be full blocks, got full_len={full_len}, block_tokens={self.block_tokens}."
            )
        full_blocks = full_len // int(self.block_tokens)
        for block_idx in range(full_blocks):
            for slot in range(self.num_anchor_slots):
                if not self._slot_submitted("anchor", block_idx, slot):
                    raise RuntimeError(f"[QBCLERP] missing anchor slot block={block_idx}, slot={slot}.")
            for segment in self.segments:
                if not self._slot_submitted("curve", block_idx, int(segment.segment_id)):
                    raise RuntimeError(f"[QBCLERP] missing curvature slot block={block_idx}, segment={segment.segment_id}.")
        self.seq_len = int(full_len)
        self.full_blocks = int(full_blocks)
        stored_tensor_blocks = full_blocks * int(self.batch_size) * (self.num_anchor_slots + self.num_segments)
        return {
            "qbclerp_full_blocks": float(full_blocks),
            "qbclerp_blocks_encoded": float(full_blocks),
            "qbclerp_stored_tensor_blocks": float(stored_tensor_blocks),
            "qbclerp_anchor_count": float(self.num_anchor_slots),
            "qbclerp_segment_count": float(self.num_segments),
            "qbclerp_curvature_count": float(self.num_segments),
        }

    def storage_breakdown(self, *, tail_bytes: int = 0) -> Dict[str, int]:
        used_blocks = int(self.seq_len) // int(self.block_tokens) if int(self.block_tokens) > 0 else 0
        anchor_bytes = 0
        curve_bytes = 0
        if used_blocks > 0:
            anchor_bytes = (
                _tensor_nbytes(self.arena.anchor_q4[:used_blocks])
                + _tensor_nbytes(self.arena.anchor_scale[:used_blocks])
                + _tensor_nbytes(self.arena.anchor_min[:used_blocks])
            )
            curve_bytes = (
                _tensor_nbytes(self.arena.curve_q4[:used_blocks])
                + _tensor_nbytes(self.arena.curve_scale[:used_blocks])
                + _tensor_nbytes(self.arena.curve_min[:used_blocks])
            )
        tail_bytes = int(tail_bytes)
        return {
            "anchor": int(anchor_bytes),
            "curvature": int(curve_bytes),
            "tail": int(tail_bytes),
            "total": int(anchor_bytes + curve_bytes + tail_bytes),
            "allocated": int(
                _tensor_nbytes(self.arena.anchor_q4)
                + _tensor_nbytes(self.arena.anchor_scale)
                + _tensor_nbytes(self.arena.anchor_min)
                + _tensor_nbytes(self.arena.curve_q4)
                + _tensor_nbytes(self.arena.curve_scale)
                + _tensor_nbytes(self.arena.curve_min)
            ),
        }

    def performance_summary(self) -> Dict[str, float]:
        anchor_ms = _event_pairs_ms(self.anchor_quant_event_pairs)
        curve_ms = _event_pairs_ms(self.curvature_quant_event_pairs)
        compress_ms = anchor_ms + curve_ms
        self.decode_time_ms += _event_pairs_ms(self.decode_event_pairs)
        return {
            "qbclerp_encode_time_ms": float(compress_ms),
            "qbclerp_compress_time_ms": float(compress_ms),
            "qbclerp_anchor_quant_time_ms": float(anchor_ms),
            "qbclerp_curvature_quant_time_ms": float(curve_ms),
            "qbclerp_decode_time_ms": float(self.decode_time_ms),
            "qbclerp_scratch_peak_bytes": float(self.scratch_peak_bytes),
            "qbclerp_cache_live_bytes": float(self.storage_breakdown().get("anchor", 0) + self.storage_breakdown().get("curvature", 0)),
            "qbclerp_cache_allocated_bytes": float(self.storage_breakdown().get("allocated", 0)),
        }

    def profile_summary(self, *, tail_bytes: int = 0, input_hidden_bytes: int = 0) -> Dict[str, object]:
        storage = self.storage_breakdown(tail_bytes=tail_bytes)
        total_storage = int(storage["total"])
        return {
            "qbclerp_stride": float(self.stride),
            "qbclerp_prefix_layers": float(self.prefix_layers),
            "qbclerp_block_tokens": float(self.block_tokens),
            "qbclerp_quant_group_size": float(self.quant_group_size),
            "qbclerp_anchor_layer_ids": qbclerp_layer_ids_csv(self.anchor_layer_ids),
            "qbclerp_anchor_layer_ids_1idx": qbclerp_layer_ids_csv(self.anchor_layer_ids, one_indexed=True),
            "qbclerp_anchor_count": float(self.num_anchor_slots),
            "qbclerp_segment_count": float(self.num_segments),
            "qbclerp_curvature_count": float(self.num_segments),
            "qbclerp_segment_specs": qbclerp_segment_specs(self.segments),
            "qbclerp_full_blocks": float(self.full_blocks),
            "qbclerp_blocks_encoded": float(self.full_blocks),
            "qbclerp_stored_tensor_blocks": float(
                self.full_blocks * int(self.batch_size) * (self.num_anchor_slots + self.num_segments)
            ),
            "qbclerp_tail_tokens": float(self.tail_tokens),
            "qbclerp_anchor_storage_bytes": float(storage["anchor"]),
            "qbclerp_curvature_storage_bytes": float(storage["curvature"]),
            "qbclerp_tail_storage_bytes": float(storage["tail"]),
            "qbclerp_total_storage_bytes": float(total_storage),
            "qbclerp_input_hidden_bytes": float(input_hidden_bytes),
            "qbclerp_compression_ratio": float(input_hidden_bytes) / float(total_storage) if total_storage > 0 else 0.0,
            **self.performance_summary(),
        }


def initialize_qbclerp_cache(
    *,
    batch_size: int,
    num_layers: int,
    seq_len: int,
    hidden_dim: int,
    stride: int = 3,
    prefix_layers: int = 4,
    quant_group_size: int = 32,
    block_tokens: int = 64,
    max_seq_len: int = 0,
    device=None,
    anchor_layer_ids: Optional[List[int]] = None,
) -> QBCLERPCache:
    """Build a QBCLERPCache. Normally the anchor/segment schedule is derived from
    (prefix_layers, stride) via build_qbclerp_schedule. Passing an explicit
    `anchor_layer_ids` (e.g. a curvature-derived, non-uniform-stride schedule)
    bypasses that derivation entirely; `stride` is then not meaningful and
    `prefix_layers` is inferred from the leading run of unit-spaced anchors for
    logging purposes only.
    """
    num_layers = int(num_layers)
    stride = int(stride)
    block_tokens = int(block_tokens)
    quant_group_size = int(quant_group_size)
    if block_tokens <= 0:
        raise ValueError(f"[QBCLERP] block_tokens must be positive, got {block_tokens}.")
    if hidden_dim % 2 != 0 or hidden_dim % quant_group_size != 0:
        raise ValueError(
            "[QBCLERP] hidden_dim must be even and divisible by quant_group_size: "
            f"hidden_dim={hidden_dim}, quant_group_size={quant_group_size}."
        )
    schedule_is_custom = anchor_layer_ids is not None
    if schedule_is_custom:
        anchor_layer_ids = qbclerp_validate_custom_anchor_layer_ids(anchor_layer_ids, num_layers)
        raw_segments = _segments_from_anchor_layer_ids(anchor_layer_ids)
        stride = 0  # not meaningful for a custom schedule; kept as an int sentinel for logging/profile fields
        prefix_layers = 1
        while prefix_layers < len(anchor_layer_ids) and anchor_layer_ids[prefix_layers] == prefix_layers:
            prefix_layers += 1
    else:
        prefix_layers = max(0, min(int(prefix_layers), num_layers))
        anchor_layer_ids, raw_segments = build_qbclerp_schedule(num_layers, prefix_layers, stride)
    segments, layer_to_anchor_slot, layer_to_decode_info = _build_segments_and_decode_info(
        num_layers, anchor_layer_ids, raw_segments
    )
    segment_role_map = _build_segment_role_map(num_layers, segments)
    capacity = max(int(seq_len), int(max_seq_len), int(block_tokens))
    num_blocks = max(1, math.ceil(max(capacity, 0) / int(block_tokens)))
    arena = QBCLERPQuantizedArena.allocate(
        num_blocks=num_blocks,
        num_anchor_slots=len(anchor_layer_ids),
        num_segments=len(segments),
        batch_size=int(batch_size),
        block_tokens=block_tokens,
        hidden_dim=int(hidden_dim),
        quant_group_size=quant_group_size,
        device=device,
    )
    cache = QBCLERPCache(
        num_layers=num_layers,
        hidden_dim=int(hidden_dim),
        block_tokens=block_tokens,
        stride=stride,
        prefix_layers=prefix_layers,
        quant_group_size=quant_group_size,
        batch_size=int(batch_size),
        seq_len=int(seq_len),
        anchor_layer_ids=list(anchor_layer_ids),
        segments=segments,
        layer_to_anchor_slot=layer_to_anchor_slot,
        layer_to_decode_info=layer_to_decode_info,
        segment_role_map=segment_role_map,
        arena=arena,
        schedule_is_custom=schedule_is_custom,
    )
    cache.validate()
    return cache


def qbclerp_append_layer_block(cache: QBCLERPCache, layer_idx: int, block_idx: int, hidden_block: torch.Tensor):
    return cache.append_layer_block(layer_idx, block_idx, hidden_block)


def qbclerp_finalize_encoded_len(cache: QBCLERPCache, full_len: int):
    return cache.finalize_encoded_len(full_len)


def _decode_anchor_slot(cache: QBCLERPCache, anchor_slot: int, *, output_dtype=torch.float16):
    encoded_blocks = int(cache.seq_len) // int(cache.block_tokens) if int(cache.block_tokens) > 0 else 0
    if encoded_blocks == 0:
        return torch.empty((int(cache.batch_size), 0, int(cache.hidden_dim)), dtype=output_dtype, device=cache.device)
    cache.wait_slot_range("anchor", int(anchor_slot), encoded_blocks)
    cached = cache.decode_cache_get("anchor", int(anchor_slot), encoded_blocks, output_dtype)
    if cached is not None:
        return cached
    q4 = cache.arena.anchor_q4[:encoded_blocks, int(anchor_slot)]
    scale = cache.arena.anchor_scale[:encoded_blocks, int(anchor_slot)]
    qmin = cache.arena.anchor_min[:encoded_blocks, int(anchor_slot)]
    decoded = dequantize_qbclerp_int4(
        q4,
        scale,
        qmin,
        hidden_dim=int(cache.hidden_dim),
        quant_group_size=int(cache.quant_group_size),
        output_dtype=output_dtype,
    )
    result = decoded.permute(1, 0, 2, 3).reshape(
        int(cache.batch_size), encoded_blocks * int(cache.block_tokens), int(cache.hidden_dim)
    )
    cache.decode_cache_put("anchor", int(anchor_slot), output_dtype, result)
    return result


def _decode_curve_slot(cache: QBCLERPCache, segment_id: int, *, output_dtype=torch.float16):
    encoded_blocks = int(cache.seq_len) // int(cache.block_tokens) if int(cache.block_tokens) > 0 else 0
    if encoded_blocks == 0:
        return torch.empty((int(cache.batch_size), 0, int(cache.hidden_dim)), dtype=output_dtype, device=cache.device)
    cache.wait_slot_range("curve", int(segment_id), encoded_blocks)
    cached = cache.decode_cache_get("curve", int(segment_id), encoded_blocks, output_dtype)
    if cached is not None:
        return cached
    q4 = cache.arena.curve_q4[:encoded_blocks, int(segment_id)]
    scale = cache.arena.curve_scale[:encoded_blocks, int(segment_id)]
    qmin = cache.arena.curve_min[:encoded_blocks, int(segment_id)]
    decoded = dequantize_qbclerp_int4(
        q4,
        scale,
        qmin,
        hidden_dim=int(cache.hidden_dim),
        quant_group_size=int(cache.quant_group_size),
        output_dtype=output_dtype,
    )
    result = decoded.permute(1, 0, 2, 3).reshape(
        int(cache.batch_size), encoded_blocks * int(cache.block_tokens), int(cache.hidden_dim)
    )
    cache.decode_cache_put("curve", int(segment_id), output_dtype, result)
    return result


def qbclerp_decode_layer(cache: QBCLERPCache, layer_idx: int, *, output_dtype=torch.float16) -> torch.Tensor:
    layer_idx = int(layer_idx)
    info = cache.layer_to_decode_info.get(layer_idx)
    if info is None:
        raise RuntimeError(f"[QBCLERP] layer {layer_idx} is not covered by decode metadata.")
    timing = _cuda_timing_pair(_env_flag_enabled("HS_QBCLERP_TIMING", "0"), cache.device)
    if timing is not None:
        timing[0].record(torch.cuda.current_stream(device=cache.device))
    if bool(info.is_anchor):
        out = _decode_anchor_slot(cache, int(info.anchor_slot), output_dtype=output_dtype)
    else:
        h_left = _decode_anchor_slot(cache, int(info.left_anchor_slot), output_dtype=torch.float32)
        h_right = _decode_anchor_slot(cache, int(info.right_anchor_slot), output_dtype=torch.float32)
        curve = _decode_curve_slot(cache, int(info.segment_id), output_dtype=torch.float32)
        out = torch.lerp(h_left, h_right, float(info.alpha)).add(curve, alpha=float(info.gamma)).to(
            dtype=output_dtype
        )
    if timing is not None:
        timing[1].record(torch.cuda.current_stream(device=cache.device))
        cache.decode_event_pairs.append(timing)
    return out


def qbclerp_decode_all_layers(cache: QBCLERPCache, *, output_dtype=torch.float16) -> torch.Tensor:
    return torch.stack(
        [qbclerp_decode_layer(cache, layer_id, output_dtype=output_dtype) for layer_id in range(int(cache.num_layers))],
        dim=1,
    )


def qbclerp_compare_block(
    cache: QBCLERPCache,
    hidden_block: torch.Tensor,
    *,
    block_idx: int,
    token_start: int = 0,
    token_end: int = None,
) -> Dict[str, float]:
    cache.validate()
    if hidden_block.dim() != 4:
        raise ValueError(f"[QBCLERPCompare] hidden_block must be [B, L, T, D], got {tuple(hidden_block.shape)}.")
    if tuple(hidden_block.shape[:2]) != (int(cache.batch_size), int(cache.num_layers)):
        raise ValueError("[QBCLERPCompare] hidden block batch/layer shape does not match the cache.")
    if int(hidden_block.size(3)) != int(cache.hidden_dim):
        raise ValueError("[QBCLERPCompare] hidden block width does not match the cache.")
    block_idx = int(block_idx)
    token_start = int(token_start)
    token_end = int(hidden_block.size(2) if token_end is None else token_end)
    if token_start < 0 or token_end <= token_start or token_end > int(hidden_block.size(2)):
        raise ValueError(f"[QBCLERPCompare] invalid token range [{token_start}, {token_end}).")
    global_start = block_idx * int(cache.block_tokens) + token_start
    global_end = block_idx * int(cache.block_tokens) + token_end
    if global_end > int(cache.seq_len):
        raise ValueError(
            f"[QBCLERPCompare] requested token range [{global_start}, {global_end}) exceeds cache length {cache.seq_len}."
        )

    def _stats(actual: torch.Tensor, reference: torch.Tensor):
        actual_f = actual.to(torch.float32)
        reference_f = reference.to(device=actual_f.device, dtype=torch.float32)
        diff = actual_f - reference_f
        return (
            float(torch.sum(diff * diff).item()),
            float(torch.sum(reference_f * reference_f).item()),
            int(actual.numel()) // int(cache.hidden_dim),
        )

    def _adjacent_cosine_stats(
        fp16_left: torch.Tensor,
        fp16_right: torch.Tensor,
        recon_left: torch.Tensor,
        recon_right: torch.Tensor,
    ) -> Dict[str, float]:
        target_device = recon_left.device
        fp16_left_f = fp16_left.to(device=target_device, dtype=torch.float32)
        fp16_right_f = fp16_right.to(device=target_device, dtype=torch.float32)
        recon_left_f = recon_left.to(torch.float32)
        recon_right_f = recon_right.to(device=target_device, dtype=torch.float32)
        compare_count = int(fp16_left.numel()) // int(cache.hidden_dim)
        return {
            "compare_count": float(compare_count),
            "fp16_dot": float(torch.sum(fp16_left_f * fp16_right_f).item()),
            "fp16_left_sq": float(torch.sum(fp16_left_f * fp16_left_f).item()),
            "fp16_right_sq": float(torch.sum(fp16_right_f * fp16_right_f).item()),
            "recon_dot": float(torch.sum(recon_left_f * recon_right_f).item()),
            "recon_left_sq": float(torch.sum(recon_left_f * recon_left_f).item()),
            "recon_right_sq": float(torch.sum(recon_right_f * recon_right_f).item()),
        }

    anchor_error_sq = 0.0
    anchor_ref_sq = 0.0
    total_error_sq = 0.0
    total_ref_sq = 0.0
    anchor_count = 0
    total_count = 0
    per_layer: Dict[int, Dict[str, float]] = {}
    decoded_layers: Dict[int, torch.Tensor] = {}

    for layer_id in cache.anchor_layer_ids:
        decoded = qbclerp_decode_layer(cache, int(layer_id), output_dtype=torch.float32)[:, global_start:global_end]
        reference = hidden_block[:, int(layer_id), token_start:token_end]
        err, ref, count = _stats(decoded, reference)
        anchor_error_sq += err
        anchor_ref_sq += ref
        anchor_count += int(count)

    for layer_id in range(int(cache.num_layers)):
        decoded = qbclerp_decode_layer(cache, int(layer_id), output_dtype=torch.float32)[:, global_start:global_end]
        decoded_layers[int(layer_id)] = decoded
        reference = hidden_block[:, int(layer_id), token_start:token_end]
        err, ref, count = _stats(decoded, reference)
        total_error_sq += err
        total_ref_sq += ref
        total_count += int(count)
        per_layer[int(layer_id)] = {
            "error_sq": float(err),
            "reference_sq": float(ref),
            "compare_count": float(count),
        }

    adjacent_layer_metrics: Dict[Tuple[int, int], Dict[str, float]] = {}
    for left_layer in range(int(cache.num_layers) - 1):
        right_layer = left_layer + 1
        adjacent_layer_metrics[(left_layer, right_layer)] = _adjacent_cosine_stats(
            hidden_block[:, left_layer, token_start:token_end],
            hidden_block[:, right_layer, token_start:token_end],
            decoded_layers[left_layer],
            decoded_layers[right_layer],
        )

    metrics = {
        "qbclerp_anchor_quant_compare_count": float(anchor_count),
        "qbclerp_anchor_quant_error_sq": float(anchor_error_sq),
        "qbclerp_anchor_quant_reference_sq": float(anchor_ref_sq),
        "qbclerp_total_compare_count": float(total_count),
        "qbclerp_total_error_sq": float(total_error_sq),
        "qbclerp_total_reference_sq": float(total_ref_sq),
    }
    for layer_id, values in per_layer.items():
        prefix = f"qbclerp_layer_{layer_id}"
        metrics[f"{prefix}_compare_count"] = float(values["compare_count"])
        metrics[f"{prefix}_error_sq"] = float(values["error_sq"])
        metrics[f"{prefix}_reference_sq"] = float(values["reference_sq"])
    for (left_layer, right_layer), values in adjacent_layer_metrics.items():
        prefix = f"qbclerp_adjacent_layer_{left_layer}_{right_layer}"
        for name, value in values.items():
            metrics[f"{prefix}_{name}"] = float(value)
    return metrics
