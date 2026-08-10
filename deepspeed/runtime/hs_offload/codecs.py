"""Hidden-state codecs used by the AshCache paper experiments.

Only the FP16 baseline, QBI/QBI-adaptive baselines, and QBCLERP are kept.
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch

from .qbi import (
    QBI_ADAPTIVE_CODEC_NAME,
    QBI_CODEC_NAME,
    QBI_PREFIX_LAYERS,
    qbi_anchor_layer_ids,
    qbi_layer_ids_csv,
    qbi_segment_pairs,
    qbi_segment_specs,
)
from .qbclerp import QBCLERP_CODEC_NAME, build_qbclerp_schedule, qbclerp_layer_ids_csv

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

class FP16Codec(Codec):
    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        payload_1d = chunk_to_compress.contiguous().view(torch.uint8).reshape(-1)
        return EncodedChunk(payload=payload_1d, actual_bytes=payload_1d.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        return compressed.contiguous().view(torch.float16).reshape(self.chunk_tokens, self.hidden_dim)

CODEC_REGISTRY = {
    "fp16": FP16Codec,
    QBI_CODEC_NAME: QBIInt4Codec,
    QBI_ADAPTIVE_CODEC_NAME: QBIAdaptiveInt4Codec,
    QBCLERP_CODEC_NAME: QBCLERPCodec,
}
