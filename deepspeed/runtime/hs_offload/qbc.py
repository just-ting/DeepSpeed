"""QBC static hidden-state cache: Boundary LERP + update curvature."""

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import torch
from deepspeed.inference.quantization.utils import DeQuantizer, Quantizer


QBC_FP16_CODEC_NAME = "qbc_fp16"
QBC_INT4_CODEC_NAME = "qbc_int4"
QBC_SCHEMES = {"single", "two_segment", "middle_two_segment"}
QBC_INT4_BACKEND_DEEPSPEED_GROUP_ASYM = "deepspeed_group_asym"
QBC_INT4_BACKEND_CHANNEL_ASYM = "channel_asym_int4"
QBC_INT4_BACKENDS = {
    QBC_INT4_BACKEND_DEEPSPEED_GROUP_ASYM,
    QBC_INT4_BACKEND_CHANNEL_ASYM,
}
_QBC_INT4_BACKEND_ALIASES = {
    "deepspeed": QBC_INT4_BACKEND_DEEPSPEED_GROUP_ASYM,
    "deepspeed_asym": QBC_INT4_BACKEND_DEEPSPEED_GROUP_ASYM,
    "deepspeed_group": QBC_INT4_BACKEND_DEEPSPEED_GROUP_ASYM,
    "deepspeed_group_asym": QBC_INT4_BACKEND_DEEPSPEED_GROUP_ASYM,
    "ds": QBC_INT4_BACKEND_DEEPSPEED_GROUP_ASYM,
    "ds_asym": QBC_INT4_BACKEND_DEEPSPEED_GROUP_ASYM,
    "ds_group": QBC_INT4_BACKEND_DEEPSPEED_GROUP_ASYM,
    "ds_group_asym": QBC_INT4_BACKEND_DEEPSPEED_GROUP_ASYM,
    "group": QBC_INT4_BACKEND_DEEPSPEED_GROUP_ASYM,
    "group_asym": QBC_INT4_BACKEND_DEEPSPEED_GROUP_ASYM,
    "grouped_asym": QBC_INT4_BACKEND_DEEPSPEED_GROUP_ASYM,
    "channel": QBC_INT4_BACKEND_CHANNEL_ASYM,
    "channel_asym": QBC_INT4_BACKEND_CHANNEL_ASYM,
    "channel_asym_int4": QBC_INT4_BACKEND_CHANNEL_ASYM,
    "channelasymint4codec": QBC_INT4_BACKEND_CHANNEL_ASYM,
}


def normalize_qbc_int4_backend(value: str) -> str:
    key = str(value or QBC_INT4_BACKEND_DEEPSPEED_GROUP_ASYM).strip().lower()
    key = key.replace("-", "_").replace(" ", "_")
    canonical = _QBC_INT4_BACKEND_ALIASES.get(key, key)
    if canonical not in QBC_INT4_BACKENDS:
        raise ValueError(
            f"[QBC] unsupported qbc_int4 backend={value!r}; expected one of "
            f"{sorted(QBC_INT4_BACKENDS)}."
        )
    return canonical


def _tensor_storage_bytes(tensor: torch.Tensor, *, used_blocks: Optional[int] = None) -> int:
    if used_blocks is None:
        return int(tensor.numel() * tensor.element_size())
    blocks = max(0, min(int(used_blocks), int(tensor.size(1)))) if tensor.dim() >= 2 else 0
    if blocks == 0:
        return 0
    shape = list(tensor.shape)
    shape[1] = blocks
    return int(math.prod(shape) * tensor.element_size())


@dataclass
class QBCQuantTensor4:
    q: torch.Tensor
    scale: torch.Tensor
    quant_min: torch.Tensor

    def storage_bytes(self, *, used_blocks: Optional[int] = None) -> int:
        return sum(
            _tensor_storage_bytes(t, used_blocks=used_blocks)
            for t in (self.q, self.scale, self.quant_min)
        )


@dataclass
class QBCChannelAsymQuantTensor4:
    q: torch.Tensor
    scale: torch.Tensor
    quant_min: torch.Tensor

    def storage_bytes(self, *, used_blocks: Optional[int] = None) -> int:
        return sum(
            _tensor_storage_bytes(t, used_blocks=used_blocks)
            for t in (self.q, self.scale, self.quant_min)
        )


@dataclass
class QBCStoredTensor:
    fp16: Optional[torch.Tensor]
    q4: Optional[Any]

    def storage_bytes(self, *, used_blocks: Optional[int] = None) -> int:
        if self.fp16 is not None:
            return _tensor_storage_bytes(self.fp16, used_blocks=used_blocks)
        if self.q4 is not None and hasattr(self.q4, "storage_bytes"):
            return int(self.q4.storage_bytes(used_blocks=used_blocks))
        return 0


@dataclass(frozen=True)
class QBCSegment:
    start: int
    end: int
    kind: str
    split: Optional[int] = None
    virtual_middle: bool = False


@dataclass
class QBCCache:
    num_layers: int
    group_size: int
    scheme: str
    split: int
    prefix_layers: int
    storage_bits: int
    quant_group_size: int
    int4_backend: str
    hidden_dim: int
    block_tokens: int
    seq_len: int
    batch_size: int
    anchor_layer_ids: tuple[int, ...]
    exact_prefix_layer_ids: tuple[int, ...]
    segments: tuple[QBCSegment, ...]
    anchors: dict[int, QBCStoredTensor]
    curvatures: dict[int, QBCStoredTensor]
    debug_metrics: Dict[str, float] = field(default_factory=dict)

    @property
    def device(self) -> torch.device:
        for stored in tuple(self.anchors.values()) + tuple(self.curvatures.values()):
            if stored.fp16 is not None:
                return stored.fp16.device
            if stored.q4 is not None:
                return stored.q4.q.device
        return torch.device("cpu")

    @property
    def num_blocks(self) -> int:
        for stored in tuple(self.anchors.values()) + tuple(self.curvatures.values()):
            if stored.fp16 is not None:
                return int(stored.fp16.size(1))
            if stored.q4 is not None:
                return int(stored.q4.q.size(1))
        return max(1, math.ceil(max(int(self.seq_len), 0) / int(self.block_tokens)))

    def storage_bytes(self) -> int:
        used_blocks = int(self.seq_len) // int(self.block_tokens) if int(self.block_tokens) > 0 else 0
        total = 0
        for stored in self.anchors.values():
            total += stored.storage_bytes(used_blocks=used_blocks)
        for stored in self.curvatures.values():
            total += stored.storage_bytes(used_blocks=used_blocks)
        return int(total)

    def validate(self) -> None:
        if int(self.num_layers) <= 0:
            raise ValueError("[QBC] num_layers must be positive.")
        if int(self.group_size) < 2:
            raise ValueError(f"[QBC] group_size must be >= 2, got {self.group_size}.")
        if str(self.scheme) not in QBC_SCHEMES:
            raise ValueError(f"[QBC] unsupported scheme={self.scheme!r}; expected one of {sorted(QBC_SCHEMES)}.")
        if str(self.scheme) in {"two_segment", "middle_two_segment"} and int(self.group_size) < 4:
            raise ValueError(f"[QBC] {self.scheme} requires group_size >= 4, got {self.group_size}.")
        if int(self.storage_bits) not in (4, 16):
            raise ValueError(f"[QBC] storage_bits must be 4 or 16, got {self.storage_bits}.")
        self.int4_backend = normalize_qbc_int4_backend(getattr(self, "int4_backend", None))
        if int(self.block_tokens) <= 0:
            raise ValueError(f"[QBC] block_tokens must be positive, got {self.block_tokens}.")
        if int(self.batch_size) <= 0:
            raise ValueError(f"[QBC] batch_size must be positive, got {self.batch_size}.")
        if int(self.hidden_dim) <= 0:
            raise ValueError(f"[QBC] hidden_dim must be positive, got {self.hidden_dim}.")
        if int(self.storage_bits) == 4:
            if int(self.quant_group_size) <= 0:
                raise ValueError(f"[QBC] qbc_int4 requires quant_group_size > 0, got {self.quant_group_size}.")
            if int(self.hidden_dim) % 2 != 0:
                raise ValueError(f"[QBC] qbc_int4 requires even hidden_dim, got {self.hidden_dim}.")
            if (
                self.int4_backend == QBC_INT4_BACKEND_DEEPSPEED_GROUP_ASYM
                and int(self.hidden_dim) % int(self.quant_group_size) != 0
            ):
                raise ValueError(
                    "[QBC] qbc_int4 requires hidden_dim to be divisible by quant_group_size for "
                    "deepspeed_group_asym storage: "
                    f"hidden_dim={self.hidden_dim}, quant_group_size={self.quant_group_size}, "
                    f"int4_backend={self.int4_backend}."
                )
        if int(self.seq_len) < 0 or int(self.seq_len) > int(self.num_blocks) * int(self.block_tokens):
            raise ValueError(
                f"[QBC] seq_len={self.seq_len} exceeds cache capacity "
                f"{int(self.num_blocks) * int(self.block_tokens)}."
            )
        if int(self.seq_len) % int(self.block_tokens) != 0:
            raise ValueError(
                f"[QBC] seq_len must count complete token blocks only, got seq_len={self.seq_len}, "
                f"block_tokens={self.block_tokens}."
            )
        expected_anchor_ids, expected_segments, resolved_split = build_qbc_schedule(
            int(self.num_layers),
            int(self.group_size),
            str(self.scheme),
            int(self.split),
            prefix_layers=int(self.prefix_layers),
        )
        if tuple(self.anchor_layer_ids) != tuple(expected_anchor_ids):
            raise ValueError(f"[QBC] anchor order {self.anchor_layer_ids} != expected {expected_anchor_ids}.")
        if tuple(self.segments) != tuple(expected_segments):
            raise ValueError("[QBC] segment schedule does not match cache configuration.")
        if int(self.split) != int(resolved_split):
            raise ValueError(f"[QBC] cache split={self.split} != resolved split={resolved_split}.")
        expected_prefix = qbc_exact_prefix_layer_ids(int(self.num_layers), int(self.prefix_layers))
        if tuple(self.exact_prefix_layer_ids) != tuple(expected_prefix):
            raise ValueError(
                f"[QBC] exact prefix ids {self.exact_prefix_layer_ids} != expected {expected_prefix}."
            )
        if set(self.anchors.keys()) != set(self.anchor_layer_ids):
            raise ValueError("[QBC] anchor tensor keys do not match anchor_layer_ids.")
        if set(self.curvatures.keys()) != set(range(len(self.segments))):
            raise ValueError("[QBC] curvature tensor keys must be dense segment indices.")

        fp16_shape = (int(self.batch_size), int(self.num_blocks), int(self.block_tokens), int(self.hidden_dim))
        q_shape = (int(self.batch_size), int(self.num_blocks), int(self.block_tokens), _qbc_q_width(self.hidden_dim))
        group_meta_shape = (
            int(self.batch_size),
            int(self.num_blocks),
            int(self.block_tokens),
            int(self.hidden_dim) // int(self.quant_group_size),
            1,
        )
        channel_meta_shape = (
            int(self.batch_size),
            int(self.num_blocks),
            1,
            int(self.hidden_dim),
        )
        for name, tensors in (("anchor", self.anchors), ("curvature", self.curvatures)):
            for idx, stored in tensors.items():
                if int(self.storage_bits) == 16:
                    if stored.fp16 is None or stored.q4 is not None:
                        raise ValueError(f"[QBC] {name} {idx} must be fp16-only for qbc_fp16.")
                    if stored.fp16.dtype != torch.float16 or tuple(stored.fp16.shape) != fp16_shape:
                        raise ValueError(f"[QBC] {name} {idx} fp16 tensor has invalid dtype or shape.")
                    if not stored.fp16.is_contiguous():
                        raise ValueError(f"[QBC] {name} {idx} fp16 tensor must be contiguous.")
                else:
                    if stored.q4 is None or stored.fp16 is not None:
                        raise ValueError(f"[QBC] {name} {idx} must be q4-only for qbc_int4.")
                    meta_shape = (
                        channel_meta_shape
                        if self.int4_backend == QBC_INT4_BACKEND_CHANNEL_ASYM
                        else group_meta_shape
                    )
                    if stored.q4.q.dtype != torch.uint8 or tuple(stored.q4.q.shape) != q_shape:
                        raise ValueError(f"[QBC] {name} {idx} packed q tensor has invalid dtype or shape.")
                    if stored.q4.scale.dtype != torch.float16 or tuple(stored.q4.scale.shape) != meta_shape:
                        raise ValueError(f"[QBC] {name} {idx} scale tensor has invalid dtype or shape.")
                    if stored.q4.quant_min.dtype != torch.float16 or tuple(stored.q4.quant_min.shape) != meta_shape:
                        raise ValueError(f"[QBC] {name} {idx} quant_min tensor has invalid dtype or shape.")
                    if (
                        not stored.q4.q.is_contiguous()
                        or not stored.q4.scale.is_contiguous()
                        or not stored.q4.quant_min.is_contiguous()
                    ):
                        raise ValueError(f"[QBC] {name} {idx} q4 tensors must be contiguous.")


def qbc_exact_prefix_layer_ids(num_layers: int, prefix_layers: int) -> tuple[int, ...]:
    num_layers = int(num_layers)
    prefix_layers = max(0, min(int(prefix_layers), num_layers))
    return tuple(range(prefix_layers))


def shared_boundary_anchor_ids(num_layers: int, group_size: int, start_layer: int = 0) -> tuple[int, ...]:
    num_layers = int(num_layers)
    group_size = int(group_size)
    start_layer = max(0, min(int(start_layer), num_layers))
    if num_layers <= 0:
        raise ValueError(f"[QBC] num_layers must be positive, got {num_layers}.")
    if group_size < 2:
        raise ValueError(f"[QBC] group_size must be >= 2, got {group_size}.")
    if start_layer >= num_layers:
        return tuple()
    stride = group_size - 1
    ids = list(range(start_layer, num_layers, stride))
    if ids[-1] != num_layers - 1:
        ids.append(num_layers - 1)
    return tuple(ids)


def _default_qbc_split(group_size: int) -> int:
    return max(1, int(group_size) // 2)


def build_qbc_schedule(num_layers, group_size, scheme, split, prefix_layers=0):
    num_layers = int(num_layers)
    group_size = int(group_size)
    scheme = str(scheme).strip().lower()
    split = int(split)
    prefix_layers = max(0, min(int(prefix_layers), num_layers))
    if group_size < 2:
        raise ValueError(f"[QBC] group_size must be >= 2, got {group_size}.")
    if scheme not in QBC_SCHEMES:
        raise ValueError(f"[QBC] unsupported scheme={scheme!r}; expected one of {sorted(QBC_SCHEMES)}.")
    if scheme in {"two_segment", "middle_two_segment"} and group_size < 4:
        raise ValueError(f"[QBC] {scheme} requires group_size >= 4, got {group_size}.")
    if split < 0:
        raise ValueError(f"[QBC] split must be non-negative, got {split}.")
    resolved_split = _default_qbc_split(group_size) if split == 0 else split

    exact_prefix = qbc_exact_prefix_layer_ids(num_layers, prefix_layers)
    boundary_ids = shared_boundary_anchor_ids(num_layers, group_size, start_layer=prefix_layers)
    anchor_ids = set(exact_prefix) | set(boundary_ids)
    segments = []
    for a, b in zip(boundary_ids, boundary_ids[1:]):
        a = int(a)
        b = int(b)
        if b <= a:
            continue
        if scheme == "single":
            segments.append(QBCSegment(start=a, end=b, kind="single"))
            continue

        m = min(a + int(resolved_split), b)
        if scheme == "middle_two_segment":
            # Keep the published short-tail schedules useful: when the requested
            # split lands on the right boundary but an interior layer exists, use
            # the first interior layer as the real middle anchor.
            if m >= b and b - a > 1:
                m = a + 1
            if m <= a or m >= b:
                segments.append(QBCSegment(start=a, end=b, kind="single", split=int(resolved_split)))
                continue
            anchor_ids.add(int(m))
            segments.append(QBCSegment(start=a, end=m, kind="middle_left", split=int(m - a)))
            segments.append(QBCSegment(start=m, end=b, kind="middle_right", split=int(m - a)))
            continue

        if m <= a or m >= b:
            segments.append(QBCSegment(start=a, end=b, kind="single", split=int(resolved_split)))
            continue
        offset = int(m - a)
        segments.append(QBCSegment(start=a, end=b, kind="two_left", split=offset, virtual_middle=True))
        segments.append(QBCSegment(start=a, end=b, kind="two_right", split=offset, virtual_middle=True))

    return tuple(sorted(anchor_ids)), tuple(segments), int(resolved_split)


def qbc_layer_ids_csv(layer_ids, *, one_indexed: bool = False) -> str:
    offset = 1 if one_indexed else 0
    return ",".join(str(int(layer_id) + offset) for layer_id in layer_ids)


def qbc_segment_specs(segments) -> str:
    specs = []
    for segment in segments:
        kind = str(segment.kind)
        if kind == "two_left":
            specs.append(f"{int(segment.start)}-{_segment_middle(segment)}:left")
        elif kind == "two_right":
            specs.append(f"{_segment_middle(segment)}-{int(segment.end)}:right")
        elif kind == "middle_left":
            specs.append(f"{int(segment.start)}-{int(segment.end)}:left")
        elif kind == "middle_right":
            specs.append(f"{int(segment.start)}-{int(segment.end)}:right")
        else:
            specs.append(f"{int(segment.start)}-{int(segment.end)}:{kind}")
    return ";".join(specs)


def curvature_gamma(k, n):
    k = int(k)
    n = int(n)
    if n <= 1:
        return 0.0
    return float(k * (k - 1)) / float(2 * (n - 1)) - float(k) / 2.0


def compute_single_curvature(hidden_states, a, b):
    if hidden_states.dim() != 4:
        raise ValueError(f"[QBC] hidden_states must be [B, L, T, D], got {tuple(hidden_states.shape)}.")
    a = int(a)
    b = int(b)
    if a < 0 or b < 0 or a >= int(hidden_states.size(1)) or b >= int(hidden_states.size(1)):
        raise ValueError(f"[QBC] curvature interval [{a}, {b}] is outside layer range.")
    if b < a:
        raise ValueError(f"[QBC] curvature interval must satisfy start <= end, got [{a}, {b}].")
    if b - a <= 1:
        return torch.zeros_like(hidden_states[:, a])
    return (hidden_states[:, b] - hidden_states[:, b - 1]) - (hidden_states[:, a + 1] - hidden_states[:, a])


def _qbc_int4_config(quant_group_size: int) -> Dict[str, object]:
    return {
        "num_bits": 4,
        "group_size": int(quant_group_size),
        "group_dim": 1,
        "symmetric": False,
    }


def _qbc_q_width(hidden_dim: int) -> int:
    hidden_dim = int(hidden_dim)
    if hidden_dim % 2 != 0:
        raise ValueError(f"[QBC] INT4 hidden_dim must be even, got {hidden_dim}.")
    return hidden_dim // 2


def quantize_qbc_int4(tensor: torch.Tensor, quant_group_size: int) -> QBCQuantTensor4:
    hidden_dim = int(tensor.size(-1))
    quant_group_size = int(quant_group_size)
    if quant_group_size <= 0:
        raise ValueError(f"[QBC] quant_group_size must be positive, got {quant_group_size}.")
    if hidden_dim % quant_group_size != 0 or hidden_dim % 2 != 0:
        raise ValueError(
            "[QBC] qbc_int4 input width must be even and divisible by quant_group_size: "
            f"hidden_dim={hidden_dim}, quant_group_size={quant_group_size}."
        )
    leading_shape = tuple(int(v) for v in tensor.shape[:-1])
    num_groups = hidden_dim // quant_group_size
    q_width = _qbc_q_width(hidden_dim)
    if tensor.numel() == 0:
        return QBCQuantTensor4(
            q=torch.empty((*leading_shape, q_width), dtype=torch.uint8, device=tensor.device),
            scale=torch.empty((*leading_shape, num_groups, 1), dtype=torch.float16, device=tensor.device),
            quant_min=torch.empty((*leading_shape, num_groups, 1), dtype=torch.float16, device=tensor.device),
        )

    flattened = tensor.contiguous().reshape(-1, hidden_dim).to(torch.float16)
    quantized, scale, quant_min = Quantizer(_qbc_int4_config(quant_group_size)).quantize(flattened)
    if int(quantized.size(-1)) != q_width:
        raise ValueError(
            f"[QBC] packed INT4 width mismatch: got {int(quantized.size(-1))}, expected {q_width}. "
            "This must be real packed 4-bit asymmetric quantization."
        )
    return QBCQuantTensor4(
        q=quantized.reshape(*leading_shape, q_width).contiguous(),
        scale=scale.reshape(*leading_shape, num_groups, 1).to(torch.float16).contiguous(),
        quant_min=quant_min.reshape(*leading_shape, num_groups, 1).to(torch.float16).contiguous(),
    )


def dequant_qbc_int4(
    quant: QBCQuantTensor4,
    *,
    hidden_dim: int,
    quant_group_size: int,
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    hidden_dim = int(hidden_dim)
    quant_group_size = int(quant_group_size)
    leading_shape = tuple(int(v) for v in quant.q.shape[:-1])
    num_groups = hidden_dim // quant_group_size
    q_width = _qbc_q_width(hidden_dim)
    if int(quant.q.size(-1)) != q_width:
        raise ValueError(f"[QBC] q width mismatch: got {int(quant.q.size(-1))}, expected {q_width}.")
    if quant.q.numel() == 0:
        return torch.empty((*leading_shape, hidden_dim), dtype=dtype, device=quant.q.device)

    decoded = DeQuantizer(_qbc_int4_config(quant_group_size), dtype=torch.float16).dequantize(
        quant.q.contiguous().reshape(-1, q_width),
        quant.scale.contiguous().reshape(-1, num_groups, 1),
        quant.quant_min.contiguous().reshape(-1, num_groups, 1),
    )
    return decoded.reshape(*leading_shape, hidden_dim).to(dtype=dtype).contiguous()


def quantize_qbc_channel_asym_int4(tensor: torch.Tensor) -> QBCChannelAsymQuantTensor4:
    if tensor.dim() < 2:
        raise ValueError(f"[QBC] channel_asym_int4 expects at least [T, D], got {tuple(tensor.shape)}.")
    hidden_dim = int(tensor.size(-1))
    token_len = int(tensor.size(-2))
    q_width = _qbc_q_width(hidden_dim)
    leading_shape = tuple(int(v) for v in tensor.shape[:-2])
    if tensor.numel() == 0:
        return QBCChannelAsymQuantTensor4(
            q=torch.empty((*leading_shape, token_len, q_width), dtype=torch.uint8, device=tensor.device),
            scale=torch.empty((*leading_shape, 1, hidden_dim), dtype=torch.float16, device=tensor.device),
            quant_min=torch.empty((*leading_shape, 1, hidden_dim), dtype=torch.float16, device=tensor.device),
        )

    values = tensor.contiguous().to(torch.float32)
    quant_min = values.amin(dim=-2, keepdim=True).to(torch.float16)
    max_value = values.amax(dim=-2, keepdim=True).to(torch.float16)
    scale = ((max_value - quant_min) / 15.0).clamp(min=1e-5).to(torch.float16)
    quantized = torch.round(
        (values - quant_min.to(torch.float32)) / scale.to(torch.float32)
    ).clamp(0, 15).to(torch.uint8)
    packed = ((quantized[..., 0::2] & 0x0F) << 4) | (quantized[..., 1::2] & 0x0F)
    return QBCChannelAsymQuantTensor4(
        q=packed.contiguous(),
        scale=scale.contiguous(),
        quant_min=quant_min.contiguous(),
    )


def dequant_qbc_channel_asym_int4(
    quant: QBCChannelAsymQuantTensor4,
    *,
    hidden_dim: int,
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    hidden_dim = int(hidden_dim)
    q_width = _qbc_q_width(hidden_dim)
    if quant.q.dim() < 2:
        raise ValueError(f"[QBC] channel_asym_int4 q tensor must have at least [T, D/2], got {tuple(quant.q.shape)}.")
    if int(quant.q.size(-1)) != q_width:
        raise ValueError(f"[QBC] channel_asym_int4 q width mismatch: got {int(quant.q.size(-1))}, expected {q_width}.")
    leading_shape = tuple(int(v) for v in quant.q.shape[:-2])
    token_len = int(quant.q.size(-2))
    if quant.q.numel() == 0:
        return torch.empty((*leading_shape, token_len, hidden_dim), dtype=dtype, device=quant.q.device)

    quantized = torch.empty(
        (*leading_shape, token_len, hidden_dim),
        dtype=torch.float16,
        device=quant.q.device,
    )
    quantized[..., 0::2] = (quant.q >> 4).to(torch.float16)
    quantized[..., 1::2] = (quant.q & 0x0F).to(torch.float16)
    decoded = quantized * quant.scale.to(torch.float16) + quant.quant_min.to(torch.float16)
    return decoded.to(dtype=dtype).contiguous()


def _allocate_qbc_stored_tensor(
    *,
    storage_bits: int,
    batch_size: int,
    num_blocks: int,
    block_tokens: int,
    hidden_dim: int,
    quant_group_size: int,
    int4_backend: str,
    device,
) -> QBCStoredTensor:
    shape = (int(batch_size), int(num_blocks), int(block_tokens), int(hidden_dim))
    if int(storage_bits) == 16:
        return QBCStoredTensor(
            fp16=torch.zeros(shape, dtype=torch.float16, device=device),
            q4=None,
        )
    int4_backend = normalize_qbc_int4_backend(int4_backend)
    q_shape = (int(batch_size), int(num_blocks), int(block_tokens), _qbc_q_width(hidden_dim))
    if int4_backend == QBC_INT4_BACKEND_CHANNEL_ASYM:
        meta_shape = (int(batch_size), int(num_blocks), 1, int(hidden_dim))
        return QBCStoredTensor(
            fp16=None,
            q4=QBCChannelAsymQuantTensor4(
                q=torch.zeros(q_shape, dtype=torch.uint8, device=device),
                scale=torch.ones(meta_shape, dtype=torch.float16, device=device),
                quant_min=torch.zeros(meta_shape, dtype=torch.float16, device=device),
            ),
        )

    meta_shape = (
        int(batch_size),
        int(num_blocks),
        int(block_tokens),
        int(hidden_dim) // int(quant_group_size),
        1,
    )
    return QBCStoredTensor(
        fp16=None,
        q4=QBCQuantTensor4(
            q=torch.zeros(q_shape, dtype=torch.uint8, device=device),
            scale=torch.ones(meta_shape, dtype=torch.float16, device=device),
            quant_min=torch.zeros(meta_shape, dtype=torch.float16, device=device),
        ),
    )


def initialize_qbc_cache(
    *,
    batch_size: int,
    num_layers: int,
    seq_len: int,
    hidden_dim: int,
    group_size: int = 8,
    scheme: str = "single",
    split: int = 0,
    prefix_layers: int = 0,
    storage_bits: int = 16,
    block_tokens: int = 64,
    quant_group_size: int = 64,
    int4_backend: str = QBC_INT4_BACKEND_DEEPSPEED_GROUP_ASYM,
    max_seq_len: int = 0,
    device=None,
) -> QBCCache:
    int4_backend = normalize_qbc_int4_backend(int4_backend)
    prefix_layers = max(0, min(int(prefix_layers), int(num_layers)))
    anchor_ids, segments, resolved_split = build_qbc_schedule(
        num_layers, group_size, scheme, split, prefix_layers=prefix_layers
    )
    capacity = max(int(seq_len), int(max_seq_len))
    num_blocks = max(1, math.ceil(max(capacity, 0) / int(block_tokens)))
    anchors = {
        int(layer): _allocate_qbc_stored_tensor(
            storage_bits=int(storage_bits),
            batch_size=int(batch_size),
            num_blocks=num_blocks,
            block_tokens=int(block_tokens),
            hidden_dim=int(hidden_dim),
            quant_group_size=int(quant_group_size),
            int4_backend=int4_backend,
            device=device,
        )
        for layer in anchor_ids
    }
    curvatures = {
        int(idx): _allocate_qbc_stored_tensor(
            storage_bits=int(storage_bits),
            batch_size=int(batch_size),
            num_blocks=num_blocks,
            block_tokens=int(block_tokens),
            hidden_dim=int(hidden_dim),
            quant_group_size=int(quant_group_size),
            int4_backend=int4_backend,
            device=device,
        )
        for idx, _ in enumerate(segments)
    }
    cache = QBCCache(
        num_layers=int(num_layers),
        group_size=int(group_size),
        scheme=str(scheme).strip().lower(),
        split=int(resolved_split),
        prefix_layers=int(prefix_layers),
        storage_bits=int(storage_bits),
        quant_group_size=int(quant_group_size),
        int4_backend=int4_backend,
        hidden_dim=int(hidden_dim),
        block_tokens=int(block_tokens),
        seq_len=int(seq_len),
        batch_size=int(batch_size),
        anchor_layer_ids=tuple(int(x) for x in anchor_ids),
        exact_prefix_layer_ids=qbc_exact_prefix_layer_ids(int(num_layers), int(prefix_layers)),
        segments=tuple(segments),
        anchors=anchors,
        curvatures=curvatures,
    )
    cache.validate()
    return cache


def _store_tensor_block(cache: QBCCache, stored: QBCStoredTensor, tensor: torch.Tensor, *, block_idx: int) -> None:
    if tuple(tensor.shape) != (int(cache.batch_size), int(cache.block_tokens), int(cache.hidden_dim)):
        raise ValueError(
            f"[QBC] stored tensor block shape mismatch: got {tuple(tensor.shape)}, "
            f"expected {(int(cache.batch_size), int(cache.block_tokens), int(cache.hidden_dim))}."
        )
    block_idx = int(block_idx)
    if stored.fp16 is not None:
        stored.fp16[:, block_idx].copy_(tensor.to(torch.float16).contiguous(), non_blocking=True)
        return
    tensor_fp16 = tensor.to(torch.float16).contiguous()
    if normalize_qbc_int4_backend(cache.int4_backend) == QBC_INT4_BACKEND_CHANNEL_ASYM:
        quant = quantize_qbc_channel_asym_int4(tensor_fp16)
    else:
        quant = quantize_qbc_int4(tensor_fp16, int(cache.quant_group_size))
    stored.q4.q[:, block_idx].copy_(quant.q, non_blocking=True)
    stored.q4.scale[:, block_idx].copy_(quant.scale, non_blocking=True)
    stored.q4.quant_min[:, block_idx].copy_(quant.quant_min, non_blocking=True)


def _segment_middle(segment: QBCSegment) -> int:
    if segment.split is None:
        raise ValueError(f"[QBC] segment {segment} is missing split.")
    return int(segment.start) + int(segment.split)


def _segment_curvature(hidden_block: torch.Tensor, segment: QBCSegment) -> torch.Tensor:
    kind = str(segment.kind)
    if kind in {"single", "middle_left", "middle_right"}:
        return compute_single_curvature(hidden_block, int(segment.start), int(segment.end))
    if kind == "two_left":
        return compute_single_curvature(hidden_block, int(segment.start), _segment_middle(segment))
    if kind == "two_right":
        return compute_single_curvature(hidden_block, _segment_middle(segment), int(segment.end))
    raise ValueError(f"[QBC] unsupported segment kind={segment.kind!r}.")


def update_qbc_block(
    cache: QBCCache,
    hidden_block: torch.Tensor,
    *,
    block_idx: int,
    valid_tokens: int,
) -> Dict[str, float]:
    cache.validate()
    if hidden_block.dim() != 4:
        raise ValueError(f"[QBC] hidden_block must be [B, L, T, D], got {tuple(hidden_block.shape)}.")
    if tuple(hidden_block.shape[:2]) != (int(cache.batch_size), int(cache.num_layers)):
        raise ValueError("[QBC] hidden block batch/layer shape does not match the cache.")
    if int(hidden_block.size(3)) != int(cache.hidden_dim):
        raise ValueError("[QBC] hidden block width does not match the cache.")
    block_idx = int(block_idx)
    valid_tokens = int(valid_tokens)
    if block_idx < 0 or block_idx >= int(cache.num_blocks):
        raise ValueError(f"[QBC] block_idx={block_idx} is outside cache capacity.")
    if valid_tokens != int(cache.block_tokens) or int(hidden_block.size(2)) < valid_tokens:
        raise ValueError(
            "[QBC] only complete token blocks may be encoded; "
            f"valid_tokens={valid_tokens}, block_tokens={cache.block_tokens}."
        )
    hidden_block = hidden_block[:, :, :valid_tokens].contiguous().to(torch.float16)

    for layer_id, stored in cache.anchors.items():
        _store_tensor_block(cache, stored, hidden_block[:, int(layer_id)], block_idx=block_idx)
    for segment_idx, segment in enumerate(cache.segments):
        curvature = _segment_curvature(hidden_block, segment)
        _store_tensor_block(cache, cache.curvatures[int(segment_idx)], curvature, block_idx=block_idx)

    cache.seq_len = max(int(cache.seq_len), (block_idx + 1) * int(cache.block_tokens))
    metrics = {
        "qbc_blocks_encoded": float(int(cache.batch_size)),
        "qbc_anchor_count": float(len(cache.anchors)),
        "qbc_curvature_count": float(len(cache.curvatures)),
    }
    cache.debug_metrics.update(metrics)
    return metrics


def encode_hidden_into_qbc_cache(
    cache: QBCCache,
    hidden_states: torch.Tensor,
    *,
    seq_len: int = None,
) -> Dict[str, float]:
    if hidden_states.dim() != 4:
        raise ValueError(f"[QBC] hidden_states must be [B, L, T, D], got {tuple(hidden_states.shape)}.")
    effective_len = int(hidden_states.size(2) if seq_len is None else seq_len)
    if effective_len < 0 or effective_len > int(hidden_states.size(2)):
        raise ValueError(f"[QBC] invalid seq_len={effective_len} for hidden length {int(hidden_states.size(2))}.")
    full_len = (effective_len // int(cache.block_tokens)) * int(cache.block_tokens)
    totals: Dict[str, float] = {
        "qbc_anchor_count": float(len(cache.anchors)),
        "qbc_curvature_count": float(len(cache.curvatures)),
    }
    for block_idx in range(full_len // int(cache.block_tokens)):
        start = block_idx * int(cache.block_tokens)
        metrics = update_qbc_block(
            cache,
            hidden_states[:, :, start:start + int(cache.block_tokens)],
            block_idx=block_idx,
            valid_tokens=int(cache.block_tokens),
        )
        for key, value in metrics.items():
            if key in {"qbc_anchor_count", "qbc_curvature_count"}:
                totals[key] = float(value)
            else:
                totals[key] = totals.get(key, 0.0) + float(value)
    cache.seq_len = int(full_len)
    cache.debug_metrics.update(totals)
    return totals


def _decode_stored_tensor(cache: QBCCache, stored: QBCStoredTensor, dtype: torch.dtype) -> torch.Tensor:
    encoded_blocks = math.ceil(int(cache.seq_len) / int(cache.block_tokens)) if int(cache.seq_len) > 0 else 0
    if encoded_blocks == 0:
        return torch.empty(
            (int(cache.batch_size), 0, int(cache.hidden_dim)),
            dtype=dtype,
            device=cache.device,
        )
    if stored.fp16 is not None:
        decoded = stored.fp16[:, :encoded_blocks].reshape(
            int(cache.batch_size),
            encoded_blocks * int(cache.block_tokens),
            int(cache.hidden_dim),
        )
        return decoded[:, :int(cache.seq_len)].to(dtype=dtype).contiguous()
    if normalize_qbc_int4_backend(cache.int4_backend) == QBC_INT4_BACKEND_CHANNEL_ASYM:
        decoded = dequant_qbc_channel_asym_int4(
            QBCChannelAsymQuantTensor4(
                q=stored.q4.q[:, :encoded_blocks],
                scale=stored.q4.scale[:, :encoded_blocks],
                quant_min=stored.q4.quant_min[:, :encoded_blocks],
            ),
            hidden_dim=int(cache.hidden_dim),
            dtype=dtype,
        )
    else:
        decoded = dequant_qbc_int4(
            QBCQuantTensor4(
                q=stored.q4.q[:, :encoded_blocks],
                scale=stored.q4.scale[:, :encoded_blocks],
                quant_min=stored.q4.quant_min[:, :encoded_blocks],
            ),
            hidden_dim=int(cache.hidden_dim),
            quant_group_size=int(cache.quant_group_size),
            dtype=dtype,
        )
    return decoded.reshape(
        int(cache.batch_size),
        encoded_blocks * int(cache.block_tokens),
        int(cache.hidden_dim),
    )[:, :int(cache.seq_len)].contiguous()


def _decode_anchor(cache: QBCCache, layer_id: int, dtype: torch.dtype) -> torch.Tensor:
    layer_id = int(layer_id)
    stored = cache.anchors.get(layer_id)
    if stored is None:
        raise RuntimeError(f"[QBC] layer {layer_id} is not a stored anchor.")
    return _decode_stored_tensor(cache, stored, dtype)


def _decode_curvature(cache: QBCCache, segment_idx: int, dtype: torch.dtype) -> torch.Tensor:
    stored = cache.curvatures.get(int(segment_idx))
    if stored is None:
        return torch.zeros(
            (int(cache.batch_size), int(cache.seq_len), int(cache.hidden_dim)),
            dtype=dtype,
            device=cache.device,
        )
    return _decode_stored_tensor(cache, stored, dtype)


def _virtual_middle(cache: QBCCache, segment: QBCSegment, dtype: torch.dtype) -> torch.Tensor:
    a = int(segment.start)
    b = int(segment.end)
    m = _segment_middle(segment)
    if b <= a:
        return _decode_anchor(cache, a, dtype)
    h_a = _decode_anchor(cache, a, torch.float32)
    h_b = _decode_anchor(cache, b, torch.float32)
    t = float(m - a) / float(b - a)
    return torch.lerp(h_a, h_b, t).to(dtype=dtype).contiguous()


def _segment_matches(segment: QBCSegment, layer_idx: int) -> bool:
    layer_idx = int(layer_idx)
    kind = str(segment.kind)
    if kind in {"single", "middle_left", "middle_right"}:
        return int(segment.start) <= layer_idx <= int(segment.end)
    if kind == "two_left":
        return int(segment.start) <= layer_idx <= _segment_middle(segment)
    if kind == "two_right":
        return _segment_middle(segment) < layer_idx <= int(segment.end)
    return False


def qbc_decode_layer(cache: QBCCache, layer_idx: int, output_dtype=torch.float16) -> torch.Tensor:
    cache.validate()
    layer_idx = int(layer_idx)
    if layer_idx < 0 or layer_idx >= int(cache.num_layers):
        raise ValueError(f"[QBC] layer_idx={layer_idx} is outside [0, {cache.num_layers}).")
    if layer_idx in cache.anchors:
        return _decode_anchor(cache, layer_idx, output_dtype)

    for segment_idx, segment in enumerate(cache.segments):
        if not _segment_matches(segment, layer_idx):
            continue

        kind = str(segment.kind)
        if kind == "single":
            start = int(segment.start)
            end = int(segment.end)
            h_start = _decode_anchor(cache, start, torch.float32)
            h_end = _decode_anchor(cache, end, torch.float32)
            k = layer_idx - start
            n = end - start
        elif kind == "middle_left":
            start = int(segment.start)
            end = int(segment.end)
            h_start = _decode_anchor(cache, start, torch.float32)
            h_end = _decode_anchor(cache, end, torch.float32)
            k = layer_idx - start
            n = end - start
        elif kind == "middle_right":
            start = int(segment.start)
            end = int(segment.end)
            h_start = _decode_anchor(cache, start, torch.float32)
            h_end = _decode_anchor(cache, end, torch.float32)
            k = layer_idx - start
            n = end - start
        elif kind == "two_left":
            start = int(segment.start)
            middle = _segment_middle(segment)
            h_start = _decode_anchor(cache, start, torch.float32)
            h_end = _virtual_middle(cache, segment, torch.float32)
            k = layer_idx - start
            n = middle - start
        elif kind == "two_right":
            middle = _segment_middle(segment)
            end = int(segment.end)
            h_start = _virtual_middle(cache, segment, torch.float32)
            h_end = _decode_anchor(cache, end, torch.float32)
            k = layer_idx - middle
            n = end - middle
        else:
            raise ValueError(f"[QBC] unsupported segment kind={segment.kind!r}.")

        if n <= 0:
            return h_start.to(dtype=output_dtype).contiguous()
        if n <= 1:
            endpoint = h_start if k <= 0 else h_end
            return endpoint.to(dtype=output_dtype).contiguous()
        base = torch.lerp(h_start, h_end, float(k) / float(n))
        curvature = _decode_curvature(cache, segment_idx, torch.float32)
        return (base + curvature_gamma(k, n) * curvature).to(dtype=output_dtype).contiguous()

    raise RuntimeError(f"[QBC] layer {layer_idx} is not covered by the QBC schedule.")


def qbc_decode_all_layers(cache: QBCCache, *, output_dtype=torch.float16) -> torch.Tensor:
    return torch.stack(
        [qbc_decode_layer(cache, layer_id, output_dtype=output_dtype) for layer_id in range(int(cache.num_layers))],
        dim=1,
    )


def qbc_compare_block(
    cache: QBCCache,
    hidden_block: torch.Tensor,
    *,
    block_idx: int,
    token_start: int = 0,
    token_end: int = None,
) -> Dict[str, float]:
    cache.validate()
    if hidden_block.dim() != 4:
        raise ValueError(f"[QBCCompare] hidden_block must be [B, L, T, D], got {tuple(hidden_block.shape)}.")
    if tuple(hidden_block.shape[:2]) != (int(cache.batch_size), int(cache.num_layers)):
        raise ValueError("[QBCCompare] hidden block batch/layer shape does not match the cache.")
    if int(hidden_block.size(3)) != int(cache.hidden_dim):
        raise ValueError("[QBCCompare] hidden block width does not match the cache.")

    block_idx = int(block_idx)
    token_start = int(token_start)
    token_end = int(hidden_block.size(2) if token_end is None else token_end)
    if token_start < 0 or token_end <= token_start or token_end > int(hidden_block.size(2)):
        raise ValueError(
            f"[QBCCompare] invalid token range [{token_start}, {token_end}) "
            f"for hidden block length {int(hidden_block.size(2))}."
        )
    global_start = block_idx * int(cache.block_tokens) + token_start
    global_end = block_idx * int(cache.block_tokens) + token_end
    if global_end > int(cache.seq_len):
        raise ValueError(
            f"[QBCCompare] requested global token range [{global_start}, {global_end}) exceeds "
            f"encoded cache length {cache.seq_len}."
        )

    accum = {
        "anchor_error_sq": 0.0,
        "anchor_reference_sq": 0.0,
        "total_error_sq": 0.0,
        "total_reference_sq": 0.0,
        "total_dot": 0.0,
        "total_actual_sq": 0.0,
    }
    anchor_count = 0
    total_count = 0
    per_layer: Dict[int, Dict[str, float]] = {}

    def _stats(actual: torch.Tensor, reference: torch.Tensor) -> Tuple[float, float, float, float]:
        actual_f = actual.to(torch.float32)
        reference_f = reference.to(torch.float32)
        diff = actual_f - reference_f
        return (
            float(torch.sum(diff * diff).item()),
            float(torch.sum(reference_f * reference_f).item()),
            float(torch.sum(actual_f * reference_f).item()),
            float(torch.sum(actual_f * actual_f).item()),
        )

    for layer_id in cache.anchor_layer_ids:
        decoded = _decode_anchor(cache, int(layer_id), torch.float32)[:, global_start:global_end]
        reference = hidden_block[:, int(layer_id), token_start:token_end]
        error_sq, reference_sq, _, _ = _stats(decoded, reference)
        accum["anchor_error_sq"] += error_sq
        accum["anchor_reference_sq"] += reference_sq
        anchor_count += int(decoded.numel()) // int(cache.hidden_dim)

    for layer_id in range(int(cache.num_layers)):
        decoded = qbc_decode_layer(cache, layer_id, output_dtype=torch.float32)[:, global_start:global_end]
        reference = hidden_block[:, layer_id, token_start:token_end]
        error_sq, reference_sq, dot, actual_sq = _stats(decoded, reference)
        accum["total_error_sq"] += error_sq
        accum["total_reference_sq"] += reference_sq
        accum["total_dot"] += dot
        accum["total_actual_sq"] += actual_sq
        compare_count = int(decoded.numel()) // int(cache.hidden_dim)
        total_count += compare_count
        per_layer[int(layer_id)] = {
            "compare_count": float(compare_count),
            "error_sq": error_sq,
            "reference_sq": reference_sq,
            "dot": dot,
            "actual_sq": actual_sq,
        }

    cosine = accum["total_dot"] / max((accum["total_actual_sq"] * accum["total_reference_sq"]) ** 0.5, 1e-12)
    metrics = {
        "qbc_anchor_quant_compare_count": float(anchor_count),
        "qbc_anchor_quant_error_sq": float(accum["anchor_error_sq"]),
        "qbc_anchor_quant_reference_sq": float(accum["anchor_reference_sq"]),
        "qbc_total_compare_count": float(total_count),
        "qbc_total_error_sq": float(accum["total_error_sq"]),
        "qbc_total_reference_sq": float(accum["total_reference_sq"]),
        "qbc_total_dot": float(accum["total_dot"]),
        "qbc_total_actual_sq": float(accum["total_actual_sq"]),
        "qbc_total_cosine": float(cosine),
    }
    for layer_id, values in per_layer.items():
        prefix = f"qbc_layer_{layer_id}_total"
        metrics[f"{prefix}_compare_count"] = float(values["compare_count"])
        metrics[f"{prefix}_error_sq"] = float(values["error_sq"])
        metrics[f"{prefix}_reference_sq"] = float(values["reference_sq"])
        metrics[f"{prefix}_dot"] = float(values["dot"])
        metrics[f"{prefix}_actual_sq"] = float(values["actual_sq"])
        metrics[f"{prefix}_cosine"] = float(
            values["dot"] / max((values["actual_sq"] * values["reference_sq"]) ** 0.5, 1e-12)
        )
    return metrics
