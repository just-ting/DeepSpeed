import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch


ANCHOR_DELTA_INT4_CODEC_NAME = "anchor_delta_int4"

AD_PAYLOAD_MAGIC = 0x34444148  # "HAD4" in little-endian byte order.
AD_PAYLOAD_VERSION = 1
AD_HEADER_INT32S = 24
AD_HEADER_BYTES = AD_HEADER_INT32S * 4
AD_SCALE_DTYPE_FP16 = 1
AD_FALSE_ENV_VALUES = {"", "0", "false", "no", "off"}


@dataclass(frozen=True)
class AnchorDeltaPayloadMeta:
    layer_idx: int
    ref_layer_idx: int
    is_anchor: bool
    token_count: int
    hidden_dim: int
    token_block_size: int
    dim_block_size: int
    num_token_blocks: int
    num_dim_blocks: int
    scale_dtype_code: int
    original_rank: int
    original_shape: Tuple[int, int]
    scale_offset: int
    scale_bytes: int
    q4_offset: int
    q4_bytes: int
    anchor_offset: int
    anchor_bytes: int
    total_bytes: int

    def to_dict(self) -> Dict[str, int]:
        return {
            "codec_name": ANCHOR_DELTA_INT4_CODEC_NAME,
            "layer_idx": int(self.layer_idx),
            "ref_layer_idx": int(self.ref_layer_idx),
            "is_anchor": int(bool(self.is_anchor)),
            "token_count": int(self.token_count),
            "hidden_dim": int(self.hidden_dim),
            "token_block_size": int(self.token_block_size),
            "dim_block_size": int(self.dim_block_size),
            "num_token_blocks": int(self.num_token_blocks),
            "num_dim_blocks": int(self.num_dim_blocks),
            "scale_dtype_code": int(self.scale_dtype_code),
            "original_rank": int(self.original_rank),
            "original_shape0": int(self.original_shape[0]),
            "original_shape1": int(self.original_shape[1]),
            "scale_offset": int(self.scale_offset),
            "scale_bytes": int(self.scale_bytes),
            "q4_offset": int(self.q4_offset),
            "q4_bytes": int(self.q4_bytes),
            "anchor_offset": int(self.anchor_offset),
            "anchor_bytes": int(self.anchor_bytes),
            "total_bytes": int(self.total_bytes),
        }


@dataclass(frozen=True)
class AnchorDeltaLayerPolicy:
    num_layers: int
    exact_prefix: int = 4
    anchor_interval: int = 4
    explicit_exact_layers: Tuple[int, ...] = ()
    exact_last_layers: int = 0

    @classmethod
    def from_env(cls, num_layers: int) -> "AnchorDeltaLayerPolicy":
        return cls(
            num_layers=int(num_layers),
            exact_prefix=int(os.environ.get("HS_AD_EXACT_PREFIX", "4")),
            anchor_interval=int(os.environ.get("HS_AD_ANCHOR_INTERVAL", "4")),
            explicit_exact_layers=tuple(parse_layer_list_spec(os.environ.get("HS_AD_EXACT_LAYERS"))),
            exact_last_layers=int(os.environ.get("HS_AD_EXACT_LAST_LAYERS", "0")),
        )

    def anchor_layers(self) -> Tuple[int, ...]:
        anchors = {0}
        n_layers = max(0, int(self.num_layers))
        exact_prefix = max(0, int(self.exact_prefix))
        interval = int(self.anchor_interval)

        for layer_idx in range(n_layers):
            if layer_idx < exact_prefix:
                anchors.add(layer_idx)
            elif interval > 0 and ((layer_idx - exact_prefix) % interval) == 0:
                anchors.add(layer_idx)

        anchors.update(layer for layer in self.explicit_exact_layers if 0 <= int(layer) < n_layers)

        last_n = max(0, int(self.exact_last_layers))
        if last_n > 0 and n_layers > 0:
            anchors.update(range(max(0, n_layers - last_n), n_layers))

        return tuple(sorted(anchors))

    def is_anchor_layer(self, layer_idx: int) -> bool:
        return int(layer_idx) in set(self.anchor_layers())

    def ref_layer_idx(self, layer_idx: int) -> int:
        layer_idx = int(layer_idx)
        if self.is_anchor_layer(layer_idx):
            return layer_idx
        prev = [layer for layer in self.anchor_layers() if int(layer) < layer_idx]
        if not prev:
            raise RuntimeError(
                f"[AnchorDeltaInt4] No previous anchor exists for non-anchor layer {layer_idx}."
            )
        return int(max(prev))


def env_flag_enabled(name: str, default: str = "0") -> bool:
    return str(os.environ.get(name, default)).strip().lower() not in AD_FALSE_ENV_VALUES


def parse_layer_list_spec(spec: Optional[str]) -> List[int]:
    if spec is None:
        return []
    spec = str(spec).strip()
    if not spec:
        return []
    out = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo = int(lo_s.strip())
            hi = int(hi_s.strip())
            if lo < 0 or hi < 0:
                raise ValueError(f"[AnchorDeltaInt4] Layer ids must be non-negative, got {part!r}.")
            if hi < lo:
                lo, hi = hi, lo
            out.update(range(lo, hi + 1))
        else:
            layer_idx = int(part)
            if layer_idx < 0:
                raise ValueError(f"[AnchorDeltaInt4] Layer ids must be non-negative, got {part!r}.")
            out.add(layer_idx)
    return sorted(out)


def _ceil_div(a: int, b: int) -> int:
    return (int(a) + int(b) - 1) // int(b)


def pack_int4_twos_complement(values: torch.Tensor) -> torch.Tensor:
    q = values.reshape(-1).to(torch.int8)
    if q.numel() == 0:
        return torch.empty((0,), dtype=torch.uint8, device=values.device)
    if bool(torch.any(q < -8).item()) or bool(torch.any(q > 7).item()):
        raise ValueError("[AnchorDeltaInt4] INT4 pack input must be in [-8, 7].")
    if q.numel() % 2 != 0:
        q = torch.cat((q, torch.zeros((1,), dtype=torch.int8, device=q.device)), dim=0)
    q_u = q.to(torch.uint8) & 0x0F
    return ((q_u[0::2] << 4) | q_u[1::2]).contiguous()


def unpack_int4_twos_complement(packed: torch.Tensor, num_values: int) -> torch.Tensor:
    packed_u = packed.reshape(-1).to(torch.uint8)
    if int(num_values) == 0:
        return torch.empty((0,), dtype=torch.int8, device=packed.device)
    high = packed_u >> 4
    low = packed_u & 0x0F
    nibbles = torch.empty((packed_u.numel() * 2,), dtype=torch.uint8, device=packed.device)
    nibbles[0::2] = high
    nibbles[1::2] = low
    nibbles = nibbles[: int(num_values)]
    return ((nibbles.to(torch.int8) << 4) >> 4).contiguous()


def quantize_delta_int4(
    delta: torch.Tensor,
    token_block_size: int,
    dim_block_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if delta.dim() != 2:
        raise ValueError(f"[AnchorDeltaInt4] Expected delta [tokens, hidden], got {tuple(delta.shape)}.")
    if int(token_block_size) <= 0 or int(dim_block_size) <= 0:
        raise ValueError("[AnchorDeltaInt4] token_block_size and dim_block_size must be positive.")

    tokens, hidden_dim = int(delta.size(0)), int(delta.size(1))
    num_token_blocks = _ceil_div(tokens, token_block_size)
    num_dim_blocks = _ceil_div(hidden_dim, dim_block_size)
    q = torch.empty((tokens, hidden_dim), dtype=torch.int8, device=delta.device)
    scales = torch.empty((num_token_blocks, num_dim_blocks), dtype=torch.float16, device=delta.device)

    delta_fp32 = delta.to(torch.float32)
    for tb in range(num_token_blocks):
        ts = tb * int(token_block_size)
        te = min(ts + int(token_block_size), tokens)
        for db in range(num_dim_blocks):
            ds = db * int(dim_block_size)
            de = min(ds + int(dim_block_size), hidden_dim)
            block = delta_fp32[ts:te, ds:de]
            max_abs = block.abs().amax()
            scale = torch.where(
                max_abs > 0,
                max_abs / 7.0,
                torch.ones((), dtype=torch.float32, device=delta.device),
            )
            q_block = torch.round(block / scale).clamp(-8, 7).to(torch.int8)
            if bool((max_abs == 0).item()):
                q_block.zero_()
            q[ts:te, ds:de] = q_block
            scales[tb, db] = scale.to(torch.float16)

    return pack_int4_twos_complement(q), scales.contiguous()


def dequantize_delta_int4(
    packed: torch.Tensor,
    scales: torch.Tensor,
    token_count: int,
    hidden_dim: int,
    token_block_size: int,
    dim_block_size: int,
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    token_count = int(token_count)
    hidden_dim = int(hidden_dim)
    q = unpack_int4_twos_complement(packed, token_count * hidden_dim).view(token_count, hidden_dim)
    token_blocks = torch.arange(token_count, device=packed.device, dtype=torch.long) // int(token_block_size)
    dim_blocks = torch.arange(hidden_dim, device=packed.device, dtype=torch.long) // int(dim_block_size)
    scale_matrix = scales.to(device=packed.device, dtype=torch.float32)[token_blocks[:, None], dim_blocks[None, :]]
    return (q.to(torch.float32) * scale_matrix).to(dtype=dtype).contiguous()


def build_payload_header(meta: AnchorDeltaPayloadMeta, device) -> torch.Tensor:
    header = torch.tensor(
        [
            AD_PAYLOAD_MAGIC,
            AD_PAYLOAD_VERSION,
            int(meta.layer_idx),
            int(meta.ref_layer_idx),
            1 if meta.is_anchor else 0,
            int(meta.token_count),
            int(meta.hidden_dim),
            int(meta.token_block_size),
            int(meta.dim_block_size),
            int(meta.num_token_blocks),
            int(meta.num_dim_blocks),
            int(meta.scale_dtype_code),
            int(meta.original_rank),
            int(meta.original_shape[0]),
            int(meta.original_shape[1]),
            int(meta.scale_offset),
            int(meta.scale_bytes),
            int(meta.q4_offset),
            int(meta.q4_bytes),
            int(meta.anchor_offset),
            int(meta.anchor_bytes),
            int(meta.total_bytes),
            0,
            0,
        ],
        dtype=torch.int32,
        device=device,
    )
    return header.view(torch.uint8)


def parse_payload_metadata(payload: torch.Tensor) -> AnchorDeltaPayloadMeta:
    if payload is None:
        raise ValueError("[AnchorDeltaInt4] Cannot parse metadata from a missing payload.")
    if payload.dtype != torch.uint8:
        raise TypeError(f"[AnchorDeltaInt4] Payload must be uint8, got {payload.dtype}.")
    if int(payload.numel()) < AD_HEADER_BYTES:
        raise ValueError(
            f"[AnchorDeltaInt4] Payload is too small for header: {payload.numel()} < {AD_HEADER_BYTES}."
        )

    header = payload[:AD_HEADER_BYTES].contiguous().view(torch.int32).detach().cpu().tolist()
    if int(header[0]) != AD_PAYLOAD_MAGIC:
        raise ValueError(
            f"[AnchorDeltaInt4] Bad payload magic: {int(header[0])} != {AD_PAYLOAD_MAGIC}."
        )
    if int(header[1]) != AD_PAYLOAD_VERSION:
        raise ValueError(
            f"[AnchorDeltaInt4] Unsupported payload version: {int(header[1])}."
        )

    total_bytes = int(header[21])
    if total_bytes > int(payload.numel()):
        raise ValueError(
            f"[AnchorDeltaInt4] Payload metadata total_bytes={total_bytes} exceeds payload length={payload.numel()}."
        )

    return AnchorDeltaPayloadMeta(
        layer_idx=int(header[2]),
        ref_layer_idx=int(header[3]),
        is_anchor=bool(int(header[4])),
        token_count=int(header[5]),
        hidden_dim=int(header[6]),
        token_block_size=int(header[7]),
        dim_block_size=int(header[8]),
        num_token_blocks=int(header[9]),
        num_dim_blocks=int(header[10]),
        scale_dtype_code=int(header[11]),
        original_rank=int(header[12]),
        original_shape=(int(header[13]), int(header[14])),
        scale_offset=int(header[15]),
        scale_bytes=int(header[16]),
        q4_offset=int(header[17]),
        q4_bytes=int(header[18]),
        anchor_offset=int(header[19]),
        anchor_bytes=int(header[20]),
        total_bytes=total_bytes,
    )


def validate_same_shape(current: torch.Tensor, reference: torch.Tensor, layer_idx: int, ref_layer_idx: int) -> None:
    if reference is None:
        raise ValueError(
            f"[AnchorDeltaInt4] Non-anchor layer {layer_idx} requires ref_chunk from anchor layer {ref_layer_idx}."
        )
    if tuple(current.shape) != tuple(reference.shape):
        raise ValueError(
            "[AnchorDeltaInt4] Anchor reference shape mismatch: "
            f"layer={layer_idx} shape={tuple(current.shape)}, "
            f"ref_layer={ref_layer_idx} shape={tuple(reference.shape)}."
        )


def tensor_error_metrics(approx: torch.Tensor, ref: torch.Tensor) -> Dict[str, float]:
    approx_f = approx.detach().to(torch.float32).reshape(-1)
    ref_f = ref.detach().to(torch.float32).reshape(-1)
    diff = approx_f - ref_f
    denom = ref_f.norm().clamp(min=1e-12)
    return {
        "max_abs": float(diff.abs().max().item()) if diff.numel() else 0.0,
        "mean_abs": float(diff.abs().mean().item()) if diff.numel() else 0.0,
        "rel_l2": float((diff.norm() / denom).item()) if diff.numel() else 0.0,
        "cosine": float(torch.nn.functional.cosine_similarity(approx_f, ref_f, dim=0, eps=1e-12).item())
        if diff.numel()
        else 1.0,
    }


def opt_no_rope_scores_from_hidden_coeff(
    hidden: torch.Tensor,
    coeff_by_head: torch.Tensor,
) -> torch.Tensor:
    if hidden.dim() != 2:
        raise ValueError(f"[AnchorDeltaInt4] hidden must be [tokens, hidden_dim], got {tuple(hidden.shape)}.")
    if coeff_by_head.dim() != 2:
        raise ValueError(
            f"[AnchorDeltaInt4] coeff_by_head must be [heads, hidden_dim], got {tuple(coeff_by_head.shape)}."
        )
    if hidden.size(1) != coeff_by_head.size(1):
        raise ValueError(
            "[AnchorDeltaInt4] hidden/coeff dimension mismatch: "
            f"{hidden.size(1)} != {coeff_by_head.size(1)}."
        )
    return torch.matmul(coeff_by_head.to(torch.float32), hidden.to(torch.float32).transpose(0, 1))


def build_opt_no_rope_hidden_coeff(
    wk: torch.Tensor,
    query_states: torch.Tensor,
    num_heads: int,
    head_dim: int,
) -> torch.Tensor:
    if query_states.dim() != 2:
        raise ValueError(
            f"[AnchorDeltaInt4] query_states must be [heads, head_dim], got {tuple(query_states.shape)}."
        )
    hidden_dim = int(wk.size(1))
    expected = int(num_heads) * int(head_dim)
    if tuple(wk.shape) != (expected, hidden_dim):
        raise ValueError(
            f"[AnchorDeltaInt4] W_K shape mismatch: got {tuple(wk.shape)}, expected {(expected, hidden_dim)}."
        )
    wk_heads = wk.view(int(num_heads), int(head_dim), hidden_dim)
    return torch.einsum("hd,hde->he", query_states.to(torch.float32), wk_heads.to(torch.float32)).contiguous()


def anchor_delta_score_no_rope_reference(
    anchor_hidden: torch.Tensor,
    delta_hidden: torch.Tensor,
    wk: torch.Tensor,
    query_states: torch.Tensor,
    num_heads: int,
    head_dim: int,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    coeff = build_opt_no_rope_hidden_coeff(wk, query_states, num_heads, head_dim)
    scores = opt_no_rope_scores_from_hidden_coeff(anchor_hidden, coeff)
    scores = scores + opt_no_rope_scores_from_hidden_coeff(delta_hidden, coeff)
    if bias is not None:
        bias_heads = bias.view(int(num_heads), int(head_dim)).to(torch.float32)
        bias_scores = torch.sum(query_states.to(torch.float32) * bias_heads, dim=-1).view(int(num_heads), 1)
        scores = scores + bias_scores
    return scores


def anchor_delta_value_p_delta_reference(
    attn_probs: torch.Tensor,
    delta_hidden: torch.Tensor,
) -> torch.Tensor:
    if attn_probs.dim() not in (3, 4):
        raise ValueError(
            "[AnchorDeltaInt4] attn_probs must be [heads, q_len, tokens] or "
            f"[batch, heads, q_len, tokens], got {tuple(attn_probs.shape)}."
        )
    if delta_hidden.dim() != 2:
        raise ValueError(f"[AnchorDeltaInt4] delta_hidden must be [tokens, hidden_dim], got {tuple(delta_hidden.shape)}.")
    if int(attn_probs.size(-1)) != int(delta_hidden.size(0)):
        raise ValueError(
            "[AnchorDeltaInt4] P@delta token mismatch: "
            f"attn_probs tokens={attn_probs.size(-1)}, delta tokens={delta_hidden.size(0)}."
        )
    return torch.matmul(attn_probs.to(torch.float32), delta_hidden.to(torch.float32)).contiguous()


def llama_rope_score_reference(
    hidden: torch.Tensor,
    wk: torch.Tensor,
    query_states: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor,
    rope_apply_fn,
    num_heads: int,
    num_key_value_heads: int,
    num_key_value_groups: int,
    head_dim: int,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if hidden.dim() != 3:
        raise ValueError(f"[AnchorDeltaInt4] hidden must be [batch, tokens, hidden], got {tuple(hidden.shape)}.")
    bsz, seq_len, hidden_dim = hidden.shape
    projected = torch._C._nn.linear(hidden, wk.to(device=hidden.device, dtype=hidden.dtype), bias)
    k = projected.view(bsz, seq_len, int(num_key_value_heads), int(head_dim)).transpose(1, 2).contiguous()
    _, k_rope = rope_apply_fn(k, k, cos, sin, position_ids)
    if int(num_key_value_groups) > 1:
        k_rope = k_rope[:, :, None, :, :].expand(
            bsz,
            int(num_key_value_heads),
            int(num_key_value_groups),
            seq_len,
            int(head_dim),
        ).reshape(bsz, int(num_heads), seq_len, int(head_dim))
    return torch.matmul(query_states, k_rope.transpose(2, 3)).float() / math.sqrt(int(head_dim))
