import math
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class ASHPolicy:
    prefix_layers: int
    base_group_size: int
    split_group_size: int
    base_num_groups: int
    num_normal_groups: int
    num_split_base_groups: int
    num_split_physical_groups: int
    block_tokens: int
    hidden_dim: int
    quant_group_size: int
    prefix_fp16: bool = False
    direction_fp16: bool = False

    def as_cuda_args(self) -> Tuple[int, ...]:
        return (
            int(self.prefix_layers),
            int(self.base_group_size),
            int(self.split_group_size),
            int(self.base_num_groups),
            int(self.num_normal_groups),
            int(self.num_split_base_groups),
            int(self.num_split_physical_groups),
            int(self.block_tokens),
            int(self.hidden_dim),
            int(self.quant_group_size),
        )


@dataclass
class ASHStaticLayout:
    policy: ASHPolicy
    num_layers: int
    seq_len: int
    batch_size: int
    num_blocks: int
    split_flags: torch.Tensor
    normal_index: torch.Tensor
    split_index: torch.Tensor
    prefix_q: torch.Tensor
    prefix_scale: torch.Tensor
    prefix_min: torch.Tensor
    normal_q: torch.Tensor
    normal_scale: torch.Tensor
    normal_min: torch.Tensor
    normal_mag: torch.Tensor
    split_q: torch.Tensor
    split_scale: torch.Tensor
    split_min: torch.Tensor
    split_mag: torch.Tensor
    prefix_fp16: torch.Tensor
    normal_direction_fp16: torch.Tensor
    split_direction_fp16: torch.Tensor
    selected_split_group_indices: Tuple[int, ...] = field(default_factory=tuple)
    debug_metrics: Dict[str, float] = field(default_factory=dict)

    @property
    def device(self) -> torch.device:
        return self.split_flags.device

    @property
    def hidden_dim(self) -> int:
        return int(self.policy.hidden_dim)

    @property
    def normal_rank(self) -> torch.Tensor:
        return self.normal_index

    @property
    def split_rank(self) -> torch.Tensor:
        return self.split_index

    def storage_bytes(self) -> int:
        total = 0
        for tensor in self.payload_tensors(include_metadata=True).values():
            total += int(tensor.numel() * tensor.element_size())
        return int(total)

    def payload_tensors(self, *, include_metadata: bool = False) -> Dict[str, torch.Tensor]:
        tensors = {
            "prefix_q": self.prefix_q,
            "prefix_scale": self.prefix_scale,
            "prefix_min": self.prefix_min,
            "normal_q": self.normal_q,
            "normal_scale": self.normal_scale,
            "normal_min": self.normal_min,
            "normal_mag": self.normal_mag,
            "split_q": self.split_q,
            "split_scale": self.split_scale,
            "split_min": self.split_min,
            "split_mag": self.split_mag,
            "prefix_fp16": self.prefix_fp16,
            "normal_direction_fp16": self.normal_direction_fp16,
            "split_direction_fp16": self.split_direction_fp16,
        }
        if include_metadata:
            tensors.update(
                {
                    "split_flags": self.split_flags,
                    "normal_index": self.normal_index,
                    "split_index": self.split_index,
                }
            )
        return tensors

    def validate(self, *, require_cuda: bool = False) -> None:
        tensors = self.payload_tensors(include_metadata=True)
        device = self.device
        if require_cuda and device.type != "cuda":
            raise ValueError("[ASHStaticLayout] static ASH payload tensors must be CUDA-resident.")
        for name, tensor in tensors.items():
            if tensor.device != device:
                raise ValueError(f"[ASHStaticLayout] {name} is on {tensor.device}, expected {device}.")
            if not tensor.is_contiguous():
                raise ValueError(f"[ASHStaticLayout] {name} must be contiguous.")
        if self.split_flags.dtype != torch.uint8:
            raise TypeError(f"[ASHStaticLayout] split_flags must be uint8, got {self.split_flags.dtype}.")
        if self.normal_index.dtype != torch.int32 or self.split_index.dtype != torch.int32:
            raise TypeError("[ASHStaticLayout] normal_index/split_index must be int32.")
        for name in ("prefix_q", "normal_q", "split_q"):
            if tensors[name].dtype != torch.uint8:
                raise TypeError(f"[ASHStaticLayout] {name} must be uint8, got {tensors[name].dtype}.")
        for name in (
            "prefix_scale",
            "prefix_min",
            "normal_scale",
            "normal_min",
            "normal_mag",
            "split_scale",
            "split_min",
            "split_mag",
            "prefix_fp16",
            "normal_direction_fp16",
            "split_direction_fp16",
        ):
            if tensors[name].dtype != torch.float16:
                raise TypeError(f"[ASHStaticLayout] {name} must be fp16, got {tensors[name].dtype}.")

        p = self.policy
        b = int(self.batch_size)
        nb = int(self.num_blocks)
        bt = int(p.block_tokens)
        d2 = int(p.hidden_dim) // 2
        ng = int(p.hidden_dim) // int(p.quant_group_size)
        expected_shapes = {
            "split_flags": (int(p.base_num_groups),),
            "normal_index": (int(p.base_num_groups),),
            "split_index": (int(p.base_num_groups),),
            "prefix_q": (b, int(p.prefix_layers), nb, bt, d2),
            "prefix_scale": (b, int(p.prefix_layers), nb, bt, ng),
            "prefix_min": (b, int(p.prefix_layers), nb, bt, ng),
            "normal_q": (b, int(p.num_normal_groups), nb, bt, d2),
            "normal_scale": (b, int(p.num_normal_groups), nb, bt, ng),
            "normal_min": (b, int(p.num_normal_groups), nb, bt, ng),
            "normal_mag": (b, int(p.num_normal_groups), nb, int(p.base_group_size), bt),
            "split_q": (b, int(p.num_split_physical_groups), nb, bt, d2),
            "split_scale": (b, int(p.num_split_physical_groups), nb, bt, ng),
            "split_min": (b, int(p.num_split_physical_groups), nb, bt, ng),
            "split_mag": (b, int(p.num_split_physical_groups), nb, int(p.split_group_size), bt),
            "prefix_fp16": (
                (b, int(p.prefix_layers), nb, bt, int(p.hidden_dim)) if p.prefix_fp16 else (0,)
            ),
            "normal_direction_fp16": (
                (b, int(p.num_normal_groups), nb, bt, int(p.hidden_dim)) if p.direction_fp16 else (0,)
            ),
            "split_direction_fp16": (
                (b, int(p.num_split_physical_groups), nb, bt, int(p.hidden_dim)) if p.direction_fp16 else (0,)
            ),
        }
        for name, shape in expected_shapes.items():
            if tuple(tensors[name].shape) != shape:
                raise ValueError(f"[ASHStaticLayout] {name} shape {tuple(tensors[name].shape)} != {shape}.")
        if int(self.seq_len) < 0 or int(self.seq_len) > int(self.num_blocks) * int(p.block_tokens):
            raise ValueError("[ASHStaticLayout] seq_len exceeds static ASH storage capacity.")


def _ceil_div(a: int, b: int) -> int:
    return (int(a) + int(b) - 1) // int(b)


def _base_group_range(num_layers: int, prefix_layers: int, base_group_size: int, gid: int) -> Tuple[int, int]:
    start = int(prefix_layers) + int(gid) * int(base_group_size)
    end = min(int(num_layers), start + int(base_group_size))
    return start, end


def _normalize_hidden(hidden_states: torch.Tensor) -> torch.Tensor:
    if hidden_states.dim() == 3:
        hidden_states = hidden_states.unsqueeze(0)
    if hidden_states.dim() != 4:
        raise ValueError(
            "[ASHStaticLayout] hidden_states must be [B, L, seq_len, hidden_dim] "
            f"or [L, seq_len, hidden_dim], got {tuple(hidden_states.shape)}."
        )
    return hidden_states.contiguous().to(dtype=torch.float16)


def _pack_int4(q: torch.Tensor) -> torch.Tensor:
    if int(q.size(-1)) % 2 != 0:
        raise ValueError("[ASHStaticLayout] hidden_dim must be even for INT4 packing.")
    return torch.bitwise_or(q[..., 0::2].bitwise_left_shift(4), q[..., 1::2]).contiguous()


def _quantize_int4_asym(tensor: torch.Tensor, quant_group_size: int, eps: float = 1e-6):
    if tensor.dim() != 2:
        raise ValueError(f"[ASHStaticLayout] quantize expects [tokens, hidden], got {tuple(tensor.shape)}.")
    token_count, hidden_dim = int(tensor.size(0)), int(tensor.size(1))
    if hidden_dim % int(quant_group_size) != 0:
        raise ValueError(
            "[ASHStaticLayout] hidden_dim must be divisible by quant_group_size: "
            f"{hidden_dim} % {quant_group_size} != 0."
        )
    grouped = tensor.to(torch.float32).reshape(token_count, hidden_dim // int(quant_group_size), int(quant_group_size))
    min_val = grouped.amin(dim=-1, keepdim=True)
    max_val = grouped.amax(dim=-1, keepdim=True)
    scale = 15.0 / (max_val - min_val).clamp_min(float(eps))
    q = torch.round((grouped - min_val) * scale).clamp(0, 15).to(torch.uint8)
    scale = scale.squeeze(-1).to(torch.float16).contiguous()
    min_val = min_val.squeeze(-1).to(torch.float16).contiguous()
    packed = _pack_int4(q.reshape(token_count, hidden_dim))
    return packed, scale, min_val


def dequant_int4_asym(
    q: torch.Tensor,
    scale: torch.Tensor,
    quant_min: torch.Tensor,
    *,
    hidden_dim: int,
    quant_group_size: int,
    dtype=torch.float16,
) -> torch.Tensor:
    unpacked = torch.empty((*q.shape[:-1], int(hidden_dim)), dtype=torch.uint8, device=q.device)
    unpacked[..., 0::2] = q.bitwise_right_shift(4)
    unpacked[..., 1::2] = q.bitwise_and(0x0F)
    grouped = unpacked.to(torch.float32).reshape(
        *q.shape[:-1], int(hidden_dim) // int(quant_group_size), int(quant_group_size)
    )
    values = grouped / scale.to(torch.float32).unsqueeze(-1) + quant_min.to(torch.float32).unsqueeze(-1)
    return values.reshape(*q.shape[:-1], int(hidden_dim)).to(dtype=dtype).contiguous()


def _shared_direction_and_magnitude(stack: torch.Tensor, eps: float = 1e-6):
    stack = stack.to(torch.float32)
    raw_norms = torch.linalg.vector_norm(stack, ord=2, dim=-1, keepdim=True)
    dirs = stack / raw_norms.clamp_min(float(eps))
    shared_dir = dirs.mean(dim=0)
    shared_dir = shared_dir / torch.linalg.vector_norm(shared_dir, ord=2, dim=-1, keepdim=True).clamp_min(float(eps))
    layer_mag = raw_norms.squeeze(-1).to(torch.float16).contiguous()
    reconstructed = layer_mag.to(torch.float32).unsqueeze(-1) * shared_dir.unsqueeze(0)
    return shared_dir.to(torch.float16).contiguous(), layer_mag, reconstructed


def _relative_group_error(stack: torch.Tensor, reconstructed: torch.Tensor, eps: float = 1e-6) -> float:
    stack = stack.to(torch.float32)
    reconstructed = reconstructed.to(torch.float32)
    errs = []
    for idx in range(int(stack.size(0))):
        numerator = torch.linalg.vector_norm((stack[idx] - reconstructed[idx]).reshape(-1), ord=2)
        denominator = torch.linalg.vector_norm(stack[idx].reshape(-1), ord=2).clamp_min(float(eps))
        errs.append(numerator / denominator)
    return float(torch.stack(errs).mean().detach().item())


def select_split_group_indices_by_error(
    hidden_states: torch.Tensor,
    *,
    prefix_layers: int,
    base_group_size: int,
    split_group_size: int,
    split_topk: int,
    eps: float = 1e-6,
) -> Tuple[int, ...]:
    hidden_states = _normalize_hidden(hidden_states)
    _, num_layers, _, _ = hidden_states.shape
    base_num_groups = _ceil_div(max(0, int(num_layers) - int(prefix_layers)), int(base_group_size))
    scored = []
    flat = hidden_states.permute(1, 0, 2, 3).reshape(num_layers, -1, hidden_states.size(-1))
    for gid in range(base_num_groups):
        start, end = _base_group_range(num_layers, prefix_layers, base_group_size, gid)
        if end - start <= int(split_group_size):
            continue
        stack = flat[start:end]
        _, _, reconstructed = _shared_direction_and_magnitude(stack, eps=eps)
        scored.append((gid, _relative_group_error(stack, reconstructed, eps=eps)))
    topk = min(max(0, int(split_topk)), len(scored))
    if topk == 0:
        return tuple()
    ranked = sorted(scored, key=lambda item: (-float(item[1]), int(item[0])))[:topk]
    return tuple(int(gid) for gid, _ in ranked)


def build_ash_static_metadata(
    *,
    num_layers: int,
    prefix_layers: int,
    base_group_size: int,
    split_group_size: int,
    block_tokens: int,
    hidden_dim: int,
    quant_group_size: int,
    prefix_fp16: bool = False,
    direction_fp16: bool = False,
    split_group_indices: Optional[Sequence[int]] = None,
    device: Optional[torch.device] = None,
) -> Tuple[ASHPolicy, torch.Tensor, torch.Tensor, torch.Tensor, Tuple[int, ...]]:
    num_layers = int(num_layers)
    prefix_layers = int(prefix_layers)
    base_group_size = int(base_group_size)
    split_group_size = int(split_group_size)
    block_tokens = int(block_tokens)
    hidden_dim = int(hidden_dim)
    quant_group_size = int(quant_group_size)
    if num_layers <= 0:
        raise ValueError("[ASHStaticLayout] num_layers must be positive.")
    if prefix_layers < 0 or prefix_layers > num_layers:
        raise ValueError(f"[ASHStaticLayout] invalid prefix_layers={prefix_layers} for num_layers={num_layers}.")
    if base_group_size <= 0 or split_group_size <= 0 or block_tokens <= 0:
        raise ValueError("[ASHStaticLayout] base_group_size, split_group_size and block_tokens must be positive.")
    if split_group_size > base_group_size:
        raise ValueError("[ASHStaticLayout] split_group_size must be <= base_group_size.")
    if hidden_dim % 2 != 0 or hidden_dim % quant_group_size != 0:
        raise ValueError("[ASHStaticLayout] hidden_dim must be even and divisible by quant_group_size.")
    base_num_groups = _ceil_div(max(0, num_layers - prefix_layers), base_group_size)
    selected = tuple(sorted({int(gid) for gid in (split_group_indices or ())}))
    for gid in selected:
        if gid < 0 or gid >= base_num_groups:
            raise ValueError(f"[ASHStaticLayout] split group index {gid} out of range [0, {base_num_groups}).")
        start, end = _base_group_range(num_layers, prefix_layers, base_group_size, gid)
        if end - start <= split_group_size:
            raise ValueError(
                f"[ASHStaticLayout] split group index {gid} is not splittable: "
                f"group_len={end - start}, split_group_size={split_group_size}."
            )

    split_flags_cpu = torch.zeros((base_num_groups,), dtype=torch.uint8)
    normal_index_cpu = torch.full((base_num_groups,), -1, dtype=torch.int32)
    split_index_cpu = torch.full((base_num_groups,), -1, dtype=torch.int32)
    normal_rank = 0
    split_rank = 0
    selected_set = set(selected)
    for gid in range(base_num_groups):
        if gid in selected_set:
            start, end = _base_group_range(num_layers, prefix_layers, base_group_size, gid)
            physical = _ceil_div(end - start, split_group_size)
            split_flags_cpu[gid] = 1
            split_index_cpu[gid] = int(split_rank)
            split_rank += int(physical)
        else:
            normal_index_cpu[gid] = int(normal_rank)
            normal_rank += 1
    policy = ASHPolicy(
        prefix_layers=prefix_layers,
        base_group_size=base_group_size,
        split_group_size=split_group_size,
        base_num_groups=base_num_groups,
        num_normal_groups=normal_rank,
        num_split_base_groups=len(selected),
        num_split_physical_groups=split_rank,
        block_tokens=block_tokens,
        hidden_dim=hidden_dim,
        quant_group_size=quant_group_size,
        prefix_fp16=bool(prefix_fp16),
        direction_fp16=bool(direction_fp16),
    )
    if device is None:
        device = torch.device("cpu")
    return (
        policy,
        split_flags_cpu.to(device=device, non_blocking=True).contiguous(),
        normal_index_cpu.to(device=device, non_blocking=True).contiguous(),
        split_index_cpu.to(device=device, non_blocking=True).contiguous(),
        selected,
    )


def initialize_ash_static_storage(
    *,
    batch_size: int,
    num_layers: int,
    seq_len: int,
    hidden_dim: int,
    prefix_layers: int,
    base_group_size: int,
    split_group_size: int,
    split_group_indices: Optional[Sequence[int]] = None,
    block_tokens: int = 64,
    quant_group_size: int = 64,
    prefix_fp16: bool = False,
    direction_fp16: bool = False,
    max_seq_len: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> ASHStaticLayout:
    batch_size = int(batch_size)
    seq_len = int(seq_len)
    hidden_dim = int(hidden_dim)
    if batch_size <= 0:
        raise ValueError("[ASHStaticLayout] batch_size must be positive.")
    if seq_len < 0:
        raise ValueError("[ASHStaticLayout] seq_len must be non-negative.")
    if device is None:
        device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    policy, split_flags, normal_index, split_index, selected = build_ash_static_metadata(
        num_layers=int(num_layers),
        prefix_layers=int(prefix_layers),
        base_group_size=int(base_group_size),
        split_group_size=int(split_group_size),
        block_tokens=int(block_tokens),
        hidden_dim=hidden_dim,
        quant_group_size=int(quant_group_size),
        prefix_fp16=bool(prefix_fp16),
        direction_fp16=bool(direction_fp16),
        split_group_indices=split_group_indices,
        device=device,
    )
    capacity_len = max(seq_len, int(max_seq_len) if max_seq_len is not None else seq_len)
    num_blocks = _ceil_div(capacity_len, int(block_tokens)) if capacity_len > 0 else 0
    d2 = hidden_dim // 2
    q_groups = hidden_dim // int(quant_group_size)
    q_kwargs = {"dtype": torch.uint8, "device": device}
    h_kwargs = {"dtype": torch.float16, "device": device}

    prefix_q = torch.zeros((batch_size, policy.prefix_layers, num_blocks, policy.block_tokens, d2), **q_kwargs)
    prefix_scale = torch.zeros((batch_size, policy.prefix_layers, num_blocks, policy.block_tokens, q_groups), **h_kwargs)
    prefix_min = torch.zeros_like(prefix_scale)
    normal_q = torch.zeros((batch_size, policy.num_normal_groups, num_blocks, policy.block_tokens, d2), **q_kwargs)
    normal_scale = torch.zeros((batch_size, policy.num_normal_groups, num_blocks, policy.block_tokens, q_groups), **h_kwargs)
    normal_min = torch.zeros_like(normal_scale)
    normal_mag = torch.zeros((batch_size, policy.num_normal_groups, num_blocks, policy.base_group_size, policy.block_tokens), **h_kwargs)
    split_q = torch.zeros((batch_size, policy.num_split_physical_groups, num_blocks, policy.block_tokens, d2), **q_kwargs)
    split_scale = torch.zeros((batch_size, policy.num_split_physical_groups, num_blocks, policy.block_tokens, q_groups), **h_kwargs)
    split_min = torch.zeros_like(split_scale)
    split_mag = torch.zeros((batch_size, policy.num_split_physical_groups, num_blocks, policy.split_group_size, policy.block_tokens), **h_kwargs)
    prefix_fp16_tensor = (
        torch.zeros((batch_size, policy.prefix_layers, num_blocks, policy.block_tokens, hidden_dim), **h_kwargs)
        if policy.prefix_fp16
        else torch.empty((0,), **h_kwargs)
    )
    normal_direction_fp16 = (
        torch.zeros((batch_size, policy.num_normal_groups, num_blocks, policy.block_tokens, hidden_dim), **h_kwargs)
        if policy.direction_fp16
        else torch.empty((0,), **h_kwargs)
    )
    split_direction_fp16 = (
        torch.zeros((batch_size, policy.num_split_physical_groups, num_blocks, policy.block_tokens, hidden_dim), **h_kwargs)
        if policy.direction_fp16
        else torch.empty((0,), **h_kwargs)
    )

    layout = ASHStaticLayout(
        policy=policy,
        num_layers=int(num_layers),
        seq_len=seq_len,
        batch_size=batch_size,
        num_blocks=num_blocks,
        split_flags=split_flags,
        normal_index=normal_index,
        split_index=split_index,
        prefix_q=prefix_q.contiguous(),
        prefix_scale=prefix_scale.contiguous(),
        prefix_min=prefix_min.contiguous(),
        normal_q=normal_q.contiguous(),
        normal_scale=normal_scale.contiguous(),
        normal_min=normal_min.contiguous(),
        normal_mag=normal_mag.contiguous(),
        split_q=split_q.contiguous(),
        split_scale=split_scale.contiguous(),
        split_min=split_min.contiguous(),
        split_mag=split_mag.contiguous(),
        prefix_fp16=prefix_fp16_tensor.contiguous(),
        normal_direction_fp16=normal_direction_fp16.contiguous(),
        split_direction_fp16=split_direction_fp16.contiguous(),
        selected_split_group_indices=tuple(int(x) for x in selected),
    )
    layout.validate(require_cuda=False)
    return layout


def _pad_layer_block(layer_tokens: torch.Tensor, block_tokens: int, valid_tokens: int) -> torch.Tensor:
    if layer_tokens.dim() != 2:
        raise ValueError(f"[ASHStaticLayout] layer block must be [tokens, hidden], got {tuple(layer_tokens.shape)}.")
    hidden_dim = int(layer_tokens.size(1))
    valid_tokens = max(0, min(int(valid_tokens), int(layer_tokens.size(0)), int(block_tokens)))
    out = torch.empty((int(block_tokens), hidden_dim), dtype=torch.float16, device=layer_tokens.device)
    if valid_tokens > 0:
        out[:valid_tokens].copy_(layer_tokens[:valid_tokens].to(dtype=torch.float16), non_blocking=True)
        if valid_tokens < int(block_tokens):
            out[valid_tokens:].copy_(out[valid_tokens - 1].expand(int(block_tokens) - valid_tokens, hidden_dim))
    else:
        out.zero_()
    return out


def _normalize_hidden_block(hidden_block: torch.Tensor, layout: ASHStaticLayout) -> torch.Tensor:
    if hidden_block.dim() == 3:
        hidden_block = hidden_block.unsqueeze(0)
    if hidden_block.dim() != 4:
        raise ValueError(
            "[ASHStaticLayout] hidden_block must be [B, L, T, H] or [L, T, H], "
            f"got {tuple(hidden_block.shape)}."
        )
    if int(hidden_block.size(0)) != int(layout.batch_size):
        raise ValueError("[ASHStaticLayout] hidden_block batch size does not match layout.")
    if int(hidden_block.size(1)) != int(layout.num_layers):
        raise ValueError("[ASHStaticLayout] hidden_block layer count does not match layout.")
    if int(hidden_block.size(-1)) != int(layout.policy.hidden_dim):
        raise ValueError("[ASHStaticLayout] hidden_block hidden dim does not match layout.")
    if int(hidden_block.size(2)) > int(layout.policy.block_tokens):
        raise ValueError("[ASHStaticLayout] hidden_block token count exceeds block_tokens.")
    return hidden_block.contiguous().to(dtype=torch.float16)


def update_ash_static_block(
    layout: ASHStaticLayout,
    hidden_block: torch.Tensor,
    *,
    block_idx: int,
    valid_tokens: Optional[int] = None,
    eps: float = 1e-6,
) -> Dict[str, float]:
    layout.validate(require_cuda=False)
    hidden_block = _normalize_hidden_block(hidden_block, layout)
    p = layout.policy
    block_idx = int(block_idx)
    if block_idx < 0 or block_idx >= int(layout.num_blocks):
        raise ValueError(f"[ASHStaticLayout] block_idx={block_idx} outside static storage capacity {layout.num_blocks}.")
    valid = int(hidden_block.size(2)) if valid_tokens is None else int(valid_tokens)
    valid = max(0, min(valid, int(p.block_tokens)))

    for b in range(int(layout.batch_size)):
        for layer in range(int(p.prefix_layers)):
            block = _pad_layer_block(hidden_block[b, layer], int(p.block_tokens), valid)
            if p.prefix_fp16:
                layout.prefix_fp16[b, layer, block_idx].copy_(block)
            else:
                q, scale, qmin = _quantize_int4_asym(block, int(p.quant_group_size), eps=eps)
                layout.prefix_q[b, layer, block_idx].copy_(q)
                layout.prefix_scale[b, layer, block_idx].copy_(scale)
                layout.prefix_min[b, layer, block_idx].copy_(qmin)

        for base_gid in range(int(p.base_num_groups)):
            group_start, group_end = _base_group_range(layout.num_layers, p.prefix_layers, p.base_group_size, base_gid)
            if int(layout.split_flags[base_gid].item()) == 0:
                physical_gid = int(layout.normal_index[base_gid].item())
                group_layers = tuple(range(group_start, group_end))
                stack = torch.stack(
                    [_pad_layer_block(hidden_block[b, layer], int(p.block_tokens), valid) for layer in group_layers],
                    dim=0,
                )
                shared_dir, mag, _ = _shared_direction_and_magnitude(stack, eps=eps)
                if p.direction_fp16:
                    layout.normal_direction_fp16[b, physical_gid, block_idx].copy_(shared_dir)
                else:
                    q, scale, qmin = _quantize_int4_asym(shared_dir, int(p.quant_group_size), eps=eps)
                    layout.normal_q[b, physical_gid, block_idx].copy_(q)
                    layout.normal_scale[b, physical_gid, block_idx].copy_(scale)
                    layout.normal_min[b, physical_gid, block_idx].copy_(qmin)
                layout.normal_mag[b, physical_gid, block_idx].zero_()
                layout.normal_mag[b, physical_gid, block_idx, : len(group_layers)].copy_(mag)
            else:
                split_base = int(layout.split_index[base_gid].item())
                sub_id = 0
                for sub_start in range(group_start, group_end, int(p.split_group_size)):
                    sub_end = min(group_end, sub_start + int(p.split_group_size))
                    physical_gid = split_base + sub_id
                    group_layers = tuple(range(sub_start, sub_end))
                    stack = torch.stack(
                        [_pad_layer_block(hidden_block[b, layer], int(p.block_tokens), valid) for layer in group_layers],
                        dim=0,
                    )
                    shared_dir, mag, _ = _shared_direction_and_magnitude(stack, eps=eps)
                    if p.direction_fp16:
                        layout.split_direction_fp16[b, physical_gid, block_idx].copy_(shared_dir)
                    else:
                        q, scale, qmin = _quantize_int4_asym(shared_dir, int(p.quant_group_size), eps=eps)
                        layout.split_q[b, physical_gid, block_idx].copy_(q)
                        layout.split_scale[b, physical_gid, block_idx].copy_(scale)
                        layout.split_min[b, physical_gid, block_idx].copy_(qmin)
                    layout.split_mag[b, physical_gid, block_idx].zero_()
                    layout.split_mag[b, physical_gid, block_idx, : len(group_layers)].copy_(mag)
                    sub_id += 1

    return {
        "ash_static_blocks_encoded": float(int(layout.batch_size)),
        "ash_static_prefix_blocks_encoded": float(int(layout.batch_size) * int(p.prefix_layers)),
        "ash_static_normal_groups_encoded": float(int(layout.batch_size) * int(p.num_normal_groups)),
        "ash_static_split_groups_encoded": float(int(layout.batch_size) * int(p.num_split_physical_groups)),
    }


def append_ash_static_block(
    layout: ASHStaticLayout,
    hidden_block: torch.Tensor,
    *,
    block_idx: int,
    valid_tokens: Optional[int] = None,
    eps: float = 1e-6,
) -> Dict[str, float]:
    return update_ash_static_block(layout, hidden_block, block_idx=block_idx, valid_tokens=valid_tokens, eps=eps)


def encode_hidden_into_ash_static_layout(
    layout: ASHStaticLayout,
    hidden_states: torch.Tensor,
    *,
    seq_len: Optional[int] = None,
    eps: float = 1e-6,
) -> Dict[str, float]:
    hidden_states = _normalize_hidden(hidden_states)
    if int(hidden_states.size(0)) != int(layout.batch_size) or int(hidden_states.size(1)) != int(layout.num_layers):
        raise ValueError("[ASHStaticLayout] hidden_states batch/layer shape does not match layout.")
    if int(hidden_states.size(3)) != int(layout.policy.hidden_dim):
        raise ValueError("[ASHStaticLayout] hidden_states hidden dim does not match layout.")
    actual_seq_len = int(hidden_states.size(2)) if seq_len is None else int(seq_len)
    if actual_seq_len < 0 or actual_seq_len > int(hidden_states.size(2)):
        raise ValueError("[ASHStaticLayout] invalid seq_len for hidden_states encode.")
    required_blocks = _ceil_div(actual_seq_len, int(layout.policy.block_tokens)) if actual_seq_len > 0 else 0
    if required_blocks > int(layout.num_blocks):
        raise ValueError("[ASHStaticLayout] hidden_states exceed static storage capacity.")
    metrics = {
        "ash_static_blocks_encoded": 0.0,
        "ash_static_prefix_blocks_encoded": 0.0,
        "ash_static_normal_groups_encoded": 0.0,
        "ash_static_split_groups_encoded": 0.0,
    }
    for block_idx in range(required_blocks):
        start = block_idx * int(layout.policy.block_tokens)
        end = min(actual_seq_len, start + int(layout.policy.block_tokens))
        block = hidden_states[:, :, start:end, :]
        block_metrics = update_ash_static_block(
            layout,
            block,
            block_idx=block_idx,
            valid_tokens=end - start,
            eps=eps,
        )
        for key, value in block_metrics.items():
            metrics[key] += float(value)
    layout.seq_len = int(actual_seq_len)
    return metrics


def build_ash_static_layout_from_decoded_reference_for_debug_only(
    hidden_states: torch.Tensor,
    *,
    prefix_layers: int,
    base_group_size: int,
    split_group_size: int,
    split_group_indices: Optional[Sequence[int]] = None,
    split_topk: int = 0,
    block_tokens: int = 64,
    quant_group_size: int = 64,
    prefix_fp16: bool = False,
    direction_fp16: bool = False,
    require_cuda: bool = True,
    debug: bool = False,
    eps: float = 1e-6,
) -> ASHStaticLayout:
    hidden_states = _normalize_hidden(hidden_states)
    if require_cuda and hidden_states.device.type != "cuda":
        raise ValueError("[ASHStaticLayout] hidden_states must be CUDA-resident for GPU ASH layout build.")
    batch_size, num_layers, seq_len, hidden_dim = (int(v) for v in hidden_states.shape)
    if split_group_indices is None:
        split_group_indices = select_split_group_indices_by_error(
            hidden_states,
            prefix_layers=int(prefix_layers),
            base_group_size=int(base_group_size),
            split_group_size=int(split_group_size),
            split_topk=int(split_topk),
            eps=eps,
        )
    layout = initialize_ash_static_storage(
        batch_size=batch_size,
        num_layers=num_layers,
        seq_len=seq_len,
        hidden_dim=hidden_dim,
        prefix_layers=int(prefix_layers),
        base_group_size=int(base_group_size),
        split_group_size=int(split_group_size),
        split_group_indices=split_group_indices,
        block_tokens=int(block_tokens),
        quant_group_size=int(quant_group_size),
        prefix_fp16=bool(prefix_fp16),
        direction_fp16=bool(direction_fp16),
        max_seq_len=seq_len,
        device=hidden_states.device,
    )
    encode_hidden_into_ash_static_layout(layout, hidden_states, seq_len=seq_len, eps=eps)
    layout.validate(require_cuda=require_cuda)
    if debug:
        decoded = ash_static_decode_all_layers(layout, use_cuda=False, output_dtype=torch.float16)
        err = _relative_layout_error(decoded, hidden_states[:, :, :seq_len])
        layout.debug_metrics.update(err)
    return layout


def resolve_ash_source(layout: ASHStaticLayout, layer_idx: int) -> Tuple[str, int, int]:
    p = layout.policy
    layer_idx = int(layer_idx)
    if layer_idx < 0 or layer_idx >= int(layout.num_layers):
        raise ValueError(f"[ASHStaticLayout] layer_idx out of range: {layer_idx} for num_layers={layout.num_layers}.")
    if layer_idx < int(p.prefix_layers):
        return "prefix", layer_idx, 0
    rel = layer_idx - int(p.prefix_layers)
    base_gid = rel // int(p.base_group_size)
    offset_in_base = rel % int(p.base_group_size)
    if int(layout.split_flags[base_gid].item()) != 0:
        sub_id = offset_in_base // int(p.split_group_size)
        local_layer = offset_in_base % int(p.split_group_size)
        physical_gid = int(layout.split_index[base_gid].item()) + int(sub_id)
        return "split", physical_gid, local_layer
    local_layer = offset_in_base
    physical_gid = int(layout.normal_index[base_gid].item())
    return "normal", physical_gid, local_layer


def _decode_region(q: torch.Tensor, scale: torch.Tensor, qmin: torch.Tensor, *, policy: ASHPolicy, output_dtype: torch.dtype) -> torch.Tensor:
    decoded = dequant_int4_asym(
        q,
        scale,
        qmin,
        hidden_dim=int(policy.hidden_dim),
        quant_group_size=int(policy.quant_group_size),
        dtype=output_dtype,
    )
    return decoded.reshape(q.size(0), q.size(1) * q.size(2), int(policy.hidden_dim))


def ash_static_decode_layer(
    layout: ASHStaticLayout,
    layer_idx: int,
    *,
    use_cuda: bool = True,
    output_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    layout.validate(require_cuda=False)
    region, physical_gid, local_layer = resolve_ash_source(layout, int(layer_idx))
    exact_region = (region == "prefix" and layout.policy.prefix_fp16) or (
        region in ("normal", "split") and layout.policy.direction_fp16
    )
    if use_cuda and layout.device.type == "cuda" and not exact_region:
        from .ash_static_cuda import ash_static_decode_layer as cuda_decode_layer

        return cuda_decode_layer(layout, int(layer_idx), output_dtype=output_dtype)
    p = layout.policy
    if region == "prefix":
        if p.prefix_fp16:
            decoded = layout.prefix_fp16[:, physical_gid].reshape(
                layout.batch_size, -1, int(p.hidden_dim)
            ).to(dtype=output_dtype)
        else:
            decoded = _decode_region(
                layout.prefix_q[:, physical_gid],
                layout.prefix_scale[:, physical_gid],
                layout.prefix_min[:, physical_gid],
                policy=p,
                output_dtype=output_dtype,
            )
    elif region == "normal":
        if p.direction_fp16:
            direction = layout.normal_direction_fp16[:, physical_gid].reshape(
                layout.batch_size, -1, int(p.hidden_dim)
            ).to(torch.float32)
        else:
            direction = _decode_region(
                layout.normal_q[:, physical_gid],
                layout.normal_scale[:, physical_gid],
                layout.normal_min[:, physical_gid],
                policy=p,
                output_dtype=torch.float32,
            )
        mag = layout.normal_mag[:, physical_gid, :, local_layer, :].reshape(layout.batch_size, -1).to(torch.float32)
        decoded = (mag[:, :, None] * direction).to(dtype=output_dtype)
    elif region == "split":
        if p.direction_fp16:
            direction = layout.split_direction_fp16[:, physical_gid].reshape(
                layout.batch_size, -1, int(p.hidden_dim)
            ).to(torch.float32)
        else:
            direction = _decode_region(
                layout.split_q[:, physical_gid],
                layout.split_scale[:, physical_gid],
                layout.split_min[:, physical_gid],
                policy=p,
                output_dtype=torch.float32,
            )
        mag = layout.split_mag[:, physical_gid, :, local_layer, :].reshape(layout.batch_size, -1).to(torch.float32)
        decoded = (mag[:, :, None] * direction).to(dtype=output_dtype)
    else:
        raise AssertionError(region)
    return decoded[:, : int(layout.seq_len)].contiguous()


def ash_static_decode_all_layers(
    layout: ASHStaticLayout,
    *,
    use_cuda: bool = True,
    output_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    layout.validate(require_cuda=False)
    if use_cuda and layout.device.type == "cuda" and not (
        layout.policy.prefix_fp16 or layout.policy.direction_fp16
    ):
        from .ash_static_cuda import ash_static_decode_all_layers as cuda_decode_all

        return cuda_decode_all(layout, output_dtype=output_dtype)
    layers = [
        ash_static_decode_layer(layout, layer, use_cuda=use_cuda, output_dtype=output_dtype)
        for layer in range(int(layout.num_layers))
    ]
    return torch.stack(layers, dim=1).contiguous()


def decode_ash_static_layer(layout: ASHStaticLayout, layer_idx: int, *, use_cuda: bool = True, output_dtype: torch.dtype = torch.float16) -> torch.Tensor:
    return ash_static_decode_layer(layout, layer_idx, use_cuda=use_cuda, output_dtype=output_dtype)


def decode_ash_static_all_layers(layout: ASHStaticLayout, *, use_cuda: bool = True, output_dtype: torch.dtype = torch.float16) -> torch.Tensor:
    return ash_static_decode_all_layers(layout, use_cuda=use_cuda, output_dtype=output_dtype)


def _relative_layout_error(actual: torch.Tensor, expected: torch.Tensor) -> Dict[str, float]:
    actual_f = actual.to(torch.float32)
    expected_f = expected.to(torch.float32)
    diff = actual_f - expected_f
    denom = torch.linalg.vector_norm(expected_f.reshape(-1), ord=2).clamp_min(1e-6)
    return {
        "max_abs": float(diff.abs().max().detach().item()) if diff.numel() > 0 else 0.0,
        "rel_l2": float((torch.linalg.vector_norm(diff.reshape(-1), ord=2) / denom).detach().item()) if diff.numel() > 0 else 0.0,
    }




def _llama_rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = int(x.size(-1)) // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _rope_cache_to_2d(cache: torch.Tensor, *, name: str) -> torch.Tensor:
    if cache is None:
        raise ValueError(f"[ASHStaticLayout] {name} is required for RoPE attention reference.")
    while cache.dim() > 2:
        if int(cache.size(0)) != 1:
            raise ValueError(f"[ASHStaticLayout] {name} must be broadcastable to [seq, head_dim], got {tuple(cache.shape)}.")
        cache = cache.squeeze(0)
    if cache.dim() != 2:
        raise ValueError(f"[ASHStaticLayout] {name} must be [seq, head_dim], got {tuple(cache.shape)}.")
    return cache.contiguous()


def _repeat_kv_for_attention(hidden_states: torch.Tensor, num_heads: int) -> torch.Tensor:
    batch, num_key_value_heads, seq_len, head_dim = hidden_states.shape
    if int(num_heads) % int(num_key_value_heads) != 0:
        raise ValueError(
            "[ASHStaticLayout] num_heads must be divisible by num_key_value_heads: "
            f"{num_heads} % {num_key_value_heads} != 0."
        )
    n_rep = int(num_heads) // int(num_key_value_heads)
    if n_rep == 1:
        return hidden_states
    expanded = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, seq_len, head_dim)
    return expanded.reshape(batch, int(num_heads), seq_len, head_dim)


def _relative_tensor_error(actual: torch.Tensor, expected: torch.Tensor) -> Dict[str, float]:
    actual_f = actual.to(torch.float32)
    expected_f = expected.to(torch.float32)
    diff = actual_f - expected_f
    denom = torch.linalg.vector_norm(expected_f.reshape(-1), ord=2).clamp_min(1e-6)
    return {
        "max_abs": float(diff.abs().max().detach().item()) if diff.numel() > 0 else 0.0,
        "rel_l2": float((torch.linalg.vector_norm(diff.reshape(-1), ord=2) / denom).detach().item()) if diff.numel() > 0 else 0.0,
    }


def ash_static_rebuild_attention_reference(
    layout: ASHStaticLayout,
    *,
    layer_idx: int,
    query_states: torch.Tensor,
    k_weight: torch.Tensor,
    v_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: Optional[torch.Tensor] = None,
    token_positions: Optional[torch.Tensor] = None,
    num_heads: int,
    num_key_value_heads: int,
    head_dim: int,
    scale: float,
    seq_lens: Optional[torch.Tensor] = None,
    current_key_states: Optional[torch.Tensor] = None,
    current_value_states: Optional[torch.Tensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    use_cuda_decode: bool = True,
    output_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Reference rebuild attention over ASH static decoded hidden.

    query_states must be LLaMA q_rope with shape [B, num_heads, 1, head_dim] and is not pre-scaled.
    current_key_states, when provided, must already be RoPE-applied current K with shape [B, num_kv_heads, 1, head_dim].
    The returned tensor has shape [B, num_heads, 1, head_dim].
    """
    layout.validate(require_cuda=False)
    if query_states.dim() != 4 or int(query_states.size(1)) != int(num_heads) or int(query_states.size(2)) != 1:
        raise ValueError(
            "[ASHStaticLayout] query_states must be [B, num_heads, 1, head_dim], "
            f"got {tuple(query_states.shape)}."
        )
    if int(query_states.size(3)) != int(head_dim):
        raise ValueError("[ASHStaticLayout] query_states head_dim mismatch.")
    batch_size = int(query_states.size(0))
    if batch_size != int(layout.batch_size):
        raise ValueError("[ASHStaticLayout] query_states batch size does not match layout.")
    if int(num_heads) % int(num_key_value_heads) != 0:
        raise ValueError("[ASHStaticLayout] invalid GQA mapping: num_heads must be divisible by num_key_value_heads.")
    if int(k_weight.size(0)) != int(num_key_value_heads) * int(head_dim) or int(k_weight.size(1)) != int(layout.hidden_dim):
        raise ValueError("[ASHStaticLayout] k_weight shape mismatch for fused attention reference.")
    if tuple(v_weight.shape) != tuple(k_weight.shape):
        raise ValueError("[ASHStaticLayout] v_weight shape mismatch for fused attention reference.")

    if seq_lens is None:
        seq_lens = torch.full((batch_size,), int(layout.seq_len), dtype=torch.long, device=query_states.device)
    else:
        seq_lens = seq_lens.to(device=query_states.device, dtype=torch.long).contiguous()
    if int(seq_lens.numel()) != batch_size:
        raise ValueError("[ASHStaticLayout] seq_lens must be [B].")
    past_len = int(seq_lens.max().item()) if seq_lens.numel() > 0 else 0
    if past_len > int(layout.seq_len):
        raise ValueError("[ASHStaticLayout] seq_lens exceeds layout.seq_len.")

    hidden = ash_static_decode_layer(
        layout,
        int(layer_idx),
        use_cuda=bool(use_cuda_decode),
        output_dtype=torch.float16,
    )[:, :past_len].contiguous()
    if past_len > 0:
        hidden_f = hidden.to(dtype=torch.float32)
        k_proj = F.linear(hidden_f, k_weight.to(device=query_states.device, dtype=torch.float32)).view(batch_size, past_len, int(num_key_value_heads), int(head_dim)).transpose(1, 2)
        v_proj = F.linear(hidden_f, v_weight.to(device=query_states.device, dtype=torch.float32)).view(batch_size, past_len, int(num_key_value_heads), int(head_dim)).transpose(1, 2)
        cos_2d = _rope_cache_to_2d(cos, name="cos").to(device=query_states.device, dtype=torch.float32)
        sin_2d = _rope_cache_to_2d(sin, name="sin").to(device=query_states.device, dtype=torch.float32)
        if token_positions is None:
            token_positions = torch.arange(past_len, device=query_states.device, dtype=torch.long).view(1, past_len).expand(batch_size, past_len)
        else:
            token_positions = token_positions.to(device=query_states.device, dtype=torch.long).contiguous()[:, :past_len]
        cos_sel = cos_2d.index_select(0, token_positions.reshape(-1)).view(batch_size, past_len, int(head_dim)).unsqueeze(1)
        sin_sel = sin_2d.index_select(0, token_positions.reshape(-1)).view(batch_size, past_len, int(head_dim)).unsqueeze(1)
        k_states = k_proj * cos_sel + _llama_rotate_half(k_proj) * sin_sel
        v_states = v_proj
    else:
        k_states = torch.empty(
            (batch_size, int(num_key_value_heads), 0, int(head_dim)),
            device=query_states.device,
            dtype=query_states.dtype,
        )
        v_states = torch.empty_like(k_states)

    if current_key_states is not None:
        if current_value_states is None:
            raise ValueError("[ASHStaticLayout] current_value_states is required when current_key_states is provided.")
        current_key_states = current_key_states.to(device=query_states.device, dtype=query_states.dtype).contiguous()
        current_value_states = current_value_states.to(device=query_states.device, dtype=query_states.dtype).contiguous()
        expected_current = (batch_size, int(num_key_value_heads), 1, int(head_dim))
        if tuple(current_key_states.shape) != expected_current or tuple(current_value_states.shape) != expected_current:
            raise ValueError(
                "[ASHStaticLayout] current key/value shapes must be "
                f"{expected_current}, got {tuple(current_key_states.shape)} and {tuple(current_value_states.shape)}."
            )
        k_states = torch.cat((k_states, current_key_states.to(torch.float32)), dim=2)
        v_states = torch.cat((v_states, current_value_states.to(torch.float32)), dim=2)
    elif current_value_states is not None:
        raise ValueError("[ASHStaticLayout] current_key_states is required when current_value_states is provided.")

    k_states = _repeat_kv_for_attention(k_states, int(num_heads))
    v_states = _repeat_kv_for_attention(v_states, int(num_heads))
    if attention_mask is not None:
        if attention_mask.dtype == torch.bool or not torch.is_floating_point(attention_mask):
            raise TypeError(
                "[ASHStaticLayout] attention_mask must be an additive floating tensor, "
                f"got {attention_mask.dtype}."
            )
        expected_mask_shape = (batch_size, 1, 1, int(k_states.size(2)))
        if attention_mask.dim() != 4 or tuple(attention_mask.shape) != expected_mask_shape:
            raise ValueError(
                "[ASHStaticLayout] attention_mask shape mismatch for rebuild attention reference: "
                f"{tuple(attention_mask.shape)} != {expected_mask_shape}."
            )
        mask = attention_mask.to(device=query_states.device, dtype=torch.float32)
        hard_masked = torch.isneginf(mask) | (mask <= -1.0e4)
        hard_masked_kv = hard_masked[:, 0, 0, :].unsqueeze(1).unsqueeze(-1)
        # Zero excluded K/V before matmul so non-finite padded reconstructions
        # cannot leak through NaN score arithmetic or 0 * NaN in P @ V.
        k_states = k_states.masked_fill(hard_masked_kv, 0.0)
        v_states = v_states.masked_fill(hard_masked_kv, 0.0)
    scores = torch.matmul(query_states.to(torch.float32), k_states.transpose(2, 3).to(torch.float32)) * float(scale)
    if attention_mask is not None:
        scores = scores + mask
    attn = torch.softmax(scores, dim=-1, dtype=torch.float32)
    out = torch.matmul(attn, v_states.to(dtype=torch.float32)).to(dtype=query_states.dtype)
    if output_dtype is not None:
        out = out.to(dtype=output_dtype)
    if position_ids is not None:
        _ = position_ids
    return out.contiguous()


def build_ash_static_layout_from_decoded_store_for_debug_only(
    store: Any,
    *,
    split_group_indices: Optional[Sequence[int]] = None,
    split_topk: Optional[int] = None,
    debug: bool = False,
) -> ASHStaticLayout:
    if getattr(store, "codec_name", None) != "adaptive_shared_hidden_int4":
        raise ValueError("[ASHStaticLayout] debug store migration requires adaptive_shared_hidden_int4.")
    if not hasattr(store, "build_ash_static_layout_from_decoded_reference_for_debug_only"):
        raise RuntimeError("[ASHStaticLayout] store does not expose a decoded-reference debug migration helper.")
    return store.build_ash_static_layout_from_decoded_reference_for_debug_only(
        split_group_indices=split_group_indices,
        split_topk=split_topk,
        debug=debug,
    )
