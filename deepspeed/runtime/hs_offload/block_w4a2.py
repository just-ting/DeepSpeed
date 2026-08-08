import importlib.util
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch


BLOCK_W4A2_CODEC_NAME = (
    "block_asym_int2_inner64_dense_outlier_int4_inner64_token_top1_fp16_rescue"
)
BLOCK_W4A2_TOKEN_BLOCK_SIZE = 64
BLOCK_W4A2_DIM_BLOCK_SIZE = 64
BLOCK_W4A2_RESCUE_K = 1
BLOCK_W4A2_PAYLOAD_ALIGNMENT = 32

_BLOCK_W4A2_CUDA_MOD = None
_BLOCK_W4A2_CUDA_IMPORT_ERROR = None
_BLOCK_W4A2_CUDA_MODULE_NAME = "_block_w4a2_cuda"
_BLOCK_W4A2_CUDA_FALLBACK_MODULE_NAME = "_block_rescue_w4a2_cuda"


@dataclass
class BlockW4A2ChunkDescriptor:
    payload: torch.Tensor
    actual_bytes: int
    token_start: int
    token_len: int
    rescue_indices_offset: int
    rescue_values_offset: int
    base_payload_offset: int
    int4_block_mask_offset: int
    int4_scale_offset: int
    int4_min_offset: int
    int4_payload_offset: int
    int2_scale_offset: int
    int2_min_offset: int
    int2_payload_offset: int
    num_int4_blocks: int
    num_int2_blocks: int
    int4_block_ordinal: torch.Tensor
    int2_block_ordinal: torch.Tensor
    token_block_size: int
    dim_block_size: int
    rescue_k: int
    outlier_k: int
    num_token_blocks: int
    num_dim_blocks: int
    hidden_dim: int


@dataclass
class BlockW4A2NativeStaging:
    cold_q2: torch.Tensor
    cold_scale: torch.Tensor
    cold_min: torch.Tensor
    hot_q4: torch.Tensor
    hot_scale: torch.Tensor
    hot_min: torch.Tensor
    hot_dim_block_ids: torch.Tensor
    hot_slot_by_dim_block: torch.Tensor
    hot_group_offsets: torch.Tensor
    hot_group_entries: torch.Tensor
    hot_active_dim_block_ids: torch.Tensor
    rescue_dims: torch.Tensor
    rescue_values: torch.Tensor
    hot_k: int
    seq_token_blocks: int
    num_dim_blocks: int
    rescue_k: int


@dataclass
class BlockW4A2PayloadView:
    arena: torch.Tensor
    chunk_offsets: torch.Tensor
    chunk_lengths: torch.Tensor
    owner_key: Optional[Any] = None

    def __post_init__(self) -> None:
        if self.arena.dtype != torch.uint8 or self.arena.dim() != 1 or not self.arena.is_contiguous():
            raise RuntimeError("[BlockW4A2] payload arena must be a contiguous 1D uint8 tensor.")
        if self.chunk_offsets.dim() != 1 or self.chunk_lengths.dim() != 1:
            raise RuntimeError("[BlockW4A2] chunk_offsets and chunk_lengths must be 1D tensors.")
        if self.chunk_offsets.numel() != self.chunk_lengths.numel():
            raise RuntimeError("[BlockW4A2] chunk_offsets and chunk_lengths size mismatch.")
        if self.chunk_offsets.dtype not in (torch.int32, torch.int64):
            raise RuntimeError("[BlockW4A2] chunk_offsets must use int32 or int64.")
        if self.chunk_lengths.dtype != torch.int32:
            raise RuntimeError("[BlockW4A2] chunk_lengths must use int32.")
        if (
            self.arena.device != self.chunk_offsets.device
            or self.arena.device != self.chunk_lengths.device
        ):
            raise RuntimeError("[BlockW4A2] payload arena view tensors must live on the same device.")


@dataclass
class BlockW4A2PayloadArena:
    arena: torch.Tensor
    chunk_offsets: torch.Tensor
    chunk_lengths: torch.Tensor
    device: torch.device
    total_bytes: int
    alignment: int
    owner_key: Optional[Any] = None
    metadata_payload_copy_live_bytes: int = 0
    duplicate_payload_copy_count: int = 0
    is_canonical: bool = False

    def __post_init__(self) -> None:
        BlockW4A2PayloadView(
            arena=self.arena,
            chunk_offsets=self.chunk_offsets,
            chunk_lengths=self.chunk_lengths,
            owner_key=self.owner_key,
        )
        if torch.device(self.device) != self.arena.device:
            raise RuntimeError("[BlockW4A2] payload arena device metadata mismatch.")
        if int(self.total_bytes) < 0:
            raise RuntimeError("[BlockW4A2] total_bytes must be non-negative.")
        if int(self.alignment) <= 0:
            raise RuntimeError("[BlockW4A2] alignment must be positive.")

    def view(self) -> BlockW4A2PayloadView:
        return BlockW4A2PayloadView(
            arena=self.arena,
            chunk_offsets=self.chunk_offsets,
            chunk_lengths=self.chunk_lengths,
            owner_key=self.owner_key,
        )


_BLOCK_W4A2_COMPACT_NATIVE_TILE_FORBIDDEN_FIELDS = (
    "cold_q2",
    "cold_scale",
    "cold_min",
    "hot_q4",
    "hot_scale",
    "hot_min",
    "hot_dim_block_ids",
    "hot_slot_by_dim_block",
    "hot_group_offsets",
    "hot_group_entries",
    "hot_active_dim_block_ids",
    "rescue_dims",
    "rescue_values",
    "payloads",
)


@dataclass
class BlockW4A2CompactNativeTileMetadata:
    payload_arena: torch.Tensor
    payload_offsets: torch.Tensor
    payload_lengths: torch.Tensor
    token_starts: torch.Tensor
    token_lens: torch.Tensor
    token_chunk_indices: torch.Tensor
    token_local_indices: torch.Tensor
    rescue_indices_offsets: torch.Tensor
    rescue_values_offsets: torch.Tensor
    base_payload_offsets: torch.Tensor
    int4_block_mask_offsets: torch.Tensor
    int4_scale_offsets: torch.Tensor
    int4_min_offsets: torch.Tensor
    int4_payload_offsets: torch.Tensor
    int2_scale_offsets: torch.Tensor
    int2_min_offsets: torch.Tensor
    int2_payload_offsets: torch.Tensor
    num_int4_blocks: torch.Tensor
    num_int2_blocks: torch.Tensor
    int4_block_ordinals: torch.Tensor
    int2_block_ordinals: torch.Tensor
    encoded_len: int
    chunk_tokens: int
    hidden_dim: int
    outlier_k: int
    token_block_size: int
    dim_block_size: int
    rescue_k: int
    num_token_blocks: int
    num_dim_blocks: int
    seq_token_blocks: int
    seq_block_chunk_indices: torch.Tensor
    seq_block_local_block_indices: torch.Tensor
    descriptor_live_bytes: int = 0
    payload_owner_key: Optional[Any] = None

    def __post_init__(self) -> None:
        BlockW4A2PayloadView(
            arena=self.payload_arena,
            chunk_offsets=self.payload_offsets,
            chunk_lengths=self.payload_lengths,
            owner_key=self.payload_owner_key,
        )
        if int(self.descriptor_live_bytes) < 0:
            raise RuntimeError("[BlockW4A2] compact-native-tile descriptor_live_bytes must be non-negative.")
        assert_block_w4a2_compact_native_tile_metadata_invariants(self)

    @property
    def hidden_size(self) -> int:
        return int(self.hidden_dim)

    @property
    def hot_block_ordinals(self) -> torch.Tensor:
        return self.int4_block_ordinals


@dataclass
class BlockW4A2BatchMetadata:
    payload_arena: BlockW4A2PayloadArena
    payload_view: BlockW4A2PayloadView
    payload_offsets: torch.Tensor
    payload_lengths: torch.Tensor
    token_starts: torch.Tensor
    token_lens: torch.Tensor
    token_chunk_indices: torch.Tensor
    token_local_indices: torch.Tensor
    rescue_indices_offsets: torch.Tensor
    rescue_values_offsets: torch.Tensor
    base_payload_offsets: torch.Tensor
    int4_block_mask_offsets: torch.Tensor
    int4_scale_offsets: torch.Tensor
    int4_min_offsets: torch.Tensor
    int4_payload_offsets: torch.Tensor
    int2_scale_offsets: torch.Tensor
    int2_min_offsets: torch.Tensor
    int2_payload_offsets: torch.Tensor
    num_int4_blocks: torch.Tensor
    num_int2_blocks: torch.Tensor
    int4_block_ordinals: torch.Tensor
    int2_block_ordinals: torch.Tensor
    encoded_len: int
    chunk_tokens: int
    hidden_dim: int
    outlier_k: int
    token_block_size: int
    dim_block_size: int
    rescue_k: int
    num_token_blocks: int
    num_dim_blocks: int
    seq_token_blocks: int
    seq_block_chunk_indices: torch.Tensor
    seq_block_local_block_indices: torch.Tensor
    descriptor_live_bytes: int = 0
    metadata_payload_copy_live_bytes: int = 0
    duplicate_payload_copy_count: int = 0
    compact_native_tile_metadata: Optional[BlockW4A2CompactNativeTileMetadata] = None
    cache_signature: Optional[Any] = None
    native_staging: Optional[BlockW4A2NativeStaging] = None


@dataclass(frozen=True)
class BlockW4A2BatchCacheSignature:
    cache_epoch: int
    batch_idx: int
    device_type: str
    device_index: int
    codec_name: str
    layer_idx: int
    hidden_dim: int
    chunk_tokens: int
    group_size: int
    outlier_k: int
    token_block_size: int
    dim_block_size: int
    rescue_k: int
    num_chunks: int
    chunk_identities: Tuple[Tuple[Any, ...], ...]


def _block_w4a2_local_binary_path() -> Optional[Path]:
    base_dirs = (
        Path(__file__).resolve().parent / "csrc" / "block_w4a2",
        Path(__file__).resolve().parent / "csrc" / "block_rescue_w4a2",
    )
    patterns = (
        "_block_w4a2_cuda*.so",
        "_block_w4a2_cuda*.pyd",
        "_block_rescue_w4a2_cuda*.so",
        "_block_rescue_w4a2_cuda*.pyd",
    )
    for base_dir in base_dirs:
        for pattern in patterns:
            candidates = sorted(base_dir.glob(pattern))
            if candidates:
                return candidates[0].resolve()
            build_candidates = sorted((base_dir / "build").rglob(pattern))
            if build_candidates:
                return build_candidates[0].resolve()
    return None


def _load_block_w4a2_cuda_module():
    global _BLOCK_W4A2_CUDA_MOD
    global _BLOCK_W4A2_CUDA_IMPORT_ERROR

    local_binary = _block_w4a2_local_binary_path()
    existing = sys.modules.get(_BLOCK_W4A2_CUDA_MODULE_NAME)
    fallback_existing = sys.modules.get(_BLOCK_W4A2_CUDA_FALLBACK_MODULE_NAME)
    if existing is None and fallback_existing is not None:
        existing = fallback_existing
        sys.modules[_BLOCK_W4A2_CUDA_MODULE_NAME] = fallback_existing

    if existing is not None:
        existing_path = getattr(existing, "__file__", None)
        if existing_path is None:
            _BLOCK_W4A2_CUDA_MOD = existing
            _BLOCK_W4A2_CUDA_IMPORT_ERROR = None
            sys.modules[_BLOCK_W4A2_CUDA_FALLBACK_MODULE_NAME] = existing
            return existing

    if _BLOCK_W4A2_CUDA_MOD is not None:
        cached_path = getattr(_BLOCK_W4A2_CUDA_MOD, "__file__", None)
        if local_binary is None or cached_path is None or Path(cached_path).resolve() == local_binary:
            sys.modules[_BLOCK_W4A2_CUDA_MODULE_NAME] = _BLOCK_W4A2_CUDA_MOD
            sys.modules[_BLOCK_W4A2_CUDA_FALLBACK_MODULE_NAME] = _BLOCK_W4A2_CUDA_MOD
            return _BLOCK_W4A2_CUDA_MOD

    if _BLOCK_W4A2_CUDA_IMPORT_ERROR is not None:
        raise _BLOCK_W4A2_CUDA_IMPORT_ERROR

    if existing is not None:
        existing_path = getattr(existing, "__file__", None)
        if local_binary is None or existing_path is None or Path(existing_path).resolve() == local_binary:
            _BLOCK_W4A2_CUDA_MOD = existing
            _BLOCK_W4A2_CUDA_IMPORT_ERROR = None
            sys.modules[_BLOCK_W4A2_CUDA_FALLBACK_MODULE_NAME] = existing
            return existing

    try:
        first_exc = None
        mod = None
        if local_binary is not None:
            try:
                local_module_name = (
                    _BLOCK_W4A2_CUDA_FALLBACK_MODULE_NAME
                    if local_binary.name.startswith(_BLOCK_W4A2_CUDA_FALLBACK_MODULE_NAME)
                    else _BLOCK_W4A2_CUDA_MODULE_NAME
                )
                spec = importlib.util.spec_from_file_location(
                    local_module_name,
                    str(local_binary),
                )
                if spec is None or spec.loader is None:
                    raise ImportError(f"Unable to create module spec for {local_binary}.")
                mod = importlib.util.module_from_spec(spec)
                sys.modules[local_module_name] = mod
                sys.modules[_BLOCK_W4A2_CUDA_MODULE_NAME] = mod
                sys.modules[_BLOCK_W4A2_CUDA_FALLBACK_MODULE_NAME] = mod
                spec.loader.exec_module(mod)
            except Exception as exc:
                first_exc = exc
                sys.modules.pop(_BLOCK_W4A2_CUDA_MODULE_NAME, None)
                sys.modules.pop(_BLOCK_W4A2_CUDA_FALLBACK_MODULE_NAME, None)
                mod = None

        if mod is None:
            try:
                try:
                    import _block_w4a2_cuda as mod  # type: ignore[import-not-found]
                except Exception:
                    import _block_rescue_w4a2_cuda as mod  # type: ignore[import-not-found]
            except Exception as exc:
                if first_exc is not None:
                    raise RuntimeError(
                        "Failed to import repo-local block_w4a2 CUDA extension and "
                        f"fallback import also failed. local_error={first_exc!r}, "
                        f"fallback_error={exc!r}"
                    ) from exc
                raise
    except Exception as exc:
        _BLOCK_W4A2_CUDA_IMPORT_ERROR = exc
        raise

    _BLOCK_W4A2_CUDA_MOD = mod
    sys.modules[_BLOCK_W4A2_CUDA_MODULE_NAME] = mod
    sys.modules[_BLOCK_W4A2_CUDA_FALLBACK_MODULE_NAME] = mod
    return mod


def load_block_w4a2_cuda_module():
    return _load_block_w4a2_cuda_module()


def build_reordered_ds_int4_descriptor(
    *,
    q_packed: torch.Tensor,
    q_scale: torch.Tensor,
    q_min: torch.Tensor,
    qsum: torch.Tensor,
    num_key_value_heads: int,
    head_dim: int,
    group_size: int,
):
    """Reorder a DeepSpeed asymmetric INT4 descriptor for head-major score kernels.

    Layout:
      q_packed_reordered: [num_kv_heads, num_groups, group_size / 2, head_dim]
      q_scale_reordered:  [num_kv_heads, num_groups, head_dim]
      q_min_reordered:    [num_kv_heads, num_groups, head_dim]
      qsum_reordered:     [num_kv_heads, num_groups, head_dim]
    """
    if any(t is None for t in (q_packed, q_scale, q_min, qsum)):
        return None

    num_key_value_heads = int(num_key_value_heads)
    head_dim = int(head_dim)
    group_size = int(group_size)
    if num_key_value_heads <= 0 or head_dim <= 0 or group_size <= 0:
        return None

    out_dim = num_key_value_heads * head_dim
    if q_packed.dim() != 2 or q_scale.dim() != 2 or q_min.dim() != 2 or qsum.dim() != 2:
        return None
    if int(q_packed.size(0)) != out_dim:
        return None
    if int(q_scale.size(0)) != out_dim or int(q_min.size(0)) != out_dim or int(qsum.size(0)) != out_dim:
        return None

    num_groups = int(q_scale.size(1))
    if num_groups <= 0:
        return None
    if int(q_min.size(1)) != num_groups or int(qsum.size(1)) != num_groups:
        return None

    group_bytes = group_size // 2
    if group_bytes <= 0 or int(q_packed.size(1)) != num_groups * group_bytes:
        return None

    return (
        q_packed.contiguous().view(num_key_value_heads, head_dim, num_groups, group_bytes).permute(0, 2, 3, 1).contiguous(),
        q_scale.contiguous().view(num_key_value_heads, head_dim, num_groups).permute(0, 2, 1).contiguous(),
        q_min.contiguous().view(num_key_value_heads, head_dim, num_groups).permute(0, 2, 1).contiguous(),
        qsum.contiguous().view(num_key_value_heads, head_dim, num_groups).permute(0, 2, 1).contiguous(),
    )


def _chunk_cache_identity(chunk) -> Tuple[Any, ...]:
    payload = getattr(chunk, "payload", None)
    payload_numel = int(payload.numel()) if isinstance(payload, torch.Tensor) else -1
    payload_dtype = str(payload.dtype) if isinstance(payload, torch.Tensor) else "na"
    return (
        int(getattr(chunk, "token_start", 0)),
        int(getattr(chunk, "token_len", 0)),
        int(getattr(chunk, "actual_bytes", payload_numel)),
        int(getattr(chunk, "global_block_id", 0)),
        int(getattr(chunk, "source_layer_idx", -1) if getattr(chunk, "source_layer_idx", None) is not None else -1),
        int(getattr(chunk, "requested_layer_idx", -1) if getattr(chunk, "requested_layer_idx", None) is not None else -1),
        str(getattr(chunk, "chunk_kind", "encoded")),
        payload_numel,
        payload_dtype,
    )


def build_block_w4a2_batch_cache_signature(
    *,
    compressed_past,
    batch_idx: int,
    device,
    cache_epoch: int = 0,
    rescue_k: int = BLOCK_W4A2_RESCUE_K,
    token_block_size: int = BLOCK_W4A2_TOKEN_BLOCK_SIZE,
    dim_block_size: int = BLOCK_W4A2_DIM_BLOCK_SIZE,
) -> Optional[BlockW4A2BatchCacheSignature]:
    if compressed_past is None:
        return None
    if str(getattr(compressed_past, "codec_name", "")) != BLOCK_W4A2_CODEC_NAME:
        return None

    chunks_by_batch = getattr(compressed_past, "chunks_by_batch", None)
    if chunks_by_batch is None or batch_idx < 0 or batch_idx >= len(chunks_by_batch):
        return None

    batch_chunks = chunks_by_batch[batch_idx]
    if not batch_chunks:
        return None

    device_obj = torch.device(device)
    device_type = str(device_obj.type)
    device_index = int(device_obj.index) if device_obj.index is not None else -1
    chunk_identities = tuple(_chunk_cache_identity(chunk) for chunk in batch_chunks)
    return BlockW4A2BatchCacheSignature(
        cache_epoch=int(cache_epoch),
        batch_idx=int(batch_idx),
        device_type=device_type,
        device_index=device_index,
        codec_name=str(getattr(compressed_past, "codec_name", "")),
        layer_idx=int(getattr(compressed_past, "layer_idx", -1)),
        hidden_dim=int(getattr(compressed_past, "hidden_dim", 0)),
        chunk_tokens=int(getattr(compressed_past, "block_size", 0)),
        group_size=int(getattr(compressed_past, "group_size", 0) or 0),
        outlier_k=int(getattr(compressed_past, "outlier_k", 0) or 0),
        token_block_size=int(token_block_size),
        dim_block_size=int(dim_block_size),
        rescue_k=int(rescue_k),
        num_chunks=len(chunk_identities),
        chunk_identities=chunk_identities,
    )


def _ordinals_from_mask(mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    flat_mask = mask.reshape(-1)
    int4_positions = torch.nonzero(flat_mask, as_tuple=False).flatten()
    int2_positions = torch.nonzero(~flat_mask, as_tuple=False).flatten()

    int4_ordinal = torch.full(
        (flat_mask.numel(),),
        -1,
        dtype=torch.int32,
        device=mask.device,
    )
    int2_ordinal = torch.full_like(int4_ordinal, -1)

    if int4_positions.numel() > 0:
        int4_ordinal[int4_positions] = torch.arange(
            int(int4_positions.numel()),
            device=mask.device,
            dtype=torch.int32,
        )
    if int2_positions.numel() > 0:
        int2_ordinal[int2_positions] = torch.arange(
            int(int2_positions.numel()),
            device=mask.device,
            dtype=torch.int32,
        )

    return (
        int4_ordinal.view_as(mask).contiguous(),
        int2_ordinal.view_as(mask).contiguous(),
        int(int4_positions.numel()),
        int(int2_positions.numel()),
    )


def _align_up(value: int, alignment: int) -> int:
    return ((int(value) + int(alignment) - 1) // int(alignment)) * int(alignment)


def _block_mask_packed_nbytes(num_blocks: int) -> int:
    return (int(num_blocks) + 7) // 8


def _unpack_block_mask_1bit(mask_packed: torch.Tensor, num_blocks: int) -> torch.Tensor:
    num_blocks = int(num_blocks)
    if num_blocks == 0:
        return torch.empty((0,), dtype=torch.uint8, device=mask_packed.device)

    bit_offsets = torch.arange(8, device=mask_packed.device, dtype=torch.int16).view(1, 8)
    unpacked = ((mask_packed.reshape(-1).to(torch.int16).unsqueeze(1) >> bit_offsets) & 0x01).reshape(-1)
    return unpacked[:num_blocks].to(torch.uint8).contiguous()


def _payload_offset_dtype(total_bytes: int) -> torch.dtype:
    return torch.int32 if int(total_bytes) < (1 << 31) else torch.int64


def _chunk_payload_arena_owner_key(chunk) -> Optional[Any]:
    for field_name in ("payload_owner_key", "payload_arena_owner_key", "owner_key"):
        value = getattr(chunk, field_name, None)
        if value is not None:
            return value
    return None


def _build_block_w4a2_payload_arena(
    *,
    batch_chunks: List,
    descriptors: List[BlockW4A2ChunkDescriptor],
    device,
    alignment: int = BLOCK_W4A2_PAYLOAD_ALIGNMENT,
) -> BlockW4A2PayloadArena:
    if len(batch_chunks) != len(descriptors):
        raise RuntimeError("[BlockW4A2] batch chunk count and descriptor count must match.")

    device_obj = torch.device(device)
    first_arena = getattr(batch_chunks[0], "payload_arena", None)
    first_owner_key = _chunk_payload_arena_owner_key(batch_chunks[0])
    can_reuse_canonical_arena = (
        isinstance(first_arena, torch.Tensor)
        and first_arena.device == device_obj
        and first_arena.dtype == torch.uint8
        and first_arena.dim() == 1
        and first_arena.is_contiguous()
    )

    if can_reuse_canonical_arena:
        offsets_list = []
        lengths_list = []
        for chunk, desc in zip(batch_chunks, descriptors):
            chunk_arena = getattr(chunk, "payload_arena", None)
            chunk_offset = getattr(chunk, "payload_offset", None)
            if (
                not isinstance(chunk_arena, torch.Tensor)
                or chunk_arena is not first_arena
                or chunk_offset is None
                or _chunk_payload_arena_owner_key(chunk) != first_owner_key
            ):
                can_reuse_canonical_arena = False
                break
            chunk_offset = int(chunk_offset)
            chunk_length = int(desc.actual_bytes)
            if chunk_offset < 0 or chunk_offset + chunk_length > int(first_arena.numel()):
                can_reuse_canonical_arena = False
                break
            offsets_list.append(chunk_offset)
            lengths_list.append(chunk_length)

        if can_reuse_canonical_arena:
            offset_dtype = _payload_offset_dtype(int(first_arena.numel()))
            chunk_offsets = torch.tensor(offsets_list, device=device_obj, dtype=offset_dtype).contiguous()
            chunk_lengths = torch.tensor(lengths_list, device=device_obj, dtype=torch.int32).contiguous()
            return BlockW4A2PayloadArena(
                arena=first_arena,
                chunk_offsets=chunk_offsets,
                chunk_lengths=chunk_lengths,
                device=first_arena.device,
                total_bytes=int(first_arena.numel()),
                alignment=int(alignment),
                owner_key=first_owner_key,
                metadata_payload_copy_live_bytes=0,
                duplicate_payload_copy_count=0,
                is_canonical=True,
            )

    offsets_list = []
    total_bytes = 0
    for desc in descriptors:
        total_bytes = _align_up(total_bytes, alignment)
        offsets_list.append(total_bytes)
        total_bytes += int(desc.actual_bytes)

    arena = torch.empty((total_bytes,), device=device_obj, dtype=torch.uint8)
    for offset, desc in zip(offsets_list, descriptors):
        arena[offset : offset + int(desc.actual_bytes)].copy_(
            desc.payload[: desc.actual_bytes],
            non_blocking=True,
        )

    offset_dtype = _payload_offset_dtype(total_bytes)
    chunk_offsets = torch.tensor(offsets_list, device=device_obj, dtype=offset_dtype).contiguous()
    chunk_lengths = torch.tensor(
        [int(desc.actual_bytes) for desc in descriptors],
        device=device_obj,
        dtype=torch.int32,
    ).contiguous()
    return BlockW4A2PayloadArena(
        arena=arena.contiguous(),
        chunk_offsets=chunk_offsets,
        chunk_lengths=chunk_lengths,
        device=arena.device,
        total_bytes=int(total_bytes),
        alignment=int(alignment),
        owner_key=None,
        metadata_payload_copy_live_bytes=int(total_bytes),
        duplicate_payload_copy_count=len(descriptors),
        is_canonical=False,
    )


def assert_block_w4a2_compact_native_tile_metadata_invariants(metadata: Optional[BlockW4A2CompactNativeTileMetadata]) -> None:
    if metadata is None:
        return
    for field_name in _BLOCK_W4A2_COMPACT_NATIVE_TILE_FORBIDDEN_FIELDS:
        if getattr(metadata, field_name, None) is not None:
            raise RuntimeError(
                f"[BlockW4A2] compact-native-tile metadata must not retain legacy field {field_name!r}."
            )
    if metadata.payload_arena is None:
        raise RuntimeError("[BlockW4A2] compact-native-tile metadata requires a payload arena tensor reference.")


def _block_w4a2_descriptor_tensor_values(metadata: Any) -> Tuple[torch.Tensor, ...]:
    return (
        metadata.payload_offsets,
        metadata.payload_lengths,
        metadata.token_starts,
        metadata.token_lens,
        metadata.token_chunk_indices,
        metadata.token_local_indices,
        metadata.rescue_indices_offsets,
        metadata.rescue_values_offsets,
        metadata.base_payload_offsets,
        metadata.int4_block_mask_offsets,
        metadata.int4_scale_offsets,
        metadata.int4_min_offsets,
        metadata.int4_payload_offsets,
        metadata.int2_scale_offsets,
        metadata.int2_min_offsets,
        metadata.int2_payload_offsets,
        metadata.num_int4_blocks,
        metadata.num_int2_blocks,
        metadata.int4_block_ordinals,
        metadata.int2_block_ordinals,
        metadata.seq_block_chunk_indices,
        metadata.seq_block_local_block_indices,
    )


def block_w4a2_descriptor_metadata_nbytes(
    metadata: Optional[Any],
) -> int:
    if metadata is None:
        return 0
    payload_arena = getattr(metadata, "payload_arena", None)
    arena_tensor = getattr(payload_arena, "arena", payload_arena)
    seen_tensor_ids = set()
    if isinstance(arena_tensor, torch.Tensor):
        seen_tensor_ids.add(id(arena_tensor))
    total = 0
    for value in _block_w4a2_descriptor_tensor_values(metadata):
        if isinstance(value, torch.Tensor) and id(value) not in seen_tensor_ids:
            total += int(value.numel()) * int(value.element_size())
            seen_tensor_ids.add(id(value))
    return int(total)


def build_block_w4a2_compact_native_tile_metadata(
    metadata: BlockW4A2BatchMetadata,
) -> BlockW4A2CompactNativeTileMetadata:
    compact_metadata = BlockW4A2CompactNativeTileMetadata(
        payload_arena=metadata.payload_view.arena,
        payload_offsets=metadata.payload_offsets,
        payload_lengths=metadata.payload_lengths,
        token_starts=metadata.token_starts,
        token_lens=metadata.token_lens,
        token_chunk_indices=metadata.token_chunk_indices,
        token_local_indices=metadata.token_local_indices,
        rescue_indices_offsets=metadata.rescue_indices_offsets,
        rescue_values_offsets=metadata.rescue_values_offsets,
        base_payload_offsets=metadata.base_payload_offsets,
        int4_block_mask_offsets=metadata.int4_block_mask_offsets,
        int4_scale_offsets=metadata.int4_scale_offsets,
        int4_min_offsets=metadata.int4_min_offsets,
        int4_payload_offsets=metadata.int4_payload_offsets,
        int2_scale_offsets=metadata.int2_scale_offsets,
        int2_min_offsets=metadata.int2_min_offsets,
        int2_payload_offsets=metadata.int2_payload_offsets,
        num_int4_blocks=metadata.num_int4_blocks,
        num_int2_blocks=metadata.num_int2_blocks,
        int4_block_ordinals=metadata.int4_block_ordinals,
        int2_block_ordinals=metadata.int2_block_ordinals,
        encoded_len=int(metadata.encoded_len),
        chunk_tokens=int(metadata.chunk_tokens),
        hidden_dim=int(metadata.hidden_dim),
        outlier_k=int(metadata.outlier_k),
        token_block_size=int(metadata.token_block_size),
        dim_block_size=int(metadata.dim_block_size),
        rescue_k=int(metadata.rescue_k),
        num_token_blocks=int(metadata.num_token_blocks),
        num_dim_blocks=int(metadata.num_dim_blocks),
        seq_token_blocks=int(metadata.seq_token_blocks),
        seq_block_chunk_indices=metadata.seq_block_chunk_indices,
        seq_block_local_block_indices=metadata.seq_block_local_block_indices,
        payload_owner_key=getattr(metadata.payload_arena, "owner_key", None),
    )
    compact_metadata.descriptor_live_bytes = block_w4a2_descriptor_metadata_nbytes(compact_metadata)
    assert_block_w4a2_compact_native_tile_metadata_invariants(compact_metadata)
    return compact_metadata


def estimate_block_w4a2_chunk_payload_bytes(
    *,
    chunk_tokens: int,
    hidden_dim: int,
    token_block_size: int,
    dim_block_size: int,
    hot_blocks_per_token_block: int,
    rescue_k: int,
    token_len: Optional[int] = None,
) -> int:
    """Estimate the exact compact payload bytes for the current BlockW4A2 codec.

    The current encoder only supports compact encoding for full ``chunk_tokens``
    blocks. Partial tails remain in the active FP16 block until they accumulate to a
    full chunk, so exact arena sizing must fail fast if a partial compact chunk is
    requested here.
    """
    chunk_tokens = int(chunk_tokens)
    hidden_dim = int(hidden_dim)
    token_block_size = int(token_block_size)
    dim_block_size = int(dim_block_size)
    hot_blocks_per_token_block = int(hot_blocks_per_token_block)
    rescue_k = int(rescue_k)
    if token_len is not None:
        token_len = int(token_len)

    if chunk_tokens <= 0:
        raise ValueError(f"[BlockW4A2] chunk_tokens must be > 0, got {chunk_tokens}.")
    if hidden_dim <= 0:
        raise ValueError(f"[BlockW4A2] hidden_dim must be > 0, got {hidden_dim}.")
    if token_block_size <= 0:
        raise ValueError(f"[BlockW4A2] token_block_size must be > 0, got {token_block_size}.")
    if dim_block_size <= 0:
        raise ValueError(f"[BlockW4A2] dim_block_size must be > 0, got {dim_block_size}.")
    if chunk_tokens % token_block_size != 0:
        raise ValueError(
            f"[BlockW4A2] chunk_tokens={chunk_tokens} must be divisible by token_block_size={token_block_size}."
        )
    if hidden_dim % dim_block_size != 0:
        raise ValueError(
            f"[BlockW4A2] hidden_dim={hidden_dim} must be divisible by dim_block_size={dim_block_size}."
        )
    if rescue_k <= 0:
        raise ValueError(f"[BlockW4A2] rescue_k must be > 0, got {rescue_k}.")
    if hot_blocks_per_token_block < 0:
        raise ValueError(
            f"[BlockW4A2] hot_blocks_per_token_block must be >= 0, got {hot_blocks_per_token_block}."
        )
    if token_len is not None and not (0 < token_len <= chunk_tokens):
        raise ValueError(
            f"[BlockW4A2] token_len must be within (0, chunk_tokens], got token_len={token_len}, chunk_tokens={chunk_tokens}."
        )
    if token_len is not None and token_len != chunk_tokens:
        raise ValueError(
            "[BlockW4A2] exact compact payload estimation currently only supports full encoded chunks: "
            f"token_len={token_len}, chunk_tokens={chunk_tokens}. Partial tails stay outside the compact payload arena "
            "until they fill a full chunk."
        )
    if token_block_size != BLOCK_W4A2_TOKEN_BLOCK_SIZE:
        raise ValueError(
            "[BlockW4A2] exact compact payload estimation currently only supports token_block_size=64 for the "
            f"inner64 rescue codec layout, got token_block_size={token_block_size}."
        )
    if dim_block_size != BLOCK_W4A2_DIM_BLOCK_SIZE:
        raise ValueError(
            "[BlockW4A2] exact compact payload estimation currently only supports dim_block_size=64 for the "
            f"inner64 rescue codec layout, got dim_block_size={dim_block_size}."
        )

    num_token_blocks = chunk_tokens // token_block_size
    num_dim_blocks = hidden_dim // dim_block_size
    if hot_blocks_per_token_block > num_dim_blocks:
        raise ValueError(
            "[BlockW4A2] hot_blocks_per_token_block cannot exceed the number of dim blocks: "
            f"hot_blocks_per_token_block={hot_blocks_per_token_block}, num_dim_blocks={num_dim_blocks}."
        )

    num_total_blocks = num_token_blocks * num_dim_blocks
    num_hot_blocks = num_token_blocks * hot_blocks_per_token_block
    num_cold_blocks = num_total_blocks - num_hot_blocks

    rescue_indices_bytes = chunk_tokens * rescue_k * 2
    rescue_values_bytes = chunk_tokens * rescue_k * 2
    int4_mask_bytes = _block_mask_packed_nbytes(num_total_blocks)
    int4_scale_bytes = num_hot_blocks * token_block_size * 2
    int4_min_bytes = num_hot_blocks * token_block_size * 2
    int4_payload_bytes = num_hot_blocks * token_block_size * dim_block_size // 2
    int2_scale_bytes = num_cold_blocks * token_block_size * 2
    int2_min_bytes = num_cold_blocks * token_block_size * 2
    int2_payload_bytes = num_cold_blocks * token_block_size * dim_block_size // 4

    chunk_bytes = (
        rescue_indices_bytes
        + rescue_values_bytes
        + int4_mask_bytes
        + int4_scale_bytes
        + int4_min_bytes
        + int4_payload_bytes
        + int2_scale_bytes
        + int2_min_bytes
        + int2_payload_bytes
    )
    return int(chunk_bytes)


def build_block_w4a2_chunk_descriptor(
    *,
    payload: torch.Tensor,
    actual_bytes: int,
    hidden_dim: int,
    chunk_tokens: int,
    outlier_k: int,
    token_start: int,
    token_len: int,
    rescue_k: int = BLOCK_W4A2_RESCUE_K,
    token_block_size: int = BLOCK_W4A2_TOKEN_BLOCK_SIZE,
    dim_block_size: int = BLOCK_W4A2_DIM_BLOCK_SIZE,
) -> BlockW4A2ChunkDescriptor:
    if payload.dtype != torch.uint8:
        raise RuntimeError(
            f"[BlockW4A2] payload must be uint8, got {payload.dtype}."
        )
    if payload.dim() != 1:
        raise RuntimeError(
            f"[BlockW4A2] payload must be 1D, got shape {tuple(payload.shape)}."
        )
    if actual_bytes <= 0 or actual_bytes > int(payload.numel()):
        raise RuntimeError(
            "[BlockW4A2] actual_bytes must be within the payload extent: "
            f"actual_bytes={actual_bytes}, payload_numel={int(payload.numel())}."
        )
    if hidden_dim % dim_block_size != 0:
        raise RuntimeError(
            f"[BlockW4A2] hidden_dim={hidden_dim} must be divisible by dim_block_size={dim_block_size}."
        )
    if chunk_tokens % token_block_size != 0:
        raise RuntimeError(
            f"[BlockW4A2] chunk_tokens={chunk_tokens} must be divisible by token_block_size={token_block_size}."
        )
    if rescue_k <= 0:
        raise RuntimeError(f"[BlockW4A2] rescue_k must be > 0, got {rescue_k}.")

    num_token_blocks = chunk_tokens // token_block_size
    num_dim_blocks = hidden_dim // dim_block_size
    block_values = token_block_size * dim_block_size
    num_int4_inner_groups_per_block = block_values // 64
    num_int2_inner_groups_per_block = block_values // 64

    rescue_indices_bytes_len = chunk_tokens * rescue_k * 2
    rescue_values_bytes_len = chunk_tokens * rescue_k * 2
    base_payload_offset = rescue_indices_bytes_len + rescue_values_bytes_len
    num_total_blocks = num_token_blocks * num_dim_blocks
    mask_bytes_len = _block_mask_packed_nbytes(num_total_blocks)

    if actual_bytes < base_payload_offset + mask_bytes_len:
        raise RuntimeError(
            "[BlockW4A2] payload is too short for rescue + block mask sections: "
            f"actual_bytes={actual_bytes}, required>={base_payload_offset + mask_bytes_len}."
        )

    int4_block_mask_offset = base_payload_offset
    int4_block_mask = _unpack_block_mask_1bit(
        payload[int4_block_mask_offset : int4_block_mask_offset + mask_bytes_len],
        num_total_blocks,
    ).reshape(num_token_blocks, num_dim_blocks).to(torch.bool)
    int4_block_ordinal, int2_block_ordinal, num_int4_blocks, num_int2_blocks = _ordinals_from_mask(
        int4_block_mask
    )

    int4_scale_offset = int4_block_mask_offset + mask_bytes_len
    int4_min_offset = int4_scale_offset + (num_int4_blocks * num_int4_inner_groups_per_block * 2)
    int4_payload_offset = int4_min_offset + (num_int4_blocks * num_int4_inner_groups_per_block * 2)
    int2_scale_offset = int4_payload_offset + (num_int4_blocks * (block_values // 2))
    int2_min_offset = int2_scale_offset + (num_int2_blocks * num_int2_inner_groups_per_block * 2)
    int2_payload_offset = int2_min_offset + (num_int2_blocks * num_int2_inner_groups_per_block * 2)
    encoded_len = int2_payload_offset + (num_int2_blocks * (block_values // 4))

    if encoded_len != actual_bytes:
        raise RuntimeError(
            "[BlockW4A2] payload size mismatch after parsing descriptor: "
            f"parsed={encoded_len}, actual_bytes={actual_bytes}."
        )

    return BlockW4A2ChunkDescriptor(
        payload=payload,
        actual_bytes=int(actual_bytes),
        token_start=int(token_start),
        token_len=int(token_len),
        rescue_indices_offset=0,
        rescue_values_offset=int(rescue_indices_bytes_len),
        base_payload_offset=int(base_payload_offset),
        int4_block_mask_offset=int(int4_block_mask_offset),
        int4_scale_offset=int(int4_scale_offset),
        int4_min_offset=int(int4_min_offset),
        int4_payload_offset=int(int4_payload_offset),
        int2_scale_offset=int(int2_scale_offset),
        int2_min_offset=int(int2_min_offset),
        int2_payload_offset=int(int2_payload_offset),
        num_int4_blocks=int(num_int4_blocks),
        num_int2_blocks=int(num_int2_blocks),
        int4_block_ordinal=int4_block_ordinal,
        int2_block_ordinal=int2_block_ordinal,
        token_block_size=int(token_block_size),
        dim_block_size=int(dim_block_size),
        rescue_k=int(rescue_k),
        outlier_k=int(outlier_k),
        num_token_blocks=int(num_token_blocks),
        num_dim_blocks=int(num_dim_blocks),
        hidden_dim=int(hidden_dim),
    )


def build_block_w4a2_batch_metadata(
    *,
    batch_chunks: List,
    hidden_dim: int,
    chunk_tokens: int,
    outlier_k: int,
    device,
    rescue_k: int = BLOCK_W4A2_RESCUE_K,
    token_block_size: int = BLOCK_W4A2_TOKEN_BLOCK_SIZE,
    dim_block_size: int = BLOCK_W4A2_DIM_BLOCK_SIZE,
) -> Optional[BlockW4A2BatchMetadata]:
    if not batch_chunks:
        return None

    descriptors = []
    encoded_len = 0

    for chunk in batch_chunks:
        payload = chunk.payload
        if payload.device != device:
            payload = payload.to(device=device, non_blocking=True)
        payload = payload.contiguous()
        actual_bytes = int(getattr(chunk, "actual_bytes", payload.numel()))
        desc = build_block_w4a2_chunk_descriptor(
            payload=payload,
            actual_bytes=actual_bytes,
            hidden_dim=hidden_dim,
            chunk_tokens=chunk_tokens,
            outlier_k=outlier_k,
            token_start=int(chunk.token_start),
            token_len=int(chunk.token_len),
            rescue_k=rescue_k,
            token_block_size=token_block_size,
            dim_block_size=dim_block_size,
        )
        descriptors.append(desc)
        encoded_len = max(encoded_len, int(chunk.token_start) + int(chunk.token_len))

    if encoded_len <= 0:
        return None

    num_chunks = len(descriptors)
    num_token_blocks = descriptors[0].num_token_blocks
    num_dim_blocks = descriptors[0].num_dim_blocks
    seq_token_blocks = (encoded_len + token_block_size - 1) // token_block_size

    payload_arena = _build_block_w4a2_payload_arena(
        batch_chunks=batch_chunks,
        descriptors=descriptors,
        device=device,
        alignment=BLOCK_W4A2_PAYLOAD_ALIGNMENT,
    )
    payload_view = payload_arena.view()
    payload_offsets = payload_arena.chunk_offsets
    payload_lengths = torch.empty((num_chunks,), device=device, dtype=torch.int32)
    token_starts = torch.empty((num_chunks,), device=device, dtype=torch.int32)
    token_lens = torch.empty((num_chunks,), device=device, dtype=torch.int32)
    rescue_indices_offsets = torch.empty((num_chunks,), device=device, dtype=torch.int32)
    rescue_values_offsets = torch.empty((num_chunks,), device=device, dtype=torch.int32)
    base_payload_offsets = torch.empty((num_chunks,), device=device, dtype=torch.int32)
    int4_block_mask_offsets = torch.empty((num_chunks,), device=device, dtype=torch.int32)
    int4_scale_offsets = torch.empty((num_chunks,), device=device, dtype=torch.int32)
    int4_min_offsets = torch.empty((num_chunks,), device=device, dtype=torch.int32)
    int4_payload_offsets = torch.empty((num_chunks,), device=device, dtype=torch.int32)
    int2_scale_offsets = torch.empty((num_chunks,), device=device, dtype=torch.int32)
    int2_min_offsets = torch.empty((num_chunks,), device=device, dtype=torch.int32)
    int2_payload_offsets = torch.empty((num_chunks,), device=device, dtype=torch.int32)
    num_int4_blocks = torch.empty((num_chunks,), device=device, dtype=torch.int32)
    num_int2_blocks = torch.empty((num_chunks,), device=device, dtype=torch.int32)
    int4_block_ordinals = torch.empty(
        (num_chunks, num_token_blocks, num_dim_blocks),
        device=device,
        dtype=torch.int32,
    )
    int2_block_ordinals = torch.empty_like(int4_block_ordinals)
    token_chunk_indices = torch.full(
        (encoded_len,),
        -1,
        device=device,
        dtype=torch.int32,
    )
    token_local_indices = torch.full_like(token_chunk_indices, -1)
    seq_block_chunk_indices = torch.full(
        (seq_token_blocks,),
        -1,
        device=device,
        dtype=torch.int32,
    )
    seq_block_local_block_indices = torch.full_like(seq_block_chunk_indices, -1)

    for chunk_idx, desc in enumerate(descriptors):
        payload_lengths[chunk_idx] = int(desc.actual_bytes)
        token_starts[chunk_idx] = int(desc.token_start)
        token_lens[chunk_idx] = int(desc.token_len)
        rescue_indices_offsets[chunk_idx] = int(desc.rescue_indices_offset)
        rescue_values_offsets[chunk_idx] = int(desc.rescue_values_offset)
        base_payload_offsets[chunk_idx] = int(desc.base_payload_offset)
        int4_block_mask_offsets[chunk_idx] = int(desc.int4_block_mask_offset)
        int4_scale_offsets[chunk_idx] = int(desc.int4_scale_offset)
        int4_min_offsets[chunk_idx] = int(desc.int4_min_offset)
        int4_payload_offsets[chunk_idx] = int(desc.int4_payload_offset)
        int2_scale_offsets[chunk_idx] = int(desc.int2_scale_offset)
        int2_min_offsets[chunk_idx] = int(desc.int2_min_offset)
        int2_payload_offsets[chunk_idx] = int(desc.int2_payload_offset)
        num_int4_blocks[chunk_idx] = int(desc.num_int4_blocks)
        num_int2_blocks[chunk_idx] = int(desc.num_int2_blocks)
        int4_block_ordinals[chunk_idx].copy_(desc.int4_block_ordinal, non_blocking=True)
        int2_block_ordinals[chunk_idx].copy_(desc.int2_block_ordinal, non_blocking=True)

        start = int(desc.token_start)
        end = start + int(desc.token_len)
        token_chunk_indices[start:end] = int(chunk_idx)
        token_local_indices[start:end] = torch.arange(
            int(desc.token_len),
            device=device,
            dtype=torch.int32,
        )

        seq_block_start = start // token_block_size
        seq_block_end = (end + token_block_size - 1) // token_block_size
        for seq_block_idx in range(seq_block_start, seq_block_end):
            block_global_start = seq_block_idx * token_block_size
            local_block_start = max(block_global_start - start, 0)
            seq_block_chunk_indices[seq_block_idx] = int(chunk_idx)
            seq_block_local_block_indices[seq_block_idx] = int(local_block_start // token_block_size)

    if torch.any(token_chunk_indices < 0):
        missing = torch.nonzero(token_chunk_indices < 0, as_tuple=False).flatten().tolist()
        raise RuntimeError(
            "[BlockW4A2] encoded coverage has holes; chunks do not cover the full [0, encoded_len) range. "
            f"Missing token positions: {missing[:16]}"
        )
    if torch.any(seq_block_chunk_indices < 0):
        missing_blocks = torch.nonzero(seq_block_chunk_indices < 0, as_tuple=False).flatten().tolist()
        raise RuntimeError(
            "[BlockW4A2] encoded token-block coverage has holes for native staging. "
            f"Missing token blocks: {missing_blocks[:16]}"
        )

    metadata = BlockW4A2BatchMetadata(
        payload_arena=payload_arena,
        payload_view=payload_view,
        payload_offsets=payload_offsets.contiguous(),
        payload_lengths=payload_lengths.contiguous(),
        token_starts=token_starts.contiguous(),
        token_lens=token_lens.contiguous(),
        token_chunk_indices=token_chunk_indices.contiguous(),
        token_local_indices=token_local_indices.contiguous(),
        rescue_indices_offsets=rescue_indices_offsets.contiguous(),
        rescue_values_offsets=rescue_values_offsets.contiguous(),
        base_payload_offsets=base_payload_offsets.contiguous(),
        int4_block_mask_offsets=int4_block_mask_offsets.contiguous(),
        int4_scale_offsets=int4_scale_offsets.contiguous(),
        int4_min_offsets=int4_min_offsets.contiguous(),
        int4_payload_offsets=int4_payload_offsets.contiguous(),
        int2_scale_offsets=int2_scale_offsets.contiguous(),
        int2_min_offsets=int2_min_offsets.contiguous(),
        int2_payload_offsets=int2_payload_offsets.contiguous(),
        num_int4_blocks=num_int4_blocks.contiguous(),
        num_int2_blocks=num_int2_blocks.contiguous(),
        int4_block_ordinals=int4_block_ordinals.contiguous(),
        int2_block_ordinals=int2_block_ordinals.contiguous(),
        encoded_len=int(encoded_len),
        chunk_tokens=int(chunk_tokens),
        hidden_dim=int(hidden_dim),
        outlier_k=int(outlier_k),
        token_block_size=int(token_block_size),
        dim_block_size=int(dim_block_size),
        rescue_k=int(rescue_k),
        num_token_blocks=int(num_token_blocks),
        num_dim_blocks=int(num_dim_blocks),
        seq_token_blocks=int(seq_token_blocks),
        seq_block_chunk_indices=seq_block_chunk_indices.contiguous(),
        seq_block_local_block_indices=seq_block_local_block_indices.contiguous(),
        metadata_payload_copy_live_bytes=int(payload_arena.metadata_payload_copy_live_bytes),
        duplicate_payload_copy_count=int(payload_arena.duplicate_payload_copy_count),
    )
    metadata.compact_native_tile_metadata = build_block_w4a2_compact_native_tile_metadata(metadata)
    metadata.descriptor_live_bytes = int(metadata.compact_native_tile_metadata.descriptor_live_bytes)
    return metadata


def _block_w4a2_native_hot_k(metadata: BlockW4A2BatchMetadata) -> int:
    hot_k = 0
    for seq_block_idx in range(int(metadata.seq_token_blocks)):
        chunk_idx = int(metadata.seq_block_chunk_indices[seq_block_idx].item())
        local_block_idx = int(metadata.seq_block_local_block_indices[seq_block_idx].item())
        if chunk_idx < 0 or local_block_idx < 0:
            continue
        hot_count = int((metadata.int4_block_ordinals[chunk_idx, local_block_idx] >= 0).sum().item())
        hot_k = max(hot_k, hot_count)
    return hot_k


def block_w4a2_native_staging_nbytes(
    staging: Optional[BlockW4A2NativeStaging],
) -> int:
    if staging is None:
        return 0
    total = 0
    for tensor in (
        staging.cold_q2,
        staging.cold_scale,
        staging.cold_min,
        staging.hot_q4,
        staging.hot_scale,
        staging.hot_min,
        staging.hot_dim_block_ids,
        staging.hot_slot_by_dim_block,
        staging.hot_group_offsets,
        staging.hot_group_entries,
        staging.hot_active_dim_block_ids,
        staging.rescue_dims,
        staging.rescue_values,
    ):
        if isinstance(tensor, torch.Tensor):
            total += int(tensor.numel()) * int(tensor.element_size())
    return total


def ensure_block_w4a2_native_staging(
    metadata: Optional[BlockW4A2BatchMetadata],
) -> Optional[BlockW4A2NativeStaging]:
    if metadata is None:
        return None
    if metadata.native_staging is not None:
        return metadata.native_staging

    ext = load_block_w4a2_cuda_module()
    if not hasattr(ext, "build_weighted_hidden_native_staging"):
        raise RuntimeError(
            "[BlockW4A2] block-optimized backend requires build_weighted_hidden_native_staging "
            "in the CUDA extension."
        )

    hot_k = _block_w4a2_native_hot_k(metadata)
    (
        cold_q2,
        cold_scale,
        cold_min,
        hot_q4,
        hot_scale,
        hot_min,
        hot_dim_block_ids,
        hot_slot_by_dim_block,
        hot_group_offsets,
        hot_group_entries,
        hot_active_dim_block_ids,
        rescue_dims,
        rescue_values,
    ) = ext.build_weighted_hidden_native_staging(
        metadata.payload_view.arena,
        metadata.payload_offsets,
        metadata.payload_lengths,
        metadata.token_chunk_indices,
        metadata.token_local_indices,
        metadata.rescue_indices_offsets,
        metadata.rescue_values_offsets,
        metadata.int4_scale_offsets,
        metadata.int4_min_offsets,
        metadata.int4_payload_offsets,
        metadata.int2_scale_offsets,
        metadata.int2_min_offsets,
        metadata.int2_payload_offsets,
        metadata.int4_block_ordinals,
        metadata.int2_block_ordinals,
        metadata.seq_block_chunk_indices,
        metadata.seq_block_local_block_indices,
        int(metadata.hidden_dim),
        int(metadata.chunk_tokens),
        int(metadata.encoded_len),
        int(metadata.rescue_k),
        int(hot_k),
    )
    metadata.native_staging = BlockW4A2NativeStaging(
        cold_q2=cold_q2,
        cold_scale=cold_scale,
        cold_min=cold_min,
        hot_q4=hot_q4,
        hot_scale=hot_scale,
        hot_min=hot_min,
        hot_dim_block_ids=hot_dim_block_ids,
        hot_slot_by_dim_block=hot_slot_by_dim_block,
        hot_group_offsets=hot_group_offsets,
        hot_group_entries=hot_group_entries,
        hot_active_dim_block_ids=hot_active_dim_block_ids,
        rescue_dims=rescue_dims,
        rescue_values=rescue_values,
        hot_k=int(hot_k),
        seq_token_blocks=int(metadata.seq_token_blocks),
        num_dim_blocks=int(metadata.num_dim_blocks),
        rescue_k=int(metadata.rescue_k),
    )
    return metadata.native_staging


def hot_int4_integer_dot_debug_enabled() -> bool:
    return os.environ.get("HS_BLOCK_W4A2_HOT_INT4_INTEGER_DOT_DEBUG", "0") == "1"


def _hot_int4_integer_dot_debug_float_env(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return float(default)


def _hot_int4_integer_dot_debug_int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return int(default)


def _unpack_debug_uint4_even_high_odd_low(packed: torch.Tensor) -> torch.Tensor:
    if packed.dtype != torch.uint8:
        raise TypeError(f"packed q4 tensors must be uint8, got {packed.dtype}.")
    if packed.dim() != 2:
        raise ValueError(f"packed q4 tensors must be [N, 32], got shape={tuple(packed.shape)}.")
    q = torch.empty((packed.size(0), packed.size(1) * 2), device=packed.device, dtype=torch.uint8)
    q[:, 0::2] = (packed >> 4) & 0x0F
    q[:, 1::2] = packed & 0x0F
    return q.contiguous()


def _debug_quantile(values: torch.Tensor, q: float) -> float:
    if values.numel() == 0:
        return 0.0
    return float(torch.quantile(values.float(), float(q)).item())


def debug_hot_int4_integer_dot_compare_packed_groups(
    *,
    hidden_packed: torch.Tensor,
    hidden_stored_scale: torch.Tensor,
    hidden_min: torch.Tensor,
    weight_packed: torch.Tensor,
    weight_stored_scale: torch.Tensor,
    weight_min: torch.Tensor,
    atol: Optional[float] = None,
    rtol: Optional[float] = None,
    metadata: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Compare integer-dot correction against explicit dequant for K=64 q4 groups.

    This is a debug-only checker. It does not call or modify production score
    kernels and does not include cold INT2, rescue, RoPE, softmax, or value path.
    """
    if hidden_packed.dim() != 2 or weight_packed.dim() != 2:
        raise ValueError("hidden_packed and weight_packed must be [N, 32].")
    if int(hidden_packed.size(1)) != 32 or int(weight_packed.size(1)) != 32:
        raise ValueError("Phase 3 debug checker is scoped to K=64 packed q4 groups.")
    if int(hidden_packed.size(0)) != int(weight_packed.size(0)):
        raise ValueError("hidden and weight packed group counts must match.")

    n = int(hidden_packed.size(0))
    if n == 0:
        return {
            "performed": True,
            "passed": True,
            "compared_count": 0,
            "max_abs_error": 0.0,
            "mean_abs_error": 0.0,
            "p95_abs_error": 0.0,
            "p99_abs_error": 0.0,
            "max_relative_error": 0.0,
            "mean_relative_error": 0.0,
            "worst_index": -1,
            "metadata": metadata or {},
        }

    atol = _hot_int4_integer_dot_debug_float_env(
        "HS_BLOCK_W4A2_HOT_INT4_INTEGER_DOT_DEBUG_ATOL",
        1e-3,
    ) if atol is None else float(atol)
    rtol = _hot_int4_integer_dot_debug_float_env(
        "HS_BLOCK_W4A2_HOT_INT4_INTEGER_DOT_DEBUG_RTOL",
        1e-3,
    ) if rtol is None else float(rtol)

    qh_u8 = _unpack_debug_uint4_even_high_odd_low(hidden_packed.contiguous())
    qw_u8 = _unpack_debug_uint4_even_high_odd_low(weight_packed.contiguous())
    qh_i32 = qh_u8.to(torch.int32)
    qw_i32 = qw_u8.to(torch.int32)
    int_dot = (qh_i32 * qw_i32).sum(dim=-1)
    qh_sum = qh_i32.sum(dim=-1)
    qw_sum = qw_i32.sum(dim=-1)

    hs = hidden_stored_scale.contiguous().view(-1).to(torch.float32)
    hm = hidden_min.contiguous().view(-1).to(torch.float32)
    ws = weight_stored_scale.contiguous().view(-1).to(torch.float32)
    wm = weight_min.contiguous().view(-1).to(torch.float32)
    if any(int(t.numel()) != n for t in (hs, hm, ws, wm)):
        raise ValueError("scale/min tensors must each have N elements.")

    sh = hs.reciprocal()
    sw = ws.reciprocal()
    correction = (
        sh * sw * int_dot.to(torch.float32)
        + sh * wm * qh_sum.to(torch.float32)
        + hm * sw * qw_sum.to(torch.float32)
        + hm * wm * 64.0
    )
    explicit = (
        (qh_u8.to(torch.float32) / hs.view(-1, 1) + hm.view(-1, 1))
        * (qw_u8.to(torch.float32) / ws.view(-1, 1) + wm.view(-1, 1))
    ).sum(dim=-1)

    abs_err = (correction - explicit).abs()
    rel_err = abs_err / torch.clamp(explicit.abs(), min=1e-6)
    passed = bool(torch.allclose(correction, explicit, atol=atol, rtol=rtol))
    worst_index = int(abs_err.argmax().item()) if int(abs_err.numel()) else -1
    worst: Dict[str, Any] = {}
    if worst_index >= 0:
        worst = {
            "index": worst_index,
            "correction": float(correction[worst_index].item()),
            "explicit": float(explicit[worst_index].item()),
            "abs_error": float(abs_err[worst_index].item()),
            "relative_error": float(rel_err[worst_index].item()),
            "hidden_stored_scale": float(hs[worst_index].item()),
            "hidden_min": float(hm[worst_index].item()),
            "weight_stored_scale": float(ws[worst_index].item()),
            "weight_min": float(wm[worst_index].item()),
            "int_dot": int(int_dot[worst_index].item()),
            "qh_sum": int(qh_sum[worst_index].item()),
            "qw_sum": int(qw_sum[worst_index].item()),
            "qh_first8": qh_u8[worst_index, :8].detach().cpu().tolist(),
            "qw_first8": qw_u8[worst_index, :8].detach().cpu().tolist(),
        }

    return {
        "performed": True,
        "passed": passed,
        "compared_count": n,
        "max_abs_error": float(abs_err.max().item()) if int(abs_err.numel()) else 0.0,
        "mean_abs_error": float(abs_err.mean().item()) if int(abs_err.numel()) else 0.0,
        "p95_abs_error": _debug_quantile(abs_err, 0.95),
        "p99_abs_error": _debug_quantile(abs_err, 0.99),
        "max_relative_error": float(rel_err.max().item()) if int(rel_err.numel()) else 0.0,
        "mean_relative_error": float(rel_err.mean().item()) if int(rel_err.numel()) else 0.0,
        "worst_index": worst_index,
        "worst": worst,
        "metadata": metadata or {},
        "atol": float(atol),
        "rtol": float(rtol),
    }


def maybe_debug_hot_int4_integer_dot_compare_packed_groups(
    *,
    hidden_packed: torch.Tensor,
    hidden_stored_scale: torch.Tensor,
    hidden_min: torch.Tensor,
    weight_packed: torch.Tensor,
    weight_stored_scale: torch.Tensor,
    weight_min: torch.Tensor,
    atol: Optional[float] = None,
    rtol: Optional[float] = None,
    metadata: Optional[Dict[str, torch.Tensor]] = None,
) -> Optional[Dict[str, Any]]:
    if not hot_int4_integer_dot_debug_enabled():
        return None
    return debug_hot_int4_integer_dot_compare_packed_groups(
        hidden_packed=hidden_packed,
        hidden_stored_scale=hidden_stored_scale,
        hidden_min=hidden_min,
        weight_packed=weight_packed,
        weight_stored_scale=weight_stored_scale,
        weight_min=weight_min,
        atol=atol,
        rtol=rtol,
        metadata=metadata,
    )


def _debug_gather_fp16_from_arena(arena: torch.Tensor, byte_offsets: torch.Tensor) -> torch.Tensor:
    return arena[byte_offsets].contiguous().view(torch.float16).contiguous()


def debug_block_w4a2_hot_int4_integer_dot_compare(
    *,
    metadata: BlockW4A2BatchMetadata,
    wk_q_packed_reordered: torch.Tensor,
    wk_scale_reordered: torch.Tensor,
    wk_min_reordered: torch.Tensor,
    layer_idx: int = -1,
    sample: Optional[int] = None,
    atol: Optional[float] = None,
    rtol: Optional[float] = None,
) -> Dict[str, Any]:
    """Sample hot BlockW4A2 q4 groups and matching W_K q4 descriptor groups.

    This checker is intentionally around score setup, not a replacement for the
    fused score kernel. It compares hot INT4 group dot products only.
    """
    if metadata is None:
        return {"performed": False, "reason": "metadata is None"}
    if int(metadata.dim_block_size) != 64 or int(metadata.token_block_size) != 64:
        return {
            "performed": False,
            "reason": (
                "debug checker only supports token_block_size=dim_block_size=64, "
                f"got token_block_size={metadata.token_block_size}, dim_block_size={metadata.dim_block_size}"
            ),
        }
    if wk_q_packed_reordered.dim() != 4 or int(wk_q_packed_reordered.size(2)) != 32:
        return {"performed": False, "reason": "wk_q_packed_reordered must be [num_kv_heads, num_groups, 32, head_dim]"}
    if wk_scale_reordered.shape[:2] != wk_q_packed_reordered.shape[:2]:
        return {"performed": False, "reason": "wk_scale_reordered shape does not match W_K descriptor"}
    if wk_min_reordered.shape[:2] != wk_q_packed_reordered.shape[:2]:
        return {"performed": False, "reason": "wk_min_reordered shape does not match W_K descriptor"}

    device = metadata.payload_view.arena.device
    hidden_dim_groups = int(metadata.hidden_dim) // 64
    if hidden_dim_groups <= 0 or int(wk_q_packed_reordered.size(1)) != hidden_dim_groups:
        return {
            "performed": False,
            "reason": (
                f"W_K num_groups mismatch: wk={int(wk_q_packed_reordered.size(1))}, "
                f"hidden={hidden_dim_groups}"
            ),
        }

    hot_blocks = torch.nonzero(metadata.int4_block_ordinals >= 0, as_tuple=False)
    if int(hot_blocks.numel()) == 0:
        return {"performed": False, "reason": "no hot INT4 blocks in metadata"}

    token_block_size = 64
    group_bytes = 32
    block_payload_bytes = token_block_size * 64 // 2
    total_groups = int(hot_blocks.size(0)) * token_block_size
    sample = _hot_int4_integer_dot_debug_int_env(
        "HS_BLOCK_W4A2_HOT_INT4_INTEGER_DOT_DEBUG_SAMPLE",
        1024,
    ) if sample is None else int(sample)
    sample = max(1, min(total_groups, int(sample)))

    if sample == total_groups:
        sample_linear = torch.arange(total_groups, device=device, dtype=torch.long)
    else:
        sample_linear = torch.linspace(0, total_groups - 1, steps=sample, device=device).round().to(torch.long)
    hot_block_indices = sample_linear // token_block_size
    token_offsets = sample_linear % token_block_size
    sampled_hot_blocks = hot_blocks[hot_block_indices]
    chunk_idx = sampled_hot_blocks[:, 0].to(torch.long)
    token_block_idx = sampled_hot_blocks[:, 1].to(torch.long)
    dim_group_idx = sampled_hot_blocks[:, 2].to(torch.long)
    hot_ordinal = metadata.int4_block_ordinals[chunk_idx, token_block_idx, dim_group_idx].to(torch.long)

    arena = metadata.payload_view.arena
    chunk_base = metadata.payload_offsets[chunk_idx].to(torch.long)
    int4_payload_base = chunk_base + metadata.int4_payload_offsets[chunk_idx].to(torch.long)
    hidden_group_base = int4_payload_base + hot_ordinal * block_payload_bytes + token_offsets * group_bytes
    byte_range = torch.arange(group_bytes, device=device, dtype=torch.long).view(1, group_bytes)
    hidden_packed = arena[hidden_group_base.view(-1, 1) + byte_range].contiguous()

    int4_scale_base = chunk_base + metadata.int4_scale_offsets[chunk_idx].to(torch.long)
    int4_min_base = chunk_base + metadata.int4_min_offsets[chunk_idx].to(torch.long)
    scale_byte_offsets = int4_scale_base + (hot_ordinal * token_block_size + token_offsets) * 2
    min_byte_offsets = int4_min_base + (hot_ordinal * token_block_size + token_offsets) * 2
    two_bytes = torch.arange(2, device=device, dtype=torch.long).view(1, 2)
    hidden_scale = _debug_gather_fp16_from_arena(arena, scale_byte_offsets.view(-1, 1) + two_bytes).view(-1, 1)
    hidden_min = _debug_gather_fp16_from_arena(arena, min_byte_offsets.view(-1, 1) + two_bytes).view(-1, 1)

    num_kv_heads = int(wk_q_packed_reordered.size(0))
    head_dim = int(wk_q_packed_reordered.size(3))
    flat_w_choice = sample_linear % max(1, num_kv_heads * head_dim)
    kv_head_idx = flat_w_choice // head_dim
    head_offset = flat_w_choice % head_dim
    weight_packed = wk_q_packed_reordered[kv_head_idx, dim_group_idx, :, head_offset].contiguous()
    weight_scale = wk_scale_reordered[kv_head_idx, dim_group_idx, head_offset].contiguous().view(-1, 1)
    weight_min = wk_min_reordered[kv_head_idx, dim_group_idx, head_offset].contiguous().view(-1, 1)

    source_metadata = {
        "layer_idx": torch.full((sample,), int(layer_idx), device=device, dtype=torch.int64),
        "chunk_idx": chunk_idx,
        "token_block_idx": token_block_idx,
        "token_offset": token_offsets,
        "dim_group_idx": dim_group_idx,
        "hot_ordinal": hot_ordinal,
        "kv_head_idx": kv_head_idx,
        "head_offset": head_offset,
        "total_hot_groups": torch.tensor([total_groups], device=device, dtype=torch.int64),
    }
    result = debug_hot_int4_integer_dot_compare_packed_groups(
        hidden_packed=hidden_packed,
        hidden_stored_scale=hidden_scale,
        hidden_min=hidden_min,
        weight_packed=weight_packed,
        weight_stored_scale=weight_scale,
        weight_min=weight_min,
        atol=atol,
        rtol=rtol,
        metadata=source_metadata,
    )
    result["comparison_target"] = "sampled hot INT4 hidden q4 group x matching reordered W_K q4 group"
    result["inside_production_score_kernel"] = False
    result["score_path_debug_checker"] = True
    return result


def format_hot_int4_integer_dot_debug_summary(result: Dict[str, Any]) -> str:
    if not result.get("performed", False):
        return f"[BlockW4A2HotInt4IntegerDotDebug] skipped: {result.get('reason', 'unknown')}"
    worst = result.get("worst", {}) or {}
    metadata = result.get("metadata", {}) or {}
    worst_index = int(result.get("worst_index", -1))

    def _meta_value(name: str) -> int:
        value = metadata.get(name)
        if not isinstance(value, torch.Tensor) or worst_index < 0 or value.numel() <= worst_index:
            return -1
        return int(value.detach().view(-1)[worst_index].item())

    return (
        "[BlockW4A2HotInt4IntegerDotDebug] "
        f"target={result.get('comparison_target', 'packed-group-dot')} "
        f"inside_score_kernel={int(bool(result.get('inside_production_score_kernel', False)))} "
        f"compared={int(result.get('compared_count', 0))} "
        f"max_abs={float(result.get('max_abs_error', 0.0)):.10e} "
        f"mean_abs={float(result.get('mean_abs_error', 0.0)):.10e} "
        f"p95_abs={float(result.get('p95_abs_error', 0.0)):.10e} "
        f"p99_abs={float(result.get('p99_abs_error', 0.0)):.10e} "
        f"max_rel={float(result.get('max_relative_error', 0.0)):.10e} "
        f"passed={int(bool(result.get('passed', False)))} "
        f"worst_index={worst_index} "
        f"layer={_meta_value('layer_idx')} "
        f"chunk={_meta_value('chunk_idx')} "
        f"token_offset={_meta_value('token_offset')} "
        f"dim_group={_meta_value('dim_group_idx')} "
        f"kv_head={_meta_value('kv_head_idx')} "
        f"head_offset={_meta_value('head_offset')} "
        f"worst_corr={float(worst.get('correction', 0.0)):.10e} "
        f"worst_ref={float(worst.get('explicit', 0.0)):.10e}"
    )




def hot_int4_integer_dot_tensor_ab_enabled() -> bool:
    return os.environ.get("HS_BLOCK_W4A2_HOT_INT4_INTEGER_DOT_TENSOR_AB", "0") == "1"


def hot_int4_integer_dot_tensor_ab_backend() -> str:
    backend = os.environ.get("HS_BLOCK_W4A2_HOT_INT4_INTEGER_DOT_TENSOR_AB_BACKEND", "torch")
    backend = str(backend).strip().lower()
    if backend not in ("torch", "cuda"):
        raise ValueError(
            "invalid HS_BLOCK_W4A2_HOT_INT4_INTEGER_DOT_TENSOR_AB_BACKEND="
            f"{backend!r}; expected 'torch' or 'cuda'."
        )
    return backend


def _debug_select_evenly_spaced_indices(length: int, limit: Optional[int], device: torch.device) -> torch.Tensor:
    length = int(length)
    if length <= 0:
        return torch.empty((0,), device=device, dtype=torch.long)
    if limit is None:
        limit = length
    limit = int(limit)
    if limit <= 0 or limit >= length:
        return torch.arange(length, device=device, dtype=torch.long)
    return torch.linspace(0, length - 1, steps=limit, device=device).round().to(torch.long)


def _debug_hot_group_counts_for_tokens(
    *,
    metadata: BlockW4A2BatchMetadata,
    token_indices_cpu: List[int],
    token_chunk_indices_cpu: List[int],
    token_local_indices_cpu: List[int],
    token_block_size: int,
) -> List[int]:
    counts: List[int] = []
    for token_slot, _token_idx_value in enumerate(token_indices_cpu):
        chunk_idx_value = int(token_chunk_indices_cpu[token_slot])
        if chunk_idx_value < 0:
            counts.append(0)
            continue
        local_token = int(token_local_indices_cpu[token_slot])
        token_block_idx = local_token // token_block_size
        if token_block_idx < 0 or token_block_idx >= int(metadata.int4_block_ordinals.size(1)):
            counts.append(0)
            continue
        counts.append(int((metadata.int4_block_ordinals[chunk_idx_value, token_block_idx] >= 0).sum().item()))
    return counts


def _debug_block_w4a2_hot_int4_integer_dot_tensor_b_torch(
    *,
    metadata: BlockW4A2BatchMetadata,
    q: torch.Tensor,
    wk_q_packed_reordered: torch.Tensor,
    wk_scale_reordered: torch.Tensor,
    wk_min_reordered: torch.Tensor,
    head_indices: torch.Tensor,
    token_indices: torch.Tensor,
    token_indices_cpu: List[int],
    head_indices_cpu: List[int],
    token_chunk_indices_cpu: List[int],
    token_local_indices_cpu: List[int],
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> torch.Tensor:
    device = metadata.payload_view.arena.device
    hot_scores_b_sample = torch.zeros(
        (int(head_indices.numel()), int(token_indices.numel())),
        dtype=torch.float32,
        device=device,
    )
    q_f32 = q.to(device=device, dtype=torch.float32).contiguous()
    arena = metadata.payload_view.arena
    token_block_size = 64
    group_bytes = 32
    block_payload_bytes = token_block_size * 64 // 2
    byte_range = torch.arange(group_bytes, device=device, dtype=torch.long).view(1, group_bytes)
    fp16_byte_range = torch.arange(2, device=device, dtype=torch.long).view(1, 2)
    num_key_value_groups = num_heads // num_kv_heads

    for token_slot, _token_idx_value in enumerate(token_indices_cpu):
        chunk_idx_value = int(token_chunk_indices_cpu[token_slot])
        if chunk_idx_value < 0:
            continue
        local_token = int(token_local_indices_cpu[token_slot])
        token_block_idx = local_token // token_block_size
        token_offset = local_token % token_block_size
        if token_block_idx < 0 or token_block_idx >= int(metadata.int4_block_ordinals.size(1)):
            continue

        hot_ordinals_row = metadata.int4_block_ordinals[chunk_idx_value, token_block_idx]
        dim_group_idx = torch.nonzero(hot_ordinals_row >= 0, as_tuple=False).view(-1).to(torch.long)
        hot_group_count = int(dim_group_idx.numel())
        if hot_group_count == 0:
            continue

        hot_ordinal = hot_ordinals_row.index_select(0, dim_group_idx).to(torch.long)
        chunk_base = metadata.payload_offsets[chunk_idx_value].to(torch.long)
        int4_payload_base = chunk_base + metadata.int4_payload_offsets[chunk_idx_value].to(torch.long)
        hidden_group_base = int4_payload_base + hot_ordinal * block_payload_bytes + token_offset * group_bytes
        hidden_packed = arena[hidden_group_base.view(-1, 1) + byte_range].contiguous()

        int4_scale_base = chunk_base + metadata.int4_scale_offsets[chunk_idx_value].to(torch.long)
        int4_min_base = chunk_base + metadata.int4_min_offsets[chunk_idx_value].to(torch.long)
        scale_byte_offsets = int4_scale_base + (hot_ordinal * token_block_size + token_offset) * 2
        min_byte_offsets = int4_min_base + (hot_ordinal * token_block_size + token_offset) * 2
        hidden_scale = _debug_gather_fp16_from_arena(arena, scale_byte_offsets.view(-1, 1) + fp16_byte_range).view(-1).to(torch.float32)
        hidden_min = _debug_gather_fp16_from_arena(arena, min_byte_offsets.view(-1, 1) + fp16_byte_range).view(-1).to(torch.float32)

        qh_i32 = _unpack_debug_uint4_even_high_odd_low(hidden_packed).to(torch.int32)
        qh_sum = qh_i32.sum(dim=-1).to(torch.float32).view(hot_group_count, 1)
        sh = hidden_scale.reciprocal().view(hot_group_count, 1)
        mh = hidden_min.view(hot_group_count, 1)

        for head_slot, head_idx_value in enumerate(head_indices_cpu):
            head_idx_value = int(head_idx_value)
            kv_head_idx = head_idx_value // num_key_value_groups
            weight_packed = (
                wk_q_packed_reordered[kv_head_idx, dim_group_idx, :, :]
                .permute(0, 2, 1)
                .contiguous()
                .view(hot_group_count * head_dim, group_bytes)
            )
            qw_i32 = _unpack_debug_uint4_even_high_odd_low(weight_packed).to(torch.int32).view(
                hot_group_count,
                head_dim,
                64,
            )
            int_dot = (qh_i32.view(hot_group_count, 1, 64) * qw_i32).sum(dim=-1).to(torch.float32)
            qw_sum = qw_i32.sum(dim=-1).to(torch.float32)
            weight_scale = wk_scale_reordered[kv_head_idx, dim_group_idx, :].to(torch.float32)
            weight_min = wk_min_reordered[kv_head_idx, dim_group_idx, :].to(torch.float32)
            sw = weight_scale.reciprocal()
            mw = weight_min
            group_lane_dot = (
                sh * sw * int_dot
                + sh * mw * qh_sum
                + mh * sw * qw_sum
                + mh * mw * 64.0
            )
            hot_scores_b_sample[head_slot, token_slot] = (
                group_lane_dot * q_f32[head_idx_value].view(1, head_dim)
            ).sum()
    return hot_scores_b_sample


def _debug_block_w4a2_hot_int4_integer_dot_tensor_b_cuda(
    *,
    metadata: BlockW4A2BatchMetadata,
    q: torch.Tensor,
    wk_q_packed_reordered: torch.Tensor,
    wk_scale_reordered: torch.Tensor,
    wk_min_reordered: torch.Tensor,
    head_indices: torch.Tensor,
    token_indices: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    cuda_ext: Optional[Any] = None,
) -> torch.Tensor:
    ext = cuda_ext if cuda_ext is not None else load_block_w4a2_cuda_module()
    if ext is None or not hasattr(ext, "hot_int4_score_tensor_ab_cuda_debug"):
        raise RuntimeError(
            "BlockW4A2 extension is missing hot_int4_score_tensor_ab_cuda_debug; "
            "rebuild the block_rescue_w4a2 CUDA extension."
        )
    return ext.hot_int4_score_tensor_ab_cuda_debug(
        metadata.payload_view.arena,
        metadata.payload_offsets,
        metadata.token_chunk_indices,
        metadata.token_local_indices,
        metadata.int4_scale_offsets,
        metadata.int4_min_offsets,
        metadata.int4_payload_offsets,
        metadata.int4_block_ordinals,
        q,
        wk_q_packed_reordered,
        wk_scale_reordered,
        wk_min_reordered,
        head_indices,
        token_indices,
        int(metadata.hidden_dim),
        int(metadata.chunk_tokens),
        int(metadata.encoded_len),
        int(num_heads),
        int(num_kv_heads),
        int(head_dim),
    ).to(torch.float32)


def debug_block_w4a2_hot_int4_integer_dot_tensor_ab_compare(
    *,
    metadata: BlockW4A2BatchMetadata,
    q: torch.Tensor,
    wk_q_packed_reordered: torch.Tensor,
    wk_scale_reordered: torch.Tensor,
    wk_min_reordered: torch.Tensor,
    hot_scores_a: torch.Tensor,
    layer_idx: int = -1,
    batch_idx: int = -1,
    sample_tokens: Optional[int] = None,
    sample_heads: Optional[int] = None,
    atol: Optional[float] = None,
    rtol: Optional[float] = None,
    backend: Optional[str] = None,
    cuda_ext: Optional[Any] = None,
    return_tensors: bool = False,
) -> Dict[str, Any]:
    """Compare isolated hot score tensor A against integer-dot tensor B.

    A is expected to be produced by the existing no-RoPE hot score helper
    ``scores_hot_from_hidden_coeffs``. B reconstructs the same hot INT4 score
    contribution by aggregating K=64 hidden q4 x W_K q4 integer-dot corrections
    over hot dim groups and query head-dim lanes. Backend ``torch`` preserves
    the Phase 3.5 Python/PyTorch implementation; backend ``cuda`` calls the
    Phase 4 debug-only CUDA B tensor backend. Neither backend replaces A.
    """
    if metadata is None:
        return {"performed": False, "reason": "metadata is None"}
    if int(metadata.dim_block_size) != 64 or int(metadata.token_block_size) != 64:
        return {
            "performed": False,
            "reason": (
                "tensor A/B checker only supports token_block_size=dim_block_size=64, "
                f"got token_block_size={metadata.token_block_size}, dim_block_size={metadata.dim_block_size}"
            ),
        }
    if q.dim() != 2:
        return {"performed": False, "reason": f"q must be [num_heads, head_dim], got {tuple(q.shape)}"}
    if hot_scores_a.dim() != 2:
        return {"performed": False, "reason": f"hot_scores_a must be [num_heads, encoded_len], got {tuple(hot_scores_a.shape)}"}
    if wk_q_packed_reordered.dim() != 4 or int(wk_q_packed_reordered.size(2)) != 32:
        return {"performed": False, "reason": "wk_q_packed_reordered must be [num_kv_heads, num_groups, 32, head_dim]"}
    if wk_scale_reordered.shape[:2] != wk_q_packed_reordered.shape[:2]:
        return {"performed": False, "reason": "wk_scale_reordered shape does not match W_K descriptor"}
    if wk_min_reordered.shape[:2] != wk_q_packed_reordered.shape[:2]:
        return {"performed": False, "reason": "wk_min_reordered shape does not match W_K descriptor"}

    backend = hot_int4_integer_dot_tensor_ab_backend() if backend is None else str(backend).strip().lower()
    if backend not in ("torch", "cuda"):
        return {"performed": False, "reason": f"unsupported tensor A/B backend={backend!r}"}

    device = metadata.payload_view.arena.device
    hidden_dim = int(metadata.hidden_dim)
    hidden_dim_groups = hidden_dim // 64
    num_heads = int(q.size(0))
    head_dim = int(q.size(1))
    encoded_len = int(metadata.encoded_len)
    num_kv_heads = int(wk_q_packed_reordered.size(0))
    if hidden_dim_groups <= 0 or int(wk_q_packed_reordered.size(1)) != hidden_dim_groups:
        return {
            "performed": False,
            "reason": (
                f"W_K num_groups mismatch: wk={int(wk_q_packed_reordered.size(1))}, "
                f"hidden={hidden_dim_groups}"
            ),
        }
    if int(wk_q_packed_reordered.size(3)) != head_dim:
        return {
            "performed": False,
            "reason": f"W_K head_dim mismatch: wk={int(wk_q_packed_reordered.size(3))}, q={head_dim}",
        }
    if num_kv_heads <= 0 or num_heads % num_kv_heads != 0:
        return {
            "performed": False,
            "reason": f"num_heads must be divisible by num_kv_heads, got {num_heads}/{num_kv_heads}",
        }
    if tuple(hot_scores_a.shape) != (num_heads, encoded_len):
        return {
            "performed": False,
            "reason": f"hot_scores_a shape mismatch: got {tuple(hot_scores_a.shape)}, expected {(num_heads, encoded_len)}",
        }

    sample_tokens = _hot_int4_integer_dot_debug_int_env(
        "HS_BLOCK_W4A2_HOT_INT4_INTEGER_DOT_TENSOR_AB_SAMPLE_TOKENS",
        128,
    ) if sample_tokens is None else int(sample_tokens)
    sample_heads = _hot_int4_integer_dot_debug_int_env(
        "HS_BLOCK_W4A2_HOT_INT4_INTEGER_DOT_TENSOR_AB_SAMPLE_HEADS",
        8,
    ) if sample_heads is None else int(sample_heads)
    atol = _hot_int4_integer_dot_debug_float_env(
        "HS_BLOCK_W4A2_HOT_INT4_INTEGER_DOT_TENSOR_AB_ATOL",
        1e-3,
    ) if atol is None else float(atol)
    rtol = _hot_int4_integer_dot_debug_float_env(
        "HS_BLOCK_W4A2_HOT_INT4_INTEGER_DOT_TENSOR_AB_RTOL",
        1e-3,
    ) if rtol is None else float(rtol)

    head_indices = _debug_select_evenly_spaced_indices(num_heads, sample_heads, device)
    token_indices = _debug_select_evenly_spaced_indices(encoded_len, sample_tokens, device)
    if int(head_indices.numel()) == 0 or int(token_indices.numel()) == 0:
        result = {
            "performed": True,
            "passed": True,
            "backend": backend,
            "compared_count": 0,
            "tensor_shape": (int(head_indices.numel()), int(token_indices.numel())),
            "max_abs_error": 0.0,
            "mean_abs_error": 0.0,
            "p95_abs_error": 0.0,
            "p99_abs_error": 0.0,
            "max_relative_error": 0.0,
            "mean_relative_error": 0.0,
            "p95_relative_error": 0.0,
            "p99_relative_error": 0.0,
            "comparison_target": "hot INT4 score tensor A vs integer-dot tensor B",
            "inside_production_score_kernel": False,
            "hot_int4_contribution_only": True,
            "atol": float(atol),
            "rtol": float(rtol),
        }
        if return_tensors:
            result["scores_a_sample"] = torch.empty((0, 0), device=device, dtype=torch.float32)
            result["scores_b_sample"] = torch.empty((0, 0), device=device, dtype=torch.float32)
        return result

    hot_scores_a_sample = hot_scores_a.index_select(0, head_indices).index_select(1, token_indices).to(torch.float32)
    token_indices_cpu = token_indices.detach().cpu().tolist()
    head_indices_cpu = head_indices.detach().cpu().tolist()
    token_chunk_indices_cpu = metadata.token_chunk_indices.index_select(0, token_indices).detach().cpu().tolist()
    token_local_indices_cpu = metadata.token_local_indices.index_select(0, token_indices).detach().cpu().tolist()
    token_block_size = 64
    hot_group_counts = _debug_hot_group_counts_for_tokens(
        metadata=metadata,
        token_indices_cpu=token_indices_cpu,
        token_chunk_indices_cpu=token_chunk_indices_cpu,
        token_local_indices_cpu=token_local_indices_cpu,
        token_block_size=token_block_size,
    )

    if backend == "cuda":
        hot_scores_b_sample = _debug_block_w4a2_hot_int4_integer_dot_tensor_b_cuda(
            metadata=metadata,
            q=q,
            wk_q_packed_reordered=wk_q_packed_reordered,
            wk_scale_reordered=wk_scale_reordered,
            wk_min_reordered=wk_min_reordered,
            head_indices=head_indices,
            token_indices=token_indices,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            cuda_ext=cuda_ext,
        )
    else:
        hot_scores_b_sample = _debug_block_w4a2_hot_int4_integer_dot_tensor_b_torch(
            metadata=metadata,
            q=q,
            wk_q_packed_reordered=wk_q_packed_reordered,
            wk_scale_reordered=wk_scale_reordered,
            wk_min_reordered=wk_min_reordered,
            head_indices=head_indices,
            token_indices=token_indices,
            token_indices_cpu=token_indices_cpu,
            head_indices_cpu=head_indices_cpu,
            token_chunk_indices_cpu=token_chunk_indices_cpu,
            token_local_indices_cpu=token_local_indices_cpu,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
        )

    abs_err = (hot_scores_b_sample - hot_scores_a_sample).abs()
    rel_err = abs_err / torch.clamp(hot_scores_a_sample.abs(), min=1e-6)
    passed = bool(torch.allclose(hot_scores_b_sample, hot_scores_a_sample, atol=float(atol), rtol=float(rtol)))
    compared_count = int(abs_err.numel())
    worst_linear = int(abs_err.view(-1).argmax().item()) if compared_count else -1
    worst: Dict[str, Any] = {}
    if worst_linear >= 0:
        token_count = int(token_indices.numel())
        worst_head_slot = worst_linear // token_count
        worst_token_slot = worst_linear - worst_head_slot * token_count
        worst_head_idx = int(head_indices_cpu[worst_head_slot])
        worst_token_idx = int(token_indices_cpu[worst_token_slot])
        worst_chunk_idx = int(token_chunk_indices_cpu[worst_token_slot])
        worst_local_token = int(token_local_indices_cpu[worst_token_slot]) if worst_chunk_idx >= 0 else -1
        worst_token_block = worst_local_token // token_block_size if worst_local_token >= 0 else -1
        worst_token_offset = worst_local_token % token_block_size if worst_local_token >= 0 else -1
        worst = {
            "layer_idx": int(layer_idx),
            "batch_idx": int(batch_idx),
            "head_idx": worst_head_idx,
            "token_idx": worst_token_idx,
            "chunk_idx": worst_chunk_idx,
            "token_block_idx": worst_token_block,
            "token_offset": worst_token_offset,
            "hot_group_count": int(hot_group_counts[worst_token_slot]) if worst_token_slot < len(hot_group_counts) else -1,
            "a_existing_hot": float(hot_scores_a_sample[worst_head_slot, worst_token_slot].item()),
            "b_integer_dot": float(hot_scores_b_sample[worst_head_slot, worst_token_slot].item()),
            "abs_error": float(abs_err[worst_head_slot, worst_token_slot].item()),
            "relative_error": float(rel_err[worst_head_slot, worst_token_slot].item()),
        }

    result = {
        "performed": True,
        "passed": passed,
        "backend": backend,
        "comparison_target": "existing isolated hot INT4 score tensor A vs integer-dot correction tensor B",
        "inside_production_score_kernel": False,
        "score_path_debug_checker": True,
        "hot_int4_contribution_only": True,
        "compared_count": compared_count,
        "tensor_shape": (int(head_indices.numel()), int(token_indices.numel())),
        "sampled_heads": int(head_indices.numel()),
        "sampled_tokens": int(token_indices.numel()),
        "max_abs_error": float(abs_err.max().item()) if compared_count else 0.0,
        "mean_abs_error": float(abs_err.mean().item()) if compared_count else 0.0,
        "p95_abs_error": _debug_quantile(abs_err, 0.95),
        "p99_abs_error": _debug_quantile(abs_err, 0.99),
        "max_relative_error": float(rel_err.max().item()) if compared_count else 0.0,
        "mean_relative_error": float(rel_err.mean().item()) if compared_count else 0.0,
        "p95_relative_error": _debug_quantile(rel_err, 0.95),
        "p99_relative_error": _debug_quantile(rel_err, 0.99),
        "worst_index": worst_linear,
        "worst": worst,
        "atol": float(atol),
        "rtol": float(rtol),
    }
    if return_tensors:
        result["sampled_heads_tensor"] = head_indices.detach()
        result["sampled_tokens_tensor"] = token_indices.detach()
        result["scores_a_sample"] = hot_scores_a_sample.detach()
        result["scores_b_sample"] = hot_scores_b_sample.detach()
    return result


def format_hot_int4_integer_dot_tensor_ab_summary(result: Dict[str, Any]) -> str:
    if not result.get("performed", False):
        return f"[BlockW4A2HotInt4IntegerDotTensorAB] skipped: {result.get('reason', 'unknown')}"
    worst = result.get("worst", {}) or {}
    return (
        "[BlockW4A2HotInt4IntegerDotTensorAB] "
        f"target={result.get('comparison_target', 'hot-score-tensor')} "
        f"backend={result.get('backend', 'unknown')} "
        f"inside_score_kernel={int(bool(result.get('inside_production_score_kernel', False)))} "
        f"hot_only={int(bool(result.get('hot_int4_contribution_only', False)))} "
        f"shape={tuple(result.get('tensor_shape', (0, 0)))} "
        f"compared={int(result.get('compared_count', 0))} "
        f"max_abs={float(result.get('max_abs_error', 0.0)):.10e} "
        f"mean_abs={float(result.get('mean_abs_error', 0.0)):.10e} "
        f"p95_abs={float(result.get('p95_abs_error', 0.0)):.10e} "
        f"p99_abs={float(result.get('p99_abs_error', 0.0)):.10e} "
        f"max_rel={float(result.get('max_relative_error', 0.0)):.10e} "
        f"p95_rel={float(result.get('p95_relative_error', 0.0)):.10e} "
        f"p99_rel={float(result.get('p99_relative_error', 0.0)):.10e} "
        f"passed={int(bool(result.get('passed', False)))} "
        f"layer={int(worst.get('layer_idx', -1))} "
        f"batch={int(worst.get('batch_idx', -1))} "
        f"head={int(worst.get('head_idx', -1))} "
        f"token={int(worst.get('token_idx', -1))} "
        f"chunk={int(worst.get('chunk_idx', -1))} "
        f"token_offset={int(worst.get('token_offset', -1))} "
        f"hot_groups={int(worst.get('hot_group_count', -1))} "
        f"worst_a={float(worst.get('a_existing_hot', 0.0)):.10e} "
        f"worst_b={float(worst.get('b_integer_dot', 0.0)):.10e}"
    )
