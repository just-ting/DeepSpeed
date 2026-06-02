import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Tuple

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
                spec = importlib.util.spec_from_file_location(
                    _BLOCK_W4A2_CUDA_MODULE_NAME,
                    str(local_binary),
                )
                if spec is None or spec.loader is None:
                    raise ImportError(f"Unable to create module spec for {local_binary}.")
                mod = importlib.util.module_from_spec(spec)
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
    int4_mask_bytes = num_token_blocks * num_dim_blocks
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
    mask_bytes_len = num_token_blocks * num_dim_blocks

    if actual_bytes < base_payload_offset + mask_bytes_len:
        raise RuntimeError(
            "[BlockW4A2] payload is too short for rescue + block mask sections: "
            f"actual_bytes={actual_bytes}, required>={base_payload_offset + mask_bytes_len}."
        )

    int4_block_mask_offset = base_payload_offset
    int4_block_mask = payload[
        int4_block_mask_offset : int4_block_mask_offset + mask_bytes_len
    ].contiguous().view(torch.uint8).reshape(num_token_blocks, num_dim_blocks).to(torch.bool)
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
