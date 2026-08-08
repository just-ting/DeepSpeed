import argparse
import math
from collections import OrderedDict
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import torch


REPO_ROOT = Path(__file__).resolve().parents[7]
DEEPSPEED_ROOT = REPO_ROOT / "third-party" / "DeepSpeed"
if str(DEEPSPEED_ROOT) not in sys.path:
    sys.path.insert(0, str(DEEPSPEED_ROOT))

from deepspeed.inference.quantization.utils import DeQuantizer, Quantizer
from deepspeed.runtime.hs_offload.block_w4a2 import (  # noqa: E402
    BlockW4A2NativeStaging,
    assert_block_w4a2_compact_native_tile_metadata_invariants,
    build_reordered_ds_int4_descriptor,
    build_block_w4a2_batch_metadata,
    ensure_block_w4a2_native_staging,
    load_block_w4a2_cuda_module,
)
from deepspeed.runtime.hs_offload.codecs import (  # noqa: E402
    BlockAsymINT2Inner64DenseOutlierInt4Inner64TokenTop1FP16RescueCodec,
)
from deepspeed.runtime.hs_offload.runtime import HSOffloadRuntime  # noqa: E402
from deepspeed.runtime.hs_offload.staging import CompressedPastView, StagedCompressedChunk  # noqa: E402


REQUIRED_SCORE_BREAKDOWN_KEYS = (
    "score_total_ms",
    "score_validate_ms",
    "score_hidden_coeff_ms",
    "score_reference_from_hidden_coeff_ms",
    "score_hot_from_hidden_coeff_ms",
    "score_hot_compact_ms",
    "score_hot_native_tile_ms",
    "score_rescue_from_hidden_coeff_ms",
    "score_hot_rescue_from_hidden_coeff_ms",
    "score_cold_dp4a_ms",
    "score_cold_coeff_int2_ms",
    "score_cold_coeff_int2_native_tile_ms",
    "score_add_hot_cold_ms",
    "score_softmax_scale_ms",
)

REQUIRED_VALUE_BREAKDOWN_KEYS = (
    "value_total_ms",
    "value_validate_ms",
    "value_weighted_hidden_sum_ms",
    "value_wv_projection_ms",
    "value_output_format_ms",
    "value_other_ms",
)

REQUIRED_ROPE_SCORE_BREAKDOWN_KEYS = (
    "score_total_ms",
    "score_validate_ms",
    "block_w4a2_rope_score_reference_qhead_ms",
    "block_w4a2_rope_score_kvhead_tile_ms",
    "block_w4a2_rope_score_rope_packed_coeff_head_tile_ms",
    "block_w4a2_rope_score_rope_packed_coeff_head_tile_v2_ms",
    "block_w4a2_rope_score_rope_packed_coeff_head_tile_v2b_ms",
    "block_w4a2_rope_score_backend",
    "q_rope_prepare_ms",
    "wk_dequant_or_tile_ms",
    "hidden_tile_decode_ms",
    "rescue_correction_ms",
)


def _build_extension_if_requested(build: bool) -> None:
    if not build:
        return
    ext_dir = Path(__file__).resolve().parent
    subprocess.run(
        [sys.executable, "setup.py", "build_ext", "--inplace"],
        cwd=ext_dir,
        check=True,
    )


def _pack_ds_int4_descriptor(weight: torch.Tensor, group_size: int):
    quant_config = {
        "num_bits": 4,
        "group_size": group_size,
        "group_dim": 1,
        "symmetric": False,
    }
    quantizer = Quantizer(quant_config)
    dequantizer = DeQuantizer(quant_config, dtype=torch.float16)

    q_packed, q_scale, q_min = quantizer.quantize(weight)
    out_dim, hidden_dim = weight.shape
    num_groups = hidden_dim // group_size

    q_packed = q_packed.contiguous().view(torch.uint8).reshape(out_dim, hidden_dim // 2)
    q_scale = q_scale.contiguous().view(out_dim, num_groups).to(torch.float16)
    q_min = q_min.contiguous().view(out_dim, num_groups).to(torch.float16)
    q_groups = q_packed.view(out_dim, num_groups, group_size // 2)
    qsum = (
        torch.bitwise_right_shift(q_groups, 4).to(torch.int32).sum(dim=-1, dtype=torch.int32)
        + torch.bitwise_and(q_groups, 0x0F).to(torch.int32).sum(dim=-1, dtype=torch.int32)
    ).contiguous()
    return q_packed, q_scale, q_min, qsum, dequantizer


def _metrics(new: torch.Tensor, ref: torch.Tensor):
    diff = (new.float() - ref.float())
    abs_diff = diff.abs()
    max_abs = float(abs_diff.max().item()) if abs_diff.numel() > 0 else 0.0
    mean_abs = float(abs_diff.mean().item()) if abs_diff.numel() > 0 else 0.0
    ref_norm = float(ref.float().norm().item())
    rel_error = float(diff.norm().item() / max(ref_norm, 1e-12))
    new_flat = new.float().reshape(-1)
    ref_flat = ref.float().reshape(-1)
    new_norm = float(new_flat.norm().item())
    cosine = 1.0
    if new_flat.numel() > 0 and new_norm > 0.0 and ref_norm > 0.0:
        cosine = float((new_flat * ref_flat).sum().item() / (new_norm * ref_norm))
    return {
        "max_abs": max_abs,
        "mean_abs": mean_abs,
        "cosine": cosine,
        "relative_error": rel_error,
    }


def _benchmark_cuda_call_ms(fn, *, warmup: int = 8, iters: int = 25) -> float:
    for _ in range(max(0, int(warmup))):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(max(1, int(iters))):
        fn()
    end.record()
    end.synchronize()
    return float(start.elapsed_time(end) / max(1, int(iters)))


def _llama_rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_llama_rope_positions(
    states: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor,
) -> torch.Tensor:
    pos = position_ids.to(device=states.device, dtype=torch.long)
    cos_pos = cos.to(device=states.device, dtype=states.dtype)[pos].unsqueeze(1)
    sin_pos = sin.to(device=states.device, dtype=states.dtype)[pos].unsqueeze(1)
    return states * cos_pos + _llama_rotate_half(states) * sin_pos


def _make_runtime_for_metadata_cache(max_entries: int = 8) -> HSOffloadRuntime:
    runtime = HSOffloadRuntime.__new__(HSOffloadRuntime)
    runtime.store = SimpleNamespace(num_layers=32)
    runtime._block_w4a2_metadata_cache = OrderedDict()
    runtime._block_w4a2_native_staging_cache = OrderedDict()
    runtime._block_w4a2_native_staging_recent_layers = OrderedDict()
    runtime._block_w4a2_native_staging_scope_keys = set()
    runtime._block_w4a2_metadata_cache_epoch = 0
    runtime._block_w4a2_metadata_cache_configured_max_entries = int(max_entries)
    runtime._block_w4a2_metadata_cache_max_entries = int(max_entries)
    runtime._block_w4a2_native_staging_cache_live_bytes = 0
    runtime._block_w4a2_native_staging_scope_depth = 0
    runtime._block_w4a2_metadata_time_s = 0.0
    runtime._block_w4a2_metadata_lookup_time_s = 0.0
    runtime._block_w4a2_metadata_build_time_s = 0.0
    runtime._block_w4a2_native_staging_lookup_time_s = 0.0
    runtime._block_w4a2_native_staging_build_calls = 0
    runtime._block_w4a2_native_staging_reuse_calls = 0
    runtime._block_w4a2_native_staging_bytes_total = 0
    runtime._block_w4a2_native_staging_cache_hit = 0
    runtime._block_w4a2_native_staging_cache_miss = 0
    runtime._block_w4a2_native_staging_cache_evict = 0
    runtime._block_w4a2_native_staging_prefetch_attempts = 0
    runtime._block_w4a2_native_staging_prefetch_hits = 0
    runtime._block_w4a2_native_staging_prefetch_misses = 0
    runtime._block_w4a2_native_staging_prefetch_time_s = 0.0
    runtime._block_w4a2_native_staging_event_pairs = []
    runtime._block_w4a2_metadata_cache_hit = 0
    runtime._block_w4a2_metadata_cache_miss = 0
    runtime._block_w4a2_metadata_build_calls = 0
    runtime._block_w4a2_metadata_reuse_calls = 0
    runtime._block_w4a2_metadata_num_chunks_total = 0
    runtime._block_w4a2_metadata_payload_bytes_total = 0
    for attr_name, attr_value in list(vars(runtime).items()):
        if attr_name.startswith("_block_w4a2_"):
            legacy_name = attr_name.replace("_block_w4a2_", "_block_rescue_w4a2_", 1)
            if not hasattr(runtime, legacy_name):
                setattr(runtime, legacy_name, attr_value)
    return runtime


def _make_compressed_past(
    *,
    payload: torch.Tensor,
    actual_bytes: int,
    chunk_tokens: int,
    hidden_dim: int,
    outlier_k: int,
    layer_idx: int = 0,
    source_layer_idx: int = 0,
    global_block_id: int = 0,
) -> CompressedPastView:
    chunk = StagedCompressedChunk(
        batch_idx=0,
        token_start=0,
        token_len=int(chunk_tokens),
        payload=payload.clone().contiguous(),
        actual_bytes=int(actual_bytes),
        requested_layer_idx=int(layer_idx),
        source_layer_idx=int(source_layer_idx),
        global_block_id=int(global_block_id),
        chunk_kind="encoded",
    )
    return CompressedPastView(
        layer_idx=int(layer_idx),
        chunks_by_batch=[[chunk]],
        active_tail_gpu=None,
        active_tail_lens=None,
        past_lens=torch.tensor([int(chunk_tokens)], device=payload.device, dtype=torch.int32),
        codec_name="block_asym_int2_inner64_dense_outlier_int4_inner64_token_top1_fp16_rescue",
        block_size=int(chunk_tokens),
        hidden_dim=int(hidden_dim),
        group_size=64,
        outlier_k=int(outlier_k),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-extension", action="store_true")
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--chunk-tokens", type=int, default=64)
    parser.add_argument("--num-kv-heads", type=int, default=2)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--num-heads", type=int, default=None)
    parser.add_argument("--outlier-k", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--atol", type=float, default=5e-2)
    parser.add_argument("--score-atol", type=float, default=2e-1)
    parser.add_argument("--value-atol", type=float, default=1e-1)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for test_block_w4a2_cuda.py")

    if args.hidden_dim % 64 != 0:
        raise ValueError("hidden_dim must be divisible by 64")
    if args.chunk_tokens % 64 != 0:
        raise ValueError("chunk_tokens must be divisible by 64")
    if args.num_kv_heads * args.head_dim <= 0:
        raise ValueError("num_kv_heads * head_dim must be > 0")
    num_heads = int(args.num_heads) if args.num_heads is not None else int(args.num_kv_heads)
    if num_heads <= 0 or num_heads % int(args.num_kv_heads) != 0:
        raise ValueError("num_heads must be > 0 and divisible by num_kv_heads")

    _build_extension_if_requested(bool(args.build_extension))
    ext = load_block_w4a2_cuda_module()
    if not hasattr(ext, "score_wk_int4_no_rope_profiled"):
        raise AssertionError("Expected score_wk_int4_no_rope_profiled in block_w4a2 CUDA extension")
    if not hasattr(ext, "score_wk_int4_rope"):
        raise AssertionError("Expected score_wk_int4_rope in block_w4a2 CUDA extension")
    if not hasattr(ext, "score_wk_int4_rope_profiled"):
        raise AssertionError("Expected score_wk_int4_rope_profiled in block_w4a2 CUDA extension")
    if not hasattr(ext, "score_wk_int4_rope_batch"):
        raise AssertionError("Expected score_wk_int4_rope_batch in block_w4a2 CUDA extension")
    if not hasattr(ext, "score_wk_int4_rope_batch_profiled"):
        raise AssertionError("Expected score_wk_int4_rope_batch_profiled in block_w4a2 CUDA extension")
    if not hasattr(ext, "score_wk_int4_rope_batch_multi_arena"):
        raise AssertionError("Expected score_wk_int4_rope_batch_multi_arena in block_w4a2 CUDA extension")
    if not hasattr(ext, "score_wk_int4_rope_batch_multi_arena_profiled"):
        raise AssertionError("Expected score_wk_int4_rope_batch_multi_arena_profiled in block_w4a2 CUDA extension")
    if not hasattr(ext, "debug_rope_packed_dot_compare"):
        raise AssertionError("Expected debug_rope_packed_dot_compare in block_w4a2 CUDA extension")
    if not hasattr(ext, "encoded_value_wv_int4_profiled"):
        raise AssertionError("Expected encoded_value_wv_int4_profiled in block_w4a2 CUDA extension")
    if not hasattr(ext, "project_hidden_to_kv_output_ds_int4"):
        raise AssertionError("Expected project_hidden_to_kv_output_ds_int4 in block_w4a2 CUDA extension")
    if not hasattr(ext, "weighted_hidden_sum"):
        raise AssertionError("Expected weighted_hidden_sum in block_w4a2 CUDA extension")
    if not hasattr(ext, "project_query_wk_hidden"):
        raise AssertionError("Expected project_query_wk_hidden in block_w4a2 CUDA extension")
    if not hasattr(ext, "scores_hot_rescue_from_hidden_coeffs"):
        raise AssertionError("Expected scores_hot_rescue_from_hidden_coeffs in block_w4a2 CUDA extension")
    if not hasattr(ext, "scores_hot_from_hidden_coeffs"):
        raise AssertionError("Expected scores_hot_from_hidden_coeffs in block_w4a2 CUDA extension")
    if not hasattr(ext, "score_hot_from_native_hidden_coeffs_int4"):
        raise AssertionError("Expected score_hot_from_native_hidden_coeffs_int4 in block_w4a2 CUDA extension")
    if not hasattr(ext, "scores_rescue_from_hidden_coeffs"):
        raise AssertionError("Expected scores_rescue_from_hidden_coeffs in block_w4a2 CUDA extension")
    if not hasattr(ext, "scores_cold_from_hidden_coeffs_int2"):
        raise AssertionError("Expected scores_cold_from_hidden_coeffs_int2 in block_w4a2 CUDA extension")
    if not hasattr(ext, "scores_cold_from_compact_native_tile_hidden_coeffs_int2"):
        raise AssertionError("Expected scores_cold_from_compact_native_tile_hidden_coeffs_int2 in block_w4a2 CUDA extension")
    if not hasattr(ext, "scores_hot_from_compact_native_tile_hidden_coeffs_int4"):
        raise AssertionError("Expected scores_hot_from_compact_native_tile_hidden_coeffs_int4 in block_w4a2 CUDA extension")
    if not hasattr(ext, "get_debug_counters"):
        raise AssertionError("Expected get_debug_counters in block_w4a2 CUDA extension")
    if not hasattr(ext, "reset_debug_counters"):
        raise AssertionError("Expected reset_debug_counters in block_w4a2 CUDA extension")

    backend_codes = {"reference": 0, "dp4a": 1, "coeff-int2": 2, "coeff-int2-native-tile": 3}
    rope_backend_codes = {
        "reference-qhead": 0,
        "kvhead-tile": 1,
        "rope-coeff-reference": 2,
        "rope-coeff-head-tile": 3,
        "rope-packed-coeff-head-tile": 4,
        "rope-packed-coeff-head-tile-v2": 5,
        "rope-packed-dp4a-warp-tile": 5,
        "rope-packed-coeff-head-tile-v2b": 6,
    }
    hot_score_backend_codes = {"compact": 0, "native-tile": 1}
    value_wv_backend_codes = {"reference": 0, "parallel": 1}
    value_weighted_backend_codes = {"reference": 0, "block": 1, "block-optimized": 2}
    hot_backend_codes = {"atomic": 0, "dense-no-atomic": 1, "grouped-no-atomic": 2}

    def _env_hot_backend_name() -> str:
        raw = os.environ.get("HS_BLOCK_W4A2_HOT_BACKEND")
        if raw is not None:
            value = str(raw).strip().lower()
            if value in hot_backend_codes:
                return value
        return "dense-no-atomic" if os.environ.get("HS_BLOCK_W4A2_HOT_NO_ATOMIC", "0") != "0" else "atomic"

    block_optimized_rescue_approx = os.environ.get("HS_BLOCK_W4A2_RESCUE_APPROX", "1") != "0"
    block_optimized_hot_backend_name = _env_hot_backend_name()
    block_optimized_hot_backend_code = hot_backend_codes[block_optimized_hot_backend_name]
    block_optimized_hot_no_atomic = block_optimized_hot_backend_name == "dense-no-atomic"
    block_optimized_cold_nosync = os.environ.get("HS_BLOCK_W4A2_COLD_NOSYNC", "1") != "0"

    torch.manual_seed(int(args.seed))
    device = torch.device("cuda")

    def _run_rope_packed_dot_dp4a_debug_tests() -> None:
        head_dim_cases = []
        for value in (1, 3, 32, 64, int(args.head_dim), max(int(args.head_dim) + 17, 96), 128):
            if value > 0 and value not in head_dim_cases:
                head_dim_cases.append(value)
        num_cases = 257
        generator = torch.Generator(device=device)
        generator.manual_seed(int(args.seed) + 1729)
        checked = 0
        for mode, mode_name in ((1, "hot_int4"), (2, "cold_int2")):
            for head_dim_case in head_dim_cases:
                hidden_rows = torch.randint(
                    0,
                    256,
                    (num_cases, 32),
                    device=device,
                    dtype=torch.uint8,
                    generator=generator,
                ).contiguous()
                wk_group_bases = torch.randint(
                    0,
                    256,
                    (num_cases, 32, head_dim_case),
                    device=device,
                    dtype=torch.uint8,
                    generator=generator,
                ).contiguous()
                out_dims = torch.randint(
                    0,
                    head_dim_case,
                    (num_cases,),
                    device=device,
                    dtype=torch.int32,
                    generator=generator,
                ).contiguous()
                out_dims[0] = 0
                out_dims[1] = head_dim_case - 1
                if head_dim_case > 2:
                    out_dims[2] = head_dim_case // 2
                dots = ext.debug_rope_packed_dot_compare(hidden_rows, wk_group_bases, out_dims, mode)
                mismatch = torch.nonzero(dots[:, 0] != dots[:, 1], as_tuple=False)
                if mismatch.numel() > 0:
                    case_idx = int(mismatch[0, 0].item())
                    scalar_dot = int(dots[case_idx, 0].item())
                    dp4a_dot = int(dots[case_idx, 1].item())
                    out_dim = int(out_dims[case_idx].item())
                    raise AssertionError(
                        f"rope packed dot helper mismatch for {mode_name}: "
                        f"head_dim={head_dim_case}, case={case_idx}, out_dim={out_dim}, "
                        f"scalar={scalar_dot}, dp4a={dp4a_dot}"
                    )
                checked += int(num_cases)
        print(f"rope_packed_dot_dp4a_helper scalar_vs_dp4a cases={checked} passed")

    _run_rope_packed_dot_dp4a_debug_tests()

    hidden = torch.randn(
        args.chunk_tokens,
        args.hidden_dim,
        device=device,
        dtype=torch.float16,
    )
    codec = BlockAsymINT2Inner64DenseOutlierInt4Inner64TokenTop1FP16RescueCodec(
        hidden_dim=args.hidden_dim,
        chunk_tokens=args.chunk_tokens,
        num_layers=1,
        group_size=64,
        token_block_size=64,
        outlier_k=args.outlier_k,
        rescue_k=1,
    )
    encoded = codec.encode(hidden, layer_idx=0, global_block_id=0)
    decoded = codec.decode(encoded.payload, encoded.anchor, layer_idx=0, global_block_id=0).to(torch.float32)

    batch_chunk = SimpleNamespace(
        payload=encoded.payload,
        actual_bytes=encoded.actual_bytes,
        token_start=0,
        token_len=args.chunk_tokens,
    )
    metadata = build_block_w4a2_batch_metadata(
        batch_chunks=[batch_chunk],
        hidden_dim=args.hidden_dim,
        chunk_tokens=args.chunk_tokens,
        outlier_k=args.outlier_k,
        device=device,
    )
    if metadata is None:
        raise AssertionError("Expected block_w4a2 metadata to be built")
    metadata_compact = build_block_w4a2_batch_metadata(
        batch_chunks=[batch_chunk],
        hidden_dim=args.hidden_dim,
        chunk_tokens=args.chunk_tokens,
        outlier_k=args.outlier_k,
        device=device,
    )
    if metadata_compact is None:
        raise AssertionError("Expected compact-only BlockW4A2 metadata to be built")
    compact_native_tile_metadata = getattr(metadata_compact, "compact_native_tile_metadata", None)
    if compact_native_tile_metadata is None:
        raise AssertionError("Expected compact-native-tile metadata to be attached to BlockW4A2 batch metadata")
    assert_block_w4a2_compact_native_tile_metadata_invariants(compact_native_tile_metadata)
    if compact_native_tile_metadata.payload_arena is not metadata_compact.payload_view.arena:
        raise AssertionError("Compact-native-tile metadata must reference the canonical payload arena without copying it")
    if int(compact_native_tile_metadata.descriptor_live_bytes) <= 0:
        raise AssertionError("Compact-native-tile metadata should report non-zero descriptor_live_bytes")
    if int(compact_native_tile_metadata.descriptor_live_bytes) >= int(metadata_compact.payload_view.arena.numel()):
        raise AssertionError("Compact-native-tile metadata should stay much smaller than the payload arena")
    if metadata_compact.native_staging is not None:
        raise AssertionError("Fresh compact-native-tile metadata should not materialize legacy native staging")

    out_dim = args.num_kv_heads * args.head_dim
    wk = torch.randn(out_dim, args.hidden_dim, device=device, dtype=torch.float16)
    wv = torch.randn_like(wk)
    wk_q_packed, wk_scale, wk_min, wk_qsum, wk_dequantizer = _pack_ds_int4_descriptor(wk, group_size=64)
    wv_q_packed, wv_scale, wv_min, wv_qsum, wv_dequantizer = _pack_ds_int4_descriptor(wv, group_size=64)
    wk_reordered = build_reordered_ds_int4_descriptor(
        q_packed=wk_q_packed,
        q_scale=wk_scale,
        q_min=wk_min,
        qsum=wk_qsum,
        num_key_value_heads=args.num_kv_heads,
        head_dim=args.head_dim,
        group_size=64,
    )
    if wk_reordered is None:
        raise AssertionError("Expected reordered W_K descriptor to be built")
    wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered = wk_reordered

    def _score_from_metadata(
        meta,
        q_states: torch.Tensor,
        backend_code: int,
        softmax_scale: float = 1.0,
        *,
        hot_score_backend_code: int = hot_score_backend_codes["compact"],
        use_legacy_native_staging: bool = True,
    ):
        native_tile_kwargs = _score_native_staging_kwargs(
            meta,
            backend_code,
            hot_score_backend_code,
            use_legacy_native_staging=use_legacy_native_staging,
        )
        return ext.score_wk_int4_no_rope(
            meta.payload_view.arena,
            meta.payload_offsets,
            meta.payload_lengths,
            meta.token_chunk_indices,
            meta.token_local_indices,
            meta.rescue_indices_offsets,
            meta.rescue_values_offsets,
            meta.int4_scale_offsets,
            meta.int4_min_offsets,
            meta.int4_payload_offsets,
            meta.int2_scale_offsets,
            meta.int2_min_offsets,
            meta.int2_payload_offsets,
            meta.int4_block_ordinals,
            meta.int2_block_ordinals,
            q_states,
            wk_q_packed,
            wk_scale,
            wk_min,
            wk_qsum,
            wk_q_packed_reordered,
            wk_scale_reordered,
            wk_min_reordered,
            wk_qsum_reordered,
            args.hidden_dim,
            args.chunk_tokens,
            args.outlier_k,
            meta.encoded_len,
            num_heads,
            args.num_kv_heads,
            args.head_dim,
            64,
            int(backend_code),
            float(softmax_scale),
            native_tile_kwargs["cold_q2"],
            native_tile_kwargs["cold_scale"],
            native_tile_kwargs["cold_min"],
            hot_score_backend=hot_score_backend_code,
            hot_q4=native_tile_kwargs["hot_q4"],
            hot_scale=native_tile_kwargs["hot_scale"],
            hot_min=native_tile_kwargs["hot_min"],
            hot_dim_block_ids=native_tile_kwargs["hot_dim_block_ids"],
        )

    def _score_profiled_from_metadata(
        meta,
        q_states: torch.Tensor,
        backend_code: int,
        softmax_scale: float = 1.0,
        *,
        hot_score_backend_code: int = hot_score_backend_codes["compact"],
        use_legacy_native_staging: bool = True,
    ):
        native_tile_kwargs = _score_native_staging_kwargs(
            meta,
            backend_code,
            hot_score_backend_code,
            use_legacy_native_staging=use_legacy_native_staging,
        )
        return ext.score_wk_int4_no_rope_profiled(
            meta.payload_view.arena,
            meta.payload_offsets,
            meta.payload_lengths,
            meta.token_chunk_indices,
            meta.token_local_indices,
            meta.rescue_indices_offsets,
            meta.rescue_values_offsets,
            meta.int4_scale_offsets,
            meta.int4_min_offsets,
            meta.int4_payload_offsets,
            meta.int2_scale_offsets,
            meta.int2_min_offsets,
            meta.int2_payload_offsets,
            meta.int4_block_ordinals,
            meta.int2_block_ordinals,
            q_states,
            wk_q_packed,
            wk_scale,
            wk_min,
            wk_qsum,
            wk_q_packed_reordered,
            wk_scale_reordered,
            wk_min_reordered,
            wk_qsum_reordered,
            args.hidden_dim,
            args.chunk_tokens,
            args.outlier_k,
            meta.encoded_len,
            num_heads,
            args.num_kv_heads,
            args.head_dim,
            64,
            int(backend_code),
            float(softmax_scale),
            native_tile_kwargs["cold_q2"],
            native_tile_kwargs["cold_scale"],
            native_tile_kwargs["cold_min"],
            hot_score_backend=hot_score_backend_code,
            hot_q4=native_tile_kwargs["hot_q4"],
            hot_scale=native_tile_kwargs["hot_scale"],
            hot_min=native_tile_kwargs["hot_min"],
            hot_dim_block_ids=native_tile_kwargs["hot_dim_block_ids"],
        )

    def _hidden_coeff_from_query(q_states: torch.Tensor):
        return ext.project_query_wk_hidden(
            q_states,
            wk_q_packed,
            wk_scale,
            wk_min,
            args.hidden_dim,
            num_heads,
            args.num_kv_heads,
            args.head_dim,
            64,
        )

    def _extension_debug_counters():
        return {str(k): int(v) for k, v in dict(ext.get_debug_counters()).items()}

    def _clone_metadata_with_payload_offsets_dtype(meta, dtype: torch.dtype):
        cloned = SimpleNamespace(**vars(meta))
        cloned.payload_offsets = meta.payload_offsets.to(dtype=dtype).contiguous()
        cloned.native_staging = None
        compact_meta = getattr(meta, "compact_native_tile_metadata", None)
        if compact_meta is not None:
            compact_clone = SimpleNamespace(**vars(compact_meta))
            compact_clone.payload_offsets = cloned.payload_offsets
            cloned.compact_native_tile_metadata = compact_clone
        return cloned

    def _score_hot_rescue_from_hidden_coeffs(meta, hidden_coeffs: torch.Tensor):
        return ext.scores_hot_rescue_from_hidden_coeffs(
            meta.payload_view.arena,
            meta.payload_offsets,
            meta.payload_lengths,
            meta.token_chunk_indices,
            meta.token_local_indices,
            meta.rescue_indices_offsets,
            meta.rescue_values_offsets,
            meta.int4_scale_offsets,
            meta.int4_min_offsets,
            meta.int4_payload_offsets,
            meta.int2_scale_offsets,
            meta.int2_min_offsets,
            meta.int2_payload_offsets,
            meta.int4_block_ordinals,
            meta.int2_block_ordinals,
            hidden_coeffs,
            args.hidden_dim,
            args.chunk_tokens,
            args.outlier_k,
            meta.encoded_len,
        )

    def _score_hot_from_hidden_coeffs(meta, hidden_coeffs: torch.Tensor):
        return ext.scores_hot_from_hidden_coeffs(
            meta.payload_view.arena,
            meta.payload_offsets,
            meta.payload_lengths,
            meta.token_chunk_indices,
            meta.token_local_indices,
            meta.rescue_indices_offsets,
            meta.rescue_values_offsets,
            meta.int4_scale_offsets,
            meta.int4_min_offsets,
            meta.int4_payload_offsets,
            meta.int2_scale_offsets,
            meta.int2_min_offsets,
            meta.int2_payload_offsets,
            meta.int4_block_ordinals,
            meta.int2_block_ordinals,
            hidden_coeffs,
            args.hidden_dim,
            args.chunk_tokens,
            args.outlier_k,
            meta.encoded_len,
        )

    def _score_hot_from_compact_native_tile_hidden_coeffs_int4(meta, hidden_coeffs: torch.Tensor):
        return ext.scores_hot_from_compact_native_tile_hidden_coeffs_int4(
            meta.payload_view.arena,
            meta.payload_offsets,
            meta.payload_lengths,
            meta.token_chunk_indices,
            meta.token_local_indices,
            meta.rescue_indices_offsets,
            meta.rescue_values_offsets,
            meta.int4_scale_offsets,
            meta.int4_min_offsets,
            meta.int4_payload_offsets,
            meta.int2_scale_offsets,
            meta.int2_min_offsets,
            meta.int2_payload_offsets,
            meta.int4_block_ordinals,
            meta.int2_block_ordinals,
            hidden_coeffs,
            args.hidden_dim,
            args.chunk_tokens,
            args.outlier_k,
            meta.encoded_len,
        )

    def _score_hot_from_native_hidden_coeffs_int4(meta, hidden_coeffs: torch.Tensor):
        staging = ensure_block_w4a2_native_staging(meta)
        return ext.score_hot_from_native_hidden_coeffs_int4(
            staging.hot_q4,
            staging.hot_scale,
            staging.hot_min,
            staging.hot_dim_block_ids,
            hidden_coeffs,
            args.hidden_dim,
            meta.encoded_len,
            num_heads,
            int(staging.hot_k),
        )

    def _score_hot_from_staging(staging: BlockW4A2NativeStaging, hidden_coeffs: torch.Tensor, encoded_len: int):
        return ext.score_hot_from_native_hidden_coeffs_int4(
            staging.hot_q4,
            staging.hot_scale,
            staging.hot_min,
            staging.hot_dim_block_ids,
            hidden_coeffs,
            int(staging.num_dim_blocks) * 64,
            int(encoded_len),
            int(hidden_coeffs.size(0)),
            int(staging.hot_k),
        )

    def _score_rescue_from_hidden_coeffs(meta, hidden_coeffs: torch.Tensor):
        return ext.scores_rescue_from_hidden_coeffs(
            meta.payload_view.arena,
            meta.payload_offsets,
            meta.payload_lengths,
            meta.token_chunk_indices,
            meta.token_local_indices,
            meta.rescue_indices_offsets,
            meta.rescue_values_offsets,
            meta.int4_scale_offsets,
            meta.int4_min_offsets,
            meta.int4_payload_offsets,
            meta.int2_scale_offsets,
            meta.int2_min_offsets,
            meta.int2_payload_offsets,
            meta.int4_block_ordinals,
            meta.int2_block_ordinals,
            hidden_coeffs,
            args.hidden_dim,
            args.chunk_tokens,
            args.outlier_k,
            meta.encoded_len,
        )

    def _score_cold_from_hidden_coeffs_int2(meta, hidden_coeffs: torch.Tensor):
        return ext.scores_cold_from_hidden_coeffs_int2(
            meta.payload_view.arena,
            meta.payload_offsets,
            meta.payload_lengths,
            meta.token_chunk_indices,
            meta.token_local_indices,
            meta.rescue_indices_offsets,
            meta.rescue_values_offsets,
            meta.int4_scale_offsets,
            meta.int4_min_offsets,
            meta.int4_payload_offsets,
            meta.int2_scale_offsets,
            meta.int2_min_offsets,
            meta.int2_payload_offsets,
            meta.int4_block_ordinals,
            meta.int2_block_ordinals,
            hidden_coeffs,
            args.hidden_dim,
            args.chunk_tokens,
            args.outlier_k,
            meta.encoded_len,
        )

    def _score_cold_from_compact_native_tile_hidden_coeffs_int2(meta, hidden_coeffs: torch.Tensor):
        return ext.scores_cold_from_compact_native_tile_hidden_coeffs_int2(
            meta.payload_view.arena,
            meta.payload_offsets,
            meta.payload_lengths,
            meta.token_chunk_indices,
            meta.token_local_indices,
            meta.rescue_indices_offsets,
            meta.rescue_values_offsets,
            meta.int4_scale_offsets,
            meta.int4_min_offsets,
            meta.int4_payload_offsets,
            meta.int2_scale_offsets,
            meta.int2_min_offsets,
            meta.int2_payload_offsets,
            meta.int4_block_ordinals,
            meta.int2_block_ordinals,
            hidden_coeffs,
            args.hidden_dim,
            args.chunk_tokens,
            args.outlier_k,
            meta.encoded_len,
        )

    def _score_native_staging_kwargs(
        meta,
        backend_code: int,
        hot_score_backend_code: int,
        *,
        use_legacy_native_staging: bool = True,
    ):
        kwargs = {
            "cold_q2": torch.empty((0,), device=meta.payload_view.arena.device, dtype=torch.uint8),
            "cold_scale": torch.empty((0,), device=meta.payload_view.arena.device, dtype=torch.float16),
            "cold_min": torch.empty((0,), device=meta.payload_view.arena.device, dtype=torch.float16),
            "hot_q4": torch.empty((0,), device=meta.payload_view.arena.device, dtype=torch.uint8),
            "hot_scale": torch.empty((0,), device=meta.payload_view.arena.device, dtype=torch.float16),
            "hot_min": torch.empty((0,), device=meta.payload_view.arena.device, dtype=torch.float16),
            "hot_dim_block_ids": torch.empty((0,), device=meta.payload_view.arena.device, dtype=torch.int32),
        }
        need_cold_native = int(backend_code) == backend_codes["coeff-int2-native-tile"]
        need_hot_native = int(hot_score_backend_code) == hot_score_backend_codes["native-tile"]
        if not need_cold_native and not need_hot_native:
            return kwargs
        if not use_legacy_native_staging:
            return kwargs
        staging = ensure_block_w4a2_native_staging(meta)
        if need_cold_native:
            kwargs.update({
                "cold_q2": staging.cold_q2,
                "cold_scale": staging.cold_scale,
                "cold_min": staging.cold_min,
            })
        if need_hot_native:
            kwargs.update({
                "hot_q4": staging.hot_q4,
                "hot_scale": staging.hot_scale,
                "hot_min": staging.hot_min,
                "hot_dim_block_ids": staging.hot_dim_block_ids,
            })
        return kwargs

    def _project_hidden_to_kv_output(hidden_states: torch.Tensor, backend_code: int = 0):
        return ext.project_hidden_to_kv_output_ds_int4(
            hidden_states,
            wv_q_packed,
            wv_scale,
            wv_min,
            args.hidden_dim,
            num_heads,
            args.num_kv_heads,
            args.head_dim,
            64,
            int(backend_code),
        )

    def _resolve_hot_backend_code(*, hot_backend_code=None, hot_no_atomic=None) -> int:
        if hot_backend_code is not None:
            return int(hot_backend_code)
        if hot_no_atomic is None:
            return int(block_optimized_hot_backend_code)
        return hot_backend_codes["dense-no-atomic"] if bool(hot_no_atomic) else hot_backend_codes["atomic"]

    def _build_hot_group_metadata_from_ids(hot_dim_block_ids: torch.Tensor, num_dim_blocks: int):
        device_local = hot_dim_block_ids.device
        seq_token_blocks = int(hot_dim_block_ids.size(0)) if hot_dim_block_ids.dim() == 2 else 0
        hot_k_local = int(hot_dim_block_ids.size(1)) if hot_dim_block_ids.dim() == 2 else 0
        offsets = [0]
        entries = []
        active_dim_blocks = []
        for dim_block in range(int(num_dim_blocks)):
            start_entries = len(entries)
            for seq_block_idx in range(seq_token_blocks):
                for hot_slot in range(hot_k_local):
                    if int(hot_dim_block_ids[seq_block_idx, hot_slot].item()) == dim_block:
                        entries.append(seq_block_idx * hot_k_local + hot_slot)
            if len(entries) > start_entries:
                active_dim_blocks.append(dim_block)
            offsets.append(len(entries))
        offsets_tensor = torch.tensor(offsets, device=device_local, dtype=torch.int32)
        entries_tensor = torch.tensor(entries, device=device_local, dtype=torch.int32) if entries else torch.empty((0,), device=device_local, dtype=torch.int32)
        active_tensor = torch.tensor(active_dim_blocks, device=device_local, dtype=torch.int32) if active_dim_blocks else torch.empty((0,), device=device_local, dtype=torch.int32)
        return offsets_tensor, entries_tensor, active_tensor

    def _native_staging_kwargs(
        meta,
        weighted_backend_code: int,
        *,
        head_group: int = 4,
        cold_nosync: bool = block_optimized_cold_nosync,
        hot_no_atomic=None,
        hot_backend_code=None,
        use_legacy_native_staging: bool = True,
    ):
        resolved_hot_backend_code = _resolve_hot_backend_code(
            hot_backend_code=hot_backend_code,
            hot_no_atomic=hot_no_atomic,
        )
        kwargs = {
            "cold_q2": torch.empty((0,), device=meta.payload_view.arena.device, dtype=torch.uint8),
            "cold_scale": torch.empty((0,), device=meta.payload_view.arena.device, dtype=torch.float16),
            "cold_min": torch.empty((0,), device=meta.payload_view.arena.device, dtype=torch.float16),
            "hot_q4": torch.empty((0,), device=meta.payload_view.arena.device, dtype=torch.uint8),
            "hot_scale": torch.empty((0,), device=meta.payload_view.arena.device, dtype=torch.float16),
            "hot_min": torch.empty((0,), device=meta.payload_view.arena.device, dtype=torch.float16),
            "hot_dim_block_ids": torch.empty((0,), device=meta.payload_view.arena.device, dtype=torch.int32),
            "hot_slot_by_dim_block": torch.empty((0,), device=meta.payload_view.arena.device, dtype=torch.int32),
            "hot_group_offsets": torch.empty((0,), device=meta.payload_view.arena.device, dtype=torch.int32),
            "hot_group_entries": torch.empty((0,), device=meta.payload_view.arena.device, dtype=torch.int32),
            "hot_active_dim_block_ids": torch.empty((0,), device=meta.payload_view.arena.device, dtype=torch.int32),
            "rescue_dims": torch.empty((0,), device=meta.payload_view.arena.device, dtype=torch.int32),
            "rescue_values": torch.empty((0,), device=meta.payload_view.arena.device, dtype=torch.float16),
            "head_group": int(head_group),
            "rescue_approx": bool(block_optimized_rescue_approx),
            "cold_nosync": bool(cold_nosync),
            "hot_no_atomic": bool(resolved_hot_backend_code == hot_backend_codes["dense-no-atomic"]),
            "hot_backend_code": int(resolved_hot_backend_code),
        }
        if int(weighted_backend_code) != value_weighted_backend_codes["block-optimized"]:
            return kwargs
        if not use_legacy_native_staging:
            return kwargs
        staging = ensure_block_w4a2_native_staging(meta)
        kwargs.update({
            "cold_q2": staging.cold_q2,
            "cold_scale": staging.cold_scale,
            "cold_min": staging.cold_min,
            "hot_q4": staging.hot_q4,
            "hot_scale": staging.hot_scale,
            "hot_min": staging.hot_min,
            "hot_dim_block_ids": staging.hot_dim_block_ids,
            "hot_slot_by_dim_block": staging.hot_slot_by_dim_block,
            "hot_group_offsets": staging.hot_group_offsets,
            "hot_group_entries": staging.hot_group_entries,
            "hot_active_dim_block_ids": staging.hot_active_dim_block_ids,
            "rescue_dims": staging.rescue_dims,
            "rescue_values": staging.rescue_values,
        })
        return kwargs

    def _assert_hot_group_metadata(staging) -> None:
        expected_offsets, expected_entries, expected_active = _build_hot_group_metadata_from_ids(
            staging.hot_dim_block_ids,
            int(staging.num_dim_blocks),
        )
        if not torch.equal(staging.hot_group_offsets, expected_offsets):
            raise AssertionError(
                "native hot grouped offsets mismatch: "
                f"actual={staging.hot_group_offsets.tolist()}, expected={expected_offsets.tolist()}"
            )
        if not torch.equal(staging.hot_group_entries, expected_entries):
            raise AssertionError(
                "native hot grouped entries mismatch: "
                f"actual={staging.hot_group_entries.tolist()}, expected={expected_entries.tolist()}"
            )
        if not torch.equal(staging.hot_active_dim_block_ids, expected_active):
            raise AssertionError(
                "native hot grouped active dim ids mismatch: "
                f"actual={staging.hot_active_dim_block_ids.tolist()}, expected={expected_active.tolist()}"
            )

    def _assert_native_hot_slot_mapping(meta, staging) -> None:
        expected = torch.full_like(staging.hot_dim_block_ids, -1)
        expected_inverse = torch.full_like(staging.hot_slot_by_dim_block, -1)
        for seq_block_idx in range(int(meta.seq_token_blocks)):
            chunk_idx = int(meta.seq_block_chunk_indices[seq_block_idx].item())
            local_block_idx = int(meta.seq_block_local_block_indices[seq_block_idx].item())
            if chunk_idx < 0 or local_block_idx < 0:
                continue
            hot_dims = torch.nonzero(
                meta.int4_block_ordinals[chunk_idx, local_block_idx] >= 0,
                as_tuple=False,
            ).flatten().to(torch.int32)
            if hot_dims.numel() > 0:
                expected[seq_block_idx, : hot_dims.numel()] = hot_dims
                expected_inverse[seq_block_idx, hot_dims.long()] = torch.arange(
                    hot_dims.numel(),
                    device=expected_inverse.device,
                    dtype=expected_inverse.dtype,
                )
        if not torch.equal(staging.hot_dim_block_ids, expected):
            diff = torch.nonzero(staging.hot_dim_block_ids != expected, as_tuple=False)
            mismatch = diff[0].tolist() if diff.numel() > 0 else [-1, -1]
            seq_block_idx = int(mismatch[0])
            raise AssertionError(
                "native hot staging slot mapping mismatch: "
                f"seq_block_idx={seq_block_idx}, "
                f"actual={staging.hot_dim_block_ids[seq_block_idx].tolist()}, "
                f"expected={expected[seq_block_idx].tolist()}"
            )
        if not torch.equal(staging.hot_slot_by_dim_block, expected_inverse):
            diff = torch.nonzero(staging.hot_slot_by_dim_block != expected_inverse, as_tuple=False)
            mismatch = diff[0].tolist() if diff.numel() > 0 else [-1, -1]
            seq_block_idx = int(mismatch[0])
            raise AssertionError(
                "native hot staging inverse mapping mismatch: "
                f"seq_block_idx={seq_block_idx}, "
                f"actual={staging.hot_slot_by_dim_block[seq_block_idx].tolist()}, "
                f"expected={expected_inverse[seq_block_idx].tolist()}"
            )
        _assert_hot_group_metadata(staging)

    def _reconstruct_hidden_from_staging(staging, *, hidden_dim: int, encoded_len: int, rescue_approx: bool):
        block_size = 64
        cold_hidden = torch.zeros((encoded_len, hidden_dim), device=staging.cold_q2.device, dtype=torch.float32)
        hot_hidden = torch.zeros_like(cold_hidden)
        for seq_block_idx in range(int(staging.seq_token_blocks)):
            token_start = seq_block_idx * block_size
            token_stop = min(token_start + block_size, encoded_len)
            token_count = token_stop - token_start
            if token_count <= 0:
                continue
            token_slice = slice(token_start, token_stop)
            for dim_block in range(int(staging.num_dim_blocks)):
                qbytes = staging.cold_q2[seq_block_idx, dim_block, :token_count, :].to(torch.int32)
                qvals = torch.stack((
                    qbytes & 0x03,
                    (qbytes >> 2) & 0x03,
                    (qbytes >> 4) & 0x03,
                    (qbytes >> 6) & 0x03,
                ), dim=-1).reshape(token_count, block_size).float()
                scale = staging.cold_scale[seq_block_idx, dim_block, :token_count].float().unsqueeze(-1)
                min_val = staging.cold_min[seq_block_idx, dim_block, :token_count].float().unsqueeze(-1)
                cold_hidden[token_slice, dim_block * block_size:(dim_block + 1) * block_size] = qvals * scale + min_val
            for hot_slot in range(int(staging.hot_k)):
                dim_block = int(staging.hot_dim_block_ids[seq_block_idx, hot_slot].item())
                if dim_block < 0:
                    continue
                qbytes = staging.hot_q4[seq_block_idx, hot_slot, :token_count, :].to(torch.int32)
                qvals = torch.stack((
                    qbytes & 0x0F,
                    (qbytes >> 4) & 0x0F,
                ), dim=-1).reshape(token_count, block_size).float()
                scale = staging.hot_scale[seq_block_idx, hot_slot, :token_count].float().unsqueeze(-1)
                min_val = staging.hot_min[seq_block_idx, hot_slot, :token_count].float().unsqueeze(-1)
                hot_hidden[token_slice, dim_block * block_size:(dim_block + 1) * block_size] = qvals / scale + min_val
        body_hidden = cold_hidden + hot_hidden
        rescue_delta_exact = torch.zeros_like(body_hidden)
        rescue_delta_approx = torch.zeros_like(body_hidden)
        full_hidden_exact = body_hidden.clone()
        token_ids = torch.arange(encoded_len, device=staging.cold_q2.device, dtype=torch.long)
        for rescue_idx in range(int(staging.rescue_k)):
            dims = staging.rescue_dims[rescue_idx, :encoded_len].to(torch.long)
            vals = staging.rescue_values[rescue_idx, :encoded_len].float()
            valid = (dims >= 0) & (dims < hidden_dim)
            if not bool(valid.any().item()):
                continue
            valid_tokens = token_ids[valid]
            valid_dims = dims[valid]
            valid_vals = vals[valid]
            rescue_delta_approx[valid_tokens, valid_dims] += valid_vals
            rescue_delta_exact[valid_tokens, valid_dims] += valid_vals - body_hidden[valid_tokens, valid_dims]
            full_hidden_exact[valid_tokens, valid_dims] = valid_vals
        full_hidden_mode = body_hidden + (rescue_delta_approx if rescue_approx else rescue_delta_exact)
        return {
            "staging": staging,
            "cold_hidden": cold_hidden,
            "hot_hidden": hot_hidden,
            "body_hidden": body_hidden,
            "rescue_delta_exact": rescue_delta_exact,
            "rescue_delta_approx": rescue_delta_approx,
            "full_hidden_exact": full_hidden_exact,
            "full_hidden_mode": full_hidden_mode,
        }

    def _reconstruct_hidden_from_native_staging(meta):
        staging = ensure_block_w4a2_native_staging(meta)
        _assert_native_hot_slot_mapping(meta, staging)
        return _reconstruct_hidden_from_staging(
            staging,
            hidden_dim=args.hidden_dim,
            encoded_len=int(meta.encoded_len),
            rescue_approx=bool(block_optimized_rescue_approx),
        )

    def _weighted_hidden_from_metadata(
        meta,
        alpha_probs: torch.Tensor,
        weighted_backend_code: int = 0,
        *,
        head_group: int = 4,
        cold_nosync: bool = block_optimized_cold_nosync,
        hot_no_atomic=None,
        hot_backend_code=None,
        use_legacy_native_staging: bool = True,
    ):
        return ext.weighted_hidden_sum(
            meta.payload_view.arena,
            meta.payload_offsets,
            meta.payload_lengths,
            meta.token_chunk_indices,
            meta.token_local_indices,
            meta.rescue_indices_offsets,
            meta.rescue_values_offsets,
            meta.int4_scale_offsets,
            meta.int4_min_offsets,
            meta.int4_payload_offsets,
            meta.int2_scale_offsets,
            meta.int2_min_offsets,
            meta.int2_payload_offsets,
            meta.int4_block_ordinals,
            meta.int2_block_ordinals,
            alpha_probs,
            args.hidden_dim,
            args.chunk_tokens,
            args.outlier_k,
            meta.encoded_len,
            value_weighted_backend=int(weighted_backend_code),
            **_native_staging_kwargs(
                meta,
                weighted_backend_code,
                head_group=head_group,
                cold_nosync=cold_nosync,
                hot_no_atomic=hot_no_atomic,
                hot_backend_code=hot_backend_code,
                use_legacy_native_staging=use_legacy_native_staging,
            ),
        )

    def _value_from_metadata(
        meta,
        alpha_probs: torch.Tensor,
        wv_backend_code: int = 0,
        weighted_backend_code: int = 0,
        *,
        head_group: int = 4,
        cold_nosync: bool = block_optimized_cold_nosync,
        hot_no_atomic=None,
        hot_backend_code=None,
        use_legacy_native_staging: bool = True,
    ):
        return ext.encoded_value_wv_int4(
            meta.payload_view.arena,
            meta.payload_offsets,
            meta.payload_lengths,
            meta.token_chunk_indices,
            meta.token_local_indices,
            meta.rescue_indices_offsets,
            meta.rescue_values_offsets,
            meta.int4_scale_offsets,
            meta.int4_min_offsets,
            meta.int4_payload_offsets,
            meta.int2_scale_offsets,
            meta.int2_min_offsets,
            meta.int2_payload_offsets,
            meta.int4_block_ordinals,
            meta.int2_block_ordinals,
            alpha_probs,
            wv_q_packed,
            wv_scale,
            wv_min,
            wv_qsum,
            args.hidden_dim,
            args.chunk_tokens,
            args.outlier_k,
            meta.encoded_len,
            num_heads,
            args.num_kv_heads,
            args.head_dim,
            64,
            value_wv_backend=int(wv_backend_code),
            value_weighted_backend=int(weighted_backend_code),
            **_native_staging_kwargs(
                meta,
                weighted_backend_code,
                head_group=head_group,
                cold_nosync=cold_nosync,
                hot_no_atomic=hot_no_atomic,
                hot_backend_code=hot_backend_code,
                use_legacy_native_staging=use_legacy_native_staging,
            ),
        )

    def _value_profiled_from_metadata(
        meta,
        alpha_probs: torch.Tensor,
        wv_backend_code: int = 0,
        weighted_backend_code: int = 0,
        *,
        head_group: int = 4,
        cold_nosync: bool = block_optimized_cold_nosync,
        hot_no_atomic=None,
        hot_backend_code=None,
        use_legacy_native_staging: bool = True,
    ):
        return ext.encoded_value_wv_int4_profiled(
            meta.payload_view.arena,
            meta.payload_offsets,
            meta.payload_lengths,
            meta.token_chunk_indices,
            meta.token_local_indices,
            meta.rescue_indices_offsets,
            meta.rescue_values_offsets,
            meta.int4_scale_offsets,
            meta.int4_min_offsets,
            meta.int4_payload_offsets,
            meta.int2_scale_offsets,
            meta.int2_min_offsets,
            meta.int2_payload_offsets,
            meta.int4_block_ordinals,
            meta.int2_block_ordinals,
            alpha_probs,
            wv_q_packed,
            wv_scale,
            wv_min,
            wv_qsum,
            args.hidden_dim,
            args.chunk_tokens,
            args.outlier_k,
            meta.encoded_len,
            num_heads,
            args.num_kv_heads,
            args.head_dim,
            64,
            value_wv_backend=int(wv_backend_code),
            value_weighted_backend=int(weighted_backend_code),
            **_native_staging_kwargs(
                meta,
                weighted_backend_code,
                head_group=head_group,
                cold_nosync=cold_nosync,
                hot_no_atomic=hot_no_atomic,
                hot_backend_code=hot_backend_code,
                use_legacy_native_staging=use_legacy_native_staging,
            ),
        )

    def _weighted_hidden_from_staging(
        alpha_probs: torch.Tensor,
        staging: BlockW4A2NativeStaging,
        *,
        head_group: int = 4,
        cold_nosync: bool = block_optimized_cold_nosync,
        hot_no_atomic=None,
        hot_backend_code=None,
        rescue_approx: bool = block_optimized_rescue_approx,
    ):
        device_local = alpha_probs.device
        hidden_dim_local = int(staging.num_dim_blocks) * 64
        encoded_len_local = int(alpha_probs.size(1))
        empty_u8 = torch.empty((0,), device=device_local, dtype=torch.uint8)
        empty_i32 = torch.empty((0,), device=device_local, dtype=torch.int32)
        empty_f16 = torch.empty((0,), device=device_local, dtype=torch.float16)
        resolved_hot_backend_code = _resolve_hot_backend_code(
            hot_backend_code=hot_backend_code,
            hot_no_atomic=hot_no_atomic,
        )
        return ext.weighted_hidden_sum(
            empty_u8,
            empty_i32,
            empty_i32,
            empty_i32,
            empty_i32,
            empty_i32,
            empty_i32,
            empty_i32,
            empty_i32,
            empty_i32,
            empty_i32,
            empty_i32,
            empty_i32,
            empty_i32,
            empty_i32,
            alpha_probs,
            hidden_dim_local,
            max(int(staging.seq_token_blocks) * 64, 64),
            max(int(staging.hot_k), 1),
            encoded_len_local,
            value_weighted_backend=int(value_weighted_backend_codes["block-optimized"]),
            cold_q2=staging.cold_q2,
            cold_scale=staging.cold_scale,
            cold_min=staging.cold_min,
            hot_q4=staging.hot_q4,
            hot_scale=staging.hot_scale,
            hot_min=staging.hot_min,
            hot_dim_block_ids=staging.hot_dim_block_ids,
            hot_slot_by_dim_block=staging.hot_slot_by_dim_block,
            rescue_dims=staging.rescue_dims,
            rescue_values=staging.rescue_values,
            head_group=int(head_group),
            rescue_approx=bool(rescue_approx),
            cold_nosync=bool(cold_nosync),
            hot_no_atomic=bool(resolved_hot_backend_code == hot_backend_codes["dense-no-atomic"]),
            hot_group_offsets=staging.hot_group_offsets,
            hot_group_entries=staging.hot_group_entries,
            hot_active_dim_block_ids=staging.hot_active_dim_block_ids,
            hot_backend_code=int(resolved_hot_backend_code),
        )

    def _make_synthetic_native_staging(
        *,
        hidden_dim: int,
        hot_k: int,
        seq_token_blocks: int,
        encoded_len: int,
        hot_pattern: str,
        rescue_k: int = 1,
    ) -> BlockW4A2NativeStaging:
        if hidden_dim % 64 != 0:
            raise AssertionError(f"synthetic hidden_dim must be divisible by 64, got {hidden_dim}")
        if hot_k < 0:
            raise AssertionError(f"synthetic hot_k must be non-negative, got {hot_k}")
        num_dim_blocks = hidden_dim // 64
        if hot_k > num_dim_blocks:
            raise AssertionError(
                f"synthetic hot_k must be <= num_dim_blocks, got hot_k={hot_k}, num_dim_blocks={num_dim_blocks}"
            )
        device_local = device
        cold_q2 = torch.randint(0, 256, (seq_token_blocks, num_dim_blocks, 64, 16), device=device_local, dtype=torch.uint8)
        cold_scale = (0.05 + 1.5 * torch.rand((seq_token_blocks, num_dim_blocks, 64), device=device_local, dtype=torch.float32)).to(torch.float16)
        cold_min = ((torch.rand((seq_token_blocks, num_dim_blocks, 64), device=device_local, dtype=torch.float32) - 0.5) * 1.5).to(torch.float16)
        hot_q4 = torch.randint(0, 256, (seq_token_blocks, hot_k, 64, 32), device=device_local, dtype=torch.uint8)
        hot_scale = (0.1 + 1.5 * torch.rand((seq_token_blocks, hot_k, 64), device=device_local, dtype=torch.float32)).to(torch.float16)
        hot_min = ((torch.rand((seq_token_blocks, hot_k, 64), device=device_local, dtype=torch.float32) - 0.5) * 1.5).to(torch.float16)
        hot_dim_block_ids = torch.full((seq_token_blocks, hot_k), -1, device=device_local, dtype=torch.int32)
        for seq_block_idx in range(seq_token_blocks):
            if hot_k <= 0:
                continue
            if hot_pattern == "concentrated":
                dims = torch.arange(hot_k, device=device_local, dtype=torch.int32)
            elif hot_pattern == "random":
                dims = torch.randperm(num_dim_blocks, device=device_local)[:hot_k].to(torch.int32)
            else:
                raise AssertionError(f"unknown synthetic hot pattern: {hot_pattern}")
            hot_dim_block_ids[seq_block_idx, : dims.numel()] = dims
        hot_slot_by_dim_block = torch.full((seq_token_blocks, num_dim_blocks), -1, device=device_local, dtype=torch.int32)
        for seq_block_idx in range(seq_token_blocks):
            for hot_slot in range(hot_k):
                dim_block = int(hot_dim_block_ids[seq_block_idx, hot_slot].item())
                if dim_block >= 0:
                    hot_slot_by_dim_block[seq_block_idx, dim_block] = hot_slot
                    # Native staging leaves cold tensors zeroed for hot blocks because those dims
                    # are materialized exclusively from the hot INT4 path.
                    cold_q2[seq_block_idx, dim_block].zero_()
                    cold_scale[seq_block_idx, dim_block].zero_()
                    cold_min[seq_block_idx, dim_block].zero_()
        hot_group_offsets, hot_group_entries, hot_active_dim_block_ids = _build_hot_group_metadata_from_ids(
            hot_dim_block_ids,
            num_dim_blocks,
        )
        rescue_dims = torch.randint(0, hidden_dim, (rescue_k, encoded_len), device=device_local, dtype=torch.int32)
        rescue_values = torch.randn((rescue_k, encoded_len), device=device_local, dtype=torch.float16)
        return BlockW4A2NativeStaging(
            cold_q2=cold_q2.contiguous(),
            cold_scale=cold_scale.contiguous(),
            cold_min=cold_min.contiguous(),
            hot_q4=hot_q4.contiguous(),
            hot_scale=hot_scale.contiguous(),
            hot_min=hot_min.contiguous(),
            hot_dim_block_ids=hot_dim_block_ids.contiguous(),
            hot_slot_by_dim_block=hot_slot_by_dim_block.contiguous(),
            hot_group_offsets=hot_group_offsets.contiguous(),
            hot_group_entries=hot_group_entries.contiguous(),
            hot_active_dim_block_ids=hot_active_dim_block_ids.contiguous(),
            rescue_dims=rescue_dims.contiguous(),
            rescue_values=rescue_values.contiguous(),
            hot_k=int(hot_k),
            seq_token_blocks=int(seq_token_blocks),
            num_dim_blocks=int(num_dim_blocks),
            rescue_k=int(rescue_k),
        )

    def _run_grouped_hot_synthetic_case(
        name: str,
        *,
        hidden_dim: int,
        hot_k: int,
        seq_token_blocks: int,
        encoded_len: int,
        hot_pattern: str,
        rescue_approx: bool,
    ) -> None:
        staging = _make_synthetic_native_staging(
            hidden_dim=hidden_dim,
            hot_k=hot_k,
            seq_token_blocks=seq_token_blocks,
            encoded_len=encoded_len,
            hot_pattern=hot_pattern,
        )
        _assert_hot_group_metadata(staging)
        alpha_synth = torch.softmax(
            torch.randn((8, encoded_len), device=device, dtype=torch.float32),
            dim=-1,
        ).contiguous()
        reconstructed = _reconstruct_hidden_from_staging(
            staging,
            hidden_dim=hidden_dim,
            encoded_len=encoded_len,
            rescue_approx=bool(rescue_approx),
        )
        weighted_reference = torch.einsum("ht,ti->hi", alpha_synth.float(), reconstructed["full_hidden_mode"])
        weighted_atomic = _weighted_hidden_from_staging(
            alpha_synth,
            staging,
            hot_backend_code=hot_backend_codes["atomic"],
            rescue_approx=bool(rescue_approx),
        )
        weighted_dense = _weighted_hidden_from_staging(
            alpha_synth,
            staging,
            hot_backend_code=hot_backend_codes["dense-no-atomic"],
            rescue_approx=bool(rescue_approx),
        )
        weighted_grouped = _weighted_hidden_from_staging(
            alpha_synth,
            staging,
            hot_backend_code=hot_backend_codes["grouped-no-atomic"],
            rescue_approx=bool(rescue_approx),
        )
        grouped_vs_atomic = _metrics(weighted_grouped, weighted_atomic)
        grouped_vs_dense = _metrics(weighted_grouped, weighted_dense)
        grouped_vs_reference = _metrics(weighted_grouped, weighted_reference)
        print(
            f"synthetic_hot_grouped_{name} "
            f"grouped_vs_atomic_max_abs={grouped_vs_atomic['max_abs']:.6e} "
            f"grouped_vs_dense_max_abs={grouped_vs_dense['max_abs']:.6e} "
            f"grouped_vs_ref_max_abs={grouped_vs_reference['max_abs']:.6e}"
        )
        if not torch.allclose(weighted_grouped, weighted_atomic, atol=float(args.value_atol), rtol=0.0):
            raise AssertionError(
                f"synthetic grouped-no-atomic vs atomic mismatch for {name}: "
                f"max_abs={grouped_vs_atomic['max_abs']:.6e}, value_atol={float(args.value_atol):.6e}"
            )
        if not torch.allclose(weighted_grouped, weighted_dense, atol=float(args.value_atol), rtol=0.0):
            raise AssertionError(
                f"synthetic grouped-no-atomic vs dense-no-atomic mismatch for {name}: "
                f"max_abs={grouped_vs_dense['max_abs']:.6e}, value_atol={float(args.value_atol):.6e}"
            )
        if not torch.allclose(weighted_grouped, weighted_reference, atol=float(args.value_atol), rtol=0.0):
            raise AssertionError(
                f"synthetic grouped-no-atomic vs reference mismatch for {name}: "
                f"max_abs={grouped_vs_reference['max_abs']:.6e}, value_atol={float(args.value_atol):.6e}"
            )

    def _run_weighted_hidden_head_group_sweep_case(
        name: str,
        *,
        num_heads_local: int,
        hidden_dim: int,
        hot_k: int,
        seq_token_blocks: int,
        encoded_len: int,
        rescue_k: int,
        rescue_approx: bool,
        hot_pattern: str = "random",
    ) -> None:
        staging = _make_synthetic_native_staging(
            hidden_dim=hidden_dim,
            hot_k=hot_k,
            seq_token_blocks=seq_token_blocks,
            encoded_len=encoded_len,
            hot_pattern=hot_pattern,
            rescue_k=rescue_k,
        )
        alpha_synth = torch.softmax(
            torch.randn((num_heads_local, encoded_len), device=device, dtype=torch.float32),
            dim=-1,
        ).contiguous()
        reconstructed = _reconstruct_hidden_from_staging(
            staging,
            hidden_dim=hidden_dim,
            encoded_len=encoded_len,
            rescue_approx=bool(rescue_approx),
        )
        weighted_reference = torch.einsum("ht,ti->hi", alpha_synth.float(), reconstructed["full_hidden_mode"])
        weighted_outputs = {}
        for head_group in (1, 2, 4, 8):
            weighted_output = _weighted_hidden_from_staging(
                alpha_synth,
                staging,
                head_group=head_group,
                cold_nosync=True,
                hot_backend_code=hot_backend_codes["atomic"],
                rescue_approx=bool(rescue_approx),
            )
            weighted_outputs[head_group] = weighted_output
            reference_metrics = _metrics(weighted_output, weighted_reference)
            print(
                f"weighted_hidden_head_group_{name}_g{head_group} "
                f"shape={tuple(weighted_output.shape)} "
                f"max_abs={reference_metrics['max_abs']:.6e} "
                f"mean_abs={reference_metrics['mean_abs']:.6e} "
                f"cosine={reference_metrics['cosine']:.6f} "
                f"rel={reference_metrics['relative_error']:.6e}"
            )
            if not torch.allclose(weighted_output, weighted_reference, atol=float(args.value_atol), rtol=0.0):
                raise AssertionError(
                    f"synthetic weighted hidden mismatch for {name}, head_group={head_group}: "
                    f"max_abs={reference_metrics['max_abs']:.6e}, value_atol={float(args.value_atol):.6e}"
                )

        baseline_output = weighted_outputs[4]
        for head_group in (1, 2, 8):
            compare_metrics = _metrics(weighted_outputs[head_group], baseline_output)
            print(
                f"weighted_hidden_head_group_compare_{name}_g{head_group}_vs_g4 "
                f"max_abs={compare_metrics['max_abs']:.6e} "
                f"mean_abs={compare_metrics['mean_abs']:.6e} "
                f"cosine={compare_metrics['cosine']:.6f} "
                f"rel={compare_metrics['relative_error']:.6e}"
            )
            if not torch.allclose(weighted_outputs[head_group], baseline_output, atol=float(args.value_atol), rtol=0.0):
                raise AssertionError(
                    f"synthetic weighted hidden head_group={head_group} diverged from head_group=4 for {name}: "
                    f"max_abs={compare_metrics['max_abs']:.6e}, value_atol={float(args.value_atol):.6e}"
                )

    k_new, v_new = ext.project_kv_debug(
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
        wk_q_packed,
        wk_scale,
        wk_min,
        wk_qsum,
        wv_q_packed,
        wv_scale,
        wv_min,
        wv_qsum,
        args.hidden_dim,
        args.chunk_tokens,
        args.outlier_k,
        metadata.encoded_len,
        args.num_kv_heads,
        args.head_dim,
        64,
        64,
    )

    wk_ref = wk_dequantizer.dequantize(wk_q_packed, wk_scale, wk_min).to(torch.float32)
    wv_ref = wv_dequantizer.dequantize(wv_q_packed, wv_scale, wv_min).to(torch.float32)
    k_ref = (decoded @ wk_ref.transpose(0, 1)).view(args.chunk_tokens, args.num_kv_heads, args.head_dim).permute(1, 0, 2)
    v_ref = (decoded @ wv_ref.transpose(0, 1)).view(args.chunk_tokens, args.num_kv_heads, args.head_dim).permute(1, 0, 2)

    k_diff = (k_new.float() - k_ref.float()).abs()
    v_diff = (v_new.float() - v_ref.float()).abs()
    k_max_abs = float(k_diff.max().item())
    v_max_abs = float(v_diff.max().item())
    k_mean_abs = float(k_diff.mean().item())
    v_mean_abs = float(v_diff.mean().item())

    print(f"K max_abs={k_max_abs:.6e} mean_abs={k_mean_abs:.6e}")
    print(f"V max_abs={v_max_abs:.6e} mean_abs={v_mean_abs:.6e}")

    atol = float(args.atol)
    if k_max_abs > atol or v_max_abs > atol:
        raise AssertionError(
            f"block_w4a2 project_kv_debug mismatch exceeds atol={atol}: "
            f"k_max_abs={k_max_abs:.6e}, v_max_abs={v_max_abs:.6e}"
        )

    q = torch.randn(
        num_heads,
        args.head_dim,
        device=device,
        dtype=torch.float16,
    )
    head_to_kv = torch.arange(num_heads, device=device, dtype=torch.long) // max(1, num_heads // args.num_kv_heads)

    weighted_hidden_test = torch.randn(
        num_heads,
        args.hidden_dim,
        device=device,
        dtype=torch.float32,
    )
    wv_rows_per_head = (
        wv_ref.view(args.num_kv_heads, args.head_dim, args.hidden_dim)
        .index_select(0, head_to_kv)
        .contiguous()
    )
    projected_reference = _project_hidden_to_kv_output(
        weighted_hidden_test,
        backend_code=value_wv_backend_codes["reference"],
    )
    projected_parallel = _project_hidden_to_kv_output(
        weighted_hidden_test,
        backend_code=value_wv_backend_codes["parallel"],
    )
    projected_dense_ref = torch.einsum(
        "hi,hdi->hd",
        weighted_hidden_test.float(),
        wv_rows_per_head.float(),
    )
    projected_reference_metrics = _metrics(projected_reference, projected_dense_ref)
    projected_parallel_metrics = _metrics(projected_parallel, projected_dense_ref)
    projected_backend_metrics = _metrics(projected_parallel, projected_reference)
    print(
        "wv_project_reference "
        f"max_abs={projected_reference_metrics['max_abs']:.6e} mean_abs={projected_reference_metrics['mean_abs']:.6e} "
        f"cosine={projected_reference_metrics['cosine']:.6f} rel={projected_reference_metrics['relative_error']:.6e}"
    )
    print(
        "wv_project_parallel "
        f"max_abs={projected_parallel_metrics['max_abs']:.6e} mean_abs={projected_parallel_metrics['mean_abs']:.6e} "
        f"cosine={projected_parallel_metrics['cosine']:.6f} rel={projected_parallel_metrics['relative_error']:.6e}"
    )
    print(
        "wv_project_backend_compare "
        f"max_abs={projected_backend_metrics['max_abs']:.6e} mean_abs={projected_backend_metrics['mean_abs']:.6e} "
        f"cosine={projected_backend_metrics['cosine']:.6f} rel={projected_backend_metrics['relative_error']:.6e}"
    )
    if (
        projected_reference_metrics["max_abs"] > float(args.value_atol)
        or projected_parallel_metrics["max_abs"] > float(args.value_atol)
        or projected_backend_metrics["max_abs"] > float(args.value_atol)
    ):
        raise AssertionError(
            "block_w4a2 direct W_V projection mismatch exceeds tolerance: "
            f"reference_max_abs={projected_reference_metrics['max_abs']:.6e}, "
            f"parallel_max_abs={projected_parallel_metrics['max_abs']:.6e}, "
            f"backend_max_abs={projected_backend_metrics['max_abs']:.6e}, "
            f"value_atol={float(args.value_atol):.6e}"
        )

    score_ref = torch.einsum(
        "hd,thd->ht",
        q.float(),
        k_ref.permute(1, 0, 2).index_select(1, head_to_kv).contiguous(),
    )

    rope_seq_len = int(metadata.encoded_len) + 8
    inv_freq = 1.0 / (
        10000.0 ** (torch.arange(0, args.head_dim, 2, device=device, dtype=torch.float32) / float(args.head_dim))
    )
    rope_positions = torch.arange(rope_seq_len, device=device, dtype=torch.float32)
    rope_freqs = torch.einsum("i,j->ij", rope_positions, inv_freq)
    rope_emb = torch.cat((rope_freqs, rope_freqs), dim=-1)
    rope_cos = rope_emb.cos().to(torch.float16).contiguous()
    rope_sin = rope_emb.sin().to(torch.float16).contiguous()
    token_positions = torch.arange(int(metadata.encoded_len), device=device, dtype=torch.long).contiguous()
    current_position = torch.tensor([int(metadata.encoded_len) + 3], device=device, dtype=torch.long)

    rope_validate_prev = os.environ.get("HS_BLOCK_W4A2_ROPE_VALIDATE")
    os.environ["HS_BLOCK_W4A2_ROPE_VALIDATE"] = "1"
    rope_benchmark_cases = []

    def _rope_score_args(
        q_case: torch.Tensor,
        num_heads_case: int,
        backend_name: str,
        *,
        token_positions_case: torch.Tensor = token_positions,
        current_position_case: torch.Tensor = current_position,
        encoded_len_case: int = int(metadata.encoded_len),
    ):
        return (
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
            q_case.contiguous(),
            wk_q_packed,
            wk_scale,
            wk_min,
            token_positions_case.contiguous(),
            current_position_case.contiguous(),
            rope_cos,
            rope_sin,
            args.hidden_dim,
            args.chunk_tokens,
            int(metadata.rescue_k),
            int(encoded_len_case),
            int(num_heads_case),
            args.num_kv_heads,
            args.head_dim,
            64,
            1.0 / math.sqrt(float(args.head_dim)),
            wk_q_packed_reordered,
            wk_scale_reordered,
            wk_min_reordered,
            wk_qsum_reordered,
            rope_backend_codes[backend_name],
        )

    def _run_rope_backend(
        q_case: torch.Tensor,
        num_heads_case: int,
        backend_name: str,
        *,
        profiled: bool = False,
        token_positions_case: torch.Tensor = token_positions,
        current_position_case: torch.Tensor = current_position,
        encoded_len_case: int = int(metadata.encoded_len),
    ):
        rope_args = _rope_score_args(
            q_case,
            num_heads_case,
            backend_name,
            token_positions_case=token_positions_case,
            current_position_case=current_position_case,
            encoded_len_case=encoded_len_case,
        )
        if profiled:
            return ext.score_wk_int4_rope_profiled(*rope_args)
        return ext.score_wk_int4_rope(*rope_args)

    def _stack_rope_batch_metadata_field(name: str, batch_size: int) -> torch.Tensor:
        value = getattr(metadata, name)
        repeat_dims = (batch_size,) + (1,) * value.dim()
        return value.unsqueeze(0).repeat(*repeat_dims).contiguous()

    def _rope_batch_score_args(
        q_batch: torch.Tensor,
        num_heads_case: int,
        token_positions_batch: torch.Tensor,
        current_positions_batch: torch.Tensor,
        backend_name: str = "rope-packed-coeff-head-tile",
    ):
        batch_size = int(q_batch.size(0))
        return (
            metadata.payload_view.arena,
            _stack_rope_batch_metadata_field("payload_offsets", batch_size),
            _stack_rope_batch_metadata_field("payload_lengths", batch_size),
            _stack_rope_batch_metadata_field("token_chunk_indices", batch_size),
            _stack_rope_batch_metadata_field("token_local_indices", batch_size),
            _stack_rope_batch_metadata_field("rescue_indices_offsets", batch_size),
            _stack_rope_batch_metadata_field("rescue_values_offsets", batch_size),
            _stack_rope_batch_metadata_field("int4_scale_offsets", batch_size),
            _stack_rope_batch_metadata_field("int4_min_offsets", batch_size),
            _stack_rope_batch_metadata_field("int4_payload_offsets", batch_size),
            _stack_rope_batch_metadata_field("int2_scale_offsets", batch_size),
            _stack_rope_batch_metadata_field("int2_min_offsets", batch_size),
            _stack_rope_batch_metadata_field("int2_payload_offsets", batch_size),
            _stack_rope_batch_metadata_field("int4_block_ordinals", batch_size),
            _stack_rope_batch_metadata_field("int2_block_ordinals", batch_size),
            q_batch.contiguous(),
            wk_q_packed,
            wk_scale,
            wk_min,
            token_positions_batch.contiguous(),
            current_positions_batch.contiguous(),
            rope_cos,
            rope_sin,
            args.hidden_dim,
            args.chunk_tokens,
            int(metadata.rescue_k),
            int(metadata.encoded_len),
            int(num_heads_case),
            args.num_kv_heads,
            args.head_dim,
            64,
            1.0 / math.sqrt(float(args.head_dim)),
            wk_q_packed_reordered,
            wk_scale_reordered,
            wk_min_reordered,
            wk_qsum_reordered,
            rope_backend_codes[backend_name],
        )

    def _run_rope_batch_backend(
        q_batch: torch.Tensor,
        num_heads_case: int,
        token_positions_batch: torch.Tensor,
        current_positions_batch: torch.Tensor,
        *,
        backend_name: str = "rope-packed-coeff-head-tile",
        profiled: bool = False,
    ):
        rope_batch_args = _rope_batch_score_args(
            q_batch,
            num_heads_case,
            token_positions_batch,
            current_positions_batch,
            backend_name=backend_name,
        )
        if profiled:
            return ext.score_wk_int4_rope_batch_profiled(*rope_batch_args)
        return ext.score_wk_int4_rope_batch(*rope_batch_args)

    def _run_rope_batch_multi_arena_backend(
        q_batch: torch.Tensor,
        num_heads_case: int,
        token_positions_batch: torch.Tensor,
        current_positions_batch: torch.Tensor,
        *,
        backend_name: str = "rope-packed-coeff-head-tile",
        profiled: bool = False,
    ):
        batch_size = int(q_batch.size(0))
        payload_arenas = [metadata.payload_view.arena.clone().contiguous() for _ in range(batch_size)]
        payload_arena_ptrs = torch.tensor(
            [int(arena.data_ptr()) for arena in payload_arenas],
            device=device,
            dtype=torch.long,
        )
        rope_batch_args = list(
            _rope_batch_score_args(
                q_batch,
                num_heads_case,
                token_positions_batch,
                current_positions_batch,
                backend_name=backend_name,
            )
        )
        rope_batch_args[0] = payload_arena_ptrs
        if profiled:
            result = ext.score_wk_int4_rope_batch_multi_arena_profiled(*tuple(rope_batch_args))
        else:
            result = ext.score_wk_int4_rope_batch_multi_arena(*tuple(rope_batch_args))
        torch.cuda.synchronize()
        return result

    def _check_rope_timing_dict(label: str, backend_name: str, timing_dict) -> None:
        timing_dict = dict(timing_dict)
        missing_keys = [key for key in REQUIRED_ROPE_SCORE_BREAKDOWN_KEYS if key not in timing_dict]
        if missing_keys:
            raise AssertionError(
                f"RoPE profiled timing_dict is missing keys for {label}, backend={backend_name}: {missing_keys}"
            )
        if str(timing_dict["block_w4a2_rope_score_backend"]) != backend_name:
            raise AssertionError(
                f"RoPE profiled backend label mismatch for {label}: "
                f"expected {backend_name}, got {timing_dict['block_w4a2_rope_score_backend']}"
            )
        for key in REQUIRED_ROPE_SCORE_BREAKDOWN_KEYS:
            if key == "block_w4a2_rope_score_backend":
                continue
            value = float(timing_dict[key])
            if value < 0.0:
                raise AssertionError(
                    f"RoPE profiled timing must be non-negative for {label}, backend={backend_name}: {key}={value}"
                )

    def _run_rope_score_case(label: str, q_case: torch.Tensor, num_heads_case: int) -> None:
        head_group_case = max(1, int(num_heads_case) // int(args.num_kv_heads))
        head_to_kv_case = torch.arange(num_heads_case, device=device, dtype=torch.long) // head_group_case
        q_rope_case = _apply_llama_rope_positions(
            q_case.float().view(1, num_heads_case, 1, args.head_dim),
            rope_cos.float(),
            rope_sin.float(),
            current_position.view(1, 1),
        )[0, :, 0, :]
        k_raw_case = k_ref.permute(1, 0, 2).index_select(1, head_to_kv_case).contiguous()
        k_rope_case = _apply_llama_rope_positions(
            k_raw_case.permute(1, 0, 2).unsqueeze(0).float(),
            rope_cos.float(),
            rope_sin.float(),
            token_positions.view(1, -1),
        )[0].permute(1, 0, 2).contiguous()
        score_ref_rope = torch.einsum("hd,thd->ht", q_rope_case.float(), k_rope_case.float()) / math.sqrt(float(args.head_dim))

        score_kernel_rope = _run_rope_backend(q_case, num_heads_case, "reference-qhead")
        score_kernel_rope_profiled, rope_timing_reference = _run_rope_backend(
            q_case,
            num_heads_case,
            "reference-qhead",
            profiled=True,
        )
        score_kvhead_rope = _run_rope_backend(q_case, num_heads_case, "kvhead-tile")
        score_kvhead_rope_profiled, rope_timing_kvhead = _run_rope_backend(
            q_case,
            num_heads_case,
            "kvhead-tile",
            profiled=True,
        )
        score_coeff_reference_rope = _run_rope_backend(q_case, num_heads_case, "rope-coeff-reference")
        score_coeff_reference_rope_profiled, rope_timing_coeff_reference = _run_rope_backend(
            q_case,
            num_heads_case,
            "rope-coeff-reference",
            profiled=True,
        )
        score_packed_coeff_rope = _run_rope_backend(q_case, num_heads_case, "rope-packed-coeff-head-tile")
        score_packed_coeff_rope_profiled, rope_timing_packed_coeff = _run_rope_backend(
            q_case,
            num_heads_case,
            "rope-packed-coeff-head-tile",
            profiled=True,
        )
        score_packed_coeff_v2_rope = _run_rope_backend(q_case, num_heads_case, "rope-packed-coeff-head-tile-v2")
        score_packed_coeff_v2_rope_profiled, rope_timing_packed_coeff_v2 = _run_rope_backend(
            q_case,
            num_heads_case,
            "rope-packed-coeff-head-tile-v2",
            profiled=True,
        )
        score_packed_coeff_v2b_rope = _run_rope_backend(q_case, num_heads_case, "rope-packed-coeff-head-tile-v2b")
        score_packed_coeff_v2b_rope_profiled, rope_timing_packed_coeff_v2b = _run_rope_backend(
            q_case,
            num_heads_case,
            "rope-packed-coeff-head-tile-v2b",
            profiled=True,
        )

        rope_packed_dot_env_metrics = None
        rope_packed_v2_dot_env_metrics = None
        rope_packed_v2b_dot_env_metrics = None
        rope_packed_v2_vs_v1_dp4a_metrics = None
        rope_packed_v2b_vs_v1_dp4a_metrics = None
        if label == "mha":
            previous_packed_dot_backend = os.environ.get("HS_BLOCK_W4A2_ROPE_PACKED_DOT_BACKEND")
            try:
                os.environ["HS_BLOCK_W4A2_ROPE_PACKED_DOT_BACKEND"] = "scalar"
                score_packed_coeff_scalar = _run_rope_backend(q_case, num_heads_case, "rope-packed-coeff-head-tile")
                score_packed_coeff_v2_scalar = _run_rope_backend(q_case, num_heads_case, "rope-packed-coeff-head-tile-v2")
                score_packed_coeff_v2b_scalar = _run_rope_backend(q_case, num_heads_case, "rope-packed-coeff-head-tile-v2b")
                os.environ["HS_BLOCK_W4A2_ROPE_PACKED_DOT_BACKEND"] = "dp4a"
                score_packed_coeff_dp4a = _run_rope_backend(q_case, num_heads_case, "rope-packed-coeff-head-tile")
                score_packed_coeff_v2_dp4a = _run_rope_backend(q_case, num_heads_case, "rope-packed-coeff-head-tile-v2")
                score_packed_coeff_v2b_dp4a = _run_rope_backend(q_case, num_heads_case, "rope-packed-coeff-head-tile-v2b")
            finally:
                if previous_packed_dot_backend is None:
                    os.environ.pop("HS_BLOCK_W4A2_ROPE_PACKED_DOT_BACKEND", None)
                else:
                    os.environ["HS_BLOCK_W4A2_ROPE_PACKED_DOT_BACKEND"] = previous_packed_dot_backend
            rope_packed_dot_env_metrics = _metrics(score_packed_coeff_dp4a, score_packed_coeff_scalar)
            rope_packed_v2_dot_env_metrics = _metrics(score_packed_coeff_v2_dp4a, score_packed_coeff_v2_scalar)
            rope_packed_v2b_dot_env_metrics = _metrics(score_packed_coeff_v2b_dp4a, score_packed_coeff_v2b_scalar)
            rope_packed_v2_vs_v1_dp4a_metrics = _metrics(score_packed_coeff_v2_dp4a, score_packed_coeff_dp4a)
            rope_packed_v2b_vs_v1_dp4a_metrics = _metrics(score_packed_coeff_v2b_dp4a, score_packed_coeff_dp4a)

        rope_reference_metrics = _metrics(score_kernel_rope, score_ref_rope)
        rope_reference_profile_metrics = _metrics(score_kernel_rope_profiled, score_kernel_rope)
        rope_kvhead_metrics = _metrics(score_kvhead_rope, score_ref_rope)
        rope_kvhead_reference_metrics = _metrics(score_kvhead_rope, score_kernel_rope)
        rope_kvhead_profile_metrics = _metrics(score_kvhead_rope_profiled, score_kvhead_rope)
        rope_coeff_reference_metrics = _metrics(score_coeff_reference_rope, score_ref_rope)
        rope_coeff_reference_profile_metrics = _metrics(score_coeff_reference_rope_profiled, score_coeff_reference_rope)
        rope_packed_coeff_metrics = _metrics(score_packed_coeff_rope, score_ref_rope)
        rope_packed_coeff_reference_metrics = _metrics(score_packed_coeff_rope, score_coeff_reference_rope)
        rope_packed_coeff_profile_metrics = _metrics(score_packed_coeff_rope_profiled, score_packed_coeff_rope)
        rope_packed_coeff_v2_metrics = _metrics(score_packed_coeff_v2_rope, score_ref_rope)
        rope_packed_coeff_v2_reference_metrics = _metrics(score_packed_coeff_v2_rope, score_packed_coeff_rope)
        rope_packed_coeff_v2_profile_metrics = _metrics(score_packed_coeff_v2_rope_profiled, score_packed_coeff_v2_rope)
        rope_packed_coeff_v2b_metrics = _metrics(score_packed_coeff_v2b_rope, score_ref_rope)
        rope_packed_coeff_v2b_reference_metrics = _metrics(score_packed_coeff_v2b_rope, score_packed_coeff_rope)
        rope_packed_coeff_v2b_profile_metrics = _metrics(score_packed_coeff_v2b_rope_profiled, score_packed_coeff_v2b_rope)

        rope_timing_reference = dict(rope_timing_reference)
        rope_timing_kvhead = dict(rope_timing_kvhead)
        rope_timing_coeff_reference = dict(rope_timing_coeff_reference)
        rope_timing_packed_coeff = dict(rope_timing_packed_coeff)
        rope_timing_packed_coeff_v2 = dict(rope_timing_packed_coeff_v2)
        rope_timing_packed_coeff_v2b = dict(rope_timing_packed_coeff_v2b)
        _check_rope_timing_dict(label, "reference-qhead", rope_timing_reference)
        _check_rope_timing_dict(label, "kvhead-tile", rope_timing_kvhead)
        _check_rope_timing_dict(label, "rope-coeff-reference", rope_timing_coeff_reference)
        _check_rope_timing_dict(label, "rope-packed-coeff-head-tile", rope_timing_packed_coeff)
        _check_rope_timing_dict(label, "rope-packed-coeff-head-tile-v2", rope_timing_packed_coeff_v2)
        _check_rope_timing_dict(label, "rope-packed-coeff-head-tile-v2b", rope_timing_packed_coeff_v2b)

        print(
            f"score_wk_int4_rope_{label}_reference_qhead "
            f"max_abs={rope_reference_metrics['max_abs']:.6e} mean_abs={rope_reference_metrics['mean_abs']:.6e} "
            f"cosine={rope_reference_metrics['cosine']:.6f} rel={rope_reference_metrics['relative_error']:.6e} "
            f"profile_total_ms={float(rope_timing_reference['score_total_ms']):.6f}"
        )
        print(
            f"score_wk_int4_rope_{label}_kvhead_tile "
            f"max_abs={rope_kvhead_metrics['max_abs']:.6e} mean_abs={rope_kvhead_metrics['mean_abs']:.6e} "
            f"cosine={rope_kvhead_metrics['cosine']:.6f} rel={rope_kvhead_metrics['relative_error']:.6e} "
            f"vs_reference_kernel_max_abs={rope_kvhead_reference_metrics['max_abs']:.6e} "
            f"profile_total_ms={float(rope_timing_kvhead['score_total_ms']):.6f} "
            f"wk_tile_ms={float(rope_timing_kvhead['wk_dequant_or_tile_ms']):.6f} "
            f"rescue_ms={float(rope_timing_kvhead['rescue_correction_ms']):.6f}"
        )
        print(
            f"score_wk_int4_rope_{label}_rope_coeff_reference "
            f"max_abs={rope_coeff_reference_metrics['max_abs']:.6e} mean_abs={rope_coeff_reference_metrics['mean_abs']:.6e} "
            f"cosine={rope_coeff_reference_metrics['cosine']:.6f} rel={rope_coeff_reference_metrics['relative_error']:.6e} "
            f"profile_total_ms={float(rope_timing_coeff_reference['score_total_ms']):.6f}"
        )
        print(
            f"score_wk_int4_rope_{label}_rope_packed_coeff_head_tile "
            f"max_abs_vs_dense={rope_packed_coeff_metrics['max_abs']:.6e} mean_abs_vs_dense={rope_packed_coeff_metrics['mean_abs']:.6e} "
            f"vs_coeff_reference_max_abs={rope_packed_coeff_reference_metrics['max_abs']:.6e} "
            f"profile_total_ms={float(rope_timing_packed_coeff['score_total_ms']):.6f} "
            f"wk_tile_ms={float(rope_timing_packed_coeff['wk_dequant_or_tile_ms']):.6f} "
            f"rescue_ms={float(rope_timing_packed_coeff['rescue_correction_ms']):.6f}"
        )
        print(
            f"score_wk_int4_rope_{label}_rope_packed_coeff_head_tile_v2 "
            f"max_abs_vs_dense={rope_packed_coeff_v2_metrics['max_abs']:.6e} mean_abs_vs_dense={rope_packed_coeff_v2_metrics['mean_abs']:.6e} "
            f"vs_v1_max_abs={rope_packed_coeff_v2_reference_metrics['max_abs']:.6e} "
            f"profile_total_ms={float(rope_timing_packed_coeff_v2['score_total_ms']):.6f} "
            f"wk_tile_ms={float(rope_timing_packed_coeff_v2['wk_dequant_or_tile_ms']):.6f} "
            f"rescue_ms={float(rope_timing_packed_coeff_v2['rescue_correction_ms']):.6f}"
        )
        print(
            f"score_wk_int4_rope_{label}_rope_packed_coeff_head_tile_v2b "
            f"max_abs_vs_dense={rope_packed_coeff_v2b_metrics['max_abs']:.6e} mean_abs_vs_dense={rope_packed_coeff_v2b_metrics['mean_abs']:.6e} "
            f"vs_v1_max_abs={rope_packed_coeff_v2b_reference_metrics['max_abs']:.6e} "
            f"profile_total_ms={float(rope_timing_packed_coeff_v2b['score_total_ms']):.6f} "
            f"wk_tile_ms={float(rope_timing_packed_coeff_v2b['wk_dequant_or_tile_ms']):.6f} "
            f"rescue_ms={float(rope_timing_packed_coeff_v2b['rescue_correction_ms']):.6f}"
        )
        if rope_packed_dot_env_metrics is not None:
            print(
                f"score_wk_int4_rope_{label}_packed_dot_env "
                f"scalar_vs_dp4a_max_abs={rope_packed_dot_env_metrics['max_abs']:.6e} "
                f"scalar_vs_dp4a_rel={rope_packed_dot_env_metrics['relative_error']:.6e}"
            )
        if rope_packed_v2_dot_env_metrics is not None:
            print(
                f"score_wk_int4_rope_{label}_packed_dot_env_v2 "
                f"scalar_vs_dp4a_max_abs={rope_packed_v2_dot_env_metrics['max_abs']:.6e} "
                f"scalar_vs_dp4a_rel={rope_packed_v2_dot_env_metrics['relative_error']:.6e} "
                f"v2_vs_v1_dp4a_max_abs={rope_packed_v2_vs_v1_dp4a_metrics['max_abs']:.6e}"
            )
        if rope_packed_v2b_dot_env_metrics is not None:
            print(
                f"score_wk_int4_rope_{label}_packed_dot_env_v2b "
                f"scalar_vs_dp4a_max_abs={rope_packed_v2b_dot_env_metrics['max_abs']:.6e} "
                f"scalar_vs_dp4a_rel={rope_packed_v2b_dot_env_metrics['relative_error']:.6e} "
                f"v2b_vs_v1_dp4a_max_abs={rope_packed_v2b_vs_v1_dp4a_metrics['max_abs']:.6e}"
            )

        if rope_reference_metrics["max_abs"] > float(args.score_atol):
            raise AssertionError(
                f"score_wk_int4_rope {label} reference-qhead mismatch exceeds tolerance: "
                f"max_abs={rope_reference_metrics['max_abs']:.6e}, score_atol={float(args.score_atol):.6e}"
            )
        if rope_kvhead_metrics["max_abs"] > float(args.score_atol) or rope_kvhead_reference_metrics["max_abs"] > float(args.score_atol):
            raise AssertionError(
                f"score_wk_int4_rope {label} kvhead-tile mismatch exceeds tolerance: "
                f"ref_max_abs={rope_kvhead_metrics['max_abs']:.6e}, "
                f"kernel_max_abs={rope_kvhead_reference_metrics['max_abs']:.6e}, "
                f"score_atol={float(args.score_atol):.6e}"
            )
        if rope_coeff_reference_metrics["max_abs"] > float(args.score_atol):
            raise AssertionError(
                f"score_wk_int4_rope {label} rope-coeff-reference mismatch exceeds tolerance: "
                f"max_abs={rope_coeff_reference_metrics['max_abs']:.6e}, score_atol={float(args.score_atol):.6e}"
            )
        if rope_packed_coeff_reference_metrics["max_abs"] > float(args.score_atol):
            raise AssertionError(
                f"score_wk_int4_rope {label} rope-packed-coeff-head-tile mismatch exceeds tolerance: "
                f"coeff_reference_max_abs={rope_packed_coeff_reference_metrics['max_abs']:.6e}, "
                f"score_atol={float(args.score_atol):.6e}"
            )
        if rope_packed_coeff_v2_reference_metrics["max_abs"] > float(args.score_atol):
            raise AssertionError(
                f"score_wk_int4_rope {label} rope-packed-coeff-head-tile-v2 mismatch exceeds tolerance: "
                f"v1_max_abs={rope_packed_coeff_v2_reference_metrics['max_abs']:.6e}, "
                f"score_atol={float(args.score_atol):.6e}"
            )
        if rope_packed_coeff_v2b_reference_metrics["max_abs"] > float(args.score_atol):
            raise AssertionError(
                f"score_wk_int4_rope {label} rope-packed-coeff-head-tile-v2b mismatch exceeds tolerance: "
                f"v1_max_abs={rope_packed_coeff_v2b_reference_metrics['max_abs']:.6e}, "
                f"score_atol={float(args.score_atol):.6e}"
            )
        if rope_packed_dot_env_metrics is not None and rope_packed_dot_env_metrics["max_abs"] > 0.0:
            raise AssertionError(
                f"score_wk_int4_rope {label} packed-dot scalar fallback diverged from DP4A: "
                f"max_abs={rope_packed_dot_env_metrics['max_abs']:.6e}"
            )
        if rope_packed_v2_dot_env_metrics is not None and rope_packed_v2_dot_env_metrics["max_abs"] > 0.0:
            raise AssertionError(
                f"score_wk_int4_rope {label} packed-dot scalar fallback diverged from DP4A for v2: "
                f"max_abs={rope_packed_v2_dot_env_metrics['max_abs']:.6e}"
            )
        if rope_packed_v2b_dot_env_metrics is not None and rope_packed_v2b_dot_env_metrics["max_abs"] > 0.0:
            raise AssertionError(
                f"score_wk_int4_rope {label} packed-dot scalar fallback diverged from DP4A for v2b: "
                f"max_abs={rope_packed_v2b_dot_env_metrics['max_abs']:.6e}"
            )
        if rope_packed_v2_vs_v1_dp4a_metrics is not None and rope_packed_v2_vs_v1_dp4a_metrics["max_abs"] > float(args.score_atol):
            raise AssertionError(
                f"score_wk_int4_rope {label} v2 DP4A diverged from v1 DP4A: "
                f"max_abs={rope_packed_v2_vs_v1_dp4a_metrics['max_abs']:.6e}, "
                f"score_atol={float(args.score_atol):.6e}"
            )
        if rope_packed_v2b_vs_v1_dp4a_metrics is not None and rope_packed_v2b_vs_v1_dp4a_metrics["max_abs"] > float(args.score_atol):
            raise AssertionError(
                f"score_wk_int4_rope {label} v2b DP4A diverged from v1 DP4A: "
                f"max_abs={rope_packed_v2b_vs_v1_dp4a_metrics['max_abs']:.6e}, "
                f"score_atol={float(args.score_atol):.6e}"
            )
        if rope_reference_profile_metrics["max_abs"] > 0.0:
            raise AssertionError(
                f"score_wk_int4_rope_profiled {label} reference-qhead diverged from unprofiled: "
                f"max_abs={rope_reference_profile_metrics['max_abs']:.6e}"
            )
        if rope_kvhead_profile_metrics["max_abs"] > 0.0:
            raise AssertionError(
                f"score_wk_int4_rope_profiled {label} kvhead-tile diverged from unprofiled: "
                f"max_abs={rope_kvhead_profile_metrics['max_abs']:.6e}"
            )
        if rope_coeff_reference_profile_metrics["max_abs"] > 0.0:
            raise AssertionError(
                f"score_wk_int4_rope_profiled {label} rope-coeff-reference diverged from unprofiled: "
                f"max_abs={rope_coeff_reference_profile_metrics['max_abs']:.6e}"
            )
        if rope_packed_coeff_profile_metrics["max_abs"] > 0.0:
            raise AssertionError(
                f"score_wk_int4_rope_profiled {label} rope-packed-coeff-head-tile diverged from unprofiled: "
                f"max_abs={rope_packed_coeff_profile_metrics['max_abs']:.6e}"
            )
        if rope_packed_coeff_v2_profile_metrics["max_abs"] > 0.0:
            raise AssertionError(
                f"score_wk_int4_rope_profiled {label} rope-packed-coeff-head-tile-v2 diverged from unprofiled: "
                f"max_abs={rope_packed_coeff_v2_profile_metrics['max_abs']:.6e}"
            )
        if rope_packed_coeff_v2b_profile_metrics["max_abs"] > 0.0:
            raise AssertionError(
                f"score_wk_int4_rope_profiled {label} rope-packed-coeff-head-tile-v2b diverged from unprofiled: "
                f"max_abs={rope_packed_coeff_v2b_profile_metrics['max_abs']:.6e}"
            )

        batch_generator = torch.Generator(device=device)
        batch_generator.manual_seed(int(args.seed) + 4049 + int(num_heads_case))
        batch_sizes = (1, 2, 4) if label == "mha" else (2, 4)
        for batch_size in batch_sizes:
            q_batch_cases = []
            token_positions_cases = []
            current_position_cases = []
            for batch_idx in range(batch_size):
                if batch_idx == 0:
                    q_batch_cases.append(q_case.contiguous())
                else:
                    q_batch_cases.append(
                        torch.randn(
                            q_case.shape,
                            device=device,
                            dtype=q_case.dtype,
                            generator=batch_generator,
                        ).contiguous()
                    )
                token_positions_cases.append((token_positions + batch_idx).contiguous())
                current_position_cases.append(torch.tensor(int(current_position.item()) + batch_idx, device=device, dtype=torch.long))
            q_batch = torch.stack(q_batch_cases, dim=0).contiguous()
            token_positions_batch = torch.stack(token_positions_cases, dim=0).contiguous()
            current_positions_batch = torch.stack(current_position_cases, dim=0).contiguous()
            score_batch = _run_rope_batch_backend(
                q_batch,
                num_heads_case,
                token_positions_batch,
                current_positions_batch,
            )
            score_batch_profiled, rope_timing_batch = _run_rope_batch_backend(
                q_batch,
                num_heads_case,
                token_positions_batch,
                current_positions_batch,
                profiled=True,
            )
            score_batch_ref = torch.stack(
                [
                    _run_rope_backend(
                        q_batch[batch_idx],
                        num_heads_case,
                        "rope-packed-coeff-head-tile",
                        token_positions_case=token_positions_batch[batch_idx],
                        current_position_case=current_positions_batch[batch_idx:batch_idx + 1],
                    )
                    for batch_idx in range(batch_size)
                ],
                dim=0,
            ).contiguous()
            rope_batch_metrics = _metrics(score_batch, score_batch_ref)
            rope_batch_profile_metrics = _metrics(score_batch_profiled, score_batch)
            rope_timing_batch = dict(rope_timing_batch)
            _check_rope_timing_dict(
                f"{label}_batch{batch_size}",
                "rope-packed-coeff-head-tile",
                rope_timing_batch,
            )
            print(
                f"score_wk_int4_rope_{label}_batch{batch_size}_rope_packed_coeff_head_tile "
                f"max_abs_vs_per_batch={rope_batch_metrics['max_abs']:.6e} "
                f"mean_abs_vs_per_batch={rope_batch_metrics['mean_abs']:.6e} "
                f"profile_total_ms={float(rope_timing_batch['score_total_ms']):.6f} "
                f"wk_tile_ms={float(rope_timing_batch['wk_dequant_or_tile_ms']):.6f} "
                f"rescue_ms={float(rope_timing_batch['rescue_correction_ms']):.6f}"
            )
            if rope_batch_metrics["max_abs"] > float(args.score_atol):
                raise AssertionError(
                    f"score_wk_int4_rope_batch {label} B{batch_size} diverged from per-batch packed backend: "
                    f"max_abs={rope_batch_metrics['max_abs']:.6e}, score_atol={float(args.score_atol):.6e}"
                )
            if rope_batch_profile_metrics["max_abs"] > 0.0:
                raise AssertionError(
                    f"score_wk_int4_rope_batch_profiled {label} B{batch_size} diverged from unprofiled: "
                    f"max_abs={rope_batch_profile_metrics['max_abs']:.6e}"
                )

            if label == "mha":
                score_batch_v2 = _run_rope_batch_backend(
                    q_batch,
                    num_heads_case,
                    token_positions_batch,
                    current_positions_batch,
                    backend_name="rope-packed-coeff-head-tile-v2",
                )
                score_batch_v2_profiled, rope_timing_batch_v2 = _run_rope_batch_backend(
                    q_batch,
                    num_heads_case,
                    token_positions_batch,
                    current_positions_batch,
                    backend_name="rope-packed-coeff-head-tile-v2",
                    profiled=True,
                )
                rope_batch_v2_metrics = _metrics(score_batch_v2, score_batch_ref)
                rope_batch_v2_profile_metrics = _metrics(score_batch_v2_profiled, score_batch_v2)
                rope_timing_batch_v2 = dict(rope_timing_batch_v2)
                _check_rope_timing_dict(
                    f"{label}_batch{batch_size}_v2",
                    "rope-packed-coeff-head-tile-v2",
                    rope_timing_batch_v2,
                )
                print(
                    f"score_wk_int4_rope_{label}_batch{batch_size}_rope_packed_coeff_head_tile_v2 "
                    f"max_abs_vs_per_batch={rope_batch_v2_metrics['max_abs']:.6e} "
                    f"mean_abs_vs_per_batch={rope_batch_v2_metrics['mean_abs']:.6e} "
                    f"profile_total_ms={float(rope_timing_batch_v2['score_total_ms']):.6f} "
                    f"wk_tile_ms={float(rope_timing_batch_v2['wk_dequant_or_tile_ms']):.6f} "
                    f"rescue_ms={float(rope_timing_batch_v2['rescue_correction_ms']):.6f}"
                )
                if rope_batch_v2_metrics["max_abs"] > float(args.score_atol):
                    raise AssertionError(
                        f"score_wk_int4_rope_batch {label} B{batch_size} v2 diverged from per-batch packed backend: "
                        f"max_abs={rope_batch_v2_metrics['max_abs']:.6e}, score_atol={float(args.score_atol):.6e}"
                    )
                if rope_batch_v2_profile_metrics["max_abs"] > 0.0:
                    raise AssertionError(
                        f"score_wk_int4_rope_batch_profiled {label} B{batch_size} v2 diverged from unprofiled: "
                        f"max_abs={rope_batch_v2_profile_metrics['max_abs']:.6e}"
                    )

                score_batch_v2b = _run_rope_batch_backend(
                    q_batch,
                    num_heads_case,
                    token_positions_batch,
                    current_positions_batch,
                    backend_name="rope-packed-coeff-head-tile-v2b",
                )
                score_batch_v2b_profiled, rope_timing_batch_v2b = _run_rope_batch_backend(
                    q_batch,
                    num_heads_case,
                    token_positions_batch,
                    current_positions_batch,
                    backend_name="rope-packed-coeff-head-tile-v2b",
                    profiled=True,
                )
                rope_batch_v2b_metrics = _metrics(score_batch_v2b, score_batch_ref)
                rope_batch_v2b_profile_metrics = _metrics(score_batch_v2b_profiled, score_batch_v2b)
                rope_timing_batch_v2b = dict(rope_timing_batch_v2b)
                _check_rope_timing_dict(
                    f"{label}_batch{batch_size}_v2b",
                    "rope-packed-coeff-head-tile-v2b",
                    rope_timing_batch_v2b,
                )
                print(
                    f"score_wk_int4_rope_{label}_batch{batch_size}_rope_packed_coeff_head_tile_v2b "
                    f"max_abs_vs_per_batch={rope_batch_v2b_metrics['max_abs']:.6e} "
                    f"mean_abs_vs_per_batch={rope_batch_v2b_metrics['mean_abs']:.6e} "
                    f"profile_total_ms={float(rope_timing_batch_v2b['score_total_ms']):.6f} "
                    f"wk_tile_ms={float(rope_timing_batch_v2b['wk_dequant_or_tile_ms']):.6f} "
                    f"rescue_ms={float(rope_timing_batch_v2b['rescue_correction_ms']):.6f}"
                )
                if rope_batch_v2b_metrics["max_abs"] > float(args.score_atol):
                    raise AssertionError(
                        f"score_wk_int4_rope_batch {label} B{batch_size} v2b diverged from per-batch packed backend: "
                        f"max_abs={rope_batch_v2b_metrics['max_abs']:.6e}, score_atol={float(args.score_atol):.6e}"
                    )
                if rope_batch_v2b_profile_metrics["max_abs"] > 0.0:
                    raise AssertionError(
                        f"score_wk_int4_rope_batch_profiled {label} B{batch_size} v2b diverged from unprofiled: "
                        f"max_abs={rope_batch_v2b_profile_metrics['max_abs']:.6e}"
                    )

            if label == "mha" and batch_size in (2, 4):
                previous_packed_dot_backend = os.environ.get("HS_BLOCK_W4A2_ROPE_PACKED_DOT_BACKEND")
                try:
                    for packed_dot_backend in ("scalar", "dp4a"):
                        os.environ["HS_BLOCK_W4A2_ROPE_PACKED_DOT_BACKEND"] = packed_dot_backend
                        score_batch_multi = _run_rope_batch_multi_arena_backend(
                            q_batch,
                            num_heads_case,
                            token_positions_batch,
                            current_positions_batch,
                        )
                        score_batch_multi_profiled, rope_timing_multi = _run_rope_batch_multi_arena_backend(
                            q_batch,
                            num_heads_case,
                            token_positions_batch,
                            current_positions_batch,
                            profiled=True,
                        )
                        score_batch_multi_ref = torch.stack(
                            [
                                _run_rope_backend(
                                    q_batch[batch_idx],
                                    num_heads_case,
                                    "rope-packed-coeff-head-tile",
                                    token_positions_case=token_positions_batch[batch_idx],
                                    current_position_case=current_positions_batch[batch_idx:batch_idx + 1],
                                )
                                for batch_idx in range(batch_size)
                            ],
                            dim=0,
                        ).contiguous()
                        rope_batch_multi_metrics = _metrics(score_batch_multi, score_batch_multi_ref)
                        rope_batch_multi_profile_metrics = _metrics(score_batch_multi_profiled, score_batch_multi)
                        rope_timing_multi = dict(rope_timing_multi)
                        _check_rope_timing_dict(
                            f"{label}_multi_arena_batch{batch_size}_{packed_dot_backend}",
                            "rope-packed-coeff-head-tile",
                            rope_timing_multi,
                        )
                        print(
                            f"score_wk_int4_rope_{label}_multi_arena_batch{batch_size}_{packed_dot_backend} "
                            f"max_abs_vs_per_batch={rope_batch_multi_metrics['max_abs']:.6e} "
                            f"mean_abs_vs_per_batch={rope_batch_multi_metrics['mean_abs']:.6e} "
                            f"profile_total_ms={float(rope_timing_multi['score_total_ms']):.6f} "
                            f"wk_tile_ms={float(rope_timing_multi['wk_dequant_or_tile_ms']):.6f} "
                            f"rescue_ms={float(rope_timing_multi['rescue_correction_ms']):.6f}"
                        )
                        if rope_batch_multi_metrics["max_abs"] > float(args.score_atol):
                            raise AssertionError(
                                f"score_wk_int4_rope_batch_multi_arena {label} B{batch_size} {packed_dot_backend} "
                                "diverged from per-batch packed backend: "
                                f"max_abs={rope_batch_multi_metrics['max_abs']:.6e}, "
                                f"score_atol={float(args.score_atol):.6e}"
                            )
                        if rope_batch_multi_profile_metrics["max_abs"] > 0.0:
                            raise AssertionError(
                                f"score_wk_int4_rope_batch_multi_arena_profiled {label} B{batch_size} "
                                f"{packed_dot_backend} diverged from unprofiled: "
                                f"max_abs={rope_batch_multi_profile_metrics['max_abs']:.6e}"
                            )

                        score_batch_multi_v2 = _run_rope_batch_multi_arena_backend(
                            q_batch,
                            num_heads_case,
                            token_positions_batch,
                            current_positions_batch,
                            backend_name="rope-packed-coeff-head-tile-v2",
                        )
                        score_batch_multi_v2_profiled, rope_timing_multi_v2 = _run_rope_batch_multi_arena_backend(
                            q_batch,
                            num_heads_case,
                            token_positions_batch,
                            current_positions_batch,
                            backend_name="rope-packed-coeff-head-tile-v2",
                            profiled=True,
                        )
                        rope_batch_multi_v2_metrics = _metrics(score_batch_multi_v2, score_batch_multi_ref)
                        rope_batch_multi_v2_profile_metrics = _metrics(score_batch_multi_v2_profiled, score_batch_multi_v2)
                        rope_timing_multi_v2 = dict(rope_timing_multi_v2)
                        _check_rope_timing_dict(
                            f"{label}_multi_arena_batch{batch_size}_{packed_dot_backend}_v2",
                            "rope-packed-coeff-head-tile-v2",
                            rope_timing_multi_v2,
                        )
                        print(
                            f"score_wk_int4_rope_{label}_multi_arena_batch{batch_size}_{packed_dot_backend}_v2 "
                            f"max_abs_vs_per_batch={rope_batch_multi_v2_metrics['max_abs']:.6e} "
                            f"mean_abs_vs_per_batch={rope_batch_multi_v2_metrics['mean_abs']:.6e} "
                            f"profile_total_ms={float(rope_timing_multi_v2['score_total_ms']):.6f} "
                            f"wk_tile_ms={float(rope_timing_multi_v2['wk_dequant_or_tile_ms']):.6f} "
                            f"rescue_ms={float(rope_timing_multi_v2['rescue_correction_ms']):.6f}"
                        )
                        if rope_batch_multi_v2_metrics["max_abs"] > float(args.score_atol):
                            raise AssertionError(
                                f"score_wk_int4_rope_batch_multi_arena {label} B{batch_size} {packed_dot_backend} v2 "
                                "diverged from per-batch packed backend: "
                                f"max_abs={rope_batch_multi_v2_metrics['max_abs']:.6e}, "
                                f"score_atol={float(args.score_atol):.6e}"
                            )
                        if rope_batch_multi_v2_profile_metrics["max_abs"] > 0.0:
                            raise AssertionError(
                                f"score_wk_int4_rope_batch_multi_arena_profiled {label} B{batch_size} "
                                f"{packed_dot_backend} v2 diverged from unprofiled: "
                                f"max_abs={rope_batch_multi_v2_profile_metrics['max_abs']:.6e}"
                            )

                        score_batch_multi_v2b = _run_rope_batch_multi_arena_backend(
                            q_batch,
                            num_heads_case,
                            token_positions_batch,
                            current_positions_batch,
                            backend_name="rope-packed-coeff-head-tile-v2b",
                        )
                        score_batch_multi_v2b_profiled, rope_timing_multi_v2b = _run_rope_batch_multi_arena_backend(
                            q_batch,
                            num_heads_case,
                            token_positions_batch,
                            current_positions_batch,
                            backend_name="rope-packed-coeff-head-tile-v2b",
                            profiled=True,
                        )
                        rope_batch_multi_v2b_metrics = _metrics(score_batch_multi_v2b, score_batch_multi_ref)
                        rope_batch_multi_v2b_profile_metrics = _metrics(score_batch_multi_v2b_profiled, score_batch_multi_v2b)
                        rope_timing_multi_v2b = dict(rope_timing_multi_v2b)
                        _check_rope_timing_dict(
                            f"{label}_multi_arena_batch{batch_size}_{packed_dot_backend}_v2b",
                            "rope-packed-coeff-head-tile-v2b",
                            rope_timing_multi_v2b,
                        )
                        print(
                            f"score_wk_int4_rope_{label}_multi_arena_batch{batch_size}_{packed_dot_backend}_v2b "
                            f"max_abs_vs_per_batch={rope_batch_multi_v2b_metrics['max_abs']:.6e} "
                            f"mean_abs_vs_per_batch={rope_batch_multi_v2b_metrics['mean_abs']:.6e} "
                            f"profile_total_ms={float(rope_timing_multi_v2b['score_total_ms']):.6f} "
                            f"wk_tile_ms={float(rope_timing_multi_v2b['wk_dequant_or_tile_ms']):.6f} "
                            f"rescue_ms={float(rope_timing_multi_v2b['rescue_correction_ms']):.6f}"
                        )
                        if rope_batch_multi_v2b_metrics["max_abs"] > float(args.score_atol):
                            raise AssertionError(
                                f"score_wk_int4_rope_batch_multi_arena {label} B{batch_size} {packed_dot_backend} v2b "
                                "diverged from per-batch packed backend: "
                                f"max_abs={rope_batch_multi_v2b_metrics['max_abs']:.6e}, "
                                f"score_atol={float(args.score_atol):.6e}"
                            )
                        if rope_batch_multi_v2b_profile_metrics["max_abs"] > 0.0:
                            raise AssertionError(
                                f"score_wk_int4_rope_batch_multi_arena_profiled {label} B{batch_size} "
                                f"{packed_dot_backend} v2b diverged from unprofiled: "
                                f"max_abs={rope_batch_multi_v2b_profile_metrics['max_abs']:.6e}"
                            )
                        if batch_size == 2:
                            score_batch_single_arena = _run_rope_batch_backend(
                                q_batch,
                                num_heads_case,
                                token_positions_batch,
                                current_positions_batch,
                            )
                            rope_batch_single_vs_multi_metrics = _metrics(score_batch_multi, score_batch_single_arena)
                            if rope_batch_single_vs_multi_metrics["max_abs"] > 0.0:
                                raise AssertionError(
                                    f"score_wk_int4_rope_batch_multi_arena {label} B{batch_size} {packed_dot_backend} "
                                    "diverged from single-arena batch backend: "
                                    f"max_abs={rope_batch_single_vs_multi_metrics['max_abs']:.6e}"
                                )
                            score_batch_single_arena_v2 = _run_rope_batch_backend(
                                q_batch,
                                num_heads_case,
                                token_positions_batch,
                                current_positions_batch,
                                backend_name="rope-packed-coeff-head-tile-v2",
                            )
                            rope_batch_single_vs_multi_v2_metrics = _metrics(
                                score_batch_multi_v2,
                                score_batch_single_arena_v2,
                            )
                            if rope_batch_single_vs_multi_v2_metrics["max_abs"] > 0.0:
                                raise AssertionError(
                                    f"score_wk_int4_rope_batch_multi_arena {label} B{batch_size} {packed_dot_backend} v2 "
                                    "diverged from single-arena batch backend: "
                                    f"max_abs={rope_batch_single_vs_multi_v2_metrics['max_abs']:.6e}"
                                )
                            score_batch_single_arena_v2b = _run_rope_batch_backend(
                                q_batch,
                                num_heads_case,
                                token_positions_batch,
                                current_positions_batch,
                                backend_name="rope-packed-coeff-head-tile-v2b",
                            )
                            rope_batch_single_vs_multi_v2b_metrics = _metrics(
                                score_batch_multi_v2b,
                                score_batch_single_arena_v2b,
                            )
                            if rope_batch_single_vs_multi_v2b_metrics["max_abs"] > 0.0:
                                raise AssertionError(
                                    f"score_wk_int4_rope_batch_multi_arena {label} B{batch_size} {packed_dot_backend} v2b "
                                    "diverged from single-arena batch backend: "
                                    f"max_abs={rope_batch_single_vs_multi_v2b_metrics['max_abs']:.6e}"
                                )
                finally:
                    if previous_packed_dot_backend is None:
                        os.environ.pop("HS_BLOCK_W4A2_ROPE_PACKED_DOT_BACKEND", None)
                    else:
                        os.environ["HS_BLOCK_W4A2_ROPE_PACKED_DOT_BACKEND"] = previous_packed_dot_backend

    try:
        for group_size in (1, 2, 4, 8):
            num_heads_case = int(args.num_kv_heads) * group_size
            if num_heads_case <= 0:
                continue
            label = "mha" if group_size == 1 else f"gqa_group{group_size}"
            q_case = torch.randn(num_heads_case, args.head_dim, device=device, dtype=torch.float16)
            _run_rope_score_case(label, q_case, num_heads_case)
            rope_benchmark_cases.append((label, q_case, num_heads_case))

        q_empty = torch.randn(args.num_kv_heads, args.head_dim, device=device, dtype=torch.float16)
        empty_rope_scores = _run_rope_backend(
            q_empty,
            args.num_kv_heads,
            "reference-qhead",
            token_positions_case=token_positions[:0].contiguous(),
            current_position_case=current_position,
            encoded_len_case=0,
        )
        if empty_rope_scores.shape != (args.num_kv_heads, 0):
            raise AssertionError(f"empty RoPE score shape mismatch: {tuple(empty_rope_scores.shape)}")
        if empty_rope_scores.dtype != torch.float32 or empty_rope_scores.device != metadata.payload_view.arena.device:
            raise AssertionError("empty RoPE scores must be float32 on the CUDA input device")

        def _expect_rope_score_error(
            label: str,
            bad_token_positions: torch.Tensor,
            bad_current_position: torch.Tensor,
            expected_substring: str,
        ) -> None:
            try:
                _run_rope_backend(
                    q_empty,
                    args.num_kv_heads,
                    "reference-qhead",
                    token_positions_case=bad_token_positions,
                    current_position_case=bad_current_position,
                    encoded_len_case=int(bad_token_positions.numel()),
                )
            except RuntimeError as exc:
                if expected_substring not in str(exc):
                    raise AssertionError(
                        f"RoPE validation {label} raised an unexpected error: {exc}"
                    ) from exc
            else:
                raise AssertionError(f"RoPE validation {label} did not fail")

        negative_token_positions = token_positions.clone()
        negative_token_positions[0] = -1
        _expect_rope_score_error(
            "negative token position",
            negative_token_positions,
            current_position,
            "token_positions must be >= 0",
        )
        high_token_positions = token_positions.clone()
        high_token_positions[-1] = rope_seq_len
        _expect_rope_score_error(
            "token position upper bound",
            high_token_positions,
            current_position,
            "token_positions.max() must be < cos.size(0)",
        )
        _expect_rope_score_error(
            "negative current position",
            token_positions,
            torch.tensor([-1], device=device, dtype=torch.long),
            "current_position_ids[0] must be >= 0",
        )
        _expect_rope_score_error(
            "current position upper bound",
            token_positions,
            torch.tensor([rope_seq_len], device=device, dtype=torch.long),
            "current_position_ids[0] must be < cos.size(0)",
        )

        os.environ["HS_BLOCK_W4A2_ROPE_VALIDATE"] = "0"

        def _fmt_bench_value(value) -> str:
            return "NA" if value is None else f"{float(value):.6f}"

        def _fmt_speedup(value) -> str:
            return "NA" if value is None else f"{float(value):.3f}"

        for label, q_case, num_heads_case in rope_benchmark_cases:
            reference_qhead_ms = _benchmark_cuda_call_ms(
                lambda q_case=q_case, num_heads_case=num_heads_case: _run_rope_backend(
                    q_case,
                    num_heads_case,
                    "reference-qhead",
                )
            )
            kvhead_tile_ms = _benchmark_cuda_call_ms(
                lambda q_case=q_case, num_heads_case=num_heads_case: _run_rope_backend(
                    q_case,
                    num_heads_case,
                    "kvhead-tile",
                )
            )
            rope_coeff_head_tile_ms = None
            if int(num_heads_case) == int(args.num_kv_heads):
                rope_coeff_head_tile_ms = _benchmark_cuda_call_ms(
                    lambda q_case=q_case, num_heads_case=num_heads_case: _run_rope_backend(
                        q_case,
                        num_heads_case,
                        "rope-coeff-head-tile",
                    )
                )
            rope_packed_coeff_head_tile_ms = _benchmark_cuda_call_ms(
                lambda q_case=q_case, num_heads_case=num_heads_case: _run_rope_backend(
                    q_case,
                    num_heads_case,
                    "rope-packed-coeff-head-tile",
                )
            )
            packed_coeff_vs_kvhead_speedup = kvhead_tile_ms / max(rope_packed_coeff_head_tile_ms, 1e-12)
            packed_coeff_vs_coeff_head_tile_speedup = (
                rope_coeff_head_tile_ms / max(rope_packed_coeff_head_tile_ms, 1e-12)
                if rope_coeff_head_tile_ms is not None
                else None
            )
            print(
                f"score_wk_int4_rope_benchmark_{label} "
                f"reference_qhead_ms={reference_qhead_ms:.6f} "
                f"kvhead_tile_ms={kvhead_tile_ms:.6f} "
                f"rope_coeff_head_tile_ms={_fmt_bench_value(rope_coeff_head_tile_ms)} "
                f"rope_packed_coeff_head_tile_ms={rope_packed_coeff_head_tile_ms:.6f} "
                f"packed_coeff_vs_kvhead_speedup={_fmt_speedup(packed_coeff_vs_kvhead_speedup)} "
                f"packed_coeff_vs_coeff_head_tile_speedup={_fmt_speedup(packed_coeff_vs_coeff_head_tile_speedup)}"
            )
    finally:
        if rope_validate_prev is None:
            os.environ.pop("HS_BLOCK_W4A2_ROPE_VALIDATE", None)
        else:
            os.environ["HS_BLOCK_W4A2_ROPE_VALIDATE"] = rope_validate_prev

    hidden_coeffs = _hidden_coeff_from_query(q)
    hot_rescue_old = _score_hot_rescue_from_hidden_coeffs(metadata, hidden_coeffs)
    hot_only = _score_hot_from_hidden_coeffs(metadata, hidden_coeffs)
    hot_only_native = _score_hot_from_native_hidden_coeffs_int4(metadata, hidden_coeffs)
    hot_only_compact_native_tile = _score_hot_from_compact_native_tile_hidden_coeffs_int4(
        metadata_compact,
        hidden_coeffs,
    )
    rescue_only = _score_rescue_from_hidden_coeffs(metadata, hidden_coeffs)
    cold_only = _score_cold_from_hidden_coeffs_int2(metadata, hidden_coeffs)
    cold_only_compact_native_tile = _score_cold_from_compact_native_tile_hidden_coeffs_int2(
        metadata_compact,
        hidden_coeffs,
    )
    hot_rescue_split = hot_only + rescue_only
    full_score_old_split = cold_only + hot_rescue_old
    full_score_new_split = cold_only + hot_only + rescue_only
    score_ref_kernel = _score_from_metadata(metadata, q, backend_code=backend_codes["reference"])
    score_coeff_int2 = _score_from_metadata(metadata, q, backend_code=backend_codes["coeff-int2"])
    score_coeff_int2_native_tile = _score_from_metadata(
        metadata,
        q,
        backend_code=backend_codes["coeff-int2-native-tile"],
    )
    score_coeff_int2_native_tile_compact = _score_from_metadata(
        metadata_compact,
        q,
        backend_code=backend_codes["coeff-int2-native-tile"],
        use_legacy_native_staging=False,
    )
    score_coeff_int2_native_tile_hot_native = _score_from_metadata(
        metadata,
        q,
        backend_code=backend_codes["coeff-int2-native-tile"],
        hot_score_backend_code=hot_score_backend_codes["native-tile"],
    )
    score_coeff_int2_native_tile_hot_native_compact = _score_from_metadata(
        metadata_compact,
        q,
        backend_code=backend_codes["coeff-int2-native-tile"],
        hot_score_backend_code=hot_score_backend_codes["native-tile"],
        use_legacy_native_staging=False,
    )
    score_dp4a = _score_from_metadata(metadata, q, backend_code=backend_codes["dp4a"])
    if metadata_compact.native_staging is not None:
        raise AssertionError("Compact-native-tile score path should not populate legacy native staging")
    score_ref_metrics = _metrics(score_ref_kernel, score_ref)
    score_coeff_int2_metrics = _metrics(score_coeff_int2, score_ref)
    score_coeff_int2_native_tile_metrics = _metrics(score_coeff_int2_native_tile, score_ref)
    score_coeff_int2_native_tile_hot_native_metrics = _metrics(score_coeff_int2_native_tile_hot_native, score_ref)
    score_dp4a_metrics = _metrics(score_dp4a, score_ref)
    score_coeff_vs_ref_kernel_metrics = _metrics(score_coeff_int2, score_ref_kernel)
    score_backend_metrics = _metrics(score_dp4a, score_ref_kernel)
    score_coeff_vs_dp4a_metrics = _metrics(score_coeff_int2, score_dp4a)
    score_native_tile_vs_coeff_metrics = _metrics(score_coeff_int2_native_tile, score_coeff_int2)
    score_compact_native_tile_vs_legacy_metrics = _metrics(
        score_coeff_int2_native_tile_compact,
        score_coeff_int2_native_tile,
    )
    score_compact_native_tile_hot_native_vs_legacy_metrics = _metrics(
        score_coeff_int2_native_tile_hot_native_compact,
        score_coeff_int2_native_tile_hot_native,
    )
    score_hot_native_tile_vs_compact_metrics = _metrics(hot_only_native, hot_only)
    score_hot_compact_native_tile_vs_legacy_metrics = _metrics(
        hot_only_compact_native_tile,
        hot_only_native,
    )
    score_cold_compact_native_tile_vs_reference_metrics = _metrics(
        cold_only_compact_native_tile,
        cold_only,
    )
    score_full_hot_native_tile_vs_compact_metrics = _metrics(
        score_coeff_int2_native_tile_hot_native,
        score_coeff_int2_native_tile,
    )
    hot_rescue_split_metrics = _metrics(hot_rescue_split, hot_rescue_old)
    full_score_old_split_metrics = _metrics(full_score_old_split, score_coeff_int2)
    full_score_new_split_metrics = _metrics(full_score_new_split, score_coeff_int2)
    full_score_native_tile_split_metrics = _metrics(full_score_new_split, score_coeff_int2_native_tile)
    full_score_native_hot_split_metrics = _metrics(cold_only + hot_only_native + rescue_only, score_coeff_int2_native_tile_hot_native)
    full_score_split_compare_metrics = _metrics(full_score_new_split, full_score_old_split)
    print(
        "score_hot_rescue_split "
        f"max_abs={hot_rescue_split_metrics['max_abs']:.6e} mean_abs={hot_rescue_split_metrics['mean_abs']:.6e} "
        f"cosine={hot_rescue_split_metrics['cosine']:.6f} rel={hot_rescue_split_metrics['relative_error']:.6e}"
    )
    print(
        "score_full_old_split "
        f"max_abs={full_score_old_split_metrics['max_abs']:.6e} mean_abs={full_score_old_split_metrics['mean_abs']:.6e} "
        f"cosine={full_score_old_split_metrics['cosine']:.6f} rel={full_score_old_split_metrics['relative_error']:.6e}"
    )
    print(
        "score_full_new_split "
        f"max_abs={full_score_new_split_metrics['max_abs']:.6e} mean_abs={full_score_new_split_metrics['mean_abs']:.6e} "
        f"cosine={full_score_new_split_metrics['cosine']:.6f} rel={full_score_new_split_metrics['relative_error']:.6e}"
    )
    print(
        "score_full_split_compare "
        f"max_abs={full_score_split_compare_metrics['max_abs']:.6e} mean_abs={full_score_split_compare_metrics['mean_abs']:.6e} "
        f"cosine={full_score_split_compare_metrics['cosine']:.6f} rel={full_score_split_compare_metrics['relative_error']:.6e}"
    )
    print(
        "score_hot_native_tile_vs_compact "
        f"max_abs={score_hot_native_tile_vs_compact_metrics['max_abs']:.6e} mean_abs={score_hot_native_tile_vs_compact_metrics['mean_abs']:.6e} "
        f"cosine={score_hot_native_tile_vs_compact_metrics['cosine']:.6f} rel={score_hot_native_tile_vs_compact_metrics['relative_error']:.6e}"
    )
    print(
        "score_compact_native_tile_vs_legacy "
        f"max_abs={score_compact_native_tile_vs_legacy_metrics['max_abs']:.6e} mean_abs={score_compact_native_tile_vs_legacy_metrics['mean_abs']:.6e} "
        f"cosine={score_compact_native_tile_vs_legacy_metrics['cosine']:.6f} rel={score_compact_native_tile_vs_legacy_metrics['relative_error']:.6e}"
    )
    print(
        "score_compact_native_tile_hot_native_vs_legacy "
        f"max_abs={score_compact_native_tile_hot_native_vs_legacy_metrics['max_abs']:.6e} "
        f"mean_abs={score_compact_native_tile_hot_native_vs_legacy_metrics['mean_abs']:.6e} "
        f"cosine={score_compact_native_tile_hot_native_vs_legacy_metrics['cosine']:.6f} "
        f"rel={score_compact_native_tile_hot_native_vs_legacy_metrics['relative_error']:.6e}"
    )
    print(
        "score_hot_compact_native_tile_vs_legacy "
        f"max_abs={score_hot_compact_native_tile_vs_legacy_metrics['max_abs']:.6e} mean_abs={score_hot_compact_native_tile_vs_legacy_metrics['mean_abs']:.6e} "
        f"cosine={score_hot_compact_native_tile_vs_legacy_metrics['cosine']:.6f} rel={score_hot_compact_native_tile_vs_legacy_metrics['relative_error']:.6e}"
    )
    print(
        "score_cold_compact_native_tile_vs_reference "
        f"max_abs={score_cold_compact_native_tile_vs_reference_metrics['max_abs']:.6e} "
        f"mean_abs={score_cold_compact_native_tile_vs_reference_metrics['mean_abs']:.6e} "
        f"cosine={score_cold_compact_native_tile_vs_reference_metrics['cosine']:.6f} "
        f"rel={score_cold_compact_native_tile_vs_reference_metrics['relative_error']:.6e}"
    )
    print(
        "score_ref "
        f"max_abs={score_ref_metrics['max_abs']:.6e} mean_abs={score_ref_metrics['mean_abs']:.6e} "
        f"cosine={score_ref_metrics['cosine']:.6f} rel={score_ref_metrics['relative_error']:.6e}"
    )
    print(
        "score_coeff_int2 "
        f"max_abs={score_coeff_int2_metrics['max_abs']:.6e} mean_abs={score_coeff_int2_metrics['mean_abs']:.6e} "
        f"cosine={score_coeff_int2_metrics['cosine']:.6f} rel={score_coeff_int2_metrics['relative_error']:.6e}"
    )
    print(
        "score_coeff_int2_native_tile "
        f"max_abs={score_coeff_int2_native_tile_metrics['max_abs']:.6e} mean_abs={score_coeff_int2_native_tile_metrics['mean_abs']:.6e} "
        f"cosine={score_coeff_int2_native_tile_metrics['cosine']:.6f} rel={score_coeff_int2_native_tile_metrics['relative_error']:.6e}"
    )
    print(
        "score_coeff_int2_native_tile_hot_native "
        f"max_abs={score_coeff_int2_native_tile_hot_native_metrics['max_abs']:.6e} mean_abs={score_coeff_int2_native_tile_hot_native_metrics['mean_abs']:.6e} "
        f"cosine={score_coeff_int2_native_tile_hot_native_metrics['cosine']:.6f} rel={score_coeff_int2_native_tile_hot_native_metrics['relative_error']:.6e}"
    )
    print(
        "score_dp4a "
        f"max_abs={score_dp4a_metrics['max_abs']:.6e} mean_abs={score_dp4a_metrics['mean_abs']:.6e} "
        f"cosine={score_dp4a_metrics['cosine']:.6f} rel={score_dp4a_metrics['relative_error']:.6e}"
    )
    print(
        "score_coeff_vs_reference_kernel "
        f"max_abs={score_coeff_vs_ref_kernel_metrics['max_abs']:.6e} mean_abs={score_coeff_vs_ref_kernel_metrics['mean_abs']:.6e} "
        f"cosine={score_coeff_vs_ref_kernel_metrics['cosine']:.6f} rel={score_coeff_vs_ref_kernel_metrics['relative_error']:.6e}"
    )
    print(
        "score_backend_compare "
        f"max_abs={score_backend_metrics['max_abs']:.6e} mean_abs={score_backend_metrics['mean_abs']:.6e} "
        f"cosine={score_backend_metrics['cosine']:.6f} rel={score_backend_metrics['relative_error']:.6e}"
    )
    print(
        "score_coeff_vs_dp4a "
        f"max_abs={score_coeff_vs_dp4a_metrics['max_abs']:.6e} mean_abs={score_coeff_vs_dp4a_metrics['mean_abs']:.6e} "
        f"cosine={score_coeff_vs_dp4a_metrics['cosine']:.6f} rel={score_coeff_vs_dp4a_metrics['relative_error']:.6e}"
    )
    print(
        "score_native_tile_vs_coeff_int2 "
        f"max_abs={score_native_tile_vs_coeff_metrics['max_abs']:.6e} mean_abs={score_native_tile_vs_coeff_metrics['mean_abs']:.6e} "
        f"cosine={score_native_tile_vs_coeff_metrics['cosine']:.6f} rel={score_native_tile_vs_coeff_metrics['relative_error']:.6e}"
    )
    print(
        "score_full_native_tile_split "
        f"max_abs={full_score_native_tile_split_metrics['max_abs']:.6e} mean_abs={full_score_native_tile_split_metrics['mean_abs']:.6e} "
        f"cosine={full_score_native_tile_split_metrics['cosine']:.6f} rel={full_score_native_tile_split_metrics['relative_error']:.6e}"
    )
    print(
        "score_full_hot_native_tile_vs_compact "
        f"max_abs={score_full_hot_native_tile_vs_compact_metrics['max_abs']:.6e} mean_abs={score_full_hot_native_tile_vs_compact_metrics['mean_abs']:.6e} "
        f"cosine={score_full_hot_native_tile_vs_compact_metrics['cosine']:.6f} rel={score_full_hot_native_tile_vs_compact_metrics['relative_error']:.6e}"
    )
    print(
        "score_full_hot_native_tile_split "
        f"max_abs={full_score_native_hot_split_metrics['max_abs']:.6e} mean_abs={full_score_native_hot_split_metrics['mean_abs']:.6e} "
        f"cosine={full_score_native_hot_split_metrics['cosine']:.6f} rel={full_score_native_hot_split_metrics['relative_error']:.6e}"
    )
    if (
        score_ref_metrics["max_abs"] > float(args.score_atol)
        or score_coeff_int2_metrics["max_abs"] > float(args.score_atol)
        or score_coeff_int2_native_tile_metrics["max_abs"] > float(args.score_atol)
        or score_coeff_int2_native_tile_hot_native_metrics["max_abs"] > float(args.score_atol)
        or score_dp4a_metrics["max_abs"] > float(args.score_atol)
        or score_coeff_vs_dp4a_metrics["max_abs"] > float(args.score_atol)
        or score_native_tile_vs_coeff_metrics["max_abs"] > float(args.score_atol)
        or score_compact_native_tile_vs_legacy_metrics["max_abs"] > float(args.score_atol)
        or score_compact_native_tile_hot_native_vs_legacy_metrics["max_abs"] > float(args.score_atol)
        or score_hot_native_tile_vs_compact_metrics["max_abs"] > float(args.score_atol)
        or score_hot_compact_native_tile_vs_legacy_metrics["max_abs"] > float(args.score_atol)
        or score_cold_compact_native_tile_vs_reference_metrics["max_abs"] > float(args.score_atol)
        or hot_rescue_split_metrics["max_abs"] > float(args.score_atol)
        or full_score_old_split_metrics["max_abs"] > float(args.score_atol)
        or full_score_new_split_metrics["max_abs"] > float(args.score_atol)
        or full_score_native_tile_split_metrics["max_abs"] > float(args.score_atol)
        or score_full_hot_native_tile_vs_compact_metrics["max_abs"] > float(args.score_atol)
        or full_score_native_hot_split_metrics["max_abs"] > float(args.score_atol)
        or full_score_split_compare_metrics["max_abs"] > float(args.score_atol)
    ):
        raise AssertionError(
            "block_w4a2 score mismatch exceeds tolerance: "
            f"ref_max_abs={score_ref_metrics['max_abs']:.6e}, "
            f"coeff_int2_max_abs={score_coeff_int2_metrics['max_abs']:.6e}, "
            f"coeff_int2_native_tile_max_abs={score_coeff_int2_native_tile_metrics['max_abs']:.6e}, "
            f"coeff_int2_native_tile_hot_native_max_abs={score_coeff_int2_native_tile_hot_native_metrics['max_abs']:.6e}, "
            f"dp4a_max_abs={score_dp4a_metrics['max_abs']:.6e}, "
            f"coeff_vs_dp4a_max_abs={score_coeff_vs_dp4a_metrics['max_abs']:.6e}, "
            f"native_tile_vs_coeff_max_abs={score_native_tile_vs_coeff_metrics['max_abs']:.6e}, "
            f"compact_native_tile_vs_legacy_max_abs={score_compact_native_tile_vs_legacy_metrics['max_abs']:.6e}, "
            f"compact_native_tile_hot_native_vs_legacy_max_abs={score_compact_native_tile_hot_native_vs_legacy_metrics['max_abs']:.6e}, "
            f"hot_native_tile_vs_compact_max_abs={score_hot_native_tile_vs_compact_metrics['max_abs']:.6e}, "
            f"hot_compact_native_tile_vs_legacy_max_abs={score_hot_compact_native_tile_vs_legacy_metrics['max_abs']:.6e}, "
            f"cold_compact_native_tile_vs_reference_max_abs={score_cold_compact_native_tile_vs_reference_metrics['max_abs']:.6e}, "
            f"hot_rescue_split_max_abs={hot_rescue_split_metrics['max_abs']:.6e}, "
            f"full_old_split_max_abs={full_score_old_split_metrics['max_abs']:.6e}, "
            f"full_new_split_max_abs={full_score_new_split_metrics['max_abs']:.6e}, "
            f"full_native_tile_split_max_abs={full_score_native_tile_split_metrics['max_abs']:.6e}, "
            f"full_hot_native_tile_vs_compact_max_abs={score_full_hot_native_tile_vs_compact_metrics['max_abs']:.6e}, "
            f"full_hot_native_tile_split_max_abs={full_score_native_hot_split_metrics['max_abs']:.6e}, "
            f"full_split_compare_max_abs={full_score_split_compare_metrics['max_abs']:.6e}, "
            f"score_atol={float(args.score_atol):.6e}"
        )

    synthetic_hot_tail = _make_synthetic_native_staging(
        hidden_dim=128,
        hot_k=2,
        seq_token_blocks=2,
        encoded_len=69,
        hot_pattern="random",
    )
    synthetic_hot_tail.hot_dim_block_ids[0, 1] = -1
    synthetic_hot_hidden_coeffs = torch.randn((num_heads, 128), device=device, dtype=torch.float32)
    synthetic_hot_tail_scores = _score_hot_from_staging(
        synthetic_hot_tail,
        synthetic_hot_hidden_coeffs,
        encoded_len=69,
    )
    synthetic_hot_tail_ref = _reconstruct_hidden_from_staging(
        synthetic_hot_tail,
        hidden_dim=128,
        encoded_len=69,
        rescue_approx=False,
    )["hot_hidden"]
    synthetic_hot_tail_expected = torch.einsum("hd,td->ht", synthetic_hot_hidden_coeffs.float(), synthetic_hot_tail_ref)
    synthetic_hot_tail_metrics = _metrics(synthetic_hot_tail_scores, synthetic_hot_tail_expected)
    print(
        "score_hot_native_tail_invalid_slot "
        f"max_abs={synthetic_hot_tail_metrics['max_abs']:.6e} mean_abs={synthetic_hot_tail_metrics['mean_abs']:.6e} "
        f"cosine={synthetic_hot_tail_metrics['cosine']:.6f} rel={synthetic_hot_tail_metrics['relative_error']:.6e}"
    )
    if synthetic_hot_tail_metrics["max_abs"] > float(args.score_atol):
        raise AssertionError(
            "native hot score synthetic tail/invalid-slot mismatch exceeds tolerance: "
            f"max_abs={synthetic_hot_tail_metrics['max_abs']:.6e}, score_atol={float(args.score_atol):.6e}"
        )

    nibble_staging = _make_synthetic_native_staging(
        hidden_dim=64,
        hot_k=1,
        seq_token_blocks=1,
        encoded_len=5,
        hot_pattern="concentrated",
    )
    nibble_staging.hot_q4.zero_()
    nibble_staging.hot_scale.fill_(2.0)
    nibble_staging.hot_min.zero_()
    nibble_staging.hot_dim_block_ids.zero_()
    nibble_staging.hot_q4[0, 0, :5, 0] = 0xC3
    nibble_hidden_coeffs = torch.zeros((num_heads, 64), device=device, dtype=torch.float32)
    nibble_hidden_coeffs[:, 0] = 1.5
    nibble_hidden_coeffs[:, 1] = -0.5
    nibble_scores = _score_hot_from_staging(nibble_staging, nibble_hidden_coeffs, encoded_len=5)
    nibble_expected = torch.full(
        (num_heads, 5),
        (1.5 * 3.0 + (-0.5) * 12.0) / 2.0,
        device=device,
        dtype=torch.float32,
    )
    nibble_metrics = _metrics(nibble_scores, nibble_expected)
    print(
        "score_hot_native_nibble_order "
        f"max_abs={nibble_metrics['max_abs']:.6e} mean_abs={nibble_metrics['mean_abs']:.6e} "
        f"cosine={nibble_metrics['cosine']:.6f} rel={nibble_metrics['relative_error']:.6e}"
    )
    if nibble_metrics["max_abs"] > float(args.score_atol):
        raise AssertionError(
            "native hot score nibble-order mismatch exceeds tolerance: "
            f"max_abs={nibble_metrics['max_abs']:.6e}, score_atol={float(args.score_atol):.6e}"
        )

    profiled_softmax_scale = 0.75
    profiled_score_cases = (
        ("reference", "compact"),
        ("dp4a", "compact"),
        ("coeff-int2", "compact"),
        ("coeff-int2-native-tile", "compact"),
        ("coeff-int2-native-tile", "native-tile"),
    )
    for backend_name, hot_score_backend_name in profiled_score_cases:
        backend_code = backend_codes[backend_name]
        hot_score_backend_code = hot_score_backend_codes[hot_score_backend_name]
        score_plain = _score_from_metadata(
            metadata,
            q,
            backend_code=backend_code,
            softmax_scale=profiled_softmax_scale,
            hot_score_backend_code=hot_score_backend_code,
        )
        score_profiled, timing_dict = _score_profiled_from_metadata(
            metadata,
            q,
            backend_code=backend_code,
            softmax_scale=profiled_softmax_scale,
            hot_score_backend_code=hot_score_backend_code,
        )
        timing_dict = dict(timing_dict)
        profiled_metrics = _metrics(score_profiled, score_plain)
        print(
            f"score_profiled_{backend_name}_{hot_score_backend_name} "
            f"max_abs={profiled_metrics['max_abs']:.6e} mean_abs={profiled_metrics['mean_abs']:.6e} "
            f"total_ms={float(timing_dict['score_total_ms']):.6f} hidden_coeff_ms={float(timing_dict['score_hidden_coeff_ms']):.6f} "
            f"hot_ms={float(timing_dict['score_hot_from_hidden_coeff_ms']):.6f} "
            f"hot_compact_ms={float(timing_dict['score_hot_compact_ms']):.6f} "
            f"hot_native_tile_ms={float(timing_dict['score_hot_native_tile_ms']):.6f} "
            f"rescue_ms={float(timing_dict['score_rescue_from_hidden_coeff_ms']):.6f} "
            f"hot_rescue_ms={float(timing_dict['score_hot_rescue_from_hidden_coeff_ms']):.6f} "
            f"cold_dp4a_ms={float(timing_dict['score_cold_dp4a_ms']):.6f} "
            f"cold_coeff_int2_ms={float(timing_dict['score_cold_coeff_int2_ms']):.6f} "
            f"cold_coeff_int2_native_tile_ms={float(timing_dict['score_cold_coeff_int2_native_tile_ms']):.6f} "
            f"scale_ms={float(timing_dict['score_softmax_scale_ms']):.6f}"
        )
        if not torch.allclose(score_profiled, score_plain, atol=float(args.score_atol), rtol=0.0):
            raise AssertionError(
                f"Profiled score output mismatch for backend={backend_name}, hot_backend={hot_score_backend_name}: "
                f"max_abs={profiled_metrics['max_abs']:.6e}, score_atol={float(args.score_atol):.6e}"
            )
        missing_keys = [key for key in REQUIRED_SCORE_BREAKDOWN_KEYS if key not in timing_dict]
        if missing_keys:
            raise AssertionError(
                f"Profiled score timing_dict is missing keys for backend={backend_name}, hot_backend={hot_score_backend_name}: {missing_keys}"
            )
        for key in REQUIRED_SCORE_BREAKDOWN_KEYS:
            value = float(timing_dict[key])
            if value < 0.0:
                raise AssertionError(
                    f"Profiled score timing must be non-negative for backend={backend_name}, hot_backend={hot_score_backend_name}: {key}={value}"
                )
        if backend_name == "dp4a" and "score_cold_dp4a_ms" not in timing_dict:
            raise AssertionError("Expected score_cold_dp4a_ms in dp4a profiled timing_dict")
        if backend_name == "coeff-int2" and "score_cold_coeff_int2_ms" not in timing_dict:
            raise AssertionError("Expected score_cold_coeff_int2_ms in coeff-int2 profiled timing_dict")
        if backend_name == "coeff-int2-native-tile" and "score_cold_coeff_int2_native_tile_ms" not in timing_dict:
            raise AssertionError(
                "Expected score_cold_coeff_int2_native_tile_ms in coeff-int2-native-tile profiled timing_dict"
            )
        if hot_score_backend_name == "compact" and "score_hot_compact_ms" not in timing_dict:
            raise AssertionError("Expected score_hot_compact_ms in compact hot profiled timing_dict")
        if hot_score_backend_name == "native-tile" and "score_hot_native_tile_ms" not in timing_dict:
            raise AssertionError("Expected score_hot_native_tile_ms in native-tile hot profiled timing_dict")

    alpha = torch.softmax(score_ref.float(), dim=-1).contiguous()
    metadata_i64 = _clone_metadata_with_payload_offsets_dtype(metadata_compact, torch.int64)
    native_staging_debug = _reconstruct_hidden_from_native_staging(metadata)
    native_hidden_full_metrics = _metrics(
        native_staging_debug["full_hidden_exact"],
        decoded[: metadata.encoded_len].float(),
    )
    weighted_hidden_dense_ref = torch.einsum("ht,ti->hi", alpha.float(), decoded[: metadata.encoded_len].float())
    weighted_hidden_native_cold = torch.einsum("ht,ti->hi", alpha.float(), native_staging_debug["cold_hidden"])
    weighted_hidden_native_hot = torch.einsum("ht,ti->hi", alpha.float(), native_staging_debug["hot_hidden"])
    weighted_hidden_native_rescue_exact = torch.einsum("ht,ti->hi", alpha.float(), native_staging_debug["rescue_delta_exact"])
    weighted_hidden_native_rescue_mode = torch.einsum(
        "ht,ti->hi",
        alpha.float(),
        native_staging_debug["rescue_delta_approx"] if block_optimized_rescue_approx else native_staging_debug["rescue_delta_exact"],
    )
    weighted_hidden_native_exact = weighted_hidden_native_cold + weighted_hidden_native_hot + weighted_hidden_native_rescue_exact
    weighted_hidden_native_mode = weighted_hidden_native_cold + weighted_hidden_native_hot + weighted_hidden_native_rescue_mode
    weighted_hidden_reference = _weighted_hidden_from_metadata(
        metadata,
        alpha,
        weighted_backend_code=value_weighted_backend_codes["reference"],
    )
    weighted_hidden_block = _weighted_hidden_from_metadata(
        metadata,
        alpha,
        weighted_backend_code=value_weighted_backend_codes["block"],
    )
    weighted_hidden_block_optimized = _weighted_hidden_from_metadata(
        metadata,
        alpha,
        weighted_backend_code=value_weighted_backend_codes["block-optimized"],
    )
    weighted_hidden_block_optimized_compact = _weighted_hidden_from_metadata(
        metadata_compact,
        alpha,
        weighted_backend_code=value_weighted_backend_codes["block-optimized"],
        use_legacy_native_staging=False,
    )
    if metadata_compact.native_staging is not None:
        raise AssertionError("Compact-native-tile value path should not populate legacy native staging")

    ext.reset_debug_counters()
    _weighted_hidden_from_metadata(
        metadata,
        alpha,
        weighted_backend_code=value_weighted_backend_codes["block"],
    )
    block_backend_counters = _extension_debug_counters()
    if block_backend_counters.get("weighted_hidden_block_cuda_calls", 0) <= 0:
        raise AssertionError(f"Expected block backend to hit weighted_hidden_block_cuda, got {block_backend_counters}")
    if block_backend_counters.get("weighted_hidden_block_optimized_legacy_staging_calls", 0) != 0:
        raise AssertionError(f"Block backend should not hit legacy optimized kernel, got {block_backend_counters}")
    if block_backend_counters.get("weighted_hidden_block_optimized_compact_native_tile_calls", 0) != 0:
        raise AssertionError(f"Block backend should not hit compact-native-tile optimized kernel, got {block_backend_counters}")
    if block_backend_counters.get("transient_native_staging_build_calls", 0) != 0:
        raise AssertionError(f"Block backend should not build transient native staging, got {block_backend_counters}")

    ext.reset_debug_counters()
    _weighted_hidden_from_metadata(
        metadata,
        alpha,
        weighted_backend_code=value_weighted_backend_codes["block-optimized"],
        use_legacy_native_staging=True,
    )
    legacy_backend_counters = _extension_debug_counters()
    if legacy_backend_counters.get("weighted_hidden_block_optimized_legacy_staging_calls", 0) <= 0:
        raise AssertionError(f"Expected legacy native staging optimized path, got {legacy_backend_counters}")
    if legacy_backend_counters.get("weighted_hidden_block_cuda_calls", 0) != 0:
        raise AssertionError(f"Legacy native staging optimized path should not fallback to block kernel, got {legacy_backend_counters}")
    if legacy_backend_counters.get("weighted_hidden_block_optimized_compact_native_tile_calls", 0) != 0:
        raise AssertionError(f"Legacy native staging path should not count compact-native-tile optimized calls, got {legacy_backend_counters}")
    if legacy_backend_counters.get("transient_native_staging_build_calls", 0) != 0:
        raise AssertionError(f"Legacy native staging path should not build transient native staging, got {legacy_backend_counters}")

    ext.reset_debug_counters()
    _weighted_hidden_from_metadata(
        metadata_compact,
        alpha,
        weighted_backend_code=value_weighted_backend_codes["block-optimized"],
        use_legacy_native_staging=False,
    )
    compact_backend_counters = _extension_debug_counters()
    if compact_backend_counters.get("weighted_hidden_block_optimized_compact_native_tile_calls", 0) <= 0:
        raise AssertionError(f"Expected compact-native-tile optimized value path, got {compact_backend_counters}")
    if compact_backend_counters.get("weighted_hidden_block_optimized_legacy_staging_calls", 0) != 0:
        raise AssertionError(f"Compact-native-tile optimized value path should not hit legacy staging kernel, got {compact_backend_counters}")
    if compact_backend_counters.get("weighted_hidden_block_optimized_compact_native_tile_fallback_to_block_calls", 0) != 0:
        raise AssertionError(f"Compact-native-tile optimized value path should not fallback to block kernel, got {compact_backend_counters}")
    if compact_backend_counters.get("weighted_hidden_block_cuda_calls", 0) != 0:
        raise AssertionError(f"Compact-native-tile optimized value path should not call block kernel, got {compact_backend_counters}")
    if compact_backend_counters.get("transient_native_staging_build_calls", 0) != 0:
        raise AssertionError(f"Compact-native-tile optimized value path should not build transient native staging, got {compact_backend_counters}")

    ext.reset_debug_counters()
    _value_from_metadata(
        metadata_compact,
        alpha,
        wv_backend_code=value_wv_backend_codes["parallel"],
        weighted_backend_code=value_weighted_backend_codes["block-optimized"],
        use_legacy_native_staging=False,
    )
    compact_value_counters = _extension_debug_counters()
    if compact_value_counters.get("weighted_hidden_block_optimized_compact_native_tile_calls", 0) <= 0:
        raise AssertionError(f"Expected fused value path to hit compact-native-tile optimized weighted hidden, got {compact_value_counters}")
    if compact_value_counters.get("weighted_hidden_block_optimized_legacy_staging_calls", 0) != 0:
        raise AssertionError(f"Fused compact-native-tile value path should not hit legacy staging kernel, got {compact_value_counters}")
    if compact_value_counters.get("weighted_hidden_block_optimized_compact_native_tile_fallback_to_block_calls", 0) != 0:
        raise AssertionError(f"Fused compact-native-tile value path should not fallback to block kernel, got {compact_value_counters}")
    if compact_value_counters.get("weighted_hidden_block_cuda_calls", 0) != 0:
        raise AssertionError(f"Fused compact-native-tile value path should not call block kernel, got {compact_value_counters}")
    if compact_value_counters.get("transient_native_staging_build_calls", 0) != 0:
        raise AssertionError(f"Fused compact-native-tile value path should not build transient native staging, got {compact_value_counters}")

    prev_block_fallback_env = os.environ.get("HS_BLOCK_W4A2_ALLOW_BLOCK_OPT_COMPACT_FALLBACK")
    prev_transient_env = os.environ.get("HS_BLOCK_W4A2_ALLOW_TRANSIENT_NATIVE_STAGING")
    try:
        os.environ["HS_BLOCK_W4A2_ALLOW_BLOCK_OPT_COMPACT_FALLBACK"] = "0"
        os.environ["HS_BLOCK_W4A2_ALLOW_TRANSIENT_NATIVE_STAGING"] = "0"
        ext.reset_debug_counters()
        try:
            _weighted_hidden_from_metadata(
                metadata_compact,
                alpha,
                weighted_backend_code=value_weighted_backend_codes["block-optimized"],
                head_group=16,
                use_legacy_native_staging=False,
            )
            raise AssertionError("Expected unsupported head_group compact-native-tile path to fail when fallback is disabled")
        except RuntimeError:
            pass
        no_fallback_counters = _extension_debug_counters()
        if no_fallback_counters.get("weighted_hidden_block_optimized_compact_native_tile_fallback_to_block_calls", 0) != 0:
            raise AssertionError(f"Fallback-disabled compact-native-tile path should not fallback, got {no_fallback_counters}")
        if no_fallback_counters.get("transient_native_staging_build_calls", 0) != 0:
            raise AssertionError(f"Fallback-disabled compact-native-tile path should not build transient native staging, got {no_fallback_counters}")

        os.environ["HS_BLOCK_W4A2_ALLOW_BLOCK_OPT_COMPACT_FALLBACK"] = "1"
        ext.reset_debug_counters()
        _weighted_hidden_from_metadata(
            metadata_compact,
            alpha,
            weighted_backend_code=value_weighted_backend_codes["block-optimized"],
            head_group=16,
            use_legacy_native_staging=False,
        )
        fallback_counters = _extension_debug_counters()
        if fallback_counters.get("weighted_hidden_block_optimized_compact_native_tile_fallback_to_block_calls", 0) <= 0:
            raise AssertionError(f"Expected compact-native-tile fallback counter to increment, got {fallback_counters}")
        if fallback_counters.get("weighted_hidden_block_cuda_calls", 0) <= 0:
            raise AssertionError(f"Expected compact-native-tile fallback to hit block kernel, got {fallback_counters}")
        if fallback_counters.get("transient_native_staging_build_calls", 0) != 0:
            raise AssertionError(f"Fallback-to-block path should not build transient native staging, got {fallback_counters}")
    finally:
        if prev_block_fallback_env is None:
            os.environ.pop("HS_BLOCK_W4A2_ALLOW_BLOCK_OPT_COMPACT_FALLBACK", None)
        else:
            os.environ["HS_BLOCK_W4A2_ALLOW_BLOCK_OPT_COMPACT_FALLBACK"] = prev_block_fallback_env
        if prev_transient_env is None:
            os.environ.pop("HS_BLOCK_W4A2_ALLOW_TRANSIENT_NATIVE_STAGING", None)
        else:
            os.environ["HS_BLOCK_W4A2_ALLOW_TRANSIENT_NATIVE_STAGING"] = prev_transient_env

    weighted_hidden_block_optimized_hot_atomic = _weighted_hidden_from_metadata(
        metadata,
        alpha,
        weighted_backend_code=value_weighted_backend_codes["block-optimized"],
        cold_nosync=block_optimized_cold_nosync,
        hot_no_atomic=False,
    )
    weighted_hidden_block_optimized_hot_no_atomic = _weighted_hidden_from_metadata(
        metadata,
        alpha,
        weighted_backend_code=value_weighted_backend_codes["block-optimized"],
        cold_nosync=block_optimized_cold_nosync,
        hot_backend_code=hot_backend_codes["dense-no-atomic"],
    )
    weighted_hidden_block_optimized_hot_grouped_no_atomic = _weighted_hidden_from_metadata(
        metadata,
        alpha,
        weighted_backend_code=value_weighted_backend_codes["block-optimized"],
        cold_nosync=block_optimized_cold_nosync,
        hot_backend_code=hot_backend_codes["grouped-no-atomic"],
    )
    weighted_hidden_block_optimized_by_head_group = {}
    for head_group in (1, 2, 4, 8):
        weighted_hidden_block_optimized_by_head_group[head_group] = _weighted_hidden_from_metadata(
            metadata,
            alpha,
            weighted_backend_code=value_weighted_backend_codes["block-optimized"],
            head_group=head_group,
            cold_nosync=True,
            hot_backend_code=hot_backend_codes["atomic"],
        )
    weighted_hidden_block_optimized_cold_sync = _weighted_hidden_from_metadata(
        metadata,
        alpha,
        weighted_backend_code=value_weighted_backend_codes["block-optimized"],
        cold_nosync=False,
        hot_no_atomic=block_optimized_hot_no_atomic,
    )
    weighted_hidden_block_optimized_cold_nosync = _weighted_hidden_from_metadata(
        metadata,
        alpha,
        weighted_backend_code=value_weighted_backend_codes["block-optimized"],
        cold_nosync=True,
        hot_no_atomic=block_optimized_hot_no_atomic,
    )
    weighted_hidden_native_exact_metrics = _metrics(weighted_hidden_native_exact, weighted_hidden_reference)
    weighted_hidden_native_mode_metrics = _metrics(weighted_hidden_native_mode, weighted_hidden_reference)
    weighted_hidden_block_optimized_vs_native_mode_metrics = _metrics(weighted_hidden_block_optimized, weighted_hidden_native_mode)
    weighted_hidden_block_optimized_compact_vs_legacy_metrics = _metrics(
        weighted_hidden_block_optimized_compact,
        weighted_hidden_block_optimized,
    )
    weighted_hidden_reference_metrics = _metrics(weighted_hidden_reference, weighted_hidden_dense_ref)
    weighted_hidden_block_metrics = _metrics(weighted_hidden_block, weighted_hidden_dense_ref)
    weighted_hidden_block_optimized_metrics = _metrics(weighted_hidden_block_optimized, weighted_hidden_dense_ref)
    weighted_hidden_backend_metrics = _metrics(weighted_hidden_block, weighted_hidden_reference)
    weighted_hidden_block_optimized_backend_metrics = _metrics(weighted_hidden_block_optimized, weighted_hidden_reference)
    weighted_hidden_hot_atomic_compare_metrics = _metrics(
        weighted_hidden_block_optimized_hot_no_atomic,
        weighted_hidden_block_optimized_hot_atomic,
    )
    weighted_hidden_hot_grouped_atomic_compare_metrics = _metrics(
        weighted_hidden_block_optimized_hot_grouped_no_atomic,
        weighted_hidden_block_optimized_hot_atomic,
    )
    weighted_hidden_hot_grouped_dense_compare_metrics = _metrics(
        weighted_hidden_block_optimized_hot_grouped_no_atomic,
        weighted_hidden_block_optimized_hot_no_atomic,
    )
    weighted_hidden_head_group_compare_metrics = {
        head_group: _metrics(weighted_hidden_block_optimized_by_head_group[head_group], weighted_hidden_block_optimized_hot_atomic)
        for head_group in (1, 2, 4, 8)
    }
    weighted_hidden_cold_sync_compare_metrics = _metrics(
        weighted_hidden_block_optimized_cold_nosync,
        weighted_hidden_block_optimized_cold_sync,
    )
    print(
        "native_staging_full_reconstruct "
        f"max_abs={native_hidden_full_metrics['max_abs']:.6e} mean_abs={native_hidden_full_metrics['mean_abs']:.6e} "
        f"cosine={native_hidden_full_metrics['cosine']:.6f} rel={native_hidden_full_metrics['relative_error']:.6e}"
    )
    print(
        "weighted_hidden_native_exact_sum "
        f"max_abs={weighted_hidden_native_exact_metrics['max_abs']:.6e} mean_abs={weighted_hidden_native_exact_metrics['mean_abs']:.6e} "
        f"cosine={weighted_hidden_native_exact_metrics['cosine']:.6f} rel={weighted_hidden_native_exact_metrics['relative_error']:.6e}"
    )
    print(
        "weighted_hidden_native_mode_sum "
        f"max_abs={weighted_hidden_native_mode_metrics['max_abs']:.6e} mean_abs={weighted_hidden_native_mode_metrics['mean_abs']:.6e} "
        f"cosine={weighted_hidden_native_mode_metrics['cosine']:.6f} rel={weighted_hidden_native_mode_metrics['relative_error']:.6e}"
    )
    print(
        "weighted_hidden_block_optimized_vs_native_mode "
        f"max_abs={weighted_hidden_block_optimized_vs_native_mode_metrics['max_abs']:.6e} "
        f"mean_abs={weighted_hidden_block_optimized_vs_native_mode_metrics['mean_abs']:.6e} "
        f"cosine={weighted_hidden_block_optimized_vs_native_mode_metrics['cosine']:.6f} "
        f"rel={weighted_hidden_block_optimized_vs_native_mode_metrics['relative_error']:.6e}"
    )
    print(
        "weighted_hidden_block_optimized_compact_vs_legacy "
        f"max_abs={weighted_hidden_block_optimized_compact_vs_legacy_metrics['max_abs']:.6e} "
        f"mean_abs={weighted_hidden_block_optimized_compact_vs_legacy_metrics['mean_abs']:.6e} "
        f"cosine={weighted_hidden_block_optimized_compact_vs_legacy_metrics['cosine']:.6f} "
        f"rel={weighted_hidden_block_optimized_compact_vs_legacy_metrics['relative_error']:.6e}"
    )
    print(
        "weighted_hidden_native_component_norms "
        f"cold={float(weighted_hidden_native_cold.norm().item()):.6e} "
        f"hot={float(weighted_hidden_native_hot.norm().item()):.6e} "
        f"rescue_exact={float(weighted_hidden_native_rescue_exact.norm().item()):.6e} "
        f"rescue_mode={float(weighted_hidden_native_rescue_mode.norm().item()):.6e}"
    )
    print(
        "weighted_hidden_reference "
        f"max_abs={weighted_hidden_reference_metrics['max_abs']:.6e} mean_abs={weighted_hidden_reference_metrics['mean_abs']:.6e} "
        f"cosine={weighted_hidden_reference_metrics['cosine']:.6f} rel={weighted_hidden_reference_metrics['relative_error']:.6e}"
    )
    print(
        "weighted_hidden_block "
        f"max_abs={weighted_hidden_block_metrics['max_abs']:.6e} mean_abs={weighted_hidden_block_metrics['mean_abs']:.6e} "
        f"cosine={weighted_hidden_block_metrics['cosine']:.6f} rel={weighted_hidden_block_metrics['relative_error']:.6e}"
    )
    print(
        "weighted_hidden_backend_compare "
        f"max_abs={weighted_hidden_backend_metrics['max_abs']:.6e} mean_abs={weighted_hidden_backend_metrics['mean_abs']:.6e} "
        f"cosine={weighted_hidden_backend_metrics['cosine']:.6f} rel={weighted_hidden_backend_metrics['relative_error']:.6e}"
    )
    print(
        "weighted_hidden_block_optimized "
        f"max_abs={weighted_hidden_block_optimized_metrics['max_abs']:.6e} mean_abs={weighted_hidden_block_optimized_metrics['mean_abs']:.6e} "
        f"cosine={weighted_hidden_block_optimized_metrics['cosine']:.6f} rel={weighted_hidden_block_optimized_metrics['relative_error']:.6e}"
    )
    print(
        "weighted_hidden_block_optimized_compare "
        f"max_abs={weighted_hidden_block_optimized_backend_metrics['max_abs']:.6e} mean_abs={weighted_hidden_block_optimized_backend_metrics['mean_abs']:.6e} "
        f"cosine={weighted_hidden_block_optimized_backend_metrics['cosine']:.6f} rel={weighted_hidden_block_optimized_backend_metrics['relative_error']:.6e}"
    )
    print(
        "weighted_hidden_hot_atomic_compare "
        f"max_abs={weighted_hidden_hot_atomic_compare_metrics['max_abs']:.6e} mean_abs={weighted_hidden_hot_atomic_compare_metrics['mean_abs']:.6e} "
        f"cosine={weighted_hidden_hot_atomic_compare_metrics['cosine']:.6f} rel={weighted_hidden_hot_atomic_compare_metrics['relative_error']:.6e}"
    )
    print(
        "weighted_hidden_hot_grouped_atomic_compare "
        f"max_abs={weighted_hidden_hot_grouped_atomic_compare_metrics['max_abs']:.6e} mean_abs={weighted_hidden_hot_grouped_atomic_compare_metrics['mean_abs']:.6e} "
        f"cosine={weighted_hidden_hot_grouped_atomic_compare_metrics['cosine']:.6f} rel={weighted_hidden_hot_grouped_atomic_compare_metrics['relative_error']:.6e}"
    )
    print(
        "weighted_hidden_hot_grouped_dense_compare "
        f"max_abs={weighted_hidden_hot_grouped_dense_compare_metrics['max_abs']:.6e} mean_abs={weighted_hidden_hot_grouped_dense_compare_metrics['mean_abs']:.6e} "
        f"cosine={weighted_hidden_hot_grouped_dense_compare_metrics['cosine']:.6f} rel={weighted_hidden_hot_grouped_dense_compare_metrics['relative_error']:.6e}"
    )
    for head_group in (1, 2, 4, 8):
        head_group_metrics = weighted_hidden_head_group_compare_metrics[head_group]
        print(
            f"weighted_hidden_head_group_metadata_g{head_group} "
            f"shape={tuple(weighted_hidden_block_optimized_by_head_group[head_group].shape)} "
            f"max_abs={head_group_metrics['max_abs']:.6e} "
            f"mean_abs={head_group_metrics['mean_abs']:.6e} "
            f"cosine={head_group_metrics['cosine']:.6f} "
            f"rel={head_group_metrics['relative_error']:.6e}"
        )
    print(
        "weighted_hidden_cold_sync_compare "
        f"max_abs={weighted_hidden_cold_sync_compare_metrics['max_abs']:.6e} mean_abs={weighted_hidden_cold_sync_compare_metrics['mean_abs']:.6e} "
        f"cosine={weighted_hidden_cold_sync_compare_metrics['cosine']:.6f} rel={weighted_hidden_cold_sync_compare_metrics['relative_error']:.6e}"
    )
    if not torch.allclose(
        weighted_hidden_block_optimized_hot_no_atomic,
        weighted_hidden_block_optimized_hot_atomic,
        atol=float(args.value_atol),
        rtol=0.0,
    ):
        raise AssertionError(
            "block_w4a2 hot atomic/no-atomic mismatch exceeds tolerance: "
            f"max_abs={weighted_hidden_hot_atomic_compare_metrics['max_abs']:.6e}, "
            f"value_atol={float(args.value_atol):.6e}"
        )
    if not torch.allclose(
        weighted_hidden_block_optimized_hot_grouped_no_atomic,
        weighted_hidden_block_optimized_hot_atomic,
        atol=float(args.value_atol),
        rtol=0.0,
    ):
        raise AssertionError(
            "block_w4a2 hot grouped-no-atomic/atomic mismatch exceeds tolerance: "
            f"max_abs={weighted_hidden_hot_grouped_atomic_compare_metrics['max_abs']:.6e}, "
            f"value_atol={float(args.value_atol):.6e}"
        )
    if not torch.allclose(
        weighted_hidden_block_optimized_hot_grouped_no_atomic,
        weighted_hidden_block_optimized_hot_no_atomic,
        atol=float(args.value_atol),
        rtol=0.0,
    ):
        raise AssertionError(
            "block_w4a2 hot grouped-no-atomic/dense-no-atomic mismatch exceeds tolerance: "
            f"max_abs={weighted_hidden_hot_grouped_dense_compare_metrics['max_abs']:.6e}, "
            f"value_atol={float(args.value_atol):.6e}"
        )
    if not torch.allclose(
        weighted_hidden_block_optimized_cold_nosync,
        weighted_hidden_block_optimized_cold_sync,
        atol=float(args.value_atol),
        rtol=0.0,
    ):
        raise AssertionError(
            "block_w4a2 cold sync/no-sync mismatch exceeds tolerance: "
            f"max_abs={weighted_hidden_cold_sync_compare_metrics['max_abs']:.6e}, "
            f"value_atol={float(args.value_atol):.6e}"
        )
    for head_group in (1, 2, 4, 8):
        if not torch.allclose(
            weighted_hidden_block_optimized_by_head_group[head_group],
            weighted_hidden_block_optimized_hot_atomic,
            atol=float(args.value_atol),
            rtol=0.0,
        ):
            raise AssertionError(
                f"block_w4a2 metadata head_group={head_group} mismatch vs head_group=4 baseline: "
                f"max_abs={weighted_hidden_head_group_compare_metrics[head_group]['max_abs']:.6e}, "
                f"value_atol={float(args.value_atol):.6e}"
            )

    if (
        weighted_hidden_reference_metrics["max_abs"] > float(args.value_atol)
        or weighted_hidden_block_metrics["max_abs"] > float(args.value_atol)
        or weighted_hidden_backend_metrics["max_abs"] > float(args.value_atol)
        or weighted_hidden_block_optimized_compact_vs_legacy_metrics["max_abs"] > float(args.value_atol)
    ):
        raise AssertionError(
            "block_w4a2 weighted_hidden mismatch exceeds tolerance: "
            f"reference_max_abs={weighted_hidden_reference_metrics['max_abs']:.6e}, "
            f"block_max_abs={weighted_hidden_block_metrics['max_abs']:.6e}, "
            f"backend_max_abs={weighted_hidden_backend_metrics['max_abs']:.6e}, "
            f"compact_vs_legacy_max_abs={weighted_hidden_block_optimized_compact_vs_legacy_metrics['max_abs']:.6e}, "
            f"value_atol={float(args.value_atol):.6e}"
        )

    synthetic_hot_cases = (
        {
            "name": "small_random_tail_approx",
            "hidden_dim": 512,
            "hot_k": 4,
            "seq_token_blocks": 2,
            "encoded_len": 2 * 64 - 7,
            "hot_pattern": "random",
            "rescue_approx": True,
        },
        {
            "name": "large_random_tail_approx",
            "hidden_dim": 4096,
            "hot_k": 10,
            "seq_token_blocks": 8,
            "encoded_len": 8 * 64 - 13,
            "hot_pattern": "random",
            "rescue_approx": True,
        },
        {
            "name": "large_concentrated_tail_approx",
            "hidden_dim": 4096,
            "hot_k": 10,
            "seq_token_blocks": 8,
            "encoded_len": 8 * 64 - 5,
            "hot_pattern": "concentrated",
            "rescue_approx": True,
        },
        {
            "name": "small_concentrated_tail_exact",
            "hidden_dim": 512,
            "hot_k": 4,
            "seq_token_blocks": 3,
            "encoded_len": 3 * 64 - 11,
            "hot_pattern": "concentrated",
            "rescue_approx": False,
        },
    )
    for synthetic_case in synthetic_hot_cases:
        _run_grouped_hot_synthetic_case(**synthetic_case)

    weighted_hidden_head_group_cases = (
        {
            "name": "opt_like_32h_tail",
            "num_heads_local": 32,
            "hidden_dim": 4096,
            "hot_k": 10,
            "seq_token_blocks": 3,
            "encoded_len": 3 * 64 - 7,
            "rescue_k": 4,
            "rescue_approx": True,
            "hot_pattern": "random",
        },
        {
            "name": "ragged_30h_tail",
            "num_heads_local": 30,
            "hidden_dim": 512,
            "hot_k": 4,
            "seq_token_blocks": 2,
            "encoded_len": 2 * 64 - 9,
            "rescue_k": 3,
            "rescue_approx": True,
            "hot_pattern": "concentrated",
        },
    )
    for head_group_case in weighted_hidden_head_group_cases:
        _run_weighted_hidden_head_group_sweep_case(**head_group_case)

    v_ref_per_head = v_ref.permute(1, 0, 2).index_select(1, head_to_kv).contiguous()
    out_ref = torch.einsum("ht,thd->hd", alpha.float(), v_ref_per_head)
    value_outputs = {}
    value_output_metrics = {}
    for weighted_backend_name in ("reference", "block"):
        for value_backend_name in ("reference", "parallel"):
            key = f"{weighted_backend_name}_{value_backend_name}"
            value_outputs[key] = _value_from_metadata(
                metadata,
                alpha,
                wv_backend_code=value_wv_backend_codes[value_backend_name],
                weighted_backend_code=value_weighted_backend_codes[weighted_backend_name],
            )
            value_output_metrics[key] = _metrics(value_outputs[key], out_ref)
            print(
                f"value_{key} "
                f"max_abs={value_output_metrics[key]['max_abs']:.6e} mean_abs={value_output_metrics[key]['mean_abs']:.6e} "
                f"cosine={value_output_metrics[key]['cosine']:.6f} rel={value_output_metrics[key]['relative_error']:.6e}"
            )
            if value_output_metrics[key]["max_abs"] > float(args.value_atol):
                raise AssertionError(
                    "block_w4a2 value mismatch exceeds tolerance: "
                    f"backend={key}, max_abs={value_output_metrics[key]['max_abs']:.6e}, "
                    f"value_atol={float(args.value_atol):.6e}"
                )

    value_block_reference_metrics = _metrics(
        value_outputs["block_reference"],
        value_outputs["reference_reference"],
    )
    value_block_parallel_metrics = _metrics(
        value_outputs["block_parallel"],
        value_outputs["reference_parallel"],
    )
    print(
        "value_weighted_backend_compare_reference_wv "
        f"max_abs={value_block_reference_metrics['max_abs']:.6e} mean_abs={value_block_reference_metrics['mean_abs']:.6e} "
        f"cosine={value_block_reference_metrics['cosine']:.6f} rel={value_block_reference_metrics['relative_error']:.6e}"
    )
    print(
        "value_weighted_backend_compare_parallel_wv "
        f"max_abs={value_block_parallel_metrics['max_abs']:.6e} mean_abs={value_block_parallel_metrics['mean_abs']:.6e} "
        f"cosine={value_block_parallel_metrics['cosine']:.6f} rel={value_block_parallel_metrics['relative_error']:.6e}"
    )
    if (
        value_block_reference_metrics["max_abs"] > float(args.value_atol)
        or value_block_parallel_metrics["max_abs"] > float(args.value_atol)
    ):
        raise AssertionError(
            "block_w4a2 weighted backend changed value outputs beyond tolerance: "
            f"reference_wv_max_abs={value_block_reference_metrics['max_abs']:.6e}, "
            f"parallel_wv_max_abs={value_block_parallel_metrics['max_abs']:.6e}, "
            f"value_atol={float(args.value_atol):.6e}"
        )

    for value_backend_name in ("reference", "parallel"):
        key = f"block-optimized_{value_backend_name}"
        value_outputs[key] = _value_from_metadata(
            metadata,
            alpha,
            wv_backend_code=value_wv_backend_codes[value_backend_name],
            weighted_backend_code=value_weighted_backend_codes["block-optimized"],
        )
        value_output_metrics[key] = _metrics(value_outputs[key], out_ref)
        print(
            f"value_{key} "
            f"max_abs={value_output_metrics[key]['max_abs']:.6e} mean_abs={value_output_metrics[key]['mean_abs']:.6e} "
            f"cosine={value_output_metrics[key]['cosine']:.6f} rel={value_output_metrics[key]['relative_error']:.6e}"
        )
        compact_key = f"block-optimized-compact_{value_backend_name}"
        value_outputs[compact_key] = _value_from_metadata(
            metadata_compact,
            alpha,
            wv_backend_code=value_wv_backend_codes[value_backend_name],
            weighted_backend_code=value_weighted_backend_codes["block-optimized"],
            use_legacy_native_staging=False,
        )
        value_output_metrics[compact_key] = _metrics(value_outputs[compact_key], out_ref)
        compact_compare_metrics = _metrics(value_outputs[compact_key], value_outputs[key])
        print(
            f"value_{compact_key} "
            f"max_abs={value_output_metrics[compact_key]['max_abs']:.6e} "
            f"mean_abs={value_output_metrics[compact_key]['mean_abs']:.6e} "
            f"cosine={value_output_metrics[compact_key]['cosine']:.6f} "
            f"rel={value_output_metrics[compact_key]['relative_error']:.6e}"
        )
        print(
            f"value_{compact_key}_vs_legacy "
            f"max_abs={compact_compare_metrics['max_abs']:.6e} "
            f"mean_abs={compact_compare_metrics['mean_abs']:.6e} "
            f"cosine={compact_compare_metrics['cosine']:.6f} "
            f"rel={compact_compare_metrics['relative_error']:.6e}"
        )
        if compact_compare_metrics["max_abs"] > float(args.value_atol):
            raise AssertionError(
                "block_w4a2 compact-native-tile value output mismatch exceeds tolerance: "
                f"backend={compact_key}, max_abs={compact_compare_metrics['max_abs']:.6e}, "
                f"value_atol={float(args.value_atol):.6e}"
            )

    ext.reset_debug_counters()
    score_int32_debug = _score_from_metadata(
        metadata_compact,
        q,
        backend_code=backend_codes["coeff-int2-native-tile"],
        hot_score_backend_code=hot_score_backend_codes["native-tile"],
        use_legacy_native_staging=False,
    )
    weighted_hidden_int32_debug = _weighted_hidden_from_metadata(
        metadata_compact,
        alpha,
        weighted_backend_code=value_weighted_backend_codes["block-optimized"],
        use_legacy_native_staging=False,
    )
    counters_int32 = _extension_debug_counters()
    if counters_int32.get("payload_offset_dtype_int32_calls", 0) <= 0:
        raise AssertionError(f"Expected int32 payload-offset dispatch counters to increment, got {counters_int32}")
    if counters_int32.get("payload_offset_dtype_int64_calls", 0) != 0:
        raise AssertionError(f"Int32 compact path should not touch int64 payload-offset dispatch, got {counters_int32}")
    if counters_int32.get("payload_offset_runtime_cast_count", 0) != 0:
        raise AssertionError(f"Int32 compact path should not runtime-cast payload offsets, got {counters_int32}")
    if counters_int32.get("transient_native_staging_build_calls", 0) != 0:
        raise AssertionError(f"Int32 compact path should not build transient native staging, got {counters_int32}")

    ext.reset_debug_counters()
    score_int64_debug = _score_from_metadata(
        metadata_i64,
        q,
        backend_code=backend_codes["coeff-int2-native-tile"],
        hot_score_backend_code=hot_score_backend_codes["native-tile"],
        use_legacy_native_staging=False,
    )
    weighted_hidden_int64_debug = _weighted_hidden_from_metadata(
        metadata_i64,
        alpha,
        weighted_backend_code=value_weighted_backend_codes["block-optimized"],
        use_legacy_native_staging=False,
    )
    counters_int64 = _extension_debug_counters()
    if counters_int64.get("payload_offset_dtype_int64_calls", 0) <= 0:
        raise AssertionError(f"Expected int64 payload-offset dispatch counters to increment, got {counters_int64}")
    if counters_int64.get("payload_offset_dtype_int32_calls", 0) != 0:
        raise AssertionError(f"Int64 compact path should not touch int32 payload-offset dispatch, got {counters_int64}")
    if counters_int64.get("payload_offset_runtime_cast_count", 0) != 0:
        raise AssertionError(f"Int64 compact path should not runtime-cast payload offsets, got {counters_int64}")
    if counters_int64.get("transient_native_staging_build_calls", 0) != 0:
        raise AssertionError(f"Int64 compact path should not build transient native staging, got {counters_int64}")
    if not torch.allclose(score_int64_debug, score_int32_debug, atol=0.0, rtol=0.0):
        raise AssertionError("Int64 payload offsets changed compact-native-tile score outputs")
    if not torch.allclose(weighted_hidden_int64_debug, weighted_hidden_int32_debug, atol=0.0, rtol=0.0):
        raise AssertionError("Int64 payload offsets changed compact-native-tile weighted-hidden outputs")
    if metadata_i64.native_staging is not None:
        raise AssertionError("Int64 compact-native-tile metadata should not populate legacy native staging")

    for weighted_backend_name in ("reference", "block", "block-optimized"):
        weighted_backend_code = value_weighted_backend_codes[weighted_backend_name]
        for value_backend_name in ("reference", "parallel"):
            value_backend_code = value_wv_backend_codes[value_backend_name]
            value_plain = _value_from_metadata(
                metadata,
                alpha,
                wv_backend_code=value_backend_code,
                weighted_backend_code=weighted_backend_code,
            )
            value_profiled, value_timing_dict = _value_profiled_from_metadata(
                metadata,
                alpha,
                wv_backend_code=value_backend_code,
                weighted_backend_code=weighted_backend_code,
            )
            value_timing_dict = dict(value_timing_dict)
            profiled_value_metrics = _metrics(value_profiled, value_plain)
            print(
                f"value_profiled_{weighted_backend_name}_{value_backend_name} "
                f"max_abs={profiled_value_metrics['max_abs']:.6e} mean_abs={profiled_value_metrics['mean_abs']:.6e} "
                f"total_ms={float(value_timing_dict['value_total_ms']):.6f} "
                f"weighted_hidden_ms={float(value_timing_dict['value_weighted_hidden_sum_ms']):.6f} "
                f"wv_proj_ms={float(value_timing_dict['value_wv_projection_ms']):.6f} "
                f"format_ms={float(value_timing_dict['value_output_format_ms']):.6f} "
                f"other_ms={float(value_timing_dict['value_other_ms']):.6f}"
            )
            if not torch.allclose(value_profiled, value_plain, atol=float(args.value_atol), rtol=0.0):
                raise AssertionError(
                    f"Profiled value output mismatch for weighted_backend={weighted_backend_name}, wv_backend={value_backend_name}: "
                    f"max_abs={profiled_value_metrics['max_abs']:.6e}, value_atol={float(args.value_atol):.6e}"
                )
            missing_value_keys = [key for key in REQUIRED_VALUE_BREAKDOWN_KEYS if key not in value_timing_dict]
            if missing_value_keys:
                raise AssertionError(
                    f"Profiled value timing_dict is missing keys for weighted_backend={weighted_backend_name}, wv_backend={value_backend_name}: {missing_value_keys}"
                )
            for key in REQUIRED_VALUE_BREAKDOWN_KEYS:
                value = float(value_timing_dict[key])
                if value < 0.0:
                    raise AssertionError(
                        f"Profiled value timing must be non-negative for weighted_backend={weighted_backend_name}, wv_backend={value_backend_name}: {key}={value}"
                    )

    prev_cache_env = os.environ.get("HS_BLOCK_W4A2_METADATA_CACHE")
    try:
        os.environ["HS_BLOCK_W4A2_METADATA_CACHE"] = "1"
        runtime_cached = _make_runtime_for_metadata_cache()
        compressed_past_a = _make_compressed_past(
            payload=encoded.payload,
            actual_bytes=encoded.actual_bytes,
            chunk_tokens=args.chunk_tokens,
            hidden_dim=args.hidden_dim,
            outlier_k=args.outlier_k,
            layer_idx=0,
            source_layer_idx=0,
            global_block_id=7,
        )
        compressed_past_b = _make_compressed_past(
            payload=encoded.payload,
            actual_bytes=encoded.actual_bytes,
            chunk_tokens=args.chunk_tokens,
            hidden_dim=args.hidden_dim,
            outlier_k=args.outlier_k,
            layer_idx=0,
            source_layer_idx=0,
            global_block_id=7,
        )
        metadata_cached_first = runtime_cached._get_or_build_block_w4a2_batch_metadata(
            compressed_past=compressed_past_a,
            batch_idx=0,
            device=device,
        )
        metadata_uncached = build_block_w4a2_batch_metadata(
            batch_chunks=compressed_past_a.chunks_by_batch[0],
            hidden_dim=args.hidden_dim,
            chunk_tokens=args.chunk_tokens,
            outlier_k=args.outlier_k,
            device=device,
        )
        metadata_cached_second = runtime_cached._get_or_build_block_w4a2_batch_metadata(
            compressed_past=compressed_past_b,
            batch_idx=0,
            device=device,
        )
        def _runtime_counter(runtime_obj, suffix: str) -> int:
            values = []
            for prefix in ("_block_w4a2_", "_block_rescue_w4a2_"):
                attr_name = f"{prefix}{suffix}"
                if hasattr(runtime_obj, attr_name):
                    values.append(int(getattr(runtime_obj, attr_name)))
            if not values:
                raise AttributeError(f"missing runtime counter for suffix={suffix!r}")
            return max(values)

        if _runtime_counter(runtime_cached, "metadata_cache_miss") != 1:
            raise AssertionError("Expected exactly one metadata cache miss on the first build")
        if _runtime_counter(runtime_cached, "metadata_build_calls") != 1:
            raise AssertionError("Expected exactly one metadata build call when runtime cache reuse is enabled")
        if _runtime_counter(runtime_cached, "metadata_cache_hit") != 1:
            raise AssertionError("Expected runtime metadata cache hit on the second compressed_past")
        if _runtime_counter(runtime_cached, "metadata_reuse_calls") != 1:
            raise AssertionError("Expected one metadata reuse call on the second compressed_past")
        if metadata_cached_second is not metadata_cached_first:
            raise AssertionError("Expected runtime metadata cache reuse across rebuilt CompressedPastView objects")
        if hasattr(metadata_cached_first, "payloads"):
            raise AssertionError("BlockW4A2 metadata should not expose legacy payloads tensors")
        compact_cached = getattr(metadata_cached_first, "compact_native_tile_metadata", None)
        if compact_cached is None:
            raise AssertionError("Cached BlockW4A2 metadata should retain compact-native-tile metadata")
        assert_block_w4a2_compact_native_tile_metadata_invariants(compact_cached)
        if compact_cached.payload_arena is not metadata_cached_first.payload_view.arena:
            raise AssertionError("Cached compact-native-tile metadata should reference the shared payload arena")
        if int(compact_cached.descriptor_live_bytes) != int(metadata_cached_first.descriptor_live_bytes):
            raise AssertionError("Cached compact-native-tile descriptor accounting should match batch metadata accounting")
        if metadata_cached_first.native_staging is not None:
            raise AssertionError("Metadata cache reuse should not eagerly materialize legacy native staging")
        if not torch.equal(metadata_cached_first.payload_view.arena, metadata_uncached.payload_view.arena):
            raise AssertionError("Cached metadata payload arena mismatch")
        for field_name in (
            "payload_offsets",
            "payload_lengths",
            "token_chunk_indices",
            "token_local_indices",
            "int4_block_ordinals",
            "int2_block_ordinals",
        ):
            if not torch.equal(getattr(metadata_cached_first, field_name), getattr(metadata_uncached, field_name)):
                raise AssertionError(f"Cached metadata field mismatch for {field_name}")
        score_cached = _score_from_metadata(metadata_cached_second, q, backend_code=backend_codes["dp4a"])
        score_uncached = _score_from_metadata(metadata_uncached, q, backend_code=backend_codes["dp4a"])
        if not torch.allclose(score_cached, score_uncached, atol=0.0, rtol=0.0):
            raise AssertionError("Runtime metadata cache changed the score kernel output")
        value_cached = _value_from_metadata(metadata_cached_second, alpha)
        value_uncached = _value_from_metadata(metadata_uncached, alpha)
        if not torch.allclose(value_cached, value_uncached, atol=0.0, rtol=0.0):
            raise AssertionError("Runtime metadata cache changed the value kernel output")

        os.environ["HS_BLOCK_W4A2_METADATA_CACHE"] = "0"
        runtime_uncached = _make_runtime_for_metadata_cache()
        metadata_disabled_a = runtime_uncached._get_or_build_block_w4a2_batch_metadata(
            compressed_past=_make_compressed_past(
                payload=encoded.payload,
                actual_bytes=encoded.actual_bytes,
                chunk_tokens=args.chunk_tokens,
                hidden_dim=args.hidden_dim,
                outlier_k=args.outlier_k,
                layer_idx=0,
                source_layer_idx=0,
                global_block_id=13,
            ),
            batch_idx=0,
            device=device,
        )
        metadata_disabled_b = runtime_uncached._get_or_build_block_w4a2_batch_metadata(
            compressed_past=_make_compressed_past(
                payload=encoded.payload,
                actual_bytes=encoded.actual_bytes,
                chunk_tokens=args.chunk_tokens,
                hidden_dim=args.hidden_dim,
                outlier_k=args.outlier_k,
                layer_idx=0,
                source_layer_idx=0,
                global_block_id=13,
            ),
            batch_idx=0,
            device=device,
        )
        if _runtime_counter(runtime_uncached, "metadata_cache_hit") != 0:
            raise AssertionError("Metadata cache disabled path should not record runtime cache hits")
        if _runtime_counter(runtime_uncached, "metadata_cache_miss") != 2:
            raise AssertionError("Metadata cache disabled path should rebuild on each new compressed_past")
        if _runtime_counter(runtime_uncached, "metadata_build_calls") != 2:
            raise AssertionError("Metadata cache disabled path should perform two metadata builds")
        if metadata_disabled_a is metadata_disabled_b:
            raise AssertionError("Metadata cache disabled path should not reuse runtime metadata objects")
    finally:
        if prev_cache_env is None:
            os.environ.pop("HS_BLOCK_W4A2_METADATA_CACHE", None)
        else:
            os.environ["HS_BLOCK_W4A2_METADATA_CACHE"] = prev_cache_env

    print("block_w4a2 project_kv_debug: PASS")


if __name__ == "__main__":
    main()
