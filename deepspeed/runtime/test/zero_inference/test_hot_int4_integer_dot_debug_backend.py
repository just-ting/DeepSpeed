"""Phase 3 debug-only checker for hot INT4 integer-dot correction.

This test exercises the opt-in compare-only path added around BlockW4A2 score
setup. It does not replace production score kernels and does not touch cold
INT2, rescue, RoPE, softmax, value, or final attention outputs.
"""

from __future__ import annotations

import argparse
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator, Optional

import torch


TEST_DIR = Path(__file__).resolve().parent
DEEPSPEED_ROOT = Path(__file__).resolve().parents[4]
if str(TEST_DIR) not in sys.path:
    sys.path.insert(0, str(TEST_DIR))
if str(DEEPSPEED_ROOT) not in sys.path:
    sys.path.insert(0, str(DEEPSPEED_ROOT))

from deepspeed.inference.quantization.utils import Quantizer  # noqa: E402
from deepspeed.runtime.hs_offload.block_w4a2 import (  # noqa: E402
    build_block_w4a2_batch_metadata,
    build_reordered_ds_int4_descriptor,
    debug_block_w4a2_hot_int4_integer_dot_compare,
    format_hot_int4_integer_dot_debug_summary,
    maybe_debug_hot_int4_integer_dot_compare_packed_groups,
)
from deepspeed.runtime.hs_offload.codecs import (  # noqa: E402
    BlockAsymINT2Inner64DenseOutlierInt4Inner64TokenTop1FP16RescueCodec,
)
from test_hot_int4_integer_dot_production_layout import (  # noqa: E402
    GROUP_SIZE,
    _make_random_groups,
    _quantizer_config,
    _unpack_uint4_even_high_odd_low,
)


DEBUG_ENV = "HS_BLOCK_W4A2_HOT_INT4_INTEGER_DOT_DEBUG"


@contextmanager
def _temporary_env(**updates: str) -> Iterator[None]:
    old = {key: os.environ.get(key) for key in updates}
    try:
        for key, value in updates.items():
            os.environ[key] = value
        yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify Phase 3 hot INT4 integer-dot debug checker.")
    parser.add_argument("--dump-path", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=314159)
    parser.add_argument("--sample", type=int, default=256)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def _resolve_device(requested: str) -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but CUDA is unavailable.")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _make_wk_descriptor(
    *,
    hidden_dim: int,
    num_key_value_heads: int,
    head_dim: int,
    generator: torch.Generator,
    device: torch.device,
):
    out_dim = num_key_value_heads * head_dim
    weights = _make_random_groups(out_dim * (hidden_dim // GROUP_SIZE), GROUP_SIZE, generator=generator, device=device)
    weights = weights.view(out_dim, hidden_dim).contiguous()
    quantizer = Quantizer(_quantizer_config())
    q_packed, q_scale, q_min = quantizer.quantize(weights)
    num_groups = hidden_dim // GROUP_SIZE
    q_packed = q_packed.contiguous().view(out_dim, num_groups * (GROUP_SIZE // 2))
    q_scale = q_scale.contiguous().view(out_dim, num_groups).to(torch.float16)
    q_min = q_min.contiguous().view(out_dim, num_groups).to(torch.float16)
    q = _unpack_uint4_even_high_odd_low(q_packed.reshape(-1, GROUP_SIZE // 2)).view(out_dim, num_groups, GROUP_SIZE)
    qsum = q.to(torch.int32).sum(dim=-1).contiguous()
    reordered = build_reordered_ds_int4_descriptor(
        q_packed=q_packed,
        q_scale=q_scale,
        q_min=q_min,
        qsum=qsum,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        group_size=GROUP_SIZE,
    )
    if reordered is None:
        raise AssertionError("Failed to build reordered W_K INT4 descriptor for debug test.")
    return reordered


def _make_score_setup_case(*, generator: torch.Generator, device: torch.device):
    hidden_dim = GROUP_SIZE * 4
    chunk_tokens = GROUP_SIZE
    hidden = _make_random_groups(chunk_tokens * (hidden_dim // GROUP_SIZE), GROUP_SIZE, generator=generator, device=device)
    hidden = hidden.view(chunk_tokens, hidden_dim).contiguous()
    codec = BlockAsymINT2Inner64DenseOutlierInt4Inner64TokenTop1FP16RescueCodec(
        hidden_dim=hidden_dim,
        chunk_tokens=chunk_tokens,
        num_layers=1,
        group_size=GROUP_SIZE,
        token_block_size=GROUP_SIZE,
        outlier_k=1,
        rescue_k=1,
    )
    encoded = codec.encode(hidden, layer_idx=0, global_block_id=0)
    chunk = SimpleNamespace(
        payload=encoded.payload.contiguous(),
        actual_bytes=int(encoded.actual_bytes),
        token_start=0,
        token_len=chunk_tokens,
    )
    metadata = build_block_w4a2_batch_metadata(
        batch_chunks=[chunk],
        hidden_dim=hidden_dim,
        chunk_tokens=chunk_tokens,
        outlier_k=1,
        device=device,
        rescue_k=1,
        token_block_size=GROUP_SIZE,
        dim_block_size=GROUP_SIZE,
    )
    if metadata is None:
        raise AssertionError("Failed to build BlockW4A2 metadata for debug test.")
    wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, _wk_qsum_reordered = _make_wk_descriptor(
        hidden_dim=hidden_dim,
        num_key_value_heads=2,
        head_dim=4,
        generator=generator,
        device=device,
    )
    return metadata, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered


def _run_disabled_check(device: torch.device) -> None:
    hidden_packed = torch.zeros((1, GROUP_SIZE // 2), dtype=torch.uint8, device=device)
    scale = torch.ones((1,), dtype=torch.float16, device=device)
    min_value = torch.zeros((1,), dtype=torch.float16, device=device)
    os.environ.pop(DEBUG_ENV, None)
    result = maybe_debug_hot_int4_integer_dot_compare_packed_groups(
        hidden_packed=hidden_packed,
        hidden_stored_scale=scale,
        hidden_min=min_value,
        weight_packed=hidden_packed,
        weight_stored_scale=scale,
        weight_min=min_value,
    )
    if result is not None:
        raise AssertionError("Debug checker should be a no-op when the env flag is disabled.")
    print("debug_env_disabled_noop: passed")


def _run_synthetic_score_setup_check(args: argparse.Namespace, device: torch.device) -> dict:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(args.seed))
    metadata, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered = _make_score_setup_case(
        generator=generator,
        device=device,
    )
    with _temporary_env(
        **{
            DEBUG_ENV: "1",
            "HS_BLOCK_W4A2_HOT_INT4_INTEGER_DOT_DEBUG_SAMPLE": str(args.sample),
            "HS_BLOCK_W4A2_HOT_INT4_INTEGER_DOT_DEBUG_ATOL": "1e-3",
            "HS_BLOCK_W4A2_HOT_INT4_INTEGER_DOT_DEBUG_RTOL": "1e-3",
        }
    ):
        result = debug_block_w4a2_hot_int4_integer_dot_compare(
            metadata=metadata,
            wk_q_packed_reordered=wk_q_packed_reordered,
            wk_scale_reordered=wk_scale_reordered,
            wk_min_reordered=wk_min_reordered,
            layer_idx=0,
            sample=args.sample,
        )
    print(format_hot_int4_integer_dot_debug_summary(result))
    if not result.get("performed", False) or not result.get("passed", False):
        raise AssertionError(f"Synthetic score-setup debug compare failed: {result}")
    return result


def _run_dump_check(dump_path: Optional[Path], *, sample: int, device: torch.device) -> Optional[dict]:
    if dump_path is None:
        print("real_range_dump_debug_compare: skipped (no --dump-path)")
        return None
    if not dump_path.exists():
        print(f"real_range_dump_debug_compare: skipped (missing {dump_path})")
        return None
    dump = torch.load(dump_path, map_location="cpu")
    count = min(int(sample), int(dump["hidden_packed"].size(0)), int(dump["weight_packed"].size(0)))
    with _temporary_env(**{DEBUG_ENV: "1"}):
        result = maybe_debug_hot_int4_integer_dot_compare_packed_groups(
            hidden_packed=dump["hidden_packed"][:count].to(device=device, dtype=torch.uint8).contiguous(),
            hidden_stored_scale=dump["hidden_stored_scale"][:count].to(device=device).contiguous(),
            hidden_min=dump["hidden_min"][:count].to(device=device).contiguous(),
            weight_packed=dump["weight_packed"][:count].to(device=device, dtype=torch.uint8).contiguous(),
            weight_stored_scale=dump["weight_stored_scale"][:count].to(device=device).contiguous(),
            weight_min=dump["weight_min"][:count].to(device=device).contiguous(),
        )
    if result is None:
        raise AssertionError("Dump debug compare unexpectedly returned None with env enabled.")
    result["comparison_target"] = "real-range dump packed hot INT4 x W_K q4 group dots"
    print(format_hot_int4_integer_dot_debug_summary(result))
    if not result.get("passed", False):
        raise AssertionError(f"Real-range dump debug compare failed: {result}")
    return result


def main() -> None:
    args = _parse_args()
    device = _resolve_device(args.device)
    _run_disabled_check(device)
    synthetic = _run_synthetic_score_setup_check(args, device)
    dump = _run_dump_check(args.dump_path, sample=args.sample, device=device)

    print("Hot INT4 integer-dot debug backend verification")
    print(f"device: {device}")
    print("implementation_strategy: B/fallback sampled score-path checker")
    print("inside_existing_score_kernel: no")
    print("production_default_path_changed: no")
    print(f"synthetic_compared_count: {synthetic['compared_count']}")
    print(f"synthetic_max_abs_error: {synthetic['max_abs_error']:.10e}")
    print(f"synthetic_mean_abs_error: {synthetic['mean_abs_error']:.10e}")
    if dump is None:
        print("real_range_dump: skipped")
    else:
        print(f"real_range_dump_compared_count: {dump['compared_count']}")
        print(f"real_range_dump_max_abs_error: {dump['max_abs_error']:.10e}")
        print(f"real_range_dump_mean_abs_error: {dump['mean_abs_error']:.10e}")


if __name__ == "__main__":
    main()
