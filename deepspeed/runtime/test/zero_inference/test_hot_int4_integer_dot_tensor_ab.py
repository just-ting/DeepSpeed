"""Phase 4 hot-score tensor A/B verifier with torch and CUDA B backends.

This test builds a small production-layout BlockW4A2 hot INT4 payload and a
DeepSpeed-style reordered INT4 W_K descriptor. It compares:

A: existing isolated no-RoPE hot score tensor from scores_hot_from_hidden_coeffs
B: integer-dot + scale/min correction hot score tensor

B can be computed by the Phase 3.5 torch aggregator or the Phase 4 debug-only
CUDA extension backend. The checker is opt-in only and does not replace
production scores.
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
    debug_block_w4a2_hot_int4_integer_dot_tensor_ab_compare,
    format_hot_int4_integer_dot_tensor_ab_summary,
    hot_int4_integer_dot_tensor_ab_enabled,
    load_block_w4a2_cuda_module,
)
from deepspeed.runtime.hs_offload.codecs import (  # noqa: E402
    BlockAsymINT2Inner64DenseOutlierInt4Inner64TokenTop1FP16RescueCodec,
)
from test_hot_int4_integer_dot_production_layout import (  # noqa: E402
    GROUP_SIZE,
    _quantizer_config,
    _unpack_uint4_even_high_odd_low,
)


TENSOR_AB_ENV = "HS_BLOCK_W4A2_HOT_INT4_INTEGER_DOT_TENSOR_AB"
TENSOR_AB_BACKEND_ENV = "HS_BLOCK_W4A2_HOT_INT4_INTEGER_DOT_TENSOR_AB_BACKEND"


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
    parser = argparse.ArgumentParser(description="Verify hot INT4 tensor A/B debug checker backends.")
    parser.add_argument("--backend", choices=("torch", "cuda", "both"), default="torch")
    parser.add_argument("--dump-path", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=20260612)
    parser.add_argument("--sample-tokens", type=int, default=64)
    parser.add_argument("--sample-heads", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--atol", type=float, default=2e-3)
    parser.add_argument("--rtol", type=float, default=2e-3)
    parser.add_argument("--backend-compare-atol", type=float, default=1e-4)
    parser.add_argument("--backend-compare-rtol", type=float, default=1e-4)
    return parser.parse_args()


def _resolve_device(requested: str) -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but CUDA is unavailable.")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _make_model_like_groups(
    num_groups: int,
    group_size: int,
    *,
    generator: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    centers = torch.empty((num_groups, 1), dtype=torch.float32).uniform_(-0.05, 0.05, generator=generator)
    amplitudes = torch.pow(
        10.0,
        torch.empty((num_groups, 1), dtype=torch.float32).uniform_(-2.0, -0.2, generator=generator),
    )
    values = centers + amplitudes * torch.randn((num_groups, group_size), dtype=torch.float32, generator=generator)
    return values.to(device=device, dtype=torch.float16)


def _make_wk_descriptor_pair(
    *,
    hidden_dim: int,
    num_key_value_heads: int,
    head_dim: int,
    generator: torch.Generator,
    device: torch.device,
):
    out_dim = num_key_value_heads * head_dim
    num_groups = hidden_dim // GROUP_SIZE
    weights = _make_model_like_groups(out_dim * num_groups, GROUP_SIZE, generator=generator, device=device)
    weights = weights.view(out_dim, hidden_dim).contiguous()
    quantizer = Quantizer(_quantizer_config())
    q_packed, q_scale, q_min = quantizer.quantize(weights)
    q_packed = q_packed.contiguous().view(out_dim, num_groups * (GROUP_SIZE // 2))
    q_scale = q_scale.contiguous().view(out_dim, num_groups).to(torch.float16)
    q_min = q_min.contiguous().view(out_dim, num_groups).to(torch.float16)
    q_unpacked = _unpack_uint4_even_high_odd_low(q_packed.reshape(-1, GROUP_SIZE // 2)).view(
        out_dim,
        num_groups,
        GROUP_SIZE,
    )
    qsum = q_unpacked.to(torch.int32).sum(dim=-1).contiguous()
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
        raise AssertionError("Failed to build reordered W_K INT4 descriptor for tensor A/B test.")
    return (q_packed, q_scale, q_min, qsum), reordered


def _make_score_setup_case(*, generator: torch.Generator, device: torch.device):
    hidden_dim = GROUP_SIZE * 4
    chunk_tokens = GROUP_SIZE
    num_heads = 4
    num_key_value_heads = 2
    head_dim = 4
    hidden = _make_model_like_groups(
        chunk_tokens * (hidden_dim // GROUP_SIZE),
        GROUP_SIZE,
        generator=generator,
        device=device,
    ).view(chunk_tokens, hidden_dim).contiguous()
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
        raise AssertionError("Failed to build BlockW4A2 metadata for tensor A/B test.")
    wk_desc, wk_reordered_desc = _make_wk_descriptor_pair(
        hidden_dim=hidden_dim,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        generator=generator,
        device=device,
    )
    q = (0.25 * torch.randn((num_heads, head_dim), dtype=torch.float32, generator=generator)).to(
        device=device,
        dtype=torch.float16,
    ).contiguous()
    return metadata, q, wk_desc, wk_reordered_desc, num_heads, num_key_value_heads, head_dim


def _compute_existing_hot_scores(
    *,
    ext,
    metadata,
    q: torch.Tensor,
    wk_desc,
    num_heads: int,
    num_key_value_heads: int,
    head_dim: int,
) -> torch.Tensor:
    wk_q_packed, wk_scale, wk_min, _wk_qsum = wk_desc
    hidden_coeffs = ext.project_query_wk_hidden(
        q,
        wk_q_packed,
        wk_scale,
        wk_min,
        int(metadata.hidden_dim),
        int(num_heads),
        int(num_key_value_heads),
        int(head_dim),
        int(GROUP_SIZE),
    )
    return ext.scores_hot_from_hidden_coeffs(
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
        hidden_coeffs,
        int(metadata.hidden_dim),
        int(metadata.chunk_tokens),
        int(metadata.outlier_k),
        int(metadata.encoded_len),
    )


def _prepare_synthetic_case(args: argparse.Namespace, device: torch.device) -> dict:
    if device.type != "cuda":
        raise RuntimeError("Tensor A/B verifier requires CUDA for the existing hot-score extension path.")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(args.seed))
    metadata, q, wk_desc, wk_reordered_desc, num_heads, num_key_value_heads, head_dim = _make_score_setup_case(
        generator=generator,
        device=device,
    )
    ext = load_block_w4a2_cuda_module()
    if ext is None:
        raise RuntimeError("Failed to load block_w4a2 CUDA extension.")
    for fn_name in ("project_query_wk_hidden", "scores_hot_from_hidden_coeffs"):
        if not hasattr(ext, fn_name):
            raise RuntimeError(f"Missing required extension function {fn_name}.")
    hot_scores_a = _compute_existing_hot_scores(
        ext=ext,
        metadata=metadata,
        q=q,
        wk_desc=wk_desc,
        num_heads=num_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
    )
    wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, _wk_qsum_reordered = wk_reordered_desc
    return {
        "ext": ext,
        "metadata": metadata,
        "q": q,
        "wk_q_packed_reordered": wk_q_packed_reordered,
        "wk_scale_reordered": wk_scale_reordered,
        "wk_min_reordered": wk_min_reordered,
        "hot_scores_a": hot_scores_a,
    }


def _run_disabled_check() -> None:
    os.environ.pop(TENSOR_AB_ENV, None)
    if hot_int4_integer_dot_tensor_ab_enabled():
        raise AssertionError("Tensor A/B env gate should be disabled when unset.")
    print("tensor_ab_env_disabled_noop: passed")


def _run_tensor_ab_on_case(args: argparse.Namespace, case: dict, *, backend: str, return_tensors: bool = False) -> dict:
    ext = case["ext"]
    if backend == "cuda" and not hasattr(ext, "hot_int4_score_tensor_ab_cuda_debug"):
        raise RuntimeError(
            "Missing extension function hot_int4_score_tensor_ab_cuda_debug. "
            "Rebuild block_rescue_w4a2_cuda after Phase 4 source changes."
        )
    with _temporary_env(
        **{
            TENSOR_AB_ENV: "1",
            TENSOR_AB_BACKEND_ENV: backend,
            "HS_BLOCK_W4A2_HOT_INT4_INTEGER_DOT_TENSOR_AB_SAMPLE_TOKENS": str(args.sample_tokens),
            "HS_BLOCK_W4A2_HOT_INT4_INTEGER_DOT_TENSOR_AB_SAMPLE_HEADS": str(args.sample_heads),
            "HS_BLOCK_W4A2_HOT_INT4_INTEGER_DOT_TENSOR_AB_ATOL": str(args.atol),
            "HS_BLOCK_W4A2_HOT_INT4_INTEGER_DOT_TENSOR_AB_RTOL": str(args.rtol),
        }
    ):
        result = debug_block_w4a2_hot_int4_integer_dot_tensor_ab_compare(
            metadata=case["metadata"],
            q=case["q"],
            wk_q_packed_reordered=case["wk_q_packed_reordered"],
            wk_scale_reordered=case["wk_scale_reordered"],
            wk_min_reordered=case["wk_min_reordered"],
            hot_scores_a=case["hot_scores_a"],
            layer_idx=0,
            batch_idx=0,
            sample_tokens=args.sample_tokens,
            sample_heads=args.sample_heads,
            atol=args.atol,
            rtol=args.rtol,
            backend=backend,
            cuda_ext=ext,
            return_tensors=return_tensors,
        )
    torch.cuda.synchronize()
    print(format_hot_int4_integer_dot_tensor_ab_summary(result))
    if not result.get("performed", False) or not result.get("passed", False):
        raise AssertionError(f"Synthetic tensor A/B compare failed for backend={backend}: {result}")
    return result


def _compare_backend_b(args: argparse.Namespace, torch_result: dict, cuda_result: dict) -> dict:
    torch_b = torch_result["scores_b_sample"]
    cuda_b = cuda_result["scores_b_sample"]
    abs_err = (cuda_b - torch_b).abs()
    rel_err = abs_err / torch.clamp(torch_b.abs(), min=1e-6)
    passed = bool(torch.allclose(cuda_b, torch_b, atol=args.backend_compare_atol, rtol=args.backend_compare_rtol))
    result = {
        "passed": passed,
        "compared_count": int(abs_err.numel()),
        "max_abs_error": float(abs_err.max().item()) if int(abs_err.numel()) else 0.0,
        "mean_abs_error": float(abs_err.mean().item()) if int(abs_err.numel()) else 0.0,
        "p99_abs_error": float(torch.quantile(abs_err.float(), 0.99).item()) if int(abs_err.numel()) else 0.0,
        "max_relative_error": float(rel_err.max().item()) if int(rel_err.numel()) else 0.0,
        "mean_relative_error": float(rel_err.mean().item()) if int(rel_err.numel()) else 0.0,
        "atol": float(args.backend_compare_atol),
        "rtol": float(args.backend_compare_rtol),
    }
    print(
        "torch_vs_cuda_b: "
        f"compared={result['compared_count']} "
        f"max_abs={result['max_abs_error']:.10e} "
        f"mean_abs={result['mean_abs_error']:.10e} "
        f"p99_abs={result['p99_abs_error']:.10e} "
        f"max_rel={result['max_relative_error']:.10e} "
        f"passed={int(result['passed'])}"
    )
    if not passed:
        raise AssertionError(f"Torch-vs-CUDA B comparison failed: {result}")
    return result


def _run_dump_check(dump_path: Optional[Path]) -> Optional[dict]:
    if dump_path is None:
        print("real_range_dump_tensor_ab: skipped (no --dump-path)")
        return None
    if not dump_path.exists():
        print(f"real_range_dump_tensor_ab: skipped (missing {dump_path})")
        return None
    dump = torch.load(dump_path, map_location="cpu")
    required = {
        "metadata",
        "q",
        "wk_q_packed_reordered",
        "wk_scale_reordered",
        "wk_min_reordered",
        "hot_scores_a",
    }
    missing = sorted(required.difference(set(dump.keys()))) if isinstance(dump, dict) else sorted(required)
    if missing:
        print(
            "real_range_dump_tensor_ab: skipped "
            "(dump contains paired group-dot data, not score tensor aggregation metadata; "
            f"missing={missing})"
        )
        return None
    print("real_range_dump_tensor_ab: skipped (metadata-rich tensor replay is not implemented for this dump format)")
    return None


def main() -> None:
    args = _parse_args()
    device = _resolve_device(args.device)
    _run_disabled_check()
    case = _prepare_synthetic_case(args, device)

    torch_result = None
    cuda_result = None
    backend_compare = None
    if args.backend in ("torch", "both"):
        torch_result = _run_tensor_ab_on_case(args, case, backend="torch", return_tensors=args.backend == "both")
    if args.backend in ("cuda", "both"):
        cuda_result = _run_tensor_ab_on_case(args, case, backend="cuda", return_tensors=args.backend == "both")
    if args.backend == "both":
        assert torch_result is not None and cuda_result is not None
        backend_compare = _compare_backend_b(args, torch_result, cuda_result)

    dump = _run_dump_check(args.dump_path)
    selected = cuda_result if cuda_result is not None else torch_result
    assert selected is not None

    print("Hot INT4 integer-dot tensor A/B verification")
    print(f"device: {device}")
    print(f"requested_backend: {args.backend}")
    print("implementation_path: debug A vs debug B around no-RoPE score setup")
    print("comparison_target: isolated hot INT4 score contribution tensor")
    print("inside_existing_score_path: debug-only around score setup")
    print("production_default_path_changed: no")
    for label, result in (("torch", torch_result), ("cuda", cuda_result)):
        if result is None:
            continue
        print(f"synthetic_{label}_tensor_shape: {result['tensor_shape']}")
        print(f"synthetic_{label}_compared_count: {result['compared_count']}")
        print(f"synthetic_{label}_max_abs_error: {result['max_abs_error']:.10e}")
        print(f"synthetic_{label}_mean_abs_error: {result['mean_abs_error']:.10e}")
        print(f"synthetic_{label}_p99_abs_error: {result['p99_abs_error']:.10e}")
        print(f"synthetic_{label}_max_relative_error: {result['max_relative_error']:.10e}")
    if backend_compare is not None:
        print(f"torch_vs_cuda_b_compared_count: {backend_compare['compared_count']}")
        print(f"torch_vs_cuda_b_max_abs_error: {backend_compare['max_abs_error']:.10e}")
        print(f"torch_vs_cuda_b_mean_abs_error: {backend_compare['mean_abs_error']:.10e}")
        print(f"torch_vs_cuda_b_p99_abs_error: {backend_compare['p99_abs_error']:.10e}")
        print(f"torch_vs_cuda_b_max_relative_error: {backend_compare['max_relative_error']:.10e}")
    if dump is None:
        print("real_range_dump: skipped")


if __name__ == "__main__":
    main()
