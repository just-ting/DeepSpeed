#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _expected_from_metrics(metrics: dict, chunk_payload_bytes: int) -> dict[str, int]:
    prompt_len = int(metrics["prompt_len"])
    actual_generated_len = int(metrics["actual_generated_len"])
    batch_size = int(metrics["batch_size"])
    num_layers = int(metrics["hs_num_layers"])
    chunk_tokens = 64
    decode_steps = max(actual_generated_len - 1, 0)
    prefill_chunks = prompt_len // chunk_tokens
    initial_tail = prompt_len % chunk_tokens
    decode_flush_chunks = (initial_tail + decode_steps) // chunk_tokens
    final_tail = (initial_tail + decode_steps) % chunk_tokens
    chunks_per_layer_batch = prefill_chunks + decode_flush_chunks
    scale = batch_size * num_layers
    return {
        "expected_arena_bytes": scale * chunks_per_layer_batch * int(chunk_payload_bytes),
        "expected_compact_chunks_total": scale * chunks_per_layer_batch,
        "expected_decode_flush_chunks_total": scale * decode_flush_chunks,
        "expected_active_tail_tokens_total": scale * final_tail,
    }


def _require_equal(name: str, actual, expected) -> None:
    if actual != expected:
        raise AssertionError(f"{name}: expected {expected}, got {actual}")


def _require_zero(name: str, actual) -> None:
    _require_equal(name, actual, 0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate BlockW4A2 formula exact-allocation metrics.")
    parser.add_argument("metrics_json", type=Path)
    parser.add_argument("--expected-arena-bytes", type=int)
    parser.add_argument("--expected-compact-chunks", type=int)
    parser.add_argument("--expected-decode-flush-chunks", type=int)
    parser.add_argument("--expected-active-tail-tokens", type=int)
    parser.add_argument("--chunk-payload-bytes", type=int, default=92480)
    args = parser.parse_args()

    metrics = json.loads(args.metrics_json.read_text())
    hs_runtime = metrics["hs_runtime"]
    expected = _expected_from_metrics(metrics, args.chunk_payload_bytes)
    if args.expected_arena_bytes is not None:
        expected["expected_arena_bytes"] = int(args.expected_arena_bytes)
    if args.expected_compact_chunks is not None:
        expected["expected_compact_chunks_total"] = int(args.expected_compact_chunks)
    if args.expected_decode_flush_chunks is not None:
        expected["expected_decode_flush_chunks_total"] = int(args.expected_decode_flush_chunks)
    if args.expected_active_tail_tokens is not None:
        expected["expected_active_tail_tokens_total"] = int(args.expected_active_tail_tokens)

    if not bool(metrics.get("success", False)):
        raise AssertionError("success: expected true")

    _require_equal(
        "hidden_store_payload_arena_live_bytes",
        int(hs_runtime["hidden_store_payload_arena_live_bytes"]),
        expected["expected_arena_bytes"],
    )
    _require_equal(
        "hidden_store_payload_arena_capacity_bytes",
        int(hs_runtime["hidden_store_payload_arena_capacity_bytes"]),
        expected["expected_arena_bytes"],
    )
    _require_equal("hidden_store_payload_arena_slack_ratio", float(hs_runtime["hidden_store_payload_arena_slack_ratio"]), 1.0)
    _require_zero("hidden_store_payload_arena_growth_count", int(hs_runtime["hidden_store_payload_arena_growth_count"]))
    _require_zero(
        "hidden_store_payload_arena_formula_validation_failures",
        int(hs_runtime["hidden_store_payload_arena_formula_validation_failures"]),
    )
    _require_equal(
        "hidden_store_compact_chunks_total",
        int(hs_runtime["hidden_store_compact_chunks_total"]),
        expected["expected_compact_chunks_total"],
    )
    _require_equal(
        "hidden_store_decode_flush_chunks_total",
        int(hs_runtime["hidden_store_decode_flush_chunks_total"]),
        expected["expected_decode_flush_chunks_total"],
    )
    _require_equal(
        "hidden_store_active_tail_tokens_total",
        int(hs_runtime["hidden_store_active_tail_tokens_total"]),
        expected["expected_active_tail_tokens_total"],
    )
    _require_zero("block_w4a2_metadata_payload_copy_live_bytes", int(hs_runtime["block_w4a2_metadata_payload_copy_live_bytes"]))
    _require_zero("block_w4a2_duplicate_payload_copy_count", int(hs_runtime["block_w4a2_duplicate_payload_copy_count"]))
    _require_zero("block_w4a2_native_staging_live_bytes", int(hs_runtime["block_w4a2_native_staging_live_bytes"]))
    _require_zero(
        "block_w4a2_transient_native_staging_build_calls",
        int(hs_runtime["block_w4a2_transient_native_staging_build_calls"]),
    )
    if int(hs_runtime["block_w4a2_weighted_hidden_block_optimized_compact_native_tile_calls"]) <= 0:
        raise AssertionError("block_w4a2_weighted_hidden_block_optimized_compact_native_tile_calls: expected > 0")
    _require_zero("block_w4a2_weighted_hidden_block_cuda_calls", int(hs_runtime["block_w4a2_weighted_hidden_block_cuda_calls"]))
    _require_zero(
        "block_w4a2_weighted_hidden_block_optimized_legacy_staging_calls",
        int(hs_runtime["block_w4a2_weighted_hidden_block_optimized_legacy_staging_calls"]),
    )
    _require_zero(
        "block_w4a2_weighted_hidden_block_optimized_compact_native_tile_fallback_to_block_calls",
        int(hs_runtime["block_w4a2_weighted_hidden_block_optimized_compact_native_tile_fallback_to_block_calls"]),
    )
    _require_zero("block_w4a2_payload_offset_runtime_cast_count", int(hs_runtime["block_w4a2_payload_offset_runtime_cast_count"]))

    print(json.dumps({
        "metrics_json": str(args.metrics_json),
        **expected,
        "gpu_peak_mem_mb": metrics.get("gpu_peak_mem_mb"),
        "decode_tokens_per_s": metrics.get("decode_tokens_per_s"),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
