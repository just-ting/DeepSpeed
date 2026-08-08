#!/usr/bin/env python3
import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


REPO_ROOT = Path(os.environ.get("ASH_REPO_ROOT", Path(__file__).resolve().parents[6]))
DEFAULT_BASE_ART = REPO_ROOT / "runs" / "legacy" / "opt-6.7b" / "block_vs_sparse_ablation"

SUMMARY_COLUMNS = [
    "case",
    "codec",
    "outlier_k",
    "batch",
    "prompt_len",
    "gen_len",
    "loops",
    "decode_latency_s",
    "decode_throughput_tok_s",
    "prefill_latency_s",
    "total_latency_s",
    "peak_gpu_mem_gb",
    "hidden_store_size_mb",
    "compression_ratio",
    "score_kernel_time_s",
    "value_kernel_time_s",
    "sparse_outlier_kernel_time_s",
    "sparse_outlier_calls",
    "block_regular_score_calls",
    "block_regular_value_calls",
    "fallback_calls",
    "transient_calls",
    "encoded_prefix_materialized",
    "encoded_kv_materialized",
    "artifact_dir",
]

CASE_SPECS = (
    {
        "case": "block_regular",
        "folder": "block_regular",
        "glob": "case_block_regular_b*_p*_g*",
        "codec": "block_asym_int2_inner64_dense_outlier_int4_inner64_token_top1_fp16_rescue",
        "outlier_note": "hot/outlier blocks = 10",
    },
    {
        "case": "channel_irregular_sparse",
        "folder": "channel_irregular",
        "glob": "case_channel_sparse_b*_p*_g*",
        "codec": "grouped_asym_int2_outlier",
        "outlier_note": "channel outliers = 8",
    },
)

GENERIC_COUNTER_KEYWORDS = (
    "grouped",
    "outlier",
    "sparse",
    "channel",
    "restore",
    "score",
    "value",
    "kernel_time",
    "calls",
    "correction",
    "gather",
    "scatter",
)

BLOCK_COUNTER_PREFIXES = (
    "block_w4a2_score_kernel_time_s",
    "block_rescue_w4a2_score_kernel_time_s",
    "block_w4a2_value_kernel_time_s",
    "block_rescue_w4a2_value_kernel_time_s",
    "encoded_value_wv_int4_kernel_time_s",
    "encoded_value_wv_int4_calls",
    "block_w4a2_score_cold",
    "block_rescue_w4a2_score_cold",
    "block_w4a2_score_hot",
    "block_rescue_w4a2_score_hot",
    "block_w4a2_weighted_hidden_block_optimized_compact_native_tile_calls",
    "block_w4a2_weighted_hidden_block_optimized_compact_native_tile_fallback_to_block_calls",
    "block_w4a2_rope_fallback_calls",
    "decode_backend_block_w4a2_rope_fallback_calls",
    "block_w4a2_rope_transient_calls",
    "decode_backend_block_w4a2_rope_transient_calls",
    "block_w4a2_native_staging",
    "block_w4a2_metadata",
    "encoded_prefix_materialized",
    "encoded_kv_materialized",
)

CHANNEL_COUNTER_PREFIXES = (
    "m4_kernel_time_s",
    "m4_grouped_score_backend_coeff_int2_calls",
    "m4_grouped_coeff_backend_reference_calls",
    "m4_grouped_coeff_backend_body_split_calls",
    "m4_grouped_coeff_backend_fast_k0_calls",
    "m4_grouped_coeff_total_time_s",
    "m4_grouped_coeff_hidden_coeff_time_s",
    "m4_grouped_coeff_int2_body_time_s",
    "m4_grouped_coeff_outlier_correction_time_s",
    "m4_grouped_coeff_add_scale_time_s",
    "m4_grouped_coeff_lookup_time_s",
    "m4_grouped_coeff_calls",
    "m5_weighted_sum_kernel_time_s",
    "m5c_kernel_time_s",
    "decode_backend_m3c_compressed_score_v_rebuild_no_rope_calls",
    "decode_backend_m4_int4_wk_score_attn_calls",
    "decode_backend_m5b_encoded_value_attn_calls",
    "decode_backend_m5c_ds_int4_wv_proj_calls",
    "m4_per_batch_fallback_calls",
)


def load_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception as exc:  # pragma: no cover - best-effort artifact parsing
        print(f"[WARN] Failed to parse {path}: {exc}", file=sys.stderr)
        return {}


def as_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def as_int(value: Any) -> Optional[int]:
    numeric = as_float(value)
    if numeric is None:
        return None
    return int(numeric)


def pick(mapping: Dict[str, Any], names: Sequence[str], default: Any = None) -> Any:
    for name in names:
        if name in mapping and mapping[name] is not None:
            return mapping[name]
    return default


def first_number(mapping: Dict[str, Any], names: Sequence[str], default: Optional[float] = None) -> Optional[float]:
    for name in names:
        numeric = as_float(mapping.get(name))
        if numeric is not None:
            return numeric
    return default


def merge_counter_sources(metrics: Dict[str, Any], profile: Dict[str, Any]) -> Dict[str, Any]:
    merged: Dict[str, Any] = {}
    sources = [
        profile.get("counters", {}),
        profile.get("values", {}).get("hs_runtime", {}),
        metrics.get("hs_runtime", {}),
    ]
    for source in sources:
        if not isinstance(source, dict):
            continue
        for key, value in source.items():
            merged[key] = value
    return merged


def sum_numbers(values: Iterable[Optional[float]]) -> Optional[float]:
    numbers = [value for value in values if value is not None]
    if not numbers:
        return None
    return float(sum(numbers))


def format_number(value: Any) -> str:
    numeric = as_float(value)
    if numeric is None:
        if value is None:
            return ""
        return str(value)
    text = f"{numeric:.6f}".rstrip("0").rstrip(".")
    if text == "-0":
        text = "0"
    return text


def md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    if not rows:
        return "| " + " | ".join(headers) + " |\n| " + " | ".join(["---"] * len(headers)) + " |"
    table_rows = [headers, ["---"] * len(headers)]
    table_rows.extend([[format_number(cell) for cell in row] for row in rows])
    return "\n".join("| " + " | ".join(row) + " |" for row in table_rows)


def get_hidden_store_size_mb(counters: Dict[str, Any]) -> Optional[float]:
    encoded_bytes = first_number(
        counters,
        ("stored_output_bytes", "cpu_encoded_bytes", "codec_output_bytes"),
        default=0.0,
    )
    active_tail_bytes = first_number(counters, ("gpu_active_tail_live_bytes",), default=0.0)
    if encoded_bytes is None and active_tail_bytes is None:
        return None
    total_bytes = float(encoded_bytes or 0.0) + float(active_tail_bytes or 0.0)
    return total_bytes / (1024.0 * 1024.0)


def get_compression_ratio(counters: Dict[str, Any]) -> Optional[float]:
    return first_number(
        counters,
        ("compression_ratio", "hidden_storage_ratio", "codec_compression_ratio"),
    )


def get_selected_counter_names(case_name: str, counters: Dict[str, Any]) -> List[str]:
    prefixes = BLOCK_COUNTER_PREFIXES if case_name == "block_regular" else CHANNEL_COUNTER_PREFIXES
    selected = set()
    for name in counters:
        lower = name.lower()
        if any(keyword in lower for keyword in GENERIC_COUNTER_KEYWORDS):
            selected.add(name)
        if any(name == prefix or name.startswith(prefix) for prefix in prefixes):
            selected.add(name)
    return sorted(selected)


def build_row(case_spec: Dict[str, str], artifact_dir: Path, metrics: Dict[str, Any], profile: Dict[str, Any]) -> Dict[str, Any]:
    counters = merge_counter_sources(metrics, profile)
    run_model = profile.get("values", {}).get("run_model", {})
    hs_config = profile.get("values", {}).get("hs_config", {})

    case_name = case_spec["case"]
    codec = (
        metrics.get("codec")
        or run_model.get("codec")
        or case_spec["codec"]
    )
    outlier_k = (
        profile.get("values", {}).get("adapter.hs_outlier_k")
        or hs_config.get("outlier_k")
        or metrics.get("outlier_k")
    )

    decode_latency_s = as_float(metrics.get("decode_latency_ms"))
    if decode_latency_s is not None:
        decode_latency_s /= 1000.0
    prefill_latency_s = as_float(metrics.get("prefill_latency_ms"))
    if prefill_latency_s is not None:
        prefill_latency_s /= 1000.0
    total_latency_s = as_float(metrics.get("e2e_latency_ms"))
    if total_latency_s is not None:
        total_latency_s /= 1000.0

    peak_gpu_mem_gb = as_float(metrics.get("gpu_peak_mem_mb"))
    if peak_gpu_mem_gb is not None:
        peak_gpu_mem_gb /= 1024.0

    if case_name == "block_regular":
        score_kernel_time_s = first_number(
            counters,
            ("block_w4a2_score_kernel_time_s", "block_rescue_w4a2_score_kernel_time_s"),
        )
        value_kernel_time_s = first_number(
            counters,
            (
                "encoded_value_wv_int4_kernel_time_s",
                "block_w4a2_value_kernel_time_s",
                "block_rescue_w4a2_value_kernel_time_s",
            ),
        )
        sparse_outlier_kernel_time_s = 0.0
        sparse_outlier_calls = 0.0
        block_regular_score_calls = first_number(
            counters,
            ("block_w4a2_score_calls", "block_rescue_w4a2_score_calls"),
            default=0.0,
        )
        block_regular_value_calls = first_number(
            counters,
            (
                "encoded_value_wv_int4_calls",
                "block_w4a2_value_calls",
                "block_rescue_w4a2_value_calls",
            ),
            default=0.0,
        )
        fallback_calls = float(
            (first_number(counters, ("decode_backend_block_w4a2_fallback_count",), default=0.0) or 0.0)
            + (
                first_number(
                    counters,
                    ("block_w4a2_weighted_hidden_block_optimized_compact_native_tile_fallback_to_block_calls",),
                    default=0.0,
                )
                or 0.0
            )
            + (first_number(counters, ("decode_backend_full_kv_rebuild_fallback_calls",), default=0.0) or 0.0)
        )
        transient_calls = first_number(
            counters,
            ("block_w4a2_rope_transient_calls", "decode_backend_block_w4a2_rope_transient_calls"),
            default=0.0,
        )
    else:
        score_kernel_time_s = first_number(counters, ("m4_kernel_time_s",))
        value_kernel_time_s = sum_numbers(
            (
                first_number(counters, ("m5_weighted_sum_kernel_time_s",)),
                first_number(counters, ("m5c_kernel_time_s",)),
            )
        )
        sparse_outlier_kernel_time_s = first_number(
            counters,
            ("m4_grouped_coeff_outlier_correction_time_s",),
            default=0.0,
        )
        sparse_outlier_calls = first_number(
            counters,
            (
                "m4_grouped_coeff_calls",
                "m4_grouped_score_backend_coeff_int2_calls",
                "decode_backend_m4_int4_wk_score_attn_calls",
            ),
            default=0.0,
        )
        block_regular_score_calls = 0.0
        block_regular_value_calls = 0.0
        fallback_calls = float(
            (first_number(counters, ("decode_backend_full_kv_rebuild_fallback_calls",), default=0.0) or 0.0)
            + (first_number(counters, ("m4_per_batch_fallback_calls",), default=0.0) or 0.0)
        )
        transient_calls = 0.0

    return {
        "case": case_name,
        "codec": codec,
        "outlier_k": outlier_k,
        "batch": metrics.get("batch_size", run_model.get("batch_size")),
        "prompt_len": metrics.get("prompt_len", run_model.get("prompt_len")),
        "gen_len": metrics.get("gen_len", run_model.get("gen_len")),
        "loops": metrics.get("loops", run_model.get("loops")),
        "decode_latency_s": decode_latency_s,
        "decode_throughput_tok_s": metrics.get("decode_tokens_per_s"),
        "prefill_latency_s": prefill_latency_s,
        "total_latency_s": total_latency_s,
        "peak_gpu_mem_gb": peak_gpu_mem_gb,
        "hidden_store_size_mb": get_hidden_store_size_mb(counters),
        "compression_ratio": get_compression_ratio(counters),
        "score_kernel_time_s": score_kernel_time_s,
        "value_kernel_time_s": value_kernel_time_s,
        "sparse_outlier_kernel_time_s": sparse_outlier_kernel_time_s,
        "sparse_outlier_calls": sparse_outlier_calls,
        "block_regular_score_calls": block_regular_score_calls,
        "block_regular_value_calls": block_regular_value_calls,
        "fallback_calls": fallback_calls,
        "transient_calls": transient_calls,
        "encoded_prefix_materialized": first_number(counters, ("encoded_prefix_materialized",), default=0.0),
        "encoded_kv_materialized": first_number(counters, ("encoded_kv_materialized",), default=0.0),
        "artifact_dir": str(artifact_dir.resolve()),
    }


def write_selected_counter_dumps(
    summary_dir: Path,
    grouped_artifacts: Dict[Tuple[str, int], List[Tuple[Path, Dict[str, Any], Dict[str, Any], Dict[str, Any]]]],
) -> None:
    for (case_name, batch), entries in sorted(grouped_artifacts.items()):
        dump_path = summary_dir / f"{case_name}_b{batch}_selected_counters.txt"
        lines: List[str] = []
        for artifact_dir, metrics, profile, row in entries:
            counters = merge_counter_sources(metrics, profile)
            counter_names = get_selected_counter_names(case_name, counters)
            lines.extend(
                [
                    "=" * 80,
                    f"artifact_dir={artifact_dir.resolve()}",
                    f"case={case_name}",
                    f"codec={row.get('codec', '')}",
                    f"outlier_k={row.get('outlier_k', '')}",
                    f"batch={row.get('batch', '')}",
                    f"prompt_len={row.get('prompt_len', '')}",
                    f"gen_len={row.get('gen_len', '')}",
                    f"loops={row.get('loops', '')}",
                    f"decode_throughput_tok_s={format_number(row.get('decode_throughput_tok_s'))}",
                    f"score_kernel_time_s={format_number(row.get('score_kernel_time_s'))}",
                    f"value_kernel_time_s={format_number(row.get('value_kernel_time_s'))}",
                    f"sparse_outlier_kernel_time_s={format_number(row.get('sparse_outlier_kernel_time_s'))}",
                    f"matched_counter_count={len(counter_names)}",
                    "-" * 80,
                ]
            )
            for name in counter_names:
                lines.append(f"{name}={format_number(counters.get(name))}")
            lines.append("")
        dump_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def write_csv(summary_path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        for row in rows:
            payload = {column: row.get(column, "") for column in SUMMARY_COLUMNS}
            writer.writerow(payload)


def write_markdown(summary_path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    lines: List[str] = [
        "# OPT-6.7B Regularity Ablation Summary",
        "",
        "This is a layout/kernel regularity ablation, not an equal-compression-budget apples-to-apples quantization comparison.",
        "",
        f"- `block_regular`: `{CASE_SPECS[0]['codec']}`, {CASE_SPECS[0]['outlier_note']}",
        f"- `channel_irregular_sparse`: `{CASE_SPECS[1]['codec']}`, {CASE_SPECS[1]['outlier_note']}",
        "",
        "Route intent:",
        "- `block_regular` should be evidenced by `block_w4a2_*` / `encoded_value_wv_int4_*` counters.",
        "- `channel_irregular_sparse` should be evidenced by `decode_backend_m3c_*`, `m4_grouped_*`, `m5_*`, and sparse/outlier correction counters.",
        "",
    ]

    if not rows:
        lines.extend(
            [
                "No completed artifacts were found under the requested base directory.",
                "",
                "The CSV still contains only the header row.",
                "",
            ]
        )
        summary_path.write_text("\n".join(lines), encoding="utf-8")
        return

    perf_headers = [
        "case",
        "batch",
        "prompt",
        "gen",
        "loops",
        "decode_tok/s",
        "decode_s",
        "prefill_s",
        "total_s",
        "peak_gpu_gb",
        "hidden_store_mb",
        "compression_ratio",
    ]
    perf_rows = [
        [
            row["case"],
            row["batch"],
            row["prompt_len"],
            row["gen_len"],
            row["loops"],
            row["decode_throughput_tok_s"],
            row["decode_latency_s"],
            row["prefill_latency_s"],
            row["total_latency_s"],
            row["peak_gpu_mem_gb"],
            row["hidden_store_size_mb"],
            row["compression_ratio"],
        ]
        for row in rows
    ]

    counter_headers = [
        "case",
        "batch",
        "score_kernel_s",
        "value_kernel_s",
        "sparse_outlier_s",
        "sparse_outlier_calls",
        "block_score_calls",
        "block_value_calls",
        "fallback_calls",
        "transient_calls",
        "encoded_prefix_mat",
        "encoded_kv_mat",
    ]
    counter_rows = [
        [
            row["case"],
            row["batch"],
            row["score_kernel_time_s"],
            row["value_kernel_time_s"],
            row["sparse_outlier_kernel_time_s"],
            row["sparse_outlier_calls"],
            row["block_regular_score_calls"],
            row["block_regular_value_calls"],
            row["fallback_calls"],
            row["transient_calls"],
            row["encoded_prefix_materialized"],
            row["encoded_kv_materialized"],
        ]
        for row in rows
    ]

    lines.extend(
        [
            "## Performance",
            "",
            md_table(perf_headers, perf_rows),
            "",
            "## Counters",
            "",
            md_table(counter_headers, counter_rows),
            "",
            "Full artifact paths are recorded in `regularity_ablation_summary.csv`.",
            "",
        ]
    )
    summary_path.write_text("\n".join(lines), encoding="utf-8")


def collect_rows(base_art: Path) -> Tuple[List[Dict[str, Any]], Dict[Tuple[str, int], List[Tuple[Path, Dict[str, Any], Dict[str, Any], Dict[str, Any]]]]]:
    rows: List[Dict[str, Any]] = []
    grouped_artifacts: Dict[Tuple[str, int], List[Tuple[Path, Dict[str, Any], Dict[str, Any], Dict[str, Any]]]] = defaultdict(list)

    for case_spec in CASE_SPECS:
        case_root = base_art / case_spec["folder"]
        if not case_root.is_dir():
            continue
        for artifact_dir in sorted(path for path in case_root.glob(case_spec["glob"]) if path.is_dir()):
            metrics = load_json(artifact_dir / "metrics.json")
            profile = load_json(artifact_dir / "hs_profile.json")
            if not metrics and not profile:
                print(f"[WARN] Skipping {artifact_dir}: missing metrics.json and hs_profile.json", file=sys.stderr)
                continue
            row = build_row(case_spec, artifact_dir, metrics, profile)
            rows.append(row)
            batch = as_int(row.get("batch"))
            if batch is not None:
                grouped_artifacts[(case_spec["case"], batch)].append((artifact_dir, metrics, profile, row))

    rows.sort(key=lambda row: (str(row.get("case", "")), as_int(row.get("batch")) or -1, as_int(row.get("prompt_len")) or -1, as_int(row.get("gen_len")) or -1))
    return rows, grouped_artifacts


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize OPT-6.7B block-regular vs channel-irregular sparse ablation artifacts.")
    parser.add_argument("--base-art", type=Path, default=DEFAULT_BASE_ART, help="Base artifact directory for the ablation run.")
    parser.add_argument("--summary-dir", type=Path, default=None, help="Output directory for summary files. Default: <base-art>/summary")
    args = parser.parse_args()

    base_art = args.base_art.resolve()
    summary_dir = (args.summary_dir or (base_art / "summary")).resolve()
    summary_dir.mkdir(parents=True, exist_ok=True)

    rows, grouped_artifacts = collect_rows(base_art)

    csv_path = summary_dir / "regularity_ablation_summary.csv"
    md_path = summary_dir / "regularity_ablation_summary.md"
    write_csv(csv_path, rows)
    write_markdown(md_path, rows)
    write_selected_counter_dumps(summary_dir, grouped_artifacts)

    print(f"[SUMMARY] csv={csv_path}")
    print(f"[SUMMARY] md={md_path}")
    print(f"[SUMMARY] rows={len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
