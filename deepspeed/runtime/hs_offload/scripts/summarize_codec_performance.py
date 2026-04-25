"""
Summarize HS-offload codec performance profiles.

This script reads the profiling JSON files produced by lm_eval HS-offload runs
and pairs them with the corresponding lm_eval results JSON files when present.
It does not run models or mutate experiment outputs.

Usage:
python3 summarize_codec_performance.py   --root test/test_codecs_performance   --model Llama-2-7b-hf   --format csv --output test/test_codecs_performance/Llama-2-7b-hf/codec_performance_summary.csv

"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any


DEFAULT_ROOT = (
    Path(__file__).resolve().parent
    / "test"
    / "test_codecs_performance"
)

PROFILE_RE = re.compile(
    r"^hs_profile_(?P<codec>.+)_(?P<task>[^_]+)_limit(?P<limit>\d+)\.json$"
)

FIELDNAMES = [
    "model",
    "codec",
    "task",
    "limit",
    "outlier_k",
    "eval_total_s",
    "model_load_s",
    "deepspeed_init_s",
    "hs_init_s",
    "generate_total_s",
    "generate_avg_s",
    "generate_first_s",
    "generated_tokens",
    "max_new_token_budget",
    "token_budget_used_pct",
    "prefill_gpu_s",
    "decode_gpu_s",
    "decode_count",
    "decode_avg_ms",
    "codec_decode_s",
    "restore_total_s",
    "restore_h2d_s",
    "restore_slot_copy_s",
    "offload_d2h_s",
    "compression_ratio",
    "compressed_size_ratio",
    "compression_savings",
    "compressed_input_gib",
    "compressed_output_gib",
    "em",
    "f1",
    "acc",
    "acc_norm",
    "perplexity",
    "result_file",
    "profile_file",
    "notes",
]


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def _section_total(profile: dict[str, Any], name: str) -> float | None:
    section = profile.get("sections", {}).get(name)
    if not isinstance(section, dict):
        return None
    return _to_float(section.get("total_s"))


def _section_avg(profile: dict[str, Any], name: str) -> float | None:
    section = profile.get("sections", {}).get(name)
    if not isinstance(section, dict):
        return None
    return _to_float(section.get("avg_s"))


def _section_first(profile: dict[str, Any], name: str) -> float | None:
    section = profile.get("sections", {}).get(name)
    if not isinstance(section, dict):
        return None
    return _to_float(section.get("first_s"))


def _value(profile: dict[str, Any], dotted_key: str) -> Any:
    current: Any = profile.get("values", {})
    if isinstance(current, dict) and dotted_key in current:
        return current[dotted_key]
    for part in dotted_key.split("."):
        if not isinstance(current, dict):
            return None
        current = current.get(part)
    return current


def _to_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _fmt(value: Any, digits: int = 3) -> str:
    number = _to_float(value)
    if number is None:
        return ""
    if abs(number) >= 100:
        return f"{number:.1f}"
    if abs(number) >= 10:
        return f"{number:.2f}"
    return f"{number:.{digits}f}"


def _latest_file(paths: list[Path]) -> Path | None:
    if not paths:
        return None
    return max(paths, key=lambda path: path.stat().st_mtime)


def _find_result_file(profile_path: Path) -> Path | None:
    outputs_dir = profile_path.with_name(f"{profile_path.stem}_outputs")
    if not outputs_dir.exists():
        return None
    return _latest_file(list(outputs_dir.rglob("results_*.json")))


def _task_metrics(result: dict[str, Any], task: str) -> dict[str, float | None]:
    task_result = result.get("results", {}).get(task, {})
    if not isinstance(task_result, dict):
        task_result = {}
    return {
        "em": _to_float(task_result.get("em,none")),
        "f1": _to_float(task_result.get("f1,none")),
        "acc": _to_float(task_result.get("acc,none")),
        "acc_norm": _to_float(task_result.get("acc_norm,none")),
        "perplexity": _to_float(task_result.get("perplexity,none")),
    }


def _result_eval_time(result: dict[str, Any]) -> float | None:
    raw = result.get("total_evaluation_time_seconds")
    if raw is None:
        raw = result.get("config", {}).get("total_evaluation_time_seconds")
    return _to_float(raw)


def _result_compression(result: dict[str, Any]) -> dict[str, Any]:
    compression = result.get("config", {}).get("hs_compression", {})
    return compression if isinstance(compression, dict) else {}


def _parse_profile_name(path: Path) -> dict[str, str] | None:
    match = PROFILE_RE.match(path.name)
    if match is None:
        return None
    return match.groupdict()


def _profile_paths(root: Path, model: str | None) -> list[Path]:
    candidates = sorted(root.glob("*/hs_profile_*.json"))
    if model is not None:
        candidates = [path for path in candidates if path.parent.name == model]
    return [path for path in candidates if _parse_profile_name(path) is not None]


def summarize_profile(path: Path) -> dict[str, Any]:
    parsed = _parse_profile_name(path)
    if parsed is None:
        raise ValueError(f"Unrecognized profile file name: {path.name}")

    profile = _load_json(path)
    result_path = _find_result_file(path)
    result = _load_json(result_path) if result_path is not None else {}

    codec = str(_value(profile, "hs_config.codec_name") or parsed["codec"])
    task = parsed["task"]
    metrics = _task_metrics(result, task)

    hs_runtime = _value(profile, "hs_runtime") or {}
    if not isinstance(hs_runtime, dict):
        hs_runtime = {}
    compression = _result_compression(result)

    generated_tokens = _to_float(
        _value(profile, "lm_eval.model_generate.generated_tokens")
    )
    max_new_token_budget = _to_float(
        _value(profile, "lm_eval.model_generate.max_new_token_budget")
    )
    token_budget_used_pct = None
    if generated_tokens is not None and max_new_token_budget:
        token_budget_used_pct = generated_tokens / max_new_token_budget * 100.0

    decode_count = _to_float(hs_runtime.get("decode_forward_count"))
    decode_avg_s = _to_float(hs_runtime.get("decode_forward_avg_gpu_time_s"))
    decode_avg_ms = decode_avg_s * 1000.0 if decode_avg_s is not None else None

    compressed_input_bytes = _to_float(
        compression.get("input_bytes", hs_runtime.get("compressed_input_bytes"))
    )
    compressed_output_bytes = _to_float(
        compression.get("output_bytes", hs_runtime.get("compressed_output_bytes"))
    )

    notes: list[str] = []
    if result_path is None:
        notes.append("missing lm_eval results")
    if generated_tokens is not None and max_new_token_budget is not None:
        if generated_tokens >= max_new_token_budget:
            notes.append("hit generation budget")
        elif max_new_token_budget > 0:
            notes.append(f"used {_fmt(token_budget_used_pct, 1)}% token budget")

    return {
        "model": path.parent.name,
        "codec": codec,
        "task": task,
        "limit": int(parsed["limit"]),
        "outlier_k": _value(profile, "hs_config.outlier_k")
        or _value(profile, "adapter.hs_outlier_k"),
        "eval_total_s": _result_eval_time(result),
        "model_load_s": _section_total(profile, "adapter.model_from_pretrained"),
        "deepspeed_init_s": _section_total(profile, "adapter.deepspeed_initialize"),
        "hs_init_s": _section_total(profile, "adapter.set_hidden_state_offload"),
        "generate_total_s": _section_total(profile, "lm_eval.generate_until_total"),
        "generate_avg_s": _section_avg(profile, "lm_eval.model_generate"),
        "generate_first_s": _section_first(profile, "lm_eval.model_generate"),
        "generated_tokens": generated_tokens,
        "max_new_token_budget": max_new_token_budget,
        "token_budget_used_pct": token_budget_used_pct,
        "prefill_gpu_s": _to_float(hs_runtime.get("prefill_forward_gpu_time_s")),
        "decode_gpu_s": _to_float(hs_runtime.get("decode_forward_gpu_time_s")),
        "decode_count": decode_count,
        "decode_avg_ms": decode_avg_ms,
        "codec_decode_s": _to_float(hs_runtime.get("decompression_time_s")),
        "restore_total_s": _to_float(hs_runtime.get("restore_total_time_s")),
        "restore_h2d_s": _to_float(hs_runtime.get("restore_h2d_time_s")),
        "restore_slot_copy_s": _to_float(hs_runtime.get("restore_slot_copy_time_s")),
        "offload_d2h_s": _to_float(hs_runtime.get("offload_d2h_time_s")),
        "compression_ratio": _to_float(
            compression.get("compression_ratio", hs_runtime.get("compression_ratio"))
        ),
        "compressed_size_ratio": _to_float(
            compression.get(
                "compressed_size_ratio", hs_runtime.get("compressed_size_ratio")
            )
        ),
        "compression_savings": _to_float(
            compression.get("compression_savings", hs_runtime.get("compression_savings"))
        ),
        "compressed_input_gib": (
            compressed_input_bytes / 1024.0**3
            if compressed_input_bytes is not None
            else None
        ),
        "compressed_output_gib": (
            compressed_output_bytes / 1024.0**3
            if compressed_output_bytes is not None
            else None
        ),
        "em": metrics["em"],
        "f1": metrics["f1"],
        "acc": metrics["acc"],
        "acc_norm": metrics["acc_norm"],
        "perplexity": metrics["perplexity"],
        "result_file": str(result_path) if result_path is not None else "",
        "profile_file": str(path),
        "notes": "; ".join(notes),
    }


def _markdown(rows: list[dict[str, Any]]) -> str:
    columns = [
        ("codec", "codec"),
        ("outlier_k", "k"),
        ("eval_total_s", "eval_s"),
        ("generate_total_s", "gen_s"),
        ("generated_tokens", "gen_tok"),
        ("token_budget_used_pct", "budget_%"),
        ("decode_avg_ms", "decode_avg_ms"),
        ("codec_decode_s", "codec_decode_s"),
        ("restore_total_s", "restore_s"),
        ("compression_ratio", "comp_ratio"),
        ("compressed_size_ratio", "size_ratio"),
        ("em", "em"),
        ("f1", "f1"),
        ("notes", "notes"),
    ]
    lines = [
        "| " + " | ".join(label for _, label in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        cells: list[str] = []
        for key, _ in columns:
            value = row.get(key)
            if key == "codec" or key == "notes":
                cells.append(str(value or ""))
            elif key == "outlier_k":
                cells.append("" if value is None else str(value))
            elif key in {"generated_tokens"}:
                number = _to_float(value)
                cells.append("" if number is None else str(int(number)))
            elif key == "token_budget_used_pct":
                cells.append(_fmt(value, 1))
            else:
                cells.append(_fmt(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _csv(rows: list[dict[str, Any]], output: Path | None) -> str | None:
    if output is None:
        writer = csv.DictWriter(sys.stdout, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
        return None

    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize HS-offload codec performance from profile/results JSON."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT,
        help=f"Experiment root directory. Default: {DEFAULT_ROOT}",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional model directory name filter, for example Llama-2-13b-hf.",
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "csv", "json"),
        default="markdown",
        help="Output format.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output file path. Prints to stdout when omitted.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    if not root.exists():
        raise SystemExit(f"Root directory does not exist: {root}")

    rows = [summarize_profile(path) for path in _profile_paths(root, args.model)]
    rows.sort(key=lambda row: (str(row["model"]), str(row["codec"])))

    if args.format == "markdown":
        text = _markdown(rows) + "\n"
        if args.output is None:
            print(text, end="")
        else:
            args.output.write_text(text, encoding="utf-8")
    elif args.format == "json":
        text = json.dumps(rows, indent=2, sort_keys=True) + "\n"
        if args.output is None:
            print(text, end="")
        else:
            args.output.write_text(text, encoding="utf-8")
    else:
        _csv(rows, args.output)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
