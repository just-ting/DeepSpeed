#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path
from typing import Any

REQUIRED_POSITIVE = [
    (
        "block_w4a2_rope_score_backend_calls",
        (
            "block_w4a2_rope_score_kvhead_tile_calls",
            "block_w4a2_rope_score_rope_coeff_head_tile_calls",
            "block_w4a2_rope_fused_score_calls",
        ),
    ),
    (
        "encoded_value_wv_int4_calls",
        (
            "encoded_value_wv_int4_calls",
            "block_w4a2_rope_fused_value_calls",
        ),
    ),
    (
        "block_w4a2_weighted_hidden_block_optimized_compact_native_tile_calls",
        ("block_w4a2_weighted_hidden_block_optimized_compact_native_tile_calls",),
    ),
]
REQUIRED_ZERO = [
    "block_w4a2_rope_transient_calls",
    "block_w4a2_rope_fallback_calls",
    "block_w4a2_transient_native_staging_build_calls",
    "encoded_prefix_materialized",
    "encoded_kv_materialized",
    "block_w4a2_weighted_hidden_block_optimized_compact_native_tile_fallback_to_block_calls",
]
MONITORED_COUNTERS = set(REQUIRED_ZERO)
for _, aliases in REQUIRED_POSITIVE:
    MONITORED_COUNTERS.update(aliases)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def collect_counter_maps(node: Any, path: str = "$"):
    maps = []
    if isinstance(node, dict):
        runtime = node.get("hs_runtime")
        if isinstance(runtime, dict):
            maps.append((f"{path}.hs_runtime", runtime, True))
        if any(key in node for key in MONITORED_COUNTERS):
            maps.append((path, node, False))
        for key, value in node.items():
            maps.extend(collect_counter_maps(value, f"{path}.{key}"))
    elif isinstance(node, list):
        for idx, value in enumerate(node):
            maps.extend(collect_counter_maps(value, f"{path}[{idx}]"))
    return maps


def merge_counter_maps(paths):
    merged = {}
    sources = []
    explicit_runtime_map = False
    for path in paths:
        payload = load_json(path)
        maps = collect_counter_maps(payload)
        for map_path, counter_map, is_explicit_runtime in maps:
            sources.append(f"{path.name}:{map_path}")
            explicit_runtime_map = explicit_runtime_map or is_explicit_runtime
            for key, value in counter_map.items():
                if isinstance(value, (int, float)):
                    merged[key] = float(value)
                elif isinstance(value, bool):
                    merged[key] = float(value)
                elif isinstance(value, str):
                    merged[key] = value
    return merged, sources, explicit_runtime_map


def validate_counter_set(counters, explicit_runtime_map):
    failures = []
    notes = []

    for label, aliases in REQUIRED_POSITIVE:
        numeric_candidates = []
        non_numeric_candidates = []
        for key in aliases:
            if key not in counters:
                continue
            value = counters[key]
            try:
                numeric_candidates.append((key, float(value)))
            except Exception:
                non_numeric_candidates.append((key, value))
        if not numeric_candidates and not non_numeric_candidates:
            failures.append(f"FAIL + {label}: missing required positive counter")
            continue
        if not numeric_candidates:
            key, value = non_numeric_candidates[0]
            failures.append(f"FAIL + {label}: non-numeric value {value!r} via {key}")
            continue

        match_key, numeric = max(numeric_candidates, key=lambda item: item[1])
        if numeric <= 0.0:
            failures.append(f"FAIL + {label}: expected > 0, got {numeric}")
        elif match_key == label:
            notes.append(f"OK   + {label}={numeric}")
        else:
            notes.append(f"OK   + {label}={numeric} (via {match_key})")

    for key in REQUIRED_ZERO:
        if key not in counters:
            if explicit_runtime_map:
                failures.append(f"FAIL + {key}: missing required zero counter")
            else:
                notes.append(f"OK   + {key}=0 (missing in sparse counter map)")
            continue
        value = counters[key]
        try:
            numeric = float(value)
        except Exception:
            failures.append(f"FAIL + {key}: non-numeric value {value!r}")
            continue
        if numeric != 0.0:
            failures.append(f"FAIL + {key}: expected 0, got {numeric}")
        else:
            notes.append(f"OK   + {key}=0")
    return failures, notes


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate HS profiling counters for formal BlockW4A2 fused-kernel runs.")
    parser.add_argument("artifact", help="Artifact directory containing metrics.json and/or hs_profile.json, or a direct JSON file path.")
    args = parser.parse_args()

    artifact = Path(args.artifact).expanduser().resolve()
    if artifact.is_dir():
        candidate_paths = [artifact / "metrics.json", artifact / "hs_profile.json"]
        paths = [path for path in candidate_paths if path.is_file()]
    elif artifact.is_file():
        paths = [artifact]
    else:
        print(f"FAIL: artifact path does not exist: {artifact}")
        return 1

    if not paths:
        print(f"FAIL: no metrics.json or hs_profile.json found under {artifact}")
        return 1

    counters, sources, explicit_runtime_map = merge_counter_maps(paths)
    failures, notes = validate_counter_set(counters, explicit_runtime_map)

    print(f"Artifact: {artifact}")
    print("Sources:")
    for source in sorted(set(sources)):
        print(f"  - {source}")

    if failures:
        print("Result: FAIL")
        for failure in failures:
            print(failure)
        for note in notes:
            print(note)
        return 1

    print("Result: PASS")
    for note in notes:
        print(note)
    return 0


if __name__ == "__main__":
    sys.exit(main())
