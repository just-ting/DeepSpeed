import atexit
import csv
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch

_TRUE_VALUES = {"1", "true", "yes", "on"}
_DEFAULT_OUTPUT_PATH = Path("./research/results/weight_transfer_latency/weight_io_profile.csv")

_WEIGHT_KIND_TO_ID = {
    "OTHER": 0,
    "W_Q": 1,
    "W_K": 2,
    "W_V": 3,
    "W_O": 4,
    "W_MLP": 5,
}

_CSV_FIELDS = [
    "event_type",
    "event_id",
    "start_ms",
    "end_ms",
    "duration_ms",
    "raw_duration_ms",
    "allocated_duration_ms",
    "ds_id",
    "param_name",
    "layer_idx",
    "weight_kind",
    "numel",
    "bytes",
    "device",
    "dtype",
    "final_location",
    "ds_status",
    "forward_idx",
    "step_id",
    "current_submodule_name",
    "batch_param_count",
    "batch_total_numel",
    "batch_total_bytes",
    "extra_json",
]

_LAYER_PATTERNS = [
    re.compile(r"\.layers\.(\d+)\."),
    re.compile(r"\.h\.(\d+)\."),
    re.compile(r"\.block\.(\d+)\."),
    re.compile(r"\.layer\.(\d+)\."),
]

_LOCK = threading.RLock()
_TLS = threading.local()
_DS_ID_TO_NAME: Dict[int, str] = {}
_PARAM_OBJ_ID_TO_NAME: Dict[int, str] = {}
_CPU_EVENTS: List[Dict[str, Any]] = []
_CUDA_EVENTS: List[Dict[str, Any]] = []
_ATEXIT_REGISTERED = False
_DEFAULT_CASE_DIR: Optional[str] = None
_EVENT_ID_COUNTER = 0


def enabled() -> bool:
    on = os.environ.get("HS_WEIGHT_IO_PROFILE", "").strip().lower() in _TRUE_VALUES
    if on:
        _ensure_atexit_registered()
    return on


def now_ms() -> float:
    return time.perf_counter() * 1000.0


def _ensure_atexit_registered() -> None:
    global _ATEXIT_REGISTERED
    with _LOCK:
        if _ATEXIT_REGISTERED:
            return
        atexit.register(_atexit_flush)
        _ATEXIT_REGISTERED = True


def _atexit_flush() -> None:
    try:
        flush_csv()
    except Exception:
        pass


def _next_event_id() -> int:
    global _EVENT_ID_COUNTER
    with _LOCK:
        _EVENT_ID_COUNTER += 1
        return int(_EVENT_ID_COUNTER)


def _safe_int(value: Any, default: int = -1) -> int:
    try:
        if value is None:
            return default
        return int(value)
    except Exception:
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except Exception:
        return default


def _enum_name(value: Any) -> str:
    if value is None:
        return ""
    try:
        name = getattr(value, "name", None)
        if name is not None:
            return str(name)
    except Exception:
        pass
    try:
        return str(value)
    except Exception:
        return ""


def _jsonable(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    try:
        return float(value)
    except Exception:
        return str(value)


def _layer_idx_from_name(name: str) -> int:
    if not name:
        return -1
    for pattern in _LAYER_PATTERNS:
        match = pattern.search(name)
        if match:
            return _safe_int(match.group(1), default=-1)
    return -1


def weight_kind_from_param_name(name: str) -> str:
    name = (name or "").strip()
    if not name:
        return "OTHER"

    if name.endswith("self_attn.q_proj.weight"):
        return "W_Q"
    if name.endswith("self_attn.k_proj.weight"):
        return "W_K"
    if name.endswith("self_attn.v_proj.weight"):
        return "W_V"
    if name.endswith("self_attn.o_proj.weight") or name.endswith("self_attn.out_proj.weight"):
        return "W_O"

    mlp_suffixes = (
        "mlp.gate_proj.weight",
        "mlp.up_proj.weight",
        "mlp.down_proj.weight",
        "fc1.weight",
        "fc2.weight",
    )
    if any(name.endswith(suffix) for suffix in mlp_suffixes):
        return "W_MLP"

    return "OTHER"


def weight_kind_id(weight_kind: str) -> int:
    return int(_WEIGHT_KIND_TO_ID.get(str(weight_kind), _WEIGHT_KIND_TO_ID["OTHER"]))


def classify_param_name(name: str) -> Tuple[int, str]:
    return _layer_idx_from_name(name), weight_kind_from_param_name(name)


def _thread_context() -> Dict[str, Any]:
    ctx = getattr(_TLS, "context", None)
    if ctx is None:
        ctx = {}
        _TLS.context = ctx
    return ctx


def set_context(**kwargs) -> None:
    if not kwargs:
        return
    ctx = _thread_context()
    ctx.update(kwargs)

    case_dir = kwargs.get("case_dir")
    if case_dir is not None:
        global _DEFAULT_CASE_DIR
        with _LOCK:
            _DEFAULT_CASE_DIR = str(case_dir)


def clear_context() -> None:
    _TLS.context = {}


def _resolve_param_name(param: Any, ds_id: int) -> str:
    with _LOCK:
        if ds_id >= 0 and ds_id in _DS_ID_TO_NAME:
            return _DS_ID_TO_NAME[ds_id]
        obj_name = _PARAM_OBJ_ID_TO_NAME.get(id(param))
        if obj_name is not None:
            return obj_name

    if ds_id >= 0:
        return f"param_ds{ds_id}"
    return f"param_obj{id(param)}"


def _infer_numel(param: Any) -> int:
    for candidate in (
        getattr(param, "ds_numel", None),
        getattr(getattr(param, "ds_tensor", None), "ds_numel", None),
    ):
        if candidate is not None:
            return _safe_int(candidate, default=0)

    try:
        return _safe_int(param.numel(), default=0)
    except Exception:
        return 0


def _infer_element_size(param: Any) -> int:
    for obj in (param, getattr(param, "ds_tensor", None)):
        if obj is None:
            continue
        try:
            return _safe_int(obj.element_size(), default=0)
        except Exception:
            continue
    return 0


def _param_snapshot(param: Any) -> Dict[str, Any]:
    ds_id = _safe_int(getattr(param, "ds_id", None), default=-1)
    param_name = _resolve_param_name(param, ds_id)
    layer_idx, weight_kind = classify_param_name(param_name)
    numel = _infer_numel(param)
    bytes_ = int(numel * _infer_element_size(param))

    ds_tensor = getattr(param, "ds_tensor", None)

    device = ""
    for obj in (param, ds_tensor):
        try:
            candidate = getattr(obj, "device", None)
            if candidate is not None:
                device = str(candidate)
                if device:
                    break
        except Exception:
            continue

    dtype = ""
    for obj in (param, ds_tensor):
        try:
            candidate = getattr(obj, "dtype", None)
            if candidate is not None:
                dtype = str(candidate)
                if dtype:
                    break
        except Exception:
            continue

    ds_status = _enum_name(getattr(param, "ds_status", None))
    if not ds_status and ds_tensor is not None:
        ds_status = _enum_name(getattr(ds_tensor, "status", None))

    return {
        "ds_id": ds_id,
        "param_name": param_name,
        "layer_idx": int(layer_idx),
        "weight_kind": weight_kind,
        "numel": int(numel),
        "bytes": int(bytes_),
        "device": device,
        "dtype": dtype,
        "final_location": _enum_name(getattr(ds_tensor, "final_location", None)),
        "ds_status": ds_status,
    }


def _normalize_params(params: Optional[Union[Any, Sequence[Any], Iterable[Any]]]) -> List[Any]:
    if params is None:
        return []
    if isinstance(params, (list, tuple)):
        return list(params)

    # Parameter objects are iterable, but we want one row for a single param object.
    if hasattr(params, "ds_id") or hasattr(params, "ds_tensor"):
        return [params]

    try:
        return list(params)
    except Exception:
        return [params]


def _normalize_bytes_override(
    bytes_override: Optional[Union[int, float, Sequence[Union[int, float]]]],
    count: int,
) -> List[Optional[int]]:
    if count <= 0:
        return []
    if bytes_override is None:
        return [None] * count

    if isinstance(bytes_override, (int, float)):
        return [int(bytes_override)] * count

    try:
        values = list(bytes_override)
    except Exception:
        return [None] * count

    out: List[Optional[int]] = []
    for idx in range(count):
        if idx < len(values):
            try:
                out.append(int(values[idx]))
            except Exception:
                out.append(None)
        else:
            out.append(None)
    return out


def _build_base_row(
    event_id: int,
    event_type: str,
    start_ms_value: float,
    end_ms_value: Optional[float],
    forward_idx: Optional[int],
    step_id: Optional[int],
    current_submodule_name: Optional[str],
    batch_param_count: int,
    batch_total_numel: int,
    batch_total_bytes: int,
    extra: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    ctx = dict(_thread_context())
    merged_extra = _jsonable(ctx)
    if not isinstance(merged_extra, dict):
        merged_extra = {}

    if extra:
        try:
            merged_extra.update(_jsonable(extra))
        except Exception:
            merged_extra.update({"extra": _jsonable(extra)})

    row = {
        "event_type": str(event_type),
        "event_id": int(event_id),
        "start_ms": float(start_ms_value),
        "end_ms": float(end_ms_value) if end_ms_value is not None else None,
        "duration_ms": None,
        "raw_duration_ms": None,
        "allocated_duration_ms": None,
        "forward_idx": _safe_int(forward_idx if forward_idx is not None else ctx.get("forward_idx"), default=-1),
        "step_id": _safe_int(step_id if step_id is not None else ctx.get("step_id"), default=-1),
        "current_submodule_name": str(
            current_submodule_name
            if current_submodule_name is not None
            else ctx.get("current_submodule_name", "")
        ),
        "batch_param_count": int(batch_param_count),
        "batch_total_numel": int(batch_total_numel),
        "batch_total_bytes": int(batch_total_bytes),
        "extra_json": merged_extra,
    }
    return row


def _allocated_duration_ms(row: Dict[str, Any], raw_duration_ms: Optional[float]) -> Optional[float]:
    if raw_duration_ms is None:
        return None

    extra_json = row.get("extra_json")
    attribution = ""
    if isinstance(extra_json, dict):
        attribution = str(extra_json.get("attribution", ""))

    if attribution == "batch_shared":
        row_bytes = max(_safe_float(row.get("bytes"), default=0.0), 0.0)
        batch_total_bytes = max(_safe_float(row.get("batch_total_bytes"), default=0.0), 0.0)
        if batch_total_bytes > 0.0:
            return float(raw_duration_ms) * (row_bytes / batch_total_bytes)
        batch_count = _safe_int(row.get("batch_param_count"), default=0)
        if batch_count > 0:
            return float(raw_duration_ms) / float(batch_count)

    return float(raw_duration_ms)


def _annotate_row_duration(row: Dict[str, Any], raw_duration_ms: Optional[float]) -> None:
    row["raw_duration_ms"] = raw_duration_ms
    row["allocated_duration_ms"] = _allocated_duration_ms(row, raw_duration_ms)
    # Keep legacy duration_ms as raw_duration_ms for backward compatibility.
    row["duration_ms"] = raw_duration_ms

    if row.get("end_ms") is None and raw_duration_ms is not None:
        row["end_ms"] = float(row["start_ms"]) + float(raw_duration_ms)


def _rows_for_event(
    event_id: int,
    event_type: str,
    params: List[Any],
    start_ms_value: float,
    end_ms_value: Optional[float],
    forward_idx: Optional[int],
    step_id: Optional[int],
    current_submodule_name: Optional[str],
    batch_param_count: Optional[int],
    batch_total_numel: Optional[int],
    batch_total_bytes: Optional[int],
    bytes_override: Optional[Union[int, float, Sequence[Union[int, float]]]],
    extra: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    snapshots = [_param_snapshot(param) for param in params]

    if not snapshots:
        snapshots = [
            {
                "ds_id": -1,
                "param_name": "",
                "layer_idx": -1,
                "weight_kind": "OTHER",
                "numel": 0,
                "bytes": 0,
                "device": "",
                "dtype": "",
                "final_location": "",
                "ds_status": "",
            }
        ]

    overrides = _normalize_bytes_override(bytes_override, len(snapshots))
    for idx, override_bytes in enumerate(overrides):
        if override_bytes is not None:
            snapshots[idx]["bytes"] = max(int(override_bytes), 0)

    computed_batch_count = int(batch_param_count) if batch_param_count is not None else len(snapshots)
    computed_batch_numel = (
        int(batch_total_numel)
        if batch_total_numel is not None
        else int(sum(int(snapshot.get("numel", 0)) for snapshot in snapshots))
    )
    computed_batch_bytes = (
        int(batch_total_bytes)
        if batch_total_bytes is not None
        else int(sum(int(snapshot.get("bytes", 0)) for snapshot in snapshots))
    )

    base_row = _build_base_row(
        event_id=event_id,
        event_type=event_type,
        start_ms_value=start_ms_value,
        end_ms_value=end_ms_value,
        forward_idx=forward_idx,
        step_id=step_id,
        current_submodule_name=current_submodule_name,
        batch_param_count=computed_batch_count,
        batch_total_numel=computed_batch_numel,
        batch_total_bytes=computed_batch_bytes,
        extra=extra,
    )

    rows: List[Dict[str, Any]] = []
    for snapshot in snapshots:
        row = dict(base_row)
        row.update(snapshot)
        rows.append(row)
    return rows


def register_named_parameters(named_parameters: Iterable[Tuple[str, Any]]) -> None:
    if not enabled():
        return

    _ensure_atexit_registered()

    with _LOCK:
        for name, param in named_parameters:
            param_name = str(name)
            _PARAM_OBJ_ID_TO_NAME[id(param)] = param_name

            ds_id = _safe_int(getattr(param, "ds_id", None), default=-1)
            if ds_id >= 0:
                _DS_ID_TO_NAME[ds_id] = param_name


def record_cpu_event(
    event_type: str,
    params: Optional[Union[Any, Sequence[Any], Iterable[Any]]] = None,
    start_ms: Optional[float] = None,
    end_ms: Optional[float] = None,
    *,
    forward_idx: Optional[int] = None,
    step_id: Optional[int] = None,
    current_submodule_name: Optional[str] = None,
    batch_param_count: Optional[int] = None,
    batch_total_numel: Optional[int] = None,
    batch_total_bytes: Optional[int] = None,
    bytes_override: Optional[Union[int, float, Sequence[Union[int, float]]]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    if not enabled():
        return

    start_ms_value = _safe_float(start_ms, default=now_ms())
    end_ms_value = _safe_float(end_ms, default=now_ms())
    if end_ms_value < start_ms_value:
        start_ms_value, end_ms_value = end_ms_value, start_ms_value

    params_list = _normalize_params(params)
    event_id = _next_event_id()
    rows = _rows_for_event(
        event_id=event_id,
        event_type=event_type,
        params=params_list,
        start_ms_value=start_ms_value,
        end_ms_value=end_ms_value,
        forward_idx=forward_idx,
        step_id=step_id,
        current_submodule_name=current_submodule_name,
        batch_param_count=batch_param_count,
        batch_total_numel=batch_total_numel,
        batch_total_bytes=batch_total_bytes,
        bytes_override=bytes_override,
        extra=extra,
    )

    raw_duration_ms = float(end_ms_value - start_ms_value)
    for row in rows:
        _annotate_row_duration(row, raw_duration_ms)

    with _LOCK:
        _CPU_EVENTS.extend(rows)


def record_cuda_event(
    event_type: str,
    params: Optional[Union[Any, Sequence[Any], Iterable[Any]]],
    start_event: Any,
    end_event: Any,
    *,
    start_ms: Optional[float] = None,
    forward_idx: Optional[int] = None,
    step_id: Optional[int] = None,
    current_submodule_name: Optional[str] = None,
    batch_param_count: Optional[int] = None,
    batch_total_numel: Optional[int] = None,
    batch_total_bytes: Optional[int] = None,
    bytes_override: Optional[Union[int, float, Sequence[Union[int, float]]]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    if not enabled():
        return

    params_list = _normalize_params(params)
    event_id = _next_event_id()
    rows = _rows_for_event(
        event_id=event_id,
        event_type=event_type,
        params=params_list,
        start_ms_value=_safe_float(start_ms, default=now_ms()),
        end_ms_value=None,
        forward_idx=forward_idx,
        step_id=step_id,
        current_submodule_name=current_submodule_name,
        batch_param_count=batch_param_count,
        batch_total_numel=batch_total_numel,
        batch_total_bytes=batch_total_bytes,
        bytes_override=bytes_override,
        extra=extra,
    )

    with _LOCK:
        _CUDA_EVENTS.append(
            {
                "event_id": int(event_id),
                "rows": rows,
                "start_event": start_event,
                "end_event": end_event,
            }
        )


def _resolve_output_path(path: Optional[str] = None) -> Path:
    env_path = os.environ.get("HS_WEIGHT_IO_PROFILE_PATH", "").strip()
    if env_path:
        return Path(env_path).expanduser().resolve()

    if path:
        candidate = Path(path).expanduser().resolve()
        if candidate.suffix.lower() != ".csv":
            candidate = candidate / "weight_io_profile.csv"
        return candidate

    case_dir = None
    with _LOCK:
        case_dir = _DEFAULT_CASE_DIR

    if case_dir:
        return (Path(case_dir).expanduser().resolve() / "weight_io_profile.csv")

    return _DEFAULT_OUTPUT_PATH.expanduser().resolve()


def _finalize_row_for_csv(row: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key in _CSV_FIELDS:
        value = row.get(key)
        if key == "extra_json":
            value = json.dumps(_jsonable(value if isinstance(value, dict) else {}), sort_keys=True)
        elif key in (
            "start_ms",
            "end_ms",
            "duration_ms",
            "raw_duration_ms",
            "allocated_duration_ms",
        ):
            if value is None:
                value = ""
            else:
                value = f"{float(value):.6f}"
        elif key in (
            "event_id",
            "ds_id",
            "layer_idx",
            "numel",
            "bytes",
            "forward_idx",
            "step_id",
            "batch_param_count",
            "batch_total_numel",
            "batch_total_bytes",
        ):
            if value is None:
                value = ""
            else:
                value = str(int(value))
        else:
            value = "" if value is None else str(value)
        out[key] = value
    return out


def flush_csv(path: Optional[str] = None) -> Optional[str]:
    if not enabled():
        return None

    _ensure_atexit_registered()

    with _LOCK:
        if not _CPU_EVENTS and not _CUDA_EVENTS:
            return None
        cpu_events = list(_CPU_EVENTS)
        cuda_events = list(_CUDA_EVENTS)
        _CPU_EVENTS.clear()
        _CUDA_EVENTS.clear()

    if cuda_events and torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass

    resolved_rows: List[Dict[str, Any]] = []
    resolved_rows.extend(cpu_events)

    for event in cuda_events:
        rows = [dict(row) for row in event.get("rows", [])]
        raw_duration_ms: Optional[float] = None
        try:
            raw_duration_ms = float(event["start_event"].elapsed_time(event["end_event"]))
        except Exception:
            raw_duration_ms = None

        for row in rows:
            _annotate_row_duration(row, raw_duration_ms)
            resolved_rows.append(row)

    output_path = _resolve_output_path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    write_header = not output_path.exists() or output_path.stat().st_size == 0
    with output_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_CSV_FIELDS)
        if write_header:
            writer.writeheader()
        for row in resolved_rows:
            writer.writerow(_finalize_row_for_csv(row))

    return str(output_path)


def reset() -> None:
    global _EVENT_ID_COUNTER
    with _LOCK:
        _CPU_EVENTS.clear()
        _CUDA_EVENTS.clear()
        _DS_ID_TO_NAME.clear()
        _PARAM_OBJ_ID_TO_NAME.clear()
        _EVENT_ID_COUNTER = 0
