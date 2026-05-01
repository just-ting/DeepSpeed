import atexit
import json
import os
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch


_TRUE_VALUES = {"1", "true", "yes", "on"}


def enabled() -> bool:
    return os.environ.get("HS_PROFILE", "").strip().lower() in _TRUE_VALUES


def nvtx_enabled() -> bool:
    return os.environ.get("HS_NVTX", "").strip().lower() in _TRUE_VALUES


def sync_enabled() -> bool:
    return os.environ.get("HS_PROFILE_SYNC", "1").strip().lower() in _TRUE_VALUES


def output_path() -> str:
    return os.environ.get("HS_PROFILE_OUTPUT", "/tmp/hs_offload_profile.json")


def _sync_cuda() -> None:
    if sync_enabled() and torch.cuda.is_available():
        torch.cuda.synchronize()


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


def _load_json_payload(path: Path) -> dict[str, Any]:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError, TypeError, ValueError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _deep_merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        base_value = merged.get(key)
        if isinstance(base_value, dict) and isinstance(value, dict):
            merged[key] = _deep_merge_dicts(base_value, value)
        else:
            merged[key] = value
    return merged


class HSProfiler:
    def __init__(self) -> None:
        self.sections = defaultdict(
            lambda: {
                "count": 0,
                "total_s": 0.0,
                "max_s": 0.0,
                "first_s": None,
            }
        )
        self.counters = defaultdict(float)
        self.values = {}

    def add_duration(self, name: str, seconds: float) -> None:
        if not enabled():
            return
        section = self.sections[name]
        section["count"] += 1
        section["total_s"] += float(seconds)
        section["max_s"] = max(float(section["max_s"]), float(seconds))
        if section["first_s"] is None:
            section["first_s"] = float(seconds)

    def add_counter(self, name: str, amount: float = 1.0) -> None:
        if enabled():
            self.counters[name] += float(amount)

    def set_value(self, name: str, value: Any) -> None:
        if enabled():
            self.values[name] = _jsonable(value)

    def add_value(self, name: str, value: float) -> None:
        if enabled():
            self.values[name] = float(self.values.get(name, 0.0)) + float(value)

    def summary(self) -> dict[str, Any]:
        sections = {}
        for name, section in self.sections.items():
            count = int(section["count"])
            total_s = float(section["total_s"])
            sections[name] = {
                "count": count,
                "total_s": total_s,
                "avg_s": total_s / count if count else 0.0,
                "max_s": float(section["max_s"]),
                "first_s": section["first_s"],
            }
        return {
            "sections": sections,
            "counters": dict(self.counters),
            "values": self.values,
        }

    def dump(self, path: str | None = None) -> None:
        if not enabled():
            return
        target = Path(path or output_path())
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self.summary()
        if target.exists():
            payload = _deep_merge_dicts(_load_json_payload(target), payload)
        target.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


_PROFILER = HSProfiler()


def get_profiler() -> HSProfiler:
    return _PROFILER


@contextmanager
def section(name: str, sync_cuda: bool = False):
    if not enabled():
        yield
        return
    if sync_cuda:
        _sync_cuda()
    start = time.perf_counter()
    try:
        yield
    finally:
        if sync_cuda:
            _sync_cuda()
        _PROFILER.add_duration(name, time.perf_counter() - start)


@contextmanager
def nvtx_range(name: str):
    if not nvtx_enabled():
        yield
        return
    pushed = torch.cuda.is_available()
    if pushed:
        torch.cuda.nvtx.range_push(str(name))
    try:
        yield
    finally:
        if pushed:
            torch.cuda.nvtx.range_pop()

def nvtx_push(name: str) -> bool:
    if not nvtx_enabled():
        return False
    if not torch.cuda.is_available():
        return False
    try:
        torch.cuda.nvtx.range_push(str(name))
        return True
    except Exception:
        return False


def nvtx_pop(pushed: bool = True) -> None:
    if not pushed:
        return
    if not torch.cuda.is_available():
        return
    try:
        torch.cuda.nvtx.range_pop()
    except Exception:
        pass


def add_duration(name: str, seconds: float) -> None:
    _PROFILER.add_duration(name, seconds)


def add_counter(name: str, amount: float = 1.0) -> None:
    _PROFILER.add_counter(name, amount)


def set_value(name: str, value: Any) -> None:
    _PROFILER.set_value(name, value)


def add_value(name: str, value: float) -> None:
    _PROFILER.add_value(name, value)


def dump(path: str | None = None) -> None:
    _PROFILER.dump(path)


atexit.register(dump)
