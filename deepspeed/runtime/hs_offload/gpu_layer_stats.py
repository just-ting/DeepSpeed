from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import torch

try:
    import pynvml
except ImportError:  # pragma: no cover - exercised via explicit runtime error.
    pynvml = None


@dataclass(frozen=True)
class GPUSample:
    alloc_bytes: int
    reserved_bytes: int
    total_bytes: int
    gpu_util: float
    memory_util: float


class _NVMLGPUSampleProvider:
    def __init__(self, device_index: Optional[int] = None):
        if not torch.cuda.is_available():
            raise RuntimeError("[HSOffload] decode GPU stats require CUDA.")
        if pynvml is None:
            raise RuntimeError(
                "[HSOffload] decode GPU stats require pynvml. Install nvidia-ml-py or disable --decode-gpu-stats."
            )

        self._device_index = int(torch.cuda.current_device() if device_index is None else device_index)
        self._device = torch.device(f"cuda:{self._device_index}")
        pynvml.nvmlInit()
        self._handle = pynvml.nvmlDeviceGetHandleByIndex(self._device_index)
        _, total_bytes = torch.cuda.mem_get_info(self._device)
        self._total_bytes = int(total_bytes)

    @property
    def device_index(self) -> int:
        return int(self._device_index)

    def sample(self) -> GPUSample:
        alloc_bytes = int(torch.cuda.memory_allocated(self._device))
        reserved_bytes = int(torch.cuda.memory_reserved(self._device))
        util = pynvml.nvmlDeviceGetUtilizationRates(self._handle)
        return GPUSample(
            alloc_bytes=alloc_bytes,
            reserved_bytes=reserved_bytes,
            total_bytes=int(self._total_bytes),
            gpu_util=float(util.gpu),
            memory_util=float(util.memory),
        )


class DecodeGPULayerStatsRecorder:
    def __init__(
        self,
        sample_interval_ms: float = 2.0,
        sample_provider: Optional[Callable[[], GPUSample]] = None,
        device_index: Optional[int] = None,
    ):
        if float(sample_interval_ms) <= 0.0:
            raise ValueError("sample_interval_ms must be positive.")

        self.sample_interval_ms = float(sample_interval_ms)
        self.sample_interval_s = self.sample_interval_ms / 1000.0
        provider_owner = None
        if sample_provider is None:
            provider_owner = _NVMLGPUSampleProvider(device_index=device_index)
            sample_provider = provider_owner.sample

        self._provider_owner = provider_owner
        self._sample_provider = sample_provider
        self.device_index = (
            int(getattr(provider_owner, "device_index"))
            if provider_owner is not None and hasattr(provider_owner, "device_index")
            else (int(device_index) if device_index is not None else None)
        )
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._sampler_thread = None
        self._active_key: Optional[Tuple[int, int]] = None
        self._active_session_id = 0
        self._records: Dict[Tuple[int, int], Dict[str, float]] = {}
        self._token_decode_past_lens: Dict[int, int] = {}

    def _ensure_sampler_started(self):
        if self._sampler_thread is not None:
            return
        thread = threading.Thread(
            target=self._sampler_loop,
            name="hs-decode-gpu-stats",
            daemon=True,
        )
        thread.start()
        self._sampler_thread = thread

    def _sampler_loop(self):
        while not self._stop_event.is_set():
            self._record_active_layer_sample()
            self._stop_event.wait(self.sample_interval_s)

    def _new_record(self) -> Dict[str, float]:
        return {
            "sample_count": 0.0,
            "alloc_bytes_sum": 0.0,
            "alloc_bytes_max": 0.0,
            "reserved_bytes_sum": 0.0,
            "reserved_bytes_max": 0.0,
            "alloc_pct_sum": 0.0,
            "alloc_pct_max": 0.0,
            "reserved_pct_sum": 0.0,
            "reserved_pct_max": 0.0,
            "gpu_util_sum": 0.0,
            "gpu_util_max": 0.0,
            "memory_util_sum": 0.0,
            "memory_util_max": 0.0,
        }

    @staticmethod
    def _pct(value: float, total: float) -> float:
        if total <= 0.0:
            return 0.0
        return float(value) * 100.0 / float(total)

    def _accumulate(self, record: Dict[str, float], sample: GPUSample):
        alloc_pct = self._pct(sample.alloc_bytes, sample.total_bytes)
        reserved_pct = self._pct(sample.reserved_bytes, sample.total_bytes)

        record["sample_count"] += 1.0
        record["alloc_bytes_sum"] += float(sample.alloc_bytes)
        record["alloc_bytes_max"] = max(record["alloc_bytes_max"], float(sample.alloc_bytes))
        record["reserved_bytes_sum"] += float(sample.reserved_bytes)
        record["reserved_bytes_max"] = max(record["reserved_bytes_max"], float(sample.reserved_bytes))
        record["alloc_pct_sum"] += alloc_pct
        record["alloc_pct_max"] = max(record["alloc_pct_max"], alloc_pct)
        record["reserved_pct_sum"] += reserved_pct
        record["reserved_pct_max"] = max(record["reserved_pct_max"], reserved_pct)
        record["gpu_util_sum"] += float(sample.gpu_util)
        record["gpu_util_max"] = max(record["gpu_util_max"], float(sample.gpu_util))
        record["memory_util_sum"] += float(sample.memory_util)
        record["memory_util_max"] = max(record["memory_util_max"], float(sample.memory_util))

    def _record_active_layer_sample(self) -> bool:
        with self._lock:
            key = self._active_key
            session_id = self._active_session_id
        if key is None:
            return False

        sample = self._sample_provider()
        with self._lock:
            if self._active_key != key or self._active_session_id != session_id:
                return False
            record = self._records.setdefault(key, self._new_record())
            self._accumulate(record, sample)
        return True

    def begin_layer(self, decode_token_idx: int, decode_past_len: int, layer_idx: int):
        token_idx = int(decode_token_idx)
        layer_idx = int(layer_idx)
        if token_idx <= 0:
            raise ValueError(f"decode_token_idx must be positive, got {token_idx}")

        self._ensure_sampler_started()
        with self._lock:
            if self._active_key is not None:
                raise RuntimeError(
                    f"[HSOffload] decode GPU stats already tracking token {self._active_key[0]} layer {self._active_key[1]}."
                )
            self._active_session_id += 1
            self._active_key = (token_idx, layer_idx)
            self._records.setdefault(self._active_key, self._new_record())
            self._token_decode_past_lens[token_idx] = int(decode_past_len)
        self._record_active_layer_sample()

    def end_layer(self, decode_token_idx: int, decode_past_len: int, layer_idx: int):
        expected_key = (int(decode_token_idx), int(layer_idx))
        self._record_active_layer_sample()
        with self._lock:
            if self._active_key != expected_key:
                raise RuntimeError(
                    "[HSOffload] decode GPU stats end_layer mismatch: "
                    f"expected active={self._active_key}, received={expected_key}."
                )
            self._token_decode_past_lens[int(decode_token_idx)] = int(decode_past_len)
            self._active_key = None

    def reset(self):
        with self._lock:
            self._active_key = None
            self._active_session_id += 1
            self._records = {}
            self._token_decode_past_lens = {}

    def close(self):
        self._stop_event.set()
        if self._sampler_thread is not None:
            self._sampler_thread.join(timeout=max(self.sample_interval_s * 4.0, 0.1))
            self._sampler_thread = None
        owner = self._provider_owner
        if owner is not None and hasattr(owner, "close"):
            owner.close()

    def summary(self) -> Dict[str, object]:
        with self._lock:
            records = dict(self._records)
            token_decode_past_lens = dict(self._token_decode_past_lens)

        tokens: Dict[str, object] = {}
        for (token_idx, layer_idx), record in sorted(records.items()):
            sample_count = max(int(record["sample_count"]), 1)
            token_key = str(int(token_idx))
            token_bucket = tokens.setdefault(
                token_key,
                {
                    "decode_token_idx": int(token_idx),
                    "decode_past_len": int(token_decode_past_lens.get(int(token_idx), 0)),
                    "layers": {},
                },
            )
            token_bucket["layers"][str(int(layer_idx))] = {
                "layer_idx": int(layer_idx),
                "sample_count": int(record["sample_count"]),
                "alloc_bytes_avg": float(record["alloc_bytes_sum"] / sample_count),
                "alloc_bytes_max": float(record["alloc_bytes_max"]),
                "reserved_bytes_avg": float(record["reserved_bytes_sum"] / sample_count),
                "reserved_bytes_max": float(record["reserved_bytes_max"]),
                "alloc_pct_avg": float(record["alloc_pct_sum"] / sample_count),
                "alloc_pct_max": float(record["alloc_pct_max"]),
                "reserved_pct_avg": float(record["reserved_pct_sum"] / sample_count),
                "reserved_pct_max": float(record["reserved_pct_max"]),
                "gpu_util_avg": float(record["gpu_util_sum"] / sample_count),
                "gpu_util_max": float(record["gpu_util_max"]),
                "memory_util_avg": float(record["memory_util_sum"] / sample_count),
                "memory_util_max": float(record["memory_util_max"]),
            }

        return {
            "sample_interval_ms": float(self.sample_interval_ms),
            "device_index": self.device_index,
            "tokens": tokens,
        }
