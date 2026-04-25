"""Decode trace capture helpers for HS offload testing.

Usage:
    Attach a recorder to the runtime from pytest or a standalone smoke tool.

Example:
    recorder = DecodeTraceRecorder(max_decode_steps=2)
    runtime.set_decode_observer(recorder)
    ...
    trace = recorder.snapshot()
"""

from __future__ import annotations

import json
import os
from typing import Dict, Optional

import torch


class DecodeTraceRecorder:
    def __init__(self, max_decode_steps: int = 2):
        self.max_decode_steps = int(max_decode_steps)
        self.reset()

    def reset(self):
        self._base_past_len = None
        self._trace = {}

    def _should_record(self, mode: str, decode_past_len: int) -> bool:
        if mode != "decode":
            return False
        if self._base_past_len is None:
            self._base_past_len = int(decode_past_len)
        return (int(decode_past_len) - int(self._base_past_len)) < self.max_decode_steps

    @staticmethod
    def _clone_tensor(tensor: Optional[torch.Tensor]):
        if tensor is None:
            return None
        clone = tensor.detach().cpu().clone()
        if clone.dtype in (torch.float16, torch.float32, torch.float64, torch.bfloat16):
            return clone.float()
        return clone

    def record_tensor(self, decode_past_len: int, layer_idx: int, tensor_name: str, tensor, mode: str):
        if not self._should_record(mode, decode_past_len):
            return
        debug_key = (int(decode_past_len), int(layer_idx))
        debug_entry = self._trace.setdefault(debug_key, {})
        debug_entry[tensor_name] = self._clone_tensor(tensor)

    def record_post_model_tensor(self, decode_past_len: int, tensor_name: str, tensor):
        if self._base_past_len is None:
            return
        if (int(decode_past_len) - int(self._base_past_len)) >= self.max_decode_steps:
            return
        debug_key = (int(decode_past_len), -1)
        debug_entry = self._trace.setdefault(debug_key, {})
        debug_entry[tensor_name] = self._clone_tensor(tensor)

    def snapshot(self):
        return {
            key: {name: value.clone() for name, value in entry.items()}
            for key, entry in self._trace.items()
        }


def find_first_trace_divergence(rebuild_trace: Dict, fused_trace: Dict, atol: float):
    tensor_order = [
        "past_lens",
        "position_ids",
        "position_ids_history",
        "attention_mask",
        "h_gpu_past",
        "query_states_pre_rope",
        "key_states_pre_rope",
        "query_states_after_rope",
        "key_states_after_rope",
        "k_past",
        "v_past",
        "attn_output",
        "attn_output_projected",
        "decoder_layer_output",
        "model_hidden_states",
        "model_logits",
    ]

    def _tensor_diff(lhs, rhs):
        if lhs.dtype in (torch.bool, torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            return 0.0 if torch.equal(lhs, rhs) else float("inf")
        return float(torch.max(torch.abs(lhs.float() - rhs.float())).item())

    def _sort_trace_key(item):
        return (item[0], 10**9 if item[1] == -1 else item[1])

    def _missing_entry(kind: str, debug_key, missing_side: str, tensor_name: Optional[str] = None):
        return {
            "kind": kind,
            "debug_key": debug_key,
            "tensor_name": tensor_name,
            "missing_side": missing_side,
            "max_abs_diff": float("inf"),
            "exceeds_parity_atol": True,
        }

    trace_keys = sorted(set(rebuild_trace.keys()) | set(fused_trace.keys()), key=_sort_trace_key)
    for key in trace_keys:
        rebuild_entry = rebuild_trace.get(key)
        fused_entry = fused_trace.get(key)
        if rebuild_entry is None:
            return _missing_entry("missing_step", key, "rebuild")
        if fused_entry is None:
            return _missing_entry("missing_step", key, "fused")

        entry_tensor_names = list(tensor_order)
        extra_tensor_names = sorted(
            (set(rebuild_entry.keys()) | set(fused_entry.keys())) - set(entry_tensor_names)
        )
        entry_tensor_names.extend(extra_tensor_names)

        for tensor_name in entry_tensor_names:
            lhs = rebuild_entry.get(tensor_name)
            rhs = fused_entry.get(tensor_name)
            if lhs is None and rhs is None:
                continue
            if lhs is None:
                return _missing_entry("missing_tensor", key, "rebuild", tensor_name=tensor_name)
            if rhs is None:
                return _missing_entry("missing_tensor", key, "fused", tensor_name=tensor_name)
            diff = _tensor_diff(rebuild_entry[tensor_name], fused_entry[tensor_name])
            if diff > 0.0:
                return {
                    "kind": "value_mismatch",
                    "debug_key": key,
                    "tensor_name": tensor_name,
                    "max_abs_diff": diff,
                    "exceeds_parity_atol": diff > atol,
                }
    return None


def write_decode_trace_bundle(output_dir: str, rebuild_trace: Dict, fused_trace: Dict, rebuild_stats: Dict, fused_stats: Dict):
    os.makedirs(output_dir, exist_ok=True)
    torch.save(rebuild_trace, os.path.join(output_dir, "rebuild_trace.pt"))
    torch.save(fused_trace, os.path.join(output_dir, "fused_trace.pt"))
    with open(os.path.join(output_dir, "backend_stats.json"), "w") as fp:
        json.dump({"rebuild": rebuild_stats, "fused": fused_stats}, fp, indent=2, sort_keys=True)
