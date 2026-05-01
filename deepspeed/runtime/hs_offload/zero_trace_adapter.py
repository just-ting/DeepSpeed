from __future__ import annotations

import time
from typing import Any, Optional, Set

from deepspeed.runtime.zero.partitioned_param_coordinator import HSCompleteTrace
from deepspeed.utils import logger


def _require_hs_zero_inference_offload(ds_engine):
    optimizer = getattr(ds_engine, "optimizer", None)
    if optimizer is None:
        raise RuntimeError("[HSZeroTraceAdapter] Expected DeepSpeedZeRoOffload on ds_engine.optimizer during HS inference.")
    if not hasattr(optimizer, "get_param_coordinator"):
        raise RuntimeError(
            "[HSZeroTraceAdapter] HS inference requires ds_engine.optimizer.get_param_coordinator(). "
            "Training-style ZeRO optimizer wrappers are not supported."
        )
    if not hasattr(optimizer, "hs_set_forward_start_hook"):
        raise RuntimeError(
            "[HSZeroTraceAdapter] HS inference requires DeepSpeedZeRoOffload.hs_set_forward_start_hook(). "
            "Generic root-model hooks are not supported."
        )

    coordinator = optimizer.get_param_coordinator()
    if coordinator is None:
        raise RuntimeError("[HSZeroTraceAdapter] DeepSpeedZeRoOffload returned a null param coordinator.")
    return optimizer, coordinator


class HSZeroTraceAdapter:
    _HS_CAPTURED_DECODE_FORWARD_LIMIT = 2
    _HS_CAPTURED_EVENT_LIMIT_PER_FORWARD = 16

    def __init__(self, ds_engine, debug: bool = False):
        self.ds_engine = ds_engine
        self.root_model = ds_engine.module
        self.debug = bool(debug)

        self.zero_trace_owner, self.param_coordinator = _require_hs_zero_inference_offload(ds_engine)

        self.prefill_complete_trace: Optional[HSCompleteTrace] = None
        self.decode_complete_trace: Optional[HSCompleteTrace] = None
        self.last_phase: Optional[str] = None
        self.adaptation_count = 0
        self.fallback_invalidation_count = 0
        self.prefill_forward_count = 0
        self.decode_forward_count = 0
        self.attach_mode = "unattached"
        self._active_forward_phase: Optional[str] = None
        self._active_forward_started_at_s: Optional[float] = None
        self._active_decode_forward_index = 0
        self._module_names = {
            id(module): (name if name else type(module).__name__)
            for name, module in self.root_model.named_modules()
        }
        self._param_names = {
            id(param): name
            for name, param in self.root_model.named_parameters()
        }
        self._first_decode_adaptation = self._hs_empty_adaptation_event()
        self._first_decode_fetch = self._hs_empty_weight_event()
        self._first_decode_prefetch = self._hs_empty_weight_event()
        self._first_decode_trace_mismatch = self._hs_empty_trace_mismatch_event()
        self._decode_prefetch_events_by_forward = {
            forward_idx: [] for forward_idx in range(1, self._HS_CAPTURED_DECODE_FORWARD_LIMIT + 1)
        }
        self._decode_fetch_events_by_forward = {
            forward_idx: [] for forward_idx in range(1, self._HS_CAPTURED_DECODE_FORWARD_LIMIT + 1)
        }
        self._decode_first_relevant_prefetch_by_forward = {
            forward_idx: self._hs_empty_weight_event()
            for forward_idx in range(1, self._HS_CAPTURED_DECODE_FORWARD_LIMIT + 1)
        }
        self._decode_first_relevant_fetch_by_forward = {
            forward_idx: self._hs_empty_weight_event()
            for forward_idx in range(1, self._HS_CAPTURED_DECODE_FORWARD_LIMIT + 1)
        }

    @staticmethod
    def _hs_empty_adaptation_event() -> dict[str, Any]:
        return {
            "seen": False,
            "previous_phase": None,
            "target_phase": None,
            "decode_forward_index": 0,
            "duration_ms": None,
            "complete_trace": False,
            "fallback_invalidated": False,
            "error": None,
        }

    @staticmethod
    def _hs_empty_weight_event() -> dict[str, Any]:
        return {
            "seen": False,
            "event_name": None,
            "decode_forward_index": 0,
            "offset_ms": None,
            "step_id": None,
            "trace_mode": None,
            "complete_trace": False,
            "forward": None,
            "current_submodule_name": None,
            "current_submodule_ds_id": None,
            "param_ids": [],
            "param_names": [],
            "contains_q_proj": False,
            "contains_k_proj": False,
            "contains_v_proj": False,
            "contains_o_proj": False,
            "contains_mlp": False,
        }

    @staticmethod
    def _hs_empty_trace_mismatch_event() -> dict[str, Any]:
        return {
            "seen": False,
            "decode_forward_index": 0,
            "offset_ms": None,
            "step_id": None,
            "trace_mode": None,
            "complete_trace": False,
            "expected_submodule_name": None,
            "expected_submodule_ds_id": None,
            "actual_submodule_name": None,
            "actual_submodule_ds_id": None,
        }

    def _hs_log_debug(self, message: str) -> None:
        if self.debug:
            logger.info(message)

    @staticmethod
    def _hs_infer_phase(args, kwargs) -> str:
        past_key_values = None
        if kwargs is not None:
            past_key_values = kwargs.get("past_key_values")
        if past_key_values is None and len(args) >= 4:
            past_key_values = args[3]
        return "decode" if past_key_values is not None else "prefill"

    def _hs_module_name(self, module) -> str:
        return self._module_names.get(id(module), type(module).__name__)

    def _hs_param_name(self, param) -> str:
        return self._param_names.get(id(param), f"param_ds{getattr(param, 'ds_id', 'na')}")

    def _hs_current_forward_offset_ms(self) -> Optional[float]:
        if self._active_forward_started_at_s is None:
            return None
        return float((time.perf_counter() - self._active_forward_started_at_s) * 1000.0)

    @staticmethod
    def _hs_param_name_contains(param_names, needle: str) -> bool:
        return any(needle in name for name in param_names)

    def _hs_capture_prefill_complete_trace(self) -> HSCompleteTrace:
        if self.prefill_complete_trace is None:
            if not self.param_coordinator.is_complete_trace():
                raise RuntimeError("[HSZeroTraceAdapter] Prefill trace is not COMPLETE and cannot be captured.")
            self.prefill_complete_trace = self.param_coordinator.hs_export_complete_trace()
            self._hs_log_debug(
                f"[HSZeroTraceAdapter] captured prefill COMPLETE trace with "
                f"{len(self.prefill_complete_trace.submodule_order)} modules"
            )
        return self.prefill_complete_trace

    def _hs_collect_decode_omitted_modules(self) -> Set[object]:
        omitted_modules = set()
        inner_model = getattr(self.root_model, "model", None)
        if inner_model is None:
            return omitted_modules

        for layer in getattr(inner_model, "layers", []):
            attn = getattr(layer, "self_attn", None)
            if attn is None:
                continue
            if getattr(attn, "_hs_cpu_q_projection", False) and getattr(attn, "q_proj_cpu", None) is not None:
                q_proj = getattr(attn, "q_proj", None)
                if q_proj is not None:
                    omitted_modules.add(q_proj)
            if getattr(attn, "hs_offload", False) and getattr(attn, "hs_runtime", None) is not None:
                rotary_emb = getattr(attn, "rotary_emb", None)
                if rotary_emb is not None:
                    omitted_modules.add(rotary_emb)
        return omitted_modules

    def _hs_build_decode_complete_trace(self) -> HSCompleteTrace:
        if self.decode_complete_trace is not None:
            return self.decode_complete_trace

        prefill_trace = self._hs_capture_prefill_complete_trace()
        omitted_modules = self._hs_collect_decode_omitted_modules()
        if not omitted_modules:
            self.decode_complete_trace = prefill_trace
            return self.decode_complete_trace

        decode_submodule_order = tuple(
            sub_module for sub_module in prefill_trace.submodule_order if sub_module not in omitted_modules
        )
        self.decode_complete_trace = self.param_coordinator.hs_build_complete_trace_from_module_order(
            decode_submodule_order
        )
        self._hs_log_debug(
            f"[HSZeroTraceAdapter] built decode COMPLETE trace with "
            f"{len(self.decode_complete_trace.submodule_order)} modules "
            f"(omitted={len(prefill_trace.submodule_order) - len(decode_submodule_order)})"
        )
        return self.decode_complete_trace

    def _hs_install_phase_trace(self, phase: str) -> bool:
        if phase == "prefill":
            trace = self._hs_capture_prefill_complete_trace()
        elif phase == "decode":
            trace = self._hs_build_decode_complete_trace()
        else:
            raise ValueError(f"[HSZeroTraceAdapter] Unsupported trace phase: {phase!r}.")

        self.param_coordinator.hs_install_complete_trace(trace)
        self.adaptation_count += 1
        self._hs_log_debug(
            f"[HSZeroTraceAdapter] installed {phase} COMPLETE trace with {len(trace.submodule_order)} modules"
        )
        return True

    def _hs_adapt_trace_for_phase(self, phase: str) -> bool:
        return self._hs_install_phase_trace(phase)

    def _hs_record_first_decode_adaptation(
        self,
        previous_phase: str,
        target_phase: str,
        started_at_s: float,
        error: Optional[str] = None,
    ) -> None:
        if self.decode_forward_count != 1 or self._first_decode_adaptation["seen"]:
            return

        self._first_decode_adaptation = {
            "seen": True,
            "previous_phase": previous_phase,
            "target_phase": target_phase,
            "decode_forward_index": int(self.decode_forward_count),
            "duration_ms": float((time.perf_counter() - started_at_s) * 1000.0),
            "complete_trace": bool(self.param_coordinator.is_complete_trace()),
            "fallback_invalidated": bool(error is not None),
            "error": error,
        }

    def _hs_fallback_invalidate(self, reason: str) -> bool:
        invalidated = self.param_coordinator.hs_invalidate_trace()
        if invalidated:
            self.fallback_invalidation_count += 1
        self._hs_log_debug(f"[HSZeroTraceAdapter] fallback invalidation triggered: {reason}")
        return invalidated

    def _hs_on_zero_param_event(self, event_name, current_submodule, params, forward, step_id, trace_mode):
        if self._active_forward_phase != "decode":
            return
        if self._active_decode_forward_index <= 0:
            return
        if self._active_decode_forward_index > self._HS_CAPTURED_DECODE_FORWARD_LIMIT:
            return

        ordered_params = tuple(params)
        param_names = [self._hs_param_name(param) for param in ordered_params]
        event_payload = {
            "seen": True,
            "event_name": str(event_name),
            "decode_forward_index": int(self._active_decode_forward_index),
            "offset_ms": self._hs_current_forward_offset_ms(),
            "step_id": int(step_id),
            "trace_mode": getattr(trace_mode, "name", str(trace_mode)),
            "complete_trace": getattr(trace_mode, "name", None) == "COMPLETE",
            "forward": bool(forward),
            "current_submodule_name": self._hs_module_name(current_submodule),
            "current_submodule_ds_id": int(getattr(current_submodule, "ds_id", -1)),
            "param_ids": [int(getattr(param, "ds_id", -1)) for param in ordered_params],
            "param_names": param_names,
            "contains_q_proj": self._hs_param_name_contains(param_names, ".q_proj."),
            "contains_k_proj": self._hs_param_name_contains(param_names, ".k_proj."),
            "contains_v_proj": self._hs_param_name_contains(param_names, ".v_proj."),
            "contains_o_proj": self._hs_param_name_contains(param_names, ".o_proj."),
            "contains_mlp": (
                self._hs_param_name_contains(param_names, ".mlp.")
                or self._hs_param_name_contains(param_names, ".gate_proj.")
                or self._hs_param_name_contains(param_names, ".up_proj.")
                or self._hs_param_name_contains(param_names, ".down_proj.")
            ),
        }

        if event_name == "fetch_submit" and not self._first_decode_fetch["seen"] and self._active_decode_forward_index == 1:
            self._first_decode_fetch = dict(event_payload)
        elif event_name == "prefetch_submit" and not self._first_decode_prefetch["seen"] and self._active_decode_forward_index == 1:
            self._first_decode_prefetch = dict(event_payload)

        forward_idx = int(self._active_decode_forward_index)
        if 1 <= forward_idx <= self._HS_CAPTURED_DECODE_FORWARD_LIMIT:
            target_events = None
            target_relevant = None
            if event_name == "prefetch_submit":
                target_events = self._decode_prefetch_events_by_forward[forward_idx]
                target_relevant = self._decode_first_relevant_prefetch_by_forward
            elif event_name == "fetch_submit":
                target_events = self._decode_fetch_events_by_forward[forward_idx]
                target_relevant = self._decode_first_relevant_fetch_by_forward

            if target_events is not None and len(target_events) < self._HS_CAPTURED_EVENT_LIMIT_PER_FORWARD:
                target_events.append(dict(event_payload))
            if (
                target_relevant is not None
                and not target_relevant[forward_idx]["seen"]
                and (event_payload["contains_o_proj"] or event_payload["contains_mlp"])
            ):
                target_relevant[forward_idx] = dict(event_payload)

    def _hs_on_zero_trace_mismatch(self, expected_submodule, actual_submodule, step_id, trace_mode):
        if self._active_forward_phase != "decode":
            return
        if self._active_decode_forward_index != 1:
            return
        if self._first_decode_trace_mismatch["seen"]:
            return

        self._first_decode_trace_mismatch = {
            "seen": True,
            "decode_forward_index": int(self._active_decode_forward_index),
            "offset_ms": self._hs_current_forward_offset_ms(),
            "step_id": int(step_id),
            "trace_mode": getattr(trace_mode, "name", str(trace_mode)),
            "complete_trace": getattr(trace_mode, "name", None) == "COMPLETE",
            "expected_submodule_name": self._hs_module_name(expected_submodule),
            "expected_submodule_ds_id": int(getattr(expected_submodule, "ds_id", -1)),
            "actual_submodule_name": self._hs_module_name(actual_submodule),
            "actual_submodule_ds_id": int(getattr(actual_submodule, "ds_id", -1)),
        }

    def profile_summary(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "last_phase": self.last_phase,
            "adaptation_count": int(self.adaptation_count),
            "fallback_invalidation_count": int(self.fallback_invalidation_count),
            "prefill_forward_count": int(self.prefill_forward_count),
            "decode_forward_count": int(self.decode_forward_count),
            "attach_mode": self.attach_mode,
            "prefill_trace_module_count": len(self.prefill_complete_trace.submodule_order)
            if self.prefill_complete_trace is not None
            else 0,
            "decode_trace_module_count": len(self.decode_complete_trace.submodule_order)
            if self.decode_complete_trace is not None
            else 0,
            "first_decode_adaptation": dict(self._first_decode_adaptation),
            "first_decode_fetch": dict(self._first_decode_fetch),
            "first_decode_prefetch": dict(self._first_decode_prefetch),
            "first_decode_trace_mismatch": dict(self._first_decode_trace_mismatch),
            "decode_prefetch_events_by_forward": {
                str(forward_idx): [dict(event) for event in events]
                for forward_idx, events in self._decode_prefetch_events_by_forward.items()
            },
            "decode_fetch_events_by_forward": {
                str(forward_idx): [dict(event) for event in events]
                for forward_idx, events in self._decode_fetch_events_by_forward.items()
            },
            "decode_first_relevant_prefetch_by_forward": {
                str(forward_idx): dict(event)
                for forward_idx, event in self._decode_first_relevant_prefetch_by_forward.items()
            },
            "decode_first_relevant_fetch_by_forward": {
                str(forward_idx): dict(event)
                for forward_idx, event in self._decode_first_relevant_fetch_by_forward.items()
            },
        }

    def _hs_trace_adaptation_hook(self, module, args, kwargs):
        phase = self._hs_infer_phase(args, kwargs)
        now_s = time.perf_counter()
        self._active_forward_phase = phase
        self._active_forward_started_at_s = now_s
        if phase == "decode":
            self.decode_forward_count += 1
            self._active_decode_forward_index = int(self.decode_forward_count)
        else:
            self.prefill_forward_count += 1
            self._active_decode_forward_index = 0

        prev_phase = getattr(module, "_hs_zero_trace_last_phase", None)
        if prev_phase is None:
            module._hs_zero_trace_last_phase = phase
            self.last_phase = phase
            return None

        if prev_phase != phase:
            try:
                self._hs_adapt_trace_for_phase(phase)
                if phase == "decode":
                    self._hs_record_first_decode_adaptation(
                        previous_phase=prev_phase,
                        target_phase=phase,
                        started_at_s=now_s,
                    )
            except Exception as exc:
                if phase == "decode":
                    self._hs_record_first_decode_adaptation(
                        previous_phase=prev_phase,
                        target_phase=phase,
                        started_at_s=now_s,
                        error=str(exc),
                    )
                self._hs_fallback_invalidate(reason=f"{prev_phase}->{phase}: {exc}")

        module._hs_zero_trace_last_phase = phase
        self.last_phase = phase
        return None


def attach_hs_zero_trace_adapter(ds_engine, enabled: bool, debug: bool = False):
    if not enabled:
        return None

    root_model = ds_engine.module
    existing_handle = getattr(root_model, "_hs_zero_trace_adapter_handle", None)
    if existing_handle is not None:
        return getattr(root_model, "_hs_zero_trace_adapter", None)

    zero_trace_owner, _ = _require_hs_zero_inference_offload(ds_engine)

    adapter = HSZeroTraceAdapter(ds_engine, debug=debug)
    if hasattr(adapter.param_coordinator, "hs_set_trace_adapter"):
        adapter.param_coordinator.hs_set_trace_adapter(adapter)
    else:
        setattr(adapter.param_coordinator, "_hs_zero_trace_adapter", adapter)
    handle = zero_trace_owner.hs_set_forward_start_hook(adapter._hs_trace_adaptation_hook)
    if handle is None:
        handle = adapter._hs_trace_adaptation_hook
    adapter.attach_mode = "zero_offload_forward_start_hook"

    root_model._hs_zero_trace_adapter_handle = handle
    root_model._hs_zero_trace_adapter = adapter
    root_model._hs_zero_trace_adapter_attach_mode = adapter.attach_mode
    ds_engine._hs_zero_trace_adapter = adapter
    return adapter
