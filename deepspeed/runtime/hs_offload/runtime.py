import math
import torch
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional
from deepspeed.utils import logger
from .hidden_store import CPUHiddenStore
from .staging import GPUStageManager, StagedRestore
from .kv_rebuilder import KVRebuilder
from .profiler import enabled as hs_profile_enabled
from .profiler import nvtx_range


@dataclass
class HSAttentionRecomputeState:
    query_states: Optional[torch.Tensor] = None
    key_states: Optional[torch.Tensor] = None
    value_states: Optional[torch.Tensor] = None
    kv_seq_len: int = 0
    attn_output: Optional[torch.Tensor] = None


@dataclass
class HSDecodeContext:
    h_gpu_past: torch.Tensor
    past_lens: torch.Tensor
    restored_past_len: int
    selected_backend: str


@dataclass
class HSDecodeRequest:
    bsz: int
    q_len: int
    position_ids: torch.Tensor
    attention_mask: Optional[torch.Tensor]
    output_attentions: bool = False


@dataclass
class HSWorkTicket:
    kind: str
    layer_idx: int
    producer: Optional[Callable[[], Any]] = None
    payload: Any = None
    launched: bool = False
    consumed: bool = False

    @classmethod
    def ready(cls, kind: str, layer_idx: int, payload: Any = None):
        return cls(kind=kind, layer_idx=int(layer_idx), payload=payload, launched=True)

    def launch(self):
        if not self.launched and self.producer is not None:
            self.payload = self.producer()
            self.launched = True
        return self.payload

    def consume(self):
        payload = self.launch()
        self.consumed = True
        return payload


@dataclass
class HSRestoreTicket:
    layer_idx: int
    step: int
    staged_restore: StagedRestore
    synchronized: bool = False
    consumed: bool = False


@dataclass
class LayerOverlapTicket:
    step: int
    layer_idx: int
    decode_request: HSDecodeRequest
    restore_ticket: HSRestoreTicket
    cpu_q_ticket: Optional[HSWorkTicket] = None
    current_kv_ticket: Optional[HSWorkTicket] = None
    weight_ticket: Optional[HSWorkTicket] = None
    store_ticket: Optional[HSWorkTicket] = None
    lease_active: bool = False
    context_ready: bool = False
    consumed: bool = False


class HSOffloadRuntime:
    def __init__(self, config):
        self.config = config
        self.store = CPUHiddenStore(config)
        self.staging = GPUStageManager(config)
        self.rebuilder = KVRebuilder(config)
        self._default_triton_decode_enabled = bool(getattr(config, "use_triton_decode", True))
        self.triton_decode_enabled = self._default_triton_decode_enabled
        self.allow_batched_triton_decode = False
        self.triton_chunk_size = int(getattr(config, "triton_chunk_size", 128))
        self.short_context_exact_threshold = int(getattr(config, "short_context_exact_threshold", 16))
        self.decode_hidden_prefetch_overlap = bool(getattr(config, "decode_hidden_prefetch_overlap", True))
        self.async_hidden_offload = bool(getattr(config, "async_store", True))
        self.async_hidden_compression = bool(getattr(config, "async_compression", False))
        self.decode_backend_mode = "auto"
        self._triton_decode_logged = False
        self._triton_decode_disabled_logged = False
        self._short_decode_logged = False
        self._batched_decode_rebuild_logged = False
        self._decode_observer = None
        self._gpu_stats_observer = None
        self._last_completed_decode_past_len = 0
        self.reset_decode_backend_stats()
        
        # mode: "disabled", "prefill", "decode"
        self.mode = "disabled" 
        # decode_past_len / position_ids_history track the stored padded timeline
        # that shared-control-plane HF generate sees. This intentionally follows
        # HF-style EOS/pad continuation; it is not a packed effective-length
        # decode timeline.
        self.decode_past_len = 0
        self.position_ids_history = None # 記錄精準的 RoPE 位置

        self.prefetched_restores: Dict[int, StagedRestore] = {}

        self._rope_cache_key = None
        self._rope_cache = None  # (cos_2d, sin_2d)
        self._prefill_forward_event_pairs = []
        self._decode_forward_event_pairs = []
        self._active_forward_event = None
        self._prefill_forward_count = 0
        self._decode_forward_count = 0
        self._decode_forward_index_in_generation = 0
        self._submitted_decode_layer_work_count = 0
        self._consumed_decode_layer_work_count = 0

    @staticmethod
    def _timing_pair():
        if not hs_profile_enabled():
            return None
        return torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    @staticmethod
    def _event_pairs_time_seconds(event_pairs) -> float:
        total_ms = 0.0
        for start_event, end_event in event_pairs:
            end_event.synchronize()
            total_ms += float(start_event.elapsed_time(end_event))
        return total_ms / 1000.0

    @property
    def current_step(self) -> int:
        return self.decode_past_len

    @current_step.setter
    def current_step(self, value: int):
        self.decode_past_len = int(value)

    def _set_mode(self, mode: str, decode_past_len: int = 0):
        self.mode = mode
        self.decode_past_len = int(decode_past_len) if mode == "decode" else 0

    def _clear_prefetched_restores(self):
        self.prefetched_restores.clear()

    def reset_decode_backend_stats(self):
        self._decode_backend_stats = {
            "fused_decode_calls": 0,
            "triton_kernel_decode_calls": 0,
            "batched_fused_decode_calls": 0,
            "rebuild_decode_calls": 0,
            "short_exact_decode_calls": 0,
        }

    def decode_backend_stats(self):
        return dict(self._decode_backend_stats)

    def set_decode_backend_policy(self, mode: str = "auto", short_context_exact_threshold: Optional[int] = None):
        valid_modes = {"auto", "short_exact", "triton", "rebuild"}
        if mode not in valid_modes:
            raise ValueError(f"[HSOffload] Unknown decode backend policy mode: {mode}.")
        self.decode_backend_mode = mode
        if short_context_exact_threshold is not None:
            self.short_context_exact_threshold = int(short_context_exact_threshold)

    def decode_backend_policy(self):
        return {
            "mode": self.decode_backend_mode,
            "short_context_exact_threshold": int(self.short_context_exact_threshold),
            "triton_decode_enabled": bool(self.triton_decode_enabled),
            "allow_batched_triton_decode": bool(self.allow_batched_triton_decode),
        }

    def set_decode_observer(self, observer):
        self._decode_observer = observer
        if observer is not None and hasattr(observer, "reset"):
            observer.reset()

    def clear_decode_observer(self):
        self._decode_observer = None

    def set_gpu_stats_observer(self, observer):
        self._gpu_stats_observer = observer
        if observer is not None and hasattr(observer, "reset"):
            observer.reset()

    def clear_gpu_stats_observer(self):
        self._gpu_stats_observer = None

    def begin_decode_layer_observation(self, layer_idx: int):
        if self._gpu_stats_observer is None or self.mode != "decode":
            return
        self._gpu_stats_observer.begin_layer(
            decode_token_idx=int(self._decode_forward_index_in_generation),
            decode_past_len=int(self.decode_past_len),
            layer_idx=int(layer_idx),
        )

    def end_decode_layer_observation(self, layer_idx: int):
        if self._gpu_stats_observer is None or self.mode != "decode":
            return
        self._gpu_stats_observer.end_layer(
            decode_token_idx=int(self._decode_forward_index_in_generation),
            decode_past_len=int(self.decode_past_len),
            layer_idx=int(layer_idx),
        )

    def observe_decode_tensor(self, layer_idx: int, tensor_name: str, tensor: Optional[torch.Tensor]):
        if self._decode_observer is None:
            return
        self._decode_observer.record_tensor(
            decode_past_len=int(self.decode_past_len),
            layer_idx=int(layer_idx),
            tensor_name=tensor_name,
            tensor=tensor,
            mode=self.mode,
        )

    def observe_post_model_tensor(self, tensor_name: str, tensor: Optional[torch.Tensor]):
        if self._decode_observer is None:
            return
        self._decode_observer.record_post_model_tensor(
            decode_past_len=int(getattr(self, "_last_completed_decode_past_len", 0)),
            tensor_name=tensor_name,
            tensor=tensor,
        )

    def begin_prefill(self):
        self.reset()
        self._set_mode("prefill")
        logger.info("[HSOffload] Begin Prefill Phase")

    def end_prefill(self):
        self._set_mode("disabled")
        logger.info(f"[HSOffload] End Prefill Phase. Initial seq_len: {self.store.seq_len()}")

    def begin_decode_step(self, step: int):
        self._set_mode("decode", decode_past_len=step)
        self._clear_prefetched_restores()
        if self.decode_hidden_prefetch_overlap:
            self._issue_prefetch(layer_idx=0)

    def end_decode_step(self):
        self._last_completed_decode_past_len = int(self.decode_past_len)
        self._set_mode("disabled")
        self._clear_prefetched_restores()

    def on_model_forward_start(self, position_ids: torch.Tensor, past_key_values_length: int, is_decoding_stage: bool):
        if position_ids is None:
            raise ValueError("[HSOffload] position_ids must be available when HS offload is enabled.")

        if hs_profile_enabled():
            start_event, end_event = self._timing_pair()
            start_event.record(torch.cuda.current_stream())
            self._active_forward_event = (
                "decode" if is_decoding_stage else "prefill",
                start_event,
                end_event,
            )

        position_ids = position_ids.detach().clone()
        if is_decoding_stage:
            self._decode_forward_count += 1
            self._decode_forward_index_in_generation += 1
            self.begin_decode_step(past_key_values_length)
            if self.position_ids_history is None:
                self.position_ids_history = position_ids
            else:
                self.position_ids_history = torch.cat([self.position_ids_history, position_ids], dim=1)
        else:
            self._prefill_forward_count += 1
            self.begin_prefill()
            self.position_ids_history = position_ids

    def on_model_forward_end(self, is_decoding_stage: bool):
        if self._active_forward_event is not None:
            phase, start_event, end_event = self._active_forward_event
            end_event.record(torch.cuda.current_stream())
            if phase == "decode":
                self._decode_forward_event_pairs.append((start_event, end_event))
            else:
                self._prefill_forward_event_pairs.append((start_event, end_event))
            self._active_forward_event = None
        if is_decoding_stage:
            self.end_decode_step()
        else:
            self.end_prefill()

    def capture_prefill_hidden(self, layer_idx: int, h_norm: torch.Tensor):
        if self.mode != "prefill":
            return
        self.store.append_prefill(layer_idx, h_norm)

    def append_current_hidden(self, layer_idx: int, h_cur_norm: torch.Tensor):
        if self.mode != "decode":
            return
        self.store.append_decode_token(layer_idx, h_cur_norm)

    def _issue_prefetch(self, layer_idx: int):
        """
        Async prefetch hidden states of the layer.
        """
        if not self.store.has_layer(layer_idx):
            return None
        if layer_idx in self.prefetched_restores:
            return self.prefetched_restores[layer_idx]

        layer_past_hiddens = self.store.get_past_hiddens(layer_idx)
        if layer_past_hiddens is None:
            return None

        with nvtx_range(f"HS_PREFETCH_SUBMIT_L{int(layer_idx)}"):
            prefetched = self.staging.async_restore_and_decode(layer_past_hiddens, self.store.codec)
        self.prefetched_restores[layer_idx] = prefetched
        return prefetched
    
    def submit_restore_ticket(self, layer_idx: int) -> HSRestoreTicket:
        """Capture the prefetched restore state without synchronizing it yet."""
        if self.mode != "decode":
            raise RuntimeError("[HSOffload] submit_restore_ticket() is only valid during decode.")

        prefetched = self.prefetched_restores.pop(layer_idx, None)
        if prefetched is None:
            prefetched = self._issue_prefetch(layer_idx)
        if prefetched is None:
            raise RuntimeError(f"[HSOffload] Prefetched tensor for Layer {layer_idx} is missing.")
        if prefetched.layer_idx != layer_idx:
            raise RuntimeError(
                f"[HSOffload] Prefetched layer mismatch. Requested {layer_idx}, got {prefetched.layer_idx}."
            )

        return HSRestoreTicket(
            layer_idx=int(layer_idx),
            step=int(self.decode_past_len),
            staged_restore=prefetched,
        )

    def wait_restore_ticket(self, restore_ticket: HSRestoreTicket) -> StagedRestore:
        """Synchronize a restore ticket onto the current compute stream once."""
        if restore_ticket.layer_idx != int(restore_ticket.staged_restore.layer_idx):
            raise RuntimeError(
                "[HSOffload] Restore ticket layer mismatch: "
                f"ticket={restore_ticket.layer_idx}, staged={restore_ticket.staged_restore.layer_idx}."
            )

        if not restore_ticket.synchronized:
            staged_restore = restore_ticket.staged_restore
            with nvtx_range(
                f"HS_RESTORE_SYNC_L{int(restore_ticket.layer_idx)}_S{int(staged_restore.slot_idx)}"
            ):
                self.staging.sync_compute_stream(staged_restore.slot_idx)
            if self.decode_hidden_prefetch_overlap:
                self._issue_prefetch(restore_ticket.layer_idx + 1)
            restore_ticket.synchronized = True

        restore_ticket.consumed = True
        return restore_ticket.staged_restore

    def restore_past_hidden(self, layer_idx: int):
        """
        Decode-stage compatibility wrapper around the new restore ticket API.
        """
        if self.mode != "decode":
            return None
        restore_ticket = self.submit_restore_ticket(layer_idx)
        return self.wait_restore_ticket(restore_ticket)

    def _decode_kv_seq_len(self, bsz: int, q_len: int, attention_mask, past_lens: torch.Tensor) -> int:
        expected_kv_seq_len = int(past_lens.max().item()) + q_len
        if attention_mask is not None:
            if attention_mask.dim() != 4:
                raise ValueError(
                    f"[HSOffload] attention_mask must be rank-4 during decode, got shape {tuple(attention_mask.shape)}."
                )
            expected_shape = (bsz, 1, q_len, expected_kv_seq_len)
            if tuple(attention_mask.size()) != expected_shape:
                raise RuntimeError(
                    "[HSOffload] attention_mask shape does not match HS decode expectations: "
                    f"{tuple(attention_mask.size())} != {expected_shape}."
                )
            if int(attention_mask.size(-1)) != expected_kv_seq_len:
                raise RuntimeError(
                    "[HSOffload] attention_mask source length does not match restored decode length: "
                    f"{attention_mask.size(-1)} != {expected_kv_seq_len}."
                )
            return int(attention_mask.size(-1))
        return expected_kv_seq_len

    def _should_use_fused_decode(self, bsz: int, output_attentions: bool) -> bool:
        if not self.triton_decode_enabled or output_attentions:
            return False
        if bsz == 1:
            return True
        if not self.allow_batched_triton_decode:
            if not self._batched_decode_rebuild_logged:
                logger.info(
                    "[HSOffload] Falling back to KV-rebuild decode for batch>1. "
                    "Batched Triton decode stays opt-in until the parity subset is explicitly requested."
                )
                self._batched_decode_rebuild_logged = True
            return False
        return True

    def _select_decode_backend(self, bsz: int, past_lens: torch.Tensor, output_attentions: bool) -> str:
        if self.decode_backend_mode == "rebuild":
            return "rebuild"
        if self.decode_backend_mode == "short_exact":
            return "short_exact"
        if self.decode_backend_mode == "triton":
            if not self._should_use_fused_decode(bsz, output_attentions):
                return "rebuild"
            return "triton"
        if not self._should_use_fused_decode(bsz, output_attentions):
            return "rebuild"
        if int(past_lens.max().item()) <= int(self.short_context_exact_threshold):
            return "short_exact"
        return "triton"

    def _get_cached_rope(self, attn_module, rope_seq_len: int, device, dtype):
        cos_2d, sin_2d = self.get_step_rope(attn_module.rotary_emb, rope_seq_len, device, dtype)
        return cos_2d.unsqueeze(0).unsqueeze(0), sin_2d.unsqueeze(0).unsqueeze(0), cos_2d, sin_2d

    @staticmethod
    def _repeat_kv_like_llama(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
        batch, num_key_value_heads, slen, head_dim = hidden_states.shape
        if n_rep == 1:
            return hidden_states
        hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)

    @staticmethod
    def _has_zero_projection_params(attn_module) -> bool:
        for proj_name in ("k_proj", "v_proj"):
            proj = getattr(attn_module, proj_name, None)
            param = getattr(proj, "weight", None)
            if hasattr(param, "ds_id"):
                return True
        return False

    def _project_past_kv_for_decode(
        self,
        attn_module,
        h_gpu_past: torch.Tensor,
        past_len: int,
        target_dtype,
        project_past_kv_fn=None,
    ):
        batch_size = h_gpu_past.size(0)
        device = h_gpu_past.device
        target_dtype = target_dtype or h_gpu_past.dtype
        if past_len == 0:
            empty_shape = (batch_size, attn_module.num_key_value_heads, 0, attn_module.head_dim)
            return (
                torch.empty(empty_shape, device=device, dtype=target_dtype),
                torch.empty(empty_shape, device=device, dtype=target_dtype),
            )

        h_gpu_past = h_gpu_past[:, :past_len, :]
        if project_past_kv_fn is None:
            if self._has_zero_projection_params(attn_module):
                raise RuntimeError(
                    "[HSOffload] HS decode attempted to rebuild past K/V without the controlled projection callback "
                    "while K/V projection parameters are ZeRO-partitioned."
                )
            return self.rebuilder.project_and_reshape_past_kv(
                attn_module,
                h_gpu_past,
                target_dtype=target_dtype,
            )

        chunk_size = max(1, int(self.triton_chunk_size))
        k_chunks = []
        v_chunks = []
        for start_idx in range(0, past_len, chunk_size):
            end_idx = min(start_idx + chunk_size, past_len)
            h_chunk = h_gpu_past[:, start_idx:end_idx, :]
            if target_dtype is not None and h_chunk.dtype != target_dtype:
                h_chunk = h_chunk.to(dtype=target_dtype)
            k_chunk, v_chunk = project_past_kv_fn(h_chunk)
            chunk_len = end_idx - start_idx
            expected_shape = (batch_size, chunk_len, attn_module.num_key_value_heads * attn_module.head_dim)
            if tuple(k_chunk.size()) != expected_shape or tuple(v_chunk.size()) != expected_shape:
                raise RuntimeError(
                    "[HSOffload] Projected past K/V chunk shape mismatch: "
                    f"k={tuple(k_chunk.size())}, v={tuple(v_chunk.size())}, expected={expected_shape}."
                )
            k_chunks.append(
                k_chunk.view(batch_size, chunk_len, attn_module.num_key_value_heads, attn_module.head_dim).transpose(1, 2)
            )
            v_chunks.append(
                v_chunk.view(batch_size, chunk_len, attn_module.num_key_value_heads, attn_module.head_dim).transpose(1, 2)
            )

        return torch.cat(k_chunks, dim=2), torch.cat(v_chunks, dim=2)

    def _resolve_decode_query_states(
        self,
        attn_module,
        key_states: torch.Tensor,
        query_states=None,
        query_states_ticket=None,
        wait_query_fn=None,
    ) -> torch.Tensor:
        if query_states is None:
            if query_states_ticket is None or wait_query_fn is None:
                raise RuntimeError(
                    "[HSOffload] Deferred decode query projection is missing its ticket or wait callback."
                )
            query_states = wait_query_fn(query_states_ticket)

        bsz = int(key_states.size(0))
        q_len = int(key_states.size(2))
        layer_idx = int(attn_module.layer_idx)
        expected_hidden = int(attn_module.num_heads * attn_module.head_dim)

        if query_states.dim() == 3:
            expected_shape = (bsz, q_len, expected_hidden)
            if tuple(query_states.size()) != expected_shape:
                raise RuntimeError(
                    "[HSOffload] Deferred query projection shape mismatch before reshape: "
                    f"{tuple(query_states.size())} != {expected_shape}."
                )
            query_states = query_states.view(bsz, q_len, attn_module.num_heads, attn_module.head_dim).transpose(1, 2)
        elif query_states.dim() == 4:
            expected_shape = (bsz, attn_module.num_heads, q_len, attn_module.head_dim)
            if tuple(query_states.size()) != expected_shape:
                raise RuntimeError(
                    "[HSOffload] Deferred query projection shape mismatch after reshape: "
                    f"{tuple(query_states.size())} != {expected_shape}."
                )
        else:
            raise RuntimeError(
                "[HSOffload] Deferred query projection returned an unsupported tensor rank: "
                f"{query_states.dim()}."
            )

        self.observe_decode_tensor(layer_idx, "query_states_pre_rope", query_states)
        return query_states

    def _prepare_decode_attention_short_exact(
        self,
        attn_module,
        query_states,
        query_states_ticket,
        wait_query_fn,
        key_states,
        value_states,
        position_ids,
        attention_mask,
        past_lens,
        h_gpu_past,
        rope_apply_fn,
        project_past_kv_fn=None,
        compute_dtype=None,
    ):
        past_len = int(past_lens.max().item())
        kv_seq_len = self._decode_kv_seq_len(key_states.size(0), key_states.shape[2], attention_mask, past_lens)
        rope_seq_len = int(self.position_ids_history.max().item()) + 1
        cos, sin, _, _ = self._get_cached_rope(attn_module, rope_seq_len, value_states.device, value_states.dtype)

        layer_idx = int(attn_module.layer_idx)
        with nvtx_range(f"HS_KV_ONLY_PROJ_L{layer_idx}"):
            k_past, v_past = self._project_past_kv_for_decode(
                attn_module,
                h_gpu_past,
                past_len,
                compute_dtype or value_states.dtype,
                project_past_kv_fn=project_past_kv_fn,
            )
        query_states = self._resolve_decode_query_states(
            attn_module=attn_module,
            key_states=key_states,
            query_states=query_states,
            query_states_ticket=query_states_ticket,
            wait_query_fn=wait_query_fn,
        )
        query_states, key_states = rope_apply_fn(query_states, key_states, cos, sin, position_ids)
        past_position_ids = self.position_ids_history[:, :past_len].to(query_states.device)
        _, k_past = rope_apply_fn(k_past, k_past, cos, sin, past_position_ids)

        full_k = torch.cat([k_past, key_states], dim=2)
        full_v = torch.cat([v_past, value_states], dim=2)
        full_k = self._repeat_kv_like_llama(full_k, attn_module.num_key_value_groups)
        full_v = self._repeat_kv_like_llama(full_v, attn_module.num_key_value_groups)

        attn_weights = torch.matmul(query_states, full_k.transpose(2, 3)) / math.sqrt(attn_module.head_dim)
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        attn_weights = torch.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_output = torch.matmul(attn_weights, full_v)

        self._decode_backend_stats["fused_decode_calls"] += 1
        self._decode_backend_stats["short_exact_decode_calls"] += 1
        if query_states.size(0) > 1:
            self._decode_backend_stats["batched_fused_decode_calls"] += 1

        self.observe_decode_tensor(layer_idx, "query_states_after_rope", query_states)
        self.observe_decode_tensor(layer_idx, "key_states_after_rope", key_states)
        self.observe_decode_tensor(layer_idx, "k_past", k_past)
        self.observe_decode_tensor(layer_idx, "v_past", v_past)
        self.observe_decode_tensor(layer_idx, "attn_output", attn_output)

        return HSAttentionRecomputeState(attn_output=attn_output, kv_seq_len=kv_seq_len)

    def _prepare_decode_attention_fused(
        self,
        attn_module,
        query_states,
        key_states,
        value_states,
        position_ids,
        attention_mask,
        past_lens,
        h_gpu_past,
        rope_apply_fn,
        project_past_kv_fn=None,
        compute_dtype=None,
    ):
        del attn_module, query_states, key_states, value_states, position_ids
        del attention_mask, past_lens, h_gpu_past, rope_apply_fn
        if not self._triton_decode_disabled_logged:
            logger.warning(
                "[HSOffload] Disabling Triton fused decode backend on the HS decode path because the current "
                "implementation requires raw W_k/W_v tensors. Falling back to chunked KV rebuild inside the "
                "controlled K/V projection window."
            )
            self._triton_decode_disabled_logged = True
        self.triton_decode_enabled = False
        return None

    def _prepare_decode_attention_rebuild(
        self,
        attn_module,
        query_states,
        query_states_ticket,
        wait_query_fn,
        key_states,
        value_states,
        position_ids,
        attention_mask,
        past_lens,
        h_gpu_past,
        rope_apply_fn,
        project_past_kv_fn=None,
        compute_dtype=None,
    ):
        self._decode_backend_stats["rebuild_decode_calls"] += 1
        past_len = int(past_lens.max().item())
        kv_seq_len = self._decode_kv_seq_len(key_states.size(0), key_states.shape[2], attention_mask, past_lens)
        rope_seq_len = int(self.position_ids_history.max().item()) + 1

        cos, sin, _, _ = self._get_cached_rope(attn_module, rope_seq_len, value_states.device, value_states.dtype)
        layer_idx = int(attn_module.layer_idx)

        with nvtx_range(f"HS_KV_ONLY_PROJ_L{layer_idx}"):
            k_past, v_past = self._project_past_kv_for_decode(
                attn_module,
                h_gpu_past,
                past_len,
                compute_dtype or value_states.dtype,
                project_past_kv_fn=project_past_kv_fn,
            )
        query_states = self._resolve_decode_query_states(
            attn_module=attn_module,
            key_states=key_states,
            query_states=query_states,
            query_states_ticket=query_states_ticket,
            wait_query_fn=wait_query_fn,
        )
        query_states, key_states = rope_apply_fn(query_states, key_states, cos, sin, position_ids)
        self.observe_decode_tensor(layer_idx, "query_states_after_rope", query_states)
        self.observe_decode_tensor(layer_idx, "key_states_after_rope", key_states)
        if self.position_ids_history.size(1) < past_len:
            raise RuntimeError(
                f"[HSOffload] position_ids_history is shorter than restored past_len: {self.position_ids_history.size(1)} < {past_len}."
            )
        past_position_ids = self.position_ids_history[:, :past_len].to(query_states.device)
        _, k_past = rope_apply_fn(k_past, k_past, cos, sin, past_position_ids)
        self.observe_decode_tensor(layer_idx, "k_past", k_past)
        self.observe_decode_tensor(layer_idx, "v_past", v_past)

        return HSAttentionRecomputeState(
            query_states=query_states,
            key_states=torch.cat([k_past, key_states], dim=2),
            value_states=torch.cat([v_past, value_states], dim=2),
            kv_seq_len=kv_seq_len,
        )

    def submit_decode_layer_work(
        self,
        attn_module,
        bsz: int,
        q_len: int,
        position_ids,
        attention_mask,
        output_attentions=False,
    ) -> LayerOverlapTicket:
        if q_len != 1:
            raise NotImplementedError("[HSOffload] Shared-control-plane decode currently supports q_len=1 only.")
        if position_ids is None:
            raise ValueError("[HSOffload] position_ids must be provided during decode.")
        if position_ids.dim() != 2 or tuple(position_ids.size()) != (bsz, q_len):
            raise ValueError(
                "[HSOffload] position_ids shape mismatch during decode: "
                f"expected {(bsz, q_len)}, got {tuple(position_ids.size())}."
            )
        if getattr(attn_module, "layer_idx", None) is None:
            raise ValueError("[HSOffload] attention module is missing layer_idx.")

        layer_idx = int(attn_module.layer_idx)
        restore_ticket = self.submit_restore_ticket(layer_idx)
        self._submitted_decode_layer_work_count += 1
        return LayerOverlapTicket(
            step=int(self.decode_past_len),
            layer_idx=layer_idx,
            decode_request=HSDecodeRequest(
                bsz=int(bsz),
                q_len=int(q_len),
                position_ids=position_ids,
                attention_mask=attention_mask,
                output_attentions=bool(output_attentions),
            ),
            restore_ticket=restore_ticket,
            weight_ticket=HSWorkTicket.ready("weight_prefetch", layer_idx),
            store_ticket=HSWorkTicket.ready("hidden_store", layer_idx),
        )

    def _build_decode_context_from_restore(
        self,
        attn_module,
        decode_request: HSDecodeRequest,
        restored: StagedRestore,
    ) -> HSDecodeContext:
        bsz = int(decode_request.bsz)
        q_len = int(decode_request.q_len)
        position_ids = decode_request.position_ids
        attention_mask = decode_request.attention_mask
        output_attentions = bool(decode_request.output_attentions)

        if restored is None:
            raise RuntimeError(f"[HSOffload] Restore result for layer {attn_module.layer_idx} is missing.")
        h_gpu_past = restored.restored_hidden
        past_lens = restored.past_lens
        if past_lens.numel() != bsz:
            raise ValueError(
                f"[HSOffload] Restored past lengths batch mismatch. Expected {bsz}, got {past_lens.numel()}."
            )
        if h_gpu_past.dim() != 3 or h_gpu_past.size(0) != bsz:
            raise RuntimeError(
                "[HSOffload] Restored hidden payload shape mismatch during decode: "
                f"expected batch {bsz}, got {tuple(h_gpu_past.size())}."
            )
        if self.position_ids_history is None:
            raise RuntimeError("[HSOffload] position_ids_history is missing during decode.")
        if self.position_ids_history.size(0) != bsz:
            raise RuntimeError(
                f"[HSOffload] position_ids_history batch mismatch. Expected {bsz}, got {self.position_ids_history.size(0)}."
            )
        if not torch.equal(
            self.position_ids_history[:, -q_len:].to(device=position_ids.device, dtype=position_ids.dtype),
            position_ids,
        ):
            raise RuntimeError("[HSOffload] Current decode position_ids do not match position_ids_history.")

        expected_past_len = int(self.decode_past_len)
        restored_past_len = int(past_lens.max().item())
        if restored_past_len != expected_past_len:
            raise RuntimeError(
                "[HSOffload] Restored past length does not match decode sentinel length: "
                f"{restored_past_len} != {expected_past_len}."
            )
        if not torch.all(past_lens == expected_past_len):
            raise RuntimeError(
                "[HSOffload] Shared-control-plane HS decode currently requires synchronized stored padded decode lengths. "
                "HF-style EOS/pad continuation is supported, but packed effective-length timelines are not. "
                f"Got per-batch past_lens={past_lens.tolist()}, expected all {expected_past_len}."
            )
        if h_gpu_past.size(1) < restored_past_len:
            raise RuntimeError(
                "[HSOffload] Restored hidden staging buffer is shorter than the reported past length: "
                f"{h_gpu_past.size(1)} < {restored_past_len}."
            )
        expected_history_len = expected_past_len + q_len
        if self.position_ids_history.size(1) != expected_history_len:
            raise RuntimeError(
                "[HSOffload] position_ids_history length is inconsistent with decode lengths: "
                f"{self.position_ids_history.size(1)} != {expected_history_len}."
            )
        store_seq_lens = self.store.seq_lens()
        if store_seq_lens is not None:
            store_seq_lens = store_seq_lens.to(device=past_lens.device, dtype=past_lens.dtype)
            if store_seq_lens.numel() != bsz:
                raise RuntimeError(
                    "[HSOffload] Hidden-store batch size does not match restored past lengths during decode: "
                    f"{store_seq_lens.numel()} != {bsz}."
                )
            seq_len_delta = store_seq_lens - past_lens
            if torch.any(seq_len_delta < 0) or torch.any(seq_len_delta > 1):
                raise RuntimeError(
                    "[HSOffload] Hidden-store stored padded sequence lengths drifted beyond the allowed decode-step window: "
                    "the current HS path allows only the shared HF padded timeline, not a packed effective-length timeline. "
                    f"store seq_lens={store_seq_lens.tolist()}, restored past_lens={past_lens.tolist()}."
                )
        self._decode_kv_seq_len(bsz, q_len, attention_mask, past_lens)
        layer_idx = int(attn_module.layer_idx)
        self.observe_decode_tensor(layer_idx, "past_lens", past_lens)
        self.observe_decode_tensor(layer_idx, "position_ids", position_ids)
        self.observe_decode_tensor(
            layer_idx,
            "position_ids_history",
            self.position_ids_history[:, :restored_past_len],
        )
        self.observe_decode_tensor(layer_idx, "attention_mask", attention_mask)
        self.observe_decode_tensor(layer_idx, "h_gpu_past", h_gpu_past[:, :restored_past_len, :])
        selected_backend = self._select_decode_backend(bsz, past_lens, output_attentions)
        return HSDecodeContext(
            h_gpu_past=h_gpu_past,
            past_lens=past_lens,
            restored_past_len=restored_past_len,
            selected_backend=selected_backend,
        )

    def consume_decode_layer_work(self, layer_work: LayerOverlapTicket, attn_module) -> HSDecodeContext:
        if layer_work.layer_idx != int(attn_module.layer_idx):
            raise RuntimeError(
                "[HSOffload] Layer overlap ticket mismatch: "
                f"ticket={layer_work.layer_idx}, module={attn_module.layer_idx}."
            )
        restored = self.wait_restore_ticket(layer_work.restore_ticket)
        context = self._build_decode_context_from_restore(
            attn_module=attn_module,
            decode_request=layer_work.decode_request,
            restored=restored,
        )
        layer_work.context_ready = True
        self._consumed_decode_layer_work_count += 1
        return context

    def prepare_decode_context(
        self,
        attn_module,
        bsz: int,
        q_len: int,
        position_ids,
        attention_mask,
        output_attentions=False,
    ):
        layer_work = self.submit_decode_layer_work(
            attn_module=attn_module,
            bsz=bsz,
            q_len=q_len,
            position_ids=position_ids,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
        )
        return self.consume_decode_layer_work(layer_work, attn_module)

    def finish_decode_attention(
        self,
        context: HSDecodeContext,
        attn_module,
        query_states,
        query_states_ticket,
        wait_query_fn,
        key_states,
        value_states,
        position_ids,
        attention_mask,
        rope_apply_fn,
        output_attentions=False,
        project_past_kv_fn=None,
        compute_dtype=None,
    ):
        layer_idx = int(attn_module.layer_idx)
        self.observe_decode_tensor(layer_idx, "key_states_pre_rope", key_states)
        self.observe_decode_tensor(layer_idx, "value_states", value_states)
        selected_backend = context.selected_backend
        if selected_backend == "short_exact":
            if not self._short_decode_logged:
                logger.info(
                    "[HSOffload] Using short-context exact decode backend on the shared HS decode path "
                    f"(past_len <= {self.short_context_exact_threshold})."
                )
                self._short_decode_logged = True
            return self._prepare_decode_attention_short_exact(
                attn_module=attn_module,
                query_states=query_states,
                query_states_ticket=query_states_ticket,
                wait_query_fn=wait_query_fn,
                key_states=key_states,
                value_states=value_states,
                position_ids=position_ids,
                attention_mask=attention_mask,
                past_lens=context.past_lens,
                h_gpu_past=context.h_gpu_past,
                rope_apply_fn=rope_apply_fn,
                project_past_kv_fn=project_past_kv_fn,
                compute_dtype=compute_dtype,
            )
        if selected_backend == "triton":
            fused_state = self._prepare_decode_attention_fused(
                attn_module=attn_module,
                query_states=query_states,
                key_states=key_states,
                value_states=value_states,
                position_ids=position_ids,
                attention_mask=attention_mask,
                past_lens=context.past_lens,
                h_gpu_past=context.h_gpu_past,
                rope_apply_fn=rope_apply_fn,
            )
            if fused_state is not None:
                return fused_state

        return self._prepare_decode_attention_rebuild(
            attn_module=attn_module,
            query_states=query_states,
            query_states_ticket=query_states_ticket,
            wait_query_fn=wait_query_fn,
            key_states=key_states,
            value_states=value_states,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_lens=context.past_lens,
            h_gpu_past=context.h_gpu_past,
            rope_apply_fn=rope_apply_fn,
            project_past_kv_fn=project_past_kv_fn,
            compute_dtype=compute_dtype,
        )

    def prepare_decode_attention(
        self,
        attn_module,
        query_states,
        key_states,
        value_states,
        position_ids,
        attention_mask,
        rope_apply_fn,
        output_attentions=False,
    ):
        bsz, _, q_len, _ = query_states.shape
        context = self.prepare_decode_context(
            attn_module=attn_module,
            bsz=bsz,
            q_len=q_len,
            position_ids=position_ids,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
        )
        return self.finish_decode_attention(
            context=context,
            attn_module=attn_module,
            query_states=query_states,
            query_states_ticket=None,
            wait_query_fn=None,
            key_states=key_states,
            value_states=value_states,
            position_ids=position_ids,
            attention_mask=attention_mask,
            rope_apply_fn=rope_apply_fn,
            output_attentions=output_attentions,
            compute_dtype=value_states.dtype,
        )

    def is_prefill(self):
        return self.mode == "prefill"

    def is_decode(self):
        return self.mode == "decode"

    def reset_profiler(self):
        self.store.reset_profiler()
        self.staging.reset_profiler()
        self._prefill_forward_event_pairs.clear()
        self._decode_forward_event_pairs.clear()
        self._active_forward_event = None
        self._prefill_forward_count = 0
        self._decode_forward_count = 0
        self._decode_forward_index_in_generation = 0
        self._submitted_decode_layer_work_count = 0
        self._consumed_decode_layer_work_count = 0

    def profiler_summary(self):
        prefill_forward_time_s = self._event_pairs_time_seconds(self._prefill_forward_event_pairs)
        decode_forward_time_s = self._event_pairs_time_seconds(self._decode_forward_event_pairs)
        summary = {}
        summary.update(self.store.compression_profile())
        summary.update(self.staging.decompression_profile())
        summary.update(
            {
                "prefill_forward_gpu_time_s": prefill_forward_time_s,
                "prefill_forward_count": float(self._prefill_forward_count),
                "prefill_forward_avg_gpu_time_s": prefill_forward_time_s / max(self._prefill_forward_count, 1),
                "decode_forward_gpu_time_s": decode_forward_time_s,
                "decode_forward_count": float(self._decode_forward_count),
                "decode_forward_avg_gpu_time_s": decode_forward_time_s / max(self._decode_forward_count, 1),
                "decode_layer_work_submit_count": float(self._submitted_decode_layer_work_count),
                "decode_layer_work_consume_count": float(self._consumed_decode_layer_work_count),
                "num_layers": float(self.store.num_layers),
                "cpu_encoded_bytes": float(self.store.cpu_encoded_bytes()),
                "gpu_active_tail_live_bytes": float(self.store.gpu_active_tail_live_bytes()),
                "gpu_active_tail_alloc_bytes": float(self.store.gpu_active_tail_alloc_bytes()),
                "stored_seq_len": float(self.store.seq_len()),
                "decode_hidden_prefetch_overlap_enabled": float(self.decode_hidden_prefetch_overlap),
                "async_hidden_offload_enabled": float(self.async_hidden_offload),
                "async_hidden_compression_enabled": float(self.async_hidden_compression),
            }
        )
        for key, value in self.decode_backend_stats().items():
            summary[f"decode_backend_{key}"] = float(value)
        return summary

    def compression_summary(self):
        return self.store.compression_summary()

    def layer_alias_summary(self):
        return self.store.layer_alias_summary()

    def reorder_state(self, beam_idx: torch.LongTensor):
        self.store.reorder_state(beam_idx)

        if self.position_ids_history is not None:
            beam_idx_device = beam_idx.to(self.position_ids_history.device, dtype=torch.long)
            self.position_ids_history = self.position_ids_history.index_select(0, beam_idx_device).clone()

        # Any prefetched restores are tied to the pre-reorder batch layout, so drop them.
        self._clear_prefetched_restores()
        self.staging.reset()

        if self.mode == "decode":
            self.decode_past_len = self.store.seq_len()
    
    def get_step_rope(self, rotary_emb, kv_seq_len, device, dtype):
        """
        Layer-level RoPE Cache
        """
        key = (
            type(rotary_emb).__name__,
            int(getattr(rotary_emb, "dim", 0)),
            float(getattr(rotary_emb, "base", 0.0)),
            float(getattr(rotary_emb, "scaling_factor", 1.0)),
            int(getattr(rotary_emb, "max_position_embeddings", 0)),
            int(kv_seq_len),
            str(device),
            str(dtype),
        )
        if self._rope_cache_key != key:
            self._rope_cache = self._hs_build_rope_cache_from_rotary_embedding(
                rotary_emb=rotary_emb,
                kv_seq_len=int(kv_seq_len),
                device=device,
                dtype=dtype,
            )
            self._rope_cache_key = key
            
        return self._rope_cache

    @staticmethod
    def _hs_build_rope_cache_from_rotary_embedding(rotary_emb, kv_seq_len: int, device, dtype):
        if kv_seq_len <= 0:
            raise ValueError(f"[HSOffload] kv_seq_len must be positive, got {kv_seq_len}.")

        cos_cached = getattr(rotary_emb, "cos_cached", None)
        sin_cached = getattr(rotary_emb, "sin_cached", None)
        max_seq_len_cached = int(getattr(rotary_emb, "max_seq_len_cached", 0) or 0)
        if cos_cached is not None and sin_cached is not None and kv_seq_len <= max_seq_len_cached:
            return (
                cos_cached[0, 0, :kv_seq_len, ...].to(device=device, dtype=dtype).contiguous(),
                sin_cached[0, 0, :kv_seq_len, ...].to(device=device, dtype=dtype).contiguous(),
            )

        dim = int(getattr(rotary_emb, "dim", 0) or 0)
        base = float(getattr(rotary_emb, "base", 10000.0))
        max_position_embeddings = int(getattr(rotary_emb, "max_position_embeddings", kv_seq_len) or kv_seq_len)
        scaling_factor = float(getattr(rotary_emb, "scaling_factor", 1.0))
        rotary_type = type(rotary_emb).__name__

        if dim > 0:
            if rotary_type == "LlamaDynamicNTKScalingRotaryEmbedding" and kv_seq_len > max_position_embeddings:
                base = base * (
                    (scaling_factor * kv_seq_len / max_position_embeddings) - (scaling_factor - 1.0)
                ) ** (dim / (dim - 2))

            inv_freq = 1.0 / (
                base ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / float(dim))
            )
            positions = torch.arange(kv_seq_len, device=device, dtype=inv_freq.dtype)
            if rotary_type == "LlamaLinearScalingRotaryEmbedding":
                positions = positions / scaling_factor
            freqs = torch.einsum("i,j->ij", positions, inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1)
            return emb.cos().to(dtype=dtype).contiguous(), emb.sin().to(dtype=dtype).contiguous()

        # Fallback for non-Llama rotary stubs used by tests or custom integrations.
        v_dummy = torch.empty(1, kv_seq_len, 1, getattr(rotary_emb, "dim", 1), device=device, dtype=dtype)
        cos, sin = rotary_emb(v_dummy, seq_len=kv_seq_len)
        return cos[0, 0, :, :].contiguous(), sin[0, 0, :, :].contiguous()

    def reset(self):
        self.store.reset()
        self.staging.reset()
        self._set_mode("disabled")
        self.position_ids_history = None
        self._clear_prefetched_restores()
        self._rope_cache_key = None
        self._rope_cache = None
        self.triton_decode_enabled = self._default_triton_decode_enabled
        self._triton_decode_logged = False
        self._triton_decode_disabled_logged = False
        self._short_decode_logged = False
        self._batched_decode_rebuild_logged = False
        self._last_completed_decode_past_len = 0
        self._decode_forward_index_in_generation = 0
        self._submitted_decode_layer_work_count = 0
        self._consumed_decode_layer_work_count = 0
        self.reset_decode_backend_stats()
        if self._decode_observer is not None and hasattr(self._decode_observer, "reset"):
            self._decode_observer.reset()
        if self._gpu_stats_observer is not None and hasattr(self._gpu_stats_observer, "reset"):
            self._gpu_stats_observer.reset()
