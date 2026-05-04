import os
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
    h_gpu_past: Optional[torch.Tensor]
    past_lens: torch.Tensor
    restored_past_len: int
    compressed_past: Optional[Any] = None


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
        self.triton_chunk_size = int(getattr(config, "triton_chunk_size", 128))
        self.decode_hidden_prefetch_overlap = bool(getattr(config, "decode_hidden_prefetch_overlap", True))
        self.async_hidden_offload = bool(getattr(config, "async_store", True))
        self.async_hidden_compression = bool(getattr(config, "async_compression", False))
        self._compressed_staging_logged = False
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

        self._m4_wk_int4_cache = {}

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
            "rebuild_decode_calls": 0,
            "m3c_compressed_score_v_rebuild_calls": 0,
            "m4_int4_wk_score_attn_calls": 0,
            "m5b_encoded_value_attn_calls": 0,
            "m5c_ds_int4_wv_proj_calls": 0,
        }

    def decode_backend_stats(self):
        return dict(self._decode_backend_stats)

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

    def _maybe_prepare_decode_attention_m3c_v_rebuild(
        self,
        attn_module,
        compressed_past,
        query_states,
        key_states,
        value_states,
        h_gpu_past,
        attention_mask,
        kv_seq_len,
        past_len,
        cos,
        sin,
        cos_2d,
        sin_2d,
        rope_apply_fn,
        project_past_kv_fn=None,
        compute_dtype=None,
        output_attentions=False,
    ):
        if os.environ.get("HS_M3C_COMPRESSED_SCORE_V_REBUILD", "0") != "1":
            return None

        if output_attentions:
            return None

        if compressed_past is None:
            return None

        if str(getattr(compressed_past, "codec_name", "")) != "grouped_asym_int2_outlier":
            return None

        if query_states.dim() != 4 or key_states.dim() != 4 or value_states.dim() != 4:
            return None

        if int(query_states.size(0)) != 1 or int(query_states.size(2)) != 1:
            return None

        layer_idx = int(attn_module.layer_idx)
        max_layer = int(os.environ.get("HS_M3C_COMPRESSED_SCORE_V_REBUILD_MAX_LAYER", "0"))
        if layer_idx > max_layer:
            return None

        try:
            use_m4_int4_wk_score = os.environ.get("HS_M4_INT4_WK_SCORE_ATTN", "0") == "1"
            descriptor_source = os.environ.get("HS_M4_WK_DESCRIPTOR_SOURCE", "synthetic").strip().lower()

            if use_m4_int4_wk_score and descriptor_source == "deepspeed":
                score_ret = self._m4_run_compressed_score_kernel_ds_int4_wk_asym(
                    attn_module=attn_module,
                    compressed_past=compressed_past,
                    query_states=query_states,
                    cos_2d=cos_2d,
                    sin_2d=sin_2d,
                )
                if score_ret is None:
                    raise RuntimeError(
                        "[M4C] DeepSpeed asymmetric INT4 W_K score path requested but descriptor extraction failed."
                    )
                self._decode_backend_stats["m4_int4_wk_score_attn_calls"] += 1

            else:
                score_ret = self._m3_run_compressed_score_kernel_fp16_wk(
                    attn_module=attn_module,
                    compressed_past=compressed_past,
                    query_states=query_states,
                    cos_2d=cos_2d,
                    sin_2d=sin_2d,
                )

            if score_ret is None:
                return None

            scores_encoded, encoded_len = score_ret
            encoded_len = int(encoded_len)

            if encoded_len > past_len:
                raise RuntimeError(
                    f"[M3C] encoded_len exceeds past_len: {encoded_len} > {past_len}."
                )

            target_dtype = compute_dtype or value_states.dtype

            m5b_attn_enabled = (
                os.environ.get("HS_M5B_ENCODED_VALUE_ATTN", "0") == "1"
                and layer_idx <= int(os.environ.get("HS_M5B_ENCODED_VALUE_MAX_LAYER", "0"))
            )

            if m5b_attn_enabled:
                v_tail, k_tail = self._m5_project_v_tail_and_k_tail(
                    attn_module=attn_module,
                    h_gpu_past=h_gpu_past,
                    past_len=past_len,
                    encoded_len=encoded_len,
                    target_dtype=target_dtype,
                )
                v_past = None
            else:
                v_past, k_tail = self._m3_project_v_past_and_k_tail(
                    attn_module=attn_module,
                    h_gpu_past=h_gpu_past,
                    past_len=past_len,
                    encoded_len=encoded_len,
                    target_dtype=target_dtype,
                )
                v_tail = None

            tail_len = past_len - encoded_len

            if tail_len > 0:
                tail_position_ids = self.position_ids_history[:, encoded_len:past_len].to(
                    query_states.device
                )
                _, k_tail = rope_apply_fn(k_tail, k_tail, cos, sin, tail_position_ids)

                k_tail_rep = self._repeat_kv_like_llama(
                    k_tail,
                    attn_module.num_key_value_groups,
                )

                scores_tail = torch.matmul(
                    query_states,
                    k_tail_rep.transpose(2, 3),
                )[0, :, 0, :].float() / math.sqrt(attn_module.head_dim)

                scores_past = torch.cat(
                    [scores_encoded.float(), scores_tail.float()],
                    dim=-1,
                )
            else:
                scores_past = scores_encoded.float()

            current_k = self._repeat_kv_like_llama(
                key_states,
                attn_module.num_key_value_groups,
            )

            scores_current = torch.matmul(
                query_states,
                current_k.transpose(2, 3),
            )[0, :, 0, :].float() / math.sqrt(attn_module.head_dim)

            scores_full_before_mask = torch.cat(
                [scores_past, scores_current],
                dim=-1,
            ).view(1, attn_module.num_heads, 1, kv_seq_len)

            if attention_mask is not None:
                scores_full = scores_full_before_mask + attention_mask.float()
            else:
                scores_full = scores_full_before_mask

            attn_weights = torch.softmax(
                scores_full,
                dim=-1,
                dtype=torch.float32,
            ).to(query_states.dtype)

            if m5b_attn_enabled:
                attn_output = self._m5b_try_encoded_value_attention_output(
                    attn_module=attn_module,
                    compressed_past=compressed_past,
                    attn_weights=attn_weights,
                    v_tail=v_tail,
                    value_states=value_states,
                    target_dtype=target_dtype,
                )

                if attn_output is None:
                    raise RuntimeError(
                        "[M5B] encoded value attention path was enabled but returned None."
                    )
            else:
                full_v = torch.cat([v_past, value_states], dim=2)
                full_v = self._repeat_kv_like_llama(
                    full_v,
                    attn_module.num_key_value_groups,
                )

                attn_output = torch.matmul(attn_weights, full_v)

            if os.environ.get("HS_M3C_COMPRESSED_SCORE_V_REBUILD_COMPARE", "1") == "1":
                # Correctness oracle only. This intentionally materializes full K/V.
                k_ref, v_ref = self._project_past_kv_for_decode(
                    attn_module=attn_module,
                    h_gpu_past=h_gpu_past,
                    past_len=past_len,
                    target_dtype=target_dtype,
                    project_past_kv_fn=project_past_kv_fn,
                )

                past_position_ids = self.position_ids_history[:, :past_len].to(
                    query_states.device
                )
                _, k_ref = rope_apply_fn(k_ref, k_ref, cos, sin, past_position_ids)

                full_k_ref = torch.cat([k_ref, key_states], dim=2)
                full_k_ref = self._repeat_kv_like_llama(
                    full_k_ref,
                    attn_module.num_key_value_groups,
                )

                scores_ref = torch.matmul(
                    query_states,
                    full_k_ref.transpose(2, 3),
                ).float() / math.sqrt(attn_module.head_dim)

                if attention_mask is not None:
                    scores_ref_masked = scores_ref + attention_mask.float()
                else:
                    scores_ref_masked = scores_ref

                full_v_ref = torch.cat([v_ref, value_states], dim=2)
                full_v_ref = self._repeat_kv_like_llama(
                    full_v_ref,
                    attn_module.num_key_value_groups,
                )

                attn_weights_ref = torch.softmax(
                    scores_ref_masked,
                    dim=-1,
                    dtype=torch.float32,
                ).to(query_states.dtype)

                attn_output_ref = torch.matmul(attn_weights_ref, full_v_ref)

                score_diff = (scores_full.float() - scores_ref_masked.float()).abs()
                output_diff = (attn_output.float() - attn_output_ref.float()).abs()

                score_max_abs = float(score_diff.max().item())
                score_mean_abs = float(score_diff.mean().item())
                output_max_abs = float(output_diff.max().item())
                output_mean_abs = float(output_diff.mean().item())

                if os.environ.get("HS_DECODE_PATH_VERBOSE", "0") == "1":
                    print(
                        "[M3CCompressedScoreVRebuild] "
                        f"layer={layer_idx}, "
                        f"past_len={past_len}, "
                        f"encoded_len={encoded_len}, "
                        f"tail_len={tail_len}, "
                        f"kv_seq_len={kv_seq_len}, "
                        f"attn_output_shape={tuple(attn_output.shape)}",
                        flush=True,
                    )

                if (
                    not math.isfinite(score_max_abs)
                    or not math.isfinite(score_mean_abs)
                    or not math.isfinite(output_max_abs)
                    or not math.isfinite(output_mean_abs)
                ):
                    raise RuntimeError(
                        "[M3CCompressedScoreVRebuild] non-finite compare result"
                    )

                atol = float(os.environ.get("HS_M3C_COMPRESSED_SCORE_V_REBUILD_ATOL", "5e-2"))
                if output_max_abs > atol:
                    print(
                        "[M3CCompressedScoreVRebuild] WARNING: output mismatch exceeds tolerance "
                        f"output_max_abs={output_max_abs:.6e}, atol={atol:.6e}",
                        flush=True,
                    )
                    if os.environ.get("HS_M3C_COMPRESSED_SCORE_V_REBUILD_STRICT", "0") == "1":
                        raise RuntimeError(
                            "[M3CCompressedScoreVRebuild] output mismatch exceeds tolerance"
                        )
            else:
                if os.environ.get("HS_DECODE_PATH_VERBOSE", "0") == "1":
                    print(
                        "[M3CCompressedScoreVRebuild] "
                        f"layer={layer_idx}, past_len={past_len}, encoded_len={encoded_len}, "
                        f"tail_len={tail_len}, kv_seq_len={kv_seq_len}, "
                        f"attn_output_shape={tuple(attn_output.shape)}",
                        flush=True,
                )

            self._decode_backend_stats["m3c_compressed_score_v_rebuild_calls"] += 1

            return HSAttentionRecomputeState(
                attn_output=attn_output,
                kv_seq_len=kv_seq_len,
            )

        except Exception as exc:
            print(
                "[M3CCompressedScoreVRebuild] ERROR: falling back to rebuild path: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
            if os.environ.get("HS_M3C_COMPRESSED_SCORE_V_REBUILD_STRICT", "0") == "1":
                raise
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
        compressed_past=None,
        output_attentions=False,
    ):
        self._decode_backend_stats["rebuild_decode_calls"] += 1

        past_len = int(past_lens.max().item())
        kv_seq_len = self._decode_kv_seq_len(
            key_states.size(0),
            key_states.shape[2],
            attention_mask,
            past_lens,
        )
        rope_seq_len = int(self.position_ids_history.max().item()) + 1

        cos, sin, cos_2d, sin_2d = self._get_cached_rope(
            attn_module,
            rope_seq_len,
            value_states.device,
            value_states.dtype,
        )
        layer_idx = int(attn_module.layer_idx)

        # M3C needs q_rope/current k_rope before full K/V rebuild.
        m3c_enabled = os.environ.get("HS_M3C_COMPRESSED_SCORE_V_REBUILD", "0") == "1"

        if m3c_enabled:
            query_states = self._resolve_decode_query_states(
                attn_module=attn_module,
                key_states=key_states,
                query_states=query_states,
                query_states_ticket=query_states_ticket,
                wait_query_fn=wait_query_fn,
            )
            query_states, key_states = rope_apply_fn(
                query_states,
                key_states,
                cos,
                sin,
                position_ids,
            )

            self.observe_decode_tensor(layer_idx, "query_states_after_rope", query_states)
            self.observe_decode_tensor(layer_idx, "key_states_after_rope", key_states)

            if self.position_ids_history.size(1) < past_len:
                raise RuntimeError(
                    f"[HSOffload] position_ids_history is shorter than restored past_len: "
                    f"{self.position_ids_history.size(1)} < {past_len}."
                )

            m3c_state = self._maybe_prepare_decode_attention_m3c_v_rebuild(
                attn_module=attn_module,
                compressed_past=compressed_past,
                query_states=query_states,
                key_states=key_states,
                value_states=value_states,
                h_gpu_past=h_gpu_past,
                attention_mask=attention_mask,
                kv_seq_len=kv_seq_len,
                past_len=past_len,
                cos=cos,
                sin=sin,
                cos_2d=cos_2d,
                sin_2d=sin_2d,
                rope_apply_fn=rope_apply_fn,
                project_past_kv_fn=project_past_kv_fn,
                compute_dtype=compute_dtype,
                output_attentions=output_attentions,
            )

            if m3c_state is not None:
                self.observe_decode_tensor(layer_idx, "attn_output", m3c_state.attn_output)
                return m3c_state

            # Fallback below needs query/key already RoPE-applied.
            query_already_rope = True
        else:
            query_already_rope = False

        # ------------------------------------------------------------------
        # Original full K/V rebuild fallback path.
        # This block is intentionally placed AFTER the M3C attempt.
        # If M3C succeeds, we returned above and never materialize full K_past.
        # If M3C is disabled or falls back, we rebuild full K/V exactly as before.
        # ------------------------------------------------------------------
        with nvtx_range(f"HS_KV_ONLY_PROJ_L{layer_idx}"):
            k_past, v_past = self._project_past_kv_for_decode(
                attn_module,
                h_gpu_past,
                past_len,
                compute_dtype or value_states.dtype,
                project_past_kv_fn=project_past_kv_fn,
            )

        if not query_already_rope:
            query_states = self._resolve_decode_query_states(
                attn_module=attn_module,
                key_states=key_states,
                query_states=query_states,
                query_states_ticket=query_states_ticket,
                wait_query_fn=wait_query_fn,
            )

            query_states, key_states = rope_apply_fn(
                query_states,
                key_states,
                cos,
                sin,
                position_ids,
            )

            self.observe_decode_tensor(layer_idx, "query_states_after_rope", query_states)
            self.observe_decode_tensor(layer_idx, "key_states_after_rope", key_states)

        if self.position_ids_history.size(1) < past_len:
            raise RuntimeError(
                f"[HSOffload] position_ids_history is shorter than restored past_len: "
                f"{self.position_ids_history.size(1)} < {past_len}."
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
    
    def _maybe_shadow_compressed_score_kernel(
        self,
        attn_module,
        compressed_past,
        query_states,
        k_past,
        cos_2d,
        sin_2d,
    ):
        if os.environ.get("HS_M3_SCORE_SHADOW", "0") != "1":
            return
        if self._m3_score_shadow_done:
            return
        if compressed_past is None:
            return
        if str(getattr(compressed_past, "codec_name", "")) != "grouped_asym_int2_outlier":
            return
        if query_states is None or k_past is None:
            return
        if query_states.dim() != 4 or k_past.dim() != 4:
            return
        if int(query_states.size(0)) != 1 or int(query_states.size(2)) != 1:
            return
        if int(k_past.size(0)) != 1:
            return

        layer_idx = int(attn_module.layer_idx)
        max_layer = int(os.environ.get("HS_M3_SCORE_SHADOW_MAX_LAYER", "0"))
        if layer_idx > max_layer:
            return

        try:
            import _grouped_asym_int2_outlier_cuda as ext

            chunks = compressed_past.chunks_by_batch[0]
            if not chunks:
                return

            encoded_len = max(int(c.token_start) + int(c.token_len) for c in chunks)
            if encoded_len <= 0:
                return

            device = query_states.device

            payload_lens = [int(c.payload.numel()) for c in chunks]
            if len(set(payload_lens)) != 1:
                raise RuntimeError(
                    f"[M3ScoreShadow] Non-uniform payload sizes are not supported yet: {payload_lens}"
                )

            payloads = torch.stack(
                [c.payload.contiguous() for c in chunks],
                dim=0,
            ).contiguous()

            token_starts = torch.tensor(
                [int(c.token_start) for c in chunks],
                device=device,
                dtype=torch.int32,
            )
            token_lens = torch.tensor(
                [int(c.token_len) for c in chunks],
                device=device,
                dtype=torch.int32,
            )

            token_positions = self.position_ids_history[0, :encoded_len].to(
                device=device,
                dtype=torch.long,
            ).contiguous()

            q_rope = query_states[0, :, 0, :].to(torch.float16).contiguous()

            k_proj = getattr(attn_module, "k_proj", None)
            k_weight = getattr(k_proj, "weight", None)
            if k_weight is None:
                return

            # This is shadow-only. It may dequantize W_K once for checking.
            wk = attn_module._hs_materialize_projection_weight(k_weight)
            wk = wk.to(device=device, dtype=torch.float16).contiguous()

            cos_2d = cos_2d.to(device=device, dtype=torch.float16).contiguous()
            sin_2d = sin_2d.to(device=device, dtype=torch.float16).contiguous()

            scores_cuda = ext.score_fp16_wk(
                payloads,
                token_starts,
                token_lens,
                token_positions,
                q_rope,
                wk,
                cos_2d,
                sin_2d,
                int(encoded_len),
                int(compressed_past.hidden_dim),
                int(compressed_past.group_size),
                int(compressed_past.outlier_k),
                int(attn_module.num_heads),
                int(attn_module.num_key_value_heads),
                int(attn_module.head_dim),
                float(1.0 / math.sqrt(attn_module.head_dim)),
            )

            k_ref = k_past[:, :, :encoded_len, :]
            k_ref = self._repeat_kv_like_llama(k_ref, attn_module.num_key_value_groups)

            scores_ref = torch.matmul(
                query_states,
                k_ref.transpose(2, 3),
            )[0, :, 0, :].float() / math.sqrt(attn_module.head_dim)

            diff = (scores_cuda.float() - scores_ref.float()).abs()
            max_abs = float(diff.max().item())
            mean_abs = float(diff.mean().item())

            print(
                "[M3ScoreShadow] "
                f"layer={layer_idx}, "
                f"encoded_len={encoded_len}, "
                f"chunks={len(chunks)}, "
                f"max_abs={max_abs:.6e}, "
                f"mean_abs={mean_abs:.6e}, "
                f"scores_shape={tuple(scores_cuda.shape)}",
                flush=True,
            )

            atol = float(os.environ.get("HS_M3_SCORE_SHADOW_ATOL", "5e-2"))
            if max_abs > atol:
                print(
                    "[M3ScoreShadow] WARNING: score mismatch exceeds tolerance "
                    f"max_abs={max_abs:.6e}, atol={atol:.6e}",
                    flush=True,
                )

            self._m3_score_shadow_done = True

        except Exception as exc:
            if not self._m3_score_shadow_error_logged:
                print(
                    "[M3ScoreShadow] ERROR: compressed score shadow check failed: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
                self._m3_score_shadow_error_logged = True
            if os.environ.get("HS_M3_SCORE_SHADOW_STRICT", "0") == "1":
                raise
    
    def _m3_materialize_projection_weight(
        self,
        attn_module,
        proj_name: str,
        device,
        dtype,
    ) -> torch.Tensor:
        proj = getattr(attn_module, proj_name, None)
        if proj is None:
            raise RuntimeError(f"[M3C] attention module has no {proj_name}.")
        weight = getattr(proj, "weight", None)
        if weight is None:
            raise RuntimeError(f"[M3C] {proj_name}.weight is missing.")

        if hasattr(attn_module, "_hs_materialize_projection_weight"):
            weight = attn_module._hs_materialize_projection_weight(weight)
        else:
            if hasattr(weight, "ds_id"):
                raise RuntimeError(
                    f"[M3C] Cannot directly access ZeRO-partitioned {proj_name}.weight "
                    "without _hs_materialize_projection_weight."
                )

        return weight.to(device=device, dtype=dtype).contiguous()


    def _m3_project_hidden_with_projection(
        self,
        attn_module,
        hidden_states: torch.Tensor,
        proj_name: str,
        target_dtype,
    ) -> torch.Tensor:
        if hidden_states.dim() != 3:
            raise RuntimeError(
                f"[M3C] hidden_states must be [batch, tokens, hidden], got {tuple(hidden_states.shape)}."
            )

        bsz = int(hidden_states.size(0))
        seq_len = int(hidden_states.size(1))
        hidden_dim = int(hidden_states.size(2))
        device = hidden_states.device
        target_dtype = target_dtype or hidden_states.dtype

        if seq_len == 0:
            return torch.empty(
                (bsz, attn_module.num_key_value_heads, 0, attn_module.head_dim),
                device=device,
                dtype=target_dtype,
            )

        weight = self._m3_materialize_projection_weight(
            attn_module=attn_module,
            proj_name=proj_name,
            device=device,
            dtype=target_dtype,
        )

        expected_out = int(attn_module.num_key_value_heads * attn_module.head_dim)
        if tuple(weight.shape) != (expected_out, hidden_dim):
            raise RuntimeError(
                f"[M3C] {proj_name}.weight shape mismatch: "
                f"{tuple(weight.shape)} != {(expected_out, hidden_dim)}."
            )

        projected = torch.matmul(
            hidden_states.to(dtype=target_dtype),
            weight.t(),
        )

        return (
            projected
            .view(bsz, seq_len, attn_module.num_key_value_heads, attn_module.head_dim)
            .transpose(1, 2)
            .contiguous()
        )


    def _m3_project_v_past_and_k_tail(
        self,
        attn_module,
        h_gpu_past: torch.Tensor,
        past_len: int,
        encoded_len: int,
        target_dtype,
    ):
        if encoded_len < 0 or encoded_len > past_len:
            raise RuntimeError(
                f"[M3C] invalid encoded_len={encoded_len}, past_len={past_len}."
            )

        h_past = h_gpu_past[:, :past_len, :]

        # Full V is still rebuilt in M3C.
        v_past = self._m3_project_hidden_with_projection(
            attn_module=attn_module,
            hidden_states=h_past,
            proj_name="v_proj",
            target_dtype=target_dtype,
        )

        # Only active-tail K is rebuilt. Encoded K is not materialized.
        if encoded_len < past_len:
            h_tail = h_gpu_past[:, encoded_len:past_len, :]
            k_tail = self._m3_project_hidden_with_projection(
                attn_module=attn_module,
                hidden_states=h_tail,
                proj_name="k_proj",
                target_dtype=target_dtype,
            )
        else:
            k_tail = torch.empty(
                (
                    h_gpu_past.size(0),
                    attn_module.num_key_value_heads,
                    0,
                    attn_module.head_dim,
                ),
                device=h_gpu_past.device,
                dtype=target_dtype or h_gpu_past.dtype,
            )

        return v_past, k_tail
    
    def _m5_project_v_tail_and_k_tail(
        self,
        attn_module,
        h_gpu_past: torch.Tensor,
        past_len: int,
        encoded_len: int,
        target_dtype,
    ):
        if encoded_len < 0 or encoded_len > past_len:
            raise RuntimeError(
                f"[M5B] invalid encoded_len={encoded_len}, past_len={past_len}."
            )

        batch_size = int(h_gpu_past.size(0))
        device = h_gpu_past.device
        target_dtype = target_dtype or h_gpu_past.dtype
        tail_len = int(past_len - encoded_len)

        if tail_len <= 0:
            empty_shape = (
                batch_size,
                attn_module.num_key_value_heads,
                0,
                attn_module.head_dim,
            )
            return (
                torch.empty(empty_shape, device=device, dtype=target_dtype),
                torch.empty(empty_shape, device=device, dtype=target_dtype),
            )

        h_tail = h_gpu_past[:, encoded_len:past_len, :]

        k_tail = self._m3_project_hidden_with_projection(
            attn_module=attn_module,
            hidden_states=h_tail,
            proj_name="k_proj",
            target_dtype=target_dtype,
        )

        v_tail = self._m3_project_hidden_with_projection(
            attn_module=attn_module,
            hidden_states=h_tail,
            proj_name="v_proj",
            target_dtype=target_dtype,
        )

        return v_tail, k_tail

    def _m3_run_compressed_score_kernel_fp16_wk(
        self,
        attn_module,
        compressed_past,
        query_states,
        cos_2d,
        sin_2d,
    ):
        import _grouped_asym_int2_outlier_cuda as ext

        if compressed_past is None:
            return None

        if str(getattr(compressed_past, "codec_name", "")) != "grouped_asym_int2_outlier":
            return None

        if query_states.dim() != 4:
            return None

        if int(query_states.size(0)) != 1 or int(query_states.size(2)) != 1:
            return None

        chunks = compressed_past.chunks_by_batch[0]
        if not chunks:
            return None

        encoded_len = max(int(c.token_start) + int(c.token_len) for c in chunks)
        if encoded_len <= 0:
            return None

        device = query_states.device

        payload_lens = [int(c.payload.numel()) for c in chunks]
        if len(set(payload_lens)) != 1:
            raise RuntimeError(
                f"[M3CompressedScore] non-uniform payload sizes are not supported yet: {payload_lens}"
            )

        payloads = torch.stack(
            [c.payload.contiguous() for c in chunks],
            dim=0,
        ).contiguous()

        token_starts = torch.tensor(
            [int(c.token_start) for c in chunks],
            device=device,
            dtype=torch.int32,
        )

        token_lens = torch.tensor(
            [int(c.token_len) for c in chunks],
            device=device,
            dtype=torch.int32,
        )

        token_positions = self.position_ids_history[0, :encoded_len].to(
            device=device,
            dtype=torch.long,
        ).contiguous()

        q_rope = query_states[0, :, 0, :].to(torch.float16).contiguous()

        k_proj = getattr(attn_module, "k_proj", None)
        k_weight = getattr(k_proj, "weight", None)
        if k_weight is None:
            return None

        # M3B correctness path: still materialize FP16 W_K.
        # M4 才會換成 INT4 resident descriptor。
        if hasattr(attn_module, "_hs_materialize_projection_weight"):
            wk = attn_module._hs_materialize_projection_weight(k_weight)
        else:
            wk = k_weight

        wk = wk.to(device=device, dtype=torch.float16).contiguous()

        cos_2d = cos_2d.to(device=device, dtype=torch.float16).contiguous()
        sin_2d = sin_2d.to(device=device, dtype=torch.float16).contiguous()

        scores = ext.score_fp16_wk(
            payloads,
            token_starts,
            token_lens,
            token_positions,
            q_rope,
            wk,
            cos_2d,
            sin_2d,
            int(encoded_len),
            int(compressed_past.hidden_dim),
            int(compressed_past.group_size),
            int(compressed_past.outlier_k),
            int(attn_module.num_heads),
            int(attn_module.num_key_value_heads),
            int(attn_module.head_dim),
            float(1.0 / math.sqrt(attn_module.head_dim)),
        )

        return scores, encoded_len
    
    def _m4_run_compressed_score_kernel_ds_int4_wk_asym(
        self,
        attn_module,
        compressed_past,
        query_states,
        cos_2d,
        sin_2d,
    ):
        import _grouped_asym_int2_outlier_cuda as ext

        if compressed_past is None:
            return None

        if str(getattr(compressed_past, "codec_name", "")) != "grouped_asym_int2_outlier":
            return None

        if query_states.dim() != 4:
            return None

        if int(query_states.size(0)) != 1 or int(query_states.size(2)) != 1:
            return None

        chunks = compressed_past.chunks_by_batch[0]
        if not chunks:
            return None

        encoded_len = max(int(c.token_start) + int(c.token_len) for c in chunks)
        if encoded_len <= 0:
            return None

        device = query_states.device

        payload_lens = [int(c.payload.numel()) for c in chunks]
        if len(set(payload_lens)) != 1:
            raise RuntimeError(
                f"[M4C] non-uniform payload sizes are not supported yet: {payload_lens}"
            )

        payloads = torch.stack(
            [c.payload.contiguous() for c in chunks],
            dim=0,
        ).contiguous()

        token_starts = torch.tensor(
            [int(c.token_start) for c in chunks],
            device=device,
            dtype=torch.int32,
        )

        token_lens = torch.tensor(
            [int(c.token_len) for c in chunks],
            device=device,
            dtype=torch.int32,
        )

        token_positions = self.position_ids_history[0, :encoded_len].to(
            device=device,
            dtype=torch.long,
        ).contiguous()

        q_rope = query_states[0, :, 0, :].to(torch.float16).contiguous()

        desc = self._m4_get_deepspeed_wk_asym_descriptor_from_deconcat(
            attn_module=attn_module,
            device=device,
        )

        if desc is None:
            return None

        wk_q_packed, wk_scale, wk_min, wk_group_size = desc

        cos_2d = cos_2d.to(device=device, dtype=torch.float16).contiguous()
        sin_2d = sin_2d.to(device=device, dtype=torch.float16).contiguous()

        scores = ext.score_ds_int4_wk_asym(
            payloads,
            token_starts,
            token_lens,
            token_positions,
            q_rope,
            wk_q_packed,
            wk_scale,
            wk_min,
            cos_2d,
            sin_2d,
            int(encoded_len),
            int(compressed_past.hidden_dim),
            int(compressed_past.group_size),
            int(compressed_past.outlier_k),
            int(attn_module.num_heads),
            int(attn_module.num_key_value_heads),
            int(attn_module.head_dim),
            int(wk_group_size),
            float(1.0 / math.sqrt(attn_module.head_dim)),
        )

        return scores, encoded_len
    
    def _m5_weighted_hidden_sum_kernel(
        self,
        compressed_past,
        attn_weights,
    ):
        import _grouped_asym_int2_outlier_cuda as ext

        if compressed_past is None:
            return None, 0

        if str(getattr(compressed_past, "codec_name", "")) != "grouped_asym_int2_outlier":
            return None, 0

        if attn_weights is None or attn_weights.dim() != 4:
            return None, 0

        if int(attn_weights.size(0)) != 1 or int(attn_weights.size(2)) != 1:
            return None, 0

        chunks = compressed_past.chunks_by_batch[0]
        if not chunks:
            return None, 0

        encoded_len = max(int(c.token_start) + int(c.token_len) for c in chunks)
        if encoded_len <= 0:
            return None, 0

        device = attn_weights.device

        payload_lens = [int(c.payload.numel()) for c in chunks]
        if len(set(payload_lens)) != 1:
            raise RuntimeError(
                f"[M5WeightedHidden] non-uniform payload sizes are not supported yet: {payload_lens}"
            )

        payloads = torch.stack(
            [c.payload.contiguous() for c in chunks],
            dim=0,
        ).contiguous()

        token_starts = torch.tensor(
            [int(c.token_start) for c in chunks],
            device=device,
            dtype=torch.int32,
        )

        token_lens = torch.tensor(
            [int(c.token_len) for c in chunks],
            device=device,
            dtype=torch.int32,
        )

        alpha_encoded = attn_weights[0, :, 0, :encoded_len].float().contiguous()

        z_kernel = ext.weighted_hidden_sum(
            payloads,
            token_starts,
            token_lens,
            alpha_encoded,
            int(encoded_len),
            int(compressed_past.hidden_dim),
            int(compressed_past.group_size),
            int(compressed_past.outlier_k),
        )

        return z_kernel, int(encoded_len)
            
    def _m5b_project_weighted_hidden_to_value_output(
        self,
        attn_module,
        z_hidden: torch.Tensor,
        target_dtype,
    ):
        if z_hidden is None or z_hidden.dim() != 2:
            raise RuntimeError(
                f"[M5B] z_hidden must be [num_heads, hidden_dim], got {None if z_hidden is None else tuple(z_hidden.shape)}"
            )

        device = z_hidden.device
        num_heads = int(attn_module.num_heads)
        num_kv_heads = int(attn_module.num_key_value_heads)
        head_dim = int(attn_module.head_dim)
        hidden_dim = int(z_hidden.size(1))
        num_kv_groups = int(attn_module.num_key_value_groups)

        if int(z_hidden.size(0)) != num_heads:
            raise RuntimeError(
                f"[M5B] z_hidden heads mismatch: {int(z_hidden.size(0))} != {num_heads}"
            )

        wv = self._m3_materialize_projection_weight(
            attn_module=attn_module,
            proj_name="v_proj",
            device=device,
            dtype=target_dtype or torch.float16,
        )

        expected_shape = (num_kv_heads * head_dim, hidden_dim)
        if tuple(wv.shape) != expected_shape:
            raise RuntimeError(
                f"[M5B] v_proj weight shape mismatch: {tuple(wv.shape)} != {expected_shape}"
            )

        wv = wv.view(num_kv_heads, head_dim, hidden_dim).contiguous()

        head_to_kv = (
            torch.arange(num_heads, device=device, dtype=torch.long)
            // max(1, num_kv_groups)
        )

        wv_by_head = wv.index_select(0, head_to_kv).float()
        z = z_hidden.float()

        encoded_out = torch.einsum("nh,ndh->nd", z, wv_by_head)

        return encoded_out.view(1, num_heads, 1, head_dim).to(
            dtype=target_dtype or torch.float16
        )
    
    def _m5c_project_weighted_hidden_to_value_output_ds_int4(
        self,
        attn_module,
        z_hidden: torch.Tensor,
        target_dtype,
    ):
        import _grouped_asym_int2_outlier_cuda as ext

        if z_hidden is None or z_hidden.dim() != 2:
            raise RuntimeError(
                f"[M5C] z_hidden must be [num_heads, hidden_dim], got "
                f"{None if z_hidden is None else tuple(z_hidden.shape)}"
            )

        device = z_hidden.device
        num_heads = int(attn_module.num_heads)
        num_kv_heads = int(attn_module.num_key_value_heads)
        head_dim = int(attn_module.head_dim)
        hidden_dim = int(z_hidden.size(1))

        if int(z_hidden.size(0)) != num_heads:
            raise RuntimeError(
                f"[M5C] z_hidden heads mismatch: {int(z_hidden.size(0))} != {num_heads}"
            )

        desc = self._get_deepspeed_asym_int4_projection_descriptor_from_deconcat(
            attn_module=attn_module,
            proj_name="v_proj",
            device=device,
        )

        if desc is None:
            raise RuntimeError("[M5C] failed to extract DeepSpeed asymmetric INT4 v_proj descriptor")

        v_q_packed, v_scale, v_min, v_group_size = desc

        out = ext.weighted_hidden_to_value_ds_int4(
            z_hidden.float().contiguous(),
            v_q_packed,
            v_scale,
            v_min,
            int(hidden_dim),
            int(num_heads),
            int(num_kv_heads),
            int(head_dim),
            int(v_group_size),
        )

        return out.view(1, num_heads, 1, head_dim).to(dtype=target_dtype or torch.float16)

    def _m5b_try_encoded_value_attention_output(
        self,
        attn_module,
        compressed_past,
        attn_weights,
        v_tail,
        value_states,
        target_dtype,
    ):
        if os.environ.get("HS_M5B_ENCODED_VALUE_ATTN", "0") != "1":
            return None

        layer_idx = int(attn_module.layer_idx)
        max_layer = int(os.environ.get("HS_M5B_ENCODED_VALUE_MAX_LAYER", "0"))
        if layer_idx > max_layer:
            return None

        z_hidden, encoded_len = self._m5_weighted_hidden_sum_kernel(
            compressed_past=compressed_past,
            attn_weights=attn_weights,
        )

        if z_hidden is None or encoded_len <= 0:
            return None

        if os.environ.get("HS_M5C_DS_INT4_WV_PROJ", "0") == "1":
            encoded_out = self._m5c_project_weighted_hidden_to_value_output_ds_int4(
                attn_module=attn_module,
                z_hidden=z_hidden,
                target_dtype=target_dtype,
            )
            self._decode_backend_stats["m5c_ds_int4_wv_proj_calls"] += 1
        else:
            encoded_out = self._m5b_project_weighted_hidden_to_value_output(
                attn_module=attn_module,
                z_hidden=z_hidden,
                target_dtype=target_dtype,
            )

        tail_current_v = torch.cat([v_tail, value_states], dim=2)
        tail_current_v = self._repeat_kv_like_llama(
            tail_current_v,
            attn_module.num_key_value_groups,
        )

        tail_current_weights = attn_weights[:, :, :, encoded_len:]

        if int(tail_current_weights.size(-1)) != int(tail_current_v.size(2)):
            raise RuntimeError(
                "[M5B] tail/current length mismatch: "
                f"weights={int(tail_current_weights.size(-1))}, "
                f"v={int(tail_current_v.size(2))}"
            )

        tail_current_out = torch.matmul(
            tail_current_weights,
            tail_current_v,
        )

        attn_output = encoded_out + tail_current_out

        self._decode_backend_stats["m5b_encoded_value_attn_calls"] += 1

        return attn_output
    
    def _get_deepspeed_asym_int4_projection_descriptor_from_deconcat(
        self,
        attn_module,
        proj_name: str,
        device,
    ):
        layer_idx = int(attn_module.layer_idx)
        proj_name = str(proj_name)

        if proj_name not in ("k_proj", "v_proj"):
            raise RuntimeError(f"[M5C] unsupported proj_name={proj_name!r}")

        cache_key = (
            "deepspeed_asym_projection",
            proj_name,
            layer_idx,
            str(device),
            int(attn_module.num_key_value_heads),
            int(attn_module.head_dim),
        )

        cached = self._m4_wk_int4_cache.get(cache_key)
        if cached is not None:
            return cached

        proj = getattr(attn_module, proj_name, None)
        p = getattr(proj, "weight", None)

        if p is None:
            return None

        if not bool(getattr(p, "weight_quantized", False)):
            return None

        if not hasattr(p, "deconcat"):
            return None

        q_view, q_scale, q_min = p.deconcat(p)

        out_dim = int(attn_module.num_key_value_heads * attn_module.head_dim)
        hidden_dim = int(self.config.hidden_dim)

        q_uint8 = q_view.contiguous().view(torch.uint8)

        expected_q_numel = out_dim * (hidden_dim // 2)
        if int(q_uint8.numel()) != expected_q_numel:
            raise RuntimeError(
                f"[M5C] DeepSpeed {proj_name} qweight size mismatch: "
                f"q_uint8.numel={int(q_uint8.numel())}, expected={expected_q_numel}, "
                f"q_view_shape={tuple(q_view.shape)}, q_view_dtype={q_view.dtype}"
            )

        q_packed = q_uint8.view(out_dim, hidden_dim // 2).contiguous()

        scale_numel = int(q_scale.numel())
        min_numel = int(q_min.numel())

        if scale_numel != min_numel:
            raise RuntimeError(
                f"[M5C] DeepSpeed {proj_name} scale/min numel mismatch: {scale_numel} != {min_numel}"
            )

        if scale_numel % out_dim != 0:
            raise RuntimeError(
                f"[M5C] DeepSpeed {proj_name} scale numel={scale_numel} "
                f"is not divisible by out_dim={out_dim}"
            )

        num_groups = scale_numel // out_dim
        if hidden_dim % num_groups != 0:
            raise RuntimeError(
                f"[M5C] Cannot infer group_size for {proj_name}: "
                f"hidden_dim={hidden_dim}, num_groups={num_groups}"
            )

        group_size = hidden_dim // num_groups

        q_packed = q_packed.to(device=device, dtype=torch.uint8, non_blocking=True).contiguous()
        q_scale = q_scale.contiguous().view(out_dim, num_groups).to(
            device=device,
            dtype=torch.float16,
            non_blocking=True,
        ).contiguous()
        q_min = q_min.contiguous().view(out_dim, num_groups).to(
            device=device,
            dtype=torch.float16,
            non_blocking=True,
        ).contiguous()

        print(
            "[M5CDeepSpeedDescriptor] deconcat ACCEPT "
            f"layer={layer_idx}, "
            f"proj={proj_name}, "
            f"q_packed_shape={tuple(q_packed.shape)}, "
            f"scale_shape={tuple(q_scale.shape)}, "
            f"min_shape={tuple(q_min.shape)}, "
            f"group_size={group_size}",
            flush=True,
        )

        if os.environ.get("HS_M5C_DS_V_DECONCAT_VALIDATE", "0") == "1":
            ref = self._m3_materialize_projection_weight(
                attn_module=attn_module,
                proj_name=proj_name,
                device=device,
                dtype=torch.float16,
            ).contiguous()

            q_view2, q_scale2, q_min2 = p.deconcat(p)

            deq = p.dequantizer.dequantize(
                q_view2.view(torch.uint8),
                q_scale2,
                q_min2,
            ).to(device=device, dtype=torch.float16).contiguous()

            deq = deq.view_as(ref)

            diff = (deq.float() - ref.float()).abs()
            max_abs = float(diff.max().item())
            mean_abs = float(diff.mean().item())

            print(
                "[M5CDeepSpeedDescriptor] deconcat validation "
                f"layer={layer_idx}, proj={proj_name}, "
                f"max_abs={max_abs:.6e}, mean_abs={mean_abs:.6e}",
                flush=True,
            )

            atol = float(os.environ.get("HS_M5C_DS_V_DECONCAT_VALIDATE_ATOL", "2e-2"))
            if not math.isfinite(max_abs) or max_abs > atol:
                raise RuntimeError(
                    "[M5CDeepSpeedDescriptor] deconcat validation failed "
                    f"layer={layer_idx}, proj={proj_name}, max_abs={max_abs:.6e}, atol={atol:.6e}"
                )

        desc = (q_packed, q_scale, q_min, int(group_size))
        self._m4_wk_int4_cache[cache_key] = desc
        return desc

    def _m4_get_deepspeed_wk_asym_descriptor_from_deconcat(
        self,
        attn_module,
        device,
    ):
        layer_idx = int(attn_module.layer_idx)

        cache_key = (
            "deepspeed_asym_wk",
            layer_idx,
            str(device),
            int(attn_module.num_key_value_heads),
            int(attn_module.head_dim),
        )

        cached = self._m4_wk_int4_cache.get(cache_key)
        if cached is not None:
            return cached

        k_proj = getattr(attn_module, "k_proj", None)
        p = getattr(k_proj, "weight", None)

        if p is None:
            return None

        if not bool(getattr(p, "weight_quantized", False)):
            return None

        if not hasattr(p, "deconcat"):
            return None

        q_view, q_scale, q_min = p.deconcat(p)

        out_dim = int(attn_module.num_key_value_heads * attn_module.head_dim)
        hidden_dim = int(self.config.hidden_dim)

        q_uint8 = q_view.contiguous().view(torch.uint8)

        expected_q_numel = out_dim * (hidden_dim // 2)
        if int(q_uint8.numel()) != expected_q_numel:
            raise RuntimeError(
                "[M4C] DeepSpeed qweight size mismatch: "
                f"q_uint8.numel={int(q_uint8.numel())}, expected={expected_q_numel}, "
                f"q_view_shape={tuple(q_view.shape)}, q_view_dtype={q_view.dtype}"
            )

        q_packed = q_uint8.view(out_dim, hidden_dim // 2).contiguous()

        scale_numel = int(q_scale.numel())
        min_numel = int(q_min.numel())

        if scale_numel != min_numel:
            raise RuntimeError(
                f"[M4C] DeepSpeed scale/min numel mismatch: {scale_numel} != {min_numel}"
            )

        if scale_numel % out_dim != 0:
            raise RuntimeError(
                f"[M4C] DeepSpeed scale numel={scale_numel} is not divisible by out_dim={out_dim}"
            )

        num_groups = scale_numel // out_dim
        if hidden_dim % num_groups != 0:
            raise RuntimeError(
                f"[M4C] Cannot infer group_size from hidden_dim={hidden_dim}, num_groups={num_groups}"
            )

        group_size = hidden_dim // num_groups

        q_scale = q_scale.contiguous().view(out_dim, num_groups).to(
            device=device,
            dtype=torch.float16,
            non_blocking=True,
        )
        q_min = q_min.contiguous().view(out_dim, num_groups).to(
            device=device,
            dtype=torch.float16,
            non_blocking=True,
        )
        q_packed = q_packed.to(
            device=device,
            dtype=torch.uint8,
            non_blocking=True,
        )

        print(
            "[M4CDeepSpeedDescriptor] deconcat ACCEPT "
            f"layer={layer_idx}, "
            f"q_packed_shape={tuple(q_packed.shape)}, "
            f"scale_shape={tuple(q_scale.shape)}, "
            f"min_shape={tuple(q_min.shape)}, "
            f"group_size={group_size}",
            flush=True,
        )

        if os.environ.get("HS_M4_DS_DECONCAT_VALIDATE", "0") == "1":
            wk_ref = self._m3_materialize_projection_weight(
                attn_module=attn_module,
                proj_name="k_proj",
                device=device,
                dtype=torch.float16,
            ).contiguous()

            q_view2, q_scale2, q_min2 = p.deconcat(p)

            wk_deq = p.dequantizer.dequantize(
                q_view2.view(torch.uint8),
                q_scale2,
                q_min2,
            ).to(device=device, dtype=torch.float16).contiguous()

            wk_deq = wk_deq.view_as(wk_ref)

            diff = (wk_deq.float() - wk_ref.float()).abs()
            max_abs = float(diff.max().item())
            mean_abs = float(diff.mean().item())

            print(
                "[M4CDeepSpeedDescriptor] deconcat validation "
                f"layer={layer_idx}, "
                f"max_abs={max_abs:.6e}, "
                f"mean_abs={mean_abs:.6e}",
                flush=True,
            )

            if not math.isfinite(max_abs) or max_abs > float(
                os.environ.get("HS_M4_DS_DECONCAT_VALIDATE_ATOL", "2e-2")
            ):
                raise RuntimeError(
                    "[M4CDeepSpeedDescriptor] deconcat validation failed "
                    f"layer={layer_idx}, max_abs={max_abs:.6e}"
                )

        desc = (
            q_packed.contiguous(),
            q_scale.contiguous(),
            q_min.contiguous(),
            int(group_size),
        )

        self._m4_wk_int4_cache[cache_key] = desc
        return desc
    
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
        compressed_past = getattr(restored, "compressed_past", None)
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
        if compressed_past is not None:
            if compressed_past.past_lens.numel() != bsz:
                raise RuntimeError(
                    "[HSOffload] Compressed past view batch mismatch: "
                    f"{compressed_past.past_lens.numel()} != {bsz}."
                )
            if int(compressed_past.max_past_len) != restored_past_len:
                raise RuntimeError(
                    "[HSOffload] Compressed past view length mismatch: "
                    f"{compressed_past.max_past_len} != {restored_past_len}."
                )
            if not self._compressed_staging_logged:
                print(
                    "[HSOffload] M2 compressed staging view is active: "
                    f"codec={compressed_past.codec_name}, "
                    f"chunks={compressed_past.encoded_chunk_count}, "
                    f"max_past_len={compressed_past.max_past_len}, "
                    f"group_size={compressed_past.group_size}, "
                    f"outlier_k={compressed_past.outlier_k}, "
                    f"active_tail_lens="
                    f"{compressed_past.active_tail_lens.tolist() if compressed_past.active_tail_lens is not None else None}",
                    flush=True,
                )
                self._compressed_staging_logged = True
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
        return HSDecodeContext(
            h_gpu_past=h_gpu_past,
            past_lens=past_lens,
            restored_past_len=restored_past_len,
            compressed_past=compressed_past,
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
            compressed_past=context.compressed_past,
            output_attentions=output_attentions,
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
        self._compressed_staging_logged = False
        self._last_completed_decode_past_len = 0
        self._decode_forward_index_in_generation = 0
        self._submitted_decode_layer_work_count = 0
        self._consumed_decode_layer_work_count = 0
        self.reset_decode_backend_stats()
        if self._decode_observer is not None and hasattr(self._decode_observer, "reset"):
            self._decode_observer.reset()
        if self._gpu_stats_observer is not None and hasattr(self._gpu_stats_observer, "reset"):
            self._gpu_stats_observer.reset()
