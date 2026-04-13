import torch
import types
import math
from deepspeed.utils import logger
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv
from .base import BaseAdapter
from ..triton_decode import accumulate_attention_chunk, accumulate_fused_attention_chunk

class LlamaAdapter(BaseAdapter):
    def supports(self, model) -> bool:
        name = model.__class__.__name__
        return "Llama" in name

    def patch_model(self, model, runtime):
        logger.info("[HSOffload] Patching Llama model for Hidden-State Offload/Recompute")
        
        base_model = model.model if hasattr(model, "model") else model

        # 1. Patch LlamaModel: not use KV Cache
        base_model._hs_original_forward = base_model.forward
        def patched_model_forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None, inputs_embeds=None, use_cache=None, output_attentions=None, output_hidden_states=None, return_dict=None):
            return self._hs_original_forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=None,
                inputs_embeds=inputs_embeds,
                use_cache=False,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict
            )
        base_model.forward = types.MethodType(patched_model_forward, base_model)

        # 2. Patch LlamaDecoderLayer and LlamaAttention
        for layer_idx, layer in enumerate(base_model.layers):
            layer.layer_idx = layer_idx
            layer.self_attn.layer_idx = layer_idx
            layer.runtime = runtime
            layer.self_attn.runtime = runtime

            # A. Patch DecoderLayer: fetch and save h_norm
            layer._hs_original_forward = layer.forward
            def patched_layer_forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_value=None, output_attentions=False, use_cache=False, **kwargs):
                h_norm = self.input_layernorm(hidden_states)
                
                # Prefill stage:save h_norm of the sequence
                if self.runtime.is_prefill():
                    self.runtime.capture_prefill_hidden(self.layer_idx, h_norm)

                outputs = self._hs_original_forward(
                    hidden_states, 
                    attention_mask=attention_mask, 
                    position_ids=position_ids, 
                    past_key_value=None, 
                    output_attentions=output_attentions, 
                    use_cache=False, 
                    **kwargs
                )
                
                # Decode stage: if hidden block is full, offload to CPU
                if self.runtime.is_decode():
                    self.runtime.append_current_hidden(self.layer_idx, h_norm)
                    
                return outputs
            layer.forward = types.MethodType(patched_layer_forward, layer)

            # B. Patch Attention: Recompute KV and compute attention
            layer.self_attn._hs_original_forward = layer.self_attn.forward
            def patched_attn_forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_value=None, output_attentions=False, use_cache=False, **kwargs):
                if self.runtime.is_prefill() or self.runtime.mode == "disabled":
                    # Prefill stage: directly compute attention (no KV Cache)
                    return self._hs_original_forward(
                        hidden_states, 
                        attention_mask=attention_mask, 
                        position_ids=position_ids, 
                        past_key_value=None, 
                        output_attentions=output_attentions, 
                        use_cache=False, 
                        **kwargs
                    )
                
                # if self.runtime.is_decode():
                #     # Decode stage: Recompute KV
                #     bsz, q_len, _ = hidden_states.size() # q_len should be 1 (batch=1 greedy)
                    
                #     # 1. Compute the current Token's Q, K, V
                #     q_cur, k_cur, v_cur = self.runtime.rebuilder.project_current_qkv(self, hidden_states)
                    
                #     # Reshape
                #     q_cur = q_cur.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
                #     k_cur = k_cur.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
                #     v_cur = v_cur.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

                #     # 2. Transfer past hidden states from CPU store and recompute K, V
                #     h_gpu_past = self.runtime.restore_past_hidden(self.layer_idx)
                #     past_len = h_gpu_past.size(0)
                    
                #     k_past, v_past = self.runtime.rebuilder.project_past_kv(self, h_gpu_past)
                #     k_past = k_past.view(1, past_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
                #     v_past = v_past.view(1, past_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

                #     # 3. Compute RoPE
                #     kv_seq_len = past_len + q_len
                #     cos, sin = self.rotary_emb(v_cur, seq_len=kv_seq_len)
                    
                #     past_position_ids = self.runtime.position_ids_history[:, :past_len].to(hidden_states.device)
                    
                #     q_cur_roped, k_cur_roped = apply_rotary_pos_emb(q_cur, k_cur, cos, sin, position_ids)
                    
                #     _, k_past_roped = apply_rotary_pos_emb(k_past, k_past, cos, sin, past_position_ids)
                    
                #     # Write to temporary KV Workspace
                #     k_full = torch.cat([k_past_roped, k_cur_roped], dim=2)
                #     v_full = torch.cat([v_past, v_cur], dim=2)

                #     # 4. Compute attention (support GQA/MQA)
                #     k_full = repeat_kv(k_full, self.num_key_value_groups)
                #     v_full = repeat_kv(v_full, self.num_key_value_groups)

                #     attn_weights = torch.matmul(q_cur_roped, k_full.transpose(2, 3)) / torch.math.sqrt(self.head_dim)
                    
                #     if attention_mask is not None:
                #         attn_weights = attn_weights + attention_mask
                        
                #     attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q_cur.dtype)
                #     attn_output = torch.matmul(attn_weights, v_full)
                    
                #     attn_output = attn_output.transpose(1, 2).contiguous()
                #     attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)
                    
                #     # Output projection
                #     attn_output = self.o_proj(attn_output)
                    
                #     # Past KV Cache return None
                #     return attn_output, None, None
                
                # Use triton Fused Decode Attention
                if self.runtime.is_decode():
                    # Decode stage: Recompute KV
                    bsz, q_len, _ = hidden_states.size() # q_len should be 1 (batch=1 greedy)
                    
                    # 1. Q_cur
                    q_cur = self.q_proj(hidden_states)
                    q_cur = q_cur.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
                    
                    h_gpu_past = self.runtime.restore_past_hidden(self.layer_idx)
                    past_len = h_gpu_past.size(0)
                    kv_seq_len = past_len + q_len
                    
                    # cos, sin of RoPE (shape: [1, seq_len, 1, head_dim])
                    v_dummy = torch.empty(1, kv_seq_len, 1, self.head_dim, device=q_cur.device, dtype=q_cur.dtype)
                    cos, sin = self.rotary_emb(v_dummy, seq_len=kv_seq_len)
                    
                    # Apply RoPE for Q_cur
                    q_cur_roped, _ = apply_rotary_pos_emb(q_cur, q_cur, cos, sin, position_ids)
                    
                    # Flatten Q_cur: [num_heads, head_dim]
                    scale = 1.0 / math.sqrt(self.head_dim)
                    q_scaled = q_cur_roped.squeeze(0).squeeze(1) * scale 

                    # 2. Initialize accumulated state
                    m_run = torch.full((self.num_heads,), float('-inf'), device=q_cur.device, dtype=torch.float32)
                    l_run = torch.zeros((self.num_heads,), device=q_cur.device, dtype=torch.float32)
                    out_run = torch.zeros((self.num_heads, self.head_dim), device=q_cur.device, dtype=torch.float32)

                    base_mask = attention_mask[0, 0, 0, :] if attention_mask is not None else None

                    W_k = self.k_proj.weight.t().contiguous()
                    W_v = self.v_proj.weight.t().contiguous()

                    cos_triton = cos[0, 0, :, :].contiguous()
                    sin_triton = sin[0, 0, :, :].contiguous()

                    # 3. Fused Tiling Loop
                    TILE_SIZE = 128 # use ? tokens as a block to calculate matrix multiplication
                    
                    for start_idx in range(0, past_len, TILE_SIZE):
                        end_idx = min(start_idx + TILE_SIZE, past_len)
                        
                        h_chunk = h_gpu_past[start_idx:end_idx] # [chunk_len, hidden_dim]

                        chunk_cos = cos_triton[start_idx:end_idx, :self.head_dim // 2].contiguous()
                        chunk_sin = sin_triton[start_idx:end_idx, :self.head_dim // 2].contiguous()
                        
                        mask_chunk = base_mask[start_idx:end_idx] if base_mask is not None else None

                        if h_chunk.size(0) > 0:
                            accumulate_fused_attention_chunk(
                                q_scaled, h_chunk, W_k, W_v, chunk_cos, chunk_sin, mask_chunk, 
                                m_run, l_run, out_run
                            )

                    # 4. Compute current token
                    k_cur = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
                    v_cur = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
                    
                    _, k_cur_roped = apply_rotary_pos_emb(k_cur, k_cur, cos, sin, position_ids)
                    
                    k_cur_triton = k_cur_roped.transpose(1, 2).squeeze(0).contiguous()
                    v_cur_triton = v_cur.transpose(1, 2).squeeze(0).contiguous()
                    mask_cur = base_mask[past_len:] if base_mask is not None else None
                    
                    accumulate_attention_chunk(q_scaled, k_cur_triton, v_cur_triton, mask_cur, m_run, l_run, out_run)

                    # 5. Output
                    # Final Output = Weighted Sum / Sum of Exp
                    attn_output = out_run / l_run.unsqueeze(-1) # [num_heads, head_dim]
                    
                    # Reshape to HF format: [1, 1, 4096]
                    attn_output = attn_output.view(bsz, q_len, self.hidden_size).to(q_cur.dtype)
                    attn_output = self.o_proj(attn_output)
                    
                    return attn_output, None, None

            layer.self_attn.forward = types.MethodType(patched_attn_forward, layer.self_attn)

    def unpatch_model(self, model):
        logger.info("[HSOffload] Unpatching Llama model")
        base_model = model.model if hasattr(model, "model") else model
        
        if hasattr(base_model, "_hs_original_forward"):
            base_model.forward = base_model._hs_original_forward
            del base_model._hs_original_forward
            
        for layer in base_model.layers:
            if hasattr(layer, "_hs_original_forward"):
                layer.forward = layer._hs_original_forward
                del layer._hs_original_forward
            if hasattr(layer.self_attn, "_hs_original_forward"):
                layer.self_attn.forward = layer.self_attn._hs_original_forward
                del layer.self_attn._hs_original_forward