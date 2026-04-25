import torch

class KVRebuilder:
    def __init__(self, config):
        self.config = config

    def project_past_kv(self, attn_module, h_past: torch.Tensor, target_dtype=None, project_kv_fn=None):
        """
        Project past hidden to K, V (without applying RoPE)
        """
        # h_past shape: [seq_len, hidden_size] or [batch, seq_len, hidden_size]
        if target_dtype is not None:
            h_past = h_past.to(dtype=target_dtype)
        if h_past.dim() == 2:
            h_past = h_past.unsqueeze(0)
        elif h_past.dim() != 3:
            raise ValueError(f"[HSOffload] Unexpected past hidden shape: {tuple(h_past.shape)}")

        if project_kv_fn is not None:
            k_states, v_states = project_kv_fn(h_past)
        else:
            k_states = attn_module.k_proj(h_past)
            v_states = attn_module.v_proj(h_past)
        
        return k_states, v_states

    def project_and_reshape_past_kv(self, attn_module, h_past: torch.Tensor, target_dtype=None, project_kv_fn=None):
        """
        Project past hidden states to KV tensors shaped for attention.
        """
        if h_past.dim() == 2:
            h_past = h_past.unsqueeze(0)
        batch_size, past_len, _ = h_past.shape
        k_states, v_states = self.project_past_kv(
            attn_module,
            h_past,
            target_dtype=target_dtype,
            project_kv_fn=project_kv_fn,
        )
        k_states = k_states.view(batch_size, past_len, attn_module.num_key_value_heads, attn_module.head_dim).transpose(1, 2)
        v_states = v_states.view(batch_size, past_len, attn_module.num_key_value_heads, attn_module.head_dim).transpose(1, 2)
        return k_states, v_states

    def project_current_qkv(self, attn_module, h_cur: torch.Tensor, target_dtype=None, project_qkv_fn=None):
        """
        Project current token hidden to Q, K, V (without applying RoPE)
        """
        if target_dtype is not None:
            h_cur = h_cur.to(dtype=target_dtype)
        if project_qkv_fn is not None:
            q_states, k_states, v_states = project_qkv_fn(h_cur)
        else:
            q_states = attn_module.q_proj(h_cur)
            k_states = attn_module.k_proj(h_cur)
            v_states = attn_module.v_proj(h_cur)
        
        return q_states, k_states, v_states
