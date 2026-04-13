import torch

class KVRebuilder:
    def __init__(self, config):
        self.config = config

    def project_past_kv(self, attn_module, h_past: torch.Tensor):
        """
        Project past hidden to K, V (without applying RoPE)
        """
        # h_past shape: [seq_len, hidden_size]
        h_past = h_past.to(attn_module.k_proj.weight.dtype)
        
        h_past_batched = h_past.unsqueeze(0)
        
        k_states = attn_module.k_proj(h_past_batched)
        v_states = attn_module.v_proj(h_past_batched)
        
        return k_states, v_states

    def project_current_qkv(self, attn_module, h_cur: torch.Tensor):
        """
        Project current token hidden to Q, K, V (without applying RoPE)
        """
        h_cur = h_cur.to(attn_module.q_proj.weight.dtype)
        q_states = attn_module.q_proj(h_cur)
        k_states = attn_module.k_proj(h_cur)
        v_states = attn_module.v_proj(h_cur)
        
        return q_states, k_states, v_states