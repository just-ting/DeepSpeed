#include <torch/extension.h>

#include <vector>


torch::Tensor qbclerp_fused_attn_ref_cuda(
    torch::Tensor anchor_q4,
    torch::Tensor anchor_scale,
    torch::Tensor anchor_min,
    torch::Tensor curve_q4,
    torch::Tensor curve_scale,
    torch::Tensor curve_min,
    torch::Tensor active_blocks,
    torch::Tensor seq_lens,
    torch::Tensor query_states,
    torch::Tensor k_weight,
    torch::Tensor v_weight,
    torch::Tensor cos,
    torch::Tensor sin,
    torch::Tensor token_positions,
    torch::Tensor current_key_states,
    torch::Tensor current_value_states,
    torch::Tensor attention_mask,
    int64_t batch_size,
    int64_t block_tokens,
    int64_t hidden_dim,
    int64_t quant_group_size,
    int64_t num_anchor_slots,
    int64_t num_segments,
    int64_t encoded_len,
    int64_t is_anchor,
    int64_t anchor_slot,
    int64_t segment_id,
    int64_t left_anchor_slot,
    int64_t right_anchor_slot,
    double alpha,
    double gamma,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    double scale,
    bool include_current);


std::vector<torch::Tensor> qbclerp_fuse_kv_project_cuda(
    torch::Tensor anchor_q4,
    torch::Tensor anchor_scale,
    torch::Tensor anchor_min,
    torch::Tensor curve_q4,
    torch::Tensor curve_scale,
    torch::Tensor curve_min,
    torch::Tensor raw_hidden,
    torch::Tensor valid_lens,
    torch::Tensor weight_k_gemm,
    torch::Tensor weight_v_gemm,
    int64_t batch_size,
    int64_t block_tokens,
    int64_t hidden_dim,
    int64_t quant_group_size,
    int64_t num_anchor_slots,
    int64_t num_segments,
    int64_t num_blocks,
    bool is_compressed,
    int64_t is_anchor,
    int64_t anchor_slot,
    int64_t segment_id,
    int64_t left_anchor_slot,
    int64_t right_anchor_slot,
    double alpha,
    double gamma);


torch::Tensor qbclerp_phase3a_attn_cuda(
    torch::Tensor anchor_q4,
    torch::Tensor anchor_scale,
    torch::Tensor anchor_min,
    torch::Tensor curve_q4,
    torch::Tensor curve_scale,
    torch::Tensor curve_min,
    torch::Tensor raw_hidden,
    torch::Tensor raw_valid_len,
    torch::Tensor weight_k_gemm,
    torch::Tensor weight_v_gemm,
    torch::Tensor query_states,
    torch::Tensor cos,
    torch::Tensor sin,
    torch::Tensor token_positions,
    int64_t batch_size,
    int64_t block_tokens,
    int64_t hidden_dim,
    int64_t quant_group_size,
    int64_t num_anchor_slots,
    int64_t num_segments,
    int64_t num_compressed_blocks,
    int64_t is_anchor,
    int64_t anchor_slot,
    int64_t segment_id,
    int64_t left_anchor_slot,
    int64_t right_anchor_slot,
    double alpha,
    double gamma,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    double scale);


torch::Tensor qbclerp_phase3b_attn_cuda(
    torch::Tensor anchor_q4,
    torch::Tensor anchor_scale,
    torch::Tensor anchor_min,
    torch::Tensor curve_q4,
    torch::Tensor curve_scale,
    torch::Tensor curve_min,
    torch::Tensor raw_hidden,
    torch::Tensor raw_valid_len,
    torch::Tensor weight_k_gemm,
    torch::Tensor weight_v_gemm,
    torch::Tensor query_states,
    torch::Tensor cos,
    torch::Tensor sin,
    torch::Tensor token_positions,
    int64_t batch_size,
    int64_t block_tokens,
    int64_t hidden_dim,
    int64_t quant_group_size,
    int64_t num_anchor_slots,
    int64_t num_segments,
    int64_t num_compressed_blocks,
    int64_t is_anchor,
    int64_t anchor_slot,
    int64_t segment_id,
    int64_t left_anchor_slot,
    int64_t right_anchor_slot,
    double alpha,
    double gamma,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    double scale,
    int64_t num_splits_requested);


std::vector<torch::Tensor> qbclerp_phase3b_project_cuda(
    torch::Tensor anchor_q4,
    torch::Tensor anchor_scale,
    torch::Tensor anchor_min,
    torch::Tensor curve_q4,
    torch::Tensor curve_scale,
    torch::Tensor curve_min,
    torch::Tensor raw_hidden,
    torch::Tensor raw_valid_len,
    torch::Tensor weight_k_gemm,
    torch::Tensor weight_v_gemm,
    torch::Tensor query_states,
    torch::Tensor cos,
    torch::Tensor sin,
    torch::Tensor token_positions,
    int64_t batch_size,
    int64_t block_tokens,
    int64_t hidden_dim,
    int64_t quant_group_size,
    int64_t num_anchor_slots,
    int64_t num_segments,
    int64_t num_compressed_blocks,
    int64_t is_anchor,
    int64_t anchor_slot,
    int64_t segment_id,
    int64_t left_anchor_slot,
    int64_t right_anchor_slot,
    double alpha,
    double gamma,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    double scale,
    int64_t num_splits_requested);


torch::Tensor qbclerp_phase3b_reduce_cuda(
    torch::Tensor m_partial,
    torch::Tensor l_partial,
    torch::Tensor out_partial,
    int64_t num_heads);


std::vector<torch::Tensor> qbclerp_vdelayed_project_cuda(
    torch::Tensor h_past,
    torch::Tensor k_past,
    torch::Tensor query_rope,
    torch::Tensor mask_bias,
    double scale,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t hidden_dim,
    int64_t num_splits_requested);


torch::Tensor qbclerp_vdelayed_reduce_cuda(
    torch::Tensor m_partial,
    torch::Tensor l_partial,
    torch::Tensor u_h_partial,
    int64_t num_heads);


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "qbclerp_fused_attn_ref",
        &qbclerp_fused_attn_ref_cuda,
        "QBCLERP fused attention reference kernel (naive oracle, INT4 dequant + LERP hidden rebuild)"
    );
    m.def(
        "qbclerp_fuse_kv_project",
        &qbclerp_fuse_kv_project_cuda,
        "QBCLERP fused dequant + LERP + KV projection (tensor-core GEMM, hidden stays in smem/registers)"
    );
    m.def(
        "qbclerp_phase3a_attn",
        &qbclerp_phase3a_attn_cuda,
        "QBCLERP Phase 3a fully fused decode attention (K-dim tiled dequant+LERP+projection, "
        "in-kernel RoPE, online softmax; hidden and K/V never touch global memory)"
    );
    m.def(
        "qbclerp_phase3b_attn",
        &qbclerp_phase3b_attn_cuda,
        "QBCLERP Phase 3b fully fused decode attention (warp-parallel attention + split-K "
        "over the KV-block sequence with a reduction kernel)"
    );
    m.def(
        "qbclerp_phase3b_project",
        &qbclerp_phase3b_project_cuda,
        "QBCLERP Phase 3b projection + per-split (m,l,out) state, without the final cross-split reduce "
        "(lets callers fold in extra splits, e.g. an already-projected current decode token)"
    );
    m.def(
        "qbclerp_phase3b_reduce",
        &qbclerp_phase3b_reduce_cuda,
        "QBCLERP Phase 3b cross-split online-softmax reduction over externally-assembled (m,l,out) partials"
    );
    m.def(
        "qbclerp_vdelayed_project",
        &qbclerp_vdelayed_project_cuda,
        "rebuild_vdelayed: split-K online-softmax accumulation of raw hidden states (delayed V-projection) "
        "over already-materialized h_past/k_past, without the final cross-split reduce"
    );
    m.def(
        "qbclerp_vdelayed_reduce",
        &qbclerp_vdelayed_reduce_cuda,
        "rebuild_vdelayed: cross-split online-softmax reduction over externally-assembled (m,l,u_h) partials, "
        "fp32 output (no V-projection applied yet)"
    );
}
