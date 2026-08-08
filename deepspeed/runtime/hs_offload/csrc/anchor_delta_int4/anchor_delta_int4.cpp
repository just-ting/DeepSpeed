#include <torch/extension.h>


torch::Tensor anchor_delta_score_no_rope_cuda(
    torch::Tensor anchor_hidden,
    torch::Tensor delta_packed,
    torch::Tensor delta_scales,
    torch::Tensor coeff_by_head,
    int64_t token_count,
    int64_t hidden_dim,
    int64_t token_block_size,
    int64_t dim_block_size);

torch::Tensor anchor_delta_value_p_delta_cuda(
    torch::Tensor attn_probs,
    torch::Tensor delta_packed,
    torch::Tensor delta_scales,
    int64_t token_count,
    int64_t hidden_dim,
    int64_t token_block_size,
    int64_t dim_block_size);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "anchor_delta_score_no_rope",
        &anchor_delta_score_no_rope_cuda,
        "AnchorDeltaInt4 no-RoPE score kernel (CUDA-core INT4 unpack dot)"
    );
    m.def(
        "anchor_delta_value_p_delta",
        &anchor_delta_value_p_delta_cuda,
        "AnchorDeltaInt4 value kernel for P @ delta (CUDA-core INT4 unpack weighted sum)"
    );
}
