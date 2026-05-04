#include <torch/extension.h>

#include <vector>

namespace py = pybind11;

torch::Tensor grouped_asym_int2_outlier_decode_cuda(
    torch::Tensor payload,
    int64_t chunk_tokens,
    int64_t hidden_dim,
    int64_t group_size,
    int64_t outlier_k
);

void grouped_asym_int2_outlier_decode_into_cuda(
    torch::Tensor payload,
    torch::Tensor out,
    int64_t chunk_tokens,
    int64_t hidden_dim,
    int64_t group_size,
    int64_t outlier_k
);

torch::Tensor grouped_asym_int2_outlier_score_fp16_wk_cuda(
    torch::Tensor payloads,
    torch::Tensor token_starts,
    torch::Tensor token_lens,
    torch::Tensor token_positions,
    torch::Tensor q_rope,
    torch::Tensor wk,
    torch::Tensor cos,
    torch::Tensor sin,
    int64_t past_len,
    int64_t hidden_dim,
    int64_t group_size,
    int64_t outlier_k,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    double softmax_scale
);

torch::Tensor grouped_asym_int2_outlier_score_ds_int4_wk_asym_cuda(
    torch::Tensor payloads,
    torch::Tensor token_starts,
    torch::Tensor token_lens,
    torch::Tensor token_positions,
    torch::Tensor q_rope,
    torch::Tensor wk_q_packed,
    torch::Tensor wk_scale,
    torch::Tensor wk_min,
    torch::Tensor cos,
    torch::Tensor sin,
    int64_t past_len,
    int64_t hidden_dim,
    int64_t hidden_group_size,
    int64_t outlier_k,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t wk_group_size,
    double softmax_scale
);


torch::Tensor grouped_asym_int2_outlier_weighted_hidden_sum_cuda(
    torch::Tensor payloads,
    torch::Tensor token_starts,
    torch::Tensor token_lens,
    torch::Tensor alpha,
    int64_t encoded_len,
    int64_t hidden_dim,
    int64_t hidden_group_size,
    int64_t outlier_k
);

torch::Tensor grouped_asym_int2_outlier_weighted_hidden_to_value_ds_int4_cuda(
    torch::Tensor z_hidden,
    torch::Tensor v_q_packed,
    torch::Tensor v_scale,
    torch::Tensor v_min,
    int64_t hidden_dim,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t v_group_size
);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "decode",
        &grouped_asym_int2_outlier_decode_cuda,
        "Decode grouped_asym_int2_outlier payload to FP16 CUDA tensor",
        py::arg("payload"),
        py::arg("chunk_tokens"),
        py::arg("hidden_dim"),
        py::arg("group_size"),
        py::arg("outlier_k")
    );

    m.def(
        "decode_into",
        &grouped_asym_int2_outlier_decode_into_cuda,
        "Decode grouped_asym_int2_outlier payload into a preallocated FP16 CUDA tensor",
        py::arg("payload"),
        py::arg("out"),
        py::arg("chunk_tokens"),
        py::arg("hidden_dim"),
        py::arg("group_size"),
        py::arg("outlier_k")
    );
    m.def(
        "score_fp16_wk",
        &grouped_asym_int2_outlier_score_fp16_wk_cuda,
        "M3 shadow score kernel: compressed grouped_asym_int2_outlier hidden + FP16 W_K + RoPE(Q/K) -> attention scores",
        py::arg("payloads"),
        py::arg("token_starts"),
        py::arg("token_lens"),
        py::arg("token_positions"),
        py::arg("q_rope"),
        py::arg("wk"),
        py::arg("cos"),
        py::arg("sin"),
        py::arg("past_len"),
        py::arg("hidden_dim"),
        py::arg("group_size"),
        py::arg("outlier_k"),
        py::arg("num_heads"),
        py::arg("num_key_value_heads"),
        py::arg("head_dim"),
        py::arg("softmax_scale")
    );

    m.def(
        "score_ds_int4_wk_asym",
        &grouped_asym_int2_outlier_score_ds_int4_wk_asym_cuda,
        "M4C score kernel: grouped_asym_int2 hidden + DeepSpeed asymmetric INT4 W_K descriptor -> attention scores",
        py::arg("payloads"),
        py::arg("token_starts"),
        py::arg("token_lens"),
        py::arg("token_positions"),
        py::arg("q_rope"),
        py::arg("wk_q_packed"),
        py::arg("wk_scale"),
        py::arg("wk_min"),
        py::arg("cos"),
        py::arg("sin"),
        py::arg("past_len"),
        py::arg("hidden_dim"),
        py::arg("hidden_group_size"),
        py::arg("outlier_k"),
        py::arg("num_heads"),
        py::arg("num_key_value_heads"),
        py::arg("head_dim"),
        py::arg("wk_group_size"),
        py::arg("softmax_scale")
    );

    m.def(
        "weighted_hidden_sum",
        &grouped_asym_int2_outlier_weighted_hidden_sum_cuda,
        "M5A shadow kernel: compressed grouped_asym_int2_outlier hidden + attention weights -> weighted hidden sum",
        py::arg("payloads"),
        py::arg("token_starts"),
        py::arg("token_lens"),
        py::arg("alpha"),
        py::arg("encoded_len"),
        py::arg("hidden_dim"),
        py::arg("hidden_group_size"),
        py::arg("outlier_k")
    );
    m.def(
        "weighted_hidden_to_value_ds_int4",
        &grouped_asym_int2_outlier_weighted_hidden_to_value_ds_int4_cuda,
        "M5C kernel: weighted hidden sum + DeepSpeed asymmetric INT4 W_V descriptor -> encoded value output",
        py::arg("z_hidden"),
        py::arg("v_q_packed"),
        py::arg("v_scale"),
        py::arg("v_min"),
        py::arg("hidden_dim"),
        py::arg("num_heads"),
        py::arg("num_key_value_heads"),
        py::arg("head_dim"),
        py::arg("v_group_size")
    );
}