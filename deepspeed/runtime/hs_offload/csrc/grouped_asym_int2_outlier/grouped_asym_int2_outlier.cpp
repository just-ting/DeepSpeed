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
}