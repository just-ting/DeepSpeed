#include <torch/extension.h>

#include <cstdint>
#include <limits>

torch::Tensor hot_int4_dot_verify_cuda(
    torch::Tensor hidden_packed,
    torch::Tensor weight_packed,
    torch::Tensor hidden_stored_scale,
    torch::Tensor hidden_min,
    torch::Tensor weight_stored_scale,
    torch::Tensor weight_min);

namespace {

void check_meta_tensor(const torch::Tensor& tensor, const char* name, int64_t n) {
    TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(
        tensor.scalar_type() == torch::kFloat16 || tensor.scalar_type() == torch::kFloat32,
        name,
        " must be fp16 or fp32"
    );
    TORCH_CHECK(
        tensor.numel() == n,
        name,
        " must have N elements, got ",
        tensor.numel(),
        " for N=",
        n
    );
}

}  // namespace

torch::Tensor hot_int4_dot_verify(
    torch::Tensor hidden_packed,
    torch::Tensor weight_packed,
    torch::Tensor hidden_stored_scale,
    torch::Tensor hidden_min,
    torch::Tensor weight_stored_scale,
    torch::Tensor weight_min) {
    TORCH_CHECK(hidden_packed.is_cuda(), "hidden_packed must be a CUDA tensor");
    TORCH_CHECK(weight_packed.is_cuda(), "weight_packed must be a CUDA tensor");
    TORCH_CHECK(hidden_packed.is_contiguous(), "hidden_packed must be contiguous");
    TORCH_CHECK(weight_packed.is_contiguous(), "weight_packed must be contiguous");
    TORCH_CHECK(hidden_packed.scalar_type() == torch::kUInt8, "hidden_packed must be uint8");
    TORCH_CHECK(weight_packed.scalar_type() == torch::kUInt8, "weight_packed must be uint8");
    TORCH_CHECK(hidden_packed.dim() == 2, "hidden_packed must be [N, 32]");
    TORCH_CHECK(weight_packed.dim() == 2, "weight_packed must be [N, 32]");
    TORCH_CHECK(hidden_packed.size(1) == 32, "hidden_packed second dimension must be 32 for K=64");
    TORCH_CHECK(weight_packed.size(1) == 32, "weight_packed second dimension must be 32 for K=64");
    TORCH_CHECK(
        hidden_packed.size(0) == weight_packed.size(0),
        "hidden_packed and weight_packed must have the same N"
    );
    TORCH_CHECK(
        hidden_packed.get_device() == weight_packed.get_device(),
        "hidden_packed and weight_packed must be on the same CUDA device"
    );

    const int64_t n = hidden_packed.size(0);
    TORCH_CHECK(n <= std::numeric_limits<int>::max(), "N is too large for this verifier kernel");

    check_meta_tensor(hidden_stored_scale, "hidden_stored_scale", n);
    check_meta_tensor(hidden_min, "hidden_min", n);
    check_meta_tensor(weight_stored_scale, "weight_stored_scale", n);
    check_meta_tensor(weight_min, "weight_min", n);
    TORCH_CHECK(hidden_stored_scale.get_device() == hidden_packed.get_device(), "hidden_stored_scale device mismatch");
    TORCH_CHECK(hidden_min.get_device() == hidden_packed.get_device(), "hidden_min device mismatch");
    TORCH_CHECK(weight_stored_scale.get_device() == hidden_packed.get_device(), "weight_stored_scale device mismatch");
    TORCH_CHECK(weight_min.get_device() == hidden_packed.get_device(), "weight_min device mismatch");

    return hot_int4_dot_verify_cuda(
        hidden_packed,
        weight_packed,
        hidden_stored_scale,
        hidden_min,
        weight_stored_scale,
        weight_min
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "hot_int4_dot",
        &hot_int4_dot_verify,
        "Verification-only hot INT4 hidden x INT4 W_K dot with integer-dot scale/min correction"
    );
}
